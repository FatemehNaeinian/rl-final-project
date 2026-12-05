import copy
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from ppo import evaluate as evaluation
from ppo.config import DEFAULT_CONFIG


class _BoundEnv:
    def __init__(self, agent):
        self.unwrapped = SimpleNamespace(agent=agent)


def _episode_row(seed, density):
    return {
        "seed": seed, "density": density, "steps": 1, "duration_s": 0.1,
        "destination_success": True, "collision_free_success": True, "any_collision": False,
        "crash_vehicle": False, "crash_object": False, "crash_human": False, "out_of_road": False,
        "timeout": False, "stalled": False, "route_completion": 1.0, "safety_cost": 0.0,
        "native_reward": 1.0, "shaped_reward": 1.0, "mean_speed_km_h": 10.0,
        "controller_latencies_ms": [0.1], "action_saturation_fraction": 0.0, "termination_info": {},
    }


def test_expert_adapter_binds_current_environment_accepts_deterministic_and_ignores_raw_observation(monkeypatch):
    first_agent, second_agent = object(), object()
    calls = []

    def fake_expert(vehicle, deterministic):
        calls.append((vehicle, deterministic))
        return np.asarray([0.25, -0.5], dtype=np.float64)

    monkeypatch.setattr(evaluation, "_call_pretrained_expert", fake_expert)
    raw_observation = np.full(275, np.nan, dtype=np.float32)
    first = evaluation._bind_expert_policy(_BoundEnv(first_agent))(raw_observation, deterministic=True)
    second = evaluation._bind_expert_policy(_BoundEnv(second_agent))(raw_observation, deterministic=False)

    assert calls == [(first_agent, True), (second_agent, False)]
    assert first.shape == second.shape == (2,)
    assert first.dtype == second.dtype == np.float32
    assert np.isfinite(first).all() and np.isfinite(second).all()


@pytest.mark.parametrize("returned", [np.asarray([np.nan, 0.0]), np.asarray([0.0, 1.0, 2.0])])
def test_expert_adapter_rejects_nonfinite_or_noncontinuous_actions(monkeypatch, returned):
    monkeypatch.setattr(evaluation, "_call_pretrained_expert", lambda *_args: returned)
    with pytest.raises(ValueError, match="finite two-element"):
        evaluation._expert_action(_BoundEnv(object()), np.zeros(275, dtype=np.float32), deterministic=True)


class _PpoStubEnv(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, shape=(275,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        return np.zeros(275, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(275, dtype=np.float32), 0.0, True, False, {}


class _ClosableEnv:
    def close(self):
        pass


def test_sb3_checkpoint_evaluation_identity_and_policy_path_are_unchanged(tmp_path, monkeypatch):
    vec = DummyVecEnv([_PpoStubEnv])
    try:
        model = PPO("MlpPolicy", vec, n_steps=2, batch_size=2, n_epochs=1, device="cpu")
        checkpoint = tmp_path / "policy.zip"
        model.save(checkpoint)
    finally:
        vec.close()
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["run"]["device"] = "cpu"
    config["environment"]["densities"] = [0.0]
    monkeypatch.setattr(evaluation, "make_wrapped_env", lambda **_kwargs: _ClosableEnv())

    def fake_episode(policy, _env, seed, density, deterministic=True):
        action = np.asarray(policy(np.zeros(275, dtype=np.float32), deterministic=deterministic))
        assert action.shape == (2,)
        return _episode_row(seed, density)

    monkeypatch.setattr(evaluation, "evaluate_episode", fake_episode)
    summary = evaluation.evaluate(str(checkpoint), config, [800], tmp_path / "sb3", controller="sb3")
    manifest = evaluation.read_json(tmp_path / "sb3" / "manifest.json")
    assert summary["episodes"] == 1
    assert manifest["identity"]["checkpoint"]["path"] == str(checkpoint.resolve())
    assert "controller_artifact" not in manifest["identity"]


@pytest.mark.integration
def test_official_expert_preserves_its_own_observation_preprocessing_and_completes_one_episode(tmp_path):
    """Exercise the official weights in a real fresh MetaDrive environment."""
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["run"]["device"] = "cpu"
    config["environment"]["densities"] = [0.0]
    summary = evaluation.evaluate(None, config, [800], tmp_path / "expert", controller="expert")
    manifest = evaluation.read_json(tmp_path / "expert" / "manifest.json")
    records = evaluation._read_jsonl(tmp_path / "expert" / "per_episode.jsonl")
    assert summary["episodes"] == 1
    assert len(records) == 1
    assert manifest["identity"]["controller_artifact"]["kind"] == "metadrive_numpy_pretrained_ppo_expert"
    assert "checkpoint" not in manifest["identity"]
