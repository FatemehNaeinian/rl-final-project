import csv
import copy
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import yaml

from ppo import evaluate as evaluation
from ppo import recovery
from ppo import train as training
from ppo.config import DEFAULT_CONFIG
from ppo.utils import atomic_json


def test_resume_plan_accounts_for_sb3_whole_rollouts():
    plan = recovery.resume_plan(950_000, 1_000_000, 512 * 4)
    assert plan == {
        "starting_steps": 950_000,
        "target_steps": 1_000_000,
        "rollout_transitions": 2_048,
        "additional_budget": 50_000,
        "complete_rollouts": 25,
        "expected_final_steps": 1_001_200,
        "expected_overshoot": 1_200,
    }


class _ConstantEnv(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        return np.zeros(2, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(2, dtype=np.float32), 0.0, False, False, {}


def test_sb3_additional_budget_from_950k_reaches_whole_rollout_overshoot(tmp_path):
    """Regression test for SB3's reset_num_timesteps=False semantics."""
    plan = recovery.resume_plan(950_000, 1_000_000, 2_048)
    vec = DummyVecEnv([_ConstantEnv for _ in range(4)])
    try:
        model = PPO(
            "MlpPolicy", vec, n_steps=512, batch_size=256, n_epochs=1,
            policy_kwargs={"net_arch": {"pi": [8], "vf": [8]}}, device="cpu",
        )
        model.num_timesteps = plan["starting_steps"]
        model.learn(total_timesteps=plan["additional_budget"], reset_num_timesteps=False)
        assert model.num_timesteps == plan["expected_final_steps"] == 1_001_200
        metadata = recovery.save_model_checkpoint(
            model, tmp_path / "postlearn_step_1001200.zip", phase="post_learn_after_completed_update",
            target_steps=1_000_000,
        )
        assert PPO.load(str(tmp_path / "postlearn_step_1001200.zip"), device="cpu").num_timesteps == 1_001_200
        assert metadata["checkpoint_phase"] == "post_learn_after_completed_update"
    finally:
        vec.close()


class _FakeModel:
    num_timesteps = 1_001_200
    n_steps = 512
    n_envs = 4
    n_epochs = 10
    _n_updates = 4_880

    def save(self, path):
        Path(path).write_bytes(b"fake-sb3-weights")


def test_postlearn_checkpoint_and_final_alias_are_byte_identical(tmp_path):
    source = tmp_path / "checkpoints" / "postlearn_step_1001200.zip"
    metadata = recovery.save_model_checkpoint(
        _FakeModel(), source, phase="post_learn_after_completed_update", target_steps=1_000_000,
    )
    final, manifest = recovery.materialize_final_checkpoint(tmp_path, source, metadata)
    assert final.read_bytes() == source.read_bytes()
    assert manifest["source_sha256"] == manifest["final_sha256"]
    # Repeating finalization has no need to write a different final alias.
    final_again, manifest_again = recovery.materialize_final_checkpoint(tmp_path, source, metadata)
    assert final_again == final
    assert manifest_again == manifest


def _summary(cfs, collision, completion):
    return {
        "episodes": 1,
        "by_density": {
            "0.0": {
                "collision_free_success": {"rate": cfs},
                "any_collision": {"rate": collision},
                "mean_route_completion": completion,
            }
        },
    }


def _write_completed_validation(root, label, summary):
    directory = root / "validation" / label
    directory.mkdir(parents=True)
    (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with (directory / "per_episode.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["seed", "density"])
        writer.writeheader()
        writer.writerow({"seed": 800, "density": 0.0})


def test_best_full_copies_the_actual_winning_saved_checkpoint(tmp_path, monkeypatch):
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    first, second = checkpoints / "step_250000.zip", checkpoints / "step_500000.zip"
    first.write_bytes(b"winning-weights")
    second.write_bytes(b"losing-weights")
    _write_completed_validation(tmp_path, "full_step_250000", _summary(1.0, 0.0, 1.0))
    _write_completed_validation(tmp_path, "full_step_500000", _summary(0.0, 1.0, 0.1))

    def fake_inspect(path, _device):
        return {
            "sha256": recovery.sha256_file(path), "num_timesteps": int(Path(path).stem.split("_")[1]),
            "n_updates": 1, "optimized_rollout_transitions": 2_048,
            "checkpoint_phase": "legacy_callback_during_rollout",
        }

    monkeypatch.setattr(recovery, "inspect_checkpoint", fake_inspect)
    config = {"training": {"full_validation_seeds": [800]}, "environment": {"densities": [0.0]}}
    result = recovery.select_historical_best(tmp_path, config, "cpu")
    assert result["validation_label"] == "full_step_250000"
    assert (tmp_path / "best_full.zip").read_bytes() == first.read_bytes()


class _FakeEnv:
    def close(self):
        pass


def test_evaluation_journal_resumes_missing_episodes_and_is_idempotent(tmp_path, monkeypatch):
    config = {
        "run": {"seed": 101, "device": "cpu"},
        "environment": {"densities": [0.0, 0.05]},
        "reward": {"beta_c": 0.0},
    }
    calls = []
    monkeypatch.setattr(evaluation, "make_wrapped_env", lambda **kwargs: _FakeEnv())

    def record_then_interrupt(_policy, _env, seed, density, deterministic=True):
        calls.append((seed, density))
        if len(calls) == 3:
            raise RuntimeError("simulated interruption")
        return {
            "seed": seed, "density": density, "steps": 1, "duration_s": 0.1,
            "destination_success": True, "collision_free_success": True, "any_collision": False,
            "crash_vehicle": False, "crash_object": False, "crash_human": False, "out_of_road": False,
            "timeout": False, "stalled": False, "route_completion": 1.0, "safety_cost": 0.0,
            "native_reward": 1.0, "shaped_reward": 1.0, "mean_speed_km_h": 10.0,
            "controller_latencies_ms": [], "action_saturation_fraction": 0.0, "termination_info": {},
        }

    monkeypatch.setattr(evaluation, "evaluate_episode", record_then_interrupt)
    output = tmp_path / "validation"
    with pytest.raises(RuntimeError, match="simulated interruption"):
        evaluation.evaluate(None, config, [800, 801], output, controller="expert")
    assert len(evaluation._read_jsonl(output / "per_episode.jsonl")) == 2

    def complete_record(_policy, _env, seed, density, deterministic=True):
        calls.append((seed, density))
        return {
            "seed": seed, "density": density, "steps": 1, "duration_s": 0.1,
            "destination_success": True, "collision_free_success": True, "any_collision": False,
            "crash_vehicle": False, "crash_object": False, "crash_human": False, "out_of_road": False,
            "timeout": False, "stalled": False, "route_completion": 1.0, "safety_cost": 0.0,
            "native_reward": 1.0, "shaped_reward": 1.0, "mean_speed_km_h": 10.0,
            "controller_latencies_ms": [], "action_saturation_fraction": 0.0, "termination_info": {},
        }

    monkeypatch.setattr(evaluation, "evaluate_episode", complete_record)
    summary = evaluation.evaluate(None, config, [800, 801], output, controller="expert")
    assert summary["episodes"] == 4
    assert len(calls) == 5  # two durable rows + interrupted call + only two missing rows
    before = len(calls)
    assert evaluation.evaluate(None, config, [800, 801], output, controller="expert") == summary
    assert len(calls) == before


def test_finalize_only_never_constructs_training_workers(tmp_path, monkeypatch):
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["run"].update({"id": "recovery", "output_root": str(tmp_path / "outputs"), "device": "cpu"})
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    run_dir = tmp_path / "outputs" / "recovery"
    checkpoint = run_dir / "checkpoints" / "step_1000000.zip"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"opaque")
    atomic_json(run_dir / "config.resolved.json", config)

    metadata = {
        "sha256": "x", "checkpoint_phase": "legacy_callback_during_rollout", "n_updates": 4_880,
        "num_timesteps": 1_000_000, "rollout_transitions": 2_048,
    }
    monkeypatch.setattr(training, "inspect_checkpoint", lambda *_args: metadata)
    monkeypatch.setattr(training, "build_vec_env", lambda _config: pytest.fail("training workers were constructed"))
    called = []
    monkeypatch.setattr(training, "_finalize", lambda *args: called.append(args) or run_dir)

    assert training.train(str(config_path), resume=str(checkpoint), finalize_only=True) == run_dir
    assert len(called) == 1
