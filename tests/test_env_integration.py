import copy
import numpy as np
import pytest

from ppo.config import DEFAULT_CONFIG
from ppo.env import make_wrapped_env
from ppo.evaluate import _expert_action
from ppo.train import build_vec_env


@pytest.mark.integration
def test_headless_environment_contract_observation_and_external_action():
    env = make_wrapped_env("train", 0.0, beta_c=1.0, worker_index=0, run_seed=9)
    try:
        obs, info = env.reset()
        assert obs.shape == (275,) and obs.dtype == np.float32
        assert 0 <= info["scenario_seed"] < 800
        action = np.asarray([0.31, -0.42], dtype=np.float32)
        _, _, _, _, info = env.step(action)
        # EnvInputPolicy clips and forwards the caller's continuous action to the ego vehicle.
        applied = np.asarray(env.unwrapped.agent.last_current_action[-1], dtype=np.float32)
        assert np.allclose(applied, action)
        assert info["reward_shaped"] == pytest.approx(info["reward_native"] - info["beta_c"] * info["safety_cost"])
    finally:
        env.close()


@pytest.mark.integration
def test_worker_seed_sequences_are_authorized_and_distinct_over_resets():
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["environment"]["n_envs"] = 2
    config["environment"]["densities"] = [0.0]
    config["run"]["seed"] = 99
    workers = build_vec_env(config)
    try:
        workers.reset()
        for _ in range(7):
            workers.env_method("reset")
        sequences = workers.get_attr("seed_history")
        for seeds in sequences:
            assert all(0 <= seed < 800 for seed in seeds)
            assert len(seeds) == 8
        assert sequences[0] != sequences[1]
    finally:
        workers.close()


@pytest.mark.integration
def test_new_policy_observation_is_raw_while_expert_applies_its_own_legacy_correction():
    env = make_wrapped_env("validation", 0.0, beta_c=0.0, worker_index=0, run_seed=3)
    try:
        raw, _ = env.reset(seed=800)
        raw_before_expert = raw.copy()
        from metadrive.examples.ppo_expert.numpy_expert import expert
        direct_action, expert_observation = expert(env.unwrapped.agent, deterministic=True, need_obs=True)
        adapter_action = _expert_action(env, raw, deterministic=True)
        expected_expert_input = raw.copy()
        expected_expert_input[10] = 1.0 - expected_expert_input[10]
        expected_expert_input[15] = 1.0 - expected_expert_input[15]
        assert np.allclose(expert_observation.reshape(-1), expected_expert_input)
        # The adapter gives the official expert the vehicle, not SB3's raw
        # observation, so its single internal correction is preserved.
        assert np.allclose(adapter_action, direct_action)
        # The SB3 raw stream has not been altered to accommodate legacy expert weights.
        assert np.array_equal(raw, raw_before_expert)
    finally:
        env.close()
