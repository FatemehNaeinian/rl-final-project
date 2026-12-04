import numpy as np
import pytest
import gymnasium as gym

from ppo.reward import SafetyRewardWrapper


class TinyEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 1, shape=(1,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
    def reset(self, *, seed=None, options=None): return np.zeros(1, np.float32), {}
    def step(self, action): return np.zeros(1, np.float32), 3.0, True, False, {"cost": 2.0}


@pytest.mark.parametrize(("beta", "expected"), [(0.0, 3.0), (1.5, 0.0)])
def test_safety_reward_is_exact_and_preserves_flags(beta, expected):
    _, reward, terminated, truncated, info = SafetyRewardWrapper(TinyEnv(), beta).step(np.zeros(2))
    assert reward == expected
    assert terminated and not truncated
    assert info["reward_native"] == 3.0 and info["safety_cost"] == 2.0
    assert info["safety_penalty"] == beta * 2.0 and info["beta_c"] == beta


def test_safety_reward_rejects_invalid_beta_and_nonfinite_cost():
    with pytest.raises(ValueError): SafetyRewardWrapper(TinyEnv(), -0.1)
    with pytest.raises(ValueError): SafetyRewardWrapper(TinyEnv(), float("nan"))
