import numpy as np
import gymnasium as gym

from stable_baselines3.common.vec_env import DummyVecEnv

from ppo.env import ScenarioSeedWrapper


class OneStepEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 1, shape=(275,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
    def reset(self, *, seed=None):
        self.seed_seen = seed
        return np.zeros(275, np.float32), {}
    def step(self, action):
        return np.zeros(275, np.float32), 0.0, True, False, {"cost": 0.0}


def test_vector_auto_resets_keep_workers_authorized_and_distinct():
    vec = DummyVecEnv([
        lambda i=i: ScenarioSeedWrapper(OneStepEnv(), split="train", worker_index=i, run_seed=123)
        for i in range(2)
    ])
    try:
        vec.reset()
        for _ in range(8):
            vec.step(np.zeros((2, 2), dtype=np.float32))
        histories = vec.get_attr("seed_history")
        assert all(len(history) == 9 and all(0 <= seed < 800 for seed in history) for history in histories)
        assert histories[0] != histories[1]
    finally:
        vec.close()
