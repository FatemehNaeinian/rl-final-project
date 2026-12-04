"""Reward-penalized PPO wrapper; it never changes MetaDrive transitions."""
from __future__ import annotations

import math

import gymnasium as gym


class SafetyRewardWrapper(gym.Wrapper):
    """Subtract beta times MetaDrive's authoritative per-step safety cost."""

    def __init__(self, env: gym.Env, beta_c: float):
        super().__init__(env)
        self.beta_c = float(beta_c)
        if not math.isfinite(self.beta_c) or self.beta_c < 0:
            raise ValueError("beta_c must be finite and non-negative")

    def step(self, action):
        observation, native_reward, terminated, truncated, info = self.env.step(action)
        native_reward = float(native_reward)
        if "cost" not in info:
            raise RuntimeError("MetaDrive transition did not provide authoritative info['cost']")
        cost = float(info["cost"])
        if not math.isfinite(native_reward) or not math.isfinite(cost):
            raise FloatingPointError("Non-finite MetaDrive reward or safety cost")
        penalty = self.beta_c * cost
        shaped = native_reward - penalty
        if not math.isfinite(shaped):
            raise FloatingPointError("Non-finite shaped reward")
        logged = dict(info)
        logged.update(
            reward_native=native_reward,
            reward_shaped=shaped,
            safety_cost=cost,
            safety_penalty=penalty,
            beta_c=self.beta_c,
        )
        return observation, shaped, terminated, truncated, logged
