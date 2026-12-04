"""Shared MetaDrive environment contract and deterministic scenario samplers."""
from __future__ import annotations

import copy
import functools
from typing import Any, Callable, Mapping

import gymnasium as gym
import numpy as np

from .config import SEED_SPLITS
from .reward import SafetyRewardWrapper

EXPERT_SENSOR_CONFIG = {
    "lidar": {"num_lasers": 240, "distance": 50, "num_others": 4, "gaussian_noise": 0.0, "dropout_prob": 0.0},
    "side_detector": {"num_lasers": 0, "distance": 50, "gaussian_noise": 0.0, "dropout_prob": 0.0},
    "lane_line_detector": {"num_lasers": 0, "distance": 20, "gaussian_noise": 0.0, "dropout_prob": 0.0},
}
EXPECTED_OBSERVATION_SHAPE = (275, )


def project_env_config(split: str, density: float, horizon: int = 1000, use_render: bool = False,
                       store_map: bool = False) -> dict[str, Any]:
    """Return the explicit primary-benchmark configuration, without creating an engine."""
    if split not in SEED_SPLITS:
        raise ValueError(f"Unknown split {split!r}")
    start, end = SEED_SPLITS[split]
    if density not in (0.0, 0.05, 0.10, 0.20):
        raise ValueError(f"Invalid primary traffic density {density}")
    return {
        "map": 3,
        "map_config": {"lane_num": 3, "lane_width": 3.5},
        "random_lane_width": False,
        "random_lane_num": False,
        "random_agent_model": False,
        "traffic_density": float(density),
        "traffic_mode": "trigger",
        "random_traffic": False,
        "accident_prob": 0.0,
        "physics_world_step_size": 0.02,
        "decision_repeat": 5,
        "discrete_action": False,
        "manual_control": False,
        "horizon": int(horizon),
        "truncate_as_terminate": False,
        "crash_vehicle_done": True,
        "crash_object_done": True,
        "crash_human_done": True,
        "out_of_road_done": True,
        "on_continuous_line_done": True,
        "start_seed": start,
        "num_scenarios": end - start,
        "use_render": bool(use_render),
        "store_map": bool(store_map),
        "vehicle_config": copy.deepcopy(EXPERT_SENSOR_CONFIG),
    }


def assert_resolved_contract(env: gym.Env) -> None:
    """Fail if postprocessed MetaDrive config differs from the shared protocol."""
    config = env.unwrapped.config
    expected = {
        "map": 3, "random_lane_width": False, "random_lane_num": False, "random_agent_model": False,
        "random_traffic": False, "accident_prob": 0.0, "physics_world_step_size": 0.02,
        "decision_repeat": 5, "discrete_action": False, "manual_control": False, "horizon": 1000,
        "crash_vehicle_done": True, "crash_object_done": True, "crash_human_done": True,
        "out_of_road_done": True, "on_continuous_line_done": True,
    }
    for key, value in expected.items():
        if config[key] != value:
            raise AssertionError(f"Resolved MetaDrive config {key}={config[key]!r}, expected {value!r}")
    if config["map_config"]["lane_num"] != 3 or config["map_config"]["lane_width"] != 3.5:
        raise AssertionError("Resolved lane geometry does not match the protocol")
    vehicle = config["vehicle_config"]
    if vehicle["lidar"]["num_lasers"] != 240 or vehicle["lidar"]["num_others"] != 4:
        raise AssertionError("Resolved lidar interface is not the 275-dimensional expert sensor contract")
    if tuple(env.observation_space.shape) != EXPECTED_OBSERVATION_SHAPE:
        raise AssertionError(f"Expected observation shape {EXPECTED_OBSERVATION_SHAPE}, got {env.observation_space.shape}")
    if tuple(env.action_space.shape) != (2, ) or not np.allclose(env.action_space.low, -1) or not np.allclose(env.action_space.high, 1):
        raise AssertionError("MetaDrive external action must be two continuous controls in [-1, 1]")


def assert_observation(observation: np.ndarray, space: gym.Space | None = None) -> None:
    observation = np.asarray(observation)
    if observation.shape != EXPECTED_OBSERVATION_SHAPE or observation.dtype != np.float32:
        raise AssertionError(f"Expected finite float32 {EXPECTED_OBSERVATION_SHAPE} observation, got {observation.shape}/{observation.dtype}")
    if not np.isfinite(observation).all():
        raise AssertionError("Observation includes NaN or Inf")
    if space is not None and not space.contains(observation):
        raise AssertionError("Observation falls outside its declared Gymnasium space")


class ScenarioSeedWrapper(gym.Wrapper):
    """Choose and record deterministic authorized reset seeds on every automatic reset."""

    def __init__(self, env: gym.Env, split: str, worker_index: int, run_seed: int):
        super().__init__(env)
        self.split = split
        self.worker_index = int(worker_index)
        self.low, self.high = SEED_SPLITS[split]
        self.rng = np.random.default_rng(np.random.SeedSequence([int(run_seed), self.worker_index, self.low]))
        self.episode_index = 0
        self.seed_history: list[int] = []

    def _select_seed(self, forced: int | None) -> int:
        seed = int(forced) if forced is not None else int(self.rng.integers(self.low, self.high))
        if not self.low <= seed < self.high:
            raise ValueError(f"Scenario seed {seed} is outside authorized {self.split} range [{self.low}, {self.high})")
        return seed

    def reset(self, *, seed: int | None = None, options=None):
        scenario_seed = self._select_seed(seed)
        # MetaDrive 0.4.3 follows Gymnasium's five-return step API but its reset
        # signature predates Gymnasium's optional ``options`` argument.
        if options is not None:
            raise ValueError("MetaDrive 0.4.3 does not support reset(options=...)")
        observation, info = self.env.reset(seed=scenario_seed)
        assert_observation(observation, self.observation_space)
        self.episode_index += 1
        self.seed_history.append(scenario_seed)
        logged = dict(info)
        logged.update(scenario_seed=scenario_seed, scenario_split=self.split, worker_index=self.worker_index,
                      sampler_episode_index=self.episode_index)
        return observation, logged

    def sampler_state(self) -> dict[str, Any]:
        return {"split": self.split, "worker_index": self.worker_index, "episode_index": self.episode_index,
                "seed_history": self.seed_history, "rng_state": self.rng.bit_generator.state}

    def restore_sampler_state(self, state: Mapping[str, Any]) -> None:
        if state["split"] != self.split or int(state["worker_index"]) != self.worker_index:
            raise ValueError("Sampler state does not belong to this worker")
        self.episode_index = int(state["episode_index"])
        self.seed_history = [int(v) for v in state["seed_history"]]
        self.rng.bit_generator.state = state["rng_state"]


def make_wrapped_env(split: str, density: float, beta_c: float, worker_index: int = 0, run_seed: int = 0,
                     horizon: int = 1000, use_render: bool = False, store_map: bool = False) -> gym.Env:
    """Create one independent headless MetaDrive engine in the calling process."""
    from metadrive.envs.metadrive_env import MetaDriveEnv

    raw = MetaDriveEnv(project_env_config(split, density, horizon, use_render, store_map))
    assert_resolved_contract(raw)
    wrapped = ScenarioSeedWrapper(raw, split=split, worker_index=worker_index, run_seed=run_seed)
    return SafetyRewardWrapper(wrapped, beta_c=beta_c)


def make_env_factory(**kwargs: Any) -> Callable[[], gym.Env]:
    """Picklable constructor for SubprocVecEnv workers; no engines are made in the parent."""
    return functools.partial(make_wrapped_env, **kwargs)
