"""Team protocol environment and a stateful MPPI adapter. Create one adapter per reset."""
import logging
from time import perf_counter

import numpy as np
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.version import VERSION, asset_version

from controller import MPPIConfig, MPPIController
from run import junction_stop_line, nearby_vehicles, reference_for


TRAFFIC = (0.05, 0.10, 0.20)
SPEEDS = (5.0, 6.5)
INTERVAL = 0.1
HORIZON = 1000


def team_env(split, density):
    if split not in ("validation", "heldout"):
        raise ValueError(split)
    if VERSION != "0.4.3" or asset_version() != VERSION:
        raise RuntimeError("MetaDrive 0.4.3 and its matching assets are required")
    return MetaDriveEnv(dict(
        map=3, map_config=dict(lane_num=3, lane_width=3.5), start_seed=800 if split=="validation" else 2000,
        num_scenarios=100, horizon=HORIZON, physics_world_step_size=0.02, decision_repeat=5,
        traffic_density=density, traffic_mode="trigger", random_traffic=False, accident_prob=0.0,
        discrete_action=False, use_render=False, log_level=logging.ERROR,
        store_map=False,  # Release old geometry between resets. Physics and generation use native defaults.
    ))


class TeamMPPI:
    def __init__(self, env, target_speed):
        v = env.agent
        self.env = env
        self.history = {}
        self.optimizer = MPPIController(MPPIConfig(
            seed=0, dt=INTERVAL, target_speed=target_speed,
            wheelbase=v.FRONT_WHEELBASE + v.REAR_WHEELBASE, max_steering=np.deg2rad(v.max_steering),
            ego_length=v.LENGTH, ego_width=v.WIDTH, acceleration=4*v.config["max_engine_force"]/v.MASS,
        ))

    def act(self):
        start = perf_counter()
        v = self.env.agent
        nearby = nearby_vehicles(self.env, history=self.history)
        stop_line = junction_stop_line(v, nearby)
        action = self.optimizer.act(np.array([*v.position, v.heading_theta, v.speed]),
                                    reference_for(v), nearby, stop_line)
        self.control_ms = (perf_counter() - start) * 1000
        return action
