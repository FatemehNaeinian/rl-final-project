"""Team protocol environment and a stateful MPPI adapter. Create one adapter per reset."""
import logging
from pathlib import Path
import json
from dataclasses import dataclass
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
SPLITS = {"development":200, "validation":800, "previous":2000, "final":3000}
FIT = json.loads(Path(__file__).with_name("vehicle_params.json").read_text())


@dataclass(frozen=True)
class Candidate:
    speed: float = 6.5
    model: str = "simple"
    horizon: int = 40
    samples: int = 128
    legacy: bool = False


class IdentifiedMPPI(MPPIController):
    def predict(self, states, actions):
        # State column 4 carries the steering actually applied on the previous decision.
        p, h = FIT, self.cfg.dt
        next_state = states.copy()
        yaw, v, last = states[:,2], states[:,3], states[:,4]
        next_state[:,0] += h*v*np.cos(yaw)
        next_state[:,1] += h*v*np.sin(yaw)
        rate = v*np.tan(p["k_steer"]*last)/((p["lf"]+p["lr"])*(1+p["k_understeer"]*v*v))
        next_state[:,2] = (yaw+h*rate+np.pi)%(2*np.pi)-np.pi
        b = actions[:,1]
        a = p["c_throttle"]*np.maximum(b,0)+p["c_brake"]*np.minimum(b,0)+p["c_drag"]*v+p["c_const"]
        next_state[:,3] = np.maximum(0,v+h*a)
        next_state[:,4] = actions[:,0]
        return next_state


def team_env(split, density, horizon=HORIZON):
    if VERSION != "0.4.3" or asset_version() != VERSION:
        raise RuntimeError("MetaDrive 0.4.3 and its matching assets are required")
    return MetaDriveEnv(dict(
        map=3, map_config=dict(lane_num=3, lane_width=3.5), start_seed=SPLITS[split],
        random_lane_num=False, random_lane_width=False, random_agent_model=False,
        random_spawn_lane_index=True, vehicle_config=dict(vehicle_model="default", enable_reverse=False),
        out_of_route_done=False, out_of_road_done=True, on_continuous_line_done=True, on_broken_line_done=False,
        crash_vehicle_done=True, crash_object_done=True, crash_human_done=True, truncate_as_terminate=False,
        num_scenarios=100, horizon=horizon, physics_world_step_size=0.02, decision_repeat=5,
        traffic_density=density, traffic_mode="trigger", random_traffic=False, accident_prob=0.0,
        discrete_action=False, use_render=False, log_level=logging.ERROR,
        store_map=False,  # Release old geometry between resets. Physics and generation use native defaults.
    ))


class TeamMPPI:
    def __init__(self, env, candidate):
        v = env.agent
        self.env = env
        self.history = {}
        self.candidate = candidate
        optimizer = {"simple":MPPIController,"identified":IdentifiedMPPI}[candidate.model]
        self.optimizer = optimizer(MPPIConfig(
            seed=0, dt=INTERVAL, target_speed=candidate.speed, samples=candidate.samples, horizon=candidate.horizon,
            wheelbase=v.FRONT_WHEELBASE + v.REAR_WHEELBASE, max_steering=np.deg2rad(v.max_steering),
            ego_length=v.LENGTH, ego_width=v.WIDTH, acceleration=4*v.config["max_engine_force"]/v.MASS,
        ))

    def act(self):
        start = perf_counter()
        v = self.env.agent
        legacy = self.candidate.legacy
        nearby = nearby_vehicles(self.env, radius=60 if legacy else 50, history=self.history, active_only=not legacy)
        stop_line = junction_stop_line(v, nearby)
        ref = reference_for(v)
        state = [*v.position, v.heading_theta, v.speed]
        if self.candidate.model == "identified":
            state.append(self.optimizer.previous_action[0])
        target = self.candidate.speed
        if not legacy:
            # Enforce the curvature cap as a speed reference, with braking lookahead.
            xy = ref[:,:2]
            start_index = np.argmin(np.linalg.norm(xy-v.position,axis=1))
            ds = np.linalg.norm(np.diff(xy[start_index:],axis=0),axis=1)
            turn = np.abs(np.diff(np.unwrap(ref[start_index:,2])))
            valid = ds > .05
            if valid.any():
                distance = np.r_[0.,np.cumsum(ds)[:-1]][valid]
                curvature = turn[valid]/ds[valid]
                target = min(target,float(np.sqrt(1.5/np.maximum(curvature,1e-4)+2*2.5*distance).min()))
        self.optimizer.cfg.target_speed = target
        action = self.optimizer.act(np.array(state), ref, nearby, stop_line)
        self.control_ms = (perf_counter() - start) * 1000
        return action
