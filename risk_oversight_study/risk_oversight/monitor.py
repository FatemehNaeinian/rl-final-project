"""Observational risk monitor. It reads only the CURRENT simulator state and never changes the action.

Supervisor input contract (identical for every controller):
  * ego: position, heading, speed, yaw rate from the last two headings, length, width
  * other vehicles within SENSE_RADIUS: position, heading, velocity, length, width (current values only)
  * the route's reference lane geometry (lateral position, lane width, drivable lateral range)
This is a privileged-state supervisor: it uses exact simulator states, not sensor estimates.
"""
import math
import time

import numpy as np

from .geometry import ctrv_rollout, gap_nearest, lateral_half_extent, time_to_collision

SENSE_RADIUS = 50.0


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class RiskMonitor:
    def __init__(self, dt=0.1, collision_horizon=None, road_horizon=2.0, margin=0.3):
        import os
        if collision_horizon is None:
            collision_horizon = float(os.environ.get("RISK_TTC_HORIZON", "3.0"))
        self.dt, self.ch, self.rh, self.margin = dt, collision_horizon, road_horizon, margin
        self.prev_yaw = None

    def reset(self):
        self.prev_yaw = None

    # ---- state extraction (current values only) ----
    def _ego(self, v):
        yaw = float(v.heading_theta)
        yaw_rate = 0.0 if self.prev_yaw is None else wrap(yaw - self.prev_yaw) / self.dt
        self.prev_yaw = yaw
        x, y = map(float, v.position)
        return dict(x=x, y=y, yaw=yaw, speed=float(v.speed), yaw_rate=yaw_rate,
                    length=float(v.LENGTH), width=float(v.WIDTH))

    @staticmethod
    def _others(env, ego_obj, ego):
        from metadrive.component.vehicle.base_vehicle import BaseVehicle
        out = []
        for obj in env.engine.get_objects(lambda o: isinstance(o, BaseVehicle)).values():
            if obj is ego_obj:
                continue
            x, y = map(float, obj.position)
            if math.hypot(x - ego["x"], y - ego["y"]) > SENSE_RADIUS:
                continue
            vx, vy = map(float, obj.velocity)
            out.append(dict(x=x, y=y, yaw=float(obj.heading_theta), vx=vx, vy=vy,
                            length=float(obj.LENGTH), width=float(obj.WIDTH)))
        return out

    def _road_clearance(self, v, env, x, y, yaw, ego):
        nav = v.navigation
        if nav is None or nav.current_ref_lanes is None:
            return np.inf
        lane = nav.current_ref_lanes[0]
        lon, lat = lane.local_coordinates((x, y))
        left = lat + nav.get_current_lane_width() / 2
        right = nav.get_current_lateral_range((x, y), env.engine) - left
        rel = wrap(yaw - lane.heading_theta_at(lon))
        return min(left, right) - lateral_half_extent(ego["length"], ego["width"], rel)

    def step(self, env):
        """Compute all risk signals for the current instant. Returns a dict of raw signals."""
        t0 = time.perf_counter()
        v = env.agent
        ego = self._ego(v)
        others = self._others(env, v, ego)
        ttc, _ = time_to_collision(ego, others, self.ch, self.dt, self.margin)
        # road: current clearance and first predicted time the footprint leaves the drivable band
        clear_now = self._road_clearance(v, env, ego["x"], ego["y"], ego["yaw"], ego)
        t_road = 0.0 if clear_now < 0 else np.inf
        if t_road > 0:
            traj = ctrv_rollout(ego["x"], ego["y"], ego["yaw"], ego["speed"], ego["yaw_rate"], self.rh, self.dt)
            for k, (px, py, pyaw) in enumerate(traj):
                if self._road_clearance(v, env, px, py, pyaw, ego) < 0:
                    t_road = (k + 1) * self.dt
                    break
        return dict(ttc=ttc, t_road=t_road, gap=gap_nearest(ego, others), clear_now=clear_now,
                    speed=ego["speed"], n_near=len(others), monitor_ms=(time.perf_counter() - t0) * 1000)
