"""Run our MPC in the team's shared city benchmark (Team_City_Map: team_city.py / run_town.py).

  cd Team_City_Map
  python team_city.py --seed 0 --uneven --stall-seconds 180 --controller drive_compare.city:act --output results/mpc/seed0

The benchmark calls act(state) once per 0.1 s step with a dict (see its README). This module turns that dict into our
WorldState and calls the MPCController (same model, horizon, weights and solver as on the procedural maps). What
differs from MetaDriveEnv, and how it is handled here (settings chosen on the README's practice seeds, never on the
comparison scenario route 0 / traffic 0):

  * The reference is a moving window of route samples 0.65 m apart: a Route is rebuilt every step.
  * Every road is a single 3.7 m lane, touching a line is allowed, and "out of road" means the car's centre left every
    lane. The road band is the lane with a -0.25 m margin, i.e. the body may cross the line by 0.25 m. With the 0.8 m
    kept from solid lines on the procedural maps, the car got stuck just outside the narrow band in tight (4 m) turns.
  * A required stop (red light, stop sign, junction queue, pedestrians, school bus) arrives as a stop line. Its arc
    length is passed as WorldState.stop_s and the desired speed tapers to zero, so the car rests 2 m before the line.
    (A virtual obstacle stopped it ~11 m short: the town only lets a car request a junction from within 10 m.)
  * The shared speed limit (zones, tight turns) caps the 8 m/s target speed.
  * Traffic, pedestrians, parked cars and barriers are in `nearby`, predicted at constant velocity, with three changes
    to the safety cost, each fixing a stall or collision seen on practice seeds:
      - Ellipse size accounts for the relative heading (the ego's extent projected on the actor's axes). Sizing along
        the actor's heading only put the ego's 4.5 m length across our lane for an actor facing across it.
      - Pedestrians (footprint <= 1 m; the town reports 0.7 m) are round: their region is aligned with the ego, with
        1.0 m ahead/behind and 0.8 m to the side. Stationary or slow vehicles (< 1 m/s) keep 2.0 m / 0.5 m.
      - Pedestrians and slow vehicles get a hinge cost (zero outside a squarer power-4 region, weight 2000) instead
        of the Gaussian: the Gaussian's long tail made the MPC stop short of anything that does not move away.
        Moving vehicles keep the Gaussian (weight 200, 2.0 m / 0.8 m margins) of the procedural maps.
"""
from __future__ import annotations

import numpy as np

from .controllers.mpc import MPCController
from .controllers.predictive import CostWeights
from .state import SENSE_RADIUS, Route, WorldState, wrap_angle

LANE_WIDTH = 3.7  # m, the city's PointLane width
CITY_WEIGHTS = dict(road_margin=-0.25)  # everything else: the MPC's defaults
MAX_TARGET_SPEED = 8.0  # m/s, as on the procedural maps; the city's speed limit lowers it
PEDESTRIAN_SIZE = 1.0  # m: actors no longer or wider than this are pedestrians
SLOW_SPEED = 1.0  # m/s: vehicles slower than this get the hinge cost
PEDESTRIAN_COST = dict(weight=2000.0, margin_long=1.0, margin_lat=0.8)  # hinge; region aligned with the ego
SLOW_VEHICLE_COST = dict(weight=2000.0, margin_long=2.0, margin_lat=0.5)  # hinge

# built once per process, at import (the benchmark imports the callback before its timed loop)
_ctrl = MPCController(CostWeights(**CITY_WEIGHTS), actor_costs=True)
_last_action = np.zeros(2)


def _route(reference: np.ndarray) -> Route:
    pts = np.asarray(reference[:, :3], dtype=float)
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    return Route(points=pts, s=s, lane_width=LANE_WIDTH, turn="straight",
                 lat_min=-LANE_WIDTH / 2, lat_max=LANE_WIDTH / 2)


def _actor_costs(pedestrian: np.ndarray, speed: np.ndarray) -> dict:
    w = CostWeights(**CITY_WEIGHTS)
    slow = ~pedestrian & (speed < SLOW_SPEED)

    def pick(key, default):
        return np.select([pedestrian, slow], [PEDESTRIAN_COST[key], SLOW_VEHICLE_COST[key]], default)

    return dict(traffic_weight=pick("weight", w.w_proximity), traffic_hinge=(pedestrian | slow).astype(float),
                traffic_margin_long=pick("margin_long", w.margin_long),
                traffic_margin_lat=pick("margin_lat", w.margin_lat))


def world_state(state: dict, steer_prev: float) -> WorldState:
    x, y, yaw, v = (float(a) for a in state["ego"])
    route = _route(np.asarray(state["reference"], dtype=float))
    s, lateral, route_yaw, _ = route.project((x, y))
    car = state["vehicle"]
    L_e, W_e = float(car["ego_length"]), float(car["ego_width"])

    nearby = np.asarray(state["nearby"], dtype=float).reshape(-1, 8)
    nearby = nearby[np.hypot(nearby[:, 0] - x, nearby[:, 1] - y) <= SENSE_RADIUS]
    xy, vel, hdg = nearby[:, 0:2], nearby[:, 2:4], nearby[:, 4]
    length, width = nearby[:, 5], nearby[:, 6]
    pedestrian = (length <= PEDESTRIAN_SIZE) & (width <= PEDESTRIAN_SIZE)
    hdg = np.where(pedestrian, yaw, hdg)  # round actors: region aligned with the ego
    # The MPC sizes a region as (actor + ego length)/2 along the actor's heading. Pass effective sizes L', W' with
    # (L' + L_ego)/2 = L/2 + h_along and (W' + W_ego)/2 = W/2 + h_across, h = the ego's extent projected on the
    # actor's axes (unchanged when the two are aligned).
    rel = wrap_angle(hdg - yaw)
    h_along = 0.5 * (L_e * np.abs(np.cos(rel)) + W_e * np.abs(np.sin(rel)))
    h_across = 0.5 * (L_e * np.abs(np.sin(rel)) + W_e * np.abs(np.cos(rel)))
    length = length + 2 * h_along - L_e
    width = width + 2 * h_across - W_e

    stop_s = None
    if state.get("stop_line") is not None:  # arc length of the route point nearest the stop line
        stop = np.asarray(state["stop_line"][:2], dtype=float)
        stop_s = float(route.s[int(np.argmin(np.linalg.norm(route.points[:, :2] - stop, axis=1)))])
    speed = np.linalg.norm(vel, axis=1)
    return WorldState(
        t=float(state["time"]), x=x, y=y, yaw=yaw, v=v, steer_prev=float(steer_prev), length=L_e, width=W_e,
        s=s, lateral=lateral, heading_error=float(wrap_angle(yaw - route_yaw)), route=route,
        traffic_xy=xy, traffic_vel=vel, traffic_yaw=hdg, traffic_speed=speed, traffic_length=length,
        traffic_width=width, stop_s=stop_s, **_actor_costs(pedestrian, speed))


def act(state: dict):
    """The benchmark's controller callback: returns [steer, throttle_brake] in [-1, 1]."""
    global _last_action
    if int(state["step"]) == 0:
        _last_action = np.zeros(2)
    ws = world_state(state, _last_action[0])
    if int(state["step"]) == 0:
        _ctrl.reset(None, ws)
    _ctrl.w.target_speed = float(min(MAX_TARGET_SPEED, state["speed_limit"]))
    action = np.clip(np.asarray(_ctrl.act(None, ws), dtype=float), -1.0, 1.0)
    _last_action = action
    return action
