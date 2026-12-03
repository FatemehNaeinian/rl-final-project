"""Behavioural checks of the MPC controller in controlled situations with a known correct answer.

The 'world' here is the MPC's own vehicle model on a straight 3-lane road, so these tests check the optimizer
and cost logic in isolation (no model mismatch, no MetaDrive). Run:  pytest -q tests/test_mpc.py
"""
import numpy as np
import pytest

from drive_compare.controllers.mpc import MPCController
from drive_compare.metrics import clearance
from drive_compare.state import Route, WorldState, wrap_angle
from drive_compare.vehicle_model import load_params, step

P = load_params()
LANE_W = 3.5


def straight_route(length=200.0):
    s = np.arange(0.0, length, 0.5)
    pts = np.column_stack([s, np.zeros_like(s), np.zeros_like(s)])
    # ego drives in the middle lane: one lane to the left, one to the right
    return Route(points=pts, s=s, lane_width=LANE_W, turn="straight", lat_min=-1.5 * LANE_W, lat_max=1.5 * LANE_W)


def world(x, route, traffic=()):
    """WorldState from model state x and traffic rows (x, y, yaw, speed)."""
    s, lat, ryaw, _ = route.project(x[:2])
    t = np.array(traffic, dtype=float).reshape(-1, 4)
    return WorldState(
        t=0.0, x=x[0], y=x[1], yaw=x[2], v=x[3], steer_prev=x[4], length=P.length, width=P.width, s=s,
        lateral=lat, heading_error=wrap_angle(x[2] - ryaw), route=route, traffic_xy=t[:, :2],
        traffic_vel=np.column_stack([t[:, 3] * np.cos(t[:, 2]), t[:, 3] * np.sin(t[:, 2])]),
        traffic_yaw=t[:, 2], traffic_speed=t[:, 3], traffic_length=np.full(len(t), 4.5),
        traffic_width=np.full(len(t), 1.85))


def simulate(x0, traffic, steps, ctrl=None, u_guess=None):
    """Closed loop on the model. Traffic moves at constant velocity (exactly what the MPC predicts)."""
    route = straight_route()
    ctrl = ctrl or MPCController()
    x = np.asarray(x0, dtype=float)
    traffic = [list(r) for r in traffic]
    ctrl.reset(None, world(x, route, traffic))
    if u_guess is not None:
        ctrl.U_guess = np.tile(u_guess, (ctrl.w.horizon, 1))
    xs, us, clear = [x], [], []
    for _ in range(steps):
        ws = world(x, route, traffic)
        clear.append(clearance(ws))
        u = ctrl.act(None, ws)
        x = step(P, x, u)
        for r in traffic:
            r[0] += r[3] * np.cos(r[2]) * P.dt
            r[1] += r[3] * np.sin(r[2]) * P.dt
        xs.append(x)
        us.append(u)
    return np.array(xs), np.array(us), np.array(clear), ctrl


def test_drives_off_from_standstill_after_braking():
    """Stopped, previous plan was full braking, road is clear: the car must pull away.

    Guards against the zero-gradient trap of the speed clamp (v' = max(v + a*dt, 0)) at standstill.
    """
    xs, us, _, _ = simulate([0, 0, 0, 0.0, 0], [], steps=40, u_guess=[0.0, -1.0])
    assert xs[-1, 3] > 3.0, f"still stuck: final speed {xs[-1, 3]:.2f} m/s"


def test_tracks_route_and_target_speed():
    xs, _, _, ctrl = simulate([0, 1.0, 0.1, 5.0, 0], [], steps=80)
    assert abs(xs[-1, 1]) < 0.3  # converged back onto the lane centre
    assert xs[-1, 3] == pytest.approx(ctrl.w.target_speed, abs=0.5)


def test_stops_behind_stalled_car():
    """A car is stopped in the ego lane 30 m ahead, with the other lanes blocked too: stop, don't crash."""
    blocked = [(40.0, 0.0, 0.0, 0.0), (40.0, LANE_W, 0.0, 0.0), (40.0, -LANE_W, 0.0, 0.0)]
    xs, _, clear, _ = simulate([10, 0, 0, 8.0, 0], blocked, steps=80)
    assert clear.min() > 0.5, f"min clearance {clear.min():.2f} m"
    assert xs[-1, 3] < 0.5  # came to a stop


def test_yields_to_crossing_car():
    """A car crosses the ego's path at a right angle, timed to collide if the ego keeps its speed."""
    # ego reaches x=40 in ~3.75 s at 8 m/s; the crossing car reaches y=0 at the same time
    crossing = [(40.0, -30.0, np.pi / 2, 8.0)]
    _, _, clear, _ = simulate([10, 0, 0, 8.0, 0], crossing, steps=80)
    assert clear.min() > 0.5, f"min clearance {clear.min():.2f} m"


def test_solution_respects_model_and_bounds():
    route = straight_route()
    ctrl = MPCController()
    x = np.array([0, 0.5, 0.05, 6.0, 0.1])
    ws = world(x, route, [(25.0, 0.0, 0.0, 2.0)])
    ctrl.reset(None, ws)
    ctrl.act(None, ws)
    U = np.array(ctrl.opti.debug.value(ctrl.U)).T
    X = np.array(ctrl.opti.debug.value(ctrl.X)).T
    assert np.all(np.abs(U) <= 1 + 1e-6)
    np.testing.assert_allclose(X[0], x, atol=1e-6)
    for k in range(len(U)):  # dynamics constraints hold along the plan
        np.testing.assert_allclose(X[k + 1], step(P, X[k], U[k], smooth=ctrl.smooth), atol=1e-4)


def test_smooth_model_matches_exact_model_away_from_kinks():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(-5, 5, 200), rng.uniform(-5, 5, 200), rng.uniform(-3, 3, 200),
                         rng.uniform(2, 20, 200), rng.uniform(-1, 1, 200)])
    U = np.column_stack([rng.uniform(-1, 1, 200), rng.choice([-1, 1], 200) * rng.uniform(0.2, 1, 200)])
    np.testing.assert_allclose(step(P, X, U, smooth=0.02), step(P, X, U), atol=1e-3)


def test_heading_wrap_at_pi():
    """Driving west, the simulator may report the same heading as +pi or -pi on consecutive steps. The MPC must
    treat both the same: its warm start once stayed 2*pi away, IPOPT failed, and the car steered off a straight
    road (test seeds 80 and 95 without traffic)."""
    s = np.arange(0.0, 200.0, 0.5)
    route = Route(points=np.column_stack([-s, np.zeros_like(s), np.full_like(s, np.pi)]), s=s, lane_width=LANE_W,
                  turn="straight", lat_min=-1.5 * LANE_W, lat_max=1.5 * LANE_W)
    ctrl = MPCController()
    x = np.array([0.0, 0.0, np.pi - 1e-3, 8.0, 0.0])
    ctrl.reset(None, world(x, route))
    steer = []
    for k in range(40):
        x = x.copy()
        x[2] = x[2] % (2 * np.pi) - (2 * np.pi if k % 2 else 0.0)  # same heading, alternating representation
        u = ctrl.act(None, world(x, route))
        steer.append(u[0])
        x = step(P, x, u)
    assert np.max(np.abs(steer)) < 0.2, f"max |steer| {np.max(np.abs(steer)):.2f}"
    assert abs(x[1]) < 0.3 and x[3] == pytest.approx(ctrl.w.target_speed, abs=0.5)


def test_stops_before_stop_line():
    """A required stop (WorldState.stop_s, used by the city benchmark) 30 m ahead at 8 m/s: the car comes to rest
    about stop_standoff before the line and never crosses it."""
    route = straight_route()
    ctrl = MPCController()
    x = np.array([0.0, 0.0, 0.0, 8.0, 0.0])
    stop_s = 30.0
    xs = []
    for k in range(100):
        ws = world(x, route)
        ws.stop_s = stop_s
        if k == 0:
            ctrl.reset(None, ws)
        x = step(P, x, ctrl.act(None, ws))
        xs.append(x[0])
    assert max(xs) < stop_s, f"crossed the stop line: {max(xs):.2f} m"
    assert x[3] < 0.3 and x[0] > stop_s - ctrl.w.stop_standoff - 1.5, f"rest at {x[0]:.2f} m, speed {x[3]:.2f}"


def _city_pedestrian_run(ped, steps=220):
    """City setting (drive_compare.city): single 3.7 m lane, pedestrians with the hinge cost."""
    from drive_compare.city import CITY_WEIGHTS, PEDESTRIAN_COST
    from drive_compare.controllers.predictive import CostWeights
    s = np.arange(0.0, 200.0, 0.65)
    route = Route(points=np.column_stack([s, np.zeros_like(s), np.zeros_like(s)]), s=s, lane_width=3.7,
                  turn="straight", lat_min=-1.85, lat_max=1.85)
    ctrl = MPCController(CostWeights(target_speed=4.0, **CITY_WEIGHTS), actor_costs=True)
    x, p, clear = np.array([0.0, 0.0, 0.0, 4.0, 0.0]), list(ped), []
    for k in range(steps):
        ws = world(x, route, [tuple(p)])
        ws.traffic_length[:] = 0.7
        ws.traffic_width[:] = 0.7
        ws.traffic_weight = np.array([PEDESTRIAN_COST["weight"]])
        ws.traffic_hinge = np.array([1.0])
        ws.traffic_margin_long = np.array([PEDESTRIAN_COST["margin_long"]])
        ws.traffic_margin_lat = np.array([PEDESTRIAN_COST["margin_lat"]])
        if k == 0:
            ctrl.reset(None, ws)
        clear.append(clearance(ws))
        x = step(P, x, ctrl.act(None, ws))
        p[0] += p[3] * np.cos(p[2]) * P.dt
        p[1] += p[3] * np.sin(p[2]) * P.dt
    return x, min(clear)


def test_passes_pedestrian_standing_at_lane_edge():
    """With the Gaussian car cost the MPC stopped short of a standing pedestrian forever; the hinge lets it pass."""
    x, clear = _city_pedestrian_run((25.0, 1.7, 0.0, 0.0))
    assert x[0] > 35.0 and clear > 0.3, f"x {x[0]:.1f} m, clearance {clear:.2f} m"


def test_yields_to_pedestrian_crossing():
    x, clear = _city_pedestrian_run((25.0, -8.1, np.pi / 2, 1.3))  # in the car's path when it arrives
    assert clear > 0.2, f"clearance {clear:.2f} m"
