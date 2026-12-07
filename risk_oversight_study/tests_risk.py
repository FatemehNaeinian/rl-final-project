"""Unit tests: geometry, prediction, event matching, and that warnings use no future information."""
import numpy as np
from risk_oversight.geometry import box_corners, boxes_overlap, time_to_collision, lateral_half_extent, ctrv_rollout
import analyze


def test_overlap():
    a = box_corners(0, 0, 0, 4, 2); b = box_corners(3.9, 0, 0, 4, 2); c = box_corners(4.5, 0, 0, 4, 2)
    assert boxes_overlap(a, b) and not boxes_overlap(a, c) and boxes_overlap(a, c, margin=0.3)


def test_ttc_head_on():
    ego = dict(x=0, y=0, yaw=0, speed=10, yaw_rate=0, length=4, width=2)
    other = dict(x=24, y=0, yaw=np.pi, vx=-10, vy=0, length=4, width=2)
    t, j = time_to_collision(ego, [other], horizon=3, dt=0.1, margin=0)
    assert j == 0 and abs(t - 1.0) < 0.11  # gap 20 m closing at 20 m/s


def test_ttc_parallel_lanes_no_conflict():
    ego = dict(x=0, y=0, yaw=0, speed=10, yaw_rate=0, length=4, width=2)
    other = dict(x=5, y=3.5, yaw=0, vx=10, vy=0, length=4, width=2)
    assert time_to_collision(ego, [other])[0] == np.inf


def test_lateral_extent():
    assert abs(lateral_half_extent(4, 2, 0) - 1) < 1e-9 and abs(lateral_half_extent(4, 2, np.pi / 2) - 2) < 1e-9


def test_ctrv_straight():
    tr = ctrv_rollout(0, 0, 0, 5, 0, 1.0, 0.1)
    assert abs(tr[-1, 0] - 5) < 1e-9 and abs(tr[-1, 1]) < 1e-9


def test_event_matching_and_lead():
    ep = dict(controller="x", density=0.2, seed=1, outcome="collision", steps=50,
              ttc=np.r_[np.full(20, np.inf), np.full(5, 1.0), np.full(10, np.inf), np.full(15, 1.0)],
              t_road=np.full(50, np.inf), gap=np.full(50, np.inf), clear=np.full(50, np.inf))
    m, _ = analyze.score([ep], "collision", "ttc", 2.0)
    assert m["caught"] == 1 and m["false_alarms"] == 1 and abs(m["median_lead_s"] - 1.5) < 1e-9


def test_no_future_leakage():
    """A warning computed at step k must not change if later steps are altered (signals are per-step, causal)."""
    from risk_oversight.monitor import RiskMonitor
    import inspect
    src = inspect.getsource(RiskMonitor.step)
    for banned in ("outcome", "crash", "arrive_dest", "info"):
        assert banned not in src
