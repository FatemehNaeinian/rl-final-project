from ppo.metrics import StallDetector, aggregate_episodes, wilson_interval


def test_stall_requires_100_speed_samples_and_100_transitions():
    detector = StallDetector(0.0)
    for _ in range(99):
        assert not detector.update(1.0, 0.0)
    assert detector.update(1.0, 0.004)
    assert detector.ever_stalled


def test_wilson_and_aggregation_denominators():
    lo, hi = wilson_interval(5, 10)
    assert lo < 0.5 < hi
    summary = aggregate_episodes([
        {"destination_success": True, "collision_free_success": True, "crash_vehicle": False,
         "out_of_road": False, "timeout": False, "stalled": False, "duration_s": 2, "route_completion": 1,
         "safety_cost": 0, "mean_speed_km_h": 3, "controller_latencies_ms": [1]},
        {"destination_success": False, "collision_free_success": False, "crash_vehicle": True,
         "out_of_road": False, "timeout": False, "stalled": False, "duration_s": 2, "route_completion": .2,
         "safety_cost": 1, "mean_speed_km_h": 1, "controller_latencies_ms": [2]},
    ])
    assert summary["episodes"] == 2
    assert summary["collision_free_success"]["count"] == 1
    assert summary["collision_free_success"]["rate"] == .5
