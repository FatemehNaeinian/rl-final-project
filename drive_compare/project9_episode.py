"""Measure one native episode. Analyze post-step simulator flags even when they do not terminate."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from controller import rectangle_gap
from project9_policy import HORIZON, INTERVAL, TeamMPPI
from run import nearby_vehicles
from shared_benchmark import scenario_signature


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def measure(env, seed, density, candidate, split, out, fingerprint):
    env.reset(seed=seed)
    v = env.agent
    assert env.current_seed == seed and env.current_map.config["config"] == 3
    signature = scenario_signature(env)
    policy = TeamMPPI(env, candidate)
    initial_pose = [*map(float,v.position),float(v.heading_theta),float(v.speed)]
    fixed_config = asdict(policy.optimizer.cfg)
    horizon = env.config["horizon"]
    route_length = float(v.navigation.total_length)
    initial_progress = float(v.navigation.route_completion)
    path_length = 0.0
    previous = np.array(v.position)
    progress = [initial_progress]
    fields = ("x", "y", "speed_m_s", "steering", "throttle_brake", "route_completion", "cost", "reward",
              "crash", "crash_vehicle", "out_of_road", "active_nearby", "min_gap_m", "rollout_ms", "control_ms","yaw")
    rows = []
    for step in range(1, horizon+1):
        action = policy.act()
        if not np.isfinite(action).all() or np.any(np.abs(action) > 1.000001):
            raise ValueError(f"Invalid MPPI action {action}")
        _, reward, terminated, truncated, info = env.step(action)
        position = np.array(v.position)
        path_length += float(np.linalg.norm(position - previous))
        previous = position
        progress.append(float(info["route_completion"]))
        nearby = nearby_vehicles(env)
        gap = rectangle_gap(np.array([[*position, v.heading_theta, v.speed]]),
                            nearby, v.LENGTH, v.WIDTH).min() if len(nearby) else np.nan
        # The native vehicles property also includes spawned, trigger-pending vehicles.
        active = len(nearby)
        rows.append((*position, v.speed, *action, progress[-1], info["cost"], reward, info["crash"],
                     info["crash_vehicle"], info["out_of_road"], active, gap,
                     policy.optimizer.last_rollout_ms, policy.control_ms, v.heading_theta))
        if terminated or truncated:
            break
    data = dict(zip(fields, np.array(rows).T))
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **data)
    tmp.replace(path.with_suffix(".npz"))
    stalled = False
    if step >= 100:
        slow = np.lib.stride_tricks.sliding_window_view(data["speed_m_s"], 100).max(axis=1) <= 1/3.6
        stalled = bool(np.any(slow & (np.subtract(progress[100:], progress[:-100]) < 0.005)))
    goal = bool(info["arrive_dest"])
    crash = bool(data["crash"].any())
    gaps = data["min_gap_m"][np.isfinite(data["min_gap_m"])]
    expired = step == horizon and not (goal or crash or data["out_of_road"][-1])
    # A stall at any earlier time is distinct from a persistent terminal stall.
    terminal_stall = bool(expired and data["speed_m_s"][-100:].max()<=1/3.6 and progress[-1]-progress[-101]<.005)
    atomic_json(path, dict(
        fingerprint=fingerprint, split=split, seed=seed, density=density, speed=candidate.speed,
        scenario=signature, config=fixed_config, candidate=asdict(candidate), initial_pose=initial_pose,
        episode_limit=horizon, terminal_stall=terminal_stall, mean_speed=float(data["speed_m_s"].mean()),
        control_max_ms=float(data["control_ms"].max()), control_over_pct=100*float((data["control_ms"]>100).mean()),
        steps=step, seconds=step*INTERVAL, goal=goal, collision_free_goal=goal and not crash,
        crash=crash, vehicle_collision=bool(data["crash_vehicle"].any()),
        collision_steps=int(data["crash"].sum()), vehicle_collision_steps=int(data["crash_vehicle"].sum()),
        road_departure=bool(data["out_of_road"].any()), stalled=stalled, timeout=expired,
        timeout_progress=expired and progress[-1]-progress[-101]>=0.005, reached_cap=step==horizon,
        terminated=bool(terminated), truncated=bool(truncated),
        cost=float(data["cost"].sum()), reward=float(data["reward"].sum()),
        completion=progress[-1], path_m=path_length, route_length_m=route_length,
        path_efficiency=(progress[-1]-initial_progress)*route_length/path_length if path_length>0 else None,
        min_gap_m=float(gaps.min()) if len(gaps) else None, mean_active=float(data["active_nearby"].mean()),
        max_active=int(data["active_nearby"].max()),
        control_mean_ms=float(data["control_ms"].mean()), control_p95_ms=float(np.percentile(data["control_ms"],95)),
        rollout_mean_ms=float(data["rollout_ms"].mean()), rollout_p95_ms=float(np.percentile(data["rollout_ms"],95)),
    ))
