"""MetaDrive environment configuration shared by every controller (the team protocol of 2026-12-02).

Every controller (MPC and the baselines) must build its environment through `make_env` so that the
map, traffic, termination rules, control period and seed splits are identical.

Scenario: MetaDriveEnv's procedurally generated maps (3 random blocks: curves, intersections, roundabouts,
ramps, ...; 3 lanes of 3.5 m, MetaDrive's defaults), with no accident obstacles, so moving vehicles are the main
extra challenge. The seed decides the map, the route and how traffic is spawned; with `random_traffic=False` the
same seed gives the same map and initial traffic for every controller (matched scenarios). MetaDrive is pinned to
commit fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1 (0.4.3).

Termination, keeping MetaDrive's own rules:
  collisions="end" (default, the primary protocol): MetaDrive's defaults. The episode ends at the destination, on
      leaving the road (including touching a solid line), on any collision, or at the 1000-step limit.
  collisions="continue" (secondary analysis): a collision with a vehicle or object is recorded but does not end
      the episode, so reaching the destination and reaching it collision-free can differ.
"""
from __future__ import annotations

import logging

from metadrive.envs import MetaDriveEnv

# ---- control period ----------------------------------------------------------------------------------
PHYSICS_DT = 0.02
DECISION_REPEAT = 5
DT = PHYSICS_DT * DECISION_REPEAT  # 0.1 s per env.step(): the real-time budget for one decision

# ---- traffic densities (0 = route-following control experiment without traffic) -------------------------------
DENSITIES = {"zero": 0.0, "low": 0.05, "medium": 0.10, "high": 0.20}

# ---- seed splits (team protocol) ----------------------------------------------------------------------------
# MetaDrive only accepts seeds inside [start_seed, start_seed + num_scenarios), so each split has its own range.
SPLITS = {
    "train": (0, 800),  # PPO training
    "val": (800, 900),  # validation: PPO checkpoints, MPC/MPPI tuning
    "bench": (1000, 1100),  # earlier development benchmark and diagnostics
    "test": (2000, 2100),  # final held-out evaluation; never used for tuning
    # used for the MPC before the team protocol (both inside the PPO training range, which does not matter for an
    # untrained controller): MPC tuning, and the first held-out evaluation
    "dev": (200, 300),
    "test_prev": (0, 100),
}

COLLISION_RULES = ("end", "continue")

HORIZON = 1000  # steps per episode (100 s), MetaDriveEnv's default


def quiet_metadrive_config(**overrides) -> dict:
    cfg = dict(
        use_render=False,
        log_level=logging.WARNING,
        physics_world_step_size=PHYSICS_DT,
        decision_repeat=DECISION_REPEAT,
    )
    cfg.update(overrides)
    return cfg


def env_config(density: float | str = "medium", split: str = "test", collisions: str = "end", **overrides) -> dict:
    if isinstance(density, str):
        density = DENSITIES[density]
    if collisions not in COLLISION_RULES:
        raise ValueError(f"collisions must be one of {COLLISION_RULES}, got {collisions!r}")
    start, end = SPLITS[split]
    # every setting the team protocol fixes is written out (values = MetaDrive 0.4.3's defaults where one exists)
    cfg = quiet_metadrive_config(
        map=3,  # 3 procedurally generated blocks
        map_config=dict(lane_num=3, lane_width=3.5),
        accident_prob=0.0,  # no artificially generated accident obstacles
        traffic_density=density,
        traffic_mode="trigger",
        random_traffic=False,
        start_seed=start,
        num_scenarios=end - start,
        horizon=HORIZON,
        vehicle_config=dict(vehicle_model="default"),  # its engine/brake forces are drawn per scenario seed
        # termination: MetaDrive's own rules
        out_of_road_done=True,
        on_continuous_line_done=True,
        out_of_route_done=False,
        crash_vehicle_done=True,
        crash_object_done=True,
    )
    if collisions == "continue":  # secondary analysis: collisions recorded, not terminal
        cfg.update(crash_vehicle_done=False, crash_object_done=False)
    cfg.update(overrides)
    return cfg


def make_env(density: float | str = "medium", split: str = "test", collisions: str = "end",
             **overrides) -> MetaDriveEnv:
    """Raw MetaDrive env. Wrap with `drive_compare.obs.StructuredObsWrapper` for the controller interface."""
    return MetaDriveEnv(env_config(density, split, collisions, **overrides))


def split_seeds(split: str, n: int | None = None) -> list[int]:
    start, end = SPLITS[split]
    seeds = list(range(start, end))
    return seeds if n is None else seeds[:n]
