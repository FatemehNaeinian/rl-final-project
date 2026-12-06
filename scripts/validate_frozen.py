"""Validation-only runner. Frozen policy, three road blocks, four densities, seeds 800..899."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

import os
import hashlib
import sys

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "drive_compare")]

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
from project9_episode import measure
from project9_policy import team_env
from frozen_policy import FREEZE, POLICY
import numpy as np


OUTPUT = HERE / "results" / "val" / "end"
DENS = (0.0, 0.05, 0.10, 0.20)
FROZEN_FILES = ("controllers/mppi.py", "run.py", "project9_policy.py", "project9_episode.py",
                "shared_benchmark.py", "vehicle_params.json")


def identity():
    files = [HERE / "drive_compare" / name for name in FROZEN_FILES]
    files.append(HERE / "results/reproduction/study.py.txt")
    return hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest()


SEEDS = range(800, 900)
SELECTION_SEEDS = tuple(range(800, 900, 11))


def location(seed, density):
    return OUTPUT / "records" / f"d{density:.2f}" / f"s{seed}.json"


def verify(seed, density):
    p = location(seed, density)
    r = json.loads(p.read_text())
    assert r["candidate"] == asdict(POLICY) and r["fingerprint"] == FREEZE["fingerprint"]
    assert (r["seed"], r["density"], r["split"], r["episode_limit"]) == (seed, density, "validation", 1000)
    assert r["config"]["target_speed"] == POLICY.speed and r["config"]["horizon"] == POLICY.horizon
    assert r["config"]["samples"] == POLICY.samples and 0 < r["steps"] <= 1000
    with np.load(p.with_suffix(".npz")) as tr:
        assert all(len(tr[k]) == r["steps"] for k in tr.files)
        assert np.isfinite(tr["control_ms"]).all() and np.isfinite(tr["x"]).all()
        assert np.isclose(tr["route_completion"][-1], r["completion"])
        assert r["vehicle_collision"] == bool(tr["crash_vehicle"].any())
        assert r["road_departure"] == bool(tr["out_of_road"].any())
        assert r["crash"] == bool(tr["crash"].any())
        assert r["collision_free_goal"] == (r["goal"] and not r["crash"])
    return r


def evaluate(seed, density):
    assert seed in SEEDS and density in DENS and identity() == FREEZE["fingerprint"]
    env = team_env("validation", density, horizon=1000)
    try:
        measure(env, seed, density, POLICY, "validation", location(seed, density), FREEZE["fingerprint"])
    finally:
        env.close()
    verify(seed, density)


def csv_file(name, rows):
    p = OUTPUT / name
    tmp = p.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    assert identity() == FREEZE["fingerprint"]
    pending = []
    for s, d in product(SEEDS, DENS):
        p = location(s, d)
        if p.is_file() and p.with_suffix(".npz").is_file():
            verify(s, d)
        else:
            pending.append((s, d))
    print(f"Verified {400-len(pending)} existing cases. Running {len(pending)} missing cases.", flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            tasks = [pool.submit(evaluate, s, d) for s, d in pending]
            for i, task in enumerate(as_completed(tasks), 1):
                task.result()
                if i % 10 == 0 or i == len(tasks):
                    print(f"{i}/{len(tasks)} new episodes verified", flush=True)

    episodes, summaries = [], []
    for d in DENS:
        rows, timings = [], []
        for s in SEEDS:
            row = verify(s, d)
            rows.append(row)
            p = location(s, d)
            with np.load(p.with_suffix(".npz")) as trace:
                timings.append(trace["control_ms"])
            scalar = {k: v for k, v in row.items() if not isinstance(v, (list, dict))}
            episodes.append(dict(**scalar, used_for_selection=s in SELECTION_SEEDS,
                                 record=p.relative_to(OUTPUT).as_posix()))
        ms = np.concatenate(timings)
        wins = [r for r in rows if r["collision_free_goal"]]
        summaries.append(dict(density=d, episodes=len(rows), collision_free_goals=len(wins),
                              vehicle_collisions=sum(r["vehicle_collision"] for r in rows),
                              any_collision=sum(r["crash"] for r in rows),
                              road_departures=sum(r["road_departure"] for r in rows),
                              timeouts=sum(r["timeout"] for r in rows), stalls=sum(r["stalled"] for r in rows),
                              mean_completion=np.mean([r["completion"] for r in rows]),
                              mean_speed_m_s=np.mean([r["mean_speed"] for r in rows]),
                              mean_successful_time_s=np.mean([r["seconds"] for r in wins]) if wins else None,
                              control_mean_ms=ms.mean(), control_p95_ms=np.percentile(ms,95),
                              control_max_ms=ms.max(), control_over_100_pct=100*np.mean(ms>100)))
    csv_file("mppi.csv", episodes)
    csv_file("by_density.csv", summaries)
    print(summaries, flush=True)


if __name__ == "__main__":
    main()
