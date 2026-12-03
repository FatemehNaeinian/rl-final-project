"""Run the paired MPPI validation and frozen test. Restart with the same output path to resume."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import statistics
import time

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

from project9_episode import atomic_json, measure
from project9_policy import SPEEDS, TRAFFIC, team_env


ROOT = Path(__file__).resolve().parent
VALIDATION_SEEDS = tuple(range(800, 900, 11))
TEST_SEEDS = range(2000, 2100)
SOURCES = ("controller.py", "run.py", "shared_benchmark.py", "project9_policy.py",
           "project9_episode.py", "project9_benchmark.py")


def file_hashes():
    return {f: sha256((ROOT/f).read_bytes()).hexdigest() for f in SOURCES}


def result_path(root, split, speed, density, seed):
    return root/split/f"speed_{speed:.1f}"/f"traffic_{density:.2f}"/f"seed_{seed}.json"


def batch(root, split, speed, density, seeds, fingerprint):
    env = team_env(split, density)
    try:
        for seed in seeds:
            path = result_path(root, split, speed, density, seed)
            measure(env, seed, density, speed, split, path, fingerprint)
    finally:
        env.close()
    return len(seeds)


def jobs(root, split, speed_list, densities, seeds, workers, fingerprint):
    tasks = []
    done = 0
    for speed in speed_list:
        for density in densities:
            missing = []
            for seed in seeds:
                p = result_path(root, split, speed, density, seed)
                if p.is_file() and p.with_suffix(".npz").is_file():
                    if json.loads(p.read_text())["fingerprint"] != fingerprint:
                        raise ValueError(f"Different source version at {p}")
                    done += 1
                else:
                    missing.append(seed)
            for i in range(0, len(missing), 4):
                tasks.append((root, split, speed, density, missing[i:i+4], fingerprint))
    total = len(speed_list)*len(densities)*len(seeds)
    print(f"{split}: {done}/{total} already complete, {workers} workers", flush=True)
    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(batch, *task) for task in tasks]
            for future in as_completed(futures):
                done += future.result()
                print(f"{split}: {done}/{total}", flush=True)


def validation_decision(root):
    scores = []
    for speed in SPEEDS:
        rows = [json.loads(result_path(root, "validation", speed, density, seed).read_text())
                for density in TRAFFIC for seed in VALIDATION_SEEDS]
        if speed == SPEEDS[0]:
            signatures = [r["scenario"] for r in rows]
        elif signatures != [r["scenario"] for r in rows]:
            raise RuntimeError("Paired validation reset signatures differ")
        times = [r["seconds"] for r in rows if r["collision_free_goal"]]
        scores.append(dict(speed=speed, episodes=len(rows), collision_free_goals=len(times),
                           collisions=sum(r["crash"] for r in rows), stalls=sum(r["stalled"] for r in rows),
                           mean_success_seconds=statistics.mean(times) if times else None,
                           timeouts_making_progress=sum(r["timeout_progress"] for r in rows)))
    chosen = min(scores, key=lambda s: (-s["collision_free_goals"], s["collisions"], s["stalls"],
                                        s["mean_success_seconds"] or float("inf"), s["speed"]))
    return scores, chosen["speed"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("results/project9"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--validation-only", action="store_true")
    args = p.parse_args()
    if args.workers < 1:
        p.error("Workers must be positive")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    hashes = file_hashes()
    fingerprint = sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    print(f"Study fingerprint {fingerprint}", flush=True)
    freeze = root/"frozen.json"
    plan = dict(sources=hashes, validation_seeds=VALIDATION_SEEDS, candidate_speeds=SPEEDS,
                validation_densities=(0., *TRAFFIC), test_seeds=[2000,2099], test_densities=TRAFFIC,
                zero_traffic_control_seeds=[2000,2099], workers=args.workers,
                selection="Across the three traffic densities: maximize collision-free goals, then minimize collision episodes, stall episodes, mean time among collision-free goals, then speed.")
    if (root/"plan.json").exists() and json.loads((root/"plan.json").read_text())["sources"] != hashes:
        raise ValueError("Source changed. Use a separate output folder for a new study.")
    atomic_json(root/"plan.json", plan)
    if not freeze.exists():
        jobs(root, "validation", SPEEDS, (0.,*TRAFFIC), VALIDATION_SEEDS, args.workers, fingerprint)
        scores, speed = validation_decision(root)
        config = json.loads(result_path(root, "validation", speed, TRAFFIC[0], VALIDATION_SEEDS[0]).read_text())["config"]
        atomic_json(freeze, dict(fingerprint=fingerprint, utc_frozen=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
                                 config=config, scores=scores, selected_speed=speed))
    frozen = json.loads(freeze.read_text())
    if frozen["fingerprint"] != fingerprint:
        raise ValueError("Frozen implementation differs from the running source")
    print(json.dumps(frozen), flush=True)
    if not args.validation_only:
        jobs(root, "heldout", [frozen["selected_speed"]], (*TRAFFIC,0.), TEST_SEEDS, args.workers, fingerprint)


if __name__ == "__main__":
    main()
