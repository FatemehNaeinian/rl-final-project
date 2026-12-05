"""Summarize finalized PPO recovery artifacts without opening environments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .utils import atomic_json, read_json, sha256_file

DEFAULT_RUNS = (
    "ppo_native_seed101_gpu0",
    "ppo_safety_beta1_seed101_gpu1",
    "ppo_native_seed202_gpu2",
    "ppo_safety_beta1_seed202_gpu3",
)


def summarize_run(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    final = run_dir / "checkpoints" / "final.zip"
    manifest = read_json(run_dir / "checkpoints" / "final.manifest.json")
    state = read_json(run_dir / "checkpoints" / "final.state.json")
    summary = read_json(run_dir / "validation" / "full_final" / "summary.json")
    if sha256_file(final) != manifest["final_sha256"]:
        raise RuntimeError(f"Final checkpoint hash mismatch: {final}")
    if int(summary["episodes"]) != 400:
        raise RuntimeError(f"Expected 400 final-validation episodes for {run_dir.name}, got {summary['episodes']}")
    densities = {}
    for density, row in summary["by_density"].items():
        densities[str(density)] = {
            "episodes": int(row["episodes"]),
            "collision_free_destination_success": row["collision_free_success"],
            "mean_route_completion": row["mean_route_completion"],
            "any_collision": row["any_collision"],
            "road_departure": row["out_of_road"],
        }
    return {
        "run_id": run_dir.name,
        "final_checkpoint": str(final.resolve()),
        "final_checkpoint_sha256": manifest["final_sha256"],
        "source_checkpoint": manifest["source_checkpoint"],
        "checkpoint_phase": manifest["checkpoint_phase"],
        "actual_num_timesteps": int(state["num_timesteps"]),
        "completed_optimization_updates": int(state["n_updates"]),
        "optimized_rollout_transitions": int(state["optimized_rollout_transitions"]),
        "evaluation_sample_count": int(summary["episodes"]),
        "by_density": densities,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS))
    parser.add_argument("--json-out", help="Optional machine-readable combined recovery report")
    args = parser.parse_args()
    root = Path(args.output_root).resolve()
    report = {run: summarize_run(root / run) for run in args.runs}
    if args.json_out:
        atomic_json(args.json_out, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
