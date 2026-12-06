"""Export team-layout lookup tables from MPPI's saved validation and development records."""
import csv
import json
from itertools import groupby
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
PRIMARY = RESULTS / "val/end"
LABELS = {0.0: "zero", 0.05: "low", 0.10: "medium", 0.20: "high"}


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def export_validation():
    maps, timings = [], {}
    with (PRIMARY / "mppi.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            density, seed = float(row["density"]), int(row["seed"])
            path = PRIMARY / row["record"]
            with np.load(path.with_suffix(".npz")) as trace:
                timings[f"mppi|end|{LABELS[density]}|{seed}"] = trace["control_ms"]
            if density == 0:
                record = json.loads(path.read_text())
                scenario = record["scenario"]
                maps.append(dict(split="val", seed=seed, n_blocks=3, route_length_m=record["route_length_m"],
                                 route_checkpoints=" ".join(scenario["route_checkpoints"]),
                                 sampled_lane_geometry_sha256=scenario["sampled_lane_geometry_sha256"]))
    np.savez_compressed(PRIMARY / "mppi.times.npz", **timings)
    write_rows(RESULTS / "maps_evaluated.csv", maps)
    write_rows(RESULTS / "model_validation.csv", json.loads((RESULTS / "open_loop_rmse.json").read_text()))


def export_sweeps():
    summary = []
    for split, original in (("dev", "dev"), ("val", "validation")):
        folder = RESULTS / "sweeps" / split / "end"
        with (folder / f"{original}_selection_episodes.csv").open(encoding="utf-8") as stream:
            rows = sorted(csv.DictReader(stream), key=lambda row: row["candidate"])
        for candidate, group in groupby(rows, key=lambda row: row["candidate"]):
            episodes = list(group)
            write_rows(folder / f"mppi_{candidate}" / "mppi.csv", episodes)
            if split == "dev":
                for density, label in LABELS.items():
                    subset = [r for r in episodes if float(r["density"]) == density]
                    if subset:
                        wins = sum(r["collision_free_goal"] == "True" for r in subset)
                        summary.append(dict(candidate=candidate, density=label, n=len(subset),
                                            collision_free_goals=wins, collision_free_success=wins / len(subset)))
    write_rows(RESULTS / "sweeps/dev_sweep_summary.csv", summary)


def export_development_maps():
    with (RESULTS / "city_practice/historical_scenarios.csv").open(encoding="utf-8") as stream:
        groups = {}
        for row in csv.DictReader(stream):
            groups.setdefault(row["batch"], []).append(row)
    for batch, folder in (("seed_refinement/final32_v1", "city_practice/tuning/mppi"),
                          ("seed_refinement/fresh8", "city_practice/unseen/mppi"),
                          ("speed_generalization/native_v1", "dev/report_protocol")):
        write_rows(RESULTS / folder / "scenarios.csv", groups[batch])


if __name__ == "__main__":
    export_validation()
    export_sweeps()
    export_development_maps()
