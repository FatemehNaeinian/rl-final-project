"""Verify complete episode evidence, write team tables and build the portable MPPI handoff."""
import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from project9_benchmark import ROOT, SOURCES, TEST_SEEDS, VALIDATION_SEEDS, file_hashes, result_path
from project9_policy import SPEEDS, TRAFFIC


FLAGS = ("collision_free_goal", "goal", "vehicle_collision", "crash", "road_departure", "stalled",
         "timeout", "timeout_progress", "reached_cap")
MEANS = ("cost", "reward", "completion", "path_m", "path_efficiency", "mean_active", "max_active",
         "min_gap_m", "collision_steps", "vehicle_collision_steps", "seconds", "time_to_goal_s",
         "control_mean_ms", "control_p95_ms", "rollout_mean_ms", "rollout_p95_ms")


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def wilson(count, n):
    z = 1.959963984540054
    p = count/n
    denom = 1 + z*z/n
    mid = (p + z*z/(2*n))/denom
    delta = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/denom
    return max(0., mid-delta), min(1., mid+delta)


def summarize(rows, rng):
    summary = []
    for k in FLAGS + MEANS:
        values = np.array([r[k] for r in rows if r[k] is not None], dtype=float)
        n = len(values)
        value = float(values.mean()) if n else None
        if k in FLAGS:
            low, high = wilson(int(values.sum()), n)
        elif n:
            bootstrap = rng.choice(values, size=(5000,n), replace=True).mean(axis=1)
            low, high = np.quantile(bootstrap, [.025, .975])
        else:
            low = high = None
        summary.append(dict(split=rows[0]["split"], density=rows[0]["density"], speed=rows[0]["speed"],
                            metric=k, n=n, mean_or_rate=value, low95=low, high95=high))
    return summary


def plot_results(root, stats, episodes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    labels = ["0\ncontrol", "0.05", "0.10", "0.20"]
    x = np.arange(len(labels))
    for ax, keys, title in zip(
        axes,
        [("collision_free_goal",), ("vehicle_collision", "road_departure", "timeout", "stalled")],
        ["Collision-free goal success", "Episode outcomes"],
    ):
        for offset, key in enumerate(keys):
            values = [r for r in stats if r["split"]=="heldout" and r["metric"]==key]
            ys = np.array([100*r["mean_or_rate"] for r in values])
            err = np.maximum(0, np.array([ys-[100*r["low95"] for r in values],
                                         [100*r["high95"] for r in values]-ys]))
            dx = (offset - (len(keys)-1)*0.5)*0.13
            ax.errorbar(x+dx, ys, yerr=err, fmt="o", capsize=3, label=key.replace("_"," ").capitalize())
        ax.set(title=title, xlabel="Traffic density", ylabel="Episodes (%)", xticks=x, xticklabels=labels)
        ax.set_xlim(-0.4,3.4)
        ax.set_ylim(bottom=-1.8)
        if len(keys)==1:
            ax.set_ylim(-2, 103)
        else:
            ax.legend(fontsize=8)
        ax.grid(axis="y",alpha=0.25)
    fig.suptitle("MPPI on held-out three-block routes · 100 seeds per condition\n95% Wilson intervals")
    fig.savefig(root/"heldout_outcomes.png", dpi=180)
    plt.close(fig)

    by_case={}
    for row in episodes:
        if row["split"]=="validation" and row["density"]>0 and row["collision_free_goal"]:
            by_case.setdefault((row["seed"],row["density"]),{})[row["speed"]]=row["seconds"]
    pairs=[v[SPEEDS[1]]-v[SPEEDS[0]] for v in by_case.values() if all(s in v for s in SPEEDS)]
    return len(pairs), float(np.mean(pairs)) if pairs else None


def verify(path, expected, fingerprint):
    row = json.loads(path.read_text())
    if (row["split"],row["speed"],row["density"],row["seed"]) != expected or row["fingerprint"] != fingerprint:
        raise ValueError(f"Episode identity mismatch in {path}")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        steps = row["steps"]
        assert 1 <= steps <= 1000 and all(len(data[k])==steps for k in data.files)
        assert row["goal"] or row["terminated"] or row["truncated"] or steps == 1000
        assert row["vehicle_collision_steps"] == int(data["crash_vehicle"].sum())
        assert row["collision_steps"] == int(data["crash"].sum())
        assert row["collision_free_goal"] == (row["goal"] and not data["crash"].any())
        assert np.isclose(row["cost"], data["cost"].sum())
        assert np.isclose(row["completion"], data["route_completion"][-1])
        control, rollout = data["control_ms"], data["rollout_ms"]
        assert np.all((control>=rollout) & (rollout>=0)) and np.isfinite(control).all()
        assert np.isclose(row["control_p95_ms"],np.percentile(control,95))
        assert np.all(np.abs(data["steering"])<=1.000001) and np.all(np.abs(data["throttle_brake"])<=1.000001)
    row["time_to_goal_s"] = row["seconds"] if row["goal"] else None
    return row, control, rollout


def run(root, archive):
    frozen = json.loads((root/"frozen.json").read_text())
    plan = json.loads((root/"plan.json").read_text())
    if plan["sources"] != file_hashes():
        raise ValueError("The current benchmark differs from the frozen source")
    rng = np.random.default_rng(921)
    stats, totals, episodes = [], [], []
    timing_rows = []
    frozen_fingerprint = sha256(json.dumps(plan["sources"],sort_keys=True).encode()).hexdigest()
    assert frozen["fingerprint"] == frozen_fingerprint
    for split in ("validation", "heldout"):
        speeds = SPEEDS if split=="validation" else [frozen["selected_speed"]]
        seeds = VALIDATION_SEEDS if split=="validation" else TEST_SEEDS
        for speed in speeds:
            for density in (0.,*TRAFFIC):
                rows, control, rollout = [], [], []
                for seed in seeds:
                    path = result_path(root,split,speed,density,seed)
                    row, c, r = verify(path, (split,speed,density,seed), frozen_fingerprint)
                    rows.append(row)
                    control.append(c)
                    rollout.append(r)
                    scalar = {k:v for k,v in row.items() if k not in ("scenario","config","fingerprint")}
                    scalar.update(map_signature=row["scenario"]["sampled_lane_geometry_sha256"],
                                  initial_traffic_signature=row["scenario"]["initial_traffic_sha256"])
                    episodes.append(scalar)
                stats.extend(summarize(rows,rng))
                wins = sum(r["collision_free_goal"] for r in rows)
                low,high = wilson(wins,len(rows))
                goal_times = [r["time_to_goal_s"] for r in rows if r["goal"]]
                totals.append(dict(split=split,speed=speed,density=density,n=len(rows),wins=wins,
                                  ci=f"{100*low:.1f}–{100*high:.1f}%", collisions=sum(r["vehicle_collision"] for r in rows),
                                  departures=sum(r["road_departure"] for r in rows), stalls=sum(r["stalled"] for r in rows),
                                  timeout=sum(r["timeout"] for r in rows), moving=sum(r["timeout_progress"] for r in rows),
                                  time=f"{np.mean(goal_times):.1f}" if goal_times else "—"))
                for name,samples in (("control",control),("rollout",rollout)):
                    vals=np.concatenate(samples)
                    timing_rows.append(dict(split=split,speed=speed,density=density,metric=name,actions=len(vals),
                                       pooled_mean_ms=vals.mean(), pooled_p95_ms=np.percentile(vals,95),
                                       fraction_over_100_ms=np.mean(vals>100)))
    table(root/"episodes.csv",episodes)
    table(root/"metrics_by_density.csv",stats)
    table(root/"action_timing.csv",timing_rows)
    pairs, paired_difference = plot_results(root,stats,episodes)
    lines = ["# MPPI evaluation on MetaDrive three-block roads","",
             f"Selected target speed **{frozen['selected_speed']:.1f} m/s**. All 300 primary held-out episodes and 100 matched zero-traffic controls completed. Each used the same frozen controller. See the README for reproduction and metric definitions.","",
             "## Held-out results","","| Traffic density | Collision-free goals / episodes | 95% CI | Vehicle collisions | Road departures | Stalls | Timeouts | Timeouts progressing | Mean time to goal (s) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in totals:
        if r["split"]=="heldout":
            lines.append("| {density:.2f} | {wins}/{n} | {ci} | {collisions} | {departures} | {stalls} | {timeout} | {moving} | {time} |".format(**r))
    lines.extend(["","## Speed selection on validation seeds","",
                  "Ten prespecified seeds (800, 811, …, 899) at all three traffic densities determined selection. Ten zero-traffic runs at each speed were recorded separately. Matched resets were checked for lane geometry, route, ego state and spawned vehicles.","",
                  "| Target speed (m/s) | Collision-free goals / moving-traffic episodes | Collision episodes | Stall episodes | Mean collision-free arrival time (s) |",
                  "|---|---|---|---|---|"])
    for s in frozen["scores"]:
        lines.append(f"| {s['speed']:.1f} | {s['collision_free_goals']}/{s['episodes']} | {s['collisions']} | {s['stalls']} | {s['mean_success_seconds']} |")
    if pairs:
        lines.extend(["",f"On the {pairs} matched moving-traffic cases where both speeds arrived collision-free, the mean time difference (6.5 minus 5.0 m/s) was {paired_difference:+.1f} s."])
    primary = [v for v in totals if v["split"]=="heldout" and v["density"]>0]
    lines.extend(["","## Interpretation","",
                  f"Across the three moving-traffic conditions the controller achieved {sum(v['wins'] for v in primary)}/300 collision-free goals. There were {sum(v['collisions'] for v in primary)} vehicle-collision episodes, {sum(v['departures'] for v in primary)} road departures, and {sum(v['timeout'] for v in primary)} timeouts. Of the timeouts, {sum(v['moving'] for v in primary)} still met the progress threshold over the final ten seconds. The density-specific table is the primary comparison because the same 100 road seeds are reused.",
                  "", "The graph in `heldout_outcomes.png` shows sampling uncertainty. Each rate describes this simulator, its native ego vehicle, this traffic model, and the stated 100-second cap. The policy uses privileged current state. Differences with a sensor-based PPO policy can reflect information access as well as the control algorithm.",
                  "","## Computation time on held-out runs","",
                  "| Density | All actions | Full control mean / p95 (ms) | Rollout mean / p95 (ms) | Full control over 100 ms |","|---|---|---|---|---|"])
    for density in (0.,*TRAFFIC):
        c,r=[x for x in timing_rows if x["split"]=="heldout" and x["density"]==density]
        lines.append(f"| {density:.2f} | {c['actions']} | {c['pooled_mean_ms']:.1f} / {c['pooled_p95_ms']:.1f} | {r['pooled_mean_ms']:.1f} / {r['pooled_p95_ms']:.1f} | {100*c['fraction_over_100_ms']:.2f}% |")
    lines.extend(["","Additional results in `metrics_by_density.csv` include native reward and cost, route completion, path efficiency, clearance, nearby traffic counts, and uncertainty intervals. Each row of `episodes.csv` identifies one run. Groups can overlap: a car can stall and later reach its goal.",""])
    (root/"RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
    if archive:
        temp=archive.with_suffix(".tmp")
        with ZipFile(temp,"w",ZIP_DEFLATED,compresslevel=4) as z:
            for name in (*SOURCES,"project9_report.py"):
                z.write(ROOT/name,name)
            for original, portable in (("PROJECT9_HANDOFF.md","README.md"),
                                       ("project9_requirements.txt","requirements.txt")):
                source = ROOT/original if (ROOT/original).is_file() else ROOT/portable
                z.write(source,portable)
            for path in sorted(root.rglob("*")):
                if path.is_file() and path.suffix in (".json",".npz",".csv",".md",".png"):
                    z.write(path, "results/project9/"+path.relative_to(root).as_posix())
            demo = ROOT/"results/district/videos/City_Drive_Seed_0.mp4"
            if not demo.is_file():
                demo = ROOT/"demo/earlier_custom_district_seed0.mp4"
            if demo.is_file():
                z.write(demo,"demo/earlier_custom_district_seed0.mp4")
        with ZipFile(temp) as z:
            assert z.testzip() is None
            assert len([n for n in z.namelist() if n.endswith(".npz")])==480
        temp.replace(archive)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("results/project9"))
    parser.add_argument("--zip",type=Path)
    args=parser.parse_args()
    run(args.output,args.zip)
