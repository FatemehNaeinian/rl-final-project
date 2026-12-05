"""Run controllers over seeds and traffic densities; write per-episode CSV (+ decision times) and a summary.

Examples:
  python -m drive_compare.evaluate --controller mpc                  # test seeds 2000-2099 x densities 0/0.05/0.10/0.20
  python -m drive_compare.evaluate --controller mpc --collisions continue      # secondary analysis
  python -m drive_compare.evaluate --controller mpc --split val --densities zero --n 30
  python -m drive_compare.evaluate --summarize results/test/end/*.csv           # compare saved runs

Per episode it records (team protocol metrics): how it ended (success = reached the destination / out_of_road /
crash_vehicle / crash_other / timeout), collision episodes, collision events and collision-positive steps,
collision-free success, MetaDrive's safety cost and route completion, travel time (successes), path efficiency,
stalls, the number of nearby vehicles, minimum box-to-box clearance, and per-step decision time (only the time
inside controller.act). Per-step decision times are saved next to the CSV (<name>.times.npz) so the summary can
pool percentiles over all decisions. With --save-traj it also stores each trajectory for failure analysis.
"""
from __future__ import annotations

import argparse
import pathlib
import time

import numpy as np
import pandas as pd

from .controllers import REGISTRY, make_controller
from .env import COLLISION_RULES, DENSITIES, DT, SPLITS, make_env, split_seeds
from .metrics import classify_outcome, clearance, mcnemar_exact, wilson_ci
from .obs import StructuredObsWrapper

# stall (team protocol): speed <= 1 km/h for a whole 100-step window with < 0.005 route-completion progress
STALL_SPEED = 1.0 / 3.6
STALL_WINDOW = 100
STALL_PROGRESS = 0.005


def stall_flags(speeds, completion) -> np.ndarray:
    """Boolean per step t >= STALL_WINDOW - 1: the window ending at t is a stall."""
    v, rc = np.asarray(speeds, dtype=float), np.asarray(completion, dtype=float)
    n = len(v)
    out = np.zeros(n, dtype=bool)
    if n < STALL_WINDOW:
        return out
    slow = v <= STALL_SPEED
    run = np.convolve(slow.astype(int), np.ones(STALL_WINDOW, dtype=int), mode="valid") == STALL_WINDOW
    progress = rc[STALL_WINDOW - 1:] - rc[:n - STALL_WINDOW + 1]
    out[STALL_WINDOW - 1:] = run & (progress < STALL_PROGRESS)
    return out


def run_episode(env, controller, seed: int, save_traj: bool = False):
    """One episode. Returns (row of metrics, trajectory dict or None, per-step decision times in ms)."""
    obs, info = env.reset(seed=seed)
    ws = info["world_state"]
    controller.reset(env, ws)
    decision_times, min_clear = [], float("inf")
    collision_steps = collision_events = 0
    in_collision = False
    safety_cost = path_length = 0.0
    speeds, completion, nearby = [], [], []
    last_xy = np.array([ws.x, ws.y])
    traj = {"ego": [], "action": [], "traffic": []} if save_traj else None
    while True:
        t0 = time.perf_counter()
        action = controller.act(obs, ws)
        decision_times.append(time.perf_counter() - t0)
        obs, _, terminated, truncated, info = env.step(action)
        ws = info["world_state"]
        min_clear = min(min_clear, clearance(ws))
        hit = bool(info.get("crash_vehicle"))
        collision_steps += hit
        collision_events += hit and not in_collision  # a new contact, not the same one continuing
        in_collision = hit
        safety_cost += float(info.get("cost", 0.0))
        xy = np.array([ws.x, ws.y])
        path_length += float(np.linalg.norm(xy - last_xy))
        last_xy = xy
        speeds.append(ws.v)
        completion.append(float(info.get("route_completion", np.nan)))
        nearby.append(ws.num_traffic)
        if save_traj:
            traj["ego"].append(ws.ego_state)
            traj["action"].append(np.asarray(action, dtype=float))
            traj["traffic"].append(np.column_stack([ws.traffic_xy, ws.traffic_yaw]))
        if terminated or truncated:
            break
    outcome = classify_outcome(info)
    steps = len(decision_times)
    dts = np.asarray(decision_times) * 1000.0
    stalls = stall_flags(speeds, completion)
    travelled = float(env.unwrapped.agent.navigation.travelled_length)  # progress along MetaDrive's route (m)
    row = dict(
        seed=seed,
        turn=ws.route.turn,
        outcome=outcome,
        success=outcome == "success",
        collided=collision_steps > 0,
        collision_events=collision_events,
        collision_steps=collision_steps,
        collision_free_success=outcome == "success" and collision_steps == 0,
        safety_cost=safety_cost,
        steps=steps,
        travel_time=steps * DT if outcome == "success" else np.nan,
        route_completion=float(np.clip(completion[-1], 0.0, 1.0)),  # MetaDrive's navigation route completion
        route_completion_ref=min(ws.s / ws.route.length, 1.0),  # along the controller's reference route
        path_length=path_length,
        path_efficiency=travelled / path_length if path_length > 1.0 else np.nan,
        stalled=bool(stalls.any()),
        stall_steps=int(stalls.sum()),
        stalled_at_end=bool(stalls[-1]) if steps >= STALL_WINDOW else False,
        nearby_vehicles_mean=float(np.mean(nearby)),
        min_clearance=min_clear,
        decision_ms_mean=float(dts.mean()),
        decision_ms_p50=float(np.median(dts)),
        decision_ms_p95=float(np.percentile(dts, 95)),
        decision_ms_p99=float(np.percentile(dts, 99)),
        decision_ms_max=float(dts.max()),
        decisions_over_100ms=int((dts > 100.0).sum()),
    )
    return row, traj, dts


def evaluate(controller_name: str, densities, split: str, n: int, controller_kwargs=None, save_traj_dir=None,
             seeds=None, collisions: str = "end", label: str | None = None):
    """seeds: explicit seed list (must lie in the split); default the split's first n. label: the `method` name in
    the results (default the controller name), e.g. to tell configurations of one controller apart.

    Returns (per-episode DataFrame, {"method|collisions|density|seed": per-step decision times in ms}).
    """
    rows, times = [], {}
    label = label or controller_name
    for density in densities:
        controller = make_controller(controller_name, **(controller_kwargs or {}))
        for seed in (seeds if seeds is not None else split_seeds(split, n)):
            # a fresh env per episode (~0.5 s): MetaDrive's reset() does not clear all physics state (e.g. wheel
            # rotation), so with a reused env an episode depended slightly on the episodes run before it
            env = StructuredObsWrapper(make_env(density, split, collisions), route_lane=controller.route_lane)
            try:
                row, traj, dts = run_episode(env, controller, seed, save_traj=save_traj_dir is not None)
                row.update(method=label, density=density, split=split, collisions=collisions)
                rows.append(row)
                times[f"{label}|{collisions}|{density}|{seed}"] = dts.astype(np.float32)
                if traj is not None:
                    out = pathlib.Path(save_traj_dir) / f"{controller_name}_{collisions}_d{density}_s{seed}.npz"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        out, ego=np.array(traj["ego"]), action=np.array(traj["action"]),
                        traffic=np.array(traj["traffic"], dtype=object), outcome=row["outcome"])
                print(f"[{controller_name} d={density} {collisions}] seed {seed:4d} {row['outcome']:13s} "
                      f"{'collided x' + str(row['collision_events']) if row['collided'] else 'no collision':14s} "
                      f"route={100 * row['route_completion']:5.1f}% steps={row['steps']:4d} "
                      f"act={row['decision_ms_mean']:.2f}ms", flush=True)
            finally:
                env.close()
    return pd.DataFrame(rows), times


def times_path(csv_path) -> pathlib.Path:
    p = pathlib.Path(csv_path)
    return p.with_name(p.stem + ".times.npz")


def load_times(csv_paths) -> dict:
    times = {}
    for p in csv_paths:
        tp = times_path(p)
        if tp.exists():
            with np.load(tp) as z:
                times.update({k: z[k] for k in z.files})
    return times


def _with_rule(df: pd.DataFrame) -> pd.DataFrame:
    # CSVs from before the team protocol have no "collisions" column; they all used the continue rule
    return df if "collisions" in df else df.assign(collisions="continue")


def summarize(df: pd.DataFrame, times: dict | None = None) -> pd.DataFrame:
    """One row per (method, collision rule, density)."""
    df = _with_rule(df)
    crash_outcomes = [o for o in ("crash_vehicle", "crash_other") if (df["outcome"] == o).any()]
    out = []
    for (method, rule, density), g in df.groupby(["method", "collisions", "density"], sort=False):
        n = len(g)
        rec = dict(method=method, collisions=rule, density=density, n=n)

        def rate(mask):
            k = int(mask.sum())
            lo, hi = wilson_ci(k, n)
            return f"{k / n:.2f} [{lo:.2f},{hi:.2f}]"

        rec["success"] = rate(g["outcome"] == "success")
        rec["collision_free_success"] = rate(g["collision_free_success"].astype(bool))
        rec["collision"] = rate(g["collided"].astype(bool))
        rec["out_of_road"] = rate(g["outcome"] == "out_of_road")
        rec["timeout"] = rate(g["outcome"] == "timeout")
        for o in crash_outcomes:  # outcomes only when collisions end the episode
            rec[o] = rate(g["outcome"] == o)
        if "stalled" in g:
            rec["stall"] = rate(g["stalled"].astype(bool))
            # timeouts that were still moving at the end (the 1000-step horizon, not a deadlock, ended them)
            rec["timeout_progressing"] = int(((g["outcome"] == "timeout") & ~g["stalled_at_end"].astype(bool)).sum())
            rec["safety_cost_mean"] = round(float(g["safety_cost"].mean()), 3)
            rec["path_efficiency"] = round(float(g["path_efficiency"].mean()), 3)
            rec["nearby_vehicles_mean"] = round(float(g["nearby_vehicles_mean"].mean()), 2)
        rec["route_completion"] = round(float(g["route_completion"].mean()), 3)
        rec["travel_time_s"] = round(float(g["travel_time"].mean()), 2)
        if "path_length" in g:  # actual average driving speed: distance driven / time driven
            rec["avg_speed_mps"] = round(float((g["path_length"] / (g["steps"] * DT)).mean()), 2)
        rec["min_clearance_median_m"] = round(float(g["min_clearance"].replace(np.inf, np.nan).median()), 2)
        # decision time, pooled over all decisions when the per-step times are available
        pooled = [times[f"{method}|{rule}|{density}|{s}"] for s in g["seed"]
                  if times and f"{method}|{rule}|{density}|{s}" in times]
        if pooled and len(pooled) == n:
            allt = np.concatenate(pooled)
            rec["decision_ms_mean"] = round(float(allt.mean()), 3)
            rec["decision_ms_p95"] = round(float(np.percentile(allt, 95)), 3)
            rec["decision_ms_p99"] = round(float(np.percentile(allt, 99)), 3)
        else:  # mean over all decisions; median over episodes of each episode's 95th percentile
            rec["decision_ms_mean"] = round(float((g["decision_ms_mean"] * g["steps"]).sum() / g["steps"].sum()), 3)
            rec["decision_ms_p95_med"] = round(float(g["decision_ms_p95"].median()), 3)
        rec["decision_ms_max"] = round(float(g["decision_ms_max"].max()), 1)
        rec["over_100ms_frac"] = round(float(g["decisions_over_100ms"].sum() / g["steps"].sum()), 5)
        out.append(rec)
    # methods in order of appearance, densities from no traffic to the highest
    rank = {name: i for i, name in enumerate(DENSITIES)}
    methods = list(dict.fromkeys(df["method"]))
    out.sort(key=lambda r: (methods.index(r["method"]), r["collisions"],
                            rank.get(r["density"], DENSITIES.get(r["density"], 0))))
    return pd.DataFrame(out)


def paired_success_tests(df: pd.DataFrame, metric: str = "collision_free_success") -> pd.DataFrame:
    """Exact McNemar test on a binary metric for every pair of methods, matched by (collision rule, density, seed)."""
    df = _with_rule(df)
    methods = list(df["method"].unique())
    rows = []
    for (rule, density), g in df.groupby(["collisions", "density"]):
        piv = g.pivot_table(index="seed", columns="method", values=metric, aggfunc="first")
        for i, a in enumerate(methods):
            for b in methods[i + 1:]:
                if a not in piv or b not in piv:
                    continue
                both = piv[[a, b]].dropna().astype(bool)
                a_only = int((both[a] & ~both[b]).sum())
                b_only = int((~both[a] & both[b]).sum())
                rows.append(dict(metric=metric, collisions=rule, density=density, a=a, b=b, n=len(both),
                                 a_only=a_only, b_only=b_only,
                                 p_value=round(mcnemar_exact(a_only, b_only), 4)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controller", choices=list(REGISTRY))
    ap.add_argument("--densities", nargs="+", default=list(DENSITIES),
                    help=f"names from {list(DENSITIES)} or numbers, e.g. 0 for no traffic")
    ap.add_argument("--split", default="test", choices=list(SPLITS))
    ap.add_argument("--collisions", default="end", choices=COLLISION_RULES,
                    help="end: MetaDrive's default (a collision ends the episode); continue: recorded, not terminal")
    ap.add_argument("--n", type=int, default=100, help="number of seeds per density")
    ap.add_argument("--seeds", type=int, nargs="+", help="explicit seeds instead of the first --n of the split")
    ap.add_argument("--out", help="CSV path (default results/<split>/<collisions>/<controller>.csv)")
    ap.add_argument("--save-traj", metavar="DIR", help="also save per-episode trajectories (.npz) here")
    ap.add_argument("--set", nargs="+", metavar="KEY=VALUE", default=[],
                    help="MPC CostWeights overrides for a sensitivity run, e.g. target_speed=6.5 horizon=15")
    ap.add_argument("--label", help="method name in the results (default: the controller name)")
    ap.add_argument("--summarize", nargs="+", metavar="CSV", help="only summarize existing result CSVs")
    args = ap.parse_args()

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    if args.summarize:
        df = pd.concat([pd.read_csv(p) for p in args.summarize], ignore_index=True)
        times = load_times(args.summarize)
    else:
        if not args.controller:
            ap.error("--controller is required unless --summarize is given")
        densities = [d if d in DENSITIES else float(d) for d in args.densities]
        kwargs = {}
        if args.set:
            if args.controller != "mpc":
                ap.error("--set only applies to --controller mpc")
            from .controllers.predictive import CostWeights
            fields = CostWeights.__dataclass_fields__
            overrides = {k: fields[k].type == "int" and int(v) or float(v) if fields[k].type in ("int", "float") else v
                         for k, v in (kv.split("=", 1) for kv in args.set)}
            kwargs = dict(weights=CostWeights(**overrides))
        df, times = evaluate(args.controller, densities, args.split, args.n, kwargs, args.save_traj, args.seeds,
                             args.collisions, args.label)
        out = pathlib.Path(args.out or f"results/{args.split}/{args.collisions}/{args.controller}.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        np.savez_compressed(times_path(out), **times)
        print(f"\nsaved {len(df)} episodes -> {out} (+ {times_path(out).name})")
    print("\n" + summarize(df, times).to_string(index=False))
    if df["method"].nunique() > 1:
        tests = pd.concat([paired_success_tests(df, m) for m in ("collision_free_success", "success")])
        print("\nPaired tests (exact McNemar):\n" + tests.to_string(index=False))


if __name__ == "__main__":
    main()
