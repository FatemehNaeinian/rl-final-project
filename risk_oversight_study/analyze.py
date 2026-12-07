"""Retrospective evaluation of warnings vs. recorded incidents.

Rules fixed BEFORE looking at evaluation seeds:
  * dt = 0.1 s. An incident is an episode ending in a collision or a road departure, at time T = steps * dt.
  * Warning runs of the same type are consolidated if separated by <= 1.0 s.
  * A warning event "catches" an incident of its type if the event is still active within the last 0.5 s before T.
    Lead time = T - onset of that event.
  * Every other warning event is a false alarm (this includes near misses that did not end in an incident).
  * Thresholds are chosen on calibration seeds 200-249 only; results are reported on seeds 250-299.
  * Calibration rule (a research design assumption, not a human-factors standard): among thresholds with at most
    MAX_FA false alarms per driving minute, pick the one that warns TIMELY (lead >= TIMELY s) before the most
    incidents; ties go to fewer false alarms. Pooled over controllers and densities.
"""
import json, glob, itertools, sys
from pathlib import Path
import numpy as np
import pandas as pd

DT, MERGE, CATCH = 0.1, 10, 5
MAX_FA = 1.0
TIMELY = 2.0
CAL = range(200, 250); EVAL = range(250, 300)


def load(pattern):
    eps = []
    for f in sorted(glob.glob(pattern) or glob.glob(pattern.replace("out/", "raw/") + ".gz")):
        op = __import__("gzip").open if f.endswith(".gz") else open
        for line in op(f, "rt"):
            r = json.loads(line)
            for k in ("ttc", "t_road", "gap", "clear"):
                r[k] = np.array([np.inf if v is None else v for v in r[k]], float)
            eps.append(r)
    return eps


def events(flags):
    """Consolidated (onset, end) step pairs of a boolean array."""
    idx = np.flatnonzero(flags)
    if len(idx) == 0:
        return []
    out, s, e = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - e <= MERGE:
            e = i
        else:
            out.append((s, e)); s = e = i
    out.append((s, e))
    return out


def score(eps, kind, signal, thr):
    """kind: 'collision' or 'road_departure'. Returns metrics dict and a list of event rows."""
    rows, n_inc, caught, leads, fa, minutes = [], 0, 0, [], 0, 0.0
    for r in eps:
        T = r["steps"]; minutes += T * DT / 60
        flags = r[signal] <= thr
        evs = events(flags)
        incident = r["outcome"] == kind
        matched = None
        if incident:
            n_inc += 1
            cand = [ev for ev in evs if ev[1] >= T - CATCH]
            if cand:
                matched = cand[0]; caught += 1; leads.append((T - matched[0]) * DT)
        for ev in evs:
            if ev is matched:
                continue
            fa += 1
        rows.append(dict(controller=r["controller"], density=r["density"], seed=r["seed"], outcome=r["outcome"],
                         kind=kind, signal=signal, threshold=thr, incident=incident, caught=matched is not None,
                         lead_s=(T - matched[0]) * DT if matched else np.nan, warning_events=len(evs),
                         false_alarms=len(evs) - (1 if matched else 0)))
    m = dict(kind=kind, signal=signal, threshold=thr, incidents=n_inc, caught=caught,
             recall=caught / n_inc if n_inc else np.nan, median_lead_s=np.median(leads) if leads else np.nan,
             mean_lead_s=np.mean(leads) if leads else np.nan,
             lead_ge_1s=sum(l >= 1.0 for l in leads), lead_ge_2s=sum(l >= 2.0 for l in leads),
             timely=sum(l >= TIMELY for l in leads),
             false_alarms=fa, minutes=minutes, fa_per_min=fa / minutes if minutes else np.nan)
    return m, rows


GRIDS = {("collision", "ttc"): [1.0, 1.5, 2.0, 2.5, 3.0],
         ("collision", "gap"): [1.0, 2.0, 3.0, 5.0, 8.0],
         ("road_departure", "t_road"): [0.3, 0.5, 1.0, 1.5, 2.0],
         ("road_departure", "clear"): [0.1, 0.2, 0.3, 0.5, 0.8]}
NAMES = {"ttc": "predictive: time to collision", "gap": "baseline: current distance",
         "t_road": "predictive: time to road departure", "clear": "baseline: current edge clearance"}


def calibrate(eps):
    chosen = {}
    for (kind, sig), grid in GRIDS.items():
        best = None
        for thr in grid:
            m, _ = score(eps, kind, sig, thr)
            ok = m["fa_per_min"] <= MAX_FA
            key = (ok, m["timely"], -m["fa_per_min"]) if ok else (ok, -m["fa_per_min"], 0)
            if best is None or key > best[0]:
                best = (key, thr, m)
        chosen[(kind, sig)] = best[1]
    return chosen


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "results"); out.mkdir(parents=True, exist_ok=True)
    eps = load("out/dev_*.jsonl")
    cal = [e for e in eps if e["seed"] in CAL]; ev = [e for e in eps if e["seed"] in EVAL]
    chosen = calibrate(cal)
    summ, allrows = [], []
    for (kind, sig), thr in chosen.items():
        for split, data in (("calibration", cal), ("evaluation", ev)):
            for ctrl in sorted({e["controller"] for e in data}) + ["all"]:
                sub = data if ctrl == "all" else [e for e in data if e["controller"] == ctrl]
                m, rows = score(sub, kind, sig, thr)
                m.update(split=split, controller=ctrl, method=NAMES[sig]); summ.append(m)
                if split == "evaluation" and ctrl == "all":
                    allrows += rows
    trade = []
    for (kind, sig), grid in GRIDS.items():
        for thr in grid:
            for split, data in (("calibration", cal), ("evaluation", ev)):
                m, _ = score(data, kind, sig, thr); m.update(split=split, method=NAMES[sig]); trade.append(m)
    pd.DataFrame(trade).to_csv(out / "risk_warning_tradeoff.csv", index=False)
    s = pd.DataFrame(summ)
    s.to_csv(out / "risk_warning_summary.csv", index=False)
    pd.DataFrame(allrows).to_csv(out / "risk_warning_events.csv", index=False)
    ms = np.concatenate([e["monitor_ms"] for e in eps])
    lat = dict(mean_ms=float(ms.mean()), p95_ms=float(np.percentile(ms, 95)), max_ms=float(ms.max()),
               frac_over_100ms=float((ms > 100).mean()))
    json.dump(dict(chosen={f"{k}/{s_}": v for (k, s_), v in chosen.items()}, latency=lat,
                   episodes=len(eps), cal_episodes=len(cal), eval_episodes=len(ev)), open(out / "meta.json", "w"), indent=1)
    pd.set_option("display.width", 220)
    cols = ["split", "controller", "kind", "method", "threshold", "incidents", "caught", "recall", "median_lead_s",
            "lead_ge_2s", "false_alarms", "fa_per_min"]
    print(s[s.controller.isin(["all", "ppo", "idm", "mpc"])][cols].round(2).to_string(index=False))
    print(lat)
