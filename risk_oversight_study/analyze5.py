"""Extended trade-off: time-to-collision warning thresholds from 1 s up to 5 s.

The monitor was re-run on the same development seeds with a 5.5 s collision-prediction horizon
(RISK_TTC_HORIZON=5.5), because the default 3 s horizon cannot report times to collision above 3 s.
Reads out5/dev_*.jsonl if present, otherwise raw5/dev_*.jsonl.gz. Writes results/risk_warning_tradeoff_5s.csv.
"""
import glob
import pandas as pd
from pathlib import Path
from analyze import load, score, CAL, EVAL

pattern = "out5/dev_*.jsonl" if glob.glob("out5/dev_*.jsonl") else "raw5/dev_*.jsonl.gz"
eps = load(pattern)
rows = []
for thr in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]:
    for split, seeds in (("calibration", CAL), ("evaluation", EVAL)):
        data = [e for e in eps if e["seed"] in seeds]
        m, _ = score(data, "collision", "ttc", thr)
        m.update(split=split, episodes=len(data))
        rows.append(m)
d = pd.DataFrame(rows)
out = Path("results"); out.mkdir(exist_ok=True)
d.to_csv(out / "risk_warning_tradeoff_5s.csv", index=False)
cols = ["split", "threshold", "episodes", "incidents", "caught", "median_lead_s", "lead_ge_2s",
        "false_alarms", "minutes", "fa_per_min"]
print(d[cols].round(2).to_string(index=False))
