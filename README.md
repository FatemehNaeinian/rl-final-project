# MPPI for driving in dynamic traffic

**Preliminary MPPI release · Grishma Balgi.** Validation is complete. The held-out evaluation is running. This branch implements the team's written three-block protocol on MetaDrive 0.4.3. The four-way intersection experiment described on the main branch uses a different scenario, so its numbers are not directly comparable.

## Validation

The experiment compared two cruise-speed targets on the same ten validation routes at moving-traffic densities 0.05, 0.10 and 0.20. Another ten zero-traffic episodes per speed served as road-following controls.

| Target speed | Collision-free goals | Collision episodes | Stalls | Mean time among collision-free goals |
| --- | --- | --- | --- | --- |
| 5.0 m/s | 19/30 | 0 | 0 | 79.1 s |
| 6.5 m/s | 28/30 | 0 | 0 | 72.8 s |

The frozen target is **6.5 m/s**. Its two moving-traffic failures were one road departure and one timeout. Times in the table average the successful cases for each speed. The evaluated routes vary in length. See [all 80 validation episodes](validation/episodes.csv), the [predeclared settings](validation/plan.json) and the [freeze record](validation/frozen.json).

## Run from PowerShell

Use 64-bit Python 3.11. The install needs internet access for the pinned simulator and its assets.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m metadrive.pull_asset
.\.venv\Scripts\python.exe project9_benchmark.py --validation-only --workers 2
```

To reproduce the full evaluation, omit `--validation-only`. To verify a complete evaluation and generate the tables and figure, run `.\.venv\Scripts\python.exe project9_report.py`. All evaluation is headless.

## Integration

The adapter is [TeamMPPI](project9_policy.py). Initialize it after reset and pass the two normalized controls from `policy.act()` to the shared environment's `step`. The controller uses privileged current vehicle estimates within 60 m, native route information, and a bicycle rollout model. [Model, cost weights, state access, metrics and reproduction details](METHOD.md).
