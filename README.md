# MPPI for driving in dynamic traffic

Grishma Balgi's final MPPI evaluation uses a frozen 8 m/s controller with 128 samples and a 20-step prediction horizon. It reached the goal collision-free in 282 of 300 held-out runs with moving traffic.

[Download the MPPI report](Grishma_MPPI_Report.docx) or [download the complete handoff ZIP](Grishma_MPPI_Handoff.zip). The archive includes the frozen controller, reproduction instructions, run records, and action traces. Page 6 compares the 100 s and 200 s limits on the same 40 longer-road scenarios. Collision-free arrivals increased from 11 to 31. Of the 28 original timeouts, 20 reached the goal, two collided after 100 s, and six timed out again.

## Preliminary validation archive

The source and validation files at the root of this branch document the earlier 6.5 m/s controller. The final implementation and commands are in the handoff ZIP.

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
