# Model Predictive Path Integral control in MetaDrive

Grishma Balgi’s frozen MPPI controller uses an **8.0 m/s straight-road speed target**, a **20-step prediction horizon** and **128 sampled control sequences**. Every 0.1 s it predicts two seconds of motion with a kinematic bicycle model and selects a steering and throttle/brake command. It slows for curves and nearby traffic. [Frozen parameters](results/val/end/frozen.json) · [Dynamics and cost function](MPPI_CONFIGURATION.md)

## Repository guide

| Location | Contents |
| --- | --- |
| [drive_compare/](drive_compare/) | The MPPI optimizer, bicycle dynamics, traffic observer, policy adapter and episode evaluator. The [shared map configuration](drive_compare/shared_benchmark.json) defines the three-block benchmark. |
| [results/](results/README.md) | Validation outcomes, maps, development sweeps, longer-road experiments and reproducibility checks. The [primary episode table](results/val/end/mppi.csv) has one row per seed and traffic density. |
| [figures/](figures/) | A chart of collision-free arrivals at each traffic density. |
| [videos/](videos/README.md) | Available episode recordings by seed and density. Each MP4 plays the ego and bird’s-eye views together. |
| [scripts/](scripts/README.md) | Commands for validating records, rendering videos on a compute node, exporting tables and rebuilding the report. |
| [tests/](tests/) | Checks for the frozen source fingerprint and the records and trace files for all 400 validation episodes. |

[MPPI report](Grishma_MPPI_Report.docx) · [Project checklist and evidence](REPORT_NOTES.md) · [Watch seed 800 at density 0.10](videos/validation/d0.10/mppi_s800.mp4)

## Three-block validation

The frozen controller reached the destination without a collision in **367 of 400 episodes (91.75%)**. Each density was evaluated on the same 100 seeds.

| Density | Episodes | Collision-free goals | Vehicle collisions | Road departures | Timeouts |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 100 | 100 | 0 | 0 | 0 |
| 0.05 | 100 | 96 | 3 | 1 | 0 |
| 0.10 | 100 | 93 | 5 | 1 | 1 |
| 0.20 | 100 | 78 | 5 | 9 | 8 |

[Per-episode comparison table](results/val/end/mppi.csv) · [Metrics by density](results/val/end/by_density.csv) · [Individual run records and traces](results/val/end/records) · [Checklist and evidence](REPORT_NOTES.md)

Use `seed` and `density` to pair these results with another controller’s episodes. Seeds 800–899 each run on a three-block map with three 3.5 m lanes, trigger traffic and a 100 s limit. The 40 episodes marked `used_for_selection=True` come from the ten seeds used for parameter selection. The controller achieved 40 collision-free goals in those episodes and 327 in the 360 additional episodes.

The JSON record for each episode contains the controller parameters, initial scenario fingerprint and outcome. The accompanying NPZ stores the trajectory, actions, simulator flags and decision times. Timing covers state preparation, prediction and action selection during the two-worker evaluation. [Episode records and traces](results/val/end/records/)

## Controller inputs and actions

The frozen policy reads the ego state, route geometry and current state of active vehicles within 50 m. It predicts traffic motion from those observations and returns normalized steering and throttle/brake commands. Each episode starts with a fresh environment and controller and uses sampler seed zero. [Policy entry point](frozen_policy.py) · [Traffic observer](drive_compare/run.py) · [Optimizer](drive_compare/controllers/mppi.py)

## Reproduce or verify in PowerShell

Use 64-bit Python 3.11 and the pinned MetaDrive 0.4.3 revision with matching assets.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m metadrive.pull_asset
.\.venv\Scripts\python.exe scripts/validate_frozen.py --workers 2
```

The runner verifies the files already present and simulates only missing validation pairs. To regenerate all 400 independently, use a separate checkout and an empty `results/val/end/records` directory while retaining `results/val/end/frozen.json`. To use the controller in another evaluation script, create it after resetting the environment.

```python
from frozen_policy import make_controller
from project9_policy import team_env

env = team_env("validation", density=0.10)
try:
    env.reset(seed=800)
    controller = make_controller(env)
    while True:
        _, _, terminated, truncated, _ = env.step(controller.act())
        if terminated or truncated:
            break
finally:
    env.close()
```

## Development and verification

Development used seeds 200, 225, 250, 275 and 299 at all four densities. The selection stage used seeds 800, 811, 822, 833, 844, 855, 866, 877, 888 and 899. **6.5 m/s was a development candidate. All 400 primary validation episodes used the selected 8.0 m/s target.** [Development results](results/sweeps/dev/end/) · [Selection results](results/sweeps/val/end/)

The reproduction folder contains source hashes, the reset repeatability check and the comparison of initial scenarios across controllers on seed 200 at four densities. [Reproduction records](results/reproduction/)

The longer-road study used five validation seeds on five- and seven-block routes at both 100 s and 200 s. Earlier native-road and city experiments have separate scenario lists. [Longer-road results](results/val/long_roads/) · [Earlier scenarios](results/city_practice/historical_scenarios.csv) · [SCXO demonstration map](results/city_practice/early_scxo_map.json)
