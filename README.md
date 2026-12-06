# Frozen MPPI for the PPO–MPC–MPPI comparison

Grishma Balgi’s controller uses a simple kinematic bicycle predictor, an 8 m/s straight-road target, a 20-step prediction horizon (2 s), and 128 candidate control sequences. It replans at 10 Hz with temperature 5 and normalized steering and throttle noise standard deviations of 0.12 and 0.35. The controller applies curvature slowing, vehicle avoidance and braking online.

## Repository guide

| Folder | Contents |
| --- | --- |
| [drive_compare/controllers](drive_compare/controllers/mppi.py) | Frozen MPPI optimizer and bicycle predictor |
| [drive_compare](drive_compare/) | Shared map, traffic observer, policy adapter and episode measurement |
| [results/val/end](results/val/end/) | All 400 evaluation records, trajectories, aggregate metrics and frozen settings |
| [figures](figures/) | Collision-free arrivals by traffic density |
| [videos](videos/README.md) | [CSV index](videos/validation/index.csv) and synchronized two-view MP4s organized by density and seed |
| [scripts](scripts/README.md) | Validation, report generation and resumable HPC video commands |
| [tests](tests/) | Checks for frozen source identity and all 400 episode paths |
| [Report](Grishma_MPPI_Report.docx) | Grishma’s MPPI report |
| [results](results/README.md) | Map list, timing archive, development and validation sweeps, city practice and reproduction checks |

**Presentation example** · Seed 800, density 0.10, collision-free arrival in 42.7 s. [Play the synchronized ego and bird’s-eye views](videos/validation/d0.10/mppi_s800.mp4).

## Frozen controller and shared map

| Component | Implementation used for validation |
| --- | --- |
| Frozen settings | [8 m/s, 20 steps, 128 samples](results/val/end/frozen.json) |
| Controller | [Frozen controller entry point](frozen_policy.py), [MPPI adapter](drive_compare/project9_policy.py) and [optimizer](drive_compare/controllers/mppi.py) |
| Primary map | [Three procedural blocks, three 3.5 m lanes](drive_compare/shared_benchmark.json). The seed selects the road layout, starting state and route. The evaluation uses `team_env` in the policy adapter. |
| Vehicle model and costs | [Equations, parameters and simulator comparison](MPPI_CONFIGURATION.md) |
| Observations and reset | Active traffic within 50 m, current route and road boundaries, fresh environment and controller per episode |
| Team comparison | [One row per seed and density](results/val/end/mppi.csv) and [validation report](Grishma_MPPI_Report.docx) |

## Three-block validation

The frozen controller reached the destination collision-free in **367/400** validation episodes. The 40 selection cases contributed 40/40 and the additional cases contributed 327/360.

| Density | Episodes | Collision-free goals | Vehicle collisions | Road departures | Timeouts |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 100 | 100 | 0 | 0 | 0 |
| 0.05 | 100 | 96 | 3 | 1 | 0 |
| 0.10 | 100 | 93 | 5 | 1 | 1 |
| 0.20 | 100 | 78 | 5 | 9 | 8 |

[Per-episode comparison table](results/val/end/mppi.csv) · [Metrics by density](results/val/end/by_density.csv) · [Individual run records and traces](results/val/end/records) · [Checklist and evidence](REPORT_NOTES.md)

Join methods on `seed` and `density`. Each seed from 800 through 899 has one primary episode at each density (0, 0.05, 0.10 and 0.20). The simulation uses three procedural blocks, three 3.5 m lanes, native trigger traffic and a 1,000-decision (100 s) cap. The action is normalized steering and throttle/brake. The CSV records collision-free arrival, vehicle collisions, road departure, stall, timeout, route progress, speed, travel time and controller timing. The JSON includes resolved controller parameters and the initial scenario fingerprint. Each NPZ contains the per-step trajectory, actions, flags and timings.

[All 97 checklist items and evidence](REPORT_NOTES.md) are organized by requirement.

The 40 rows marked `used_for_selection=True` are the previously evaluated episodes from the ten selection seeds. The remaining 360 rows extend validation after freezing. The 400 rows form the common validation set. The two-worker timing values include state preparation, prediction and action selection and exclude the simulator step and logging.

## Using the frozen implementation

- [Frozen settings and candidate list](results/val/end/frozen.json). The frozen entry point loads the selected configuration from this file. The generic candidate defaults in the adapter represent the original tuning baseline.
- [Policy adapter](drive_compare/project9_policy.py), [optimizer and bicycle dynamics](drive_compare/controllers/mppi.py), [traffic observer and route geometry](drive_compare/run.py), [model and costs](MPPI_CONFIGURATION.md). The frozen policy uses privileged current states for every active vehicle within 50 m. Trigger-pending traffic is excluded. The 60 m observer is used only in historical replications.
- [Validation entry point](scripts/validate_frozen.py) and [episode measurement](drive_compare/project9_episode.py). Each new episode constructs its own environment, resets its scenario seed, initializes a new controller with sampler seed zero and closes the environment in a finally block.

## Reproduce or verify in PowerShell

Use 64-bit Python 3.11 and the pinned MetaDrive 0.4.3 revision with matching assets.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m metadrive.pull_asset
.\.venv\Scripts\python.exe scripts/validate_frozen.py --workers 2
```

The runner verifies the files already present and simulates only missing validation pairs. To regenerate all 400 independently, use a separate checkout and an empty `results/val/end/records` directory while retaining `results/val/end/frozen.json`. For a team harness, create the controller after the environment reset:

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

## Development history and supporting checks

- [Source fingerprint and per-file SHA-256 digests](results/reproduction/source_identity.json). The original seven-file fingerprint is `c9e2023e75ef8579257fa03cee72e7b787b7d96eec84f48fb3bc50062312417e`. The historical study driver is preserved as source text to verify its bytes. The runnable entry point on this branch is restricted to validation seeds.
- Final tuning used **200, 225, 250, 275, 299** at all four densities. Selection used **800, 811, 822, 833, 844, 855, 866, 877, 888, 899**. [Development episodes](results/sweeps/dev/end/dev_selection_episodes.csv) · [Selection episodes](results/sweeps/val/end/validation_selection_episodes.csv) · [Earlier development scenarios](results/city_practice/historical_scenarios.csv).
- [Reset repeatability](results/reproduction/reset_check.json), [MPC environment comparison](results/reproduction/environment_parity.json), and [PPO reset comparison](results/reproduction/ppo_environment_parity.json). The cross-method reset check covers seed 200 at four densities.
- Secondary longer-road tests used five validation seeds. [100 s summary](results/val/long_roads/long_roads.json) · [200 s replays](results/val/long_roads/long_roads_200s.json).

The combined PPO, MPC and MPPI comparison is scheduled separately by the team.


[Earlier SCXO demonstration map](results/city_practice/early_scxo_map.json)
