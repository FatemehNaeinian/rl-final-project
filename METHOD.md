# Project 9 · MPPI team handoff

This preliminary branch contains the controller and completed validation results. Running the full benchmark and report generates results/project9/RESULTS.md locally. The primary task uses standard MetaDrive three-block procedural roads. This implementation controls one ego car and uses the native destination, traffic generation, physics, costs, rewards, and termination rules.

## Reproduce in Windows PowerShell

From this branch with 64-bit Python 3.11 installed:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m metadrive.pull_asset
.\.venv\Scripts\python.exe project9_benchmark.py --output results/reproduction --workers 2
.\.venv\Scripts\python.exe project9_report.py --output results/reproduction
```

The initial installation downloads the pinned official MetaDrive source and its assets. This study used MetaDrive and assets 0.4.3, commit `fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1`, Python 3.11.16, Windows and two headless workers on a machine with 16 logical processors and 8 GB installed RAM. Running the benchmark command again resumes completed episodes in its output folder. Step logs are written before the episode completion record. Keep one benchmark process per output folder. Numerical timing depends on the machine and concurrent load.

## Connect to a shared evaluator

```python
from project9_policy import TeamMPPI

# env is the team's already-configured, already-reset MetaDriveEnv.
# selected_speed is frozen.json["selected_speed"] from this study.
policy = TeamMPPI(env, selected_speed)
while True:
    action = policy.act()
    observation, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

Construct a new adapter after every reset. Each decision returns normalized steering and throttle/brake in [-1, 1]. The shared evaluator can call `team_env(split, density)` to reproduce the environment exactly. The config uses map=3, 3 lanes, 3.5 m lane width, deterministic trigger traffic, accident probability 0, and 1000 decisions of 0.1 s each (5 physics steps of 0.02 s). Each episode explicitly resets to its assigned seed. Disabling the geometry cache releases memory between episodes.

## Controller and information access

MPPI is an online sampling controller. There is no learned checkpoint or offline training. Validation compares open-road targets of 5.0 and 6.5 m/s. Both use 128 action sequences, 40 prediction steps (4 seconds), one replan every 0.1 s, temperature 5, and independent zero-mean Gaussian steering/throttle perturbations with standard deviations 0.12 and 0.35. Actions are clipped and the optimized sequence shifts one step each decision. A fixed optimizer seed of zero resets the sampler each episode. The sample count and horizon come from earlier development and were held fixed in this comparison.

The kinematic bicycle predicts planar position, heading and speed. Wheelbase, dimensions and maximum steering come from the current ego model. Nominal acceleration is four times the native maximum engine force divided by ego mass. The braking approximation is 5 m/s². The optimizer clips predicted speed to [0, 15] m/s. Per-episode JSON records the effective values.

Inputs are privileged current ego position, heading, speed and dimensions, static geometry of the current and next route lanes, and current positions, velocities, headings and footprints of simulator vehicles within 60 m. Heading histories estimate yaw rates, clipped to ±0.8 rad/s. Native spawned vehicles can include trigger-pending vehicles. The separately reported active-nearby count uses the traffic manager's activated vehicles. Occlusion is unmodeled. No future states, recorded traffic trajectories, or future random draws are supplied. Prediction uses observed turn rate with constant speed, reducing to constant velocity for straight motion. Footprints expand by 0.2 m per second of lookahead on each side. The early junction-yield heuristic separately checks a constant-velocity forecast.

| Running trajectory cost term | Weight or rule |
|---|---|
| Position error to nearest reference and wrapped heading error | 24 and 18 times squared error |
| Speed error | 3 times squared error to the selected target |
| Lane-boundary excess | 1500 times squared excess beyond lane half-width minus car half-width and 0.15 m |
| Action magnitude, change in steer, change in throttle | 0.2, 2 and 0.2 times squared magnitude/change |
| Predicted footprint overlap and clearance shortfall | 100000 per overlap and 2000 times squared shortfall below 0.8 m |
| Following distance | 12 times squared shortfall; desired gap is 2 m plus 1.2 s of ego speed plus positive closing speed squared divided by twice the braking estimate |
| Predicted stop-line violation | 100000 times squared positive crossing distance |
| MPPI perturbation correction | Temperature times the sum of nominal control times perturbation divided by the control variance |

The proposal set includes an unperturbed warm start, a full-brake candidate in traffic, and lane-following candidates with speed targets 2, 4 and the selected cruise speed. Candidate feasibility checks reject predicted insufficient clearance and stop-line crossings. After weighting, a footprint check can replace the blended plan with the lowest-cost feasible candidate. If all candidates fail, the controller applies full braking with planned steering. These checks use approximate dynamics and traffic forecasts.

## Validation, freeze and test

Eighty validation episodes cover ten regularly spaced seeds within 800–899, each at two candidate speeds and four traffic densities including zero. Speed selection first maximizes collision-free goals on the 30 moving-traffic cases per speed, then minimizes collision episodes, stalls, and mean time to a collision-free goal. The final tie-break favors the lower speed. Initial geometry, traffic, route and ego state are matched between speeds. The freeze record includes the selection results, timestamp and source fingerprint. Vehicle-derived parameters are recalculated using the same fixed rule after reset.

The held-out comparison uses seeds 2000–2099 once per density (0.05, 0.10, 0.20), plus the same 100 seeds at zero traffic as a separate road-following control. The 100 s horizon applies to every case. The included video, if present, demonstrates the earlier custom district; all protocol evaluation runs were headless. The teammate's written three-block protocol defines this study.

## Reading the logs

- Each JSON records terminal outcomes, accumulated flags, effective controller configuration, route checkpoints, and reset fingerprints. Each matching NPZ holds per-action arrays under descriptive keys, readable with `numpy.load(path)`. Timing uses wall-clock milliseconds. Full control includes state preparation, map reference, yielding, sampling, rollout scoring and action selection. Rollout timing isolates candidate state propagation and scoring. Both exclude the simulator step and logging.
- Collision-free goal success requires native arrival and zero collision-positive steps of any kind throughout the episode. Vehicle-collision rate counts episodes with at least one vehicle collision. Collision-positive step counts are reported separately. Road departure and safety cost use native simulator outputs.
- A stall requires 100 consecutive decisions at or below 1 km/h and less than 0.005 net route-completion gain across those decisions. It sets a flag and the episode continues. A progressing timeout reaches the cap without a terminal driving outcome and gains at least 0.005 over the final 100 decisions.
- Time to goal includes only successful arrivals. Episode duration includes all outcomes. Path length sums ego displacements from reset. Path efficiency is net route progress in lane-reference metres divided by driven metres. The ratio can exceed one on an inside lane because the navigation reference is measured on lane zero. Clearance is the minimum signed separating-axis footprint gap among observed nearby vehicles, a lower bound on Euclidean separation. Missing clearance means no nearby vehicle sample was available.
- `episodes.csv` has one row per episode. `metrics_by_density.csv` provides rates with Wilson 95% intervals and episode means with 5000-draw percentile bootstrap intervals, one seed as the sampling unit per condition. Undefined observations are omitted and the contributing count is shown. `action_timing.csv` pools individual actions and reports latency over 100 ms. Its pooled p95 differs from the mean of per-episode p95s.

