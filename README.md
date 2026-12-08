# MPC for driving through traffic in MetaDrive

ROB-GY 6323, Project 9: the MPC part. A nonlinear model predictive controller (CasADi + IPOPT) drives
procedurally generated MetaDrive maps (curves, intersections, T-junctions, roundabouts, ramps) with traffic at
four densities. It is compared with MetaDrive's rule-based IDM driver on the team's common protocol (2026-12-02).
This repo also holds the scenario setup, the identified vehicle model, traffic prediction and the evaluation
pipeline.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate        # Python 3.10–3.12
pip install metadrive-simulator                          # or: pip install -e <path to a metadrive clone>
pip install -e ".[dev]"
pytest -q tests/                                         # 21 tests, ~20 s
```

Everything runs headless; never set `use_render=True` on a server with no display.

## Layout

| Path | What it is |
|---|---|
| `drive_compare/env.py` | `make_env(density, split)`: the scenario (procedural 3-block maps, densities, termination, seed splits, 0.1 s control period) |
| `drive_compare/state.py` | `WorldState`: everything a controller may know (ego state, cars within 50 m, route polyline, road edges, progress); `build_route` |
| `drive_compare/obs.py` | `StructuredObsWrapper`: puts the `WorldState` in `info["world_state"]` each step (plus a fixed-size vector encoding of it) |
| `drive_compare/vehicle_model.py` | Identified kinematic bicycle model; one `step()` for NumPy and CasADi |
| `drive_compare/prediction.py` | Constant-velocity traffic prediction |
| `drive_compare/metrics.py` | Outcome classification, box-to-box clearance, Wilson CIs, exact McNemar test |
| `drive_compare/evaluate.py` | Runs a controller over seeds × densities → per-episode CSV, summary table, paired tests |
| `drive_compare/controllers/mpc.py` | **The MPC** |
| `drive_compare/city.py` | Adapter that runs the MPC in the team's city benchmark (`--controller drive_compare.city:act`) |
| `drive_compare/controllers/predictive.py` | MPC cost weights (`CostWeights`, the tuned defaults) and helpers: reference, road band, padded traffic prediction |
| `drive_compare/controllers/baselines.py` | Baselines: `idm` (main baseline), `expert`, `tracker` |
| `scripts/sysid.py` | Re-fits `vehicle_params.json` from simulator data |
| `scripts/validate_model.py` | Open-loop model error against MetaDrive at 0.5 / 1 / 2 / 4 s, with a no-steering-delay ablation (`results/model_validation.csv`) |
| `scripts/diagnose_mpc.py` | MPC solver status, iterations, decision time, closed-loop prediction error |
| `scripts/reproduce_expert.py` | Reproduces the documented performance of MetaDrive's pretrained expert |
| `scripts/make_figures.py` | Top-down example figures in `figures/` |
| `scripts/plot_results.py` | Results chart (`figures/results_test.pdf`): collision-free success and collision rate vs density |
| `tests/` | Shared-interface tests and MPC behaviour tests |
| `scripts/run_parallel.py` | Runs controllers × densities × collision rules in parallel and merges the results |
| `scripts/make_videos.py` | Representative episode videos (GIF) in `videos/` |
| `scripts/make_eval_videos.py` | One MP4 per evaluation episode: 3D chase camera behind the ego + top-down bird's-eye view, side by side, checked against the published result |
| `videos/validation/` | **Every validation episode (seeds 800–899 × 4 densities, 400 videos):** `d<density>/mpc_s<seed>.mp4`; `index.csv` lists outcome, length and the match with the frozen configuration's validation run (`results/sweeps/val/end/mpc_v8.0_h20/mpc.csv`; all 400 match) |
| `scripts/list_maps.py` | Lists a split's maps (blocks, route length) and draws them as a grid (`figures/test_maps.png`) |
| `MPC_CONFIGURATION.md` | **The MPC's full specification for the report:** dynamics, parameters and their source, cost weights, solver, tuned vs default parameters, sweeps, validation |
| `results/sweeps/` | Dec 4 target-speed / horizon sweep (development seeds) and the frozen configuration's validation run |
| `results/test/{end,continue}/` | Final evaluation, test seeds 2000–2099: `{mpc,idm}.csv` + per-step decision times (`.times.npz`) |
| `results/val/{end,continue}/` | Validation seeds 800–899, Dec 2 run (before the active-vehicles-only change; the frozen configuration's run is in `results/sweeps/val/`) |
| `results/dev/report_protocol/` | MPC development runs on seeds 200–299 (see its README) |
| `results/maps_evaluated.csv` | The 300 evaluated maps: test, validation and development seeds with their blocks and route length |
| `results/city_practice/` | City benchmark practice runs, MPC and the team's MPPI (`summary.csv` + one result JSON per run) |
| `results/test_prev/` | Preliminary held-out evaluation on seeds 0–99 (collisions not terminal), incl. pre-bug-fix results |

## Evaluation protocol

The team's common protocol (2026-12-02):

- **Scenario.** `MetaDriveEnv` (MetaDrive 0.4.3, commit `fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1`), procedural
  maps of 3 blocks (`map=3`, 3 lanes of 3.5 m), no accident obstacles, `random_traffic=False`, so a seed fixes the
  map, route and initial traffic for every controller. Routes are 225–615 m (median 380 m). Traffic densities
  **0.05**, **0.10**, **0.20**, plus **0** as a route-following control. 0.1 s control period, at most 1000 steps.
- **Seeds.** PPO training 0–799; validation 800–899 (PPO checkpoints, MPC/MPPI tuning); final test 2000–2099,
  never used for tuning. The MPC was developed on seeds 200–299 before the team protocol (inside the PPO training
  range, which does not matter for an untrained controller) and confirmed on 800–899 without any change.
- **Termination.** Primary (`--collisions end`, the default): MetaDrive's own rules; the episode ends at the
  destination, on leaving the road (touching a solid line counts), on any collision, or at the step limit.
  Secondary (`--collisions continue`): collisions are recorded but do not end the episode. Collision-free success
  and the collision rate are the same under both rules (an episode is identical until its first collision); only
  goal success differs.
- **Fresh environment per episode.** MetaDrive's `reset()` does not clear all physics state (for example the
  wheels' accumulated rotation), so with a reused environment an episode depended slightly on the episodes run
  before it. The evaluator builds a new environment for every episode (~0.5 s). Check: re-running 400 MPC episodes
  with 4 instead of 16 processes and in reverse seed order reproduced every episode exactly.
- **Information.** Controllers only use what `act()` receives (`ws`, the `WorldState`): ego state, route polyline
  and lane boundaries, and the current position, velocity and size of every vehicle within 50 m, read from the
  simulator. Under the team protocol this is **privileged current-state information** (not estimated from LiDAR);
  no future traffic trajectories are used. `idm`/`expert` are MetaDrive's own policies.
- **Actions.** MetaDrive's normalized `[steer, throttle_brake] ∈ [-1, 1]²`. The MPC optimizes in that space
  through the identified model, so no conversion layer is needed.
- **Metrics.** Collision-free success (principal), goal success, collision / out-of-road / timeout / stall rates
  with 95% Wilson CIs; collision events and collision-positive steps; MetaDrive's safety cost and route completion;
  travel time (successes); path efficiency (progress along MetaDrive's route per metre driven); mean number of
  vehicles within 50 m; minimum box-to-box clearance; decision time (time inside `act()` only, pooled over all
  decisions: mean, 95th and 99th percentile, slowest, fraction over the 100 ms control period). A **stall** is a
  100-step window at ≤ 1 km/h with < 0.005 route-completion progress. Methods are compared per density with exact
  McNemar tests on the same seeds.

## Results (held-out test seeds 2000–2099, 100 per density)

Primary protocol (a collision ends the episode, so goal success = collision-free success). Rates with 95% Wilson
intervals; route completion (MetaDrive's) and path efficiency are means over episodes; travel time is the mean
over successes. `results/test/end/{mpc,idm}.csv`.

| method | density | **collision-free success** | collision | out of road | timeout | stall | route completion | travel time |
|---|---|---|---|---|---|---|---|---|
| **MPC** | 0 | **1.00** [0.96, 1.00] | 0.00 | 0.00 | 0.00 | 0.00 | 0.99 | 48.8 s |
| **MPC** | 0.05 | **0.99** [0.95, 1.00] | 0.01 | 0.00 | 0.00 | 0.00 | 0.98 | 49.7 s |
| **MPC** | 0.10 | **0.97** [0.92, 0.99] | 0.03 | 0.00 | 0.00 | 0.00 | 0.97 | 52.3 s |
| **MPC** | 0.20 | **0.81** [0.72, 0.87] | 0.06 | 0.00 | 0.13 | 0.13 | 0.90 | 62.5 s |
| IDM | 0 | 0.85 [0.77, 0.91] | 0.00 | 0.15 | 0.00 | 0.00 | 0.92 | 44.9 s |
| IDM | 0.05 | 0.83 [0.74, 0.89] | 0.06 | 0.11 | 0.00 | 0.00 | 0.90 | 45.2 s |
| IDM | 0.10 | 0.62 [0.52, 0.71] | 0.28 | 0.10 | 0.00 | 0.00 | 0.81 | 45.6 s |
| IDM | 0.20 | 0.23 [0.16, 0.32] | 0.65 | 0.08 | 0.04 | 0.04 | 0.60 | 44.8 s |

- **MPC vs IDM**, exact McNemar on the same seeds: collision-free success p < 0.001 at every density.
- **Secondary protocol** (collisions continue; `results/test/continue/`): collision-free success and collision
  rates are identical; goal success MPC 1.00 / 1.00 / 0.99 / 0.85 vs IDM 0.85 / 0.87 / 0.86 / 0.68 (p ≤ 0.003).
- **Validation** (seeds 800–899, frozen configuration, `results/sweeps/val/end/mpc_v8.0_h20/`): MPC
  1.00 / 0.99 / 0.98 / 0.89, IDM 0.87 / 0.72 / 0.52 / 0.28 collision-free success. (The Dec 2 run in
  `results/val/end/`, before the active-vehicles-only change, gave 0.88 at density 0.20.)
- **Preliminary evaluation** (seeds 0–99, collisions continue, before the team protocol; `results/test_prev/`):
  MPC 1.00 / 0.99 / 0.95 / 0.86, IDM 0.89 / 0.77 / 0.54 / 0.36.
- **Safety margin.** Median minimum clearance MPC 10.9 / 5.8 / 4.2 m at 0.05 / 0.10 / 0.20, IDM 8.9 / 2.1 /
  0.04 m. Mean MetaDrive safety cost per episode at 0.20: MPC 0.06, IDM 0.73.
- **Exposure.** Both met similar traffic: on average 0.7, 1.6–1.8 and 3.8–3.9 vehicles within 50 m.
- **Speed.** The MPC is slower (8 m/s target, 1.5 m/s² in curves): 49–63 s per route vs about 45 s for IDM. Path
  efficiency is ≈ 1.02 for both (no detours).
- **Decision time** (MPC; 8 evaluations in parallel on a 16-core CPU, pooled over all decisions): mean 5.6–7.4 ms,
  95th percentile 8.5–11.1 ms, 99th 9.6–15.6 ms; 0.01–0.06% of decisions exceed 100 ms, the slowest 257 ms. These
  outliers are not solver effort: repeating an evaluation moved them to different episodes although the episodes
  were identical, and in a diagnostic re-run every decision over 100 ms had a normal IPOPT run (3–23 iterations,
  2–18 ms of CPU) plus ~200 ms of kernel time servicing 1,000–2,000 page faults (not Python's garbage collector
  or NUMA placement, both checked). IDM: 0.1–0.2 ms.
- **MPC failures at 0.20** (19 of 100): 13 timeouts (11 ended in a stall, standing in traffic; in 10 of the 13,
  one or two stopped vehicles were within 25 m ahead at the end; 2 were still moving, so the 1000-step limit
  decided only 2% of episodes) and 6 collisions.
- **Who caused the MPC's collisions** (first contact in all 10 test episodes with one): in all 10 the other vehicle
  was the one closing in. In 5 the MPC was stopped (≤ 0.25 m/s): 3 crossing cars at junctions (MetaDrive's traffic
  does not yield to the ego) and 2 cars from behind in the adjacent lane while the MPC stood ~3 m left of its
  route. In 5 the MPC was moving and a crossing or merging car closed in at 4.6–7.6 m/s (MPC ≤ 2.1 m/s toward it).
- **IDM's "out of road" without traffic (15%)** is solid-line touching: in all 15 it was still in its lane (white
  edge line ×10, yellow centre line ×5, 11 in roundabouts); with solid-line contact allowed
  (`on_continuous_line_done=False`) all 15 reach the destination.

## Team city benchmark

The team's shared city (`Team_City_Map`: a MetaDrive district with traffic lights, stop signs, junction queues,
pedestrians, school buses and ambulances) calls a controller as `act(state)`. Our MPC plugs in through
`drive_compare/city.py`, after `pip install -e .` of this repo:

```bash
cd Team_City_Map
python team_city.py --seed 0 --uneven --stall-seconds 180 --controller drive_compare.city:act --output results/mpc/seed0
```

Same vehicle model, horizon, weights and solver as above. The city-specific handling was chosen on the README's
practice seeds only (never on the comparison scenario, route 0 / traffic 0); each item fixed a stall or a collision
seen there (details in `drive_compare/city.py`):

- **Stop lines** (red light, stop sign, queue, pedestrians, school bus) become an optional stop position
  (`WorldState.stop_s`): the desired speed tapers to zero so the car rests 2 m before the line.
- **Single 3.7 m lanes** where only leaving every lane counts as out of road: the body may cross the line by
  0.25 m (road margin −0.25 m) instead of keeping 0.8 m from it.
- **Safety regions** sized with the relative heading (the ego's extent projected on each actor's axes).
- **Pedestrians and slow (< 1 m/s) vehicles** get a hinge cost, zero outside a squarer (power-4) region,
  instead of the Gaussian, whose long tail made the MPC stop short of anything that does not move away.
  Pedestrian margins are 1.0 m ahead and behind and 0.8 m to the side; moving cars keep the Gaussian.

These are optional inputs (`MPCController(actor_costs=True)`, `WorldState.stop_s` / per-actor fields); unset, the
controller is exactly the one evaluated on the procedural maps. That was re-checked on test episodes.

Practice runs (`--uneven --stall-seconds 180`; `results/city_practice/`):

| scenarios | controller | routes completed | collisions | time per route | decision time (mean) |
|---|---|---|---|---|---|
| 6 used for tuning | **MPC** | **6 / 6** | 0 | 236–366 s | 9.9 ms |
| 6 used for tuning | team MPPI | 6 / 6 | 0 | 442–581 s | 40.6 ms |
| 6 unseen | **MPC** | **6 / 6** | 0 | 195–383 s | 9.7 ms |
| 6 unseen | team MPPI | 6 / 6 | 0 | 406–603 s | 40.2 ms |

The comparison scenario (seed 0) has not been run with these settings; it is kept for the team's final city
comparison.

## The MPC

`drive_compare/controllers/mpc.py`. The optimization problem (2 s horizon, 20 steps of 0.1 s) is built once.
Each step updates its parameters (state, reference, predicted traffic) and warm-starts from the previous solution
shifted by one step; the first action is applied (receding horizon). IPOPT is capped at 60 iterations (plus a
0.5 s wall-clock safety net) and runs with one linear-algebra thread.

**Cost** (documented in `controllers/predictive.py`, `CostWeights` holds the tuned values):
- stage cost: lateral and heading error to a reference on the route spaced by the planned speeds (along-track
  error is not penalized, so slowing for traffic is not fought); a target speed of 8 m/s, capped in curves so
  that lateral acceleration stays below 1.5 m/s²; control effort and control changes; a road-edge penalty that
  keeps the car's corners 0.8 m inside the solid lines; a Gaussian proximity cost around each predicted traffic
  vehicle (an ellipse in that vehicle's frame, constant-velocity prediction).
- terminal cost ℓ_f on the last predicted state: twice the lateral, heading and speed terms.

**Route.** The reference follows the road's **middle lane**. Its lines are dashed on both sides, whereas the
outer lanes border solid lines or the road edge, which are tight on sharp roundabout and junction entries.

**Model.** The identified model below, with its two kinks (throttle/brake switch, zero-speed clamp) slightly
smoothed (`vehicle_model.step(..., smooth=0.02)`) so the gradient-based solver converges reliably.

### Development findings

On the report protocol (dev seeds, collision-free success at densities 0 / 0.05 / 0.10 / 0.20):

| version | 0 | 0.05 | 0.10 | 0.20 |
|---|---|---|---|---|
| first MPC on this protocol | 0.80 | 0.80 | 0.81 | 0.63 |
| + middle-lane route, 1.5 m/s² in curves, 0.8 m road margin | 0.99 | 0.99 | 0.96 | 0.79 |
| + terminal cost (final) | 1.00 | 1.00 | 0.99 | 0.78 |
| IDM, for reference | 0.89 | 0.83 | 0.68 | 0.35 |

- **Corners.** The first version's failures without traffic were all road departures on tight roundabout and
  T-junction entries (radius ~5 m) in the outer lane, next to a solid line (`figures/mpc_lane_choice.png`).
  Following the middle lane, slowing to 1.5 m/s² of lateral acceleration and keeping a larger margin to solid
  lines fixed them (McNemar p ≤ 0.0025 at every density).
- **Terminal cost.** Removed the remaining road departures at low density; at 0.20 no significant difference.
  A heavier terminal cost (5×) and a tighter traffic ellipse (0.4 m lateral margin) were not better; the tighter
  ellipse raised collisions at 0.20 from 3% to 10%.
- **Reproducible decisions.** A tight wall-clock cap on IPOPT (80 ms) made results depend on machine load. With
  an iteration cap (60) as the binding limit, the same seed gives the same episode (40/40 repeats identical).
  Fewer iterations (25) did not reduce the rare slow decisions.
- **Heading wrap bug** (found while analysing the preliminary evaluation on seeds 0–99; fixed before the final
  test seeds were ever run). Driving due west, the
  simulator's yaw can flip between +π and −π from one step to the next. The warm start stayed on the old branch,
  2π away, IPOPT failed, and solves warm-started from that failure settled on full steering on a straight road
  (seeds 80 and 95, no traffic). The warm start is now shifted onto the current branch;
  `tests/test_mpc.py::test_heading_wrap_at_pi` fails without the fix. On dev seeds the fix changed nothing
  significant. No MPC setting was changed; the pre-fix results are kept in `results/test_prev/pre_fix/`.

From the earlier single-intersection setup (still part of the controller):
- **Road-edge cost.** Without it, the MPC steered away from crossing traffic onto the solid edge line, which
  MetaDrive counts as leaving the road.
- **Solver robustness.** With the exact (non-smooth) model, IPOPT hit its iteration cap on 5–7% of steps.
  Smoothing the model's two kinks raised convergence to 99.6–99.9% and cut the 95th-percentile decision time
  from ~45 ms to ~15 ms.
- **Traffic cost shape.** A hinge cost (zero outside the safety ellipse) was much worse than the Gaussian
  (success 0.78/0.57 vs 1.00/0.97), almost all crashes: it gives no signal until a predicted overlap exists.

### Checks

- `tests/test_mpc.py`, in controlled situations on the MPC's own model: pulling away from standstill, lane/speed
  tracking, stopping when the road is blocked, yielding to a car crossing at 90°, plan consistency with the
  model, smooth vs exact model agreement, and the ±π heading wrap.
- `scripts/diagnose_mpc.py` in the simulator: solver status, iterations, decision time, closed-loop prediction
  error.

## What we measured about the simulator

**Action → physics** (`scripts/sysid.py`, `drive_compare/vehicle_params.json`):

- Acceleration ≈ `3.36·throttle⁺ + 11.4·brake⁻ − 0.022·v − 0.42` m/s² (R² = 0.97). The speed cap is 80 km/h,
  and the car never reverses.
- **Steering acts with a one-step (0.1 s) delay.** Yaw rate ≈ `v/L · tan(0.68·steer_prev) / (1 + 0.002·v²)`
  (R² = 0.93; only 0.74 if the delay is ignored). The model therefore carries the previous steering command as
  a 5th state.
- Open-loop prediction error of the model (`scripts/validate_model.py`, median / 90th percentile):

  | horizon | position | heading | speed |
  |---|---|---|---|
  | 0.5 s | 0.08 / 0.26 m | 1.0 / 3.2° | 0.08 / 0.20 m/s |
  | 1.0 s | 0.16 / 0.46 m | 1.2 / 4.7° | 0.13 / 0.30 m/s |
  | 2.0 s | 0.46 / 0.98 m | 2.2 / 5.8° | 0.19 / 0.47 m/s |

## Reproducing published MetaDrive results

MetaDrive's pretrained expert against the expected values in MetaDrive's own tests
(`metadrive/tests/test_policy/test_expert_performance.py`; `scripts/reproduce_expert.py`, same evaluation
function, 10 episodes each). Results are in `results/reproduction/expert.json`.

| case | expected | measured | |
|---|---|---|---|
| CCC road, traffic, `use_mesh_terrain=True` | 300 < reward < 350 | 339.1 (success 1.00) | reproduced |
| CCC road, traffic, `use_mesh_terrain=False` | 300 < reward < 350 | 339.2 (success 1.00) | reproduced |
| CCC road, no traffic | success 1.0, 300–350 | 1.00, 339.3 | reproduced |
| XTXTS intersections, no traffic | success 1.0, reward > 400 | 1.00, 411.5 | reproduced |

## Commands

```bash
# final evaluation: test seeds 2000-2099 x densities 0 / 0.05 / 0.10 / 0.20, both collision rules, in parallel
python scripts/run_parallel.py --split test --controllers mpc idm --rules end continue --jobs 8
# -> results/test/{end,continue}/{mpc,idm}.csv (+ .times.npz with per-step decision times)

# one controller / density / rule / seed subset
python -m drive_compare.evaluate --controller mpc --densities high --collisions end --seeds 2000 2001 --out results/part.csv

# compare saved runs (summary + paired McNemar tests per density and rule)
python -m drive_compare.evaluate --summarize results/test/end/*.csv

# validation / failure analysis, keeping trajectories
python -m drive_compare.evaluate --controller mpc --split val --n 20 --save-traj results/trajectories

# solver diagnostics, figures, results chart, videos
python scripts/diagnose_mpc.py --density high --n 20
python scripts/make_figures.py
python scripts/plot_results.py
python scripts/make_videos.py
python scripts/make_eval_videos.py   # all validation episodes -> videos/validation/ (about 10 min, 12 workers, GPU)
```

## Code we build on (cite in the report)

MetaDrive (Li et al., TPAMI 2022): simulator, IDM policy, pretrained expert · CasADi (Andersson et al.,
Math. Prog. Comp. 2019) · IPOPT (Wächter & Biegler, Math. Prog. 2006) · PythonRobotics (Sakai et al., 2018):
reference kinematic MPC.
