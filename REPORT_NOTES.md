# MPC: what was done (notes for the report)

Team protocol of 2026-12-02: MetaDrive procedural maps, densities 0.05 / 0.10 / 0.20 plus a zero-traffic control,
100 held-out test seeds per density (2000–2099), IDM as the baseline, MetaDrive's own termination rules (a
collision ends the episode) with a secondary analysis in which collisions are recorded but do not end it. The MPC
was developed on seeds 200–299, confirmed on the validation seeds 800–899 without any change, and run once on the
test seeds.

## 1. Simulator setup and verification

- MetaDrive 0.4.3, installed from source, headless.
- **Reproduced a published MetaDrive result** to check the setup: MetaDrive's pretrained expert policy against
  the thresholds in MetaDrive's own tests, **4/4** configurations reproduced (rewards 339–412, success 1.0
  where required).

> Suggested sentence: *"We verified our setup by reproducing the documented performance of MetaDrive's
> pretrained expert policy (4/4 test configurations)."*

## 2. Scenario and protocol

- `MetaDriveEnv` (MetaDrive 0.4.3, commit `fe54b03`), 3 procedurally generated blocks per map (curves, straights,
  4-way and T intersections, roundabouts, on/off ramps), 3 lanes of 3.5 m, no accident obstacles. Routes are
  225–615 m (median 380 m). With `random_traffic=False`, a seed fixes the map, route and initial traffic for every
  controller.
- Densities 0.05, 0.10, 0.20 and 0 (route-following control). Control period 0.1 s, at most 1000 steps (100 s).
- **Termination:** MetaDrive's own rules (destination, leaving the road including touching a solid line, any
  collision, step limit). Secondary analysis: collisions recorded but not terminal. Collision-free success and the
  collision rate are the same under both rules; only goal success differs.
- **Seeds:** development 200–299, validation 800–899, test 2000–2099 (used once).
- **Information:** the MPC reads the current position, velocity and size of every vehicle within 50 m from the
  simulator: *privileged current-state information* in the team protocol's terms (no future trajectories).
- **A fresh environment for every episode.** MetaDrive's `reset()` leaves some physics state behind (e.g. wheel
  rotation), so with a reused environment an episode depended slightly on the previous ones (one dev seed
  succeeded alone but left the road after two other seeds). A new environment per episode makes each seed's
  result independent of run order, which also matters for comparing methods run by different team members.

![Example maps](figures/maps.png)

![One map at the four densities](figures/scenario_densities.png)

## 3. Interface and vehicle model

- **Information:** one state built per step: ego state, vehicles within 50 m, route and road edges. The MPC
  reads only this.
- **Actions:** MetaDrive's normalized [steering, throttle/brake].
- **Vehicle model**, identified from simulator data:
  - Acceleration is linear in throttle/brake and speed (R² = 0.97).
  - **Steering takes effect one step (0.1 s) late.** Modelling this raised the yaw-rate fit from R² = 0.74 to
    0.93.
  - Open-loop prediction error over a 2 s horizon: 0.46 m median position error (0.98 m at the 90th
    percentile), 2.2° heading error.
- **Traffic prediction:** constant velocity.
- **Metrics:** success, collision-free success, collision, off-road and timeout rates with 95% Wilson intervals;
  route completion; travel time; minimum bounding-box clearance; decision time per step; paired exact McNemar
  tests on the same seeds.

## 4. The MPC

- Nonlinear MPC with CasADi + IPOPT, 2 s horizon (20 steps of 0.1 s), receding horizon, warm-started from the
  previous solution. IPOPT is capped at 60 iterations (and 0.5 s of wall-clock time as a safety net).
- **Stage cost:** lateral and heading error to the route, target speed 8 m/s limited to 1.5 m/s² of lateral
  acceleration in curves, control effort and control changes, a road-edge penalty (keeps the car's corners
  0.8 m inside the solid lines), and a Gaussian proximity cost around each predicted traffic vehicle.
- **Terminal cost** ℓ_f: lateral, heading and speed error of the final predicted state (weight 2).
- **Route:** the middle lane (dashed lines on both sides).

## 5. Results (held-out test seeds 2000–2099, 100 per density)

Collision-free success (reached the destination without touching another vehicle; the same under both collision
rules), 95% Wilson intervals:

| density | MPC | IDM | paired McNemar p |
|---|---|---|---|
| 0 | **1.00** [0.96, 1.00] | 0.85 [0.77, 0.91] | < 0.001 |
| 0.05 | **0.99** [0.95, 1.00] | 0.83 [0.74, 0.89] | < 0.001 |
| 0.10 | **0.97** [0.92, 0.99] | 0.62 [0.52, 0.71] | < 0.001 |
| 0.20 | **0.81** [0.72, 0.87] | 0.23 [0.16, 0.32] | < 0.001 |

| density | collision (MPC / IDM) | out of road (MPC / IDM) | timeout (MPC / IDM) | stall (MPC / IDM) |
|---|---|---|---|---|
| 0 | 0.00 / 0.00 | 0.00 / 0.15 | 0.00 / 0.00 | 0.00 / 0.00 |
| 0.05 | 0.01 / 0.06 | 0.00 / 0.11 | 0.00 / 0.00 | 0.00 / 0.00 |
| 0.10 | 0.03 / 0.28 | 0.00 / 0.10 | 0.00 / 0.00 | 0.00 / 0.00 |
| 0.20 | 0.06 / 0.65 | 0.00 / 0.08 | 0.13 / 0.04 | 0.13 / 0.04 |

- **The MPC is much safer than IDM**, and the gap grows with traffic: IDM collides in 65% of episodes at 0.20,
  the MPC in 6%. Median minimum clearance at 0.20: MPC 4.2 m, IDM 0.04 m; safety cost 0.06 vs 0.73.
- **When collisions do not end the episode**, goal success is MPC 1.00 / 1.00 / 0.99 / 0.85 vs IDM 0.85 / 0.87 /
  0.86 / 0.68 (p ≤ 0.003).
- **All 10 MPC collisions: the other vehicle was the one closing in.** In 5 the MPC was stopped (3 crossing cars at
  junctions, 2 from behind in the adjacent lane); in 5 a crossing or merging car closed in on the moving MPC.
- **IDM's "out of road" without traffic (15%) is solid-line touching**, not leaving the road: in all 15 it was
  still in its lane, and with solid-line contact allowed all 15 reach the destination. The same corner effect made
  the first MPC version fail; the final MPC avoids it by following the middle lane with a margin.
- **The price is speed and some waiting.** The MPC takes 49–63 s per route vs about 45 s for IDM; at 0.20, 13% of
  its episodes time out, 11 of the 13 standing still in traffic (usually behind stopped cars). Only 2% of episodes
  hit the 1000-step limit while still moving, so the horizon is long enough.
- **Real time.** Mean decision time 5.6–7.4 ms, 95th percentile 8.5–11.1 ms (pooled over all decisions);
  0.01–0.06% of decisions exceed the 100 ms control period (slowest 257 ms). Those outliers are operating-system
  page-fault delays, not the solver.
- **Consistent across seed sets.** Validation (800–899): MPC 1.00 / 0.99 / 0.98 / 0.88, IDM 0.87 / 0.72 / 0.52 /
  0.28. Preliminary evaluation (0–99): MPC 1.00 / 0.99 / 0.95 / 0.86, IDM 0.89 / 0.77 / 0.54 / 0.36.

> Suggested sentence: *"On 100 held-out seeds per density, the MPC reached the destination without any
> collision in 100%, 99%, 97% and 81% of episodes at densities 0, 0.05, 0.10 and 0.20, against 85%, 83%, 62% and
> 23% for IDM (exact McNemar p < 0.001 at every density). Its remaining failures in dense traffic are mostly
> timeouts while waiting in traffic, and in every collision the other vehicle was the one closing in."*

## 6. How the MPC was developed (dev seeds)

Collision-free success at densities 0 / 0.05 / 0.10 / 0.20, 100 dev seeds each:

| version | 0 | 0.05 | 0.10 | 0.20 |
|---|---|---|---|---|
| first MPC on this protocol | 0.80 | 0.80 | 0.81 | 0.63 |
| + middle-lane route, 1.5 m/s² in curves, 0.8 m road margin | 0.99 | 0.99 | 0.96 | 0.79 |
| + terminal cost (final) | 1.00 | 1.00 | 0.99 | 0.78 |
| IDM, for reference | 0.89 | 0.83 | 0.68 | 0.35 |

- **Corners.** Without traffic, the first version left the road on tight roundabout and T-junction entries
  (radius ~5 m) in the outer lane, next to a solid line. Following the middle lane, slowing down in curves and
  keeping a larger margin fixed this (McNemar p ≤ 0.0025 at every density).

  ![Lane choice at a roundabout entry](figures/mpc_lane_choice.png)

- **Terminal cost.** Removed the remaining road departures at low density; no significant difference at 0.20.
  A heavier terminal cost and a tighter safety ellipse around traffic were not better (the tighter ellipse
  raised collisions at 0.20 from 3% to 10%).
- **Solver.** Smoothing the model's two kinks (throttle/brake switch, zero-speed clamp) made IPOPT converge on
  >99.5% of steps. An iteration cap, rather than a tight wall-clock cap, makes every run reproducible.
- **A bug found in the preliminary evaluation and fixed.** Analysing the preliminary run on seeds 0–99, two road
  departures without any traffic came from the heading wrapping between +π and −π while driving due west: the
  solver's warm start stayed 2π away, IPOPT failed, and the next solves settled on full steering on a straight
  road. The warm start is now shifted onto the same branch (with a regression test). No MPC setting changed and
  the fix made no significant difference on dev seeds. Pre-fix results are kept in `results/test_prev/pre_fix/`.
  The final test seeds (2000–2099) were run only once, with the fixed and frozen controller.

> Suggested sentence: *"All MPC settings were chosen on 100 development seeds per density and confirmed on the
> validation seeds without change. A heading-wrap bug in the solver warm start, found in a preliminary evaluation,
> was fixed before the held-out test seeds were run."*

## 7. Example figures

Rendered with MetaDrive's top-down view (`python scripts/make_figures.py`, dev seeds). The ego is circled in
red and its route is dashed.

**MPC through two roundabouts and a T-junction at density 0.20:**

![MPC filmstrip at density 0.20](figures/mpc_high_density.png)

**IDM vs MPC on the same seed and traffic.** IDM follows its lane into a crossing car, which ends its episode.
At the same moment the MPC is further back and gets through without contact:

![IDM vs MPC](figures/idm_vs_mpc.png)

**Videos** (`python scripts/make_videos.py`, dev seeds, real time): `videos/mpc_density020.gif`,
`videos/mpc_no_traffic.gif`, `videos/idm_vs_mpc.gif`.

## 8. Still to do

- Optional ablations on validation seeds: steering delay removed from the model; horizon 20 vs 30 steps (the team
  protocol's range) against success and decision time.
