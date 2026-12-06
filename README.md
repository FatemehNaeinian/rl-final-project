# Project 9 — Safe Autonomous Driving in Dynamic Traffic

**ROB-GY 6323: Reinforcement Learning and Optimal Control for Autonomous Systems I**  
**Team:** Sai Sriya Tulluri · Grishma Balgi · Stavan Christian · Fatemeh Naeinian

We compare **Proximal Policy Optimization (PPO)**, **nonlinear Model Predictive Control (MPC)**, and **Model Predictive Path Integral (MPPI)** control in the **MetaDrive** simulator, using MetaDrive's **Intelligent Driver Model (IDM)** as the rule-based baseline. The central questions are how these approaches trade off **collision-free goal success, traffic safety, driving efficiency, generalization, and online computation**.

> **Protocol status (December 4, 2026):** The settings below define our **proposed shared primary benchmark and final comparison plan**. The MPC and MPPI branches already use substantially matching three-block environments, but observation access and episode reset behavior still need alignment. Items marked **proposed**, **pending**, or **optional** are not completed experiments.

## Selected PPO controller — presentation package

The project’s selected PPO controller is **MetaDrive’s publicly released pretrained PPO expert**. We integrated this frozen external policy into the shared benchmark and evaluated it over validation seeds 800–899 at four traffic densities; we did **not** train its weights. The complete teammate-ready package—model card, slide guide, 400-episode results, source data, and verified IDM/expert replays—is under [presentation_assets/baselines](presentation_assets/baselines/README.md).

The project’s independently trained SB3 PPO experiments remain a clearly separate exploratory effort and must not be conflated with the released-expert baseline.

## Branches and work status

| Branch | Method / owner | Current status |
|---|---|---|
| [`fatemeh`](../../tree/fatemeh) | **MPC** — Fatemeh Naeinian | Implemented; development, validation, and 100-seed-per-density held-out MPC/IDM evaluations are committed. A separate city-benchmark adapter exists but is **not** the primary three-block experiment. |
| [`grishma-mppi`](../../tree/grishma-mppi) | **MPPI** — Grishma Balgi | Implemented; paired validation and frozen 6.5 m/s target speed are committed. Full three-block held-out results are **not yet present in this branch**. |
| [`ppo`](../../tree/ppo) | **Selected PPO baseline** — MetaDrive official pretrained expert | Frozen released expert evaluated by our team on validation seeds 800–899 (400 episodes across four densities), with results and verified presentation videos in [the presentation package](presentation_assets/baselines/README.md). Separately, the repository contains exploratory from-scratch SB3 PPO work; it did not train or initialize the released expert. |
| `main` | Shared project overview and experimental protocol | This README. Controllers remain on method branches until integration. |

See the method branches' `README.md` / `REPORT_NOTES.md` / `METHOD.md` for implementation-specific details. Do not treat the older single-intersection results or MPPI's legacy `shared_benchmark.json` (`SCXO`, 2,000 steps) as the primary three-block benchmark.

## 1. Shared primary simulation environment

**Simulator:** MetaDrive **v0.4.3**, pinned to commit [`fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1`](https://github.com/metadriverse/metadrive/tree/fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1). Use the corresponding simulator assets.

| Setting | Agreed primary value | Notes |
|---|---|---|
| Environment | `MetaDriveEnv` | Single ego vehicle with moving traffic |
| Map | `map=3` | **Three procedurally generated road blocks**, not one fixed intersection |
| Lanes | `lane_num=3`, `lane_width=3.5` m | Explicitly fix these, with `random_lane_num=False` and `random_lane_width=False` |
| Traffic density | **0.00, 0.05, 0.10, 0.20** | Zero traffic is the road-following control; 0.20 is the most crowded primary condition |
| Traffic generation | `traffic_mode="trigger"`, `random_traffic=False` | Traffic may activate as the ego vehicle enters later blocks |
| Accident objects | `accident_prob=0.0` | Isolate the moving-vehicle challenge |
| Physics | `physics_world_step_size=0.02` s | Five physics substeps per decision |
| Agent control | `decision_repeat=5`, `discrete_action=False` | **0.1 s per decision**, 10 Hz; action `[steering, throttle_brake]`, each in `[-1,1]` |
| Episode cap | **1,000 environment steps** | **100 simulated seconds**; 2,000 steps may be evaluated only in a separately labeled sensitivity study |
| Termination | Native MetaDrive rules | Destination reached, vehicle/object collision, road departure (including continuous-line contact), or step limit |
| Rendering | `use_render=False` for benchmark runs | Render selected separate episodes for qualitative figures/videos |
| Ego vehicle | Same MetaDrive vehicle class/configuration for every controller | Do not change ego mass, steering/engine settings, initial spawn rules, etc. by controller |

**Important:** `map=3` specifies a *number* of procedural blocks, not an identical road layout for every episode. With fixed environment settings, a scenario seed determines the generated map geometry, route, initial ego state, and traffic configuration. **The same `(seed, traffic_density)` must give matching initial scenarios across methods**; traffic trajectories can diverge afterward because other cars react to the ego's actions.

### Reference configuration

```python
from metadrive.envs.metadrive_env import MetaDriveEnv

def make_project_env(seed_start, num_scenarios, density):
    return MetaDriveEnv(dict(
        map=3,
        map_config=dict(lane_num=3, lane_width=3.5),
        random_lane_width=False,
        random_lane_num=False,
        random_agent_model=False,
        traffic_density=float(density),
        traffic_mode="trigger",
        random_traffic=False,
        accident_prob=0.0,
        physics_world_step_size=0.02,
        decision_repeat=5,
        discrete_action=False,
        horizon=1000,
        crash_vehicle_done=True,
        crash_object_done=True,
        crash_human_done=True,
        out_of_road_done=True,
        on_continuous_line_done=True,
        start_seed=int(seed_start),
        num_scenarios=int(num_scenarios),
        use_render=False,
        store_map=False,
    ))
```

This factory is the **target common configuration**, not a claim that every branch already imports it. Each method must verify its *effective resolved settings* against the above. Do not accidentally let MetaDrive's built-in expert or IDM policy override an external PPO/MPC/MPPI action.

## 2. Scenario splits, training, tuning, and testing

| Seeds | Purpose | Rules / status |
|---|---|---|
| **0–799** | **PPO training** | Collect on-policy simulation trajectories; can use a curriculum or mixture of traffic densities |
| **200–299** | **MPC's documented historical development set; proposed common OC development set for further tuning** | MPC has already used these; **MPPI's earlier development seeds still need to be documented**. Overlap with PPO's training scenarios is acceptable, since controller training and testing are distinct |
| **800–899** | **Validation / model selection** | Select PPO checkpoints, MPC/MPPI hyperparameters, target speeds; never report validation gains as untouched test performance. MPC used all 100; MPPI's published speed study used **800, 811, 822, 833, 844, 855, 866, 877, 888, 899** |
| **1000–1099** | **Earlier diagnostic/pilot benchmark** | Already used for expert/IDM checks; not a fresh final test |
| **2000–2099** | **Previously designated held-out test** | MPC and IDM results are published on these seeds. Preserve as historical evaluation; **do not retune against them while calling them unseen** |
| **3000–3099** | **Proposed definitive fresh final comparison** | Reserve now; do not use for further development, model selection, or debugging |

**Use the same selected seed values for every method and every reported traffic density.** For the definitive comparison, the target is **100 matched seeds per density per controller** (including zero traffic); if compute is constrained, use the *same smaller seed subset for every method* and disclose the sample size. Only run the fresh final test after freezing all configurations, including any safety or speed retuning motivated by earlier published results.

**PPO:** MetaDrive generates the on-policy training transitions; a fixed offline dataset is not required. Proposed first trainable implementation: Stable-Baselines3 PPO with the MetaDrive expert's **275-dimensional observation** (240 LiDAR ranges, 4 nearby vehicles, ego/navigation features) and **256–256 tanh actor/critic**. Keep the simulator's released pretrained PPO expert as an additional reference. SB3's default Gaussian standard-deviation parameterization differs from that of the released pretrained actor; do not claim its weights transfer directly or that both networks are identical.

**MPC and MPPI:** These do not learn neural-network weights. Tune cost weights, reference speeds, prediction horizons, model/prediction assumptions, and solver/sampler parameters **only** on development/validation scenarios. Record every candidate and selection criterion.

### Required run provenance

Each saved result should record simulator version/commit, controller code commit, all effective environment settings, map/traffic/ego reset fingerprint, seed, density, control/optimizer RNG seeds (where applicable), controller parameter file or hash, observation access, stopping rule, and hardware used for latency measurements. Keep development, validation, previous test, and definitive test outputs separate.

## 3. Reproducible episode lifecycle — action required for MPPI

MPC's current evaluator constructs a **fresh MetaDrive instance per episode**. MPPI's current `project9_benchmark.py` creates an environment per batch of seeds and reuses it for multiple resets. MPC's developer observed residual simulator physics state after some resets (e.g. wheel state), which could make outcomes depend on the order of preceding episodes.

**Required before definitive evaluation:** Make **all** evaluators create/close a fresh environment for each `(seed, density, method)` episode and construct/reset the policy/controller afterward. In MPPI, reinitialize the nominal action sequence, heading/history buffers, and seeded sampler each episode. Match the effective scenario settings, not simply the `reset(seed=...)` number.

**Reproducibility check:** For representative seeds, compare initial map-geometry hash, route/checkpoints, ego pose/speed, and *active and trigger-pending* traffic state as applicable across controllers; repeat the same episode alone, after other episodes, and with different parallel worker ordering. Investigate any differences before combining the metrics. Existing results generated with the old lifecycle must be labeled and rerun if behavior changes.

## 4. Fairness: information, dynamics, and speed

### Information available at decision time

| Controller | Current implementation | Target / how to report it |
|---|---|---|
| **PPO / pretrained expert** | Ego/navigation state, LiDAR (240 rays, 50 m), features for four detected nearby vehicles | Preserve the sensor-based representation initially. LiDAR may be occluded; do **not** claim this is equivalent to privileged simulator state |
| **MPC** | Structured ego/route state and privileged current states of traffic vehicles within **50 m** | Verify only active nearby vehicles are exposed; no future simulator trajectories |
| **MPPI** | Structured ego/route state and privileged traffic states within **60 m**, potentially including trigger-pending vehicles | **Align with MPC's 50 m range and active-vehicle rule** before main comparison; log any exceptions |

The **primary study is a system-level controller comparison**, not an information-identical isolation of the optimization algorithm. State these observation differences in the report. MPC and MPPI should receive the **same current-state fields and route/road geometry privileges**, while preserving their distinct prediction algorithms. Never provide ground-truth future traffic trajectories.

### Target-speed tuning (proposed)

Current nominal straight-road speed targets are **8.0 m/s MPC** (curvature-limited) and **6.5 m/s MPPI** (chosen against 5.0 m/s in its validation study). **Do not force a constant speed**; slowing for curves, traffic, and safety is required.

Evaluate **`{6.5, 8.0, 9.5}` m/s** on paired development scenarios for *both* methods, validate the preferred speeds on seeds 800–899, and then freeze them. Select for **collision-free success first**, then collision/road-departure rate, stall/timeout rate and successful-trip time; report realized mean speed as well as reference speed. The main result may use each method's best validated speed. If feasible, add a **same-target-speed** secondary comparison (e.g. 8.0 m/s) to isolate target-speed effects. Higher targets are hypotheses, not guaranteed improvements.

### Vehicle models, planning, and sensitivity experiments

| Item | MPC — current | MPPI — current | Proposed check |
|---|---|---|---|
| Bicycle model | Identified, 5-state with **one-step steering delay**, speed-dependent steering and fitted acceleration/drag | Simpler 4-state kinematic bicycle with immediate steering and approximate braking | Compare predicted position/yaw/speed against actual MetaDrive rollouts on development data; optionally test MPPI with the calibrated model |
| Planning horizon | **20 steps** (2.0 s) | **40 steps** (4.0 s) | MPC: 15/20/30; MPPI: 20/40/60 |
| Optimization | CasADi + IPOPT, max **60 iterations** | Sampling-based MPPI, **128 sampled sequences** | MPPI: 128 vs 256 samples; report objective/safety and runtime |
| Current reference speed | 8.0 m/s | 6.5 m/s | Shared target-speed study above |
| Traffic prediction | Constant velocity | Turn-rate estimate + uncertainty inflation | Compare predictive accuracy/limitations without granting either controller future states |

**Professor's feedback to address in final report:** Write down each **implemented discrete-time bicycle model**, its effective wheelbase/steering/throttle/brake parameters, and explain how both approximate MetaDrive's physical vehicle simulation (including omitted effects). Report **every effective MPC and MPPI solver/sampling parameter, cost weight, safety margin, terminal cost, and tuned candidate**. Use method branch files as source of truth:

- [MPC dynamics and fit parameters](../../blob/fatemeh/drive_compare/vehicle_model.py) · [identified parameters](../../blob/fatemeh/drive_compare/vehicle_params.json) · [MPC costs](../../blob/fatemeh/drive_compare/controllers/predictive.py) · [MPC development/results](../../blob/fatemeh/REPORT_NOTES.md)
- [MPPI implementation](../../blob/grishma-mppi/controller.py) · [method and parameters](../../blob/grishma-mppi/METHOD.md) · [frozen validation settings](../../blob/grishma-mppi/validation/frozen.json)

Additional parameter sweeps should be **small and diagnostic**, varying one major factor at a time, and performed before the frozen final comparison. Track solver failures, MPPI infeasible candidate/fallback rates, and MPC's dense-traffic stalls. Any corrected implementation must have clearly versioned results.

## 5. Evaluation protocol and comparison plan

**Primary outcome:** **Collision-free goal success** — the episode reaches the destination without any collision. Do not substitute route completion, reward, or collision-free survival without arrival.

**Required secondary outcomes** (computed consistently for all methods):

1. Destination success and episode-level vehicle-collision rate; optionally distinguish other collisions.
2. Road-departure rate (**continuous-line contact is a failure under the primary rules**).
3. Timeout rate, **stalled timeout** rate, and route completion. Suggested stall: 100 consecutive steps at or below 1 km/h and <0.005 change in route completion.
4. Travel time **among successful arrivals**, path/route efficiency, realized mean speed, and minimum observed vehicle clearance.
5. Safety cost and controller-only wall-clock decision time: mean, p95, p99, max, and fraction of actions exceeding **100 ms**. State hardware and measurement scope.

Report per-density counts, rates with **95% Wilson intervals**, and paired differences on identical seeds (e.g. exact McNemar test for binary success/collision where appropriate). Show a failure breakdown rather than only averaged reward. Use deterministic PPO inference (mean action) as the primary evaluation mode unless the team explicitly freezes a seeded stochastic protocol; report how the released expert was evaluated.

**Evaluation stages:**

1. Verify zero-traffic road following and matched initial scenarios.
2. Train/select PPO and tune MPC/MPPI **only** on their authorized training, development, or validation sets.
3. Correct MPPI's reset lifecycle and standardize MPC/MPPI's current-state information; revalidate changed controllers.
4. Freeze code/parameters and evaluate **all** controllers — **IDM, pretrained PPO expert (reference), trainable PPO, MPC, MPPI** — on identical, previously unused **3000–3099** scenario seeds and traffic densities.
5. Analyze failure cases and trade-offs: collision-free success vs traffic density, safety vs trip duration, and decision-time cost.
6. **Optional ablations:** common speed target; MPPI with the identified bicycle model; planning-horizon/sample sensitivity; 2,000-step episode cap; longer procedural maps. Label each as a **separate experiment** and do not mix its numbers into the primary table.

### Current evidence — do not confuse with definitive results

- MPC/IDM: [documented historical tests on seeds 2000–2099](../../blob/fatemeh/REPORT_NOTES.md), including 100 episodes per density. These have already been inspected and should not be used for further tuning while still being called untouched.
- MPPI: [published validation](../../blob/grishma-mppi/README.md) reports **28/30 collision-free goals** at the selected 6.5 m/s target across moving-traffic validation scenarios. **Full held-out results are not committed** in the branch inspected.
- A separately run pretrained expert vs IDM pilot exists; it is **diagnostic**, not the definitive matched five-controller evaluation.
- **No final PPO/MPC/MPPI comparison or fresh-seed 3000–3099 results are claimed here.**

## 6. Collaboration and integration

Method-specific implementations remain on their own branches. Before integration, each method owner should provide:

- Controller adapter with the shared action interface and a clearly documented observation/state contract.
- Exact development, tuning, and validation seeds **and map/density settings**; specifically, MPPI should clarify its *earlier* development seeds, distinct from the documented ten validation seeds.
- Frozen parameter snapshot, controller commit SHA, simulator commit, and reproducible launch instructions.
- Reset reproducibility and observation-access checks.
- Per-episode results plus summary tables with seed/density and outcome fields.

### Getting a branch

```bash
git clone https://github.com/FatemehNaeinian/rl-final-project.git
cd rl-final-project
git fetch origin
git switch fatemeh           # or grishma-mppi
```

### Adding your implementation

1. Create a method branch from the latest project state, then commit/push your work.
2. Document your environment, observation contract, vehicle model, controller parameters, tuning history, and evaluation results in that branch.
3. Update the branch/status table here when your implementation is ready. Do not merge incompatible environments or silently rewrite previous benchmark outputs.
