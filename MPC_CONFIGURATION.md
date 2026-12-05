# MPC: model, configuration, experiments and frozen settings

Everything the team checklist (2026-12-04) asks for about the MPC, in one place. Code: `drive_compare/controllers/mpc.py`
(optimization), `drive_compare/controllers/predictive.py` (`CostWeights`, reference, prediction),
`drive_compare/vehicle_model.py` + `vehicle_params.json` (model). Environment: `drive_compare/env.py`.

## 1. Environment and information

- MetaDrive 0.4.3, commit `fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1`, `MetaDriveEnv`, `map=3`, 3 lanes of 3.5 m,
  densities 0 / 0.05 / 0.10 / 0.20, `traffic_mode="trigger"`, `random_traffic=False`, `accident_prob=0`, physics step
  0.02 s, `decision_repeat=5` (0.1 s per control step), 1000 steps, `vehicle_model="default"`, native termination
  (`out_of_road_done`, `on_continuous_line_done`, `crash_vehicle_done`, `crash_object_done` all True). All of these are
  written out in `env_config` (checked: maps and IDM episodes are identical to MetaDrive's defaults). The default
  vehicle's engine and brake forces are drawn per scenario seed (750–850 N, 80–180 N), identically for every policy.
- A fresh environment for every episode (MetaDrive's `reset()` leaves physics state behind).
- **Information (privileged current state):** ego pose, speed and previous steering command; the route centreline
  and its lane boundaries; position, velocity, heading and size of every **currently active** traffic vehicle within
  **50 m**, read from the simulator. Trigger-pending vehicles (parked on blocks the ego has not reached) are excluded
  (they were ~1% of vehicles within 50 m). No future traffic trajectories.

## 2. State, action and vehicle model

State x = [p_x, p_y, ψ, v, δ⁻] (position m, heading rad, speed m/s, previous normalized steering command);
action u = [δ, τ] ∈ [−1, 1]² (MetaDrive's normalized steering and throttle/brake, optimized directly). Δt = 0.1 s.

```
p_x[k+1] = p_x[k] + Δt · v[k] · cos ψ[k]
p_y[k+1] = p_y[k] + Δt · v[k] · sin ψ[k]
ψ[k+1]   = ψ[k] + Δt · (v[k] / L) · tan(k_δ · δ⁻[k]) / (1 + k_u · v[k]²)      (steering acts one step late)
v[k+1]   = max(v[k] + Δt · a[k], 0),   a[k] = c_t·max(τ,0) + c_b·min(τ,0) + c_d·v[k] + c_0
δ⁻[k+1]  = δ[k]
```

| Parameter | Value | Source |
|---|---|---|
| L (wheelbase) | 2.47 m | MetaDrive vehicle geometry (front + rear wheelbase) |
| k_δ (steering gain) | 0.677 | least-squares fit to MetaDrive (`scripts/sysid.py`), yaw-rate R² 0.93 (0.74 without the delay) |
| k_u (speed-dependent steering) | 0.00196 s²/m² | same fit |
| c_t / c_b (throttle / brake) | 3.364 / 11.445 m/s² | longitudinal fit, R² 0.97, across the per-seed engine/brake forces |
| c_d / c_0 (drag / constant) | −0.0222 s⁻¹ / −0.415 m/s² | same fit |
| ego length / width | 4.515 / 1.852 m | MetaDrive |

The kinks (throttle/brake switch, zero-speed clamp) are smoothed with max(z,0) ≈ ½(z + √(z² + 0.02²)) inside the
optimizer only.

**Open-loop accuracy against MetaDrive** (`scripts/validate_model.py`, 30 development episodes without traffic,
4,380 samples, tracker + action noise; `results/model_validation.csv`), median / 90th percentile:

| Horizon | Position | Heading | Speed | Position, same model without the steering delay |
|---|---|---|---|---|
| 0.5 s | 0.10 / 0.24 m | 1.1 / 3.2° | 0.08 / 0.19 m/s | 0.12 / 0.29 m |
| 1 s | 0.19 / 0.44 m | 1.6 / 4.5° | 0.12 / 0.28 m/s | 0.25 / 0.59 m |
| 2 s | 0.46 / 0.96 m | 2.3 / 6.0° | 0.18 / 0.40 m/s | 0.59 / 1.31 m |
| 4 s | 1.34 / 2.56 m | 3.3 / 8.2° | 0.25 / 0.59 m/s | 1.53 / 3.11 m |

## 3. Optimization problem

Every 0.1 s: minimize over u[0..H−1] the sum of stage costs on the predicted states plus a terminal cost, subject to
the model above and |δ|, |τ| ≤ 1; apply u[0]. H = 20 (2 s).

- **Route:** w_e·e² + w_ψ·(ψ − ψ_ref)² + w_v·(v − v_des)², e = lateral offset from a reference on the road's middle
  lane (spaced by the previous plan's speeds); v_des = min(target speed, √(a_lat / curvature)). No along-track term.
- **Road edge:** w_b·(max(e + c − b⁺, 0)² + max(b⁻ − e + c, 0)²), band = drivable width minus half the car width and
  a 0.8 m margin; c = (L_car/2)·|sin(ψ − ψ_ref)| for the front corner.
- **Safety:** w_p·Σ_j exp(−q_j/2), q_j = (Δs/a_j)² + (Δn/b_j)² in vehicle j's frame, a_j = (L_j + L_car)/2 + 2.0 m,
  b_j = (W_j + W_car)/2 + 0.8 m, 10 nearest vehicles, constant-velocity prediction.
- **Control:** w_δ·δ² + w_τ·τ² + w_Δδ·(Δδ)² + w_Δτ·(Δτ)².
- **Terminal:** w_f·(w_e·e² + w_ψ·(ψ − ψ_ref)² + w_v·(v − v_des)²) at step H.

**Solver:** CasADi Opti + IPOPT (MUMPS, one thread), problem built once, parameters updated each step, warm start
from the previous plan shifted by one step (heading kept on the same ±π branch), max 60 iterations, tolerance 1e-4
(acceptable 1e-2), 0.5 s wall-clock safety cap (never reached; the iteration cap is binding, so runs are exactly
reproducible).

## 4. Frozen configuration: tuned parameters vs chosen defaults

| Parameter | Value | Status |
|---|---|---|
| Target speed | 8.0 m/s | chosen initially; **confirmed by the Dec 4 sweep** (6.5 / 8.0 / 9.5) |
| Horizon | 20 × 0.1 s | chosen initially; **confirmed by the Dec 4 sweep** (15 / 20 / 30) |
| Reference lane | middle lane | **tuned** (spawn lane left the road on tight junctions) |
| Max lateral acceleration a_lat | 1.5 m/s² | **tuned** (3.0 tested) |
| Road-edge weight w_b, margin | 2000, 0.8 m | **tuned** (500, 0.5 m tested) |
| Terminal weight w_f | 2 | **tuned** (0 and 5 tested) |
| Safety cost shape | Gaussian | **tuned** (hinge tested on the earlier intersection setup) |
| Safety lateral margin | 0.8 m | **tuned** (0.4 m tested) |
| IPOPT limit | 60 iterations (+0.5 s cap) | **tuned** (80 ms wall-clock cap made results load-dependent; 25 iterations tested) |
| Model smoothing ε | 0.02 | **tuned** on the earlier intersection setup (exact model: 5–7% failed solves) |
| w_e, w_ψ, w_v | 2, 2, 0.5 | chosen default, not tuned |
| w_δ, w_τ, w_Δδ, w_Δτ | 0.1, 0.05, 2, 0.5 | chosen default, not tuned |
| w_p, longitudinal margin, vehicles | 200, 2.0 m, 10 | chosen default, not tuned |
| Sensing radius | 50 m, active vehicles | team protocol |

## 5. Seeds

| Seeds | Use |
|---|---|
| 200–299 | development (tuning history below, Dec 4 sweep) |
| 800–899 | validation (configuration check, no tuning) |
| 0–99 | preliminary held-out run before the team protocol (`results/test_prev/`) |
| 2000–2099 | earlier test set, already reported (`results/test/`) |
| 3000–3099 | definitive final test, **not used** until every controller is frozen |

## 6. Candidates tested and selection criteria

Criteria, in order: collision-free success; then vehicle collisions and road departures; then timeouts / stalls and
travel time; then decision time. A change is kept only if it fixes a diagnosed failure or improves the first criteria
on development seeds, not for differences within noise (paired exact McNemar test on the same seeds).

**Tuning history** (development seeds 200–299, collision-free success at densities 0 / 0.05 / 0.10 / 0.20):

| Version | 0 | 0.05 | 0.10 | 0.20 |
|---|---|---|---|---|
| first MPC on this protocol (spawn lane, 3.0 m/s², 0.5 m, w_b 500) | 0.80 | 0.80 | 0.81 | 0.63 |
| + middle lane, 1.5 m/s², 0.8 m, w_b 2000, iteration cap | 0.99 | 0.99 | 0.96 | 0.79 |
| + terminal weight 2 | 1.00 | 1.00 | 0.99 | 0.78 |
| tested, rejected: terminal weight 5 | 0.97 | 0.99 | 0.99 | 0.81 |
| tested, rejected: lateral safety margin 0.4 m | – | – | 0.97 | 0.75 |
| tested, rejected: 25 IPOPT iterations | – | – | 0.96 | 0.77 |

**Dec 4 sweep** (development seeds 200–299, 100 per density, MetaDrive termination, one factor at a time;
`results/sweeps/dev_sweep_summary.csv`). Density 0.10 / 0.20:

| Target speed, horizon | Collision-free success | Collision | Timeout | Avg speed (m/s) | Travel time (s) | Decision p95 / max (ms) |
|---|---|---|---|---|---|---|
| 6.5 m/s, 20 | 0.98 / 0.76 | 0.01 / 0.03 | 0.00 / 0.20 | 6.2 / 4.9 | 59.5 / 66.1 | 10.1 / 257 |
| **8.0 m/s, 20 (frozen)** | **0.99 / 0.78** | 0.01 / 0.06 | 0.00 / 0.15 | 7.1 / 5.4 | 52.4 / 62.6 | 11.4 / 242 |
| 9.5 m/s, 20 | 0.96 / 0.78 | 0.02 / 0.07 | 0.00 / 0.13 | 7.5 / 5.5 | 49.4 / 62.8 | 13.0 / 264 |
| 8.0 m/s, 15 | 1.00 / 0.80 | 0.00 / 0.04 | 0.00 / 0.13 | 7.1 / 5.5 | 52.5 / 63.1 | 10.7 / 189 |
| 8.0 m/s, 30 | 0.97 / 0.75 | 0.02 / 0.04 | 0.01 / 0.20 | 7.0 / 5.2 | 52.4 / 62.2 | 13.5 / 424 |

At densities 0 and 0.05 every configuration reaches 0.99–1.00. No variant differs significantly from the frozen
configuration (paired McNemar p ≥ 0.25 at 0.10 and 0.20). A lower target speed did not make the MPC safer: 6.5 m/s
gave more timeouts in dense traffic and longer routes; 9.5 m/s was faster with light traffic but had more collisions
and road departures at 0.10–0.20. A 30-step horizon did not reduce stalling (more timeouts) and cost 30–40% more
computation; 15 steps was equivalent but had more road departures at 0.20. So 8.0 m/s and 20 steps stay.

## 7. Decision time (frozen configuration)

Pooled over all decisions on development seeds (12 evaluations in parallel on a 16-core CPU): mean 5.8–7.6 ms,
95th percentile 8.8–11.4 ms, maximum 252 ms; 0.04–0.08% of decisions exceed the 100 ms control interval. The
outliers are operating-system page-fault stalls, not solver effort (diagnosed on the earlier test set). A mean
below 100 ms is not a hard real-time guarantee.

## 8. Validation (seeds 800–899, frozen configuration)

Same code as the final evaluation (active vehicles only, explicit environment settings);
`results/sweeps/val/end/mpc_v8.0_h20/`. Collision-free success at densities 0 / 0.05 / 0.10 / 0.20:

| | 0 | 0.05 | 0.10 | 0.20 |
|---|---|---|---|---|
| **MPC (frozen)** | **1.00** | **0.99** | **0.98** | **0.89** |
| IDM | 0.87 | 0.72 | 0.52 | 0.28 |

At 0.20 the MPC's failures are 9 timeouts (all but 2 ending in a stall) and 2 collisions. Decision time: mean
5.9–7.3 ms, 95th percentile 8.9–10.6 ms, maximum 254 ms,
0.04–0.08% of decisions over 100 ms. Compared with the validation run before the
active-vehicles-only change, one episode of 400 changed.

## 9. Final evaluation and reproducibility

- Final test: seeds 3000–3099, once, after every controller is frozen (pending). Earlier test set 2000–2099:
  collision-free success MPC 1.00 / 0.99 / 0.97 / 0.81 vs IDM 0.85 / 0.83 / 0.62 / 0.23 (`results/test/end/`).
- Reproduce: `python scripts/run_parallel.py --split <split> --controllers mpc --rules end --tag <name> --set
  target_speed=8.0 horizon=20`. Results are exactly reproducible per seed (fresh environment per episode, iteration
  cap binding).
