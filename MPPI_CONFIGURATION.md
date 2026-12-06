# Frozen MPPI configuration

| Setting | Value |
| --- | --- |
| Straight-road target | 8.0 m/s, reduced on curves and near traffic |
| Predictor and horizon | Kinematic bicycle, 20 decisions at 0.1 s (2 s) |
| Optimizer | 128 control sequences, temperature 5, sampler seed 0 per episode |
| Sensing | Active traffic vehicles within 50 m, current route and lane boundaries |
| Environment | [Three-block shared map and episode rules](drive_compare/shared_benchmark.json) |

The selected parameters are recorded in the [freeze manifest](results/val/end/frozen.json).

The 6.5 m/s and 9.5 m/s settings appear in the development sweep. All 400 primary validation episodes used the selected 8.0 m/s target. [Speed study](results/sweeps/dev/end/)

## Vehicle dynamics

The measured state is (x, y, ψ, v), where x and y are position in metres, ψ is heading in radians and v is speed in m/s. Normalized steering s and throttle/brake b lie in [−1, 1]. Both predictors advance x′ = x + hv cos ψ and y′ = y + hv sin ψ with h = 0.1 s. The simple model uses ψ′ = wrap(ψ + hv tan(δmax s)/L) and v′ = clip(v + h[A max(b,0) + 5 min(b,0)], 0, 15). L, δmax and dimensions are read from the ego vehicle. The reference default model has L = 2.46894 m, maximum steering 40°, and a 4.515 × 1.852 m footprint. It calculates the acceleration coefficient A = 4F/m from engine force F and vehicle mass m.

The identified alternative carries the last applied normalized steering q and sets q′ = s. Its yaw rate is v tan(0.67674862 q) / [2.46894(1 + 0.001960976 v²)]. Acceleration in m/s² is 3.36407557 max(b,0) + 11.44524805 min(b,0) − 0.02215517 v − 0.41507903. Speed is floored at zero. The identified-model experiments used this piecewise acceleration law. The coefficient file is taken from the team's published vehicle fit at revision `8367d53cfb1b1fa082aaaf79b6f885344e56502b`. MetaDrive applies engine, brake and front-wheel steering commands to a three-dimensional Bullet chassis with suspension, wheel friction and contacts. Both predictors omit individual wheels and contact dynamics. The open-loop accuracy study replayed the recorded actions through both predictors over the same 338 development windows.

At each step, MPPI evaluates Gaussian control perturbations of a shifted warm start plus deterministic braking and route-following candidates. It uses exp(−cost/temperature) weighting, hard predicted clearance checks, a weighted-plan footprint recheck and a full-braking fallback. Forward references come from the nearest route lane. The new policy caps target speed on curves using lateral acceleration 1.5 m/s² and a 2.5 m/s² braking lookahead. Predicted obstacles use constant turn rate from observed headings, clipped to ±0.8 rad/s, with footprint growth of 0.2 m per side per second. The junction-yield test uses constant-velocity extrapolation. Both calculations use observations available at the current decision.

| MPPI cost or setting | Value |
|---|---|
| Lateral-position, heading and speed squared errors | 24, 18, 3 |
| Lane-boundary excess | 1500 times squared excess beyond lane allowance |
| Action magnitude and steer/throttle change | 0.2, 2, 0.2 |
| Footprint overlap and clearance shortfall | 100000 per overlap, 2000 times squared shortfall below 0.8 m |
| Following shortfall | 12 times the squared deficit below the desired gap of 2 m + 1.2 s times ego speed + closing-speed stopping distance |
| Stop-line crossing | 100000 times squared violation, candidate rejected |
| Perturbation term | Temperature times sum of nominal command × perturbation divided by control variance |
| Sampling | Temperature 5, independent Gaussian σ = (0.12, 0.35), normalized action clipping |

## Earlier development

The initial native straight and curve checks used seed 0 without traffic (512 samples, 25 steps, 6 m/s). Controlled lead-car experiments on straight seed 0 tested stopping and following. Native trigger-traffic straight-road development used seed 0 at densities 0.05, 0.10 and 0.20, and seeds 1 and 2 at 0.20. Later SC, SX and SO block-sequence checks used seed 0 at 0, 0.20 and 0.40, with additional dense roundabout checks on seeds 1 and 2. The longer SCXO shared-map trial included seed 0 through density 0.40. A separate study tested 3, 4.5 and 6 m/s on four map/seed pairs. S (seed 3) and SO (seed 19) used density 0.40. SC (seed 7) and SX (seed 11) used density 0.20. Independent map/route/traffic seeds in the 32-case city regression and eight later city cases are enumerated in [the historical manifest](results/city_practice/historical_scenarios.csv). Custom-city district demonstration seeds 0 and 1 have different roads and traffic logic.

The documented sampling configurations include 512 samples × 25 steps and 128 × 40. The earlier changes to horizon and samples also involved clearance and guided-proposal changes, limiting causal interpretation. Speed/lateral/heading weights changed from 1/8/6 to 3/24/18 after a speed-only adjustment failed a lane-recovery check. Temperature 5 and steering/throttle noise standard deviations 0.12/0.35 are engineering defaults retained in the archived versions. The archived sweeps held both parameters fixed. Other safety costs were chosen heuristically and checked on scenario regressions.
