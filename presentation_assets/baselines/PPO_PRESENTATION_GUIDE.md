# PPO presentation guide — selected controller

## One-sentence framing

> **Our PPO baseline uses MetaDrive's publicly released pretrained PPO expert. We integrated it into our shared benchmark and evaluated it across four traffic densities.**

Call it the **selected PPO controller**, **PPO baseline**, or **pretrained PPO expert**. Do not say that our team trained its weights, that our SB3 runs achieved these results, or that MetaDrive trained it with our evaluation configuration.

## Slide 1 — Why include a learning-based controller?

- PPO maps a sensor observation directly to steering and throttle/brake, so it is a complementary learning-based baseline beside MPC and MPPI.
- It tests reactive perception-to-control behavior without hand-designing a finite-horizon objective at every decision.
- This is a system-level comparison: the expert has LiDAR/ego/navigation observations, while MPC/MPPI currently use richer structured current-state information. Do not present it as an information-identical test of optimization algorithms.

## Slide 2 — PPO method

- PPO is on-policy: collect current-policy interaction data, estimate advantages, then make multiple clipped-surrogate updates. [Schulman et al. (2017)](https://arxiv.org/abs/1707.06347).
- At deployment this frozen actor only performs inference; it does not learn during an episode.
- We evaluate its **mean action** (`deterministic=True`), rather than sampling from its Gaussian action distribution.

## Slide 3 — Actual released actor

| Item | Slide-ready specification |
|---|---|
| Observation | 275 dimensions: 240 LiDAR rays over 50 m, four-neighbor features, ego/navigation state. |
| Network | `275 → 256 tanh → 256 tanh → 4`. |
| Output | 2 mean controls + 2 observation-dependent log standard deviations. |
| Control | Normalized `[steering, throttle/brake]`; MetaDrive clamps controls to `[-1, 1]`. |
| Compatibility detail | The official callable builds its own observation and flips historical indices 10 and 15 once. |

Suggested visual: draw the five boxes above; label the final four-vector “mean(2), log σ(2)” and the deterministic branch “take mean.” Do not draw an SB3 logo or describe this actor as an SB3 checkpoint.

## Slide 4 — Experimental setup

- Validation seeds: 800–899; 100 fresh episodes per density; 400 episodes total.
- Densities: 0.00, 0.05, 0.10, 0.20; procedural three-block roads; common ego vehicle.
- Native MetaDrive terminal conditions; 0.1 s decisions and 1,000-step (100 s) horizon.
- The evaluation uses deterministic expert inference and creates/closes a fresh environment per `(seed, density)` case.

## Slide 5 — Result to show

| Density | Expert collision-free destination success | IDM collision-free destination success |
|---:|---:|---:|
| 0.00 | 98/100 | 87/100 |
| 0.05 | 90/100 | 72/100 |
| 0.10 | 79/100 | 52/100 |
| 0.20 | 48/100 | 28/100 |
| **Overall** | **315/400** | **239/400** |

Speaker note: success falls as density rises. At density 0.20, the expert has 39% recorded collision rate, 6% road-departure rate, and 7% timeout rate. Present uncertainty intervals and the rest of the failure breakdown from [EVALUATION_RESULTS.md](EVALUATION_RESULTS.md), not just a single average.

## Slide 6 — Videos, computation, and limitations

- The [verified replay panel](README.md#matched-validation-video-panel) has 40 ego-view videos: seeds 800–804 × four densities × IDM/expert. They are 640×360 H.264 at one captured decision every 0.1 s and 10 FPS.
- `exact_match` in [videos/index.csv](videos/index.csv) means outcome, steps, and route completion matched the source record. One IDM density-0.20 replay is explicitly labeled `illustrative_replay_mismatch`; it does not change the result table.
- Expert policy-call timing averages roughly 3.6–3.9 ms across density groups in this evaluation, but that excludes simulator/rendering/end-to-end latency.
- The released checkpoint's exact training configuration and original learning curves are unavailable. Do not manufacture a training-loss plot.

## Supplementary — separate project SB3 experiments

The from-scratch SB3 PPO work is exploratory and is **not** the selected presentation controller. Its literature-guided Stage 1 run completed its authorized 499,712 transitions (61 rollouts, native reward, seed 303) without a catastrophic KL excursion or fully collapsed steering, but it did not pass the preregistered continuation gate: the final zero-traffic development panel had 54.31% mean route completion, 2/16 arrivals, and 14/16 road departures. The Stage 2 recommendation is therefore `false`. These development-only findings are supplementary; they neither train nor validate the released MetaDrive expert.

## Sources

- [Official expert NumPy implementation](https://github.com/metadriverse/metadrive/blob/fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1/metadrive/examples/ppo_expert/numpy_expert.py)
- [MetaDrive paper](https://arxiv.org/abs/2109.12674)
- [PPO paper](https://arxiv.org/abs/1707.06347)
- [Detailed local model card](PPO_EXPERT_MODEL_CARD.md)
- [Measured results and audit trail](EVALUATION_RESULTS.md)
