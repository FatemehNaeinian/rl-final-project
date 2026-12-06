# MetaDrive official pretrained PPO expert — model card

> **Accurate framing:** Our PPO baseline uses MetaDrive's publicly released pretrained PPO expert. We integrated it into our shared benchmark and evaluated it across four traffic densities.

This is a frozen external baseline, not an SB3 model trained by this project and not a training initializer for our separate from-scratch PPO experiments.

## Identity and provenance

- Official callable: `metadrive.examples.ppo_expert.numpy_expert.expert`.
- Pinned MetaDrive source revision: [`fe54b033…`](https://github.com/metadriverse/metadrive/blob/fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1).
- Installed weights SHA-256: `ed66fed9ecfbe7c1acd18a9d95c659119892dcc773758f40849c3390c6f38eaf`.
- Installed NumPy implementation SHA-256: `f09cdec16172fde4546903e064a3e06d59b17eef61c95677716b1be8abfa544d`.
- Evaluation mode in the recorded artifact: `deterministic=True`.
- The copied [evaluation manifest](sources/pretrained_expert_manifest.json) records the exact source and weight paths; the weights themselves are intentionally not duplicated here.

The provenance evidence is explicit but bounded. The official conversion helper declares `checkpoint_417/checkpoint-417`, removes optimizer state, drops value-network tensors, and writes `expert_weights.npz`; the evaluation helper restores that same `checkpoint_417` with Ray RLlib's `PPOTrainer`. See [the conversion helper](https://github.com/metadriverse/metadrive/blob/fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1/metadrive/examples/ppo_expert/remove_useless_state.py) and [the legacy evaluator](https://github.com/metadriverse/metadrive/blob/fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1/metadrive/examples/ppo_expert/_evaluate_expert.py). This strongly connects the bundled actor weights to that older RLlib checkpoint. The exact original training command, full resolved environment configuration, random seeds, and all training hyperparameters for that specific checkpoint are **not established** by the released files, so they are not claimed here.

## PPO in context

PPO is an **on-policy** policy-gradient method: it collects trajectories from the current policy, then performs multiple minibatch optimization epochs on a clipped surrogate objective to limit overly large policy changes. See [Schulman et al., 2017](https://arxiv.org/abs/1707.06347). MetaDrive presents PPO as one of the RL baselines in its procedural-driving research platform; see [Li et al., 2021/2022](https://arxiv.org/abs/2109.12674).

The actor stored here is not an SB3 policy. It is a NumPy reconstruction of a historical RLlib actor, as shown in [the official implementation](https://github.com/metadriverse/metadrive/blob/fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1/metadrive/examples/ppo_expert/numpy_expert.py).

## Input, actor, and action distribution

| Component | Verified property |
|---|---|
| Input | 275-element current LiDAR/ego/navigation observation. |
| LiDAR | 240 rays, 50 m range, features for four nearby vehicles; no LiDAR noise/dropout in the expert's constructed observation. |
| Actor | `275 → Linear(256) → tanh → Linear(256) → tanh → Linear(4)`. |
| Output | First two values are action means; final two are observation-dependent log standard deviations. |
| Stochastic policy | Samples `Normal(mean, exp(log_std))` independently per action dimension when `deterministic=False`. |
| Deterministic policy | Returns the two means. The evaluator passes those normalized controls to MetaDrive; `EnvInputPolicy` clamps each steering/throttle-brake control to `[-1, 1]`, the same simulator-side clipping path used by the actual run. |
| Action meaning | Two continuous normalized controls: `[steering, throttle/brake]`. |

The expert receives the **live ego vehicle**, not this project's raw SB3 observation array. Its official callable temporarily applies its sensor configuration, constructs the 275-dimensional `LidarStateObservation`, restores the vehicle configuration, then applies its historical corrections `obs[10] = 1 - obs[10]` and `obs[15] = 1 - obs[15]` exactly once. Our adapter deliberately does not repeat those corrections.

The state-dependent `log_std` head is important: this expert's Gaussian standard deviation varies with the observation. The project’s independently trained SB3 PPO policies use SB3's ordinary diagonal-Gaussian parameterization, whose learned log-standard-deviation parameter is not this actor's observation-dependent output. Their weights are neither interchangeable nor transferred.

## Reward and training provenance: known versus unknown

The frozen actor contains inference weights only; it does not encode a reward formula or a recoverable training log. In our evaluation, MetaDrive supplies its native per-step reward and safety cost; the expert run uses no added safety-reward shaping (`beta_c=0`). The original reward coefficients and any training curriculum that produced checkpoint 417 remain unknown.

For **literature/context only**, the pinned repository's separate `train_generalization_experiment.py` shows one PPO example with 1,000-step horizon, 20,000 training batch, 256 minibatch, 10 SGD iterations, learning rate `3e-4`, and `λ=0.95`; see [that example](https://github.com/metadriverse/metadrive/blob/fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1/metadrive/examples/train_generalization_experiment.py). It is not evidence that checkpoint 417 used those settings and must not be presented as its recovered configuration.

## Evaluation protocol and measured performance

We used fresh environments for every `(seed, density)` episode, validation seeds 800–899, 100 scenarios per density, traffic densities 0.00/0.05/0.10/0.20, a three-block procedural map, the common ego vehicle, native termination rules, and deterministic mean inference. The benchmark uses sensor observations for the expert; MPC/MPPI controllers have richer structured current-state access, so this is not an information-identical comparison.

The recorded expert achieved **315/400 collision-free destination successes (78.8%; 95% Wilson 74.5%–82.5%)**. Performance declines with density: 98/100, 90/100, 79/100, and 48/100 at densities 0.00, 0.05, 0.10, and 0.20. See [the complete measured table](EVALUATION_RESULTS.md) and [the per-episode records](evaluation_episodes.csv). Decision latencies reported there are policy-call timings only, not a real-time end-to-end guarantee.

## Reproducibility and limitations

Deterministic here means mean action selection, not proof of globally deterministic physics or traffic evolution. The run records the pinned source/weight hashes, uses a fresh environment for each configured seed/density pair, and keeps exact episode records. It does not establish exact historical RLlib training reproducibility, real-world safety, fairness against privileged-state controllers, or performance outside this simulator protocol. No original bundled weight, MetaDrive source file, or training artifact was modified.
