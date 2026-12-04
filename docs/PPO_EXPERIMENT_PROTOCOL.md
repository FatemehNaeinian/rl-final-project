# PPO protocol and measurement contract

## Environment and seeds

The factory in `ppo.env` enforces the shared MetaDriveEnv benchmark: three procedural blocks, three 3.5-m lanes, densities 0/.05/.10/.20, trigger traffic, no random traffic, no accident objects, 0.02-s physics with repeat 5, continuous two-dimensional actions, and native 1,000-step termination behavior. Every evaluation episode creates and closes a fresh environment.

Training workers draw and log actual scenario seeds only from 0–799. Validation uses 800–899. The fresh final split 3000–3099 is rejected by training and must remain untouched until configurations are frozen. Seed sequences depend on the run seed and worker index, are serialized with checkpoints, and are tested for authorization and cross-worker diversity.

The default four-worker training layout assigns one fixed density to each worker in the order `0.00, 0.05, 0.10, 0.20`; it is a uniform four-density mixture across parallel rollouts, not a hidden curriculum. The run seed initializes PPO/action sampling, while each worker index derives a distinct scenario-seed generator.

## Observation and action contract

PPO receives the raw current MetaDrive `LidarStateObservation`: 240 50-m LiDAR ranges, features for four nearby vehicles, and ego/navigation features, for a finite float32 vector of dimension 275. The factory explicitly requests four nearby vehicles because the default has zero.

The two historical index flips in MetaDrive's released expert are **not** applied to new SB3 policies. They are a correction coupled to the expert's old trained input convention. Training and evaluation use the same raw current convention. The optional expert evaluator creates and corrects its own input internally, so it cannot double-correct the new PPO observation.

The action is `[steering, throttle_brake]` in `[-1, 1]^2`. Integration testing verifies the `EnvInputPolicy` action is the action handed to the ego vehicle.

## Reward and model selection

The wrapper preserves MetaDrive's native reward and physical transition, and supplies:

\[
r_{\mathrm{shaped}}=r_{\mathrm{native}}-\beta_c\,\mathrm{info}["cost"].
\]

MetaDrive cost is event-based (out-of-road, vehicle collision, or object collision); it is not a proximity penalty or safety guarantee. The wrapper logs native/shaped reward, cost, penalty, and beta each step.

Early diagnostics use fixed seeds 800–809 at configurable intervals. Full checkpoint selection uses all seeds 800–899 at configurable longer intervals and at completion. Rank candidates by macro-average collision-free destination success, then lower collision rate, then higher route completion. Do not select beta or a checkpoint using the final split.

## Evaluation records

Evaluation uses deterministic PPO mean actions by default, fresh environments, and no optimizer updates. Per-episode CSV and aggregate JSON distinguish destination success, collision-free success, collision types, road departure, timeout, route completion, safety cost, speed, native/shaped reward, action saturation, and controller-only latency. Binary rates include 95% Wilson intervals.

Stalling is diagnostic only: 100 consecutive decisions at or below 1 km/h and less than .005 route-completion change across the corresponding 100 transitions. It never terminates an episode.
