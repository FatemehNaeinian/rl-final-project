# Official pretrained MetaDrive PPO expert — model card

This is MetaDrive's released frozen NumPy PPO expert, used only as an external evaluation reference. It is not initialized from, trained by, or interchangeable with this project's SB3 PPO policies.

- Callable: `metadrive.examples.ppo_expert.numpy_expert.expert`
- Weights SHA-256: `ed66fed9ecfbe7c1acd18a9d95c659119892dcc773758f40849c3390c6f38eaf`
- Source SHA-256: `f09cdec16172fde4546903e064a3e06d59b17eef61c95677716b1be8abfa544d`
- Evaluation action mode: deterministic = `True`
- Observation handling: the official callable receives the live ego vehicle and builds its own 275-element ego/LiDAR observation, including its historical index-10/index-15 handling exactly once.

The copied [evaluation manifest](sources/pretrained_expert_manifest.json) records the pinned source and weights paths. Weights are not duplicated in this repository.
