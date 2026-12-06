# IDM and official pretrained PPO expert — validation results

These are existing deterministic validation evaluations: seeds 800–899, four traffic densities, three procedural blocks, 0.1-second controls, and a 1,000-step horizon. No policy was retrained.

| Controller | Density | Collision-free destination success | Collision rate | Road departure | Timeout | Mean route completion | Successful duration (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| IDM | 0.00 | 87/100 | 0% | 13% | 0% | 91.7% | 42.3 |
| IDM | 0.05 | 72/100 | 13% | 15% | 0% | 84.1% | 42.6 |
| IDM | 0.10 | 52/100 | 33% | 15% | 0% | 71.9% | 43.2 |
| IDM | 0.20 | 28/100 | 60% | 8% | 4% | 60.6% | 46.6 |
| Pretrained PPO expert | 0.00 | 98/100 | 0% | 2% | 0% | 97.4% | 37.7 |
| Pretrained PPO expert | 0.05 | 90/100 | 6% | 4% | 0% | 94.9% | 40.7 |
| Pretrained PPO expert | 0.10 | 79/100 | 18% | 3% | 0% | 88.8% | 44.4 |
| Pretrained PPO expert | 0.20 | 48/100 | 39% | 6% | 7% | 74.4% | 51.4 |

IDM is MetaDrive's built-in rule-based lane-following/IDM controller. The official expert is MetaDrive's bundled frozen PPO policy; it consumes MetaDrive's 275-dimensional ego/LiDAR interface and constructs its own corrected observation. It is not one of this project's independently trained PPO policies.

Source data and per-episode records: [evaluation_episodes.csv](evaluation_episodes.csv), [IDM source](sources/idm_validation.csv), and [official-expert source](sources/pretrained_expert_validation.csv).
