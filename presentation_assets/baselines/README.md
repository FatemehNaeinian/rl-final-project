# Presentation baseline assets

- [Evaluation sheet](EVALUATION_RESULTS.md)
- [Per-density summary](evaluation_summary.csv)
- [Verified per-episode records](evaluation_episodes.csv)
- [Official expert model card](OFFICIAL_PRETRAINED_EXPERT_MODEL_CARD.md)
- [Presentation guide](PRESENTATION_GUIDE.md)
- [Source provenance](source_provenance.json)
- [Video index](videos/index.csv)

## Representative validation replays

- [IDM — density 0.00, seed 800](videos/idm/density_0.00_seed_800.mp4) — `exact_match`
- [Pretrained PPO expert — density 0.00, seed 800](videos/pretrained_expert/density_0.00_seed_800.mp4) — `exact_match`
- [IDM — density 0.05, seed 800](videos/idm/density_0.05_seed_800.mp4) — `exact_match`
- [Pretrained PPO expert — density 0.05, seed 800](videos/pretrained_expert/density_0.05_seed_800.mp4) — `exact_match`
- [IDM — density 0.10, seed 800](videos/idm/density_0.10_seed_800.mp4) — `exact_match`
- [Pretrained PPO expert — density 0.10, seed 800](videos/pretrained_expert/density_0.10_seed_800.mp4) — `exact_match`
- [IDM — density 0.20, seed 802](videos/idm/density_0.20_seed_802.mp4) — `exact_match`
- [Pretrained PPO expert — density 0.20, seed 802](videos/pretrained_expert/density_0.20_seed_802.mp4) — `exact_match`

Videos are new visual replays of preselected validation episodes. `exact_match` means their observed outcome, steps, and route completion matched the recorded evaluation; `illustrative_replay_mismatch` does not alter the published quantitative result.
