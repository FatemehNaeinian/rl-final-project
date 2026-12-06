# Presentation baseline assets

- [Evaluation sheet](EVALUATION_RESULTS.md)
- [Per-density summary](evaluation_summary.csv)
- [Verified per-episode records](evaluation_episodes.csv)
- [Official expert model card](OFFICIAL_PRETRAINED_EXPERT_MODEL_CARD.md)
- [Presentation guide](PRESENTATION_GUIDE.md)
- [Source provenance](source_provenance.json)
- [Video index](videos/index.csv)

## Matched validation video panel

The panel contains 40 planned videos: seeds 800–804 × densities 0.00/0.05/0.10/0.20 × two controllers. `40/40` replay records are currently present in [videos/index.csv](videos/index.csv).

### IDM

| Density | Seed | Source outcome | Replay | Verification |
|---:|---:|---|---|---|
| 0.00 | 800 | `success` | [MP4](videos/idm/density_0.00_seed_800.mp4) | `exact_match` |
| 0.00 | 801 | `success` | [MP4](videos/idm/density_0.00_seed_801.mp4) | `exact_match` |
| 0.00 | 802 | `success` | [MP4](videos/idm/density_0.00_seed_802.mp4) | `exact_match` |
| 0.00 | 803 | `success` | [MP4](videos/idm/density_0.00_seed_803.mp4) | `exact_match` |
| 0.00 | 804 | `success` | [MP4](videos/idm/density_0.00_seed_804.mp4) | `exact_match` |
| 0.05 | 800 | `success` | [MP4](videos/idm/density_0.05_seed_800.mp4) | `exact_match` |
| 0.05 | 801 | `success` | [MP4](videos/idm/density_0.05_seed_801.mp4) | `exact_match` |
| 0.05 | 802 | `crash_vehicle` | [MP4](videos/idm/density_0.05_seed_802.mp4) | `exact_match` |
| 0.05 | 803 | `success` | [MP4](videos/idm/density_0.05_seed_803.mp4) | `exact_match` |
| 0.05 | 804 | `crash_vehicle` | [MP4](videos/idm/density_0.05_seed_804.mp4) | `exact_match` |
| 0.10 | 800 | `success` | [MP4](videos/idm/density_0.10_seed_800.mp4) | `exact_match` |
| 0.10 | 801 | `success` | [MP4](videos/idm/density_0.10_seed_801.mp4) | `exact_match` |
| 0.10 | 802 | `crash_vehicle` | [MP4](videos/idm/density_0.10_seed_802.mp4) | `exact_match` |
| 0.10 | 803 | `success` | [MP4](videos/idm/density_0.10_seed_803.mp4) | `exact_match` |
| 0.10 | 804 | `crash_vehicle` | [MP4](videos/idm/density_0.10_seed_804.mp4) | `exact_match` |
| 0.20 | 800 | `success` | [MP4](videos/idm/density_0.20_seed_800.mp4) | `exact_match` |
| 0.20 | 801 | `success` | [MP4](videos/idm/density_0.20_seed_801.mp4) | `exact_match` |
| 0.20 | 802 | `crash_vehicle` | [MP4](videos/idm/density_0.20_seed_802.mp4) | `exact_match` |
| 0.20 | 803 | `timeout` | [MP4](videos/idm/density_0.20_seed_803.mp4) | `illustrative_replay_mismatch` |
| 0.20 | 804 | `success` | [MP4](videos/idm/density_0.20_seed_804.mp4) | `exact_match` |

### Official pretrained PPO expert

| Density | Seed | Source outcome | Replay | Verification |
|---:|---:|---|---|---|
| 0.00 | 800 | `success` | [MP4](videos/pretrained_expert/density_0.00_seed_800.mp4) | `exact_match` |
| 0.00 | 801 | `success` | [MP4](videos/pretrained_expert/density_0.00_seed_801.mp4) | `exact_match` |
| 0.00 | 802 | `success` | [MP4](videos/pretrained_expert/density_0.00_seed_802.mp4) | `exact_match` |
| 0.00 | 803 | `success` | [MP4](videos/pretrained_expert/density_0.00_seed_803.mp4) | `exact_match` |
| 0.00 | 804 | `success` | [MP4](videos/pretrained_expert/density_0.00_seed_804.mp4) | `exact_match` |
| 0.05 | 800 | `success` | [MP4](videos/pretrained_expert/density_0.05_seed_800.mp4) | `exact_match` |
| 0.05 | 801 | `success` | [MP4](videos/pretrained_expert/density_0.05_seed_801.mp4) | `exact_match` |
| 0.05 | 802 | `success` | [MP4](videos/pretrained_expert/density_0.05_seed_802.mp4) | `exact_match` |
| 0.05 | 803 | `crash_vehicle` | [MP4](videos/pretrained_expert/density_0.05_seed_803.mp4) | `exact_match` |
| 0.05 | 804 | `success` | [MP4](videos/pretrained_expert/density_0.05_seed_804.mp4) | `exact_match` |
| 0.10 | 800 | `success` | [MP4](videos/pretrained_expert/density_0.10_seed_800.mp4) | `exact_match` |
| 0.10 | 801 | `success` | [MP4](videos/pretrained_expert/density_0.10_seed_801.mp4) | `exact_match` |
| 0.10 | 802 | `crash_vehicle` | [MP4](videos/pretrained_expert/density_0.10_seed_802.mp4) | `exact_match` |
| 0.10 | 803 | `success` | [MP4](videos/pretrained_expert/density_0.10_seed_803.mp4) | `exact_match` |
| 0.10 | 804 | `success` | [MP4](videos/pretrained_expert/density_0.10_seed_804.mp4) | `exact_match` |
| 0.20 | 800 | `success` | [MP4](videos/pretrained_expert/density_0.20_seed_800.mp4) | `exact_match` |
| 0.20 | 801 | `crash_vehicle` | [MP4](videos/pretrained_expert/density_0.20_seed_801.mp4) | `exact_match` |
| 0.20 | 802 | `crash_vehicle` | [MP4](videos/pretrained_expert/density_0.20_seed_802.mp4) | `exact_match` |
| 0.20 | 803 | `timeout` | [MP4](videos/pretrained_expert/density_0.20_seed_803.mp4) | `exact_match` |
| 0.20 | 804 | `success` | [MP4](videos/pretrained_expert/density_0.20_seed_804.mp4) | `exact_match` |

Videos are fresh visual replays of preselected validation episodes. `exact_match` means their observed outcome, steps, and route completion matched the recorded evaluation; `illustrative_replay_mismatch` does not alter the published quantitative result.
