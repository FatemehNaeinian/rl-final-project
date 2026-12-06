# Presentation package — IDM and selected PPO controller

> **Our PPO baseline uses MetaDrive's publicly released pretrained PPO expert. We integrated it into our shared benchmark and evaluated it across four traffic densities.**

## Start here

- [PPO expert model card](PPO_EXPERT_MODEL_CARD.md): provenance, actual actor, observation/action contract, evaluation behavior, and limitations.
- [PPO presentation guide](PPO_PRESENTATION_GUIDE.md): compact six-slide outline and speaker notes.
- [Evaluation results](EVALUATION_RESULTS.md): measured results, uncertainty intervals, failure modes, latency, and audit trail.
- [Per-density quantitative CSV](evaluation_summary.csv) and [per-episode records](evaluation_episodes.csv).
- [Video verification index](videos/index.csv) and the 40-video matched replay panel below.
- [Source provenance](source_provenance.json).

The independently trained SB3 PPO work is a separate exploratory research effort. It neither produced nor initialized the released expert weights, and its results are not substituted for the baseline below.

## Matched validation video panel

The panel contains `40/40` indexed videos: seeds 800–804 × densities 0.00/0.05/0.10/0.20 × IDM / official pretrained expert. Each MP4 is a new deterministic visual replay of a preselected source episode; it is not a new 400-episode evaluation.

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

Videos use GPU EGL offscreen rendering, an ego-view RGB camera, 640×360 H.264/yuv420p, and every 0.1-second decision captured and encoded at 10 FPS. `exact_match` means outcome, steps, and route completion matched the published source episode. `illustrative_replay_mismatch` is explicitly a separate execution and never changes the quantitative result sheet.

## Regenerate or verify media

The committed videos have already been verified. The reproducible renderer and preflight live in [`scripts/render_baseline_videos.py`](../../scripts/render_baseline_videos.py); commands and renderer requirements are in the [PPO presentation guide](PPO_PRESENTATION_GUIDE.md#slide-6--videos-computation-and-limitations). Do not rerun the 400-episode evaluation to regenerate videos.
