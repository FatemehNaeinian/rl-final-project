# Baseline presentation guide

## What is being compared

- **IDM:** MetaDrive's built-in rule-based lane-following/IDM controller.
- **Official pretrained PPO expert:** MetaDrive's frozen released expert, an external reference rather than one of the project's newly trained SB3 policies.

Both published sheets use 100 validation seeds (800–899) at each density 0.00, 0.05, 0.10, and 0.20, with three procedural road blocks, 0.1 s controls, and a 1,000-step horizon. The sheets are copies of existing 400-episode artifacts, not measurements from video generation.

## How to present the videos

The presentation panel contains 40 videos: seeds 800–804, all four densities, and both controllers. Each MP4 is a fresh deterministic replay of a preselected recorded validation case. It preserves the original controller and scenario configuration while adding only an offscreen RGB camera and optional top-down inset. The replay index compares outcome, steps, and route completion to the source record. `exact_match` confirms those fields matched; any other status is explicitly a separate execution and does not change the result sheet.

The renderer captures every 0.1-second environment decision and encodes at 10 FPS. Videos are H.264/yuv420p, 640×360, with the ego view as the primary image.

## GPU rendering and verification

Run these commands from the isolated presentation worktree on the GPU host. They deliberately do not use Xvfb; the renderer requests Panda3D `p3headlessgl` with an offscreen EGL window before importing MetaDrive.

```bash
source /home/stavan/miniconda3/etc/profile.d/conda.sh
conda activate project9-ppo-cu121
cd /home/stavan/s5/MD/rl-final-project-presentation
export CUDA_VISIBLE_DEVICES=0
export SDL_VIDEODRIVER=dummy
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
python scripts/build_baseline_presentation.py
python scripts/render_baseline_videos.py --preflight
python scripts/render_baseline_videos.py
python scripts/render_baseline_videos.py --verify-only
find presentation_assets/baselines/videos -type f -name '*.mp4' -print
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames -of default=nw=1 presentation_assets/baselines/videos/idm/density_0.00_seed_800.mp4
```

The preflight and each replay reject anything other than NVIDIA offscreen EGL/headless rendering. Do not publish unless `render_preflight.json` says `passed`, `--verify-only` reports 40 videos, and `videos/index.csv` has been reviewed for replay mismatches.

The renderer is resumable: it decodes and reuses a previously indexed MP4, renders only missing cases, and atomically updates `videos/index.csv` after each validated replay. Rerun the same render command after an interruption; do not delete the eight already verified videos.

## Files

- [Results table](EVALUATION_RESULTS.md)
- [Per-episode data](evaluation_episodes.csv)
- [Video verification index](videos/index.csv)
- [Official expert model card](OFFICIAL_PRETRAINED_EXPERT_MODEL_CARD.md)
