# Seed-802 Chase-Camera Slide Results

These are the three verified presentation videos for validation seed 802 at
traffic density 0.20.  They use the exact 904x384 main-camera/top-down layout
from `fatemeh@32d40cb0093fb71bdcaca03eee1ebdadb5cebb0f`:

- `idm/density_0.20_seed_802.mp4` — 209 simulation steps, vehicle collision.
- `pretrained_expert/density_0.20_seed_802.mp4` — 236 simulation steps,
  vehicle collision.
- `frozen_mppi/density_0.20_seed_802.mp4` — 585 simulation steps, success.

Each MP4 is H.264/yuv420p at 10 fps and has a matching per-video manifest
with its SHA-256, frame count, observed outcome, reset fingerprint, and
rendering details.  `comparison_manifest.json` establishes that the three
complete reset fingerprints match.  The Frozen MPPI video is a separate,
verified replay of its saved action trace; it is not part of the independent
400-video Linux rollout experiment.
