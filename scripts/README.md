# MPPI scripts

Run commands from the root of the `grishma-mppi` checkout. The camera layout is forward-facing ego on the left and bird’s-eye on the right. Both panels advance together at 10 Hz. [Available recordings](../videos/README.md)

## Render on a compute node

Use a 64-bit Python 3.11 environment, the pinned dependencies, MetaDrive 0.4.3 assets, and an OpenGL-capable compute node. Use the cluster’s normal allocation procedure. If its OpenGL setup requires a display, run inside the cluster’s supported virtual display. The source trajectories were recorded on Windows, so run the pilot before a Linux batch.

```bash
python -m pip install -r requirements.txt imageio-ffmpeg==0.8.2
python -m metadrive.pull_asset
python scripts/make_eval_videos.py --seed 808 --density 0.20 --replay-missing
```

Open `videos/validation/d0.20/mppi_s808.mp4` after the pilot succeeds. The replay checks the reset fingerprint, ego position, heading, speed, route completion, collision flags and terminal outcome against the saved record. The compositor checks the frame count, size, rate and timestamps for both source views and the output. A mismatch raises an error before a new episode video is published to the output directory. Keep the original evaluation records and tolerances if the platform produces a different replay.

After checking the pilot, run the following command to render the remaining episodes.

```bash
python scripts/make_eval_videos.py --replay-missing
```

The script processes one episode at a time. It checks existing combined videos, joins any available source views and replays the saved actions when source views are missing. It writes one MP4 at `videos/validation/d<density>/mppi_s<seed>.mp4` and refreshes `videos/README.md`. To split the work between teammates, use separate checkouts and assign different densities with `--density 0.05`, for example. Return the new MP4s to Grishma with their density folders intact. After gathering files, run `python scripts/make_eval_videos.py --index-only` in the receiving checkout. These commands run locally on the compute node and require no GitHub publishing credentials.

## Other commands

| Script | Purpose |
| --- | --- |
| `python scripts/make_eval_videos.py` | Combine available recordings on the CPU without starting the simulator |
| `python scripts/render_validation_video.py 800 0.10 output` | Export separate verified source views for one episode |
| `python scripts/validate_frozen.py --workers 2` | Verify existing evaluation records and fill missing validation runs |
| `python scripts/write_validation_report.py` | Rebuild the MPPI report with python-docx |
| `python scripts/export_results.py` | Rebuild the map, timing, model-validation and per-candidate lookup files from the original evidence |
