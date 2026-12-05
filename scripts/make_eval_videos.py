"""One video per evaluation episode: MetaDrive's 3D chase camera behind the ego (left) and the top-down bird's-eye
view (right, route in blue, ego circled in red), side by side in one MP4 (H.264), in real time.

Each episode is run again exactly as in the evaluation (same environment settings, fresh environment, frozen
controller), with rendering switched on; rendering does not change the simulation. Every rendered episode is checked
against the published result (outcome and number of steps), recorded in index.csv in the output folder.

  videos/validation/d0.10/mpc_s800.mp4   validation seed 800 at density 0.10
  videos/validation/index.csv            seed, density, outcome, steps, published outcome/steps, match, file size

Usage:  python scripts/make_eval_videos.py                         # MPC, validation seeds 800-899, all 4 densities
        python scripts/make_eval_videos.py --seeds 800 801 --densities medium --workers 2
"""
import argparse
import csv
import multiprocessing
import os
import pathlib
import subprocess
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from make_figures import FILM, OUTCOME_TEXT, SCALING, SCREEN, to_pixels  # noqa: E402
from make_videos import FONT  # noqa: E402
from drive_compare.controllers import make_controller  # noqa: E402
from drive_compare.env import DENSITIES, DT, HORIZON, env_config, split_seeds  # noqa: E402
from drive_compare.metrics import classify_outcome  # noqa: E402
from drive_compare.obs import StructuredObsWrapper  # noqa: E402

EGO_W, EGO_H = 540, 360  # chase-camera panel
MAP = 360  # top-down panel (SCREEN x SCREEN render, resized)
GAP, BAR = 4, 24  # gap between the panels; caption bar on top
WIDTH, HEIGHT = EGO_W + GAP + MAP, BAR + EGO_H
HOLD_S = 2.0  # the last frame is held this long
SPLIT_NAME = {"val": "validation", "test": "test", "dev": "dev"}


def render_env(density, split, route_lane):
    """The evaluation environment plus MetaDrive's main (chase) camera rendered off-screen."""
    from metadrive.envs.metadrive_env import MetaDriveEnv
    cfg = env_config(density, split, image_observation=True, window_size=(EGO_W, EGO_H),
                     sensors=dict(main_camera=()), show_interface=False, show_logo=False, show_fps=False,
                     stack_size=1, norm_pixel=False)
    cfg["vehicle_config"] = dict(cfg["vehicle_config"], image_source="main_camera")
    return StructuredObsWrapper(MetaDriveEnv(cfg), route_lane=route_lane)


def compose(ego_bgr, top, ego_xy, route, caption, status):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (255, 255, 255))
    canvas.paste(Image.fromarray(np.ascontiguousarray(ego_bgr[..., 2::-1])), (0, BAR))
    t = Image.fromarray(top).convert("RGB")
    d = ImageDraw.Draw(t)
    d.line([tuple(p) for p in to_pixels(route, ego_xy)], fill=(31, 119, 180), width=2)
    c = SCREEN / 2
    d.ellipse([c - 16, c - 16, c + 16, c + 16], outline=(214, 39, 40), width=3)
    canvas.paste(t.resize((MAP, MAP), Image.LANCZOS), (EGO_W + GAP, BAR))
    d = ImageDraw.Draw(canvas)
    d.text((8, 4), caption, fill=(11, 11, 11), font=FONT)
    if status:
        d.text((WIDTH - 8 - d.textlength(status, font=FONT), 4), status, fill=(200, 30, 30), font=FONT)
    return np.asarray(canvas).tobytes()


def render_episode(job):
    ctrl_name, split, seed, density, path, fps, crf = job
    ctrl = make_controller(ctrl_name)
    env = render_env(density, split, ctrl.route_lane)
    every = max(1, round(1 / (fps * DT)))
    tmp = path.with_name(path.stem + ".part.mp4")
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{WIDTH}x{HEIGHT}", "-r", f"{1 / (every * DT):g}", "-i", "-",
                           "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
    label = f"{ctrl_name.upper()}   {SPLIT_NAME.get(split, split)} seed {seed}   density {DENSITIES[density]:.2f}"
    try:
        obs, info = env.reset(seed=seed)
        ws = info["world_state"]
        ctrl.reset(env, ws)
        route = ws.route.points[:, :2].copy()
        cam = env.unwrapped.engine.get_sensor("main_camera")
        collided = False
        for k in range(HORIZON):
            obs, _, term, trunc, info = env.step(ctrl.act(obs, ws))
            ws = info["world_state"]
            collided |= bool(info.get("crash_vehicle") or info.get("crash_object"))
            done = term or trunc
            if (k + 1) % every == 0 or done:
                top = env.unwrapped.render(mode="topdown", window=False, screen_size=(SCREEN, SCREEN),
                                           scaling=SCALING, film_size=(FILM, FILM))
                status = ", ".join((["collision"] if collided else [])
                                   + ([OUTCOME_TEXT[classify_outcome(info)]] if done else []))
                frame = compose(cam.perceive(to_float=False), top, (ws.x, ws.y), route,
                                f"{label}   t = {(k + 1) * DT:5.1f} s   {ws.v:4.1f} m/s", status)
                ff.stdin.write(frame)
            if done:
                break
        for _ in range(round(HOLD_S / (every * DT))):
            ff.stdin.write(frame)
        outcome, steps = classify_outcome(info), k + 1
    finally:
        env.close()
        ff.stdin.close()
        ff.wait()
    if ff.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {path}")
    tmp.replace(path)
    return dict(seed=seed, density=density, outcome=outcome, steps=steps)


# the published run each split's videos are checked against (validation: the frozen configuration's Dec 4 run)
PUBLISHED = {"val": "results/sweeps/val/end/mpc_v8.0_h20/{ctrl}.csv"}
FIELDS = ["seed", "density", "outcome", "steps", "published_outcome", "published_steps", "matches", "file", "mb"]


def write_index(out, ctrl, records, pub):
    """index.csv: every rendered video, checked against the published result; rewritten after each episode."""
    rows = []
    for (seed, density), r in sorted(records.items(), key=lambda kv: (DENSITIES[kv[0][1]], kv[0][0])):
        path = out / f"d{DENSITIES[density]:.2f}" / f"{ctrl}_s{seed}.mp4"
        row = dict(seed=seed, density=density, outcome=r["outcome"], steps=int(r["steps"]),
                   file=str(path.relative_to(out)), mb=f"{path.stat().st_size / 1e6:.2f}")
        if pub is not None and (seed, density) in pub.index:
            p = pub.loc[(seed, density)]
            row.update(published_outcome=p["outcome"], published_steps=int(p["steps"]),
                       matches=p["outcome"] == row["outcome"] and int(p["steps"]) == row["steps"])
        rows.append(row)
    tmp = out / "index.csv.tmp"
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out / "index.csv")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", default="mpc")
    ap.add_argument("--split", default="val")
    ap.add_argument("--seeds", type=int, nargs="+", help="default: every seed of the split")
    ap.add_argument("--densities", nargs="+", default=list(DENSITIES), choices=list(DENSITIES))
    ap.add_argument("--fps", type=float, default=10.0, help="frames per second of simulated time (10 = every step)")
    ap.add_argument("--crf", type=int, default=33, help="H.264 quality (lower = better and larger)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", help="default: videos/<split name>")
    ap.add_argument("--published", help="evaluation CSV to check against (default: PUBLISHED[split], "
                                        "else results/<split>/end/<ctrl>.csv)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    out = pathlib.Path(args.out or f"videos/{SPLIT_NAME.get(args.split, args.split)}")
    out.mkdir(parents=True, exist_ok=True)
    index = out / "index.csv"
    records = {(int(r["seed"]), r["density"]): r for r in csv.DictReader(index.open())} if index.exists() else {}
    pub_path = pathlib.Path(args.published or PUBLISHED.get(args.split, "results/{split}/end/{ctrl}.csv").format(
        split=args.split, ctrl=args.controller))
    pub = pd.read_csv(pub_path).set_index(["seed", "density"]) if pub_path.exists() else None
    print(f"checking against {pub_path}" if pub is not None else f"{pub_path} not found: no check", flush=True)

    seeds = args.seeds or split_seeds(args.split)
    jobs = []
    for density in args.densities:
        for seed in seeds:
            path = out / f"d{DENSITIES[density]:.2f}" / f"{args.controller}_s{seed}.mp4"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and (seed, density) in records and not args.overwrite:
                continue  # rendered and indexed earlier
            jobs.append((args.controller, args.split, seed, density, path, args.fps, args.crf))
    print(f"{len(jobs)} episodes to render -> {out}", flush=True)
    ctx = multiprocessing.get_context("spawn")  # MetaDrive allows one engine per process: a fresh one per episode
    with ctx.Pool(args.workers, maxtasksperchild=1) as pool:
        for i, r in enumerate(pool.imap_unordered(render_episode, jobs), 1):
            records[(r["seed"], r["density"])] = r
            write_index(out, args.controller, records, pub)
            print(f"[{i}/{len(jobs)}] seed {r['seed']} {r['density']}: {r['outcome']} ({r['steps']} steps)", flush=True)

    rows = write_index(out, args.controller, records, pub)
    n_match = sum(r.get("matches") is True for r in rows)
    total = sum(float(r["mb"]) for r in rows)
    print(f"{len(rows)} videos, {total:.0f} MB; {n_match}/{len(rows)} match the published outcome and length -> {index}")


if __name__ == "__main__":
    main()
