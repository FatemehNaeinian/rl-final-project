"""Representative videos (animated GIFs in real time, 5 frames/s) rendered with MetaDrive's top-down view. Dev seeds
only; primary protocol (a collision ends the episode).

  videos/mpc_density020.gif   MPC at density 0.20 through two roundabouts and a T-junction (dev seed 288)
  videos/mpc_no_traffic.gif   MPC without traffic on a roundabout route (dev seed 260)
  videos/idm_vs_mpc.gif       IDM (left) and MPC (right) on the same seed and traffic at density 0.20 (dev seed 251)

Usage:  python scripts/make_videos.py [--out videos] [--size 420]
        python scripts/make_videos.py --episode mpc:val:800:medium idm:val:800:medium   # any controller, same seed
"""
import argparse
import multiprocessing
import os
import pathlib
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from make_figures import OUTCOME_TEXT, SCREEN, run, to_pixels  # noqa: E402
from drive_compare.controllers import make_controller  # noqa: E402
from drive_compare.env import DT  # noqa: E402


FONT = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 13)
STEP = 2  # keep every 2nd simulation step; played at 1 / (STEP * DT) frames/s, i.e. real time


def annotate(ep, label, size):
    """Frames of one episode with the route, the ego circle and a caption; resized to size x size."""
    frames = []
    n = len(ep["frames"])
    for k in list(range(0, n, STEP)) + ([n - 1] if (n - 1) % STEP else []):
        img = Image.fromarray(ep["frames"][k]).convert("RGB")
        d = ImageDraw.Draw(img)
        r = to_pixels(ep["route"], ep["ego"][k])
        d.line([tuple(p) for p in r], fill=(31, 119, 180), width=2)
        c = SCREEN / 2
        d.ellipse([c - 16, c - 16, c + 16, c + 16], outline=(214, 39, 40), width=3)
        img = img.resize((size, size), Image.LANCZOS)
        d = ImageDraw.Draw(img)
        lines = [f"{label}   t = {(k + 1) * DT:4.1f} s   {ep['speeds'][k]:4.1f} m/s"]
        status = []
        if ep["first_collision"] is not None and k >= ep["first_collision"]:
            status.append("collision")
        if k == n - 1:
            status.append(OUTCOME_TEXT[ep["outcome"]])
        if status:
            lines.append(", ".join(status))
        d.rectangle([0, 0, size, 8 + 17 * len(lines)], fill=(255, 255, 255))
        for i, line in enumerate(lines):
            d.text((8, 5 + 17 * i), line, fill=(11, 11, 11), font=FONT)
        frames.append(img)
    return frames


def save_gif(frames, path, hold_last=10):
    frames = frames + [frames[-1]] * hold_last  # pause on the final frame
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=64) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=int(STEP * DT * 1000), loop=0,
                optimize=True)
    print("saved", path, f"({len(frames)} frames, {path.stat().st_size / 1e6:.1f} MB)")


def video_mpc_dense(out, size):
    ep = run(make_controller("mpc"), "high", seed=288)
    save_gif(annotate(ep, "MPC, density 0.20", size), out / "mpc_density020.gif")


def video_mpc_no_traffic(out, size):
    ep = run(make_controller("mpc"), "zero", seed=260)
    save_gif(annotate(ep, "MPC, no traffic", size), out / "mpc_no_traffic.gif")


def video_idm_vs_mpc(out, size):
    idm = annotate(run(make_controller("idm"), "high", seed=251), "IDM", size)
    mpc = annotate(run(make_controller("mpc"), "high", seed=251), "MPC", size)
    n = max(len(idm), len(mpc))
    idm += [idm[-1]] * (n - len(idm))  # the shorter episode holds its last frame
    mpc += [mpc[-1]] * (n - len(mpc))
    both = []
    for a, b in zip(idm, mpc):
        img = Image.new("RGB", (2 * size + 6, size), (255, 255, 255))
        img.paste(a, (0, 0))
        img.paste(b, (size + 6, 0))
        both.append(img)
    save_gif(both, out / "idm_vs_mpc.gif")


VIDEOS = [video_mpc_dense, video_mpc_no_traffic, video_idm_vs_mpc]

DENSITY_LABEL = {"zero": "0", "low": "0.05", "medium": "0.10", "high": "0.20"}


def video_episode(out, size, spec):
    """spec = controller:split:seed:density, e.g. mpc:val:800:medium (MetaDrive's termination rules)."""
    ctrl, split, seed, density = spec.split(":")
    ep = run(make_controller(ctrl), density, int(seed), split=split)
    label = f"{ctrl.upper()}, {split} seed {seed}, density {DENSITY_LABEL.get(density, density)}"
    save_gif(annotate(ep, label, size), out / f"{ctrl}_{split}_{seed}_{density}.gif")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="videos")
    ap.add_argument("--size", type=int, default=420)
    ap.add_argument("--episode", nargs="+", metavar="CTRL:SPLIT:SEED:DENSITY",
                    help="render these episodes instead of the default set, e.g. mpc:val:800:medium")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = multiprocessing.get_context("spawn")  # MetaDrive allows one engine per process
    if args.episode:
        procs = [ctx.Process(target=video_episode, args=(out, args.size, spec)) for spec in args.episode]
    else:
        procs = [ctx.Process(target=f, args=(out, args.size)) for f in VIDEOS]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    if any(p.exitcode for p in procs):
        raise SystemExit("a video failed")


if __name__ == "__main__":
    main()
