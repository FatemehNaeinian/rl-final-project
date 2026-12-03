"""List the maps of a seed split (road blocks in order, route length) and optionally draw them as a grid.

  python scripts/list_maps.py --splits test val dev --csv results/maps.csv
  python scripts/list_maps.py --splits test --grid figures/test_maps.png

The block list is MetaDrive's procedural map (3 blocks after the start block); the route length is MetaDrive's own
(navigation.total_length), so it does not depend on any controller. Use it to check that another environment
produces the same maps for the same seeds.
"""
import argparse
import multiprocessing
import os
import pathlib

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLOCK_NAMES = {"Curve": "curve", "Straight": "straight", "StdInterSection": "4-way intersection",
               "StdTInterSection": "T-junction", "Roundabout": "roundabout", "InRampOnStraight": "on-ramp",
               "OutRampOnStraight": "off-ramp", "Merge": "merge", "Split": "split"}


def describe(split, seeds, thumb=0):
    from drive_compare.env import make_env
    from drive_compare.state import build_route
    rows, thumbs = [], {}
    for seed in seeds:
        env = make_env("zero", split)
        try:
            env.reset(seed=seed)
            blocks = [BLOCK_NAMES.get(type(b).__name__, type(b).__name__) for b in env.current_map.blocks[1:]]
            nav = env.agent.navigation
            rows.append(dict(split=split, seed=seed, blocks=" + ".join(blocks), n_blocks=len(blocks),
                             route_length_m=round(float(nav.total_length), 1)))
            if thumb:
                bb = env.current_map.road_network.get_bounding_box()
                size = max(bb[1] - bb[0], bb[3] - bb[2]) + 30
                scale = thumb / size
                img = env.render(mode="topdown", window=False, screen_size=(thumb, thumb), scaling=scale,
                                 film_size=(thumb, thumb), center_on_map=True).copy()
                route = build_route(env, lane="middle").points[:, :2]
                cx, cy = (bb[0] + bb[1]) / 2, (bb[2] + bb[3]) / 2
                px = np.column_stack([thumb / 2 + (route[:, 0] - cx) * scale, thumb / 2 - (route[:, 1] - cy) * scale])
                thumbs[seed] = (img, px)
        finally:
            env.close()
    return rows, thumbs


def _worker(args):
    return describe(*args)


def draw_grid(thumbs, path, cols=10):
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib import font_manager
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 13)
    seeds = sorted(thumbs)
    t = next(iter(thumbs.values()))[0].shape[0]
    pad, label = 6, 18
    rows = (len(seeds) + cols - 1) // cols
    grid = Image.new("RGB", (cols * (t + pad) + pad, rows * (t + label + pad) + pad), (255, 255, 255))
    for i, s in enumerate(seeds):
        img, px = thumbs[s]
        tile = Image.fromarray(img).convert("RGB")
        d = ImageDraw.Draw(tile)
        d.line([tuple(p) for p in px], fill=(31, 119, 180), width=2)
        x0, y0 = px[0]
        d.ellipse([x0 - 4, y0 - 4, x0 + 4, y0 + 4], fill=(214, 39, 40))
        r, c = divmod(i, cols)
        x, y = pad + c * (t + pad), pad + r * (t + label + pad)
        ImageDraw.Draw(grid).text((x + 2, y), f"seed {s}", fill=(11, 11, 11), font=font)
        grid.paste(tile, (x, y + label))
        ImageDraw.Draw(grid).rectangle([x, y + label, x + t - 1, y + label + t - 1], outline=(200, 200, 200))
    grid.save(path)
    print("saved", path)


def main():
    from drive_compare.env import split_seeds
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["test"])
    ap.add_argument("--csv", help="write the table here")
    ap.add_argument("--grid", help="also draw the first split's maps as a grid image (PNG)")
    ap.add_argument("--thumb", type=int, default=180, help="grid tile size in pixels")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    tasks = []
    for k, split in enumerate(args.splits):
        for part in np.array_split(split_seeds(split), args.jobs):
            tasks.append((split, [int(s) for s in part], args.thumb if (args.grid and k == 0) else 0))
    with multiprocessing.get_context("spawn").Pool(args.jobs) as pool:  # one MetaDrive engine per process
        results = pool.map(_worker, tasks)
    df = pd.DataFrame([r for rows, _ in results for r in rows]).sort_values(["split", "seed"])
    if args.csv:
        pathlib.Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.csv, index=False)
        print("saved", args.csv, f"({len(df)} maps)")
    else:
        print(df.to_string(index=False))
    if args.grid:
        thumbs = {s: v for _, th in results for s, v in th.items()}
        draw_grid(thumbs, args.grid)


if __name__ == "__main__":
    main()
