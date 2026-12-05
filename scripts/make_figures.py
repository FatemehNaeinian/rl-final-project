"""Example figures for the report, rendered with MetaDrive's top-down renderer (headless). Dev seeds only.

  figures/maps.png                three procedurally generated maps with the ego's route (dashed) and start (red)
  figures/scenario_densities.png  the same map and route at the four traffic densities (at reset)
  figures/mpc_high_density.png    filmstrip: MPC through two roundabouts and a T-junction at density 0.20
  figures/mpc_lane_choice.png     same seed, no traffic: the first MPC version (spawn lane, 3 m/s^2 corner speed)
                                  leaves the road entering a roundabout; the final version (middle lane) does not
  figures/idm_vs_mpc.png          same seed at density 0.20: IDM at its first collision vs MPC at the same time

Usage:  python scripts/make_figures.py [--out figures]
"""
import argparse
import multiprocessing
import os
import pathlib

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from drive_compare.controllers import make_controller  # noqa: E402
from drive_compare.controllers.mpc import MPCController  # noqa: E402
from drive_compare.controllers.predictive import CostWeights  # noqa: E402
from drive_compare.env import DENSITIES, DT, make_env  # noqa: E402
from drive_compare.metrics import classify_outcome  # noqa: E402
from drive_compare.obs import StructuredObsWrapper  # noqa: E402
from drive_compare.state import build_route  # noqa: E402

SCREEN = 600
SCALING = 4.5  # pixels per metre -> 133 m field of view around the ego
FILM = 2400  # px; the map canvas must cover the whole map (FILM / SCALING = 533 m; dev maps are <= 415 m)
OUTCOME_TEXT = {"success": "reached goal", "out_of_road": "left the road", "timeout": "timed out",
                "crash_vehicle": "crashed into a vehicle", "crash_other": "crashed"}

# first MPC version on the report protocol, before the corner/lane fixes (for mpc_lane_choice.png)
FIRST_VERSION = dict(max_lat_accel=3.0, road_margin=0.5, w_road=500.0, w_terminal=0.0)


def to_pixels(xy, cam, scaling=SCALING, screen=SCREEN):
    """World (x, y) -> image (col, row) for a camera centred on `cam` (y points up in the image)."""
    xy = np.atleast_2d(xy)
    return np.column_stack([screen / 2 + (xy[:, 0] - cam[0]) * scaling, screen / 2 - (xy[:, 1] - cam[1]) * scaling])


def run(controller, density, seed, route_lane=None, max_steps=1000, split="dev"):
    """Run one episode, rendering every step with the camera on the ego."""
    env = StructuredObsWrapper(make_env(density, split), route_lane=route_lane or controller.route_lane)
    frames, ego, speeds, first_collision = [], [], [], None
    try:
        obs, info = env.reset(seed=seed)
        ws = info["world_state"]
        controller.reset(env, ws)
        route = ws.route.points[:, :2].copy()
        for k in range(max_steps):
            obs, _, term, trunc, info = env.step(controller.act(obs, ws))
            ws = info["world_state"]
            frames.append(env.unwrapped.render(mode="topdown", window=False, screen_size=(SCREEN, SCREEN),
                                               scaling=SCALING, film_size=(FILM, FILM)).copy())
            ego.append((ws.x, ws.y))
            speeds.append(ws.v)
            if first_collision is None and info.get("crash_vehicle"):
                first_collision = k
            if term or trunc:
                break
        outcome = classify_outcome(info)
    finally:
        env.close()
    return dict(frames=frames, ego=np.array(ego), speeds=np.array(speeds), route=route, outcome=outcome,
                first_collision=first_collision, seed=seed)


def draw(ax, ep, k, title, zoom=None):
    """Frame k with the route (dashed) and the ego (red circle); zoom = half-width of the view in pixels."""
    ax.imshow(ep["frames"][k])
    cam = ep["ego"][k]
    r = to_pixels(ep["route"], cam)
    ax.plot(r[:, 0], r[:, 1], "--", color="tab:blue", lw=1.2, alpha=0.7)
    ax.add_patch(plt.Circle((SCREEN / 2, SCREEN / 2), 14, fill=False, color="red", lw=2))
    ax.set_title(title, fontsize=10)
    h = zoom or SCREEN / 2 - 40
    ax.set_xlim(SCREEN / 2 - h, SCREEN / 2 + h)
    ax.set_ylim(SCREEN / 2 + h, SCREEN / 2 - h)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():  # thin border so adjacent panels stay distinguishable
        spine.set_color("0.75")


def filmstrip(ep, n, suptitle, path, frac=(0.12, 0.37, 0.62, 0.87)):
    idx = [min(int(f * (len(ep["frames"]) - 1)), len(ep["frames"]) - 1) for f in frac[:n]]
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 4.1), layout="constrained")
    for ax, k in zip(axes, idx):
        draw(ax, ep, k, f"t = {(k + 1) * DT:.1f} s, {ep['speeds'][k]:.1f} m/s")
    fig.suptitle(suptitle, fontsize=12)
    save(fig, path)


def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def map_overview(ax, seed, density="zero", title=None, screen=520):
    env = make_env(density, "dev")
    try:
        env.reset(seed=seed)
        bb = env.current_map.road_network.get_bounding_box()
        size = max(bb[1] - bb[0], bb[3] - bb[2]) + 30
        scaling = screen / size
        img = env.render(mode="topdown", window=False, screen_size=(screen, screen), scaling=scaling,
                         film_size=(screen, screen), center_on_map=True).copy()
        route = build_route(env, lane="middle").points[:, :2]
        blocks = [type(b).__name__.replace("Std", "").replace("OnStraight", "") for b in env.current_map.blocks[1:]]
    finally:
        env.close()
    cam = ((bb[0] + bb[1]) / 2, (bb[2] + bb[3]) / 2)
    r = to_pixels(route, cam, scaling, screen)
    ax.imshow(img)
    ax.plot(r[:, 0], r[:, 1], "--", color="tab:blue", lw=1.5)
    ax.plot(*r[0], "o", color="red", ms=7)
    ax.set_title(title or f"seed {seed}: " + ", ".join(blocks), fontsize=9)
    ax.axis("off")


def fig_maps(out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), layout="constrained")
    for ax, seed in zip(axes, [253, 264, 261]):
        map_overview(ax, seed)
    fig.suptitle("Procedurally generated maps (3 blocks each): route (dashed) from the start (red)", fontsize=11)
    save(fig, out / "maps.png")


def fig_densities(out):
    # MetaDrive places the traffic on every block at reset
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.3), layout="constrained")
    for ax, (name, rho) in zip(axes, DENSITIES.items()):
        map_overview(ax, 203, name, f"density {rho:.2f} ({name})")
    fig.suptitle("Same seed (dev 203) at the four traffic densities: route (dashed) from the start (red)", fontsize=11)
    save(fig, out / "scenario_densities.png")


def fig_high_density(out):
    ep = run(make_controller("mpc"), "high", seed=288)
    filmstrip(ep, 4, f"MPC at density 0.20 (dev seed 288, roundabout + T-junction + roundabout): "
              f"{OUTCOME_TEXT[ep['outcome']]}, {'collision' if ep['first_collision'] is not None else 'no collision'}",
              out / "mpc_high_density.png")


def fig_lane_choice(out):
    first = run(MPCController(CostWeights(**FIRST_VERSION)), "zero", seed=260, route_lane="start")
    final = run(make_controller("mpc"), "zero", seed=260)
    k = len(first["frames"]) - 1
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.6), layout="constrained")
    draw(axes[0], first, k, f"first version: spawn lane, 3 m/s² in corners\n{OUTCOME_TEXT[first['outcome']]} "
         f"at t = {(k + 1) * DT:.1f} s", zoom=150)
    draw(axes[1], final, min(k, len(final["frames"]) - 1), f"final: middle lane, 1.5 m/s², 0.8 m margin\n"
         f"same time; episode: {OUTCOME_TEXT[final['outcome']]}", zoom=150)
    fig.suptitle("Roundabout entry without traffic (dev seed 260)", fontsize=11)
    save(fig, out / "mpc_lane_choice.png")


def fig_idm_vs_mpc(out):
    idm = run(make_controller("idm"), "high", seed=251)
    mpc = run(make_controller("mpc"), "high", seed=251)
    k = idm["first_collision"] if idm["first_collision"] is not None else len(idm["frames"]) - 1
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.6), layout="constrained")
    draw(axes[0], idm, k, f"IDM: collision at t = {(k + 1) * DT:.1f} s\n(episode: {OUTCOME_TEXT[idm['outcome']]})",
         zoom=190)
    km = min(k, len(mpc["frames"]) - 1)
    draw(axes[1], mpc, km, f"MPC at t = {(km + 1) * DT:.1f} s\n(episode: {OUTCOME_TEXT[mpc['outcome']]}, "
         f"{'collision' if mpc['first_collision'] is not None else 'no collision'})", zoom=190)
    fig.suptitle("Same seed and traffic (dev 251, density 0.20)", fontsize=11)
    save(fig, out / "idm_vs_mpc.png")


FIGURES = [fig_maps, fig_densities, fig_high_density, fig_lane_choice, fig_idm_vs_mpc]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # one process per figure (in parallel): MetaDrive allows one engine per process
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=f, args=(out,)) for f in FIGURES]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    failed = [f.__name__ for f, p in zip(FIGURES, procs) if p.exitcode != 0]
    if failed:
        raise SystemExit(f"failed: {failed}")


if __name__ == "__main__":
    main()
