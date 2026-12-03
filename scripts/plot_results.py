"""Results figure for the report: collision-free success and collision rate vs traffic density, MPC vs IDM,
with 95% Wilson intervals, from the held-out test CSVs (results/test/<rule>/{mpc,idm}.csv). Collision-free success
is the same under both collision rules (episodes are identical until the first collision), so the primary rule's
files are the default.

Usage:  python scripts/plot_results.py [--results results/test/end] [--out figures/results_test]   (.pdf and .png)
"""
import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from drive_compare.env import DENSITIES  # noqa: E402
from drive_compare.metrics import wilson_ci  # noqa: E402

INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STYLE = {  # colour + marker + line style, so the methods differ without colour too
    "mpc": dict(color="#2a78d6", marker="o", ls="-", label="MPC"),
    "idm": dict(color="#eb6834", marker="s", ls="--", label="IDM"),
}
PANELS = [("collision_free_success", "Collision-free success"), ("collided", "Collision rate")]


def rates(df, column):
    k = df.groupby("density")[column].apply(lambda s: int(s.astype(bool).sum()))
    n = df.groupby("density")[column].size()
    out = []
    for name in DENSITIES:
        lo, hi = wilson_ci(k[name], n[name])
        out.append((k[name] / n[name], lo, hi))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/test/end")
    ap.add_argument("--out", default="figures/results_test")
    args = ap.parse_args()
    res = pathlib.Path(args.results)
    data = {m: pd.read_csv(res / f"{m}.csv") for m in STYLE}
    x = np.array(list(DENSITIES.values()))

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
                         "ytick.color": INK_2, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), layout="constrained")
    for ax, (column, title) in zip(axes, PANELS):
        for m, st in STYLE.items():
            r = rates(data[m], column)
            yerr = np.clip([r[:, 0] - r[:, 1], r[:, 2] - r[:, 0]], 0, None)  # rounding at rates of exactly 0 or 1
            ax.errorbar(x, r[:, 0], yerr=yerr, color=st["color"], ls=st["ls"],
                        marker=st["marker"], ms=4.5, lw=1.6, elinewidth=1.0, capsize=2.5, label=st["label"],
                        markeredgecolor="white", markeredgewidth=0.6)
            # direct label at the last point, in ink (the marker beside it carries the colour)
            ax.annotate(f"{st['label']} {r[-1, 0]:.2f}", (x[-1], r[-1, 0]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=7.5, color=INK)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xticks(x, [f"{v:.2f}" for v in x])
        ax.set_xlabel("traffic density")
        ax.set_xlim(-0.012, 0.25)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(loc="lower left", frameon=False, fontsize=7.5)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200)
    print("saved", out.with_suffix(".pdf"), out.with_suffix(".png"))


if __name__ == "__main__":
    main()
