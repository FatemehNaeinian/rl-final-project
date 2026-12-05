"""Run drive_compare.evaluate for several controllers, densities and collision rules in parallel processes, then
merge the per-chunk outputs into results/<split>/<rule>/<controller>.csv (+ .times.npz).

Usage:  python scripts/run_parallel.py --split val --controllers mpc idm --rules end continue [--chunks 2] [--jobs 16]

Each process evaluates one (controller, rule, density, chunk of seeds); every episode uses a fresh environment, so
results do not depend on how the seeds are split across processes. For decision-time statistics, keep --jobs well
below the number of physical cores.
"""
import argparse
import itertools
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd

from drive_compare.env import COLLISION_RULES, DENSITIES, split_seeds
from drive_compare.evaluate import summarize, times_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--controllers", nargs="+", default=["mpc", "idm"])
    ap.add_argument("--rules", nargs="+", default=["end"], choices=COLLISION_RULES)
    ap.add_argument("--densities", nargs="+", default=list(DENSITIES))
    ap.add_argument("--chunks", type=int, default=1, help="split each density's seeds over this many processes")
    ap.add_argument("--jobs", type=int, default=8, help="processes running at once")
    ap.add_argument("--out", default="results")
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="MPC CostWeights overrides (see evaluate)")
    ap.add_argument("--tag", help="name of this configuration: results go to <split>/<rule>/<tag>/, method = <tag>")
    args = ap.parse_args()

    seeds = split_seeds(args.split)
    parts = np.array_split(seeds, args.chunks)
    root = pathlib.Path(args.out) / args.split
    sub = pathlib.Path(args.tag) if args.tag else pathlib.Path()
    extra = (["--set", *args.set] if args.set else []) + (["--label", args.tag] if args.tag else [])
    tasks = []
    for ctrl, rule, dens, (c, part) in itertools.product(args.controllers, args.rules, args.densities, enumerate(parts)):
        out = root / rule / sub / "parts" / f"{ctrl}_{dens}_{c}.csv"
        log = root / rule / sub / "logs" / f"{ctrl}_{dens}_{c}.log"
        out.parent.mkdir(parents=True, exist_ok=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "drive_compare.evaluate", "--controller", ctrl, "--split", args.split,
               "--collisions", rule, "--densities", dens, "--out", str(out), "--seeds", *map(str, part), *extra]
        tasks.append((cmd, log))

    running, failed = [], []
    for cmd, log in tasks:
        while len(running) >= args.jobs:
            for p in running[:]:
                if p.poll() is not None:
                    running.remove(p)
                    failed += [p.args] if p.returncode else []
            if len(running) >= args.jobs:
                running[0].wait()
        running.append(subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT))
    for p in running:
        p.wait()
        failed += [p.args] if p.returncode else []
    if failed:
        sys.exit(f"{len(failed)} evaluation processes failed, e.g. {' '.join(failed[0])}")

    for ctrl, rule in itertools.product(args.controllers, args.rules):
        csvs = sorted((root / rule / sub / "parts").glob(f"{ctrl}_*.csv"))
        df = pd.concat([pd.read_csv(p) for p in csvs], ignore_index=True)
        times = {}
        for p in csvs:
            with np.load(times_path(p)) as z:
                times.update({k: z[k] for k in z.files})
        out = root / rule / sub / f"{ctrl}.csv"
        df.sort_values(["density", "seed"]).to_csv(out, index=False)
        np.savez_compressed(times_path(out), **times)
        for p in csvs:
            p.unlink()
            times_path(p).unlink()
        print(f"{out}: {len(df)} episodes")
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 40)
        print(summarize(df, times).to_string(index=False))
    for rule in args.rules:
        (root / rule / sub / "parts").rmdir()


if __name__ == "__main__":
    main()
