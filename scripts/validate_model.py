"""How far off is the MPC's vehicle model from MetaDrive's physics over a prediction horizon?

Drives development maps (seeds 200-..., no traffic) with the tracker baseline plus random action noise, and at many
points along each episode rolls the model forward open-loop over the actions actually applied, comparing with what
MetaDrive did. Reports position / heading / speed error after 0.5, 1, 2 and 4 s (median and 90th percentile).

Two models are compared:
  identified   the MPC's model (drive_compare/vehicle_model.py): kinematic bicycle fitted to MetaDrive, with the
               one-step steering delay, speed-dependent steering response, calibrated throttle/brake and drag
  no delay     the same model with the steering applied immediately (the textbook assumption)

Usage:  python scripts/validate_model.py [--episodes 30] [--out results/model_validation.csv]
"""
import argparse
import pathlib

import numpy as np
import pandas as pd

from drive_compare.controllers import make_controller
from drive_compare.env import make_env, split_seeds
from drive_compare.obs import StructuredObsWrapper
from drive_compare.state import wrap_angle
from drive_compare.vehicle_model import load_params, rollout

HORIZONS = {"0.5 s": 5, "1 s": 10, "2 s": 20, "4 s": 40}


def rollout_no_delay(p, x0, actions):
    """The identified model, but each step's steering acts in that same step (no one-step delay)."""
    xs = [np.asarray(x0, dtype=float)]
    for k, a in enumerate(actions):
        x = xs[-1].copy()
        x[4] = a[0]  # pretend the steering command is already in effect
        xs.append(rollout(p, x, np.asarray(a)[None])[1])
    return np.array(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--noise", type=float, default=0.15, help="std of action noise added to the tracker")
    ap.add_argument("--out", help="also write the summary as CSV")
    args = ap.parse_args()

    p = load_params()
    rng = np.random.default_rng(0)
    errs = {(m, h): [] for m in ("identified", "no delay") for h in HORIZONS}
    ctrl = make_controller("tracker")
    H = max(HORIZONS.values())
    for seed in split_seeds("dev", args.episodes):
        env = StructuredObsWrapper(make_env("zero", "dev"), route_lane=ctrl.route_lane)  # fresh env per episode
        try:
            obs, info = env.reset(seed=seed)
            ws = info["world_state"]
            ctrl.reset(env, ws)
            states, actions = [ws.ego_state], []
            while True:
                a = np.clip(ctrl.act(obs, ws) + rng.normal(0, args.noise, 2), -1, 1)
                obs, _, term, trunc, info = env.step(a)
                ws = info["world_state"]
                states.append(ws.ego_state)
                actions.append(a)
                if term or trunc:
                    break
        finally:
            env.close()
        states, actions = np.array(states), np.array(actions)
        for t0 in range(0, len(actions) - H, 3):
            preds = {"identified": rollout(p, states[t0], actions[t0:t0 + H]),
                     "no delay": rollout_no_delay(p, states[t0], actions[t0:t0 + H])}
            for m, pred in preds.items():
                for name, h in HORIZONS.items():
                    true, est = states[t0 + h], pred[h]
                    errs[m, name].append((np.hypot(*(est[:2] - true[:2])), abs(wrap_angle(est[2] - true[2])),
                                          abs(est[3] - true[3])))
    rows = []
    for (m, name), e in errs.items():
        e = np.array(e)
        med, p90 = np.median(e, 0), np.percentile(e, 90, 0)
        rows.append(dict(model=m, horizon=name, samples=len(e), position_m_median=round(med[0], 3),
                         position_m_p90=round(p90[0], 3), heading_deg_median=round(np.degrees(med[1]), 2),
                         heading_deg_p90=round(np.degrees(p90[1]), 2), speed_mps_median=round(med[2], 3),
                         speed_mps_p90=round(p90[2], 3)))
    df = pd.DataFrame(rows)
    print(f"open-loop model error, {args.episodes} development episodes without traffic (median / 90th percentile)")
    print(df.to_string(index=False))
    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
