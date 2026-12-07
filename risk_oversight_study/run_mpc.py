"""Run Fatemeh's frozen MPC (fatemeh branch, unchanged) on dev seeds with the same observational monitor."""
import argparse, json
from pathlib import Path
import numpy as np
from drive_compare.env import make_env
from drive_compare.obs import StructuredObsWrapper
from drive_compare.controllers import make_controller
from risk_oversight.monitor import RiskMonitor

p = argparse.ArgumentParser()
p.add_argument("--density", type=float, required=True)
p.add_argument("--start", type=int, default=200); p.add_argument("--n", type=int, default=100)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
mon = RiskMonitor(); a.out.parent.mkdir(parents=True, exist_ok=True)
with a.out.open("w") as f:
    for seed in range(a.start, a.start + a.n):
        env = StructuredObsWrapper(make_env(a.density, "dev"))
        ctrl = make_controller("mpc")  # frozen defaults: target speed 8.0 m/s, horizon 20
        try:
            obs, info = env.reset(seed=seed); ws = info["world_state"]; ctrl.reset(env, ws); mon.reset(); rows = []
            for k in range(1000):
                sig = mon.step(env.unwrapped)
                act = ctrl.act(obs, ws)
                obs, _, term, trunc, info = env.step(act); ws = info["world_state"]
                rows.append(sig)
                if term or trunc:
                    break
            outcome = ("collision" if info.get("crash_vehicle") or info.get("crash_object") or info.get("crash_human")
                       else "road_departure" if info.get("out_of_road") else "success" if info.get("arrive_dest")
                       else "timeout")
            rec = dict(controller="mpc", density=a.density, seed=seed, outcome=outcome, steps=len(rows),
                       ttc=[r["ttc"] for r in rows], t_road=[r["t_road"] for r in rows], gap=[r["gap"] for r in rows],
                       clear=[r["clear_now"] for r in rows], speed=[r["speed"] for r in rows],
                       monitor_ms=[r["monitor_ms"] for r in rows])
            f.write(json.dumps(rec).replace("Infinity", "null") + "\n"); f.flush()
            print("mpc", a.density, seed, outcome, len(rows), flush=True)
        finally:
            env.close()
