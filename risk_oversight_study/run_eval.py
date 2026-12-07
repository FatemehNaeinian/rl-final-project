"""Run a frozen controller on development seeds with the observational monitor attached; log per-step signals."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from metadrive.envs.metadrive_env import MetaDriveEnv
from envcfg import project_env_config
from risk_oversight.monitor import RiskMonitor

p = argparse.ArgumentParser()
p.add_argument("--controller", choices=["ppo", "idm"], required=True)
p.add_argument("--density", type=float, required=True)
p.add_argument("--start", type=int, default=200); p.add_argument("--n", type=int, default=100)
p.add_argument("--seeds", type=str, default=None, help="comma list (subset of the split)")
p.add_argument("--split-start", type=int, default=200); p.add_argument("--split-n", type=int, default=100)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
cfg = project_env_config(a.split_start, a.split_n, a.density)
if a.controller == "idm":
    from metadrive.policy.idm_policy import IDMPolicy
    cfg["agent_policy"] = IDMPolicy
else:
    from metadrive.examples.ppo_expert.numpy_expert import expert
seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else list(range(a.start, a.start + a.n))
a.out.parent.mkdir(parents=True, exist_ok=True)
mon = RiskMonitor()
with a.out.open("w") as f:
    for seed in seeds:
        env = MetaDriveEnv(cfg)  # fresh environment per episode, as in the team protocol
        try:
            env.reset(seed=seed); mon.reset(); rows = []
            for k in range(1000):
                sig = mon.step(env)  # warning computed BEFORE the action, from current state only
                act = expert(env.agent, deterministic=True) if a.controller == "ppo" else [0.0, 0.0]
                _, _, term, trunc, info = env.step(act)
                rows.append(sig)
                if term or trunc:
                    break
            outcome = ("collision" if info.get("crash_vehicle") or info.get("crash_object") or info.get("crash_human")
                       else "road_departure" if info.get("out_of_road") else "success" if info.get("arrive_dest")
                       else "timeout")
            rec = dict(controller=a.controller, density=a.density, seed=seed, outcome=outcome, steps=len(rows),
                       ttc=[r["ttc"] for r in rows], t_road=[r["t_road"] for r in rows], gap=[r["gap"] for r in rows],
                       clear=[r["clear_now"] for r in rows], speed=[r["speed"] for r in rows],
                       monitor_ms=[r["monitor_ms"] for r in rows])
            f.write(json.dumps(rec, default=lambda x: None if x == np.inf else x).replace("Infinity", "null") + "\n"); f.flush()
            print(a.controller, a.density, seed, outcome, len(rows), flush=True)
        finally:
            env.close()
