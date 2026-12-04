"""Fresh-environment deterministic PPO or released-expert evaluation."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import load_config
from .env import make_wrapped_env
from .metrics import StallDetector, aggregate_episodes
from .utils import atomic_json


def _event(info: dict[str, Any], name: str) -> bool:
    return bool(info.get(name, info.get(name.lower(), False)))


def _expert_action(env, _obs):
    from metadrive.examples.ppo_expert.numpy_expert import expert
    return np.asarray(expert(env.unwrapped.agent, deterministic=True), dtype=np.float32)


def evaluate_episode(policy: Callable, env, seed: int, density: float, deterministic: bool = True) -> dict[str, Any]:
    """Run one policy without gradients in a fresh environment and return a serializable record."""
    obs, reset_info = env.reset(seed=seed)
    initial_completion = float(reset_info.get("route_completion", 0.0))
    stall = StallDetector(initial_completion)
    latencies: list[float] = []
    native_total = shaped_total = safety_total = speed_total = 0.0
    steps = 0
    terminal_info: dict[str, Any] = {}
    saturated_actions = 0
    while True:
        start = time.perf_counter_ns()
        action = policy(obs, deterministic=deterministic)
        latencies.append((time.perf_counter_ns() - start) / 1_000_000)
        action = np.asarray(action, dtype=np.float32).reshape(2)
        saturated_actions += int(np.any(np.isclose(np.abs(action), 1.0, atol=1e-6)))
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        native_total += float(info["reward_native"])
        shaped_total += float(reward)
        safety_total += float(info["safety_cost"])
        speed = float(env.unwrapped.agent.speed_km_h)
        speed_total += speed
        stall.update(speed, float(info.get("route_completion", 0.0)))
        if terminated or truncated:
            terminal_info = dict(info)
            break
    crash_vehicle = _event(terminal_info, "crash_vehicle")
    crash_object = _event(terminal_info, "crash_object")
    crash_human = _event(terminal_info, "crash_human")
    any_collision = crash_vehicle or crash_object or crash_human or _event(terminal_info, "crash")
    success = _event(terminal_info, "arrive_dest") or _event(terminal_info, "success")
    timeout = _event(terminal_info, "max_step") or _event(terminal_info, "max_step_per_agent")
    return {
        "seed": int(seed), "density": float(density), "steps": steps, "duration_s": steps * 0.1,
        "destination_success": success, "collision_free_success": success and not any_collision,
        "any_collision": any_collision,
        "crash_vehicle": crash_vehicle, "crash_object": crash_object, "crash_human": crash_human,
        "out_of_road": _event(terminal_info, "out_of_road"), "timeout": timeout,
        "stalled": stall.ever_stalled, "route_completion": float(terminal_info.get("route_completion", 0.0)),
        "safety_cost": safety_total, "native_reward": native_total, "shaped_reward": shaped_total,
        "mean_speed_km_h": speed_total / steps if steps else 0.0, "controller_latencies_ms": latencies,
        "action_saturation_fraction": saturated_actions / steps if steps else 0.0, "termination_info": terminal_info,
    }


def evaluate(model_path: str | None, config: dict[str, Any], seeds: list[int], output_dir: Path,
             controller: str = "sb3", deterministic: bool = True) -> dict[str, Any]:
    """Evaluate every seed/density in a freshly constructed and closed environment."""
    if controller == "sb3":
        from stable_baselines3 import PPO
        from .model import resolve_device
        model = PPO.load(model_path, device=resolve_device(config["run"]["device"]))
        policy = lambda obs, deterministic=True: model.predict(obs, deterministic=deterministic)[0]
    elif controller == "expert":
        policy = _expert_action
    else:
        raise ValueError("controller must be sb3 or expert")
    rows: list[dict[str, Any]] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for density in config["environment"]["densities"]:
        for seed in seeds:
            env = make_wrapped_env(
                split="validation" if 800 <= seed < 900 else "final" if 3000 <= seed < 3100 else "train",
                density=float(density), beta_c=float(config["reward"]["beta_c"]), worker_index=0,
                run_seed=int(config["run"]["seed"]), horizon=1000,
            )
            try:
                rows.append(evaluate_episode(policy, env, int(seed), float(density), deterministic))
            finally:
                env.close()
    serializable_rows = [{k: v for k, v in row.items() if k not in ("controller_latencies_ms", "termination_info")} for row in rows]
    with (output_dir / "per_episode.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(serializable_rows[0]) if serializable_rows else ["seed"])
        writer.writeheader()
        writer.writerows(serializable_rows)
    by_density = {str(d): aggregate_episodes([r for r in rows if r["density"] == d]) for d in config["environment"]["densities"]}
    summary = {"controller": controller, "deterministic": deterministic, "episodes": len(rows), "by_density": by_density,
               "overall": aggregate_episodes(rows)}
    atomic_json(output_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--controller", choices=("sb3", "expert"), default="sb3")
    parser.add_argument("--seeds", default="800:900", help="inclusive start:exclusive end")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--stochastic", action="store_true")
    args = parser.parse_args()
    start, end = (int(part) for part in args.seeds.split(":"))
    if args.controller == "sb3" and not args.checkpoint:
        parser.error("--checkpoint is required for controller=sb3")
    summary = evaluate(args.checkpoint, load_config(args.config), list(range(start, end)), Path(args.output_dir),
                       args.controller, deterministic=not args.stochastic)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
