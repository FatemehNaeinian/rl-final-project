"""Train or resume an SB3 PPO policy under the Project 9 protocol."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .callbacks import ProjectCheckpointCallback
from .config import load_config, resolved_json
from .env import make_env_factory
from .model import build_ppo, resolve_device
from .utils import atomic_json, make_run_dir, provenance, seed_process


def build_vec_env(config: dict):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    env_config, run = config["environment"], config["run"]
    factories = []
    for worker_index in range(int(env_config["n_envs"])):
        density = float(env_config["densities"][worker_index % len(env_config["densities"])])
        factories.append(make_env_factory(
            split=env_config["split"], density=density, beta_c=float(config["reward"]["beta_c"]),
            worker_index=worker_index, run_seed=int(run["seed"]), horizon=int(env_config["horizon"]),
            use_render=bool(env_config["use_render"]), store_map=bool(env_config["store_map"]),
        ))
    return DummyVecEnv(factories) if len(factories) == 1 else SubprocVecEnv(factories, start_method="spawn")


def train(config_path: str, run_id: str | None = None, resume: str | None = None) -> Path:
    config = load_config(config_path)
    if run_id:
        config["run"]["id"] = run_id
    if not config["run"]["id"]:
        raise ValueError("Set run.id in config or pass --run-id")
    if config["environment"]["split"] != "train":
        raise ValueError("Training is authorized only on the 0-799 train split")
    seed_process(int(config["run"]["seed"]), int(config["training"]["torch_threads"]))
    resolve_device(config["run"]["device"])
    repository = Path(__file__).resolve().parents[1]
    if resume:
        checkpoint = Path(resume).resolve()
        if checkpoint.suffix != ".zip":
            raise ValueError("--resume must point to an SB3 .zip checkpoint")
        # Standard path: <run>/checkpoints/<label>.zip
        run_dir = checkpoint.parents[1] if checkpoint.parent.name == "checkpoints" else checkpoint.parent
    else:
        run_dir = make_run_dir(config["run"]["output_root"], config["run"]["id"])
        checkpoint = None
    atomic_json(run_dir / "config.resolved.json", config)
    atomic_json(run_dir / "provenance.json", provenance(repository, config["run"]["device"]))
    (run_dir / "config.resolved.yaml").write_text(resolved_json(config), encoding="utf-8")
    vec_env = build_vec_env(config)
    try:
        if checkpoint:
            from stable_baselines3 import PPO
            model = PPO.load(str(checkpoint), env=vec_env, device=resolve_device(config["run"]["device"]))
        else:
            model = build_ppo(vec_env, config)
        callback = ProjectCheckpointCallback(run_dir, config)
        if checkpoint:
            state_path = checkpoint.with_suffix(".state.json")
            if state_path.exists():
                state = json.loads(state_path.read_text(encoding="utf-8"))
                sampler_states = state.get("sampler_states", [])
                if len(sampler_states) != vec_env.num_envs:
                    raise ValueError("Checkpoint sampler state count does not match configured n_envs")
                for index, sampler_state in enumerate(sampler_states):
                    vec_env.env_method("restore_sampler_state", sampler_state, indices=index)
                callback.best_score = float(state.get("best_score", float("-inf")))
        model.learn(total_timesteps=int(config["training"]["total_timesteps"]), callback=callback,
                    reset_num_timesteps=not bool(checkpoint), progress_bar=False)
        callback.finalize_full_validation()
    finally:
        vec_env.close()
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--resume", help="Checkpoint .zip to continue with reset_num_timesteps=False")
    args = parser.parse_args()
    run_dir = train(args.config, args.run_id, args.resume)
    print(run_dir)


if __name__ == "__main__":
    main()
