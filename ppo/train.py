"""Train, safely resume, or finalize an SB3 PPO policy."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping

from .callbacks import ProjectCheckpointCallback
from .config import load_config, resolved_json
from .env import make_env_factory
from .evaluate import evaluate
from .model import build_ppo, resolve_device
from .recovery import (inspect_checkpoint, materialize_final_checkpoint, resume_plan,
                       save_model_checkpoint, select_historical_best)
from .utils import atomic_json, make_run_dir, provenance, read_json, seed_process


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


def _write_json_if_changed(path: Path, payload: Mapping[str, Any]) -> None:
    if path.exists() and read_json(path) == dict(payload):
        return
    atomic_json(path, payload)


def _run_dir_for_checkpoint(checkpoint: Path) -> Path:
    return checkpoint.parents[1] if checkpoint.parent.name == "checkpoints" else checkpoint.parent


def _validate_recovery_config(config: Mapping[str, Any], run_dir: Path) -> None:
    persisted_path = run_dir / "config.resolved.json"
    if not persisted_path.is_file():
        raise FileNotFoundError(f"Recovery requires the original resolved config: {persisted_path}")
    persisted = read_json(persisted_path)
    if dict(config) != persisted:
        raise ValueError(
            "Recovery config differs from the original run configuration. "
            "Use the original config file; do not change reward, PPO, environment, seed, or device."
        )


def _restore_sampler_state(checkpoint: Path, vec_env) -> float:
    state_path = checkpoint.with_suffix(".state.json")
    if not state_path.exists():
        return float("-inf")
    state = read_json(state_path)
    sampler_states = state.get("sampler_states")
    if sampler_states is not None:
        if len(sampler_states) != vec_env.num_envs:
            raise ValueError("Checkpoint sampler state count does not match configured n_envs")
        for index, sampler_state in enumerate(sampler_states):
            vec_env.env_method("restore_sampler_state", sampler_state, indices=index)
    return float(state.get("best_score", float("-inf")))


def _finalize(run_dir: Path, config: dict, source_checkpoint: Path, device: str,
              recovery: Mapping[str, Any]) -> Path:
    """Finalize a source snapshot without starting training workers."""
    source_metadata = inspect_checkpoint(source_checkpoint, device)
    final_checkpoint, final_manifest = materialize_final_checkpoint(run_dir, source_checkpoint, source_metadata)
    summary = evaluate(
        str(final_checkpoint), config, list(config["training"]["full_validation_seeds"]),
        run_dir / "validation" / "full_final",
        deterministic=bool(config["training"]["deterministic_validation"]),
    )
    best = select_historical_best(run_dir, config, device)
    record = {
        "schema_version": 1,
        "source_checkpoint": str(Path(source_checkpoint).resolve()),
        "final_checkpoint": str(final_checkpoint.resolve()),
        "final_manifest": final_manifest,
        "recovery": dict(recovery),
        "full_validation_episodes": int(summary["episodes"]),
        "selected_best_full": best,
    }
    _write_json_if_changed(run_dir / "recovery" / "finalization.json", record)
    return run_dir


def train(config_path: str, run_id: str | None = None, resume: str | None = None,
          target_total_timesteps: int | None = None, finalize_only: bool = False) -> Path:
    """Train or safely recover a run.

    ``target_total_timesteps`` is a target, not an assertion of an exact final
    SB3 count: PPO always completes an entire ``n_steps * n_envs`` rollout.
    """
    config = load_config(config_path)
    if run_id:
        config["run"]["id"] = run_id
    if not config["run"]["id"]:
        raise ValueError("Set run.id in config or pass --run-id")
    if config["environment"]["split"] != "train":
        raise ValueError("Training is authorized only on the 0-799 train split")
    if finalize_only and not resume:
        raise ValueError("--finalize-only requires --resume CHECKPOINT.zip")
    seed_process(int(config["run"]["seed"]), int(config["training"]["torch_threads"]))
    device = resolve_device(str(config["run"]["device"]))
    target = int(target_total_timesteps if target_total_timesteps is not None else config["training"]["total_timesteps"])
    if target < 1:
        raise ValueError("--target-total-timesteps must be positive")
    repository = Path(__file__).resolve().parents[1]

    if resume:
        checkpoint = Path(resume).resolve()
        if checkpoint.suffix != ".zip":
            raise ValueError("--resume must point to an SB3 .zip checkpoint")
        run_dir = _run_dir_for_checkpoint(checkpoint)
        _validate_recovery_config(config, run_dir)
        checkpoint_metadata = inspect_checkpoint(checkpoint, device)
        plan = resume_plan(
            int(checkpoint_metadata["num_timesteps"]), target,
            int(checkpoint_metadata["rollout_transitions"]),
        )
        recovery: dict[str, Any] = {
            "mode": "finalize_only" if finalize_only else "resume",
            "source_checkpoint": str(checkpoint), "source_sha256": checkpoint_metadata["sha256"],
            "source_checkpoint_phase": checkpoint_metadata["checkpoint_phase"],
            "source_n_updates": checkpoint_metadata["n_updates"],
            **plan,
        }
        _write_json_if_changed(run_dir / "recovery" / "resume_plan.json", recovery)
        if finalize_only:
            if int(checkpoint_metadata["num_timesteps"]) < target:
                raise ValueError("--finalize-only requires a checkpoint at or beyond the requested target")
            return _finalize(run_dir, config, checkpoint, device, recovery)
        if plan["additional_budget"] == 0:
            return _finalize(run_dir, config, checkpoint, device, recovery)
    else:
        run_dir = make_run_dir(config["run"]["output_root"], config["run"]["id"])
        checkpoint = None
        checkpoint_metadata = None
        rollout_size = int(config["ppo"]["n_steps"]) * int(config["environment"]["n_envs"])
        plan = resume_plan(0, target, rollout_size)
        recovery = {"mode": "new_training", **plan}
        atomic_json(run_dir / "config.resolved.json", config)
        atomic_json(run_dir / "provenance.json", provenance(repository, config["run"]["device"]))
        (run_dir / "config.resolved.yaml").write_text(resolved_json(config), encoding="utf-8")
        _write_json_if_changed(run_dir / "recovery" / "resume_plan.json", recovery)

    # Training workers are created only when there is a nonzero additional
    # budget. Finalize-only and completed runs take the branch above.
    vec_env = build_vec_env(config)
    try:
        if checkpoint:
            from stable_baselines3 import PPO
            model = PPO.load(str(checkpoint), env=vec_env, device=device)
            best_score = _restore_sampler_state(checkpoint, vec_env)
        else:
            model = build_ppo(vec_env, config)
            best_score = float("-inf")
        rollout_transitions = int(model.n_steps) * int(vec_env.num_envs)
        if rollout_transitions != int(plan["rollout_transitions"]):
            raise ValueError("Loaded checkpoint rollout size differs from the requested recovery configuration")
        callback = ProjectCheckpointCallback(
            run_dir, config, starting_steps=int(model.num_timesteps), target_steps=target, best_score=best_score,
        )
        # SB3's reset_num_timesteps=False makes this an *additional* budget.
        model.learn(total_timesteps=int(plan["additional_budget"]), callback=callback,
                    reset_num_timesteps=not bool(checkpoint), progress_bar=False)
        actual_steps = int(model.num_timesteps)
        postlearn_checkpoint = run_dir / "checkpoints" / f"postlearn_step_{actual_steps}.zip"
        sampler_states = vec_env.env_method("sampler_state")
        postlearn_metadata = save_model_checkpoint(
            model, postlearn_checkpoint, phase="post_learn_after_completed_update", target_steps=target,
            sampler_states=sampler_states, best_score=callback.best_score,
        )
    finally:
        vec_env.close()

    recovery = {
        **recovery,
        "actual_final_steps": int(postlearn_metadata["num_timesteps"]),
        "actual_final_n_updates": int(postlearn_metadata["n_updates"]),
        "actual_final_checkpoint": str(postlearn_checkpoint.resolve()),
        "actual_final_sha256": postlearn_metadata["sha256"],
    }
    _write_json_if_changed(run_dir / "recovery" / "resume_plan.json", recovery)
    return _finalize(run_dir, config, postlearn_checkpoint, device, recovery)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--resume", help="Checkpoint .zip to continue with reset_num_timesteps=False")
    parser.add_argument("--target-total-timesteps", type=int,
                        help="Target total steps; a completed PPO rollout may overshoot it")
    parser.add_argument("--finalize-only", action="store_true",
                        help="Do not train; materialize/check final artifacts and resume validation only")
    args = parser.parse_args()
    run_dir = train(args.config, args.run_id, args.resume, args.target_total_timesteps, args.finalize_only)
    print(run_dir)


if __name__ == "__main__":
    main()
