"""Stable-Baselines3 PPO construction and device checks."""
from __future__ import annotations

from typing import Any, Mapping


def resolve_device(requested: str) -> str:
    import torch

    requested = str(requested)
    if requested == "cpu":
        return requested
    if requested == "cuda" or requested.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested device {requested!r}, but CUDA is unavailable. "
                "Install a CUDA-enabled PyTorch wheel in the GPU environment and verify torch.cuda.is_available()."
            )
        if requested.startswith("cuda:"):
            index = int(requested.partition(":")[2])
            if index >= torch.cuda.device_count():
                raise RuntimeError(f"Requested {requested}, but only {torch.cuda.device_count()} CUDA device(s) are visible")
        return requested
    raise ValueError("device must be cpu, cuda, or cuda:N")


def build_ppo(env, config: Mapping[str, Any]):
    from stable_baselines3 import PPO

    ppo, run = config["ppo"], config["run"]
    device = resolve_device(run["device"])
    return PPO(
        "MlpPolicy",
        env,
        learning_rate=float(ppo["learning_rate"]),
        n_steps=int(ppo["n_steps"]),
        batch_size=int(ppo["batch_size"]),
        n_epochs=int(ppo["n_epochs"]),
        gamma=float(ppo["gamma"]),
        gae_lambda=float(ppo["gae_lambda"]),
        clip_range=float(ppo["clip_range"]),
        ent_coef=float(ppo["ent_coef"]),
        vf_coef=float(ppo["vf_coef"]),
        max_grad_norm=float(ppo["max_grad_norm"]),
        policy_kwargs={"net_arch": {"pi": list(ppo["policy_layers"]), "vf": list(ppo["policy_layers"])}},
        tensorboard_log=None,
        device=device,
        seed=int(run["seed"]),
        verbose=1,
    )
