"""Configuration loading and protocol validation for PPO experiments."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

import yaml

DENSITIES = (0.0, 0.05, 0.10, 0.20)
SEED_SPLITS = {
    "train": (0, 800),
    "validation": (800, 900),
    "pilot": (1000, 1100),
    "historical": (2000, 2100),
    "final": (3000, 3100),
}

DEFAULT_CONFIG: dict[str, Any] = {
    "run": {"id": None, "output_root": "outputs", "seed": 101, "device": "cpu"},
    "environment": {
        "split": "train", "densities": list(DENSITIES), "n_envs": 4, "horizon": 1000,
        "use_render": False, "store_map": False,
    },
    "reward": {"beta_c": 0.0},
    "ppo": {
        "learning_rate": 3e-4, "gamma": 0.99, "gae_lambda": 0.95, "clip_range": 0.2,
        "n_steps": 512, "batch_size": 256, "n_epochs": 10, "vf_coef": 0.5,
        "max_grad_norm": 0.5, "ent_coef": 0.0, "policy_layers": [256, 256],
    },
    "training": {
        "total_timesteps": 1_000_000, "checkpoint_interval": 50_000,
        "early_validation_interval": 50_000, "full_validation_interval": 250_000,
        "early_validation_seeds": list(range(800, 810)), "full_validation_seeds": list(range(800, 900)),
        "deterministic_validation": True, "torch_threads": 1,
    },
}


def _merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), Mapping):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config, apply defaults, and fail early on protocol violations."""
    with Path(path).open("r", encoding="utf-8") as stream:
        supplied = yaml.safe_load(stream) or {}
    if not isinstance(supplied, Mapping):
        raise ValueError("PPO configuration must be a YAML mapping")
    config = _merge(copy.deepcopy(DEFAULT_CONFIG), supplied)
    validate_config(config)
    return config


def validate_config(config: Mapping[str, Any]) -> None:
    env, reward, ppo, training = (config[k] for k in ("environment", "reward", "ppo", "training"))
    split = env["split"]
    if split not in SEED_SPLITS:
        raise ValueError(f"Unknown seed split: {split}")
    densities = tuple(float(x) for x in env["densities"])
    if not densities or any(x not in DENSITIES for x in densities):
        raise ValueError(f"Densities must be chosen from {DENSITIES}, got {densities}")
    if int(env["n_envs"]) < 1:
        raise ValueError("environment.n_envs must be positive")
    if int(env["horizon"]) != 1000:
        raise ValueError("The primary benchmark horizon is exactly 1000 decisions")
    beta = float(reward["beta_c"])
    if beta < 0 or not beta < float("inf"):
        raise ValueError("reward.beta_c must be finite and non-negative")
    n_steps, n_envs, batch = int(ppo["n_steps"]), int(env["n_envs"]), int(ppo["batch_size"])
    if n_steps < 2 or batch < 1 or (n_steps * n_envs) % batch:
        raise ValueError("n_steps * n_envs must be divisible by batch_size")
    if any(int(seed) < 800 or int(seed) >= 900 for seed in training["early_validation_seeds"]):
        raise ValueError("Early validation must use only seeds 800-899")
    if any(int(seed) < 800 or int(seed) >= 900 for seed in training["full_validation_seeds"]):
        raise ValueError("Full validation must use only seeds 800-899")
    if config["run"]["device"] not in ("cpu", "cuda") and not str(config["run"]["device"]).startswith("cuda:"):
        raise ValueError("device must be cpu, cuda, or cuda:N")


def resolved_json(config: Mapping[str, Any]) -> str:
    return json.dumps(config, sort_keys=True, indent=2)
