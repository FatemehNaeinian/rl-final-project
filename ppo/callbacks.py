"""Checkpoint and early-validation callbacks for SB3 PPO."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from stable_baselines3.common.callbacks import BaseCallback

from .evaluate import evaluate
from .utils import atomic_json


class ProjectCheckpointCallback(BaseCallback):
    def __init__(self, run_dir: Path, config: Mapping[str, Any], verbose: int = 0):
        super().__init__(verbose=verbose)
        self.run_dir, self.config = run_dir, config
        self.last_checkpoint = 0
        self.last_early_validation = 0
        self.last_full_validation = 0
        self.best_score = float("-inf")
        self.best_full_rank: tuple[float, float, float] | None = None

    def _atomic_model(self, destination: Path) -> None:
        temporary = destination.with_name(destination.name + ".tmp")
        self.model.save(str(temporary))
        # SB3 preserves an explicit suffix, so ``step.tmp`` is the emitted file.
        os.replace(str(temporary), str(destination) + ".zip")

    def _checkpoint(self, label: str) -> Path:
        path = self.run_dir / "checkpoints" / label
        path.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_model(path)
        sampler_states = self.training_env.env_method("sampler_state")
        atomic_json(path.with_suffix(".state.json"), {"num_timesteps": self.num_timesteps, "best_score": self.best_score,
                                                        "sampler_states": sampler_states})
        return path.with_suffix(".zip")

    def _evaluate(self, seeds: list[int], label: str, checkpoint: Path | None = None) -> tuple[dict, Path]:
        checkpoint = checkpoint or self._checkpoint(f"step_{self.num_timesteps}")
        result = evaluate(str(checkpoint), dict(self.config), seeds, self.run_dir / "validation" / label)
        return result, checkpoint

    @staticmethod
    def _rank(result: dict) -> tuple[float, float, float]:
        by_density = list(result["by_density"].values())
        return (
            sum(row["collision_free_success"]["rate"] for row in by_density) / len(by_density),
            -sum(row["any_collision"]["rate"] for row in by_density) / len(by_density),
            sum((row["mean_route_completion"] or 0.0) for row in by_density) / len(by_density),
        )

    def _consider_full_best(self, result: dict, checkpoint: Path) -> None:
        rank = self._rank(result)
        if self.best_full_rank is None or rank > self.best_full_rank:
            self.best_full_rank = rank
            self._atomic_model(self.run_dir / "best_full")
            atomic_json(self.run_dir / "best_full.json", {"rank": rank, "step": self.num_timesteps,
                                                            "checkpoint": str(checkpoint)})

    def _on_step(self) -> bool:
        training = self.config["training"]
        if self.num_timesteps - self.last_checkpoint >= int(training["checkpoint_interval"]):
            self._checkpoint(f"step_{self.num_timesteps}")
            self.last_checkpoint = self.num_timesteps
        if self.num_timesteps - self.last_early_validation >= int(training["early_validation_interval"]):
            result, _ = self._evaluate(list(training["early_validation_seeds"]), f"early_step_{self.num_timesteps}")
            score = self._rank(result)[0]
            self.last_early_validation = self.num_timesteps
            if score > self.best_score:
                self.best_score = score
                self._atomic_model(self.run_dir / "best_early")
                atomic_json(self.run_dir / "best_early.json", {"score": score, "step": self.num_timesteps})
        if self.num_timesteps - self.last_full_validation >= int(training["full_validation_interval"]):
            result, checkpoint = self._evaluate(list(training["full_validation_seeds"]), f"full_step_{self.num_timesteps}")
            self._consider_full_best(result, checkpoint)
            self.last_full_validation = self.num_timesteps
        return True

    def finalize_full_validation(self) -> None:
        """Evaluate the final checkpoint on the configured full validation pool."""
        checkpoint = self._checkpoint("final")
        result, checkpoint = self._evaluate(list(self.config["training"]["full_validation_seeds"]), "full_final", checkpoint)
        self._consider_full_best(result, checkpoint)
