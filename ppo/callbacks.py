"""Checkpoint and validation callbacks for SB3 PPO."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

from stable_baselines3.common.callbacks import BaseCallback

from .evaluate import evaluate
from .recovery import save_model_checkpoint, select_historical_best, validation_rank
from .utils import atomic_copy, atomic_json, sha256_file


class ProjectCheckpointCallback(BaseCallback):
    """Periodic evidence collection that never labels a callback snapshot post-learn.

    SB3 invokes ``on_step`` while it is collecting a rollout. A checkpoint
    written here is intentionally annotated as such; the corresponding PPO
    update occurs only after ``collect_rollouts`` returns to SB3's learn loop.
    """

    def __init__(self, run_dir: Path, config: Mapping[str, Any], *, starting_steps: int = 0,
                 target_steps: int | None = None, best_score: float = float("-inf"), verbose: int = 0):
        super().__init__(verbose=verbose)
        self.run_dir, self.config = Path(run_dir), config
        self.last_checkpoint = int(starting_steps)
        self.last_early_validation = int(starting_steps)
        self.last_full_validation = int(starting_steps)
        self.target_steps = int(target_steps) if target_steps is not None else None
        self.best_score = float(best_score)

    def _checkpoint(self, label: str) -> Path:
        destination = self.run_dir / "checkpoints" / f"{label}.zip"
        sampler_states = self.training_env.env_method("sampler_state")
        save_model_checkpoint(
            self.model, destination, phase="callback_during_rollout", target_steps=self.target_steps,
            sampler_states=sampler_states, best_score=self.best_score,
        )
        return destination

    def _evaluate(self, seeds: list[int], label: str, checkpoint: Path | None = None) -> tuple[dict, Path]:
        checkpoint = checkpoint or self._checkpoint(f"step_{self.num_timesteps}")
        result = evaluate(str(checkpoint), dict(self.config), seeds, self.run_dir / "validation" / label)
        return result, checkpoint

    def _copy_best_early(self, source: Path, score: float) -> None:
        destination = self.run_dir / "best_early.zip"
        source_hash = sha256_file(source)
        if destination.exists() and sha256_file(destination) == source_hash:
            return
        atomic_copy(source, destination)
        if sha256_file(destination) != source_hash:
            raise RuntimeError("best_early checkpoint hash differs from source")
        atomic_json(self.run_dir / "best_early.json", {
            "score": score, "checkpoint": str(source.resolve()), "sha256": source_hash,
            "step": self.num_timesteps,
        })

    def _on_step(self) -> bool:
        # Final recovery is performed after model.learn() returns. Suppressing
        # events at the target avoids a duplicated 400-episode full validation
        # and avoids mistaking a pre-update callback snapshot for the final model.
        if self.target_steps is not None and self.num_timesteps >= self.target_steps:
            return True
        training = self.config["training"]
        if self.num_timesteps - self.last_checkpoint >= int(training["checkpoint_interval"]):
            self._checkpoint(f"step_{self.num_timesteps}")
            self.last_checkpoint = self.num_timesteps
        if self.num_timesteps - self.last_early_validation >= int(training["early_validation_interval"]):
            result, checkpoint = self._evaluate(list(training["early_validation_seeds"]), f"early_step_{self.num_timesteps}")
            score = validation_rank(result)[0]
            self.last_early_validation = self.num_timesteps
            if score > self.best_score:
                self.best_score = score
                self._copy_best_early(checkpoint, score)
        if self.num_timesteps - self.last_full_validation >= int(training["full_validation_interval"]):
            self._evaluate(list(training["full_validation_seeds"]), f"full_step_{self.num_timesteps}")
            # Selection copies the saved checkpoint, never the current in-memory model.
            select_historical_best(self.run_dir, self.config, str(self.config["run"]["device"]))
            self.last_full_validation = self.num_timesteps
        return True
