"""Checkpoint provenance, SB3 resume arithmetic, and idempotent finalization."""
from __future__ import annotations

import csv
import math
import os
import re
from pathlib import Path
from typing import Any, Mapping

from .utils import atomic_copy, atomic_json, read_json, sha256_file


def resume_plan(current_steps: int, target_steps: int, rollout_transitions: int) -> dict[str, int]:
    """Plan a whole-rollout SB3 resume without pretending partial rollouts train.

    With ``reset_num_timesteps=False``, SB3 treats ``learn(total_timesteps=...)``
    as an additional budget, but PPO collects whole rollouts.  The returned
    ``additional_budget`` is what must be passed to SB3; ``expected_final`` is
    the observable post-learn count after its final complete rollout.
    """
    current_steps, target_steps, rollout_transitions = map(int, (current_steps, target_steps, rollout_transitions))
    if current_steps < 0 or target_steps < 0 or rollout_transitions < 1:
        raise ValueError("Step counts must be non-negative and rollout size positive")
    remaining = max(0, target_steps - current_steps)
    rollouts = math.ceil(remaining / rollout_transitions) if remaining else 0
    return {
        "starting_steps": current_steps,
        "target_steps": target_steps,
        "rollout_transitions": rollout_transitions,
        "additional_budget": remaining,
        "complete_rollouts": rollouts,
        "expected_final_steps": current_steps + rollouts * rollout_transitions,
        "expected_overshoot": max(0, current_steps + rollouts * rollout_transitions - target_steps),
    }


def _atomic_model(model: Any, destination: Path) -> None:
    """Save an SB3 model atomically at an explicit .zip destination."""
    destination = Path(destination)
    if destination.suffix != ".zip":
        raise ValueError("Checkpoint destination must end in .zip")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix("").with_name(destination.stem + ".tmp")
    temporary.unlink(missing_ok=True)
    try:
        model.save(str(temporary))
        if not temporary.exists():
            raise RuntimeError(f"SB3 did not create expected temporary checkpoint {temporary}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def save_model_checkpoint(model: Any, destination: Path, *, phase: str, target_steps: int | None,
                          sampler_states: list[Any] | None = None, best_score: float | None = None) -> dict[str, Any]:
    """Save a checkpoint plus metadata that distinguishes callback and post-learn state."""
    _atomic_model(model, destination)
    n_steps = int(getattr(model, "n_steps"))
    n_envs = int(getattr(model, "n_envs"))
    n_epochs = int(getattr(model, "n_epochs"))
    n_updates = int(getattr(model, "_n_updates", 0))
    rollout_transitions = n_steps * n_envs
    completed_rollouts = n_updates // n_epochs if n_epochs else 0
    state: dict[str, Any] = {
        "schema_version": 2,
        "checkpoint_phase": phase,
        "num_timesteps": int(getattr(model, "num_timesteps")),
        "n_steps": n_steps,
        "n_envs": n_envs,
        "n_epochs": n_epochs,
        "rollout_transitions": rollout_transitions,
        "n_updates": n_updates,
        "completed_optimization_rollouts": completed_rollouts,
        "optimized_rollout_transitions": completed_rollouts * rollout_transitions,
        "target_steps": target_steps,
        "sha256": sha256_file(destination),
    }
    if sampler_states is not None:
        state["sampler_states"] = sampler_states
    if best_score is not None:
        state["best_score"] = float(best_score)
    atomic_json(destination.with_suffix(".state.json"), state)
    return state


def inspect_checkpoint(checkpoint: Path, device: str) -> dict[str, Any]:
    """Read actual SB3 metadata, retaining any checkpoint-side provenance."""
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    from stable_baselines3 import PPO

    model = PPO.load(str(checkpoint), device=device)
    state_path = checkpoint.with_suffix(".state.json")
    previous = read_json(state_path) if state_path.exists() else {}
    n_steps, n_envs, n_epochs = int(model.n_steps), int(model.n_envs), int(model.n_epochs)
    n_updates = int(getattr(model, "_n_updates", 0))
    rollout_transitions = n_steps * n_envs
    completed_rollouts = n_updates // n_epochs if n_epochs else 0
    metadata = dict(previous)
    metadata.update({
        "checkpoint": str(checkpoint),
        "sha256": sha256_file(checkpoint),
        "num_timesteps": int(model.num_timesteps),
        "n_steps": n_steps,
        "n_envs": n_envs,
        "n_epochs": n_epochs,
        "rollout_transitions": rollout_transitions,
        "n_updates": n_updates,
        "completed_optimization_rollouts": completed_rollouts,
        "optimized_rollout_transitions": completed_rollouts * rollout_transitions,
        "checkpoint_phase": previous.get("checkpoint_phase", "legacy_callback_during_rollout"),
    })
    return metadata


def materialize_final_checkpoint(run_dir: Path, source: Path, metadata: Mapping[str, Any]) -> tuple[Path, dict[str, Any]]:
    """Create an immutable final alias by byte-copying a verified source checkpoint."""
    run_dir, source = Path(run_dir), Path(source).resolve()
    destination = run_dir / "checkpoints" / "final.zip"
    manifest_path = run_dir / "checkpoints" / "final.manifest.json"
    source_hash = sha256_file(source)
    manifest = {
        "schema_version": 1,
        "source_checkpoint": str(source),
        "source_sha256": source_hash,
        "final_sha256": source_hash,
        "num_timesteps": int(metadata["num_timesteps"]),
        "n_updates": int(metadata["n_updates"]),
        "optimized_rollout_transitions": int(metadata["optimized_rollout_transitions"]),
        "checkpoint_phase": str(metadata["checkpoint_phase"]),
    }
    if destination.exists() or manifest_path.exists():
        if not destination.exists() or not manifest_path.exists():
            raise RuntimeError("Incomplete final checkpoint artifact; refuse to overwrite it")
        if read_json(manifest_path) != manifest or sha256_file(destination) != source_hash:
            raise RuntimeError("Existing final checkpoint conflicts with the requested recovery source")
        return destination, manifest
    atomic_copy(source, destination)
    if sha256_file(destination) != source_hash:
        raise RuntimeError("Final checkpoint hash differs from source after copy")
    atomic_json(manifest_path, manifest)
    atomic_json(destination.with_suffix(".state.json"), dict(metadata))
    return destination, manifest


def validation_rank(summary: Mapping[str, Any]) -> tuple[float, float, float]:
    by_density = list(summary["by_density"].values())
    if not by_density:
        raise ValueError("Cannot rank an empty validation summary")
    return (
        sum(float(row["collision_free_success"]["rate"]) for row in by_density) / len(by_density),
        -sum(float(row["any_collision"]["rate"]) for row in by_density) / len(by_density),
        sum(float(row["mean_route_completion"] or 0.0) for row in by_density) / len(by_density),
    )


def _csv_episode_count(path: Path) -> int:
    with path.open("r", newline="", encoding="utf-8") as stream:
        return sum(1 for _ in csv.DictReader(stream))


def select_historical_best(run_dir: Path, config: Mapping[str, Any], device: str) -> dict[str, Any]:
    """Select/copy the exact source weights for the best completed full validation."""
    run_dir = Path(run_dir)
    expected_episodes = len(config["training"]["full_validation_seeds"]) * len(config["environment"]["densities"])
    candidates: list[tuple[int, str, Path, dict[str, Any]]] = []
    full_root = run_dir / "validation"
    for directory in sorted(full_root.glob("full_step_*")):
        match = re.fullmatch(r"full_step_(\d+)", directory.name)
        if not match:
            continue
        summary_path, rows_path = directory / "summary.json", directory / "per_episode.csv"
        source = run_dir / "checkpoints" / f"step_{match.group(1)}.zip"
        if not (summary_path.is_file() and rows_path.is_file() and source.is_file()):
            continue
        summary = read_json(summary_path)
        if int(summary.get("episodes", -1)) != expected_episodes or _csv_episode_count(rows_path) != expected_episodes:
            continue
        candidates.append((int(match.group(1)), directory.name, source, summary))
    final_dir = full_root / "full_final"
    final_checkpoint = run_dir / "checkpoints" / "final.zip"
    if (final_dir / "summary.json").is_file() and (final_dir / "per_episode.csv").is_file() and final_checkpoint.is_file():
        summary = read_json(final_dir / "summary.json")
        if int(summary.get("episodes", -1)) == expected_episodes and _csv_episode_count(final_dir / "per_episode.csv") == expected_episodes:
            final_metadata = inspect_checkpoint(final_checkpoint, device)
            candidates.append((int(final_metadata["num_timesteps"]), "full_final", final_checkpoint, summary))
    if not candidates:
        raise RuntimeError("No complete full-validation result is available for best-checkpoint selection")

    # Ascending steps plus strict comparison makes exact ties deterministically retain the earlier checkpoint.
    candidates.sort(key=lambda item: (item[0], item[1]))
    winner = candidates[0]
    winner_rank = validation_rank(winner[3])
    for candidate in candidates[1:]:
        rank = validation_rank(candidate[3])
        if rank > winner_rank:
            winner, winner_rank = candidate, rank
    _, label, source, summary = winner
    metadata = inspect_checkpoint(source, device)
    source_hash = str(metadata["sha256"])
    record = {
        "schema_version": 1,
        "validation_label": label,
        "rank": list(winner_rank),
        "episodes": int(summary["episodes"]),
        "source_checkpoint": str(source.resolve()),
        "source_sha256": source_hash,
        "best_full_sha256": source_hash,
        "num_timesteps": int(metadata["num_timesteps"]),
        "n_updates": int(metadata["n_updates"]),
        "optimized_rollout_transitions": int(metadata["optimized_rollout_transitions"]),
        "checkpoint_phase": str(metadata["checkpoint_phase"]),
    }
    destination, record_path = run_dir / "best_full.zip", run_dir / "best_full.json"
    if destination.exists() or record_path.exists():
        if not destination.exists() or not record_path.exists():
            raise RuntimeError("Incomplete best_full artifact; refuse to overwrite it")
        if read_json(record_path) == record and sha256_file(destination) == source_hash:
            return record
        # Existing best_full files were produced by the historical in-memory-model bug.
        # Preserve source checkpoints and atomically replace only this derived alias.
    atomic_copy(source, destination)
    if sha256_file(destination) != source_hash:
        raise RuntimeError("best_full checkpoint hash differs from its selected source")
    atomic_json(record_path, record)
    return record
