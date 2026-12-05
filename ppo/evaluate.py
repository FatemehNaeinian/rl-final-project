"""Fresh-environment deterministic PPO or released-expert evaluation.

Evaluation is deliberately resumable. A full validation is expensive (400
episodes in the primary protocol), so each durable episode record is committed
before the next environment is created. The immutable manifest binds those
records to one checkpoint and one evaluation configuration.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from .config import load_config
from .env import make_wrapped_env
from .metrics import StallDetector, aggregate_episodes
from .utils import atomic_json, read_json, sha256_file

EVALUATION_SCHEMA_VERSION = 1


def _event(info: dict[str, Any], name: str) -> bool:
    return bool(info.get(name, info.get(name.lower(), False)))


def _pretrained_expert_identity() -> dict[str, Any]:
    """Identify the frozen official expert without pretending it is an SB3 zip."""
    module = importlib.import_module("metadrive.examples.ppo_expert.numpy_expert")
    source = Path(module.__file__).resolve()
    weights = source.with_name("expert_weights.npz")
    if not weights.is_file():
        raise FileNotFoundError(f"Official MetaDrive expert weights are missing: {weights}")
    import metadrive
    return {
        "kind": "metadrive_numpy_pretrained_ppo_expert",
        "callable": "metadrive.examples.ppo_expert.numpy_expert.expert",
        "source_path": str(source),
        "source_sha256": sha256_file(source),
        "weights_path": str(weights),
        "weights_sha256": sha256_file(weights),
        "metadrive_path": str(Path(metadrive.__file__).resolve()),
        "metadrive_version": getattr(metadrive, "VERSION", None),
    }


def _call_pretrained_expert(vehicle: Any, deterministic: bool) -> Any:
    """Small seam for focused tests; calls MetaDrive's official frozen policy."""
    from metadrive.examples.ppo_expert.numpy_expert import expert
    return expert(vehicle, deterministic=deterministic)


def _expert_action(env: Any, _obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
    """Evaluate MetaDrive's official expert against this episode's ego vehicle.

    ``_obs`` deliberately is not passed to the released expert.  Its official
    implementation builds its own 275-element lidar/state observation and
    performs the historical index-10/index-15 correction exactly once.
    """
    action = np.asarray(_call_pretrained_expert(env.unwrapped.agent, bool(deterministic)), dtype=np.float32)
    if action.shape != (2,) or not np.all(np.isfinite(action)):
        raise ValueError(
            "MetaDrive pretrained expert must return a finite two-element normalized continuous action; "
            f"got shape={action.shape}, values={action!r}"
        )
    return action


def _bind_expert_policy(env: Any) -> Callable[[np.ndarray, bool], np.ndarray]:
    """Bind an expert action callable to one fresh evaluation environment."""
    return lambda obs, deterministic=True: _expert_action(env, obs, deterministic)


def evaluate_episode(policy: Callable, env, seed: int, density: float, deterministic: bool = True) -> dict[str, Any]:
    """Run one policy without gradients in a fresh environment."""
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


def _json_digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _episode_key(seed: int, density: float) -> str:
    return f"{int(seed)}:{float(density):.12g}"


def _expected_episodes(config: Mapping[str, Any], seeds: Iterable[int]) -> list[dict[str, Any]]:
    return [
        {"key": _episode_key(int(seed), float(density)), "seed": int(seed), "density": float(density)}
        for density in config["environment"]["densities"] for seed in seeds
    ]


def _evaluation_identity(model_path: str | None, config: Mapping[str, Any], seeds: list[int],
                         controller: str, deterministic: bool) -> dict[str, Any]:
    if controller not in ("sb3", "expert"):
        raise ValueError("controller must be sb3 or expert")
    identity: dict[str, Any] = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "controller": controller,
        "deterministic": bool(deterministic),
        "config_sha256": _json_digest(dict(config)),
        "episodes": _expected_episodes(config, seeds),
    }
    if controller == "expert":
        if model_path is not None:
            raise ValueError("The frozen MetaDrive expert does not accept an SB3 checkpoint")
        identity["controller_artifact"] = _pretrained_expert_identity()
    elif model_path is not None:
        path = Path(model_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        identity["checkpoint"] = {"path": str(path), "sha256": sha256_file(path)}
    else:
        raise ValueError("--checkpoint is required for controller=sb3")
    return identity


def _is_empty_legacy_expert_manifest(manifest: Mapping[str, Any], identity: Mapping[str, Any], jsonl_path: Path) -> bool:
    """Allow migration of the known failed expert invocation with zero rows."""
    previous = manifest.get("identity")
    if not isinstance(previous, dict) or previous.get("controller") != "expert" or previous.get("checkpoint") is not None:
        return False
    legacy = dict(identity)
    legacy.pop("controller_artifact", None)
    legacy["checkpoint"] = None
    return previous == legacy and not _read_jsonl(jsonl_path)


def _serializable_row(row: Mapping[str, Any]) -> dict[str, Any]:
    # Retain individual controller timings in the journal so aggregate latency
    # statistics survive an interrupted validation. Terminal info can be large
    # and is not part of the persisted metrics contract.
    return {key: value for key, value in row.items() if key != "termination_info"}


def _read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupt JSONL record at {path}:{line_number}") from exc
            if not isinstance(record, dict) or "_evaluation_key" not in record:
                raise ValueError(f"Malformed JSONL record at {path}:{line_number}")
            key = str(record["_evaluation_key"])
            if key in records:
                raise ValueError(f"Duplicate evaluation record for {key} in {path}")
            records[key] = record
    return records


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    """Append one complete record and force it to disk before continuing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(dict(record), sort_keys=True, default=str) + "\n"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())


def _atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = list(rows[0]) if rows else ["seed"]
    descriptor, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _write_progress(output_dir: Path, identity: Mapping[str, Any], records: Mapping[str, Any], expected_count: int) -> None:
    atomic_json(output_dir / "progress.json", {
        "manifest_sha256": _json_digest(identity),
        "completed_episodes": len(records),
        "expected_episodes": expected_count,
        "complete": len(records) == expected_count,
    })


def _finalize_records(records: Mapping[str, dict[str, Any]], identity: Mapping[str, Any], output_dir: Path) -> dict[str, Any]:
    expected = list(identity["episodes"])
    expected_keys = [str(item["key"]) for item in expected]
    missing = [key for key in expected_keys if key not in records]
    if missing:
        raise RuntimeError(f"Cannot finalize incomplete validation; {len(missing)} episode(s) remain")
    metric_rows = []
    csv_rows = []
    for key in expected_keys:
        record = dict(records[key])
        record.pop("_evaluation_key", None)
        metric_rows.append(record)
        csv_rows.append({name: value for name, value in record.items() if name != "controller_latencies_ms"})
    csv_path, summary_path = output_dir / "per_episode.csv", output_dir / "summary.json"
    if not csv_path.exists():
        _atomic_csv(csv_path, csv_rows)
    if summary_path.exists():
        return read_json(summary_path)
    densities = [float(density) for density in dict.fromkeys(record["density"] for record in metric_rows)]
    by_density = {
        str(density): aggregate_episodes([row for row in metric_rows if row["density"] == density])
        for density in densities
    }
    summary = {
        "controller": identity["controller"], "deterministic": identity["deterministic"],
        "episodes": len(metric_rows), "by_density": by_density, "overall": aggregate_episodes(metric_rows),
        "manifest_sha256": _json_digest(identity),
    }
    atomic_json(summary_path, summary)
    return summary


def evaluate(model_path: str | None, config: dict[str, Any], seeds: list[int], output_dir: Path,
             controller: str = "sb3", deterministic: bool = True) -> dict[str, Any]:
    """Evaluate every missing seed/density pair in a fresh environment.

    Existing legacy completed results (which predate manifests) are returned
    unchanged. Incomplete legacy directories are rejected instead of risking a
    mixed evaluation population.
    """
    output_dir = Path(output_dir)
    identity = _evaluation_identity(model_path, config, seeds, controller, deterministic)
    manifest_path, summary_path = output_dir / "manifest.json", output_dir / "summary.json"
    csv_path, jsonl_path = output_dir / "per_episode.csv", output_dir / "per_episode.jsonl"
    output_dir.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest.get("identity") != identity:
            if _is_empty_legacy_expert_manifest(manifest, identity, jsonl_path):
                atomic_json(manifest_path, {"identity": identity, "expected_episodes": len(identity["episodes"])})
            else:
                raise ValueError("Evaluation directory belongs to a different checkpoint or configuration")
    elif summary_path.exists() and csv_path.exists():
        # Historical full_step_* outputs are immutable evidence and must not be rewritten.
        return read_json(summary_path)
    elif any(output_dir.iterdir()):
        raise ValueError(f"Refusing to mix resumable evaluation with legacy/incomplete files in {output_dir}")
    else:
        atomic_json(manifest_path, {"identity": identity, "expected_episodes": len(identity["episodes"])})

    records = _read_jsonl(jsonl_path)
    expected = {str(item["key"]): item for item in identity["episodes"]}
    unexpected = set(records) - set(expected)
    if unexpected:
        raise ValueError(f"Evaluation journal has unexpected episode keys: {sorted(unexpected)!r}")
    _write_progress(output_dir, identity, records, len(expected))
    if len(records) == len(expected):
        return _finalize_records(records, identity, output_dir)

    policy: Callable[[np.ndarray, bool], np.ndarray] | None
    if controller == "sb3":
        from stable_baselines3 import PPO
        from .model import resolve_device
        model = PPO.load(model_path, device=resolve_device(config["run"]["device"]))
        policy = lambda obs, deterministic=True: model.predict(obs, deterministic=deterministic)[0]
    elif controller == "expert":
        policy = None
    else:
        raise ValueError("controller must be sb3 or expert")

    for item in identity["episodes"]:
        key = str(item["key"])
        if key in records:
            continue
        density, seed = float(item["density"]), int(item["seed"])
        env = make_wrapped_env(
            split="validation" if 800 <= seed < 900 else "final" if 3000 <= seed < 3100 else "train",
            density=density, beta_c=float(config["reward"]["beta_c"]), worker_index=0,
            run_seed=int(config["run"]["seed"]), horizon=1000,
        )
        try:
            episode_policy = _bind_expert_policy(env) if controller == "expert" else policy
            assert episode_policy is not None
            row = _serializable_row(evaluate_episode(episode_policy, env, seed, density, deterministic))
        finally:
            env.close()
        row["_evaluation_key"] = key
        _append_jsonl(jsonl_path, row)
        records[key] = row
        _write_progress(output_dir, identity, records, len(expected))
    return _finalize_records(records, identity, output_dir)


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
