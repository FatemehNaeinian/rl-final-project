"""Run directories, atomic writes, reproducibility metadata, and RNG utilities."""
from __future__ import annotations

import json
import os
import platform
import random
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def seed_process(seed: int, torch_threads: int = 1) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)


def atomic_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True, indent=2, default=str)
            stream.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def read_json(path: str | Path) -> dict[str, Any]:
    """Read an object-valued JSON document with a useful failure mode."""
    with Path(path).open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the content hash used to bind derived artifacts to a checkpoint."""
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_copy(source: str | Path, destination: str | Path) -> None:
    """Copy a file durably without exposing a partial destination.

    Checkpoints are source-of-truth artifacts.  This helper deliberately copies
    rather than renames them, so recovery never consumes or mutates a source
    checkpoint.
    """
    source, destination = Path(source), Path(destination)
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, tmp = tempfile.mkstemp(prefix=destination.name, suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            with source.open("rb") as input_stream:
                shutil.copyfileobj(input_stream, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, destination)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def git_sha(repository: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def provenance(repository: Path, device: str) -> dict[str, Any]:
    import gymnasium
    import metadrive
    import stable_baselines3
    import torch
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "project_commit": git_sha(repository),
        "metadrive_path": metadrive.__file__, "metadrive_version": getattr(metadrive, "VERSION", None),
        "torch_version": torch.__version__, "sb3_version": stable_baselines3.__version__,
        "gymnasium_version": gymnasium.__version__, "device_requested": device,
        "cuda_available": torch.cuda.is_available(), "cuda_device_count": torch.cuda.device_count(),
        "platform": platform.platform(), "python": platform.python_version(),
    }


def make_run_dir(root: str | Path, run_id: str) -> Path:
    path = Path(root).resolve() / run_id
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty run directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path
