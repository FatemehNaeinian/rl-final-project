"""Run directories, atomic writes, reproducibility metadata, and RNG utilities."""
from __future__ import annotations

import json
import os
import platform
import random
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
