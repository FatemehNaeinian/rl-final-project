"""Launch isolated CPU or CUDA PPO jobs without shared output paths."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    jobs = manifest.get("jobs", [])
    if not jobs:
        raise ValueError("Launcher manifest has no jobs")
    processes: list[tuple[str, subprocess.Popen]] = []
    for job in jobs:
        run_id, config, visible_gpu = job["run_id"], job["config"], job.get("cuda_visible_device")
        cmd = [sys.executable, "-m", "ppo.train", "--config", config, "--run-id", run_id]
        environment = os.environ.copy()
        if visible_gpu is not None:
            environment["CUDA_VISIBLE_DEVICES"] = str(visible_gpu)
        print("CUDA_VISIBLE_DEVICES={} {}".format(environment.get("CUDA_VISIBLE_DEVICES", ""), " ".join(cmd)))
        if args.dry_run:
            continue
        log_dir = Path("outputs") / "launcher_logs" / run_id
        log_dir.mkdir(parents=True, exist_ok=False)
        stream = (log_dir / "launcher.stdout_stderr.log").open("w", encoding="utf-8")
        processes.append((run_id, subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, env=environment)))
    failures = []
    for run_id, process in processes:
        status = process.wait()
        if status:
            failures.append(f"{run_id} exited {status}")
    if failures:
        raise SystemExit("; ".join(failures))


if __name__ == "__main__":
    main()
