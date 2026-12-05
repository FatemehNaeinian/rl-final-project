"""Episode-level metrics and dependency-free aggregate statistics."""
from __future__ import annotations

import math
from collections import deque
from statistics import mean
from typing import Any, Iterable, Mapping

import numpy as np


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float | None, float | None]:
    if total == 0:
        return None, None
    p = successes / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return centre - radius, centre + radius


class StallDetector:
    """Diagnostic only: 100 low-speed decisions and progress across 100 transitions."""

    def __init__(self, initial_route_completion: float):
        self.speeds: deque[float] = deque(maxlen=100)
        # Store start plus one completion after each transition: 101 values span 100 transitions.
        self.progress: deque[float] = deque([float(initial_route_completion)], maxlen=101)
        self.ever_stalled = False

    def update(self, speed_km_h: float, route_completion: float) -> bool:
        self.speeds.append(float(speed_km_h))
        self.progress.append(float(route_completion))
        stalled = len(self.speeds) == 100 and len(self.progress) == 101 and all(v <= 1.0 for v in self.speeds) \
            and self.progress[-1] - self.progress[0] < 0.005
        self.ever_stalled = self.ever_stalled or stalled
        return stalled


def quantiles(values: Iterable[float]) -> dict[str, float | None]:
    data = np.asarray(list(values), dtype=float)
    if not len(data):
        return {"mean": None, "p95": None, "p99": None, "max": None}
    return {"mean": float(data.mean()), "p95": float(np.percentile(data, 95)), "p99": float(np.percentile(data, 99)),
            "max": float(data.max())}


def aggregate_episodes(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    def count(key: str) -> int:
        return sum(bool(row.get(key, False)) for row in rows)
    cfs = count("collision_free_success")
    summary: dict[str, Any] = {"episodes": total}
    for key in ("destination_success", "collision_free_success", "any_collision", "crash_vehicle", "out_of_road", "timeout", "stalled"):
        successes = count(key)
        lo, hi = wilson_interval(successes, total)
        summary[key] = {"count": successes, "rate": successes / total if total else None, "wilson95": [lo, hi]}
    successful = [float(row["duration_s"]) for row in rows if row.get("collision_free_success")]
    summary["mean_success_duration_s"] = mean(successful) if successful else None
    for key in ("route_completion", "safety_cost", "mean_speed_km_h"):
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        summary[f"mean_{key}"] = mean(values) if values else None
    summary["controller_latency_ms"] = quantiles(
        latency for row in rows for latency in row.get("controller_latencies_ms", [])
    )
    latency_count = sum(len(row.get("controller_latencies_ms", [])) for row in rows)
    summary["fraction_latency_over_100ms"] = (
        sum(latency > 100 for row in rows for latency in row.get("controller_latencies_ms", [])) / latency_count
        if latency_count else None
    )
    return summary
