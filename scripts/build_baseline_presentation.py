"""Package immutable IDM and official-expert validation evidence for presentation.

This script reads existing 400-episode artifacts only. It never trains or
evaluates a policy.  Rendering is intentionally delegated to
``render_baseline_videos.py`` so result publication cannot be confused with a
new large-scale evaluation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "presentation_assets" / "baselines"
IDM_SOURCE = ROOT / "results" / "val" / "end" / "idm.csv"
EXPERT_ROOT = Path("/home/stavan/s5/MD/rl-final-project/outputs/pretrained_expert_validation")
EXPERT_SOURCE = EXPERT_ROOT / "per_episode.csv"
EXPERT_SUMMARY = EXPERT_ROOT / "summary.json"
EXPERT_MANIFEST = EXPERT_ROOT / "manifest.json"
DENSITY_NAMES = {0.0: "zero", 0.05: "low", 0.1: "medium", 0.2: "high"}

# Fixed before replaying any episode.  This is the requested matched validation
# panel: every combination of five seeds, four traffic densities, and both
# frozen controllers.  It is presentation coverage, not controller tuning.
VIDEO_SEEDS = (800, 801, 802, 803, 804)
SELECTIONS = tuple((density, seed) for density in sorted(DENSITY_NAMES) for seed in VIDEO_SEEDS)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_source(preferred: Path, cached_name: str) -> Path:
    """Use immutable external evidence when available, otherwise its committed copy.

    The fallback keeps the published scripts runnable from the ``ppo`` branch,
    which intentionally does not carry the original experiment output tree.
    """
    return preferred if preferred.is_file() else ASSETS / "sources" / cached_name


def _bool(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def _float(value: Any) -> float | None:
    if value in (None, "", "nan", "NaN"):
        return None
    return float(value)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["controller"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def _idm_records(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    records = []
    for row in rows:
        density = next(value for value, name in DENSITY_NAMES.items() if name == row["density"])
        success = _bool(row["success"])
        records.append({
            "controller": "IDM", "density": density, "seed": int(row["seed"]),
            "destination_success": success, "collision_free_success": _bool(row["collision_free_success"]),
            "any_collision": _bool(row["collided"]), "out_of_road": row["outcome"] == "out_of_road",
            "timeout": row["outcome"] == "timeout", "stalled": _bool(row["stalled"]),
            "route_completion": float(row["route_completion"]), "steps": int(row["steps"]),
            "successful_duration_s": _float(row["travel_time"]), "outcome": row["outcome"],
            "source_artifact": "sources/idm_validation.csv",
        })
    return records


def _expert_outcome(row: dict[str, str]) -> str:
    if _bool(row["destination_success"]): return "success"
    if _bool(row["crash_vehicle"]): return "crash_vehicle"
    if _bool(row["out_of_road"]): return "out_of_road"
    if _bool(row["timeout"]): return "timeout"
    return "other"


def _expert_records(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    records = []
    for row in rows:
        records.append({
            "controller": "Pretrained PPO expert", "density": float(row["density"]), "seed": int(row["seed"]),
            "destination_success": _bool(row["destination_success"]),
            "collision_free_success": _bool(row["collision_free_success"]), "any_collision": _bool(row["any_collision"]),
            "out_of_road": _bool(row["out_of_road"]), "timeout": _bool(row["timeout"]),
            "stalled": _bool(row["stalled"]), "route_completion": float(row["route_completion"]),
            "steps": int(row["steps"]), "successful_duration_s": _float(row["duration_s"]) if _bool(row["collision_free_success"]) else None,
            "outcome": _expert_outcome(row), "source_artifact": "sources/pretrained_expert_validation.csv",
        })
    return records


def _summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    controllers = ("IDM", "Pretrained PPO expert")
    for controller in controllers:
        for density in sorted(DENSITY_NAMES):
            group = [row for row in records if row["controller"] == controller and row["density"] == density]
            successful = [row["successful_duration_s"] for row in group if row["successful_duration_s"] is not None]
            output.append({
                "controller": controller, "density": density, "episodes": len(group),
                "collision_free_destination_success_count": sum(row["collision_free_success"] for row in group),
                "collision_free_destination_success_rate": sum(row["collision_free_success"] for row in group) / len(group),
                "collision_rate": sum(row["any_collision"] for row in group) / len(group),
                "road_departure_rate": sum(row["out_of_road"] for row in group) / len(group),
                "timeout_rate": sum(row["timeout"] for row in group) / len(group),
                "stall_rate": sum(row["stalled"] for row in group) / len(group),
                "mean_route_completion": sum(row["route_completion"] for row in group) / len(group),
                "mean_successful_episode_duration_s": (sum(successful) / len(successful)) if successful else None,
            })
    return output


def _selection(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for density, seed in SELECTIONS:
        for controller in ("IDM", "Pretrained PPO expert"):
            record = next(row for row in records if row["controller"] == controller and row["density"] == density and row["seed"] == seed)
            slug = "idm" if controller == "IDM" else "pretrained_expert"
            output.append({
                "controller": controller, "controller_slug": slug, "density": density, "seed": seed,
                "expected_outcome": record["outcome"], "expected_destination_success": record["destination_success"],
                "expected_any_collision": record["any_collision"], "expected_out_of_road": record["out_of_road"],
                "expected_timeout": record["timeout"], "expected_steps": record["steps"],
                "expected_route_completion": record["route_completion"],
                "relative_video_path": f"videos/{slug}/density_{density:.2f}_seed_{seed}.mp4",
            })
    return output


def _selection_key(row: dict[str, Any]) -> tuple[str, float, int]:
    return str(row["controller_slug"]), float(row["density"]), int(row["seed"])


def _markdown(summary: list[dict[str, Any]]) -> str:
    rows = []
    for item in summary:
        duration = item["mean_successful_episode_duration_s"]
        rendered_duration = "" if duration is None else f"{duration:.1f}"
        rows.append(
            f"| {item['controller']} | {item['density']:.2f} | "
            f"{item['collision_free_destination_success_count']}/{item['episodes']} | "
            f"{item['collision_rate']:.0%} | {item['road_departure_rate']:.0%} | {item['timeout_rate']:.0%} | "
            f"{item['mean_route_completion']:.1%} | "
            f"{rendered_duration} |"
        )
    return "\n".join([
        "# IDM and official pretrained PPO expert — validation results",
        "",
        "These are existing deterministic validation evaluations: seeds 800–899, four traffic densities, "
        "three procedural blocks, 0.1-second controls, and a 1,000-step horizon. No policy was retrained.",
        "",
        "| Controller | Density | Collision-free destination success | Collision rate | Road departure | Timeout | Mean route completion | Successful duration (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "IDM is MetaDrive's built-in rule-based lane-following/IDM controller. The official expert is MetaDrive's "
        "bundled frozen PPO policy; it consumes MetaDrive's 275-dimensional ego/LiDAR interface and constructs "
        "its own corrected observation. It is not one of this project's independently trained PPO policies.",
        "",
        "Source data and per-episode records: [evaluation_episodes.csv](evaluation_episodes.csv), "
        "[IDM source](sources/idm_validation.csv), and [official-expert source](sources/pretrained_expert_validation.csv).",
    ]) + "\n"


def _model_card(manifest: dict[str, Any]) -> str:
    artifact = manifest["identity"]["controller_artifact"]
    return "\n".join([
        "# Official pretrained MetaDrive PPO expert — model card",
        "",
        "This is MetaDrive's released frozen NumPy PPO expert, used only as an external evaluation reference. "
        "It is not initialized from, trained by, or interchangeable with this project's SB3 PPO policies.",
        "",
        f"- Callable: `{artifact['callable']}`",
        f"- Weights SHA-256: `{artifact['weights_sha256']}`",
        f"- Source SHA-256: `{artifact['source_sha256']}`",
        f"- Evaluation action mode: deterministic = `{manifest['identity']['deterministic']}`",
        "- Observation handling: the official callable receives the live ego vehicle and builds its own 275-element "
        "ego/LiDAR observation, including its historical index-10/index-15 handling exactly once.",
        "",
        "The copied [evaluation manifest](sources/pretrained_expert_manifest.json) records the pinned source and "
        "weights paths. Weights are not duplicated in this repository.",
        "",
    ])


def _presentation_guide() -> str:
    return "\n".join([
        "# Baseline presentation guide",
        "",
        "## What is being compared",
        "",
        "- **IDM:** MetaDrive's built-in rule-based lane-following/IDM controller.",
        "- **Official pretrained PPO expert:** MetaDrive's frozen released expert, an external reference rather than "
        "one of the project's newly trained SB3 policies.",
        "",
        "Both published sheets use 100 validation seeds (800–899) at each density 0.00, 0.05, 0.10, and 0.20, "
        "with three procedural road blocks, 0.1 s controls, and a 1,000-step horizon. The sheets are copies of "
        "existing 400-episode artifacts, not measurements from video generation.",
        "",
        "## How to present the videos",
        "",
        "The presentation panel contains 40 videos: seeds 800–804, all four densities, and both controllers. Each MP4 "
        "is a fresh deterministic replay of a preselected recorded validation case. It preserves the original "
        "controller and scenario configuration while adding only an offscreen RGB camera and optional top-down inset. "
        "The replay index compares outcome, steps, and route completion to the source record. `exact_match` confirms "
        "those fields matched; any other status is explicitly a separate execution and does not change the result sheet.",
        "",
        "The renderer captures every 0.1-second environment decision and encodes at 10 FPS. Videos are H.264/yuv420p, "
        "640×360, with the ego view as the primary image.",
        "",
        "## GPU rendering and verification",
        "",
        "Run these commands from the isolated presentation worktree on the GPU host. They deliberately do not use "
        "Xvfb; the renderer requests Panda3D `p3headlessgl` with an offscreen EGL window before importing MetaDrive.",
        "",
        "```bash",
        "source /home/stavan/miniconda3/etc/profile.d/conda.sh",
        "conda activate project9-ppo-cu121",
        "cd /home/stavan/s5/MD/rl-final-project-presentation",
        "export CUDA_VISIBLE_DEVICES=0",
        "export SDL_VIDEODRIVER=dummy",
        "nvidia-smi --query-gpu=name,driver_version --format=csv,noheader",
        "python scripts/build_baseline_presentation.py",
        "python scripts/render_baseline_videos.py --preflight",
        "python scripts/render_baseline_videos.py",
        "python scripts/render_baseline_videos.py --verify-only",
        "find presentation_assets/baselines/videos -type f -name '*.mp4' -print",
        "ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames -of default=nw=1 presentation_assets/baselines/videos/idm/density_0.00_seed_800.mp4",
        "```",
        "",
        "The preflight and each replay reject anything other than NVIDIA offscreen EGL/headless rendering. Do not publish "
        "unless `render_preflight.json` says `passed`, `--verify-only` reports 40 videos, and `videos/index.csv` "
        "has been reviewed for replay mismatches.",
        "",
        "The renderer is resumable: it decodes and reuses a previously indexed MP4, renders only missing cases, and "
        "atomically updates `videos/index.csv` after each validated replay. Rerun the same render command after an "
        "interruption; do not delete the eight already verified videos.",
        "",
        "## Files",
        "",
        "- [Results table](EVALUATION_RESULTS.md)",
        "- [Per-episode data](evaluation_episodes.csv)",
        "- [Video verification index](videos/index.csv)",
        "- [Official expert model card](OFFICIAL_PRETRAINED_EXPERT_MODEL_CARD.md)",
        "",
    ])


def build() -> Path:
    idm_source = _artifact_source(IDM_SOURCE, "idm_validation.csv")
    expert_source = _artifact_source(EXPERT_SOURCE, "pretrained_expert_validation.csv")
    expert_summary = _artifact_source(EXPERT_SUMMARY, "pretrained_expert_summary.json")
    expert_manifest = _artifact_source(EXPERT_MANIFEST, "pretrained_expert_manifest.json")
    if not all(path.is_file() for path in (idm_source, expert_source, expert_summary, expert_manifest)):
        raise FileNotFoundError("Required immutable baseline artifacts are unavailable")
    sources = ASSETS / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    for source, name in (
        (idm_source, "idm_validation.csv"), (expert_source, "pretrained_expert_validation.csv"),
        (expert_summary, "pretrained_expert_summary.json"), (expert_manifest, "pretrained_expert_manifest.json"),
    ):
        destination = sources / name
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
    idm = _idm_records(list(csv.DictReader(idm_source.open(encoding="utf-8"))))
    expert = _expert_records(list(csv.DictReader(expert_source.open(encoding="utf-8"))))
    records = idm + expert
    summary = _summary(records)
    _write_csv(ASSETS / "evaluation_episodes.csv", records)
    _write_csv(ASSETS / "evaluation_summary.csv", summary)
    _write_csv(ASSETS / "video_selection.csv", _selection(records))
    (ASSETS / "EVALUATION_RESULTS.md").write_text(_markdown(summary), encoding="utf-8")
    manifest_payload = json.loads(expert_manifest.read_text(encoding="utf-8"))
    (ASSETS / "OFFICIAL_PRETRAINED_EXPERT_MODEL_CARD.md").write_text(_model_card(manifest_payload), encoding="utf-8")
    (ASSETS / "PRESENTATION_GUIDE.md").write_text(_presentation_guide(), encoding="utf-8")
    provenance = {
        "idm_source": str(idm_source), "idm_sha256": _sha256(idm_source),
        "expert_source": str(expert_source), "expert_sha256": _sha256(expert_source),
        "expert_summary_sha256": _sha256(expert_summary), "expert_manifest_sha256": _sha256(expert_manifest),
        "selection": "fixed matched validation panel: seeds 800-804 x densities 0.00/0.05/0.10/0.20 x IDM/official expert",
        "selection_episode_count": 40,
    }
    (ASSETS / "source_provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_readme()
    return ASSETS


def _write_readme() -> None:
    selection_path = ASSETS / "video_selection.csv"
    video_index = ASSETS / "videos" / "index.csv"
    selections = list(csv.DictReader(selection_path.open(encoding="utf-8"))) if selection_path.is_file() else []
    indexed: dict[tuple[str, float, int], dict[str, str]] = {}
    if video_index.is_file():
        rows = list(csv.DictReader(video_index.open(encoding="utf-8")))
        indexed = {_selection_key(row): row for row in rows}

    tables: list[str] = []
    for slug, label in (("idm", "IDM"), ("pretrained_expert", "Official pretrained PPO expert")):
        tables.extend([f"### {label}", "", "| Density | Seed | Source outcome | Replay | Verification |", "|---:|---:|---|---|---|"])
        for row in [item for item in selections if item["controller_slug"] == slug]:
            replay = indexed.get(_selection_key(row))
            status = f"`{replay['result_match_status']}`" if replay else "not yet rendered"
            tables.append(
                f"| {float(row['density']):.2f} | {row['seed']} | `{row['expected_outcome']}` | "
                f"[MP4]({row['relative_video_path']}) | {status} |"
            )
        tables.append("")
    verified = sum(1 for row in selections if _selection_key(row) in indexed)
    (ASSETS / "README.md").write_text("\n".join([
        "# Presentation baseline assets", "",
        "- [Evaluation sheet](EVALUATION_RESULTS.md)",
        "- [Per-density summary](evaluation_summary.csv)",
        "- [Verified per-episode records](evaluation_episodes.csv)",
        "- [Official expert model card](OFFICIAL_PRETRAINED_EXPERT_MODEL_CARD.md)",
        "- [Presentation guide](PRESENTATION_GUIDE.md)",
        "- [Source provenance](source_provenance.json)",
        "- [Video index](videos/index.csv)", "",
        "## Matched validation video panel", "",
        f"The panel contains 40 planned videos: seeds 800–804 × densities 0.00/0.05/0.10/0.20 × two controllers. "
        f"`{verified}/40` replay records are currently present in [videos/index.csv](videos/index.csv).", "",
        *tables,
        "Videos are fresh visual replays of preselected validation episodes. `exact_match` means their observed "
        "outcome, steps, and route completion matched the recorded evaluation; `illustrative_replay_mismatch` "
        "does not alter the published quantitative result.", "",
    ]), encoding="utf-8")


if __name__ == "__main__":
    print(build())
