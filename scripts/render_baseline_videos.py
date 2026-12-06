"""Render 40 verified IDM/official-expert validation replays as H.264 MP4.

The IDM path reproduces Fatemeh's published validation environment settings
with MetaDrive's built-in IDMPolicy. The expert path uses MetaDrive's official
NumPy expert directly with deterministic=True. Each replay creates and closes
a fresh environment.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

# These Panda3D PRC settings must be applied before importing MetaDrive.  They
# select the GPU EGL path that was validated on the Lambda renderer host; do
# not replace this with Xvfb or an on-screen display.
from panda3d.core import loadPrcFileData

loadPrcFileData("", "load-display p3headlessgl")
loadPrcFileData("", "window-type offscreen")
loadPrcFileData("", "audio-library-name null")

# This file is intentionally runnable directly from the repository root.  In
# that case Python places ``scripts/`` rather than the project root on
# sys.path, so make the local comparison package explicit without requiring an
# editable installation.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:  # supports both ``python scripts/...py`` and ``import scripts...``
    from scripts.build_baseline_presentation import ASSETS, build, _write_readme
except ModuleNotFoundError:  # direct execution puts scripts/ first on sys.path
    from build_baseline_presentation import ASSETS, build, _write_readme
from metadrive.envs import MetaDriveEnv
from metadrive.policy.idm_policy import IDMPolicy
from metadrive.component.sensors.rgb_camera import RGBCamera


FPS = 10
DT = 0.1
FORWARD_SIZE = (640, 360)
TOPDOWN_SIZE = 180
FRAME_SIZE = FORWARD_SIZE
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
SMALL_FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)


def _open_encoder(destination: Path):
    command = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{FRAME_SIZE[0]}x{FRAME_SIZE[1]}", "-r", str(FPS), "-i", "-", "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def _verify_mp4(path: Path, *, expected_frames: int | None = None) -> dict[str, Any]:
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,pix_fmt,width,height,nb_frames,r_frame_rate,avg_frame_rate,duration", "-of", "json", str(path),
    ], capture_output=True, text=True, check=True)
    stream = json.loads(probe.stdout)["streams"][0]
    decode = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"], capture_output=True)
    frames = int(stream.get("nb_frames", "0"))
    duration = float(stream.get("duration", "nan"))
    if (decode.returncode or stream["codec_name"] != "h264" or stream["pix_fmt"] != "yuv420p" or
            int(stream["width"]) != FORWARD_SIZE[0] or int(stream["height"]) != FORWARD_SIZE[1] or
            stream.get("avg_frame_rate") != f"{FPS}/1" or abs(duration - frames / FPS) > 0.05 or
            (expected_frames is not None and frames != expected_frames)):
        raise RuntimeError(f"Invalid presentation MP4: {path}")
    size = path.stat().st_size
    if size >= 95 * 1024 * 1024:
        raise RuntimeError(f"Video exceeds the GitHub-safe 95 MB limit: {path}")
    return {"bytes": size, "frames": frames, "duration": duration, **stream}


def _camera_config() -> dict[str, Any]:
    # A real RGBCamera keeps the engine in MetaDrive's offscreen render mode.
    # It is attached only while frames are captured; controller inputs remain
    # unchanged (IDM reads simulator state; the official expert builds its own
    # official lidar/state observation).
    return {
        "use_render": False,
        "show_interface": False,
        "image_observation": True,
        "norm_pixel": False,
        "stack_size": 1,
        "sensors": {"rgb_camera": (RGBCamera, *FORWARD_SIZE)},
        "vehicle_config": {"image_source": "rgb_camera"},
        "multi_thread_render": False,
        "window_size": FORWARD_SIZE,
    }


def _expert_config(density: float) -> dict[str, Any]:
    camera = _camera_config()
    vehicle_config = {
        "lidar": {"num_lasers": 240, "distance": 50, "num_others": 4, "gaussian_noise": 0.0, "dropout_prob": 0.0},
        "side_detector": {"num_lasers": 0, "distance": 50, "gaussian_noise": 0.0, "dropout_prob": 0.0},
        "lane_line_detector": {"num_lasers": 0, "distance": 20, "gaussian_noise": 0.0, "dropout_prob": 0.0},
    }
    vehicle_config.update(camera.pop("vehicle_config"))
    return {
        "map": 3, "map_config": {"lane_num": 3, "lane_width": 3.5}, "random_lane_width": False,
        "random_lane_num": False, "random_agent_model": False, "traffic_density": density, "traffic_mode": "trigger",
        "random_traffic": False, "accident_prob": 0.0, "physics_world_step_size": 0.02, "decision_repeat": 5,
        "discrete_action": False, "manual_control": False, "horizon": 1000, "truncate_as_terminate": False,
        "crash_vehicle_done": True, "crash_object_done": True, "crash_human_done": True, "out_of_road_done": True,
        "on_continuous_line_done": True, "start_seed": 800, "num_scenarios": 100, "use_render": False,
        "log_level": logging.WARNING, "vehicle_config": vehicle_config,
        **camera,
    }


def _idm_config(density: float) -> dict[str, Any]:
    """The published IDM validation configuration plus output-only camera keys.

    This mirrors ``drive_compare.env.env_config(density, "val", "end")``:
    three procedural blocks, deterministic traffic, validation seeds 800–899,
    standard collision-ending rules, and a 1,000-step horizon.
    """
    return {
        "map": 3,
        "accident_prob": 0.0,
        "traffic_density": density,
        "random_traffic": False,
        "start_seed": 800,
        "num_scenarios": 100,
        "horizon": 1000,
        "physics_world_step_size": 0.02,
        "decision_repeat": 5,
        "log_level": logging.WARNING,
        **_camera_config(),
    }


def _outcome(info: dict[str, Any]) -> tuple[str, dict[str, bool]]:
    values = {
        "destination_success": bool(info.get("arrive_dest") or info.get("success")),
        "any_collision": bool(info.get("crash") or info.get("crash_vehicle") or info.get("crash_object") or info.get("crash_human")),
        "out_of_road": bool(info.get("out_of_road")),
        "timeout": bool(info.get("max_step") or info.get("max_step_per_agent")),
    }
    if values["destination_success"]: return "success", values
    if values["any_collision"]: return "crash_vehicle", values
    if values["out_of_road"]: return "out_of_road", values
    if values["timeout"]: return "timeout", values
    return "other", values


def _graphics_info(raw_env) -> dict[str, str]:
    """Return enough EGL/GPU identity to reject a silent software fallback."""
    gsg = raw_env.engine.win.getGsg()
    pipe = raw_env.engine.pipe
    return {
        "render_mode": str(raw_env.engine.mode),
        "graphics_pipe": str(pipe.getType().getName()),
        "renderer": str(gsg.getDriverRenderer()),
        "vendor": str(gsg.getDriverVendor()),
        "driver_version": str(gsg.getDriverVersion()),
    }


def _require_nvidia_egl(raw_env) -> dict[str, str]:
    info = _graphics_info(raw_env)
    text = " ".join(info.values()).lower()
    pipe = info["graphics_pipe"].lower()
    if info["render_mode"] != "offscreen" or "nvidia" not in text or not ("headless" in pipe or "egl" in pipe):
        raise RuntimeError(
            "GPU EGL renderer was not selected. Expected MetaDrive offscreen mode with p3headlessgl and NVIDIA; "
            f"observed {info!r}"
        )
    return info


@dataclass
class CaptureStats:
    include_topdown: bool = True
    topdown_status: str = "enabled"
    frames: int = 0
    min_pixel_std: float = float("inf")
    motion_frames: int = 0
    _previous: np.ndarray | None = None


def _ego_rgb_frame(raw_env) -> np.ndarray:
    # ``perceive`` temporarily mounts the camera to the ego origin with
    # MetaDrive's standard forward sensor pose and restores it afterwards.
    bgr = raw_env.engine.get_sensor("rgb_camera").perceive(
        to_float=False, new_parent_node=raw_env.agent.origin
    )
    return np.asarray(bgr[..., ::-1], dtype=np.uint8)


def _frame(raw_env, capture: CaptureStats, *, controller: str, seed: int, density: float,
           step: int, speed_km_h: float, final: str | None) -> np.ndarray:
    forward = _ego_rgb_frame(raw_env)
    forward = np.asarray(Image.fromarray(forward).resize(FORWARD_SIZE, Image.Resampling.LANCZOS))
    canvas = Image.fromarray(forward).convert("RGB")
    if capture.include_topdown:
        try:
            topdown = raw_env.render(
                mode="topdown", window=False, screen_size=(TOPDOWN_SIZE, TOPDOWN_SIZE),
                film_size=(2400, 2400), draw_target_vehicle_trajectory=True,
            )
            topdown = np.asarray(Image.fromarray(topdown).resize((TOPDOWN_SIZE, TOPDOWN_SIZE), Image.Resampling.LANCZOS))
            canvas.paste(Image.fromarray(topdown), (FORWARD_SIZE[0] - TOPDOWN_SIZE - 8, 42))
        except Exception as exc:  # Keep the validated ego recording if the optional inset is unavailable.
            capture.include_topdown = False
            capture.topdown_status = f"unavailable: {type(exc).__name__}: {exc}"
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rectangle((0, 0, FORWARD_SIZE[0], 58), fill=(0, 0, 0, 185))
    draw.text((12, 8), f"{controller}  |  validation seed {seed}  |  density {density:.2f}", font=FONT, fill="white")
    draw.text((12, 33), f"t = {(step + 1) * DT:5.1f} s   speed = {speed_km_h:4.1f} km/h", font=SMALL_FONT, fill="white")
    if capture.include_topdown:
        draw.rectangle((FORWARD_SIZE[0] - TOPDOWN_SIZE - 8, 42, FORWARD_SIZE[0] - 8, 66), fill=(0, 0, 0, 185))
        draw.text((FORWARD_SIZE[0] - TOPDOWN_SIZE, 46), "Top-down map", font=SMALL_FONT, fill="white")
    if final:
        draw.rectangle((0, FORWARD_SIZE[1] - 48, FORWARD_SIZE[0], FORWARD_SIZE[1]), fill=(130, 0, 0, 205))
        draw.text((12, FORWARD_SIZE[1] - 38), f"Final outcome: {final}", font=FONT, fill="white")
    frame = np.asarray(canvas)
    capture.frames += 1
    capture.min_pixel_std = min(capture.min_pixel_std, float(frame.std()))
    if capture._previous is not None and float(np.mean(np.abs(frame.astype(np.int16) - capture._previous.astype(np.int16)))) > 0.5:
        capture.motion_frames += 1
    capture._previous = frame
    return frame


def _render_idm(row: Mapping[str, str], destination: Path, *, include_topdown: bool) -> dict[str, Any]:
    density, seed = float(row["density"]), int(row["seed"])
    raw = MetaDriveEnv(_idm_config(density))
    encoder = _open_encoder(destination)
    capture = CaptureStats(include_topdown=include_topdown,
                           topdown_status="enabled" if include_topdown else "disabled_by_user")
    try:
        raw.reset(seed=seed)
        graphics = _require_nvidia_egl(raw)
        policy = IDMPolicy(raw.agent, random_seed=0)
        for step in range(1000):
            action = np.clip(np.asarray(policy.act(), dtype=np.float32), -1.0, 1.0)
            _, _, terminated, truncated, info = raw.step(action)
            final, fields = _outcome(info)
            encoder.stdin.write(_frame(raw, capture, controller="IDM", seed=seed, density=density, step=step,
                                       speed_km_h=float(raw.agent.speed_km_h),
                                       final=final if terminated or truncated else None).tobytes())
            if terminated or truncated:
                return {
                    "outcome": final, "steps": step + 1, "route_completion": float(info["route_completion"]),
                    "captured_frames": capture.frames, "capture_min_pixel_std": capture.min_pixel_std,
                    "capture_motion_frames": capture.motion_frames, "topdown_status": capture.topdown_status,
                    "graphics": graphics, **fields,
                }
    finally:
        if encoder.stdin:
            encoder.stdin.close()
        stderr = encoder.stderr.read() if encoder.stderr else b""
        return_code = encoder.wait()
        raw.close()
        if return_code:
            raise RuntimeError(f"FFmpeg failed while encoding {destination}: {stderr.decode(errors='replace')}")
    raise RuntimeError("IDM replay exceeded its 1,000-step horizon without termination")


def _render_expert(row: Mapping[str, str], destination: Path, *, include_topdown: bool) -> dict[str, Any]:
    from metadrive.envs import MetaDriveEnv
    from metadrive.examples.ppo_expert.numpy_expert import expert

    density, seed = float(row["density"]), int(row["seed"])
    raw = MetaDriveEnv(_expert_config(density))
    encoder = _open_encoder(destination)
    capture = CaptureStats(include_topdown=include_topdown,
                           topdown_status="enabled" if include_topdown else "disabled_by_user")
    try:
        _, _ = raw.reset(seed=seed)
        graphics = _require_nvidia_egl(raw)
        for step in range(1000):
            action = np.asarray(expert(raw.agent, deterministic=True), dtype=np.float32)
            _, _, terminated, truncated, info = raw.step(action)
            final, fields = _outcome(info)
            encoder.stdin.write(_frame(raw, capture, controller="Official pretrained PPO expert", seed=seed, density=density,
                                       step=step, speed_km_h=float(raw.agent.speed_km_h),
                                       final=final if terminated or truncated else None).tobytes())
            if terminated or truncated:
                return {
                    "outcome": final, "steps": step + 1, "route_completion": float(info["route_completion"]),
                    "captured_frames": capture.frames, "capture_min_pixel_std": capture.min_pixel_std,
                    "capture_motion_frames": capture.motion_frames, "topdown_status": capture.topdown_status,
                    "graphics": graphics, **fields,
                }
    finally:
        if encoder.stdin:
            encoder.stdin.close()
        stderr = encoder.stderr.read() if encoder.stderr else b""
        return_code = encoder.wait()
        raw.close()
        if return_code:
            raise RuntimeError(f"FFmpeg failed while encoding {destination}: {stderr.decode(errors='replace')}")
    raise RuntimeError("Expert replay exceeded its 1,000-step horizon without termination")


def _match(row: Mapping[str, str], observed: Mapping[str, Any]) -> dict[str, Any]:
    checks = {
        "outcome": observed["outcome"] == row["expected_outcome"],
        "steps": int(observed["steps"]) == int(row["expected_steps"]),
        "route_completion": abs(float(observed["route_completion"]) - float(row["expected_route_completion"])) <= 1e-6,
        "destination_success": bool(observed["destination_success"]) == (row["expected_destination_success"] == "True"),
        "any_collision": bool(observed["any_collision"]) == (row["expected_any_collision"] == "True"),
        "out_of_road": bool(observed["out_of_road"]) == (row["expected_out_of_road"] == "True"),
        "timeout": bool(observed["timeout"]) == (row["expected_timeout"] == "True"),
    }
    return {"result_match_status": "exact_match" if all(checks.values()) else "illustrative_replay_mismatch",
            "match_checks": json.dumps(checks, sort_keys=True)}


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(dict(payload), stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _sidecar_path(destination: Path) -> Path:
    return destination.with_name(destination.stem + ".replay.json")


def _render_one(row: Mapping[str, str], *, include_topdown: bool) -> dict[str, Any]:
    destination = ASSETS / row["relative_video_path"]
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite presentation video: {destination}")
    # Keep the final ``.mp4`` suffix so FFmpeg can infer the container while
    # still ensuring an incomplete encoder output is never published as a
    # completed replay.
    temporary = destination.with_name(destination.stem + ".partial" + destination.suffix)
    if temporary.exists():
        raise FileExistsError(f"Refusing to overwrite incomplete presentation video: {temporary}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    observed = (_render_idm(row, temporary, include_topdown=include_topdown)
                if row["controller_slug"] == "idm"
                else _render_expert(row, temporary, include_topdown=include_topdown))
    if observed["captured_frames"] != observed["steps"]:
        raise AssertionError(f"Capture must have one frame per environment step: {observed!r}")
    if observed["capture_min_pixel_std"] <= 0.5 or observed["capture_motion_frames"] <= 0:
        raise AssertionError(f"Blank or static video capture evidence: {observed!r}")
    verification = _verify_mp4(temporary, expected_frames=int(observed["steps"]))
    result = {
        **dict(row),
        "observed_outcome": observed["outcome"],
        "observed_steps": observed["steps"],
        "observed_route_completion": observed["route_completion"],
        "capture_frames": observed["captured_frames"],
        "capture_min_pixel_std": observed["capture_min_pixel_std"],
        "capture_motion_frames": observed["capture_motion_frames"],
        "topdown_status": observed["topdown_status"],
        "graphics": json.dumps(observed["graphics"], sort_keys=True),
        **_match(row, observed),
        **{f"video_{key}": value for key, value in verification.items()},
    }
    _atomic_json(_sidecar_path(destination), result)
    os.replace(temporary, destination)
    return result


def _video_key(row: Mapping[str, Any]) -> tuple[str, float, int]:
    return str(row["controller_slug"]), float(row["density"]), int(row["seed"])


def _load_index(path: Path) -> dict[tuple[str, float, int], dict[str, str]]:
    if not path.is_file():
        return {}
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    records: dict[tuple[str, float, int], dict[str, str]] = {}
    for row in rows:
        key = _video_key(row)
        if key in records:
            raise ValueError(f"Duplicate video index record for {key}")
        records[key] = row
    return records


def _write_index(path: Path, selections: list[dict[str, str]], records: Mapping[tuple[str, float, int], Mapping[str, Any]]) -> None:
    ordered = [dict(records[_video_key(selection)]) for selection in selections if _video_key(selection) in records]
    if not ordered:
        return
    fields = list(ordered[0])
    for row in ordered[1:]:
        for field in row:
            if field not in fields:
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
            writer.writeheader(); writer.writerows(ordered)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _assert_existing_record(selection: Mapping[str, str], record: dict[str, str]) -> dict[str, str]:
    for field in (
        "controller", "controller_slug", "density", "seed", "expected_outcome", "expected_destination_success",
        "expected_any_collision", "expected_out_of_road", "expected_timeout", "expected_steps",
        "expected_route_completion", "relative_video_path",
    ):
        if str(record.get(field)) != str(selection[field]):
            raise AssertionError(f"Existing index record differs from selection for {field}: {record.get(field)!r} != {selection[field]!r}")
    if int(record["capture_frames"]) != int(record["observed_steps"]):
        raise AssertionError(f"Existing frame/step mismatch in {selection['relative_video_path']}")
    if float(record["capture_min_pixel_std"]) <= 0.5 or int(record["capture_motion_frames"]) <= 0:
        raise AssertionError(f"Existing blank/static capture evidence in {selection['relative_video_path']}")
    verification = _verify_mp4(ASSETS / selection["relative_video_path"], expected_frames=int(record["observed_steps"]))
    record.update({f"video_{key}": value for key, value in verification.items()})
    return record


def _write_render_environment(records: Mapping[tuple[str, float, int], Mapping[str, Any]]) -> None:
    graphics = [json.loads(str(row["graphics"])) for row in records.values()]
    (ASSETS / "render_environment.json").write_text(json.dumps({
        "panda_prc": ["load-display p3headlessgl", "window-type offscreen", "audio-library-name null"],
        "capture_contract": {"environment_step_s": DT, "capture_every_environment_step": True, "fps": FPS},
        "videos_recorded": len(records), "graphics": graphics,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def render_all(*, include_topdown: bool = True) -> Path:
    build()
    selection_path = ASSETS / "video_selection.csv"
    selections = list(csv.DictReader(selection_path.open(encoding="utf-8")))
    index = ASSETS / "videos" / "index.csv"
    records = _load_index(index)
    intended = {_video_key(selection) for selection in selections}
    unexpected = set(records) - intended
    if unexpected:
        raise AssertionError(f"Video index contains records outside the requested panel: {sorted(unexpected)!r}")

    for selection in selections:
        key = _video_key(selection)
        destination = ASSETS / selection["relative_video_path"]
        temporary = destination.with_name(destination.stem + ".partial" + destination.suffix)
        sidecar = _sidecar_path(destination)
        if key in records:
            if not destination.is_file():
                raise FileNotFoundError(f"Index records a missing video: {destination}")
            records[key] = _assert_existing_record(selection, records[key])
            print(f"reused {selection['relative_video_path']}: {records[key]['result_match_status']}", flush=True)
        elif destination.is_file() and sidecar.is_file():
            recovered = json.loads(sidecar.read_text(encoding="utf-8"))
            records[key] = _assert_existing_record(selection, recovered)
            print(f"recovered {selection['relative_video_path']}: {records[key]['result_match_status']}", flush=True)
        elif temporary.is_file() and sidecar.is_file() and not destination.exists():
            # Both artifacts were validated before the final rename.  Finish
            # that atomic publication step and recover the durable record.
            os.replace(temporary, destination)
            recovered = json.loads(sidecar.read_text(encoding="utf-8"))
            records[key] = _assert_existing_record(selection, recovered)
            print(f"recovered {selection['relative_video_path']}: {records[key]['result_match_status']}", flush=True)
        elif destination.exists() or temporary.exists() or sidecar.exists():
            raise FileExistsError(f"Incomplete or unindexed replay artifacts require inspection: {destination}")
        else:
            records[key] = _render_one(selection, include_topdown=include_topdown)
            print(f"rendered {selection['relative_video_path']}: {records[key]['result_match_status']}", flush=True)
        # Persist each validated replay immediately so a later interruption
        # never discards completed work and is safe to resume.
        _write_index(index, selections, records)
        _write_render_environment(records)
        _write_readme()
    return index


def verify_outputs() -> dict[str, Any]:
    selections = list(csv.DictReader((ASSETS / "video_selection.csv").open(encoding="utf-8")))
    index_path = ASSETS / "videos" / "index.csv"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing replay index: {index_path}")
    records = _load_index(index_path)
    expected_keys = {_video_key(row) for row in selections}
    if len(records) != len(selections) or set(records) != expected_keys:
        raise AssertionError(f"Expected exactly {len(selections)} selected videos; got {len(records)} row(s)")
    mismatches = []
    for selection in selections:
        row = _assert_existing_record(selection, records[_video_key(selection)])
        if row["result_match_status"] != "exact_match":
            mismatches.append(row["relative_video_path"])
    return {"videos": len(records), "exact_matches": len(records) - len(mismatches), "mismatches": mismatches}


def preflight(*, include_topdown: bool = True) -> Path:
    """Validate EGL, RGBCamera, and the 10 FPS encoder without an episode run."""
    build()
    from metadrive.envs import MetaDriveEnv
    from metadrive.examples.ppo_expert.numpy_expert import expert

    raw = MetaDriveEnv(_expert_config(0.0))
    capture = CaptureStats(include_topdown=include_topdown,
                           topdown_status="enabled" if include_topdown else "disabled_by_user")
    temporary = ASSETS / ".egl_preflight.mp4"
    temporary.unlink(missing_ok=True)
    try:
        raw.reset(seed=800)
        graphics = _require_nvidia_egl(raw)
        action = np.asarray(expert(raw.agent, deterministic=True), dtype=np.float32)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise AssertionError(f"Official expert returned invalid action: {action!r}")
        _, _, terminated, truncated, info = raw.step(action)
        frame = _frame(raw, capture, controller="Official pretrained PPO expert", seed=800, density=0.0,
                       step=0, speed_km_h=float(raw.agent.speed_km_h), final=_outcome(info)[0] if terminated or truncated else None)
        encoder = _open_encoder(temporary)
        assert encoder.stdin is not None
        encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        stderr = encoder.stderr.read() if encoder.stderr else b""
        if encoder.wait() != 0:
            raise RuntimeError(f"FFmpeg preflight failed: {stderr.decode(errors='replace')}")
        video = _verify_mp4(temporary, expected_frames=1)
        output = ASSETS / "render_preflight.json"
        output.write_text(json.dumps({
            "status": "passed", "graphics": graphics, "expert_action": action.tolist(),
            "frame_shape": list(frame.shape), "frame_pixel_std": float(frame.std()), "video": video,
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return output
    finally:
        raw.close()
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="One EGL camera/encoder step; no episode replay.")
    mode.add_argument("--verify-only", action="store_true", help="Verify existing MP4s and replay index only.")
    parser.add_argument("--ego-only", action="store_true", help="Disable only the optional top-down inset.")
    args = parser.parse_args()
    if args.preflight:
        print(preflight(include_topdown=not args.ego_only))
    elif args.verify_only:
        print(json.dumps(verify_outputs(), indent=2, sort_keys=True))
    else:
        print(render_all(include_topdown=not args.ego_only))


if __name__ == "__main__":
    main()
