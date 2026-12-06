"""Render synchronized MPPI validation videos from the published controls."""
import argparse
from contextlib import ExitStack
import json
import logging
from pathlib import Path
import tempfile
from unittest.mock import patch

import cv2
import imageio_ffmpeg
import numpy as np
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.constants import TerrainProperty
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.obs.state_obs import LidarStateObservation
from panda3d.core import loadPrcFileData

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "drive_compare"))
from shared_benchmark import make_env_config, scenario_signature

SIZE = (480, 320)


def render(seed, density, output):
    # Every recording uses the installed assets directly. A shared disk cache can
    # block Panda's synchronous model loader after an interrupted rendering job.
    loadPrcFileData("validation replay", "model-cache-dir\nmodel-cache-models false\nmodel-cache-textures false")
    record = ROOT / "results" / "val" / "end" / "records" / f"d{density:.2f}" / f"s{seed}.json"
    meta = json.loads(record.read_text())
    config = make_env_config(seed, density)
    config.update(start_seed=800, num_scenarios=100, log_level=logging.ERROR,
                  image_observation=True, agent_observation=LidarStateObservation,
                  sensors={"rgb_camera": (RGBCamera, *SIZE)}, show_interface=False)
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        # This value only rasterizes the visual terrain mask. Keeping the native
        # 2,048 m map extent preserves the road geometry and simulation bounds.
        stack.enter_context(patch.object(TerrainProperty, "get_semantic_map_pixel_per_meter", return_value=6))
        env = MetaDriveEnv(config)
        stack.callback(env.close)
        temp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=output)))
        # NPZ members are decompressed on every lookup. Load each replay field once.
        fields = ("steering", "throttle_brake", "x", "y", "speed_m_s", "yaw", "route_completion",
                  "crash", "crash_vehicle", "out_of_road")
        with np.load(record.with_suffix(".npz")) as archive:
            trace = {name: archive[name] for name in fields}
        env.reset(seed=seed)
        print(f"Reset seed {seed} at density {density:.2f}", flush=True)
        if scenario_signature(env) != meta["scenario"]:
            raise ValueError(f"Reset mismatch for {record}")
        camera = env.engine.get_sensor("rgb_camera")
        camera.track(env.agent.origin, (0, 0.8, 1.55), (0, -5, 0))
        camera.get_lens().setFov(85, 62)
        actions = np.column_stack((trace["steering"], trace["throttle_brake"]))
        names = ["ego", "bird"]
        files = [f"mppi_s{seed}_d{density:.2f}_{view}.mp4" for view in names]
        with ExitStack() as streams:
            encoders = []
            for file in files:
                encoder = imageio_ffmpeg.write_frames(str(temp / file), SIZE, fps=10, codec="libx264",
                    pix_fmt_in="rgb24", pix_fmt_out="yuv420p", output_params=["-crf", "27", "-threads", "1", "-movflags", "+faststart"])
                encoder.send(None)
                streams.callback(encoder.close)
                encoders.append(encoder)
            for idx, action in enumerate(actions):
                if idx and idx % 200 == 0:
                    print(f"Verified {idx}/{len(actions)} steps", flush=True)
                _, _, term, trunc, info = env.step(action)
                actual = [*env.agent.position, env.agent.speed, env.agent.heading_theta, info["route_completion"]]
                expected = [trace[k][idx] for k in ("x", "y", "speed_m_s", "yaw", "route_completion")]
                if not np.allclose(actual, expected, rtol=0, atol=1e-4):
                    raise ValueError(f"Trajectory mismatch at step {idx + 1}: {actual} vs {expected}")
                for key in ("crash", "crash_vehicle", "out_of_road"):
                    if bool(info[key]) != bool(trace[key][idx]):
                        raise ValueError(f"{key} mismatch at step {idx + 1}")
                if bool(term or trunc) != (idx + 1 == len(actions)):
                    raise ValueError(f"Termination mismatch at step {idx + 1}")
                ego = np.ascontiguousarray(camera.perceive(False)[:, :, ::-1])
                bird = env.render(mode="topdown", window=False, film_size=(1800, 1800),
                                  screen_size=SIZE, scaling=5, num_stack=1)
                for label, frame, writer in zip(names, (ego, bird), encoders):
                    if frame[::8, ::8].std() < 1:
                        raise ValueError(f"Blank frame in {label} on step {idx + 1}")
                    cv2.rectangle(frame, (0, 0), (SIZE[0], 24), (23, 28, 36), -1)
                    title = f"MPPI   {label.upper()}   seed {seed}   density {density:.2f}   {(idx+1)/10:.1f} s"
                    cv2.putText(frame, title, (7, 17), cv2.FONT_HERSHEY_SIMPLEX, .47, (255,255,255), 1, cv2.LINE_AA)
                    writer.send(np.ascontiguousarray(frame))
        if bool(info["arrive_dest"]) != meta["goal"]:
            raise ValueError("Final outcome mismatch")
        for file in files:
            capture = cv2.VideoCapture(str(temp / file))
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            capture.release()
            if count != len(actions):
                raise ValueError(f"Encoded frame count {count}, expected {len(actions)}")
        for file in files:
            (temp / file).replace(output / file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(800,900), metavar="800..899")
    parser.add_argument("density", type=float, choices=(0, .05, .1, .2))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.seed, args.density, args.output)
