"""Create synchronized MP4s from verified camera pairs, or replay missing pairs on a compute node."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ROOT / "videos"
DENSITIES = ("0.00", "0.05", "0.10", "0.20")


def frame_times(path, steps, size):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS) - 10) > 0.001:
            raise ValueError(f"Missing or unexpected frame rate in {path}")
        if int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != steps:
            raise ValueError(f"Frame count differs from {steps} in {path}")
        width, height = (int(capture.get(prop)) for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if (width, height) != size:
            raise ValueError(f"Unexpected frame size {width}x{height} in {path}")
        # Sequential decoding also detects incomplete streams and unequal presentation times.
        times = []
        while capture.grab():
            times.append(capture.get(cv2.CAP_PROP_POS_MSEC))
        if len(times) != steps or any(abs(t - i * 100) > 1 for i, t in enumerate(times)):
            raise ValueError(f"Invalid presentation timestamps in {path}")
    finally:
        capture.release()


def make_video(seed, density, replay):
    name = f"mppi_s{seed}"
    dest = VIDEOS / "validation" / f"d{density}" / f"{name}.mp4"
    record = ROOT / "results/val/end/records" / f"d{density}" / f"s{seed}.json"
    steps = json.loads(record.read_text())["steps"]
    if dest.exists():
        frame_times(dest, steps, (960, 320))
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        directory = VIDEOS / "views" / f"d{density}"
        filenames = [f"{name}_d{density}_{view}.mp4" for view in ("ego", "bird")]
        if not all((directory / file).exists() for file in filenames):
            if not replay:
                return False
            directory = Path(work)
            subprocess.run([sys.executable, str(ROOT / "scripts/render_validation_video.py"),
                            str(seed), density, str(directory)], check=True)
        left, right = [directory / file for file in filenames]
        for path in (left, right):
            frame_times(path, steps, (480, 320))
        temp = Path(work) / "combined.mp4"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error",
                        "-threads", "1", "-i", str(left), "-threads", "1", "-i", str(right),
                        "-filter_complex_threads", "1", "-filter_complex", "hstack=inputs=2",
                        "-an", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast",
                        "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp)], check=True)
        frame_times(temp, steps, (960, 320))
        temp.replace(dest)
    return True


def write_index():
    lines = ["# MPPI validation videos", "",
             "Each MP4 shows the forward-facing ego camera on the left and the bird’s-eye view on the right. "
             "Both panels show the same simulation step at 10 frames per second.", "",
             "| Seed | " + " | ".join(DENSITIES) + " |", "| --- | --- | --- | --- | --- |"]
    count = 0
    index = []
    for seed in range(800, 900):
        cells = []
        for density in DENSITIES:
            path = Path("validation") / f"d{density}" / f"mppi_s{seed}.mp4"
            if (VIDEOS / path).is_file():
                cells.append(f"[Play]({path.as_posix()})")
                count += 1
                record = ROOT / "results/val/end/records" / f"d{density}" / f"s{seed}.json"
                episode = json.loads(record.read_text())
                labels = (("vehicle_collision", "crash_vehicle"), ("crash", "crash_other"),
                          ("road_departure", "out_of_road"), ("goal", "success"), ("timeout", "timeout"))
                outcome = next(label for key, label in labels if episode[key])
                labels_by_density = dict(zip(DENSITIES, ("zero", "low", "medium", "high")))
                index.append((seed, labels_by_density[density], outcome, episode["steps"], outcome,
                              episode["steps"], True, path.relative_to("validation").as_posix(),
                              round((VIDEOS / path).stat().st_size / 1e6, 2)))
            else:
                cells.append("—")
        if any(cell != "—" for cell in cells):
            lines.append(f"| {seed} | " + " | ".join(cells) + " |")
    lines[4:4] = [f"This folder contains synchronized recordings for **{count} of 400** validation episodes. "
                  "Choose a seed and traffic density below. A dash marks a pending recording.", ""]
    lines += ["", "[Video index CSV](validation/index.csv) · [HPC recording instructions](../scripts/README.md) · [Individual source views](views/)"]
    with (VIDEOS / "validation/index.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("seed", "density", "outcome", "steps", "published_outcome", "published_steps", "matches", "file", "mb"))
        writer.writerows(index)
    (VIDEOS / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=range(800, 900), metavar="800..899")
    parser.add_argument("--density", choices=DENSITIES)
    parser.add_argument("--replay-missing", action="store_true",
                        help="Run the verified MetaDrive replay for unavailable source views.")
    parser.add_argument("--index-only", action="store_true")
    args = parser.parse_args()
    if not args.index_only:
        seeds = [args.seed] if args.seed is not None else range(800, 900)
        for seed in seeds:
            for density in ([args.density] if args.density else DENSITIES):
                if make_video(seed, density, args.replay_missing):
                    print(f"Verified {seed} at density {density}", flush=True)
    write_index()
