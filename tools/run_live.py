"""Replay the recorded drive at camera speed and measure the live pipeline.

Three versions: every frame in order, newest frame without overlap, and newest
frame with overlapping model and map threads. Plug the laptop in and close
other programs first.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from costmap.live import run_live  # noqa: E402
from costmap.mapping import Grid  # noqa: E402
from costmap.models import MODELS  # noqa: E402
from costmap.pipeline import Camera, Pipeline  # noqa: E402

VERSIONS = {
    "in order": dict(newest_only=False, overlap=False),
    "newest, one worker": dict(newest_only=True, overlap=False),
    "newest, overlapping": dict(newest_only=True, overlap=True),
}


def load_drive(folder, poses, count):
    """Read everything first, so disk speed is not part of the timing."""
    frames = []
    with open(poses) as file:
        for row in list(csv.DictReader(file))[:count]:
            image = next(folder.glob(f"camera/*_{row['frame_id']}.png"))
            lidar = next(folder.glob(f"lidar/*_{row['frame_id']}.npz"))
            frames.append(SimpleNamespace(
                image=np.asarray(Image.open(image).convert("RGB")),
                points=np.load(lidar)["pcloud_points"],
                pose=(float(row["x"]), float(row["y"]), float(row["yaw"])),
                timestamp=float(row["timestamp"])))
    return frames


def summary(report, deadline_ms):
    ages = np.array(report.ages) * 1000
    span = report.finished[-1] - report.finished[0]
    return {
        "updates_per_second": (len(ages) - 1) / span,
        "age_median_ms": float(np.median(ages)),
        "age_p95_ms": float(np.percentile(ages, 95)),
        "missed_deadline_percent": float((ages > deadline_ms).mean() * 100),
        "dropped_percent": report.dropped / report.arrived * 100,
        "replay_late_p95_ms": float(np.percentile(report.late_arrivals, 95) * 1000),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--checkpoint", type=Path, help="leave out to time untrained weights")
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--versions", nargs="+", choices=VERSIONS, default=list(VERSIONS))
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--deadline-ms", type=float, default=100)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    camera = Camera.from_a2d2(json.loads(args.calibration.read_text())["cameras"]["front_center"])
    model = MODELS[args.model]()
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["weights"])
    frames = load_drive(args.drive, args.poses, args.frames)
    grid = Grid(-50, 150, -100, 100)
    warm = Pipeline(model, camera, grid)
    for frame in frames[:10]:
        warm.process(frame.image, frame.points, frame.pose, frame.timestamp)

    results = []
    print(f"{args.model}, {args.threads} model threads, {len(frames)} frames, load {os.getloadavg()[0]:.2f}"
          + ("" if args.checkpoint else ", UNTRAINED: speed only"))
    for round_number in range(args.rounds):
        # Reverse every other round, so a laptop that heats up is fair to all versions.
        for name in args.versions[::-1 if round_number % 2 else 1]:
            options = VERSIONS[name]
            row = summary(run_live(Pipeline(model, camera, grid), frames, **options), args.deadline_ms)
            results.append({"round": round_number, "version": name, **row})
            print(f"{name:20s}", "  ".join(f"{k} {v:.1f}" for k, v in row.items()), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"settings": {k: str(v) for k, v in vars(args).items()},
                                        "results": results}, indent=1))


if __name__ == "__main__":
    main()
