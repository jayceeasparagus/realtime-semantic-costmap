"""Record a demo video of the live replay.

The drive is replayed at camera speed first, and only then drawn, so drawing does
not slow the pipeline. Each video frame shows the map that was finished at that
moment, which means delays and dropped frames are real.

Output with A2D2 images is a changed copy of them (CC BY-ND 4.0): keep it private
unless you have checked that you may share it. --map-only leaves the images out.
--argoverse uses a recording from tools/get_argoverse.py instead. Its license (CC
BY-NC-SA 4.0) allows sharing the video non-commercially, with credit, under the
same license.
A .gif output shows every third frame at a smaller size, still at real speed.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from costmap.live import run_live  # noqa: E402
from costmap.mapping import LETHAL, Grid, MapSettings  # noqa: E402
from costmap.models import MODELS  # noqa: E402
from costmap.pipeline import Camera, Pipeline  # noqa: E402
from tools.run_live import load_drive  # noqa: E402

# Colors are RGB.
ROAD, SIDE, OBSTACLE, EMPTY = (60, 160, 90), (235, 160, 60), (205, 60, 60), (32, 34, 38)
CLASS_COLORS = np.array([ROAD, SIDE, OBSTACLE, (150, 80, 200), (90, 140, 200)], np.uint8)
COST_COLORS = np.full((256, 3), EMPTY, np.uint8)
COST_COLORS[0], COST_COLORS[220], COST_COLORS[LETHAL] = ROAD, SIDE, OBSTACLE
VIEW_METERS, SIDE_PIXELS = 72, 720


def visible_update(finished, now):
    """Number of the newest update that was finished by `now`, or -1."""
    return int(np.searchsorted(finished, now, side="right")) - 1


def draw_map(costs, grid, path):
    """A square around the car, north up, with the driven path and heading."""
    half = round(VIEW_METERS / grid.cell / 2)
    x, y, yaw = path[-1]
    row, column = int((y - grid.y_min) / grid.cell), int((x - grid.x_min) / grid.cell)
    padded = np.pad(costs, half, constant_values=255)
    picture = COST_COLORS[padded[row:row + 2 * half, column:column + 2 * half]][::-1]
    picture = cv2.resize(picture, (SIDE_PIXELS, SIDE_PIXELS), interpolation=cv2.INTER_NEAREST)
    scale = SIDE_PIXELS / (2 * half * grid.cell)
    points = np.array([((px - x) * scale, (y - py) * scale) for px, py, _ in path]) + SIDE_PIXELS / 2
    cv2.polylines(picture, [points.astype(np.int32)], False, (90, 170, 255), 3, cv2.LINE_AA)
    tip = points[-1] + 34 * np.array([np.cos(yaw), -np.sin(yaw)])
    cv2.arrowedLine(picture, tuple(map(int, points[-1])), tuple(map(int, tip)),
                    (255, 255, 255), 4, cv2.LINE_AA, tipLength=0.45)
    return picture


def text(picture, words, x, y, size=0.6):
    (width, height), _ = cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, size, 1)
    cv2.rectangle(picture, (x - 6, y - height - 7), (x + width + 6, y + 8), (0, 0, 0), -1)
    cv2.putText(picture, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 1, cv2.LINE_AA)


class GifWriter:
    """Same calls as cv2.VideoWriter, but keeps every third frame at 480 pixels high."""

    def __init__(self, path, rate):
        self.path, self.rate, self.count, self.pictures = path, rate, 0, []

    def write(self, picture):
        if self.count % 3 == 0:
            height, width = picture.shape[:2]
            small = cv2.resize(picture, (width * 480 // height, 480), interpolation=cv2.INTER_AREA)
            self.pictures.append(Image.fromarray(small[:, :, ::-1]).quantize(64, dither=Image.Dither.NONE))
        self.count += 1

    def release(self):
        self.pictures[0].save(self.path, save_all=True, append_images=self.pictures[1:],
                              duration=round(3000 / self.rate), loop=0, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path)
    parser.add_argument("--poses", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--argoverse", type=Path, help="use instead of the three options above")
    parser.add_argument("--model", choices=MODELS, default="large")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--map-only", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/demo.mp4")
    args = parser.parse_args()
    if not args.argoverse and not (args.drive and args.poses and args.calibration):
        parser.error("give --argoverse, or all of --drive, --poses and --calibration")

    torch.set_num_threads(args.threads)
    model = MODELS[args.model]()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["weights"])
    if args.argoverse:
        from tools.load_argoverse import load_argoverse

        frames, camera, grid, settings = load_argoverse(args.argoverse)
        frames = frames[:args.frames]
        source, credit = "Argoverse 2", "Data (c) 2021 Argo AI, LLC (Argoverse 2). Changed. Video: CC BY-NC-SA 4.0"
    else:
        camera = Camera.from_a2d2(json.loads(args.calibration.read_text())["cameras"]["front_center"])
        frames, grid, settings = load_drive(args.drive, args.poses, args.frames), Grid(-50, 150, -100, 100), MapSettings()
        source, credit = "A2D2", "Made from Audi A2D2 data (CC BY-ND 4.0)"
    pipeline = Pipeline(model, camera, grid, settings)
    for frame in frames[:10]:
        pipeline.process(frame.image, frame.points, frame.pose, frame.timestamp)

    pipeline, updates = Pipeline(model, camera, grid, settings), []
    report = run_live(pipeline, frames, on_map=lambda frame, costs: updates.append((frame, costs)))
    first = frames[0].timestamp
    # When each map was finished, in seconds since the replay began.
    finished = np.array(report.ages) + np.array(report.timestamps) - first
    print(f"{len(updates)} map updates, {report.dropped} of {report.arrived} frames dropped, "
          f"p95 map age {np.percentile(report.ages, 95) * 1000:.0f} ms")

    size = (SIDE_PIXELS, SIDE_PIXELS) if args.map_only else (SIDE_PIXELS + 576, SIDE_PIXELS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    arrivals = np.array([frame.timestamp for frame in frames]) - first
    # 30 pictures per second, also when the camera is slower, so the delays stay visible.
    rate, moments = 30, np.arange(0, arrivals[-1] + 1e-9, 1 / 30)
    if args.out.suffix == ".gif":
        writer = GifWriter(args.out, rate)
    else:
        codec = "VP90" if args.out.suffix == ".webm" else "mp4v"
        writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*codec), rate, size)
        if not writer.isOpened():
            raise RuntimeError(f"cannot write {args.out}")
    shown, picture, labels = -1, np.full((SIDE_PIXELS, SIDE_PIXELS, 3), EMPTY, np.uint8), None
    for now in moments:
        frame = frames[np.searchsorted(arrivals, now + 0.002, side="right") - 1]
        newest = visible_update(finished, now)
        if newest != shown:
            shown = newest
            used, costs = updates[shown]
            picture = draw_map(costs, grid, [f.pose for f in frames if f.timestamp <= used.timestamp])
            if not args.map_only:
                small = cv2.resize(used.image, (576, 360), interpolation=cv2.INTER_AREA)
                classes = pipeline.segment(used.image).argmax(0).astype(np.uint8)
                classes = cv2.resize(classes, (576, 360), interpolation=cv2.INTER_NEAREST)
                labels = cv2.addWeighted(small, 0.5, CLASS_COLORS[classes], 0.5, 0)
        right = picture.copy()
        text(right, f"Costmap  {VIEW_METERS} m wide", 14, 30)
        if shown >= 0:
            text(right, f"map shows the world {(now - (updates[shown][0].timestamp - first)) * 1000:.0f} ms ago",
                 14, 58)
        text(right, "green: road   orange: sidewalk, grass   red: obstacle", 14, SIDE_PIXELS - 18, 0.55)
        text(right, credit, 14, SIDE_PIXELS - 46, 0.5)
        if not args.map_only:
            live = cv2.resize(frame.image, (576, 360), interpolation=cv2.INTER_AREA)
            text(live, f"Camera ({source}, recorded, replayed at real speed)", 12, 26, 0.5)
            below = np.zeros_like(live) if labels is None else labels.copy()
            text(below, "Network labels (purple: cars, people)", 12, 26, 0.5)
            right = np.hstack([np.vstack([live, below]), right])
        writer.write(cv2.cvtColor(right, cv2.COLOR_RGB2BGR))
    writer.release()
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
