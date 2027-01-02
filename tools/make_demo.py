"""Record a demo of the live replay.

The drive is replayed at camera speed first, and only then drawn, so drawing does
not slow the pipeline. Each picture shows the map that was finished at that moment,
which means delays and dropped frames are real.

An A2D2 drive gives a GIF of the map alone, because the dataset's license (CC BY-ND
4.0) does not allow sharing changed images. An Argoverse 2 recording (--argoverse)
gives an MP4 with the camera and labels too. Its license (CC BY-NC-SA 4.0) allows
sharing that non-commercially, with credit, under the same license.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from costmap.live import run_live
from costmap.mapping import LETHAL, MapSettings
from costmap.pipeline import Pipeline
from tools.common import GRID, add_replay_options, load_network, load_replay, warm_up

ARGOVERSE_SETTINGS = (Path(__file__).resolve().parents[1]
                      / "ros2/semantic_costmap_ros/config/argoverse2.yaml")
# Colors are RGB.
ROAD, SIDE, OBSTACLE, EMPTY = (60, 160, 90), (235, 160, 60), (205, 60, 60), (32, 34, 38)
CLASS_COLORS = np.array([ROAD, SIDE, OBSTACLE, (150, 80, 200), (90, 140, 200)], np.uint8)
COST_COLORS = np.full((256, 3), EMPTY, np.uint8)
COST_COLORS[0], COST_COLORS[220], COST_COLORS[LETHAL] = ROAD, SIDE, OBSTACLE
VIEW_METERS, SIDE_PIXELS, RATE = 72, 720, 30
CAMERA_SIZE = (576, 360)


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

    def __init__(self, path):
        self.path, self.count, self.pictures = path, 0, []

    def write(self, picture):
        if self.count % 3 == 0:
            height, width = picture.shape[:2]
            small = cv2.resize(picture, (width * 480 // height, 480), interpolation=cv2.INTER_AREA)
            self.pictures.append(Image.fromarray(small[:, :, ::-1]).quantize(64, dither=Image.Dither.NONE))
        self.count += 1

    def release(self):
        self.pictures[0].save(self.path, save_all=True, append_images=self.pictures[1:],
                              duration=3000 // RATE, loop=0, optimize=True)


def open_video(path):
    size = (CAMERA_SIZE[0] + SIDE_PIXELS, SIDE_PIXELS)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), RATE, size)
    if not writer.isOpened():
        raise RuntimeError(f"cannot write {path}")
    return writer


def draw_labels(pipeline, image):
    small = cv2.resize(image, CAMERA_SIZE, interpolation=cv2.INTER_AREA)
    classes = pipeline.segment(image).argmax(0).astype(np.uint8)
    classes = cv2.resize(classes, CAMERA_SIZE, interpolation=cv2.INTER_NEAREST)
    return cv2.addWeighted(small, 0.5, CLASS_COLORS[classes], 0.5, 0)


def add_camera(picture, image, labels):
    """Put the camera and the labels to the left of the map."""
    live = cv2.resize(image, CAMERA_SIZE, interpolation=cv2.INTER_AREA)
    text(live, "Camera (Argoverse 2, recorded, replayed at real speed)", 12, 26, 0.5)
    below = np.zeros_like(live) if labels is None else labels.copy()
    text(below, "Network labels (purple: cars, people)", 12, 26, 0.5)
    return np.hstack([np.vstack([live, below]), picture])


def draw(writer, pipeline, frames, updates, finished, credit, with_camera):
    """Write 30 pictures per second, also when the camera is slower, so delays stay visible."""
    first = frames[0].timestamp
    arrivals = np.array([frame.timestamp for frame in frames]) - first
    shown, labels = -1, None
    world = np.full((SIDE_PIXELS, SIDE_PIXELS, 3), EMPTY, np.uint8)
    for now in np.arange(0, arrivals[-1] + 1e-9, 1 / RATE):
        newest = visible_update(finished, now)
        if newest != shown:
            shown = newest
            used, costs = updates[shown]
            path = [frame.pose for frame in frames if frame.timestamp <= used.timestamp]
            world = draw_map(costs, pipeline.map.grid, path)
            if with_camera:
                labels = draw_labels(pipeline, used.image)
        picture = world.copy()
        text(picture, f"Costmap  {VIEW_METERS} m wide", 14, 30)
        if shown >= 0:
            age = now - (updates[shown][0].timestamp - first)
            text(picture, f"map shows the world {age * 1000:.0f} ms ago", 14, 58)
        text(picture, "green: road   orange: sidewalk, grass   red: obstacle", 14, SIDE_PIXELS - 18, 0.55)
        text(picture, credit, 14, SIDE_PIXELS - 46, 0.5)
        if with_camera:
            frame = frames[np.searchsorted(arrivals, now + 0.002, side="right") - 1]
            picture = add_camera(picture, frame.image, labels)
        writer.write(cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))
    writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_replay_options(parser, required=False)
    parser.add_argument("--argoverse", type=Path, help="recording to use instead of an A2D2 drive")
    parser.add_argument("--out", type=Path, required=True, help=".mp4 with --argoverse, otherwise .gif")
    args = parser.parse_args()
    if not args.checkpoint:
        parser.error("--checkpoint is needed, or the labels are meaningless")
    if not args.argoverse and not (args.drive and args.poses and args.calibration):
        parser.error("give --argoverse, or all of --drive, --poses and --calibration")
    if args.out.suffix != (".mp4" if args.argoverse else ".gif"):
        parser.error("--out must end in .mp4 with --argoverse, and in .gif without it")

    if args.argoverse:
        from costmap.datasets.argoverse import load_argoverse  # needs the "argoverse" extra

        model = load_network(args)
        frames, camera, grid, settings = load_argoverse(args.argoverse, ARGOVERSE_SETTINGS)
        frames = frames[:args.frames]
        warm_up(Pipeline(model, camera, grid, settings), frames)
        credit = "Data (c) 2021 Argo AI, LLC (Argoverse 2). Changed. Video: CC BY-NC-SA 4.0"
    else:
        model, camera, frames = load_replay(args)
        grid, settings, credit = GRID, MapSettings(), "Made from Audi A2D2 data (CC BY-ND 4.0)"

    pipeline, updates = Pipeline(model, camera, grid, settings), []
    report = run_live(pipeline, frames, on_map=lambda frame, costs: updates.append((frame, costs)))
    print(f"{len(updates)} map updates, {report.dropped} of {report.arrived} frames dropped, "
          f"p95 map age {np.percentile(report.ages, 95) * 1000:.0f} ms")
    # When each map was finished, in seconds since the replay began.
    finished = np.array(report.ages) + np.array(report.timestamps) - frames[0].timestamp
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = open_video(args.out) if args.argoverse else GifWriter(args.out)
    draw(writer, pipeline, frames, updates, finished, credit, with_camera=bool(args.argoverse))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
