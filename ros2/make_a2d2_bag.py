"""Turn a recorded A2D2 drive into a ROS 2 bag, to test the node with `ros2 bag play`.

The bag holds A2D2 images and points, so keep it private.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from bag import Bag, transform

from costmap.datasets.a2d2 import load_camera, load_drive
from costmap.projection import CORE_TO_OPTICAL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=150, help="each frame takes about 7 MB at full size")
    parser.add_argument("--scale", type=float, default=0.5,
                        help="picture size; smaller messages are much faster")
    parser.add_argument("--out", type=Path, required=True, help="a new folder")
    args = parser.parse_args()

    camera = load_camera(args.calibration)
    frames, bag = load_drive(args.drive, args.poses, args.frames), Bag(args.out)
    turn, position = camera.to_car[:, :3], camera.to_car[:, 3]
    size = round(camera.width * args.scale), round(camera.height * args.scale)
    shrink = np.diag([size[0] / camera.width, size[1] / camera.height, 1])
    middle = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])  # pixel centers sit at +0.5
    intrinsics = np.linalg.inv(middle) @ shrink @ middle @ camera.matrix
    start = round(frames[0].timestamp * 1e9)
    # A2D2 already gives its points in the camera's place, with x forward.
    bag.mounts([
        transform("base_link", "camera", turn @ CORE_TO_OPTICAL.T, position),
        transform("base_link", "lidar", turn, position)], start)
    for frame in frames:
        now, (x, y, yaw) = round(frame.timestamp * 1e9), frame.pose
        level = [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
        bag.pose(level, (x, y, 0), now)
        bag.points(frame.points, now)
        bag.camera(cv2.resize(frame.image, size, interpolation=cv2.INTER_AREA), intrinsics, now)
    print(f"wrote {len(frames)} frames to {args.out}")


if __name__ == "__main__":
    main()
