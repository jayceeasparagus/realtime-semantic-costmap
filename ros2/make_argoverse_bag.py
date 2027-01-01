"""Turn an Argoverse 2 recording from tools/get_argoverse.py into a ROS 2 bag.

Needs pyarrow to read the files. The data is (c) 2021 Argo AI, LLC, CC BY-NC-SA 4.0.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pyarrow.feather as feather
from bag import Bag, transform


def rotations(table):
    """Quaternion columns -> (N, 3, 3) rotations."""
    w, x, y, z = (table[name].to_numpy() for name in ("qw", "qx", "qy", "qz"))
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def positions(table):
    return np.column_stack([table[name].to_numpy() for name in ("tx_m", "ty_m", "tz_m")])


def start_position(recording):
    """City position of the car at the first scan. The map frame starts here."""
    poses = feather.read_table(recording / "city_SE3_egovehicle.feather")
    first = min(int(path.stem) for path in (recording / "sensors/lidar").glob("*.feather"))
    return positions(poses)[np.searchsorted(poses["timestamp_ns"].to_numpy(), first)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--camera", default="ring_front_center")
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--out", type=Path, required=True, help="a new folder")
    args = parser.parse_args()

    def row(name):
        table = feather.read_table(args.recording / f"calibration/{name}.feather")
        return table.slice(table["sensor_name"].to_pylist().index(args.camera), 1)

    lens, mount = row("intrinsics"), row("egovehicle_SE3_sensor")
    get = lambda name: lens[name][0].as_py()  # noqa: E731
    matrix = np.array([[get("fx_px"), 0, get("cx_px")], [0, get("fy_px"), get("cy_px")], [0, 0, 1]])
    bend = np.array([get("k1"), get("k2"), 0, 0, get("k3")])
    # Straighten and shrink in one step. Pixel centers sit at +0.5.
    small = matrix.copy()
    small[:2] *= args.scale
    small[:2, 2] += args.scale / 2 - 0.5
    size = round(get("width_px") * args.scale), round(get("height_px") * args.scale)
    maps = cv2.initUndistortRectifyMap(matrix, bend, None, small, size, cv2.CV_32FC1)

    poses = feather.read_table(args.recording / "city_SE3_egovehicle.feather")
    times, turns = poses["timestamp_ns"].to_numpy(), rotations(poses)
    places = positions(poses) - start_position(args.recording)
    scans = {int(path.stem): path for path in (args.recording / "sensors/lidar").glob("*.feather")}
    pictures = {int(path.stem): path for path in (args.recording / "sensors/cameras" / args.camera).glob("*.jpg")}
    first, last = min([*scans, *pictures]), max([*scans, *pictures])
    keep = range(max(np.searchsorted(times, first) - 1, 0), min(np.searchsorted(times, last) + 2, len(times)))

    bag = Bag(args.out)
    bag.mounts([transform("base_link", "camera", rotations(mount)[0], positions(mount)[0]),
                # Argoverse already gives its points in the car's frame.
                transform("base_link", "lidar", np.eye(3), (0, 0, 0))], int(times[keep[0]]))
    # Everything in time order, positions first.
    events = sorted([(int(times[i]), 0, i) for i in keep] + [(t, 1, t) for t in scans] + [(t, 2, t) for t in pictures])
    for now, kind, key in events:
        if kind == 0:
            bag.pose(turns[key], places[key], now)
        elif kind == 1:
            scan = feather.read_table(scans[key], columns=["x", "y", "z"])
            bag.points(np.column_stack([scan[axis].to_numpy() for axis in "xyz"]), now)
        else:
            picture = cv2.cvtColor(cv2.imread(str(pictures[key])), cv2.COLOR_BGR2RGB)
            bag.camera(cv2.remap(picture, *maps, cv2.INTER_LINEAR), small, now)
    print(f"wrote {len(scans)} scans and {len(pictures)} pictures to {args.out}")


if __name__ == "__main__":
    main()
