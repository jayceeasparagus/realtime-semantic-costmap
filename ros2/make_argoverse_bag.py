"""Turn an Argoverse 2 recording from tools/get_argoverse.py into a ROS 2 bag.

Needs pyarrow to read the files. The data is (c) 2021 Argo AI, LLC, CC BY-NC-SA 4.0.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow.feather as feather

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from bag import Bag, transform  # noqa: E402
from tools.load_argoverse import (  # noqa: E402
    Lens, files, positions, rotations, scan_points, start_position)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--camera", default="ring_front_center")
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--out", type=Path, required=True, help="a new folder")
    args = parser.parse_args()

    lens = Lens(args.recording, args.camera, args.scale)
    poses = feather.read_table(args.recording / "city_SE3_egovehicle.feather")
    times, turns = poses["timestamp_ns"].to_numpy(), rotations(poses)
    places = positions(poses) - start_position(args.recording)
    scans, pictures = files(args.recording, "lidar"), files(args.recording, f"cameras/{args.camera}")
    first, last = min([*scans, *pictures]), max([*scans, *pictures])
    keep = range(max(np.searchsorted(times, first) - 1, 0), min(np.searchsorted(times, last) + 2, len(times)))

    bag = Bag(args.out)
    bag.mounts([transform("base_link", "camera", lens.turn, lens.place),
                # Argoverse already gives its points in the car's frame.
                transform("base_link", "lidar", np.eye(3), (0, 0, 0))], int(times[keep[0]]))
    # Everything in time order, positions first.
    events = sorted([(int(times[i]), 0, i) for i in keep] + [(t, 1, t) for t in scans] + [(t, 2, t) for t in pictures])
    for now, kind, key in events:
        if kind == 0:
            bag.pose(turns[key], places[key], now)
        elif kind == 1:
            bag.points(scan_points(scans[key]), now)
        else:
            bag.camera(lens.read(pictures[key]), lens.matrix, now)
    print(f"wrote {len(scans)} scans and {len(pictures)} pictures to {args.out}")


if __name__ == "__main__":
    main()
