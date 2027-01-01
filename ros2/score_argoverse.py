"""Compare a saved costmap with Argoverse's own street map.

The street map says where the drivable area is, so it can check road cells. It has
no cars or poles, so obstacles are only counted, not scored.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from tools.load_argoverse import start_position  # noqa: E402

COLORS = {-1: (32, 34, 38), 0: (60, 160, 90), 87: (235, 160, 60), 100: (205, 60, 60)}  # RGB


def drivable(recording, shape, x_min, y_min, cell):
    """True for cells whose center is inside the street map's drivable area."""
    street = json.loads(next((recording / "map").glob("log_map_archive_*.json")).read_text())
    start, mask = start_position(recording), np.zeros(shape, np.uint8)
    corners = [np.array([[p["x"], p["y"]] for p in area["area_boundary"]]) for area in street["drivable_areas"].values()]
    pixels = [np.rint((c - start[:2] - [x_min, y_min]) / cell - 0.5).astype(np.int32) for c in corners]
    for outline in pixels:
        cv2.fillPoly(mask, [outline], 1)
    return mask.astype(bool), pixels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, required=True, help="from step_bag.py")
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--picture", type=Path)
    args = parser.parse_args()

    saved = np.load(args.map)
    costs, place = saved["costs"], [float(saved[name]) for name in ("x_min", "y_min", "cell")]
    street, outlines = drivable(args.recording, costs.shape, *place)
    road, side, known = costs == 0, costs == 87, costs >= 0
    flat = road | side
    print(f"known cells {known.sum()}: road {road.sum()}, non-drivable {side.sum()}, obstacle {(costs == 100).sum()}")
    print(f"of cells called road, inside the street map's drivable area: {100 * street[road].mean():.1f}%")
    print(f"of flat cells inside the drivable area, called road: {100 * road[flat & street].mean():.1f}%")
    print(f"of flat cells outside the drivable area, called non-drivable: {100 * side[flat & ~street].mean():.1f}%")
    print(f"for comparison, share of flat cells inside the drivable area: {100 * street[flat].mean():.1f}%")
    if args.picture:
        picture = np.zeros((*costs.shape, 3), np.uint8)
        for value, color in COLORS.items():
            picture[costs == value] = color
        cv2.polylines(picture, outlines, True, (255, 255, 255), 1)
        rows, columns = np.nonzero(known)
        picture = picture[rows.min():rows.max() + 1, columns.min():columns.max() + 1][::-1]
        cv2.imwrite(str(args.picture), cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
