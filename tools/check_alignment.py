"""Check that LiDAR points line up with one labeled A2D2 image.

Compares our projected pixels with the pixels A2D2 stores, then saves an
overlay so a person can check it too.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from costmap.projection import project_points  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--camera", type=Path, required=True)
parser.add_argument("--label", type=Path, required=True)
parser.add_argument("--lidar", type=Path, required=True)
parser.add_argument("--calibration", type=Path, required=True)
parser.add_argument("--classes", type=Path, required=True)
parser.add_argument("--output", type=Path, default=Path("outputs/alignment.png"))
parser.add_argument("--max-error", type=float, default=1.0, help="allowed error in pixels")
args = parser.parse_args()

image = np.asarray(Image.open(args.camera).convert("RGB"))
label = np.asarray(Image.open(args.label).convert("RGB"))
lidar = np.load(args.lidar)
front = json.loads(args.calibration.read_text())["cameras"]["front_center"]
height, width = image.shape[:2]
if label.shape != image.shape:
    sys.exit("FAIL: image and label sizes differ")

rows, columns, valid = project_points(lidar["points"], front["CamMatrix"], width, height)
error = np.hypot(rows - lidar["row"], columns - lidar["col"])
finite = np.isfinite(error)
print(f"points {len(error)}, inside image {valid.sum()}, without a pixel {(~finite).sum()}")
print(f"pixel error vs A2D2: median {np.median(error[finite]):.4f}, max {error[finite].max():.4f}")

r, c = rows[valid].astype(int), columns[valid].astype(int)
names = json.loads(args.classes.read_text())
hits = ["#%02x%02x%02x" % tuple(p) for p in label[r, c]]
z = lidar["points"][valid, 2]
for color, count in sorted(((h, hits.count(h)) for h in set(hits)), key=lambda t: -t[1])[:8]:
    heights = z[np.array(hits) == color]
    print(f"{names.get(color, color):22s} {count:5d} points, median height {np.median(heights):6.2f} m from camera")

depth = lidar["points"][valid, 0]
near = 1 - np.clip((depth - depth.min()) / 50, 0, 1)
colors = np.stack([255 * near, np.full_like(near, 80), 255 * (1 - near)], axis=1).astype(np.uint8)
panels = [image.copy(), label.copy()]
for panel in panels:
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            panel[np.clip(r + dr, 0, height - 1), np.clip(c + dc, 0, width - 1)] = colors
args.output.parent.mkdir(parents=True, exist_ok=True)
Image.fromarray(np.hstack(panels)).resize((width, height // 2)).save(args.output)

passed = finite.all() and valid.all() and error.max() <= args.max_error
print("PASS" if passed else "FAIL")
sys.exit(not passed)
