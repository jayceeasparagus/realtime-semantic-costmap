"""Write the Kaggle data notebook from tools/prepare_a2d2.py, so there is one copy of the code."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--owner", required=True)
parser.add_argument("--limit", type=int, default=0, help="frames per scene, 0 = all")
parser.add_argument("--out", type=Path, default=ROOT / "outputs/kaggle_data")
args = parser.parse_args()

INTRO = """# Real-Time Semantic Costmap: 1. Data

Prepares the front-camera part of Audi's A2D2 once, so training notebooks can attach this output.

- **Images and masks** are shrunk to 512x320. Masks keep the original A2D2 classes, so the grouping can change later.
- **LiDAR points** keep their pixel position and the full-size label under them, for scoring the map.
- **Scenes stay separate**, so the train/val/test split never mixes frames from one drive.

Data: Audi A2D2, CC BY-ND 4.0. This is a changed copy, so keep it private."""

PREVIEW = '''import io, json, zipfile
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

manifest = json.load(open("/kaggle/working/data/manifest.json"))
scene = next(s for s, f in manifest["scenes"].items() if f[0]["points"])
frame = manifest["scenes"][scene][0]["id"]
with zipfile.ZipFile(f"/kaggle/working/data/{scene}.zip") as z:
    image = Image.open(io.BytesIO(z.read(f"images/{frame}.png")))
    mask = np.asarray(Image.open(io.BytesIO(z.read(f"masks/{frame}.png"))))
    lidar = np.load(io.BytesIO(z.read(f"lidar/{frame}.npz")))
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].imshow(image)
sx, sy = image.width / 1920, image.height / 1208
axes[0].scatter(lidar["col"] * sx, lidar["row"] * sy, c=lidar["points"][:, 0], s=1)
axes[0].set_title("image + LiDAR (color = distance)")
axes[1].imshow(mask, cmap="tab20", interpolation="nearest")
axes[1].set_title("original A2D2 classes")
for a in axes: a.axis("off")
plt.show()'''


def cell(kind, text):
    data = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        data.update(execution_count=None, outputs=[])
    return data


code = (ROOT / "tools/prepare_a2d2.py").read_text()
run = f"!python prepare_a2d2.py --out /kaggle/working/data --limit {args.limit}"
notebook = {
    "cells": [
        cell("markdown", INTRO),
        cell("code", "%%writefile prepare_a2d2.py\n" + code),
        cell("code", run),
        cell("code", PREVIEW),
    ],
    "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
    "nbformat": 4,
    "nbformat_minor": 4,
}
args.out.mkdir(parents=True, exist_ok=True)
(args.out / "data.ipynb").write_text(json.dumps(notebook, indent=1))
(args.out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{args.owner}/realtime-semantic-costmap-1-data",
    "title": "Realtime Semantic Costmap 1 Data",
    "code_file": "data.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": False,
    "enable_internet": True,
    "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": [],
}, indent=1))
