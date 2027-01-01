"""Score trained models on images and on the map.

Use the validation split to choose a model. Use the test split once, at the end.
The map reference comes from the human image labels, so the map score is
"agreement with a label-derived map", not accuracy against a surveyed map.
"""

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from costmap.classes import IGNORE  # noqa: E402
from costmap.lookup import lookup_points  # noqa: E402
from costmap.mapping import Grid, frame_classes  # noqa: E402
from costmap.models import MODELS  # noqa: E402
from costmap.pipeline import Camera  # noqa: E402
from training.data import Frames  # noqa: E402
from training.metrics import count_matches, scores_from  # noqa: E402
from training.train import full_size  # noqa: E402

GRID = Grid(0, 50, -20, 20)
NAMES = ("drivable", "non_drivable", "static_obstacle", "dynamic_obstacle")


class WithLidar(Dataset):
    def __init__(self, frames, camera):
        self.frames, self.camera = frames, camera

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        image, mask = self.frames[index]
        scene, frame = self.frames.items[index]
        archive = self.frames.archives[scene]
        name = f"lidar/{frame}.npz"
        empty = np.zeros(0, np.float32)
        points, rows, columns, truth = np.zeros((0, 3)), empty, empty, np.full(GRID.shape, IGNORE, np.uint8)
        if name in archive.namelist():
            lidar = np.load(io.BytesIO(archive.read(name)))
            label = self.frames.table[lidar["label"]]
            keep = label != IGNORE
            points = lidar["points"][keep] @ self.camera.to_car[:, :3].T + self.camera.to_car[:, 3]
            rows, columns = lidar["row"][keep], lidar["col"][keep]
            truth = frame_classes(GRID, points, np.eye(5, dtype=np.float32)[label[keep]])
        return image, mask, (points, rows, columns, truth)


def collate(batch):
    images, masks, lidar = zip(*batch)
    return torch.stack(images), torch.stack(masks), lidar


def map_scores(table):
    """Rows are true classes. The last column counts cells the model left unknown."""
    right = np.diag(table[:, :4])
    iou = right / (table.sum(1) + table[:, :4].sum(0) - right)
    obstacles = table[2:4]
    return {
        "map_miou": float(np.nanmean(iou)),
        "iou": dict(zip(NAMES, iou.tolist())),
        "obstacle_called_drivable": float(obstacles[:, 0].sum() / obstacles.sum()),
        "left_unknown": float(table[:, 4].sum() / table.sum()),
        "cells": int(table.sum()),
    }


@torch.inference_mode()
def score(model, loader, camera, device):
    matches = torch.zeros(5, 5, dtype=torch.long, device=device)
    table = np.zeros((4, 5), np.int64)
    for images, target, lidar in loader:
        target = target.to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            scores = model(images.to(device))
        matches += count_matches(full_size(scores, target).argmax(1), target)
        for chances, (points, rows, columns, truth) in zip(scores.float().softmax(1).cpu().numpy(), lidar):
            if not len(points):
                continue
            at_points = lookup_points(chances, rows, columns, camera.height, camera.width)
            guess = frame_classes(GRID, points, at_points)
            known = truth != IGNORE
            pairs = truth[known].astype(np.int64) * 5 + np.minimum(guess[known], 4)
            table += np.bincount(pairs, minlength=20).reshape(4, 5)
    return {"image": scores_from(matches), "map": map_scores(table)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    camera = Camera.from_a2d2(json.loads((args.data / "manifest.json").read_text())["front_camera"])
    scenes = json.loads((ROOT / "splits/a2d2.json").read_text())[args.split]
    data = WithLidar(Frames(args.data, scenes), camera)
    loader = DataLoader(data, 16, num_workers=args.workers, collate_fn=collate)
    results = {}
    for path in args.checkpoints:
        saved = torch.load(path, map_location=device, weights_only=True)
        model = MODELS[saved["model"]]().to(device).eval()
        model.load_state_dict(saved["weights"])
        result = score(model, loader, camera, device)
        results[saved["model"]] = {"frames": len(data), "epoch": saved["epoch"], **result}
        print("RESULT", args.split, saved["model"], json.dumps(results[saved["model"]]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
