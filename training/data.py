"""Read the prepared A2D2 zips."""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler

from costmap.classes import class_table

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def augment(image, mask):
    """Random left-right flip, plus brightness, contrast and color changes."""
    if torch.rand(1) < 0.5:
        image, mask = image[:, ::-1], mask[:, ::-1]
    brightness, contrast, color = (1 + (torch.rand(3) * 2 - 1) * 0.25).tolist()
    image = image.astype(np.float32) * brightness
    image = (image - image.mean()) * contrast + image.mean()
    gray = image.mean(axis=2, keepdims=True)
    return np.clip((image - gray) * color + gray, 0, 255), mask


class Frames(Dataset):
    def __init__(self, root, scenes, training=False, every=1):
        self.root = Path(root)
        manifest = json.loads((self.root / "manifest.json").read_text())
        self.table = class_table(manifest["classes"])
        self.items = [
            (scene, frame["id"]) for scene in scenes for frame in manifest["scenes"][scene]
        ][::every]
        self.training = training
        self.archives = {}

    def __len__(self):
        return len(self.items)

    def read(self, index):
        scene, frame = self.items[index]
        if scene not in self.archives:  # opened inside each loader process
            self.archives[scene] = zipfile.ZipFile(self.root / f"{scene}.zip")
        archive = self.archives[scene]
        image = np.asarray(Image.open(io.BytesIO(archive.read(f"images/{frame}.png"))))
        mask = np.asarray(Image.open(io.BytesIO(archive.read(f"masks/{frame}.png"))))
        return image, self.table[mask]

    def __getitem__(self, index):
        image, mask = self.read(index)
        if self.training:
            image, mask = augment(image, mask)
        image = (image.astype(np.float32) / 255 - MEAN) / STD
        return (
            torch.from_numpy(image.transpose(2, 0, 1).copy()),
            torch.from_numpy(mask.astype(np.int64)),
        )


def scene_sampler(dataset, count, seed):
    """Pick every scene equally often, so long open-road drives do not take over."""
    sizes = {}
    for scene, _ in dataset.items:
        sizes[scene] = sizes.get(scene, 0) + 1
    weights = [1 / sizes[scene] for scene, _ in dataset.items]
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights, count, replacement=True, generator=generator)
