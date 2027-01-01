"""The whole costmap step. No file reading, drawing or threads here, so ROS 2 can call it."""

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from costmap.lookup import lookup_points
from costmap.mapping import GlobalMap, Grid, MapSettings
from costmap.projection import project_points

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class Camera:
    """Calibration. `to_car` is the 3x4 move from the camera's frame to the car's."""

    matrix: np.ndarray
    to_car: np.ndarray
    width: int
    height: int

    @classmethod
    def from_a2d2(cls, settings):
        view = settings["view"]
        x = np.array(view["x-axis"]) / np.linalg.norm(view["x-axis"])
        y = np.array(view["y-axis"])
        y = y - x * (x @ y)
        y /= np.linalg.norm(y)
        to_car = np.column_stack([x, y, np.cross(x, y), view["origin"]])
        width, height = settings["Resolution"]
        return cls(np.array(settings["CamMatrix"]), to_car, width, height)


class Pipeline:
    def __init__(self, model, camera, grid, settings=MapSettings(), size=(512, 320)):
        self.model, self.camera, self.size = model.eval(), camera, size
        self.map = GlobalMap(grid, settings)
        self.input = torch.empty(1, 3, size[1], size[0])  # reused for every frame

    @torch.inference_mode()
    def segment(self, image):
        """Image array (H, W, 3) -> class chances at the model's output size."""
        small = Image.fromarray(image).resize(self.size, Image.Resampling.BILINEAR)
        values = (np.asarray(small, np.float32) / 255 - MEAN) / STD
        self.input[0].copy_(torch.from_numpy(values).permute(2, 0, 1))
        return self.model(self.input).softmax(1)[0].numpy()

    def update_map(self, chances, points, pose, timestamp):
        rows, columns, valid = project_points(
            points, self.camera.matrix, self.camera.width, self.camera.height)
        at_points = lookup_points(
            chances, rows[valid], columns[valid], self.camera.height, self.camera.width)
        in_car = points[valid] @ self.camera.to_car[:, :3].T + self.camera.to_car[:, 3]
        self.map.update(in_car, at_points, pose, timestamp)
        return self.map.read()

    def process(self, image, points, pose, timestamp):
        return self.update_map(self.segment(image), points, pose, timestamp)
