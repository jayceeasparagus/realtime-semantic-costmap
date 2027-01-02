"""Read a recorded A2D2 drive."""

import csv
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image

from costmap.pipeline import Camera


def load_camera(calibration):
    """Front camera from A2D2's cams_lidars.json."""
    return Camera.from_a2d2(json.loads(calibration.read_text())["cameras"]["front_center"])


def load_drive(folder, poses, count):
    """Read everything first, so disk speed is not part of the timing."""
    frames = []
    with open(poses) as file:
        for row in list(csv.DictReader(file))[:count]:
            image = next(folder.glob(f"camera/*_{row['frame_id']}.png"))
            lidar = next(folder.glob(f"lidar/*_{row['frame_id']}.npz"))
            frames.append(SimpleNamespace(
                image=np.asarray(Image.open(image).convert("RGB")),
                points=np.load(lidar)["pcloud_points"],
                pose=(float(row["x"]), float(row["y"]), float(row["yaw"])),
                timestamp=float(row["timestamp"])))
    return frames
