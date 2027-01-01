"""Read an Argoverse 2 recording from tools/get_argoverse.py. No ROS needed.

Needs pyarrow and pyyaml. The data is (c) 2021 Argo AI, LLC, CC BY-NC-SA 4.0.
"""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pyarrow.feather as feather

from costmap.mapping import Grid, MapSettings
from costmap.pipeline import Camera

SETTINGS = Path(__file__).resolve().parents[1] / "ros2/semantic_costmap_ros/config/argoverse2.yaml"
# Turns the core's axes (+x forward, +y left, +z up) into camera axes (+z forward, +x right, +y down).
CORE_TO_OPTICAL = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=np.float64)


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


class Lens:
    """The camera's calibration, with pictures straightened and shrunk in one step."""

    def __init__(self, recording, camera="ring_front_center", scale=0.5):
        def row(name):
            table = feather.read_table(recording / f"calibration/{name}.feather")
            return table.slice(table["sensor_name"].to_pylist().index(camera), 1)

        lens, mount = row("intrinsics"), row("egovehicle_SE3_sensor")
        get = lambda name: lens[name][0].as_py()  # noqa: E731
        matrix = np.array([[get("fx_px"), 0, get("cx_px")], [0, get("fy_px"), get("cy_px")], [0, 0, 1]])
        bend = np.array([get("k1"), get("k2"), 0, 0, get("k3")])
        self.matrix = matrix.copy()
        self.matrix[:2] *= scale
        self.matrix[:2, 2] += scale / 2 - 0.5  # pixel centers sit at +0.5
        size = round(get("width_px") * scale), round(get("height_px") * scale)
        self.maps = cv2.initUndistortRectifyMap(matrix, bend, None, self.matrix, size, cv2.CV_32FC1)
        self.turn, self.place = rotations(mount)[0], positions(mount)[0]

    def read(self, path):
        picture = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        return cv2.remap(picture, *self.maps, cv2.INTER_LINEAR)


def files(recording, folder):
    """{time in nanoseconds: path}, in time order."""
    return {int(path.stem): path for path in sorted((recording / "sensors" / folder).glob("*.*"))}


def scan_points(path):
    """LiDAR points in the car's frame, at the time of the scan."""
    scan = feather.read_table(path, columns=["x", "y", "z"])
    return np.column_stack([scan[axis].to_numpy() for axis in "xyz"]).astype(np.float64)


def load_argoverse(recording, camera="ring_front_center"):
    """Everything the live replay needs: (frames, Camera, Grid, MapSettings)."""
    import yaml

    wanted = yaml.safe_load(SETTINGS.read_text())["semantic_costmap"]["ros__parameters"]
    top, left, height, width = wanted["crop"]
    lens = Lens(recording, camera)
    poses = feather.read_table(recording / "city_SE3_egovehicle.feather")
    times, turns = poses["timestamp_ns"].to_numpy(), rotations(poses)
    places = positions(poses) - start_position(recording)
    scans, pictures = files(recording, "lidar"), files(recording, f"cameras/{camera}")
    scan_times = np.array(list(scans))
    frames = []
    for seen, path in pictures.items():
        scanned = int(scan_times[np.abs(scan_times - seen).argmin()])
        now, then = np.searchsorted(times, [seen, scanned])
        if times[now] != seen or times[then] != scanned:
            raise ValueError("a picture or scan has no position")
        # Scan -> map -> car at the time of the picture -> camera.
        in_map = scan_points(scans[scanned]) @ turns[then].T + places[then]
        in_car = (in_map - places[now]) @ turns[now]
        frames.append(SimpleNamespace(
            image=lens.read(path)[top:top + height, left:left + width].copy(),
            points=(in_car - lens.place) @ lens.turn @ CORE_TO_OPTICAL,
            pose=(places[now][0], places[now][1], np.arctan2(turns[now][1, 0], turns[now][0, 0])),
            timestamp=seen / 1e9))
    matrix = lens.matrix.copy()
    matrix[:2, 2] -= left, top
    to_car = np.column_stack([lens.turn @ CORE_TO_OPTICAL, lens.place])
    return (frames, Camera(matrix, to_car, width, height), Grid(*wanted["map_x"], *wanted["map_y"]),
            MapSettings(tuple(wanted["label_height"]), tuple(wanted["obstacle_height"])))
