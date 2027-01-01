"""Small conversions between ROS messages and the arrays the core uses."""

import array

import numpy as np
from nav_msgs.msg import OccupancyGrid

# ROS cameras look along +z with +x right and +y down. The core uses +x forward,
# +y left, +z up. This turns core axes into ROS camera axes.
CORE_TO_OPTICAL = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=np.float64)

# Map cost 0-254 becomes 0-100, and unknown (255) becomes -1.
OCCUPANCY = np.append(np.rint(np.arange(255) * 100 / 254), -1).astype(np.int8)


def matrix(transform):
    """geometry_msgs Transform -> 3x4 matrix."""
    q, t = transform.rotation, transform.translation
    x, y, z, w = np.array([q.x, q.y, q.z, q.w]) / np.sqrt(q.x**2 + q.y**2 + q.z**2 + q.w**2)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), t.x],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), t.y],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), t.z],
    ])


def image_array(message):
    """sensor_msgs Image -> (H, W, 3) RGB array."""
    if message.encoding not in ("rgb8", "bgr8"):
        raise ValueError(f"image encoding {message.encoding} is not supported, use rgb8 or bgr8")
    rows = np.frombuffer(message.data, np.uint8).reshape(message.height, message.step)
    picture = rows[:, :message.width * 3].reshape(message.height, message.width, 3)
    return picture if message.encoding == "rgb8" else picture[:, :, ::-1]


def occupancy(costs, grid, frame, stamp):
    message = OccupancyGrid()
    message.header.frame_id, message.header.stamp = frame, stamp
    message.info.height, message.info.width = costs.shape
    message.info.resolution = grid.cell
    message.info.origin.position.x, message.info.origin.position.y = grid.x_min, grid.y_min
    message.info.origin.orientation.w = 1.0
    message.data = array.array("b", OCCUPANCY[costs].tobytes())
    return message
