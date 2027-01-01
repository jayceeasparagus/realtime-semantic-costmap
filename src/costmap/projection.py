"""Turn 3D LiDAR points into camera pixels."""

import numpy as np


def project_points(points, camera_matrix, width, height, min_depth=0.1):
    """Project A2D2 camera-frame points (+x forward, +y left, +z up).

    Returns (rows, columns, valid). Rows and columns are fractional pixels and
    are NaN for points behind the camera. `valid` marks points inside the image.
    """
    points = np.asarray(points, dtype=np.float64)
    k = np.asarray(camera_matrix, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if k.shape != (3, 3):
        raise ValueError("camera_matrix must have shape (3, 3)")

    rows = np.full(len(points), np.nan)
    columns = np.full(len(points), np.nan)
    front = np.isfinite(points).all(axis=1) & (points[:, 0] > min_depth)
    x, y, z = points[front].T
    # Farther points move toward the image center, so divide by depth (x).
    columns[front] = k[0, 2] - k[0, 0] * y / x
    rows[front] = k[1, 2] - k[1, 1] * z / x
    valid = front & (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
    return rows, columns, valid
