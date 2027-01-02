"""Turn 3D LiDAR points into camera pixels."""

import numpy as np

# The core uses +x forward, +y left, +z up. Camera (optical) axes are +z forward,
# +x right, +y down. This turns core axes into optical axes.
CORE_TO_OPTICAL = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=np.float64)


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
