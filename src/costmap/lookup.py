"""Read class chances only where LiDAR points land."""

import numpy as np


def lookup_points(chances, rows, columns, image_height, image_width):
    """Blend the four nearest small-map values for each full-size pixel.

    `chances` has shape (classes, h, w). This gives the same numbers as enlarging
    it to the full image and then reading one pixel per point, without the
    2.3 million pixels of extra work. Returns shape (points, classes).
    """
    _, height, width = chances.shape
    r = np.clip(np.rint(rows), 0, image_height - 1)
    c = np.clip(np.rint(columns), 0, image_width - 1)
    # Pixel centers sit at +0.5, so shift before and after scaling.
    y = np.clip((r + 0.5) * height / image_height - 0.5, 0, height - 1)
    x = np.clip((c + 0.5) * width / image_width - 0.5, 0, width - 1)
    top, left = y.astype(np.intp), x.astype(np.intp)
    bottom, right = np.minimum(top + 1, height - 1), np.minimum(left + 1, width - 1)
    down, across = (y - top).astype(np.float32), (x - left).astype(np.float32)
    upper = chances[:, top, left] * (1 - across) + chances[:, top, right] * across
    lower = chances[:, bottom, left] * (1 - across) + chances[:, bottom, right] * across
    return (upper * (1 - down) + lower * down).T
