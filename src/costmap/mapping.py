"""Turn labeled LiDAR points into a top-down costmap."""

from dataclasses import dataclass

import numpy as np

UNKNOWN = 255
LETHAL = 254
# drivable, non-drivable, static obstacle, moving obstacle
COSTS = np.array([0, 220, LETHAL, LETHAL], dtype=np.uint8)
STATIC, MOVING = 2, 3


@dataclass(frozen=True)
class Grid:
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    cell: float = 0.2

    @property
    def shape(self):
        return (round((self.y_max - self.y_min) / self.cell),
                round((self.x_max - self.x_min) / self.cell))

    def cells(self, x, y):
        """Flat cell number of each point, and which points are inside."""
        rows, columns = self.shape
        c = np.floor((x - self.x_min) / self.cell).astype(np.int64)
        r = np.floor((y - self.y_min) / self.cell).astype(np.int64)
        return r * columns + c, (r >= 0) & (r < rows) & (c >= 0) & (c < columns)


@dataclass(frozen=True)
class MapSettings:
    """Heights are in the car's frame, where the road is near -0.8 m."""

    label_height: tuple = (-1.5, 2.0)
    obstacle_height: tuple = (-0.45, 1.5)
    min_confidence: float = 0.5
    moving_seconds: float = 2.0  # forget moving things after this long


def votes_from(chances, heights, settings):
    """Votes per point for the four map classes, and which points may vote."""
    best = chances.argmax(1)
    confidence = chances.max(1)
    usable = (
        (confidence >= settings.min_confidence) & (best != 4)
        & (heights >= settings.label_height[0]) & (heights <= settings.label_height[1])
    )
    votes = chances[:, :4] / np.maximum(chances[:, :4].sum(1, keepdims=True), 1e-12)
    return votes * confidence[:, None], usable


def frame_classes(grid, points, chances, settings=MapSettings()):
    """Class of each cell from one frame (255 = no evidence). Used to score the map."""
    votes, usable = votes_from(chances, points[:, 2], settings)
    cells, inside = grid.cells(points[:, 0], points[:, 1])
    use = usable & inside
    size = grid.shape[0] * grid.shape[1]
    totals = np.stack([np.bincount(cells[use], votes[use, k], size) for k in range(4)])
    result = totals.argmax(0).astype(np.uint8)
    result[totals.sum(0) == 0] = UNKNOWN
    return result.reshape(grid.shape)


class GlobalMap:
    """A fixed-size map that keeps learning as the car drives.

    All memory is set aside once. Each update touches only the cells that got
    points, so its cost does not grow with the map.
    """

    def __init__(self, grid, settings=MapSettings()):
        self.grid, self.settings = grid, settings
        size = grid.shape[0] * grid.shape[1]
        self.votes = np.zeros((size, 3), np.float32)  # moving things are kept apart
        self.raised = np.zeros(size, np.float32)  # LiDAR hits above the road
        self.flat = np.zeros(size, np.float32)
        self.moving_seen = np.full(size, -np.inf)
        self.moving = np.zeros(0, np.int64)
        self.costs = np.full(size, UNKNOWN, np.uint8)

    def update(self, points, chances, pose, timestamp):
        """Add one scan. Points are in the car's frame; pose is (x, y, yaw) in the map."""
        x, y, yaw = pose
        cos, sin = np.cos(yaw), np.sin(yaw)
        cells, inside = self.grid.cells(
            x + cos * points[:, 0] - sin * points[:, 1],
            y + sin * points[:, 0] + cos * points[:, 1],
        )
        heights = points[:, 2]
        votes, usable = votes_from(chances, heights, self.settings)
        low, high = self.settings.obstacle_height
        raised = inside & (heights >= low) & (heights <= high)
        is_moving = chances.argmax(1) == MOVING

        still = inside & usable & ~is_moving
        touched, where = np.unique(cells[inside], return_inverse=True)
        slot = np.zeros(len(cells), np.int64)
        slot[inside] = where
        count = len(touched)

        def add(mask, weights=None):
            return np.bincount(slot[mask], None if weights is None else weights[mask], count)

        for k in range(3):
            self.votes[touched, k] += add(still, votes[:, k])
        self.raised[touched] += add(raised & ~is_moving)
        self.flat[touched] += add(inside & (heights < low))
        self._refresh(touched)

        seen = np.unique(cells[inside & usable & is_moving])
        self.moving_seen[seen] = np.maximum(self.moving_seen[seen], timestamp)
        active = np.union1d(self.moving, seen)
        fresh = timestamp - self.moving_seen[active] <= self.settings.moving_seconds
        self._refresh(active[~fresh])
        self.moving = active[fresh]
        self.costs[self.moving] = COSTS[MOVING]

    def _refresh(self, cells):
        votes = self.votes[cells]
        cost = COSTS[votes.argmax(1)]
        cost[votes.sum(1) == 0] = UNKNOWN
        # LiDAR has the last word: something standing here is an obstacle,
        # even if the camera called it road.
        cost[(self.raised[cells] >= 2) & (self.raised[cells] > self.flat[cells])] = LETHAL
        self.costs[cells] = cost

    def read(self):
        """A copy, so a reader never sees a half-finished update."""
        return self.costs.reshape(self.grid.shape).copy()
