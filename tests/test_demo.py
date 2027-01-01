import numpy as np
import pytest

pytest.importorskip("cv2")
from costmap.mapping import LETHAL, Grid
from tools.make_demo import OBSTACLE, SIDE_PIXELS, GifWriter, draw_map, visible_update


def test_only_finished_maps_are_shown():
    finished = np.array([0.1, 0.2])
    assert [visible_update(finished, t) for t in (0.05, 0.1, 0.15, 0.3)] == [-1, 0, 0, 1]


def test_map_picture_has_north_up_and_east_right():
    grid = Grid(-50, 50, -50, 50)
    costs = np.full(grid.shape, 255, np.uint8)
    cell, _ = grid.cells(np.array([18.0]), np.array([27.0]))  # 18 m east, 27 m north of the car
    row, column = divmod(int(cell[0]), grid.shape[1])
    costs[row - 2:row + 3, column - 2:column + 3] = LETHAL
    picture = draw_map(costs, grid, [(0.0, 0.0, 0.0)])
    assert tuple(picture[SIDE_PIXELS // 8, SIDE_PIXELS * 3 // 4]) == OBSTACLE


def test_gif_keeps_real_speed(tmp_path):
    from PIL import Image

    writer = GifWriter(tmp_path / "a.gif", rate=30)
    for shade in range(30):
        writer.write(np.full((96, 96, 3), shade * 8, np.uint8))
    writer.release()
    with Image.open(tmp_path / "a.gif") as gif:
        assert gif.n_frames == 10 and gif.info["duration"] == 100  # 1 second in all
