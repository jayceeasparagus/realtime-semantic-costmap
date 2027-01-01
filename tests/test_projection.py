import numpy as np

from costmap.projection import project_points

K = [[100, 0, 50], [0, 100, 40], [0, 0, 1]]


def test_directions():
    # straight ahead, left, up
    rows, columns, valid = project_points([[10, 0, 0], [10, 1, 0], [10, 0, 1]], K, 100, 80)
    np.testing.assert_allclose(columns, [50, 40, 50])
    np.testing.assert_allclose(rows, [40, 40, 30])
    assert valid.all()


def test_behind_and_outside_are_invalid():
    _, _, valid = project_points([[-10, 0, 0], [1, 5, 0], [np.nan, 0, 0]], K, 100, 80)
    assert not valid.any()
