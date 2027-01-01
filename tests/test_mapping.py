import numpy as np
import pytest

from costmap.lookup import lookup_points
from costmap.mapping import LETHAL, UNKNOWN, GlobalMap, Grid, frame_classes

GRID = Grid(-10, 10, -10, 10)


def chances(*classes):
    return np.eye(5, dtype=np.float32)[list(classes)]


def cost_at(world, x, y):
    return world.read()[int((y + 10) / 0.2 + 1e-6), int((x + 10) / 0.2 + 1e-6)]


@pytest.mark.parametrize("shape", [(320, 512), (80, 128)])
def test_lookup_equals_full_enlargement(shape):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    small = torch.from_numpy(rng.random((5, *shape), np.float32)).softmax(0)
    full = torch.nn.functional.interpolate(small[None], (1208, 1920), mode="bilinear")[0].numpy()
    rows, columns = rng.uniform(0, 1207.9, 5000), rng.uniform(0, 1919.9, 5000)
    rows[:2], columns[:2] = [0, 1207.9], [0, 1919.9]
    r, c = np.minimum(np.rint(rows), 1207).astype(int), np.minimum(np.rint(columns), 1919).astype(int)
    np.testing.assert_allclose(
        lookup_points(small.numpy(), rows, columns, 1208, 1920), full[:, r, c].T, atol=2e-5)


def test_points_move_with_the_car():
    world = GlobalMap(GRID)
    world.update(np.array([[2.1, 1.1, -0.8]]), chances(1), (3, 0, np.pi / 2), 0.0)
    assert cost_at(world, 1.9, 2.1) == 220  # turned left: forward is now +y
    assert (world.read() != UNKNOWN).sum() == 1


def test_lidar_overrides_a_wrong_road_label():
    world = GlobalMap(GRID)
    world.update(np.array([[2.1, 0.1, 0.3]] * 3), chances(0, 0, 0), (0, 0, 0), 0.0)
    assert cost_at(world, 2.1, 0.1) == LETHAL


def test_moving_things_are_forgotten_but_road_stays():
    world = GlobalMap(GRID)
    road, car = np.array([[2.1, 0.1, -0.8]]), np.array([[2.1, 0.1, 0.3]] * 3)
    world.update(road, chances(0), (0, 0, 0), 0.0)
    world.update(car, chances(3, 3, 3), (0, 0, 0), 1.0)
    assert cost_at(world, 2.1, 0.1) == LETHAL
    world.update(np.array([[5.1, 5.1, -0.8]]), chances(0), (0, 0, 0), 2.9)
    assert cost_at(world, 2.1, 0.1) == LETHAL
    world.update(np.array([[5.1, 5.1, -0.8]]), chances(0), (0, 0, 0), 3.1)
    assert cost_at(world, 2.1, 0.1) == 0


def test_outside_sky_and_unsure_points_add_nothing():
    unsure = np.full((1, 5), 0.2, np.float32)
    points = np.array([[99, 0, -0.8], [1, 1, -0.8], [2, 2, -0.8]])
    labels = np.vstack([chances(0, 4), unsure])
    assert (frame_classes(GRID, points, labels) == UNKNOWN).all()
