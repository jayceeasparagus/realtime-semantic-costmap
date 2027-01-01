import numpy as np

from tools.build_poses import integrate


def test_straight_line_and_quarter_turn():
    times = np.linspace(0, 10, 1001)
    x, y, yaw = integrate(times, np.full(1001, 2.0), np.zeros(1001))
    np.testing.assert_allclose([x[-1], y[-1], yaw[-1]], [20, 0, 0], atol=1e-9)
    # A left quarter turn at 2 m/s over 10 s has radius 2 / (pi / 20).
    x, y, yaw = integrate(times, np.full(1001, 2.0), np.full(1001, np.pi / 20))
    np.testing.assert_allclose([x[-1], y[-1], yaw[-1]], [40 / np.pi, 40 / np.pi, np.pi / 2], atol=1e-3)
