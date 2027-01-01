import numpy as np
import pytest

pytest.importorskip("torch")
from training.evaluate import map_scores  # noqa: E402


def test_map_scores_known_answer():
    table = np.array([[8, 0, 0, 0, 2], [0, 5, 0, 0, 0], [1, 0, 3, 0, 0], [0, 0, 0, 4, 0]])
    result = map_scores(table)
    assert result["iou"]["drivable"] == pytest.approx(8 / 11)
    assert result["obstacle_called_drivable"] == pytest.approx(1 / 8)
    assert result["left_unknown"] == pytest.approx(2 / 23)
