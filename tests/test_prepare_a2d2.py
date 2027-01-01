import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import prepare_a2d2 as prep  # noqa: E402


def to_png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, "PNG")
    return buffer.getvalue()


def test_classes_follow_pixels_and_points():
    table = prep.make_color_table({"#ff0000": "car", "#00ff00": "road"})
    label = np.zeros((640, 1024, 3), np.uint8)
    label[:, :512] = [255, 0, 0]
    label[320:, 512:] = [0, 255, 0]  # the top right stays an unknown color
    lidar = io.BytesIO()
    np.savez(lidar, points=np.ones((3, 3)), row=[10.0, 600.0, 10.0], col=[10.0, 1000.0, 1000.0])

    image, mask, packed, count, unknown = prep.convert(
        to_png(label), to_png(label), lidar.getvalue(), table
    )
    mask = np.asarray(Image.open(io.BytesIO(mask)))
    assert Image.open(io.BytesIO(image)).size == prep.SIZE
    assert (mask[:, :256] == 0).all() and (mask[160:, 256:] == 1).all()
    assert (mask[:160, 256:] == 255).all()
    assert np.load(io.BytesIO(packed))["label"].tolist() == [0, 1, 255]
    assert count == 3 and unknown == 320 * 512


def test_missing_lidar_is_allowed():
    table = prep.make_color_table({"#000000": "sky"})
    blank = to_png(np.zeros((64, 64, 3), np.uint8))
    assert prep.convert(blank, blank, None, table)[2:4] == (None, 0)
