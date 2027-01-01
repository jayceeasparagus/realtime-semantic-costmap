import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from costmap.classes import GROUPS, IGNORED, class_table  # noqa: E402
from costmap.models import MODELS, UNet  # noqa: E402
from prepare_a2d2 import png  # noqa: E402
from training.data import Frames, scene_sampler  # noqa: E402
from training.metrics import count_matches, loss_function, scores_from  # noqa: E402

NAMES = [n for names in GROUPS.values() for n in names] + sorted(IGNORED)


@pytest.fixture
def data(tmp_path):
    """A tiny fake dataset with every scene in the real split."""
    split = json.loads((ROOT / "splits/a2d2.json").read_text())
    mask = np.zeros((320, 512), np.uint8)
    for column, name in enumerate(["RD normal street", "Curbstone", "Poles", "Car 1", "Sky", "Ego car"]):
        mask[:, column * 80:] = NAMES.index(name)
    image = np.repeat(mask[..., None] * 4, 3, axis=2)
    scenes = {}
    for scene in [s for part in split.values() for s in part]:
        ids = ["1", "2"] if scene != "20181108_103155" else [str(i) for i in range(40)]
        with zipfile.ZipFile(tmp_path / f"{scene}.zip", "w") as archive:
            for i in ids:
                archive.writestr(f"images/{i}.png", png(image))
                archive.writestr(f"masks/{i}.png", png(mask))
        scenes[scene] = [{"id": i} for i in ids]
    (tmp_path / "manifest.json").write_text(json.dumps({"classes": NAMES, "scenes": scenes}))
    return tmp_path


def test_grouping():
    table = class_table(NAMES)
    assert table[NAMES.index("Curbstone")] == 1
    assert table[NAMES.index("Ego car")] == 255
    with pytest.raises(ValueError):
        class_table(NAMES[1:])


def test_unet_shape_and_size():
    model = UNet().eval()
    with torch.inference_mode():
        assert model(torch.zeros(1, 3, 320, 512)).shape == (1, 5, 320, 512)
    assert sum(p.numel() for p in model.parameters()) == 7_762_693  # same as the old U-Net


@pytest.mark.parametrize("name", ["small", "medium", "large"])
def test_small_networks_answer_at_quarter_size(name):
    model = MODELS[name]().eval()
    with torch.inference_mode():
        assert model(torch.zeros(1, 3, 320, 512)).shape == (1, 5, 80, 128)


def test_flip_moves_image_and_mask_together(data):
    frames = Frames(data, ["20181108_103155"], training=True)
    for seed in range(4):
        torch.manual_seed(seed)
        image, mask = frames[0]
        road_is_left = bool(mask[0, 0] == 0)
        darker_left = bool(image[0, 0, 0] < image[0, 0, -1])
        assert road_is_left == darker_left


def test_scenes_are_picked_equally(data):
    frames = Frames(data, ["20181108_103155", "20181108_084007"])
    picked = [frames.items[i][0] for i in scene_sampler(frames, 4000, 0)]
    assert 0.45 < picked.count("20181108_084007") / 4000 < 0.55


def test_scores_known_answer():
    truth = torch.tensor([[0, 0, 2, 2, 255]])
    guess = torch.tensor([[0, 0, 0, 2, 1]])
    result = scores_from(count_matches(guess, truth))
    assert result["iou"]["drivable"] == pytest.approx(2 / 3)
    assert result["iou"]["static_obstacle"] == pytest.approx(1 / 2)
    assert result["obstacle_called_drivable"] == pytest.approx(1 / 2)


def test_loss_prefers_right_answer_and_skips_ignored():
    target = torch.tensor([[[0, 1, 255]]])
    right = torch.full((1, 5, 1, 3), -9.0)
    right[0, 0, 0, 0] = right[0, 1, 0, 1] = 9.0
    other = right.clone()
    other[0, :, 0, 2] = torch.tensor([9.0, 0, 0, 0, 0])
    weights = torch.ones(5)
    assert loss_function(right, target, weights) < loss_function(-right, target, weights)
    assert loss_function(right, target, weights) == pytest.approx(
        loss_function(other, target, weights).item(), abs=1e-5)


@pytest.mark.parametrize("name", ["unet8", "small"])
def test_training_runs_end_to_end(data, tmp_path, name):
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(ROOT / "training/train.py"), "--data", str(data), "--model",
                    name, "--out", str(out), "--epochs", "1", "--frames-per-epoch", "2",
                    "--validate-every", "6", "--batch", "2", "--workers", "0"], check=True)
    assert (out / f"{name}_best.pt").exists()
