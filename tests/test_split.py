import json
from itertools import combinations
from pathlib import Path

SPLIT = json.loads((Path(__file__).resolve().parents[1] / "splits/a2d2.json").read_text())


def test_every_scene_is_used_once():
    scenes = [s for part in SPLIT.values() for s in part]
    assert len(scenes) == len(set(scenes)) == 23
    assert sum(sum(part.values()) for part in SPLIT.values()) == 31448


def test_no_day_is_in_two_sets():
    days = [{scene[:8] for scene in part} for part in SPLIT.values()]
    assert all(a.isdisjoint(b) for a, b in combinations(days, 2))
