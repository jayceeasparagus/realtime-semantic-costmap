import time
from types import SimpleNamespace

import pytest

from costmap.live import run_live


class Fake:
    """Stands in for the real pipeline, with fixed stage times."""

    def __init__(self, model=0.0, map=0.0, fail_at=None):
        self.model, self.map, self.fail_at, self.seen = model, map, fail_at, []

    def segment(self, image):
        time.sleep(self.model)
        return image

    def update_map(self, chances, points, pose, timestamp):
        if chances == self.fail_at:
            raise ValueError("map broke")
        assert chances == points == pose  # parts of one frame stay together
        time.sleep(self.map)
        self.seen.append(chances)


def drive(count, gap=0.01):
    return [SimpleNamespace(image=i, points=i, pose=i, timestamp=100 + i * gap) for i in range(count)]


def test_slow_model_drops_old_frames_but_stays_fresh():
    fake = Fake(model=0.05)
    report = run_live(fake, drive(60))
    assert fake.seen == sorted(set(fake.seen)) and fake.seen[-1] == 59
    assert report.dropped > 30 and report.dropped + len(fake.seen) == report.arrived == 60
    assert max(report.ages) < 0.25


def test_every_frame_in_order_falls_behind():
    fake = Fake(model=0.03)
    report = run_live(fake, drive(20), newest_only=False, overlap=False)
    assert fake.seen == list(range(20)) and report.dropped == 0
    assert report.ages[-1] > 3 * report.ages[0]


def test_overlap_raises_the_update_rate():
    one = run_live(Fake(0.03, 0.03), drive(80), overlap=False)
    two = run_live(Fake(0.03, 0.03), drive(80), overlap=True)
    assert len(two.ages) > 1.4 * len(one.ages)


@pytest.mark.parametrize("newest_only", [True, False])
def test_a_crash_is_reported_and_does_not_hang(newest_only):
    with pytest.raises(ValueError, match="map broke"):
        run_live(Fake(fail_at=3), drive(20), newest_only=newest_only)


@pytest.mark.parametrize("newest_only", [True, False])
def test_a_crash_in_the_model_is_reported_and_does_not_hang(newest_only):
    class Broken(Fake):
        def segment(self, image):
            raise ValueError("model broke")

    with pytest.raises(ValueError, match="model broke"):
        run_live(Broken(), drive(20), newest_only=newest_only)
