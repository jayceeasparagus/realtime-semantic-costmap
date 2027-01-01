import time

import pytest

from costmap.live import run_live
from costmap.watchdog import Watchdog
from test_live import Fake, drive


def states(dog):
    return [fresh for _, fresh in dog.events]


def test_stale_until_the_first_map_and_again_after_the_limit():
    with Watchdog(0.1) as dog:
        assert not dog.fresh()
        now = time.perf_counter()
        dog.feed(now)
        assert dog.fresh()
        time.sleep(0.2)
        assert not dog.fresh()
    assert states(dog) == [True, False]
    assert 0 <= dog.events[1][0] - (now + 0.1) < 0.05  # noticed soon after it expired


def test_regular_maps_never_raise_a_false_alarm():
    with Watchdog(0.15) as dog:
        for _ in range(30):
            dog.feed(time.perf_counter())
            time.sleep(0.01)
    assert states(dog) == [True]


def test_a_new_map_of_an_old_frame_is_still_stale():
    with Watchdog(0.1) as dog:
        dog.feed(time.perf_counter() - 1)
        time.sleep(0.02)
        assert not dog.fresh()
    assert states(dog) == []


def test_a_broken_callback_is_reported_but_does_not_stop_the_watch():
    def broken(fresh):
        raise ValueError("callback broke")

    with pytest.raises(ValueError, match="callback broke"):
        with Watchdog(0.05, broken) as dog:
            dog.feed(time.perf_counter())
            time.sleep(0.1)
    assert states(dog) == [True, False]


@pytest.mark.parametrize("stage", ["segment", "update_map"])
def test_a_frozen_stage_is_caught_and_recovers(stage):
    fake, normal = Fake(), getattr(Fake, stage)

    def freeze(chances, *rest):
        if chances == 30:
            time.sleep(0.4)
        return normal(fake, chances, *rest)

    setattr(fake, stage, freeze)
    with Watchdog(0.15) as dog:
        run_live(fake, drive(90), watchdog=dog)
    assert states(dog) == [True, False, True]


def test_a_pipeline_that_falls_behind_goes_stale_even_though_it_still_runs():
    with Watchdog(0.1) as dog:
        run_live(Fake(model=0.03), drive(40), newest_only=False, watchdog=dog)
        assert not dog.fresh()  # maps still arrive, but of frames from long ago
    # Near the limit it may switch a few times, so only the start and end are fixed.
    assert states(dog)[0] and not states(dog)[-1]
