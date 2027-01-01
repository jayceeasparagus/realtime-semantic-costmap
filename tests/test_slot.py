"""Checks for the newest-frame slot, easiest first.

Run with: python -m pytest tests/test_slot.py -x
"""

import sys
import threading
import time

from costmap.slot import NewestFrameSlot


class Reader(threading.Thread):
    """Calls get() on its own thread, so a stuck get() fails a test instead of hanging it."""

    def __init__(self, slot):
        super().__init__(daemon=True)
        self.slot, self.frame, self.error, self.cpu = slot, None, None, 0.0
        self.start()

    def run(self):
        before = time.thread_time()
        try:
            self.frame = self.slot.get()
        except BaseException as error:
            self.error = error
        self.cpu = time.thread_time() - before

    def result(self):
        self.join(2)
        assert not self.is_alive(), "get() is still asleep although a frame was put in"
        if self.error:
            raise self.error
        return self.frame


def test_1_get_returns_the_frame_that_was_put():
    slot = NewestFrameSlot()
    slot.put("a")
    assert Reader(slot).result() == "a"
    assert slot.dropped == 0


def test_2_a_new_frame_replaces_an_unread_one():
    slot = NewestFrameSlot()
    for frame in "abc":
        slot.put(frame)
    assert Reader(slot).result() == "c"
    assert slot.dropped == 2


def test_3_get_empties_the_box_and_a_read_frame_is_not_dropped():
    slot = NewestFrameSlot()
    slot.put("a")
    assert Reader(slot).result() == "a"
    second = Reader(slot)
    time.sleep(0.05)
    assert second.is_alive(), "get() should wait, because the box is empty"
    slot.put("b")
    assert second.result() == "b"
    assert slot.dropped == 0


def test_4_waiting_sleeps_instead_of_checking_over_and_over():
    slot = NewestFrameSlot()
    reader = Reader(slot)
    time.sleep(0.3)
    slot.put("a")
    assert reader.result() == "a"
    assert reader.cpu < 0.05, f"get() used {reader.cpu:.2f} s of CPU while waiting"


def test_5_waking_up_early_is_not_mistaken_for_a_frame(monkeypatch):
    class EarlyWaker(threading.Condition):
        def wait(self, timeout=None):
            return super().wait(0.01)  # wakes although nobody called notify

    monkeypatch.setattr(threading, "Condition", EarlyWaker)
    slot = NewestFrameSlot()
    reader = Reader(slot)
    time.sleep(0.1)
    assert reader.is_alive(), "get() returned or crashed before any frame was put in"
    slot.put("a")
    assert reader.result() == "a"


def test_6_every_frame_is_either_read_or_counted_as_dropped():
    slot, count, seen, errors = NewestFrameSlot(), 20_000, [], []

    def read():
        try:
            while not seen or seen[-1] != count - 1:
                seen.append(slot.get())
        except BaseException as error:
            errors.append(error)

    reader = threading.Thread(target=read, daemon=True)
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # swap threads often, to bring out race conditions
    try:
        reader.start()
        for frame in range(count):
            slot.put(frame)
        reader.join(5)
    finally:
        sys.setswitchinterval(interval)
    assert not errors, errors
    assert not reader.is_alive(), "the last frame never arrived"
    assert seen == sorted(set(seen)), "a frame came twice or out of order"
    assert len(seen) + slot.dropped == count


def test_7_the_slot_only_changes_while_the_lock_is_held():
    """Races are rare, so test 6 can pass by luck. This checks the lock directly."""
    unlocked = []

    class Watched(NewestFrameSlot):
        ready = False

        def __setattr__(self, name, value):
            if self.ready:
                locks = [v for v in vars(self).values() if isinstance(v, threading.Condition)]
                if not any(lock._is_owned() for lock in locks):
                    unlocked.append(name)
            super().__setattr__(name, value)

    slot = Watched()
    slot.ready = True
    slot.put("a")
    slot.put("b")
    assert Reader(slot).result() == "b"
    assert not unlocked, f"changed without holding the lock: {unlocked}"
