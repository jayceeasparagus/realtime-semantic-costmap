"""Run the pipeline live with three threads: camera, model and map."""

import queue
import threading
import time
from dataclasses import dataclass, field

from costmap.slot import NewestFrameSlot

STOP = object()


@dataclass
class Report:
    arrived: int = 0
    dropped: int = 0
    ages: list = field(default_factory=list)  # seconds from arrival to finished map
    finished: list = field(default_factory=list)  # wall-clock time of each update
    timestamps: list = field(default_factory=list)  # which frames reached the map
    late_arrivals: list = field(default_factory=list)  # how late the replay itself ran


def play(frames, deliver, report):
    """Hand over each frame at its recorded time, like a live camera."""
    first, start = frames[0].timestamp, time.perf_counter()
    for frame in frames:
        due = start + frame.timestamp - first
        time.sleep(max(0.0, due - time.perf_counter()))
        report.late_arrivals.append(time.perf_counter() - due)
        report.arrived += 1
        deliver((frame, due))


def record(report, frame, due):
    now = time.perf_counter()
    report.ages.append(now - due)
    report.finished.append(now)
    report.timestamps.append(frame.timestamp)


def run_live(pipeline, frames, newest_only=True, overlap=True, on_map=None, watchdog=None):
    """Replay `frames` at recorded speed and return timings.

    newest_only=False processes every frame in order. overlap=False does the
    model and the map one after the other, to show what the extra thread adds.
    """
    report, errors = Report(), []
    box = NewestFrameSlot() if newest_only else queue.Queue()
    results = queue.Queue(maxsize=2)
    stopped = threading.Event()

    def guarded(work, on_exit):
        def run():
            try:
                work()
            except BaseException as error:  # pass it on instead of hanging
                errors.append(error)
                stopped.set()
            finally:
                on_exit()
        return threading.Thread(target=run, daemon=True)

    def deliver(item):
        if stopped.is_set():
            raise RuntimeError("a later stage failed")
        box.put(item)

    def finish(chances, frame, due):
        costs = pipeline.update_map(chances, frame.points, frame.pose, frame.timestamp)
        record(report, frame, due)
        if watchdog:
            watchdog.feed(due)
        if on_map:
            on_map(frame, costs)

    def camera():
        play(frames, deliver, report)

    def end_of_camera():
        # Normally the model stops by itself after the last frame, which nothing can
        # replace. After an error that frame may never come, so wake the model up.
        if stopped.is_set():
            box.put(STOP)

    def model():
        frame = None
        while frame is not frames[-1]:
            item = box.get()
            if item is STOP or stopped.is_set():
                return
            frame, due = item
            chances = pipeline.segment(frame.image)
            if overlap:
                results.put((chances, frame, due))
            else:
                finish(chances, frame, due)

    def mapper():
        while (item := results.get()) is not STOP:
            if not errors:
                try:
                    finish(*item)
                except BaseException as error:
                    errors.append(error)
                    stopped.set()

    threads = [guarded(camera, end_of_camera), guarded(model, lambda: results.put(STOP)),
               guarded(mapper, lambda: None)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    report.dropped = box.dropped if newest_only else 0
    return report
