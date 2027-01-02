"""Says when the map is too old to trust.

If the model freezes, the last map still looks normal. The watchdog checks how old
the map's camera frame is, so it catches a stage that stopped and one that is only
far behind. It does not decide what to do: a robot would stop or slow down.

It runs in the same process, so it cannot catch the whole program freezing.
"""

import math
import threading
import time
from collections import deque


class Watchdog:
    """Use as `with Watchdog(0.3) as dog:`, or call start() and stop().

    The map counts as stale until the first good one.
    """

    def __init__(self, limit, on_change=None):
        self.limit, self.on_change = limit, on_change  # seconds; on_change(fresh)
        self.events = deque(maxlen=1000)  # (time, fresh) for the latest changes
        self._arrival = -math.inf  # when the newest mapped frame arrived
        self._closed, self._error = False, None
        self._condition = threading.Condition()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def feed(self, arrival):
        """Call after each map update, with the time its camera frame arrived."""
        with self._condition:
            self._arrival = max(self._arrival, arrival)
            self._condition.notify()

    def fresh(self):
        """Checked at the moment of the call, so it is right even if the thread is late."""
        with self._condition:
            return self._time_left() > 0

    def _time_left(self):
        return self._arrival + self.limit - time.perf_counter()

    def _watch(self):
        reported = False
        while True:
            with self._condition:
                # Sleep until something changes: a new map, or the current one expiring.
                while not self._closed and (self._time_left() > 0) == reported:
                    self._condition.wait(max(0, self._time_left()) if reported else None)
                if self._closed:
                    return
                reported = not reported
                self.events.append((time.perf_counter(), reported))
            # Outside the lock, so the callback can use the watchdog and never blocks feed().
            if self.on_change:
                try:
                    self.on_change(reported)
                except Exception as error:  # keep watching, and raise it at the end
                    self._error = self._error or error

    def start(self):
        self._thread.start()

    def stop(self):
        """Stop watching. Raises the first error from on_change, if there was one."""
        with self._condition:
            self._closed = True
            self._condition.notify()
        self._thread.join()
        if self._error:
            raise self._error

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, kind, *_):
        try:
            self.stop()
        except Exception:
            if kind is None:  # do not hide an error that is already on its way
                raise
