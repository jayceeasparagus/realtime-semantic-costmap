"""The newest-frame slot: a box that holds only the latest camera frame.

The camera thread calls put() and the model thread calls get().
"""

import threading

EMPTY = object()  # marks an empty box, so that any value can be a frame


class NewestFrameSlot:
    def __init__(self):
        self.dropped = 0  # frames replaced before anyone read them
        self.box = EMPTY
        self.condition = threading.Condition()  # a lock, plus sleep and wake

    def put(self, frame):
        """Store the newest frame, replacing an unread one. Never waits for the reader to finish."""
        with self.condition:
            if self.box is not EMPTY:
                self.dropped += 1
            self.box = frame
            self.condition.notify()

    def get(self):
        """Take the frame and leave the box empty. Sleep while there is no frame."""
        with self.condition:
            # `while`, not `if`: a thread can wake up when there is still no frame.
            while self.box is EMPTY:
                self.condition.wait()  # gives up the lock while asleep
            frame, self.box = self.box, EMPTY
            return frame
