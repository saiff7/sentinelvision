"""Bounded frame queue. When full, the oldest frame is discarded so latency never grows."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime

import numpy as np


@dataclass
class Frame:
    camera_id: int
    image: np.ndarray
    captured_at: datetime  # wall-clock time the frame was read
    seq: int
    media_pos_ms: float | None = None  # position within a file source


@dataclass
class QueueStats:
    put: int = 0
    taken: int = 0
    dropped: int = 0
    high_water: int = 0


class FrameQueue:
    def __init__(self, maxsize: int = 2, notify: threading.Event | None = None):
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.maxsize = maxsize
        self._dq: deque[Frame] = deque()
        self._cv = threading.Condition()
        self._notify = notify
        self.stats = QueueStats()

    def put(self, frame: Frame, block: bool = False, stop: threading.Event | None = None) -> None:
        """Insert a frame. Non-blocking mode drops the oldest frame when full.

        Blocking mode (used for faster-than-real-time file analysis) waits for space.
        """
        with self._cv:
            if block:
                while len(self._dq) >= self.maxsize:
                    if stop is not None and stop.is_set():
                        return
                    self._cv.wait(timeout=0.1)
            elif len(self._dq) >= self.maxsize:
                self._dq.popleft()
                self.stats.dropped += 1
            self._dq.append(frame)
            self.stats.put += 1
            self.stats.high_water = max(self.stats.high_water, len(self._dq))
        if self._notify is not None:
            self._notify.set()

    def get_nowait(self) -> Frame | None:
        with self._cv:
            if not self._dq:
                return None
            f = self._dq.popleft()
            self.stats.taken += 1
            self._cv.notify_all()
            return f

    def clear(self) -> None:
        with self._cv:
            self._dq.clear()
            self._cv.notify_all()

    def __len__(self) -> int:
        with self._cv:
            return len(self._dq)
