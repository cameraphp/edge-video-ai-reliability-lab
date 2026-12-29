"""Bounded per-camera queue. When it is full the oldest frame goes, and is counted."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from evlab.types import Frame


@dataclass(frozen=True)
class QueueStats:
    frames_in: int
    frames_out: int
    dropped: int
    queued: int
    max_depth: int

    @property
    def balanced(self) -> bool:
        return self.frames_in == self.frames_out + self.dropped + self.queued


class FairScheduler:
    """Picks the waiting camera that was served longest ago.

    Taking the oldest frame first looks fairer but is not. Once one queue overflows, dropping its
    oldest frame makes that queue look newer, so the other camera keeps winning and the first
    one starves.
    """

    def __init__(self, cameras: Iterable[str]) -> None:
        self._order = list(cameras)

    def pick(self, queues: Mapping[str, BoundedFrameQueue]) -> str | None:
        for camera in self._order:
            if len(queues[camera]):
                self._order.remove(camera)
                self._order.append(camera)
                return camera
        return None


class BoundedFrameQueue:
    """Live video favours fresh frames over complete ones, hence drop-oldest."""

    def __init__(self, maxlen: int) -> None:
        if maxlen < 1:
            raise ValueError("maxlen must be at least 1")
        self.maxlen = maxlen
        self._items: deque[tuple[Frame, float]] = deque()
        self._lock = threading.Lock()
        self._in = self._out = self._dropped = self._max_depth = 0

    def put(self, frame: Frame) -> Frame | None:
        """Add a frame. Returns the frame that was dropped to make room, if any."""
        with self._lock:
            evicted = None
            if len(self._items) >= self.maxlen:
                evicted, _ = self._items.popleft()
                self._dropped += 1
            self._items.append((frame, time.perf_counter()))
            self._in += 1
            self._max_depth = max(self._max_depth, len(self._items))
            return evicted

    def get(self) -> tuple[Frame, float] | None:
        """Return the oldest frame and its wall-clock enqueue time, or None when empty."""
        with self._lock:
            if not self._items:
                return None
            self._out += 1
            return self._items.popleft()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def stats(self) -> QueueStats:
        with self._lock:
            return QueueStats(self._in, self._out, self._dropped, len(self._items), self._max_depth)
