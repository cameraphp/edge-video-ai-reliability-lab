"""Clocks. Everything time-dependent takes one, so tests never need a real sleep."""

from __future__ import annotations

import time
from typing import Protocol


class Clock(Protocol):
    def now(self) -> float: ...


class LogicalClock:
    """Time moves only when the caller says so."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = start

    def now(self) -> float:
        return self._now

    def set(self, value: float) -> None:
        if value < self._now:
            raise ValueError("logical time cannot go backwards")
        self._now = value

    def advance(self, seconds: float) -> None:
        self.set(self._now + seconds)


class WallClock:
    def now(self) -> float:
        return time.monotonic()
