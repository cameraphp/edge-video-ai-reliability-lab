"""Frame sources, reconnect policy and the stream reader that ties them together."""

from __future__ import annotations

import os
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

import cv2

from evlab.clock import Clock
from evlab.scene import Scene
from evlab.types import Frame


class StreamDisconnected(Exception):
    """The source is unavailable, or was lost while reading."""


class EndOfStream(Exception):
    """A finite source has no more frames. This is not a failure."""


class FrameSource(Protocol):
    camera_id: str

    def open(self) -> None:
        """Connect, or raise StreamDisconnected."""

    def read(self) -> Frame | None:
        """Return the next frame, or None when no new frame is due yet."""

    def close(self) -> None: ...


class FaultKind(StrEnum):
    DISCONNECT = "disconnect"  # reads fail and the camera refuses connections
    STALL = "stall"  # connected, but no frames arrive
    FREEZE = "freeze"  # connected, but the same old frame keeps arriving


@dataclass(frozen=True)
class Fault:
    kind: FaultKind
    start: float
    end: float


class SyntheticSource:
    """A camera that draws its own frames and fails on schedule.

    After a disconnect, the first read returns the last frame from before the outage. Real
    decoders and relays can do this with a leftover buffer, and the reader must not accept it.
    """

    def __init__(
        self,
        scene: Scene,
        camera_id: str,
        clock: Clock,
        fps: float,
        duration: float,
        faults: tuple[Fault, ...] = (),
    ) -> None:
        self.camera_id = camera_id
        self._scene = scene
        self._clock = clock
        self._fps = fps
        self._last_index = round(duration * fps) - 1
        self._faults = faults
        self._previous: Frame | None = None
        self._replay_stale = False
        self._open = False

    def _fault(self) -> FaultKind | None:
        now = self._clock.now()
        return next((f.kind for f in self._faults if f.start <= now < f.end), None)

    def open(self) -> None:
        if self._fault() is FaultKind.DISCONNECT:
            raise StreamDisconnected("camera refused the connection")
        self._replay_stale = self._previous is not None
        self._open = True

    def read(self) -> Frame | None:
        fault = self._fault()
        if not self._open or fault is FaultKind.DISCONNECT:
            self._open = False
            raise StreamDisconnected("connection lost")
        if self._replay_stale:
            self._replay_stale = False
            return self._previous
        if fault is FaultKind.STALL:
            return None
        if fault is FaultKind.FREEZE:
            return self._previous
        index = int(self._clock.now() * self._fps + 1e-6)
        if index > self._last_index:
            raise EndOfStream
        if self._previous is not None and index <= self._previous.seq:
            return None
        ts = index / self._fps
        image = self._scene.render(self.camera_id, index, ts)
        self._previous = Frame(self.camera_id, index, ts, image)
        return self._previous

    def close(self) -> None:
        self._open = False


class OpenCVSource:
    """A video file or RTSP URL read through OpenCV's bundled FFmpeg.

    `read` blocks inside native code, so a silent network stream is bounded by the read timeout
    passed to FFmpeg rather than by the reader's own watchdog. Network frames are stamped on
    arrival; a camera that keeps re-sending a frozen picture is therefore not detected here.
    """

    def __init__(self, camera_id: str, url: str, clock: Clock, timeout_s: float = 5.0) -> None:
        self.camera_id = camera_id
        self._url = url
        self._clock = clock
        self._timeout_ms = int(timeout_s * 1000)
        self._is_network = "://" in url
        self._capture: cv2.VideoCapture | None = None
        self._seq = -1
        self._fps = 0.0

    def open(self) -> None:
        self.close()
        params: list[int] = []
        if self._is_network:
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
            params = [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                self._timeout_ms,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                self._timeout_ms,
            ]
        capture = cv2.VideoCapture(self._url, cv2.CAP_FFMPEG, params)
        if not capture.isOpened():
            capture.release()
            raise StreamDisconnected("could not open the stream")
        self._capture = capture
        self._fps = capture.get(cv2.CAP_PROP_FPS) or 25.0

    def read(self) -> Frame | None:
        if self._capture is None:
            raise StreamDisconnected("not connected")
        ok, image = self._capture.read()
        if not ok:
            self.close()
            if self._is_network:
                raise StreamDisconnected("read failed or timed out")
            raise EndOfStream
        self._seq += 1
        ts = self._clock.now() if self._is_network else self._seq / self._fps
        return Frame(self.camera_id, self._seq, ts, image)

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


@dataclass
class Backoff:
    """Capped exponential backoff with jitter. No returned delay ever exceeds `cap`."""

    base: float = 0.25
    factor: float = 2.0
    cap: float = 1.0
    seed: int = 0
    attempt: int = 0
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def next_delay(self) -> float:
        # Clamp the exponent so a very long outage cannot overflow the float.
        ceiling = min(self.cap, self.base * self.factor ** min(self.attempt, 32))
        self.attempt += 1
        return ceiling * self._rng.uniform(0.5, 1.0)

    def reset(self) -> None:
        self.attempt = 0


@dataclass
class IngestStats:
    frames_accepted: int = 0
    stale_rejected: int = 0
    disconnects: int = 0
    watchdog_trips: int = 0
    failed_attempts: int = 0
    reconnects: int = 0
    max_backoff_s: float = 0.0
    downtime_s: float = 0.0


Listener = Callable[[str, float, dict[str, Any]], None]


class StreamReader:
    """Polls one source, hides its failures, and only ever returns new frames.

    A reconnect counts only once a fresh frame arrives. An accepted TCP connection that then
    delivers nothing, or only old frames, keeps backing off.
    """

    def __init__(
        self,
        source: FrameSource,
        clock: Clock,
        backoff: Backoff | None = None,
        stall_timeout: float = 1.0,
        listener: Listener | None = None,
    ) -> None:
        self.source = source
        self.stats = IngestStats()
        self.ended = False
        self.connected = False
        self._clock = clock
        self._backoff = backoff or Backoff()
        self._stall_timeout = stall_timeout
        self._listener = listener
        self._next_attempt = float("-inf")
        self._last_progress = clock.now()
        self._last_ts: float | None = None
        self._lost_since: float | None = None

    def poll(self) -> Frame | None:
        if self.ended:
            return None
        if not self.connected and not self._try_open():
            return None
        try:
            frame = self.source.read()
        except EndOfStream:
            self.ended = True
            self.source.close()
            return None
        except StreamDisconnected as error:
            self._lose(str(error))
            return None

        now = self._clock.now()
        if frame is not None:
            if self._last_ts is None or frame.capture_ts > self._last_ts:
                return self._accept(frame, now)
            self.stats.stale_rejected += 1
            self._emit(
                "stale_frame_rejected",
                now,
                {"frame_ts": round(frame.capture_ts, 4), "newest_ts": round(self._last_ts, 4)},
            )
        # Old frames are not progress, so a frozen camera also trips the watchdog.
        if now - self._last_progress > self._stall_timeout:
            self.stats.watchdog_trips += 1
            self._lose("watchdog: no new frame", watchdog=True)
        return None

    def _try_open(self) -> bool:
        if self._clock.now() < self._next_attempt:
            return False
        try:
            self.source.open()
        except StreamDisconnected:
            self.stats.failed_attempts += 1
            self._schedule()
            return False
        self.connected = True
        self._last_progress = self._clock.now()
        return True

    def _accept(self, frame: Frame, now: float) -> Frame:
        if self._lost_since is not None and self._last_ts is not None:
            downtime = now - self._lost_since
            self.stats.reconnects += 1
            self.stats.downtime_s += downtime
            self._emit(
                "stream_reconnected",
                now,
                {"downtime_s": round(downtime, 4), "retries": self._backoff.attempt},
            )
        self._lost_since = None
        self._backoff.reset()
        self._last_ts = frame.capture_ts
        self._last_progress = now
        self.stats.frames_accepted += 1
        return frame

    def _lose(self, reason: str, watchdog: bool = False) -> None:
        now = self._clock.now()
        self.source.close()
        self.connected = False
        self.stats.disconnects += 1
        if self._lost_since is None:
            self._lost_since = now
        delay = self._schedule()
        self._emit(
            "stream_disconnected",
            now,
            {"reason": reason, "watchdog": watchdog, "retry_in_s": round(delay, 4)},
        )

    def _schedule(self) -> float:
        delay = self._backoff.next_delay()
        self.stats.max_backoff_s = max(self.stats.max_backoff_s, delay)
        self._next_attempt = self._clock.now() + delay
        return delay

    def _emit(self, kind: str, ts: float, evidence: dict[str, Any]) -> None:
        if self._listener is not None:
            self._listener(kind, ts, evidence)
