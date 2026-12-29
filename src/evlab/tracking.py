"""Per-camera tracker: constant-velocity Kalman prediction plus Hungarian assignment."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from evlab.types import Box, Detection, iou, rounded


class TrackState(StrEnum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    DELETED = "deleted"


@dataclass(frozen=True)
class TrackerConfig:
    min_iou: float = 0.15
    duplicate_iou: float = 0.5
    confirm_hits: int = 3
    max_lost_s: float = 1.0


class KalmanBox:
    """State is centre x/y, width, height, and centre velocity in pixels per second."""

    _MEASURE = np.eye(4, 6)
    _MEASUREMENT_NOISE = np.diag([4.0, 4.0, 9.0, 9.0])

    def __init__(self, box: Box) -> None:
        self.x = np.concatenate([_to_measurement(box), [0.0, 0.0]])
        self.p = np.diag([4.0, 4.0, 9.0, 9.0, 1e4, 1e4])

    def predict(self, dt: float) -> None:
        f = np.eye(6)
        f[0, 4] = f[1, 5] = dt
        self.x = f @ self.x
        self.p = f @ self.p @ f.T + np.diag([4.0, 4.0, 20.0, 20.0, 400.0, 400.0]) * dt

    def update(self, box: Box) -> None:
        h = self._MEASURE
        s = h @ self.p @ h.T + self._MEASUREMENT_NOISE
        gain = np.linalg.solve(s, h @ self.p).T
        self.x = self.x + gain @ (_to_measurement(box) - h @ self.x)
        self.p = (np.eye(6) - gain @ h) @ self.p

    @property
    def box(self) -> Box:
        cx, cy = self.x[0], self.x[1]
        w, h = max(self.x[2], 1.0), max(self.x[3], 1.0)
        return float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2)


def _to_measurement(box: Box) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])


@dataclass(eq=False)
class Track:
    track_id: str
    camera_id: str
    first_ts: float
    first_box: Box
    last_ts: float
    last_box: Box
    kalman: KalmanBox = field(repr=False)
    state: TrackState = TrackState.TENTATIVE
    hits: int = 1


@dataclass(frozen=True)
class TrackDecision:
    kind: str
    track: Track | None  # None for a suppressed duplicate, which never becomes a track
    evidence: dict[str, Any]


class Tracker:
    """Local IDs are per camera and are never reused."""

    def __init__(self, camera_id: str, config: TrackerConfig | None = None) -> None:
        self.camera_id = camera_id
        self.config = config or TrackerConfig()
        self.tracks: list[Track] = []
        self.updated: list[Track] = []  # tracks that matched a detection in the last update
        self._next_id = 1
        self._last_ts: float | None = None

    def update(self, ts: float, detections: list[Detection]) -> list[TrackDecision]:
        if self._last_ts is not None and ts <= self._last_ts:
            raise ValueError("frames must arrive in time order")
        dt = 0.0 if self._last_ts is None else ts - self._last_ts
        self._last_ts = ts
        self.updated = []

        # Expire by elapsed time before matching. After an outage, an old prediction must not
        # claim whatever happens to be standing in its place.
        decisions = self._expire(ts)
        for track in self.tracks:
            track.kalman.predict(dt)

        kept, duplicates = self._suppress_duplicates(detections)
        for duplicate, overlap in duplicates:
            decisions.append(
                TrackDecision(
                    "duplicate_detection_suppressed",
                    None,
                    {"box": rounded(duplicate.box), "iou": round(overlap, 3)},
                )
            )

        # Established tracks choose first, so a newcomer cannot take their detection.
        settled = [t for t in self.tracks if t.state is not TrackState.TENTATIVE]
        tentative = [t for t in self.tracks if t.state is TrackState.TENTATIVE]
        remaining = self._associate(settled, kept, ts, decisions)
        remaining = self._associate(tentative, remaining, ts, decisions)

        for track in self.tracks:
            if track in self.updated:
                continue
            if track.state is TrackState.TENTATIVE:
                decisions.append(self._delete(track, "missed_before_confirmation", ts))
            elif track.state is TrackState.CONFIRMED:
                track.state = TrackState.LOST
                evidence = {"predicted_box": rounded(track.kalman.box), "hits": track.hits}
                decisions.append(TrackDecision("track_lost", track, evidence))

        for detection in remaining:
            decisions.append(self._start(ts, detection))
        self.tracks = [t for t in self.tracks if t.state is not TrackState.DELETED]
        return decisions

    def _expire(self, ts: float) -> list[TrackDecision]:
        stale = [t for t in self.tracks if ts - t.last_ts > self.config.max_lost_s]
        decisions = [self._delete(t, "not_seen_within_limit", ts) for t in stale]
        self.tracks = [t for t in self.tracks if t.state is not TrackState.DELETED]
        return decisions

    def _suppress_duplicates(
        self, detections: list[Detection]
    ) -> tuple[list[Detection], list[tuple[Detection, float]]]:
        kept: list[Detection] = []
        duplicates: list[tuple[Detection, float]] = []
        for detection in sorted(detections, key=lambda d: (-d.score, d.box)):
            overlap = max((iou(detection.box, k.box) for k in kept), default=0.0)
            if overlap > self.config.duplicate_iou:
                duplicates.append((detection, overlap))
            else:
                kept.append(detection)
        return kept, duplicates

    def _associate(
        self,
        tracks: list[Track],
        detections: list[Detection],
        ts: float,
        decisions: list[TrackDecision],
    ) -> list[Detection]:
        if not tracks or not detections:
            return detections
        overlaps = np.array([[iou(t.kalman.box, d.box) for d in detections] for t in tracks])
        taken = set()
        for row, col in zip(*linear_sum_assignment(-overlaps), strict=True):
            if overlaps[row, col] < self.config.min_iou:
                continue
            taken.add(int(col))
            decision = self._match(tracks[row], detections[col], float(overlaps[row, col]), ts)
            if decision is not None:
                decisions.append(decision)
        return [d for i, d in enumerate(detections) if i not in taken]

    def _match(
        self, track: Track, detection: Detection, overlap: float, ts: float
    ) -> TrackDecision | None:
        evidence = {
            "iou": round(overlap, 3),
            "min_iou": self.config.min_iou,
            "score": round(detection.score, 3),
            "box": rounded(detection.box),
        }
        gap = ts - track.last_ts
        track.kalman.update(detection.box)
        track.last_box, track.last_ts = detection.box, ts
        track.hits += 1
        self.updated.append(track)
        if track.state is TrackState.LOST:
            track.state = TrackState.CONFIRMED
            return TrackDecision("track_recovered", track, evidence | {"gap_s": round(gap, 4)})
        if track.state is TrackState.TENTATIVE and track.hits >= self.config.confirm_hits:
            track.state = TrackState.CONFIRMED
            return TrackDecision("track_confirmed", track, evidence | {"hits": track.hits})
        return None

    def _start(self, ts: float, detection: Detection) -> TrackDecision:
        track = Track(
            track_id=f"{self.camera_id}-{self._next_id}",
            camera_id=self.camera_id,
            first_ts=ts,
            first_box=detection.box,
            last_ts=ts,
            last_box=detection.box,
            kalman=KalmanBox(detection.box),
        )
        self._next_id += 1
        self.tracks.append(track)
        self.updated.append(track)
        evidence = {"box": rounded(detection.box), "score": round(detection.score, 3)}
        return TrackDecision("track_started", track, evidence)

    def _delete(self, track: Track, reason: str, ts: float) -> TrackDecision:
        track.state = TrackState.DELETED
        evidence = {
            "reason": reason,
            "hits": track.hits,
            "unseen_s": round(ts - track.last_ts, 4),
            "max_lost_s": self.config.max_lost_s,
        }
        return TrackDecision("track_deleted", track, evidence)
