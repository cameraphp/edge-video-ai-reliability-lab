"""Latency percentiles and identity accuracy against synthetic ground truth."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from evlab.scene import TruthBox
from evlab.types import Box, iou


def percentiles_ms(seconds: list[float]) -> dict[str, float | None]:
    if not seconds:
        return {"p50_ms": None, "p95_ms": None}
    p50, p95 = np.percentile(np.array(seconds) * 1000, [50, 95])
    return {"p50_ms": round(float(p50), 2), "p95_ms": round(float(p95), 2)}


@dataclass(frozen=True)
class TrackView:
    """What the rest of the system may see of one confirmed track."""

    track_id: str
    global_id: str | None
    box: Box
    state: str


@dataclass
class IdentityScore:
    """Counts identity changes per true object.

    A new local ID straight after a gap longer than the tracker's limit is counted as a
    restart, not a switch, because the old track had correctly been deleted. Global IDs get no
    such allowance: they are expected to survive the gap.
    """

    max_lost_s: float
    min_iou: float = 0.3
    min_visible: float = 0.6
    visible: int = 0
    tracked: int = 0
    local_switches: int = 0
    local_restarts: int = 0
    global_switches: int = 0
    global_ids: dict[str, list[str]] = field(default_factory=dict)
    _local: dict[tuple[str, str], tuple[str, float]] = field(default_factory=dict)
    _global: dict[str, str] = field(default_factory=dict)

    def observe(
        self, camera_id: str, ts: float, truth: list[TruthBox], tracks: list[TrackView]
    ) -> None:
        clear = [t for t in truth if t.visible_fraction >= self.min_visible]
        live = [t for t in tracks if t.state == "confirmed"]
        self.visible += len(clear)
        if not clear or not live:
            return
        overlaps = np.array([[iou(t.box, k.box) for k in live] for t in clear])
        for row, col in zip(*linear_sum_assignment(-overlaps), strict=True):
            if overlaps[row, col] < self.min_iou:
                continue
            self.tracked += 1
            self._record(camera_id, ts, clear[row].object_id, live[col])

    def _record(self, camera_id: str, ts: float, object_id: str, track: TrackView) -> None:
        key = (camera_id, object_id)
        if key in self._local and self._local[key][0] != track.track_id:
            if ts - self._local[key][1] > self.max_lost_s:
                self.local_restarts += 1
            else:
                self.local_switches += 1
        self._local[key] = (track.track_id, ts)
        if track.global_id is None:
            return
        seen = self.global_ids.setdefault(object_id, [])
        if track.global_id not in seen:
            seen.append(track.global_id)
        if self._global.get(object_id, track.global_id) != track.global_id:
            self.global_switches += 1
        self._global[object_id] = track.global_id
