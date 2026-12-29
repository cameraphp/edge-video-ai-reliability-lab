"""Cross-camera matching from colour histograms, gated by camera layout and travel time.

This is a hand-made appearance feature, not a trained re-identification model. It can tell an
orange box from a blue one. It cannot tell two orange boxes apart, and says so by returning
"no_match" with the reason "ambiguous".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from evlab.scene import WIDTH
from evlab.types import Box, center

HUE_BINS, SAT_BINS = 18, 4


def colour_feature(image: np.ndarray, box: Box) -> np.ndarray | None:
    """Normalised hue/saturation histogram of the box centre.

    Returns None for boxes that are tiny or cut off by the image edge, because a partial view
    is poor evidence.
    """
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    if x1 < 2 or y1 < 2 or x2 > width - 2 or y2 > height - 2:
        return None
    dx, dy = (x2 - x1) * 0.15, (y2 - y1) * 0.15
    crop = image[int(y1 + dy) : int(y2 - dy), int(x1 + dx) : int(x2 - dx)]
    if crop.shape[0] < 6 or crop.shape[1] < 6:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [HUE_BINS, SAT_BINS], [0, 180, 0, 256])
    hist = hist.reshape(HUE_BINS, SAT_BINS)
    # Hue is circular. Light smoothing stops a small colour shift from crossing a hard bin edge.
    hist = 0.5 * hist + 0.25 * np.roll(hist, 1, axis=0) + 0.25 * np.roll(hist, -1, axis=0)
    return (hist / hist.sum()).ravel()


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Bhattacharyya coefficient: 1.0 for identical histograms, 0.0 for no overlap."""
    return float(np.sum(np.sqrt(a * b)))


def zone(box: Box, width: int = WIDTH) -> str:
    x = center(box)[0] / width
    return "left" if x < 0.35 else "right" if x > 0.65 else "middle"


@dataclass(frozen=True)
class Route:
    """An allowed way to get from one view to another. A zone of None accepts any position."""

    source: str
    target: str
    min_s: float
    max_s: float
    exit_zone: str | None = None
    entry_zone: str | None = None


DEFAULT_ROUTES = (
    Route("A", "B", 0.5, 4.0, exit_zone="right", entry_zone="left"),
    Route("B", "A", 0.5, 4.0, exit_zone="left", entry_zone="right"),
    # Same camera again, for example after an outage that outlived the local tracks.
    Route("A", "A", 0.0, 4.0),
    Route("B", "B", 0.0, 4.0),
)


@dataclass(frozen=True)
class MatcherConfig:
    min_similarity: float = 0.75
    min_margin: float = 0.08
    expiry_s: float = 8.0
    routes: tuple[Route, ...] = DEFAULT_ROUTES


@dataclass
class Identity:
    global_id: str
    camera_id: str
    last_ts: float
    last_box: Box
    feature: np.ndarray = field(repr=False)


@dataclass(frozen=True)
class IdentityDecision:
    kind: str  # identity_matched, identity_no_match or identity_expired
    global_id: str
    evidence: dict[str, Any]


class CrossCameraMatcher:
    """Gives each confirmed local track a global identity, or a new one when unsure.

    New tracks are decided one at a time in arrival order, not jointly.
    """

    def __init__(self, config: MatcherConfig | None = None) -> None:
        self.config = config or MatcherConfig()
        self.identities: dict[str, Identity] = {}
        self._next_id = 1

    def expire(self, now: float) -> list[IdentityDecision]:
        expired = [i for i in self.identities.values() if now - i.last_ts > self.config.expiry_s]
        decisions = []
        for identity in expired:
            del self.identities[identity.global_id]
            evidence = {
                "unseen_s": round(now - identity.last_ts, 4),
                "expiry_s": self.config.expiry_s,
                "last_camera": identity.camera_id,
            }
            decisions.append(IdentityDecision("identity_expired", identity.global_id, evidence))
        return decisions

    def touch(self, global_id: str, camera_id: str, ts: float, box: Box) -> None:
        identity = self.identities.get(global_id)
        if identity is not None and ts >= identity.last_ts:
            identity.camera_id, identity.last_ts, identity.last_box = camera_id, ts, box

    def decide(
        self,
        camera_id: str,
        first_ts: float,
        first_box: Box,
        now: float,
        box: Box,
        feature: np.ndarray,
        live_in_camera: set[str],
    ) -> IdentityDecision:
        """`live_in_camera` holds global IDs already carried by another track in this camera."""
        candidates = []
        for identity in self.identities.values():
            entry: dict[str, Any] = {
                "global_id": identity.global_id,
                "from_camera": identity.camera_id,
                "gap_s": round(first_ts - identity.last_ts, 4),
                "similarity": round(similarity(identity.feature, feature), 4),
            }
            entry["rejected"] = self._gate(identity, camera_id, first_ts, first_box, live_in_camera)
            candidates.append(entry)
        candidates.sort(key=lambda c: (-c["similarity"], c["global_id"]))

        reachable = [c for c in candidates if c["rejected"] is None]
        best = reachable[0] if reachable else None
        runner_up = reachable[1] if len(reachable) > 1 else None
        margin = best["similarity"] - runner_up["similarity"] if best and runner_up else None

        if best is None:
            reason = "no_reachable_candidate"
        elif best["similarity"] < self.config.min_similarity:
            reason = "weak_evidence"
        elif margin is not None and margin < self.config.min_margin:
            reason = "ambiguous"
        else:
            reason = "accepted"

        for entry in reachable:
            if reason == "accepted" and entry is best:
                continue
            if entry["similarity"] < self.config.min_similarity:
                entry["rejected"] = "low_similarity"
            else:
                entry["rejected"] = "too_close_to_call" if reason == "ambiguous" else "not_best"

        evidence: dict[str, Any] = {
            "reason": reason,
            "min_similarity": self.config.min_similarity,
            "min_margin": self.config.min_margin,
            "margin": None if margin is None else round(margin, 4),
            "candidates": candidates,
        }
        if reason == "accepted":
            global_id = best["global_id"]
            identity = self.identities[global_id]
            evidence |= {
                "similarity": best["similarity"],
                "gap_s": best["gap_s"],
                "from_camera": best["from_camera"],
            }
            identity.feature = 0.5 * identity.feature + 0.5 * feature
            identity.camera_id, identity.last_ts, identity.last_box = camera_id, now, box
            return IdentityDecision("identity_matched", global_id, evidence)

        global_id = f"G{self._next_id}"
        self._next_id += 1
        self.identities[global_id] = Identity(global_id, camera_id, now, box, feature)
        return IdentityDecision("identity_no_match", global_id, evidence)

    def _gate(
        self,
        identity: Identity,
        camera_id: str,
        first_ts: float,
        first_box: Box,
        live_in_camera: set[str],
    ) -> str | None:
        """Return why this identity cannot be the new track, or None if it could be."""
        if identity.global_id in live_in_camera:
            return "already_live_in_camera"
        gap = first_ts - identity.last_ts
        if gap > self.config.expiry_s:
            return "expired"
        routes = [
            r
            for r in self.config.routes
            if r.source == identity.camera_id and r.target == camera_id
        ]
        if not routes:
            return "no_route"
        in_time = [r for r in routes if r.min_s <= gap <= r.max_s]
        if not in_time:
            return "outside_time_window"
        exit_zone, entry_zone = zone(identity.last_box), zone(first_box)
        if not any(
            r.exit_zone in (None, exit_zone) and r.entry_zone in (None, entry_zone) for r in in_time
        ):
            return "wrong_exit_or_entry_zone"
        return None
