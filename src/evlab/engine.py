"""Turns frames into tracks, identities and events. Shared by every run mode."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from evlab.detection import Detector
from evlab.events import Event, EventFactory
from evlab.metrics import TrackView
from evlab.reid import CrossCameraMatcher, IdentityDecision, MatcherConfig, colour_feature
from evlab.tracking import Track, Tracker, TrackerConfig, TrackState
from evlab.types import Frame


class Engine:
    """Not thread-safe by design: one worker calls `process`, in order per camera."""

    def __init__(
        self,
        cameras: tuple[str, ...],
        detector_for: Callable[[str], Detector],
        events: EventFactory,
        tracker_config: TrackerConfig | None = None,
        matcher_config: MatcherConfig | None = None,
        feature_samples: int = 4,
    ) -> None:
        self.detectors = {c: detector_for(c) for c in cameras}
        self.trackers = {c: Tracker(c, tracker_config) for c in cameras}
        self.matcher = CrossCameraMatcher(matcher_config)
        self._events = events
        self._feature_samples = feature_samples
        self._samples: dict[str, list[np.ndarray]] = {}
        self._global_ids: dict[str, str] = {}

    def process(self, frame: Frame) -> list[Event]:
        tracker = self.trackers[frame.camera_id]
        detections = self.detectors[frame.camera_id].detect(frame)
        events = []
        for ordinal, decision in enumerate(tracker.update(frame.capture_ts, detections)):
            track_id = decision.track.track_id if decision.track else None
            events.append(
                self._events.make(
                    "tracking",
                    decision.kind,
                    frame.capture_ts,
                    frame.camera_id,
                    frame.seq,
                    track_id,
                    self._global_ids.get(track_id) if track_id else None,
                    decision.evidence,
                    ordinal,
                )
            )
            if decision.kind == "track_deleted":
                self._samples.pop(track_id, None)
                self._global_ids.pop(track_id, None)
        for expired in self.matcher.expire(frame.capture_ts):
            events.append(self._identity_event(frame, None, expired))
        # Refresh known identities first, so a newcomer is compared with current positions.
        for track in tracker.updated:
            if track.track_id in self._global_ids:
                self.matcher.touch(
                    self._global_ids[track.track_id],
                    frame.camera_id,
                    frame.capture_ts,
                    track.last_box,
                )
        for track in tracker.updated:
            if track.track_id not in self._global_ids:
                decision = self._identify(frame, track)
                if decision is not None:
                    events.append(self._identity_event(frame, track, decision))
        return events

    def _identify(self, frame: Frame, track: Track) -> IdentityDecision | None:
        """Decide once the track is confirmed and enough clear views have been averaged."""
        samples = self._samples.setdefault(track.track_id, [])
        feature = colour_feature(frame.image, track.last_box)
        if feature is not None:
            samples.append(feature)
        if track.state is not TrackState.CONFIRMED or len(samples) < self._feature_samples:
            return None
        live = {
            self._global_ids[t.track_id]
            for t in self.trackers[frame.camera_id].tracks
            if t.track_id in self._global_ids
        }
        decision = self.matcher.decide(
            camera_id=frame.camera_id,
            first_ts=track.first_ts,
            first_box=track.first_box,
            now=frame.capture_ts,
            box=track.last_box,
            feature=np.mean(samples, axis=0),
            live_in_camera=live,
        )
        self._global_ids[track.track_id] = decision.global_id
        del self._samples[track.track_id]
        return decision

    def _identity_event(
        self, frame: Frame, track: Track | None, decision: IdentityDecision
    ) -> Event:
        return self._events.make(
            "identity",
            decision.kind,
            frame.capture_ts,
            frame.camera_id,
            frame.seq,
            track.track_id if track else None,
            decision.global_id,
            decision.evidence,
        )

    def views(self, camera_id: str) -> list[TrackView]:
        return [
            TrackView(
                t.track_id,
                self._global_ids.get(t.track_id),
                t.last_box if t.state is TrackState.CONFIRMED else t.kalman.box,
                t.state.value,
            )
            for t in self.trackers[camera_id].tracks
            if t.state is not TrackState.TENTATIVE
        ]
