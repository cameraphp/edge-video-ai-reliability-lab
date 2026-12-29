"""Scenario mode: single-threaded, on a logical clock, so a seed fully determines the decisions."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2

from evlab import __version__
from evlab.clock import LogicalClock
from evlab.detection import Detector, MockDetector, OpenCVMotionDetector
from evlab.engine import Engine
from evlab.events import Event, EventFactory, _digest
from evlab.ingest import Backoff, Fault, FaultKind, StreamReader, SyntheticSource
from evlab.metrics import IdentityScore, TrackView, percentiles_ms
from evlab.pipeline import BoundedFrameQueue, FairScheduler
from evlab.reid import MatcherConfig
from evlab.scene import Scene, two_camera_handoff
from evlab.tracking import TrackerConfig

SCENARIOS = ("two-camera-handoff",)


@dataclass(frozen=True)
class ScenarioConfig:
    scenario: str = "two-camera-handoff"
    seed: int = 7
    detector: str = "opencv"
    fps: float = 15.0
    duration_s: float = 16.0
    outage_camera: str = "B"
    outage: tuple[float, float] = (9.0, 11.0)
    # While slowed down, the worker handles fewer frames per tick than the cameras deliver.
    slowdown: tuple[float, float] = (12.0, 14.0)
    normal_capacity: int = 4
    slow_capacity: int = 1
    queue_size: int = 4
    stall_timeout_s: float = 1.0
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    matcher: MatcherConfig = field(default_factory=MatcherConfig)

    @property
    def run_key(self) -> str:
        fingerprint = _digest(__version__, asdict(self))[:8]
        return f"{self.scenario}-seed{self.seed}-{self.detector}-{fingerprint}"


@dataclass(frozen=True)
class CameraSnapshot:
    seq: int | None
    ts: float | None
    connected: bool
    queue_depth: int
    tracks: tuple[TrackView, ...]


@dataclass(frozen=True)
class Snapshot:
    now: float
    cameras: dict[str, CameraSnapshot]


@dataclass
class ScenarioResult:
    config: ScenarioConfig
    scene: Scene
    events: list[Event]
    metrics: dict[str, Any]
    timeline: list[Snapshot]
    checks: dict[str, bool]

    @property
    def decisions(self) -> list[Event]:
        return [e for e in self.events if e.is_decision]


def build_detector(kind: str, scene: Scene) -> Detector:
    if kind == "mock":
        return MockDetector(scene.truth, seed=scene.seed)
    if kind == "opencv":
        return OpenCVMotionDetector()
    raise ValueError(f"unknown detector: {kind}")


def run_scenario(config: ScenarioConfig) -> ScenarioResult:
    if config.scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario: {config.scenario}")
    cv2.setNumThreads(1)
    scene = two_camera_handoff(config.seed)
    clock = LogicalClock()
    factory = EventFactory(config.run_key)
    events: list[Event] = []
    engine = Engine(
        scene.cameras,
        lambda _camera: build_detector(config.detector, scene),
        factory,
        config.tracker,
        config.matcher,
    )

    readers: dict[str, StreamReader] = {}
    queues: dict[str, BoundedFrameQueue] = {}
    for index, camera in enumerate(scene.cameras):
        faults = ()
        if camera == config.outage_camera:
            faults = (Fault(FaultKind.DISCONNECT, *config.outage),)
        source = SyntheticSource(scene, camera, clock, config.fps, config.duration_s, faults)

        def listener(kind: str, ts: float, evidence: dict[str, Any], camera: str = camera) -> None:
            events.append(factory.make("stream", kind, ts, camera, evidence=evidence))

        readers[camera] = StreamReader(
            source,
            clock,
            Backoff(seed=config.seed * 100 + index),
            config.stall_timeout_s,
            listener,
        )
        queues[camera] = BoundedFrameQueue(config.queue_size)

    scheduler = FairScheduler(scene.cameras)
    score = IdentityScore(max_lost_s=config.tracker.max_lost_s)
    logical_latency: list[float] = []
    work_time: list[float] = []
    last_frame: dict[str, tuple[int, float]] = {}
    timeline: list[Snapshot] = []

    tick = 0
    while not all(r.ended for r in readers.values()) or any(len(q) for q in queues.values()):
        clock.set(tick / config.fps)
        now = clock.now()
        for camera, reader in readers.items():
            frame = reader.poll()
            if frame is not None:
                queues[camera].put(frame)

        slow = config.slowdown[0] <= now < config.slowdown[1]
        for _ in range(config.slow_capacity if slow else config.normal_capacity):
            camera = scheduler.pick(queues)
            if camera is None:
                break
            frame, _ = queues[camera].get()
            started = time.perf_counter()
            events.extend(engine.process(frame))
            work_time.append(time.perf_counter() - started)
            logical_latency.append(now - frame.capture_ts)
            last_frame[camera] = (frame.seq, frame.capture_ts)
            score.observe(
                camera,
                frame.capture_ts,
                scene.truth(camera, frame.capture_ts),
                engine.views(camera),
            )
        timeline.append(
            Snapshot(
                now,
                {
                    c: CameraSnapshot(
                        *last_frame.get(c, (None, None)),
                        connected=readers[c].connected or readers[c].ended,
                        queue_depth=len(queues[c]),
                        tracks=tuple(engine.views(c)),
                    )
                    for c in scene.cameras
                },
            )
        )
        tick += 1

    metrics = _metrics(config, readers, queues, score, logical_latency, work_time, events)
    return ScenarioResult(
        config, scene, events, metrics, timeline, _checks(config, scene, readers, queues, score)
    )


def _metrics(
    config: ScenarioConfig,
    readers: dict[str, StreamReader],
    queues: dict[str, BoundedFrameQueue],
    score: IdentityScore,
    logical_latency: list[float],
    work_time: list[float],
    events: list[Event],
) -> dict[str, Any]:
    kinds: dict[str, int] = {}
    for event in events:
        kinds[event.kind] = kinds.get(event.kind, 0) + 1
    cameras = {}
    for camera, reader in readers.items():
        queue, ingest = queues[camera].stats(), reader.stats
        cameras[camera] = {
            "frames_in": queue.frames_in,
            "frames_processed": queue.frames_out,
            "frames_dropped": queue.dropped,
            "frames_still_queued": queue.queued,
            "max_queue_depth": queue.max_depth,
            "stale_frames_rejected": ingest.stale_rejected,
            "disconnects": ingest.disconnects,
            "reconnects": ingest.reconnects,
            "failed_connection_attempts": ingest.failed_attempts,
            "max_backoff_s": round(ingest.max_backoff_s, 3),
            "downtime_s": round(ingest.downtime_s, 3),
        }
    return {
        "run_key": config.run_key,
        "scenario": config.scenario,
        "seed": config.seed,
        "detector": config.detector,
        "input_fps": config.fps,
        "duration_s": config.duration_s,
        "cameras": cameras,
        "logical_queue_latency": percentiles_ms(logical_latency),
        "wall_clock": {
            "note": "Measured on this machine. Varies between runs.",
            "processing_fps": round(len(work_time) / sum(work_time), 1),
            "processing_latency": percentiles_ms(work_time),
        },
        "identity": {
            "visible_object_frames": score.visible,
            "tracked_object_frames": score.tracked,
            "tracked_fraction": round(score.tracked / score.visible, 4),
            "local_id_switches": score.local_switches,
            "local_restarts_after_gap": score.local_restarts,
            "global_id_switches": score.global_switches,
            "global_ids_by_object": dict(sorted(score.global_ids.items())),
        },
        "events_by_kind": dict(sorted(kinds.items())),
    }


def _checks(
    config: ScenarioConfig,
    scene: Scene,
    readers: dict[str, StreamReader],
    queues: dict[str, BoundedFrameQueue],
    score: IdentityScore,
) -> dict[str, bool]:
    ids = score.global_ids
    movers = [o.object_id for o in scene.objects if len({g.camera_id for g in o.legs}) > 1]
    others = [o.object_id for o in scene.objects if o.object_id not in movers]
    return {
        "each moving object kept one global ID across both cameras": all(
            len(ids.get(o, [])) == 1 and {(c, o) for c in scene.cameras} <= set(score._local)
            for o in movers
        ),
        "the object seen by one camera shares its ID with nothing": all(
            len(ids.get(o, [])) == 1
            and all(
                ids[o][0] not in ids.get(p.object_id, []) for p in scene.objects if p.object_id != o
            )
            for o in others
        ),
        "the disconnected camera came back": readers[config.outage_camera].stats.reconnects == 1,
        "every frame is accounted for": all(q.stats().balanced for q in queues.values()),
    }
