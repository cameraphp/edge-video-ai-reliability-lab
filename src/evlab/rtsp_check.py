"""Reads a live URL and proves that frames resume after the stream is interrupted.

Whoever runs this must interrupt the stream after BASELINE_OK appears. The check cannot pass
without a real loss of frames followed by new ones.
"""

from __future__ import annotations

import json
import time

from evlab.clock import WallClock
from evlab.detection import OpenCVMotionDetector
from evlab.ingest import Backoff, OpenCVSource, StreamReader


def run_rtsp_check(url: str, before: int, after: int, timeout_s: float) -> int:
    clock = WallClock()
    started = clock.now()

    def say(kind: str, **fields: object) -> None:
        record = {"t": round(clock.now() - started, 2), "kind": kind, **fields}
        print(json.dumps(record), flush=True)

    reader = StreamReader(
        OpenCVSource("rtsp", url, clock),
        clock,
        Backoff(cap=2.0),
        stall_timeout=5.0,
        listener=lambda kind, _ts, evidence: say(kind, **evidence),
    )
    detector = OpenCVMotionDetector()
    baseline = resumed = with_detections = 0
    announced = False
    while clock.now() - started < timeout_s:
        frame = reader.poll()
        if frame is None:
            time.sleep(0.02)
            continue
        with_detections += bool(detector.detect(frame))
        if reader.stats.reconnects == 0:
            baseline += 1
            if baseline >= before and not announced:
                announced = True
                say("BASELINE_OK", frames=baseline, shape=list(frame.image.shape))
        elif announced:
            resumed += 1
            if resumed >= after:
                break
    passed = announced and reader.stats.reconnects >= 1 and resumed >= after
    say(
        "RESULT",
        passed=passed,
        frames_before=baseline,
        frames_after=resumed,
        frames_with_detections=with_detections,
        reconnects=reader.stats.reconnects,
        failed_attempts=reader.stats.failed_attempts,
        max_backoff_s=round(reader.stats.max_backoff_s, 3),
        downtime_s=round(reader.stats.downtime_s, 2),
    )
    return 0 if passed else 1
