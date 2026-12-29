"""Benchmark mode: real threads and wall-clock time. Results vary and are never asserted on."""

from __future__ import annotations

import os
import platform
import threading
import time
from datetime import UTC, datetime
from typing import Any

import cv2
import numpy as np
import scipy

from evlab.clock import WallClock
from evlab.detection import OpenCVMotionDetector
from evlab.engine import Engine
from evlab.events import EventFactory
from evlab.ingest import StreamReader
from evlab.metrics import percentiles_ms
from evlab.pipeline import BoundedFrameQueue, FairScheduler
from evlab.scene import HEIGHT, WIDTH, two_camera_handoff
from evlab.types import Frame

SCENE_FPS = 15.0


class PrerenderedSource:
    """Loops frames drawn in advance, so drawing cost stays out of the measurement.

    `rate` is the delivery rate. None means as fast as the reader asks. Media timestamps always
    advance at the scene's own rate, so motion looks the same to the tracker at any speed.
    """

    def __init__(self, camera_id: str, images: list[np.ndarray], rate: float | None) -> None:
        self.camera_id = camera_id
        self._images = images
        self._rate = rate
        self._seq = 0
        self._started = 0.0

    def open(self) -> None:
        self._started = time.monotonic()

    def read(self) -> Frame | None:
        if self._rate and time.monotonic() - self._started < self._seq / self._rate:
            return None
        image = self._images[self._seq % len(self._images)]
        frame = Frame(self.camera_id, self._seq, self._seq / SCENE_FPS, image)
        self._seq += 1
        return frame

    def close(self) -> None: ...


def cpu_name() -> str:
    if platform.system() == "Windows":
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
            return str(winreg.QueryValueEx(handle, "ProcessorNameString")[0]).strip()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def environment() -> dict[str, Any]:
    return {
        "date_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M"),
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "opencv": cv2.__version__,
        "opencv_threads": cv2.getNumThreads(),
        "resolution": f"{WIDTH}x{HEIGHT}",
    }


def _measure(
    images: dict[str, list[np.ndarray]], rate: float | None, seconds: float, queue_size: int
) -> dict[str, Any]:
    clock = WallClock()
    cameras = tuple(images)
    queues = {c: BoundedFrameQueue(queue_size) for c in cameras}
    readers = {c: StreamReader(PrerenderedSource(c, images[c], rate), clock) for c in cameras}
    engine = Engine(cameras, lambda _c: OpenCVMotionDetector(), EventFactory("bench"))
    stop = threading.Event()
    errors: list[BaseException] = []

    def read_loop(camera: str) -> None:
        try:
            while not stop.is_set():
                frame = readers[camera].poll()
                if frame is not None:
                    queues[camera].put(frame)
                # The unpaced run still yields, or the readers would starve the worker of the GIL.
                time.sleep(0.001)
        except BaseException as error:
            errors.append(error)
            stop.set()

    threads = [threading.Thread(target=read_loop, args=(c,), daemon=True) for c in cameras]
    end_to_end, work, depths = [], [], []
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    scheduler = FairScheduler(cameras)
    while time.perf_counter() - started < seconds and not stop.is_set():
        depths.append(sum(len(q) for q in queues.values()))
        camera = scheduler.pick(queues)
        if camera is None:
            time.sleep(0.0005)
            continue
        frame, enqueued = queues[camera].get()
        before = time.perf_counter()
        engine.process(frame)
        after = time.perf_counter()
        work.append(after - before)
        end_to_end.append(after - enqueued)
    elapsed = time.perf_counter() - started
    stop.set()
    for thread in threads:
        thread.join(timeout=5)
    if errors:
        raise errors[0]
    stats = [q.stats() for q in queues.values()]
    return {
        "delivery_fps_per_camera": rate or "unpaced",
        "seconds": round(elapsed, 2),
        "frames_in": sum(s.frames_in for s in stats),
        "frames_processed": sum(s.frames_out for s in stats),
        "frames_dropped": sum(s.dropped for s in stats),
        "frames_still_queued": sum(s.queued for s in stats),
        "every_frame_accounted_for": all(s.balanced for s in stats),
        "processed_fps_total": round(len(work) / elapsed, 1),
        "processing_latency": percentiles_ms(work),
        "queue_plus_processing_latency": percentiles_ms(end_to_end),
        "mean_queue_depth_total": round(float(np.mean(depths)), 2),
        "max_queue_depth_per_camera": max(s.max_depth for s in stats),
        "reconnects": sum(r.stats.reconnects for r in readers.values()),
    }


def run_bench(seconds: float = 10.0, queue_size: int = 4, seed: int = 7) -> dict[str, Any]:
    cv2.setNumThreads(1)
    scene = two_camera_handoff(seed)
    count = int(8 * SCENE_FPS)
    images = {c: [scene.render(c, i, i / SCENE_FPS) for i in range(count)] for c in scene.cameras}
    return {
        "environment": environment(),
        "input": "synthetic frames drawn in advance, detector: OpenCV background subtraction",
        "queue_size_per_camera": queue_size,
        "paced": _measure(images, SCENE_FPS, seconds, queue_size),
        "unpaced": _measure(images, None, seconds, queue_size),
    }
