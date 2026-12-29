import random
import threading

import numpy as np
import pytest

from evlab.pipeline import BoundedFrameQueue, FairScheduler
from evlab.types import Frame

PIXEL = np.zeros((1, 1, 3), np.uint8)


def frame(seq, camera="A"):
    return Frame(camera, seq, float(seq), PIXEL)


def test_oldest_frame_is_dropped_first():
    queue = BoundedFrameQueue(3)
    evicted = [queue.put(frame(i)) for i in range(5)]
    assert [f.seq if f else None for f in evicted] == [None, None, None, 0, 1]
    assert [queue.get()[0].seq for _ in range(3)] == [2, 3, 4]
    assert queue.get() is None


def test_bound_and_accounting_hold_at_every_step():
    rng = random.Random(4)
    queue = BoundedFrameQueue(4)
    put = got = evicted = 0
    for _ in range(5000):
        if rng.random() < 0.6:
            evicted += queue.put(frame(put)) is not None
            put += 1
        else:
            got += queue.get() is not None
        stats = queue.stats()
        assert len(queue) <= 4
        assert stats.balanced
        assert (stats.frames_in, stats.frames_out, stats.dropped) == (put, got, evicted)
    assert evicted > 0
    assert queue.stats().max_depth == 4


def test_accounting_holds_with_a_concurrent_producer():
    queue = BoundedFrameQueue(4)
    received = []

    def produce():
        for i in range(20_000):
            queue.put(frame(i))

    producer = threading.Thread(target=produce)
    producer.start()
    while producer.is_alive() or len(queue):
        item = queue.get()
        if item is not None:
            received.append(item[0].seq)
    producer.join()
    stats = queue.stats()
    assert stats.frames_in == 20_000 == len(received) + stats.dropped
    assert received == sorted(set(received))
    assert stats.max_depth <= 4


def test_overloaded_cameras_share_the_loss():
    """Regression: oldest-frame-first scheduling made one camera take every drop."""
    queues = {c: BoundedFrameQueue(4) for c in "AB"}
    scheduler = FairScheduler(queues)
    for i in range(100):  # two frames arrive for each one processed
        for camera, queue in queues.items():
            queue.put(frame(i, camera))
        queues[scheduler.pick(queues)].get()
    dropped = [q.stats().dropped for q in queues.values()]
    assert min(dropped) > 0
    assert max(dropped) - min(dropped) <= 1


def test_scheduler_does_not_wait_for_an_idle_camera():
    queues = {c: BoundedFrameQueue(4) for c in "AB"}
    scheduler = FairScheduler(queues)
    assert scheduler.pick(queues) is None
    for i in range(3):
        queues["B"].put(frame(i, "B"))
    picks = []
    while (camera := scheduler.pick(queues)) is not None:
        picks.append(camera)
        queues[camera].get()
    assert picks == ["B", "B", "B"]


def test_queue_rejects_a_zero_bound():
    with pytest.raises(ValueError):
        BoundedFrameQueue(0)
