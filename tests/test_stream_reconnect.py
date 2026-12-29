"""Reconnect, backoff, watchdog and stale-frame behaviour, all on a logical clock."""

from evlab.clock import LogicalClock
from evlab.ingest import (
    Backoff,
    EndOfStream,
    Fault,
    FaultKind,
    OpenCVSource,
    StreamReader,
    SyntheticSource,
)
from evlab.scene import two_camera_handoff

FPS = 10.0


def drive(faults, duration=8.0, stall_timeout=1.0, cap=1.0):
    clock = LogicalClock()
    source = SyntheticSource(two_camera_handoff(1), "A", clock, FPS, duration, faults)
    log = []
    reader = StreamReader(
        source,
        clock,
        Backoff(cap=cap, seed=3),
        stall_timeout,
        lambda kind, ts, evidence: log.append((kind, ts, evidence)),
    )
    frames = []
    for tick in range(int(duration * FPS) + 1):
        clock.set(tick / FPS)
        frame = reader.poll()
        if frame is not None:
            frames.append((clock.now(), frame))
    return reader, frames, log


def test_clean_stream_delivers_every_frame_once():
    reader, frames, log = drive(())
    assert [f.seq for _, f in frames] == list(range(80))
    assert reader.ended
    assert log == []


def test_dropped_stream_reconnects_and_reports_downtime():
    outage = Fault(FaultKind.DISCONNECT, 3.0, 5.0)
    reader, frames, log = drive((outage,))
    assert not [t for t, _ in frames if 3.0 <= t < 5.0]
    resumed = min(t for t, _ in frames if t >= 5.0)
    # At worst one capped backoff, one tick to act on it, and one tick for the stale frame.
    assert resumed <= 5.0 + 1.0 + 2 / FPS + 1e-9
    assert reader.stats.disconnects == reader.stats.reconnects == 1
    assert reader.stats.failed_attempts >= 2
    (event,) = [e for kind, _, e in log if kind == "stream_reconnected"]
    assert event["downtime_s"] == round(resumed - 3.0, 4)


def test_leftover_frame_after_reconnect_is_rejected():
    reader, frames, log = drive((Fault(FaultKind.DISCONNECT, 3.0, 5.0),))
    timestamps = [f.capture_ts for _, f in frames]
    assert timestamps == sorted(set(timestamps))
    assert reader.stats.stale_rejected == 1
    kinds = [kind for kind, _, _ in log]
    assert kinds.index("stale_frame_rejected") < kinds.index("stream_reconnected")


def test_backoff_grows_and_never_exceeds_its_cap():
    backoff = Backoff(base=0.25, factor=2.0, cap=2.0, seed=5)
    delays = [backoff.next_delay() for _ in range(2000)]
    ceilings = [0.25, 0.5, 1.0] + [2.0] * 1997
    assert all(c / 2 <= d <= c for d, c in zip(delays, ceilings, strict=True))
    assert len({round(d, 6) for d in delays[3:]}) > 1000, "jitter should spread the retries"
    backoff.reset()
    assert backoff.next_delay() <= 0.25


def test_long_outage_keeps_retrying_within_the_cap():
    reader, _, _ = drive((Fault(FaultKind.DISCONNECT, 1.0, 40.0),), duration=45.0)
    assert reader.stats.max_backoff_s <= 1.0
    assert reader.stats.failed_attempts >= 39  # at least one attempt per capped second
    assert reader.stats.reconnects == 1


def test_stalled_stream_trips_the_watchdog():
    reader, frames, log = drive((Fault(FaultKind.STALL, 2.0, 4.5),))
    trips = [(ts, e) for kind, ts, e in log if kind == "stream_disconnected" and e["watchdog"]]
    assert trips
    last_good = max(t for t, _ in frames if t < 2.0)
    assert 1.0 < trips[0][0] - last_good <= 1.0 + 2 / FPS
    assert reader.stats.reconnects == 1
    assert max(t for t, _ in frames) > 4.5


def test_short_stall_does_not_trip_the_watchdog():
    reader, _, _ = drive((Fault(FaultKind.STALL, 2.0, 2.8),))
    assert reader.stats.watchdog_trips == 0
    assert reader.stats.disconnects == 0


def test_frozen_camera_is_treated_as_stalled():
    reader, frames, _ = drive((Fault(FaultKind.FREEZE, 2.0, 4.5),))
    assert reader.stats.watchdog_trips >= 1
    assert len({f.seq for _, f in frames}) == len(frames)
    assert not [t for t, _ in frames if 2.0 <= t < 4.5]


def test_opencv_source_reads_a_real_file_to_its_end(tmp_path):
    from evlab.cli import main

    clip = tmp_path / "clip.mp4"
    assert main(["make-clip", "--camera", "A", "--seconds", "2", "--out", str(clip)]) == 0
    source = OpenCVSource("file", str(clip), LogicalClock())
    source.open()
    frames = []
    try:
        while True:
            frames.append(source.read())
    except EndOfStream:
        pass
    assert len(frames) == 30
    assert frames[0].image.shape == (240, 320, 3)
    assert [round(f.capture_ts * 15) for f in frames] == list(range(30))


def test_unreachable_network_stream_only_backs_off():
    clock = LogicalClock()
    # Port 9 on loopback has no listener, so the connection is refused without leaving the host.
    source = OpenCVSource("rtsp", "rtsp://127.0.0.1:9/none", clock, timeout_s=1.0)
    reader = StreamReader(source, clock)
    assert reader.poll() is None
    assert reader.poll() is None, "a second poll inside the backoff window must not reconnect"
    assert reader.stats.failed_attempts == 1
    assert not reader.connected
