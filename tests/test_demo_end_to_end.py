import json
import subprocess
import sys

import cv2
import pytest


def evlab(*args):
    return subprocess.run(
        [sys.executable, "-m", "evlab", *map(str, args)],
        capture_output=True,
        text=True,
        timeout=180,
    )


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    command = ("run", "--scenario", "two-camera-handoff", "--seed", 7, "--out", out)
    return out, evlab(*command), command


def test_command_succeeds_and_every_check_passes(demo):
    _, result, _ = demo
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("PASS") == 5
    assert "FAIL" not in result.stdout


def test_metrics_show_the_outage_the_drops_and_the_identities(demo):
    metrics = json.loads((demo[0] / "metrics.json").read_text(encoding="utf-8"))
    a, b = metrics["cameras"]["A"], metrics["cameras"]["B"]
    assert (a["reconnects"], b["reconnects"]) == (0, 1)
    assert 2.0 <= b["downtime_s"] <= 3.2
    for camera in (a, b):
        assert camera["frames_dropped"] > 0
        assert camera["max_queue_depth"] <= 4
        assert camera["frames_in"] == (
            camera["frames_processed"] + camera["frames_dropped"] + camera["frames_still_queued"]
        )
    assert metrics["identity"]["global_id_switches"] == 0
    assert metrics["identity"]["tracked_fraction"] > 0.95


def test_event_file_matches_the_store_count(demo):
    lines = (demo[0] / "events.jsonl").read_text(encoding="utf-8").splitlines()
    metrics = json.loads((demo[0] / "metrics.json").read_text(encoding="utf-8"))
    assert len(lines) == metrics["event_store"]["stored"] == metrics["event_store"]["added"]
    kinds = {json.loads(line)["kind"] for line in lines}
    assert {
        "stream_disconnected",
        "stale_frame_rejected",
        "stream_reconnected",
        "track_confirmed",
        "track_deleted",
        "identity_matched",
        "identity_no_match",
    } <= kinds


def test_visual_output_is_readable(demo):
    out = demo[0]
    for index in range(1, 5):
        assert cv2.imread(str(out / "frames" / f"moment-{index}.png")) is not None
    assert cv2.imread(str(out / "frames" / "handoff.jpg")) is not None
    report = (out / "report.md").read_text(encoding="utf-8")
    clip = out / "annotated.mp4"
    if clip.exists():
        capture = cv2.VideoCapture(str(clip))
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) >= 240
        capture.release()
    else:
        assert "No clip" in report


def test_running_again_into_the_same_folder_adds_no_events(demo):
    out, _, command = demo
    before = (out / "events.jsonl").read_bytes()
    result = evlab(*command)
    assert result.returncode == 0, result.stdout + result.stderr
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["event_store"]["added"] == 0
    assert (out / "events.jsonl").read_bytes() == before


def test_benchmark_runs_and_accounts_for_every_frame(tmp_path):
    """Checks the bookkeeping only. Speed is reported, never asserted."""
    result = evlab("bench", "--seconds", 1, "--out", tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((tmp_path / "bench.json").read_text(encoding="utf-8"))
    assert report["paced"]["every_frame_accounted_for"]
    assert report["unpaced"]["every_frame_accounted_for"]
