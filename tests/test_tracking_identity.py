import pytest

from evlab.tracking import Tracker, TrackState
from evlab.types import Detection, center

DT = 1 / 15


def det(cx, cy, w=30, h=46, score=0.9):
    return Detection((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), score)


def confirmed(tracker):
    return {t.track_id for t in tracker.tracks if t.state is TrackState.CONFIRMED}


def nearest(tracker, cx, cy):
    def distance(track):
        x, y = center(track.last_box)
        return (x - cx) ** 2 + (y - cy) ** 2

    return min(tracker.tracks, key=distance).track_id


def test_track_is_confirmed_after_three_hits_and_keeps_its_id():
    tracker = Tracker("A")
    states = []
    for i in range(40):
        tracker.update(i * DT, [det(30 + 5 * i, 100)])
        states.append(tracker.tracks[0].state)
        assert [t.track_id for t in tracker.tracks] == ["A-1"]
    assert states[:3] == [TrackState.TENTATIVE, TrackState.TENTATIVE, TrackState.CONFIRMED]
    assert set(states[2:]) == {TrackState.CONFIRMED}


def test_single_false_detection_is_never_confirmed():
    tracker = Tracker("A")
    tracker.update(0.0, [det(50, 50)])
    (decision,) = tracker.update(DT, [])
    assert decision.evidence["reason"] == "missed_before_confirmation"
    assert tracker.tracks == []


@pytest.mark.parametrize("lane_gap", [0, 6, 20])
def test_ids_survive_a_crossing_with_occlusion(lane_gap):
    """Two objects cross. While they overlap heavily, only the front one is detected."""
    tracker = Tracker("A")
    hidden = 0
    for i in range(60):
        ax, bx = 40 + 4 * i, 276 - 4 * i
        detections = [det(ax, 100)]
        if abs(ax - bx) >= 16:
            detections.append(det(bx, 100 + lane_gap))
        else:
            hidden += 1
        tracker.update(i * DT, detections)
        if i == 10:
            before = nearest(tracker, ax, 100), nearest(tracker, bx, 100 + lane_gap)
    after = nearest(tracker, ax, 100), nearest(tracker, bx, 100 + lane_gap)
    assert hidden >= 3
    assert before == after == ("A-1", "A-2")
    assert confirmed(tracker) == {"A-1", "A-2"}


def test_short_occlusion_goes_through_lost_and_recovers():
    tracker = Tracker("A")
    kinds = []
    for i in range(40):
        hidden = 15 <= i < 25  # two thirds of a second, less than the one-second limit
        detections = [] if hidden else [det(30 + 5 * i, 100)]
        kinds += [d.kind for d in tracker.update(i * DT, detections)]
        if hidden:
            assert tracker.tracks[0].state is TrackState.LOST
    assert kinds == ["track_started", "track_confirmed", "track_lost", "track_recovered"]
    assert confirmed(tracker) == {"A-1"}


def test_long_occlusion_ends_the_track_and_the_id_is_not_reused():
    tracker = Tracker("A")
    for i in range(10):
        tracker.update(i * DT, [det(100, 100)])
    for i in range(10, 40):
        tracker.update(i * DT, [])
    assert tracker.tracks == []
    for i in range(40, 45):
        tracker.update(i * DT, [det(100, 100)])
    assert confirmed(tracker) == {"A-2"}


def test_gap_in_time_ends_a_track_even_without_empty_frames():
    """During an outage no frames arrive at all, so counting missed frames would not work."""
    tracker = Tracker("B")
    for i in range(10):
        tracker.update(i * DT, [det(100, 100)])
    decisions = tracker.update(9 * DT + 2.0, [det(100, 100)])
    assert [(d.kind, d.track.track_id) for d in decisions] == [
        ("track_deleted", "B-1"),
        ("track_started", "B-2"),
    ]


@pytest.mark.parametrize("offset", [0, 3, 6])
def test_duplicate_detections_do_not_create_a_second_confirmed_track(offset):
    tracker = Tracker("A")
    suppressed = 0
    for i in range(30):
        x = 30 + 5 * i
        decisions = tracker.update(i * DT, [det(x, 100), det(x + offset, 100, score=0.6)])
        suppressed += sum(d.kind == "duplicate_detection_suppressed" for d in decisions)
        assert len(tracker.tracks) == 1
    assert suppressed == 30
    assert confirmed(tracker) == {"A-1"}


def test_dropped_frames_do_not_break_a_track():
    tracker = Tracker("A")
    for i in range(0, 60, 4):  # three of every four frames dropped by backpressure
        tracker.update(i * DT, [det(30 + 4 * i, 100)])
    assert confirmed(tracker) == {"A-1"}


def test_out_of_order_frames_are_refused():
    tracker = Tracker("A")
    tracker.update(1.0, [])
    with pytest.raises(ValueError):
        tracker.update(1.0, [])
