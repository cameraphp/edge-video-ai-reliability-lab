import numpy as np
import pytest

from evlab.reid import CrossCameraMatcher, colour_feature, similarity
from evlab.scenario import ScenarioConfig, run_scenario
from evlab.scene import BLUE, GREEN, ORANGE

LEFT, RIGHT = (5.0, 80.0, 35.0, 126.0), (285.0, 80.0, 315.0, 126.0)


def feature(color, noise_seed=0):
    noise = np.random.default_rng(noise_seed).normal(0, 4, (60, 40, 3))
    image = np.clip(np.array(color) + noise, 0, 255).astype(np.uint8)
    return colour_feature(image, (4, 4, 36, 56))


def appear(matcher, camera, start, color, entry=LEFT, exit_box=None, seen_until=None, live=()):
    """One object is seen, identified shortly after `start`, and last seen at `seen_until`."""
    decision = matcher.decide(
        camera, start, entry, start + 0.3, entry, feature(color, int(start * 10)), set(live)
    )
    if seen_until is not None:
        matcher.touch(decision.global_id, camera, seen_until, exit_box)
    return decision


def rejected(decision):
    return {c["global_id"]: c["rejected"] for c in decision.evidence["candidates"]}


@pytest.fixture(scope="module", params=["opencv", "mock"])
def demo(request):
    return run_scenario(ScenarioConfig(detector=request.param))


def test_handoff_keeps_the_global_id_in_the_full_scenario(demo):
    ids = demo.metrics["identity"]["global_ids_by_object"]
    assert len(ids["orange"]) == len(ids["blue"]) == 1
    assert ids["orange"] != ids["blue"]
    routes = {
        (e.evidence["from_camera"], e.camera_id)
        for e in demo.events
        if e.kind == "identity_matched"
    }
    assert {("A", "B"), ("B", "A")} <= routes


def test_unseen_object_gets_an_explicit_no_match_in_the_full_scenario(demo):
    (green,) = demo.metrics["identity"]["global_ids_by_object"]["green"]
    first = next(e for e in demo.events if e.category == "identity" and e.global_id == green)
    assert first.kind == "identity_no_match"
    assert first.evidence["candidates"], "it should have considered and rejected someone"
    assert all(c["rejected"] for c in first.evidence["candidates"])


def test_global_ids_survive_the_camera_outage(demo):
    identity = demo.metrics["identity"]
    assert identity["local_restarts_after_gap"] == 2
    assert identity["global_id_switches"] == identity["local_id_switches"] == 0


def test_features_separate_colours_but_not_lighting():
    assert similarity(feature(ORANGE), feature(ORANGE, 1)) > 0.98
    dimmer = tuple(0.85 * c for c in ORANGE)
    assert similarity(feature(ORANGE), feature(dimmer)) > 0.9
    for other in (BLUE, GREEN):
        assert similarity(feature(ORANGE), feature(other)) < 0.3


def test_partial_view_gives_no_feature():
    image = np.full((240, 320, 3), 128, np.uint8)
    assert colour_feature(image, (0, 50, 30, 96)) is None
    assert colour_feature(image, (50, 50, 54, 54)) is None


def test_matching_object_on_a_valid_route_is_accepted():
    matcher = CrossCameraMatcher()
    first = appear(matcher, "A", 0.0, ORANGE, LEFT, RIGHT, seen_until=4.0)
    second = appear(matcher, "B", 6.0, ORANGE, LEFT)
    assert second.kind == "identity_matched"
    assert second.global_id == first.global_id
    assert second.evidence["gap_s"] == 2.0


def test_different_looking_object_is_weak_evidence():
    matcher = CrossCameraMatcher()
    first = appear(matcher, "A", 0.0, ORANGE, LEFT, RIGHT, seen_until=4.0)
    second = appear(matcher, "B", 6.0, BLUE, LEFT)
    assert second.kind == "identity_no_match"
    assert second.evidence["reason"] == "weak_evidence"
    assert rejected(second) == {first.global_id: "low_similarity"}


def test_two_similar_candidates_give_no_match():
    matcher = CrossCameraMatcher()
    a = appear(matcher, "A", 0.0, ORANGE, LEFT, RIGHT, seen_until=4.0)
    b = appear(matcher, "A", 0.5, ORANGE, LEFT, RIGHT, seen_until=4.4, live=[a.global_id])
    assert a.global_id != b.global_id
    newcomer = appear(matcher, "B", 6.0, ORANGE, LEFT)
    assert newcomer.kind == "identity_no_match"
    assert newcomer.evidence["reason"] == "ambiguous"
    assert newcomer.evidence["margin"] < newcomer.evidence["min_margin"]
    assert newcomer.global_id not in {a.global_id, b.global_id}
    assert set(rejected(newcomer).values()) == {"too_close_to_call"}


@pytest.mark.parametrize(
    ("start", "entry", "exit_box", "why"),
    [
        (4.1, LEFT, RIGHT, "outside_time_window"),
        (9.0, LEFT, RIGHT, "outside_time_window"),
        (6.0, RIGHT, RIGHT, "wrong_exit_or_entry_zone"),
        (6.0, LEFT, LEFT, "wrong_exit_or_entry_zone"),
    ],
)
def test_identical_looks_do_not_override_layout_and_time(start, entry, exit_box, why):
    matcher = CrossCameraMatcher()
    first = appear(matcher, "A", 0.0, ORANGE, LEFT, exit_box, seen_until=4.0)
    second = appear(matcher, "B", start, ORANGE, entry)
    assert second.kind == "identity_no_match"
    assert rejected(second) == {first.global_id: why}


def test_expired_identity_is_not_reused():
    matcher = CrossCameraMatcher()
    first = appear(matcher, "A", 0.0, ORANGE, LEFT, RIGHT, seen_until=4.0)
    assert matcher.expire(12.0) == []
    (expired,) = matcher.expire(12.1)
    assert (expired.kind, expired.global_id) == ("identity_expired", first.global_id)
    matcher.touch(first.global_id, "A", 12.2, RIGHT)  # a late update must not revive it
    second = appear(matcher, "A", 12.5, ORANGE)
    assert second.kind == "identity_no_match"
    assert second.global_id != first.global_id
    assert second.evidence["candidates"] == []


def test_one_identity_cannot_be_on_two_tracks_in_one_camera():
    matcher = CrossCameraMatcher()
    first = appear(matcher, "B", 0.0, ORANGE, LEFT, LEFT, seen_until=1.0)
    twin = appear(matcher, "B", 1.0, ORANGE, LEFT, live=[first.global_id])
    assert twin.global_id != first.global_id
    assert rejected(twin) == {first.global_id: "already_live_in_camera"}
