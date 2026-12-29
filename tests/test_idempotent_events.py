from dataclasses import replace

import pytest

from evlab.events import EventConflict, EventFactory, EventStore
from evlab.scenario import ScenarioConfig, run_scenario


@pytest.fixture(scope="module")
def runs():
    config = ScenarioConfig(seed=11)
    return run_scenario(config), run_scenario(config)


def test_same_seed_gives_identical_decision_events(runs):
    first, second = runs
    assert first.decisions
    assert [e.to_json() for e in first.decisions] == [e.to_json() for e in second.decisions]


def test_replaying_a_run_adds_nothing(runs, tmp_path):
    first, second = runs
    path = tmp_path / "events.sqlite"
    with EventStore(path) as store:
        result = store.add(first.events)
        assert (result.added, result.duplicates) == (len(first.events), 0)
    with EventStore(path) as reopened:
        result = reopened.add(second.events)
        assert (result.added, result.duplicates) == (0, len(first.events))
        assert reopened.count() == len(first.events)


def test_event_ids_are_unique_within_a_run(runs):
    ids = [e.event_id for e in runs[0].events]
    assert len(ids) == len(set(ids))


def test_different_seed_or_configuration_gives_different_ids(runs):
    known = {e.event_id for e in runs[0].events}
    for change in ({"seed": 12}, {"detector": "mock"}):
        other = run_scenario(replace(runs[0].config, **change))
        assert not known & {e.event_id for e in other.events}


def test_changed_content_under_a_known_id_is_refused_and_rolled_back():
    factory = EventFactory("run")
    original = factory.make("tracking", "track_started", 1.0, "A", 15, "A-1", evidence={"x": 1})
    altered = replace(original, evidence={"x": 2})
    new = factory.make("tracking", "track_lost", 2.0, "A", 30, "A-1")
    assert altered.event_id == original.event_id
    with EventStore(":memory:") as store:
        store.add([original])
        with pytest.raises(EventConflict):
            store.add([new, altered])
        assert store.count() == 1


def test_correlation_ids_follow_an_object_across_cameras(runs):
    events = runs[0].events
    matched = next(
        e
        for e in events
        if e.kind == "identity_matched" and e.evidence["from_camera"] != e.camera_id
    )
    journey = [e for e in events if e.identity_correlation_id == matched.identity_correlation_id]
    assert {e.camera_id for e in journey} == {"A", "B"}
    local = [e for e in events if e.track_correlation_id == matched.track_correlation_id]
    assert {e.track_id for e in local} == {matched.track_id}
    assert [e.kind for e in local][:2] == ["track_started", "track_confirmed"]


def test_every_decision_carries_its_evidence(runs):
    for event in runs[0].decisions:
        assert event.evidence, event.kind
        if event.kind in ("identity_matched", "identity_no_match"):
            assert {"min_similarity", "min_margin", "candidates"} <= event.evidence.keys()
