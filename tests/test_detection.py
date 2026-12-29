import pytest

from evlab.detection import MockDetector, OpenCVMotionDetector
from evlab.scene import DEFAULT_LOOKS, ORANGE, Leg, Scene, SceneObject, two_camera_handoff
from evlab.types import Frame, iou

FPS = 15.0
MIN_OVERLAP = 0.7  # the stated tolerance: intersection over union against ground truth


def frames(scene, camera, seconds):
    for index in range(int(seconds * FPS)):
        ts = index / FPS
        yield Frame(camera, index, ts, scene.render(camera, index, ts))


@pytest.mark.parametrize("seed", [1, 7, 23])
@pytest.mark.parametrize("camera", ["A", "B"])
def test_opencv_detector_finds_every_fully_visible_object(camera, seed):
    scene = two_camera_handoff(seed)
    detector = OpenCVMotionDetector()
    checked = 0
    for frame in frames(scene, camera, 16):
        found = detector.detect(frame)
        truth = scene.truth(camera, frame.capture_ts)
        for target in (t for t in truth if t.visible_fraction == 1.0):
            best = max((iou(target.box, d.box) for d in found), default=0.0)
            assert best >= MIN_OVERLAP, (camera, seed, frame.seq, target.object_id, best)
            checked += 1
        assert len(found) <= len(truth), (camera, seed, frame.seq, "false detection")
    assert checked > 100


@pytest.mark.parametrize("camera", ["A", "B"])
def test_opencv_detector_reports_nothing_on_an_empty_scene(camera):
    empty = Scene(seed=5, objects=(), looks=DEFAULT_LOOKS)
    detector = OpenCVMotionDetector()
    assert [d for f in frames(empty, camera, 10) for d in detector.detect(f)] == []


def test_known_limitation_touching_objects_merge_into_one_box():
    """Pins the documented weakness, so the docs change if the behaviour does."""
    legs = [(Leg("A", 1.5, 6.0, (-15.0, y), (335.0, y)),) for y in (90.0, 130.0)]
    scene = Scene(
        seed=2,
        objects=tuple(SceneObject(f"o{i}", ORANGE, leg) for i, leg in enumerate(legs)),
        looks=DEFAULT_LOOKS,
    )
    detector = OpenCVMotionDetector()
    counts = [len(detector.detect(f)) for f in frames(scene, "A", 5) if f.capture_ts < 4.0]
    assert counts[-10:] == [1] * 10
    assert len(scene.truth("A", 3.5)) == 2


def test_mock_detector_is_reproducible_and_close_to_truth():
    scene = two_camera_handoff(7)
    frame = Frame("A", 60, 4.0, scene.render("A", 60, 4.0))
    first = MockDetector(scene.truth, seed=7).detect(frame)
    second = MockDetector(scene.truth, seed=7).detect(frame)
    assert first == second
    assert iou(first[0].box, scene.truth("A", 4.0)[0].box) > 0.85
