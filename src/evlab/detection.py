"""Detector interface with a ground-truth mock and a real classical OpenCV detector.

A YOLO adapter would implement the same `detect` method and return the same Detection type.
None is included, because none has been tested here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import cv2
import numpy as np

from evlab.scene import TruthBox
from evlab.types import Detection, Frame


class Detector(Protocol):
    def detect(self, frame: Frame) -> list[Detection]: ...


class MockDetector:
    """Returns ground truth plus small seeded jitter. For testing later stages in isolation."""

    def __init__(
        self,
        truth: Callable[[str, float], list[TruthBox]],
        seed: int = 0,
        jitter_px: float = 0.7,
        min_visible: float = 0.35,
    ) -> None:
        self._truth = truth
        self._seed = seed
        self._jitter = jitter_px
        self._min_visible = min_visible

    def detect(self, frame: Frame) -> list[Detection]:
        rng = np.random.default_rng([self._seed, *frame.camera_id.encode(), frame.seq])
        found = []
        for truth in self._truth(frame.camera_id, frame.capture_ts):
            shift = rng.normal(0.0, self._jitter, 4)
            if truth.visible_fraction >= self._min_visible:
                x1, y1, x2, y2 = (float(v + d) for v, d in zip(truth.box, shift, strict=True))
                found.append(Detection((x1, y1, x2, y2), 0.99))
        return found


class OpenCVMotionDetector:
    """Background subtraction, thresholding, morphology and contours. Needs one per camera.

    The score is how much of the box the moving region fills. It is not a probability.
    Objects that touch in the image merge into one box, and objects that stop moving
    eventually fade into the background.
    """

    def __init__(
        self,
        warmup_frames: int = 12,
        min_area: float = 150.0,
        blur: int = 5,
        var_threshold: float = 30.0,
        learning_rate: float = 0.002,
    ) -> None:
        self._subtractor = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=var_threshold, detectShadows=False
        )
        self._warmup = warmup_frames
        self._min_area = min_area
        self._blur = blur
        self._learning_rate = learning_rate
        self._seen = 0
        self._open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    def detect(self, frame: Frame) -> list[Detection]:
        smooth = cv2.GaussianBlur(frame.image, (self._blur, self._blur), 0)
        self._seen += 1
        warming = self._seen <= self._warmup
        rate = 1.0 / self._seen if warming else self._learning_rate
        mask = self._subtractor.apply(smooth, learningRate=rate)
        if warming:
            return []
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._open_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._close_kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        found = []
        for contour in contours:
            region = cv2.contourArea(contour)
            if region < self._min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            fill = min(1.0, region / (w * h))
            found.append(
                Detection((float(x), float(y), float(x + w), float(y + h)), round(fill, 3))
            )
        return sorted(found, key=lambda d: d.box)
