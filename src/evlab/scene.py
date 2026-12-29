"""Synthetic two-camera world: every pixel is drawn by code, so ground truth is exact."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from evlab.types import Box, area

WIDTH, HEIGHT = 320, 240
NOISE_FRAMES = 11


@dataclass(frozen=True)
class Leg:
    """Straight-line movement of one object through one camera's view."""

    camera_id: str
    t0: float
    t1: float
    start: tuple[float, float]
    end: tuple[float, float]


@dataclass(frozen=True)
class SceneObject:
    object_id: str
    color_bgr: tuple[int, int, int]
    legs: tuple[Leg, ...]
    size: tuple[int, int] = (30, 46)


@dataclass(frozen=True)
class TruthBox:
    object_id: str
    box: Box
    visible_fraction: float


@dataclass(frozen=True)
class CameraLook:
    """Per-camera colour response, so the same object does not look identical twice."""

    gain_bgr: tuple[float, float, float]


@dataclass(frozen=True)
class Scene:
    seed: int
    objects: tuple[SceneObject, ...]
    looks: tuple[tuple[str, CameraLook], ...]
    noise_sigma: float = 3.0

    @property
    def cameras(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.looks)

    def truth(self, camera_id: str, ts: float) -> list[TruthBox]:
        found = []
        for obj in self.objects:
            for leg in obj.legs:
                if leg.camera_id != camera_id or not leg.t0 <= ts <= leg.t1:
                    continue
                p = (ts - leg.t0) / (leg.t1 - leg.t0)
                cx = leg.start[0] + p * (leg.end[0] - leg.start[0])
                cy = leg.start[1] + p * (leg.end[1] - leg.start[1])
                w, h = obj.size
                full = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
                clipped = (
                    max(0.0, full[0]),
                    max(0.0, full[1]),
                    min(float(WIDTH), full[2]),
                    min(float(HEIGHT), full[3]),
                )
                fraction = area(clipped) / area(full)
                if fraction > 0:
                    found.append(TruthBox(obj.object_id, clipped, fraction))
        return found

    def render(self, camera_id: str, seq: int, ts: float) -> np.ndarray:
        index = self.cameras.index(camera_id)
        image = _background(self.seed, index).copy()
        colors = {o.object_id: o.color_bgr for o in self.objects}
        for truth in self.truth(camera_id, ts):
            _draw_object(image, truth.box, colors[truth.object_id])
        gain = np.array(self.looks[index][1].gain_bgr, dtype=np.float32)
        noise = _noise_bank(self.seed, index)[seq % NOISE_FRAMES] * self.noise_sigma
        return np.clip(image * gain + noise, 0, 255).astype(np.uint8)


@lru_cache(maxsize=4)
def _noise_bank(seed: int, index: int) -> np.ndarray:
    """Sensor noise. A short repeating bank keeps drawing cheap."""
    rng = np.random.default_rng([seed, index, 7_919])
    return rng.standard_normal((NOISE_FRAMES, HEIGHT, WIDTH, 3), dtype=np.float32)


@lru_cache(maxsize=16)
def _background(seed: int, index: int) -> np.ndarray:
    """Low-saturation floor with soft texture and a few fixed grey fixtures."""
    rng = np.random.default_rng([seed, index, 999_983])
    texture = cv2.resize(
        rng.uniform(-14, 14, (HEIGHT // 20, WIDTH // 20)).astype(np.float32),
        (WIDTH, HEIGHT),
        interpolation=cv2.INTER_CUBIC,
    )
    ramp = np.linspace(105, 135, HEIGHT, dtype=np.float32)[:, None]
    image = np.repeat((ramp + texture)[:, :, None], 3, axis=2)
    for _ in range(4):
        x, y = int(rng.integers(0, WIDTH - 50)), int(rng.integers(0, HEIGHT - 30))
        w, h = int(rng.integers(25, 50)), int(rng.integers(12, 30))
        shade = float(rng.uniform(85, 160))
        cv2.rectangle(image, (x, y), (x + w, y + h), (shade, shade, shade), -1)
    return image


def _draw_object(image: np.ndarray, box: Box, color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = (round(v) for v in box)
    if x2 <= x1 or y2 <= y1:
        return
    image[y1:y2, x1:x2] = color
    dark = tuple(int(c * 0.55) for c in color)
    cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), dark, 2)
    middle = (y1 + y2) // 2
    image[middle - 2 : middle + 2, x1:x2] = dark


ORANGE = (30, 120, 235)
BLUE = (215, 110, 25)
GREEN = (70, 175, 40)

DEFAULT_LOOKS = (
    ("A", CameraLook((1.0, 1.0, 1.0))),
    ("B", CameraLook((0.98, 0.84, 0.70))),
)


def two_camera_handoff(seed: int) -> Scene:
    """One object goes A to B, one goes B to A, and one is only ever seen by B."""
    jitter = np.random.default_rng([seed, 17]).uniform(-4, 4, 5)
    left, right = -15.0, WIDTH + 15.0

    def leg(camera: str, t0: float, t1: float, xs: tuple[float, float], y: float) -> Leg:
        return Leg(camera, t0, t1, (xs[0], y), (xs[1], y))

    return Scene(
        seed=seed,
        looks=DEFAULT_LOOKS,
        objects=(
            SceneObject(
                "orange",
                ORANGE,
                (
                    leg("A", 1.5, 6.0, (left, right), 90 + jitter[0]),
                    leg("B", 7.5, 13.5, (left, right), 80 + jitter[1]),
                ),
            ),
            SceneObject(
                "blue",
                BLUE,
                (
                    leg("B", 1.5, 5.5, (right, left), 150 + jitter[2]),
                    leg("A", 7.5, 12.5, (right, left), 150 + jitter[3]),
                ),
            ),
            SceneObject("green", GREEN, (leg("B", 6.5, 15.5, (right, left), 165 + jitter[4]),)),
        ),
    )
