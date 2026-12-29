"""Small value types shared by every stage."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


@dataclass(frozen=True, eq=False)
class Frame:
    camera_id: str
    seq: int
    capture_ts: float
    image: np.ndarray


@dataclass(frozen=True)
class Detection:
    box: Box
    score: float
    cls: str = "object"


def area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def iou(a: Box, b: Box) -> float:
    inter = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def center(box: Box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def rounded(box: Box) -> list[float]:
    return [round(float(v), 1) for v in box]
