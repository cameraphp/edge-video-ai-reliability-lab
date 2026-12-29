"""Draws the results. Frames are re-rendered from the scene, so nothing is held in memory."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

from evlab.scenario import ScenarioResult, Snapshot
from evlab.scene import HEIGHT, WIDTH

SCALE = 1.5
PANEL_W, PANEL_H = int(WIDTH * SCALE), int(HEIGHT * SCALE)
HEADER = 34
FONT = cv2.FONT_HERSHEY_SIMPLEX
PALETTE = ((60, 220, 255), (255, 200, 60), (120, 255, 120), (255, 130, 255), (130, 160, 255))
WHITE, GREY, RED = (255, 255, 255), (190, 190, 190), (70, 70, 255)


def _colour(global_id: str | None) -> tuple[int, int, int]:
    return GREY if global_id is None else PALETTE[(int(global_id[1:]) - 1) % len(PALETTE)]


def _label(image: np.ndarray, text: str, x: int, y: int, colour: tuple[int, int, int]) -> None:
    (w, h), base = cv2.getTextSize(text, FONT, 0.6, 2)
    x = min(max(0, x), image.shape[1] - w - 8)
    y = max(h + base + 4, y)
    cv2.rectangle(image, (x, y - h - base - 4), (x + w + 8, y), (25, 25, 25), -1)
    cv2.putText(image, text, (x + 4, y - base), FONT, 0.6, colour, 2, cv2.LINE_AA)


def compose(result: ScenarioResult, snapshot: Snapshot, caption: str = "") -> np.ndarray:
    """Both cameras side by side at one moment, with boxes, local IDs and global IDs."""
    panels = []
    for camera, state in snapshot.cameras.items():
        if state.seq is None:
            panel = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
        else:
            raw = result.scene.render(camera, state.seq, state.ts)
            panel = cv2.resize(raw, (PANEL_W, PANEL_H), interpolation=cv2.INTER_LINEAR)
        if state.connected:
            for track in state.tracks:
                x1, y1, x2, y2 = (round(v * SCALE) for v in track.box)
                colour = _colour(track.global_id)
                lost = track.state == "lost"
                cv2.rectangle(panel, (x1, y1), (x2, y2), colour, 1 if lost else 2)
                text = f"{track.track_id} {track.global_id or '?'}{' lost' if lost else ''}"
                _label(panel, text, x1, y1 - 3, colour)
        else:
            panel = (panel * 0.3).astype(np.uint8)
            _label(panel, "DISCONNECTED - retrying", 110, PANEL_H // 2, RED)
        _label(panel, f"CAMERA {camera}", 6, 28, WHITE)
        panels.append(panel)
    panels.insert(1, np.full((PANEL_H, 6, 3), 255, np.uint8))
    body = np.hstack(panels)
    header = np.full((HEADER, body.shape[1], 3), 25, np.uint8)
    text = f"t = {snapshot.now:5.2f} s   {caption}"
    cv2.putText(header, text, (8, 23), FONT, 0.6, WHITE, 1, cv2.LINE_AA)
    return np.vstack([header, body])


def write_clip(result: ScenarioResult, path: Path) -> bool:
    """Write an MP4. Returns False when no usable codec exists on this machine."""
    first = compose(result, result.timeline[0])
    size = (first.shape[1], first.shape[0])
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), result.config.fps, size)
    if not writer.isOpened():
        writer.release()
        path.unlink(missing_ok=True)
        return False
    for snapshot in result.timeline:
        writer.write(compose(result, snapshot))
    writer.release()
    return path.stat().st_size > 0


def key_moments(result: ScenarioResult) -> list[tuple[float, str]]:
    """Pick the four moments that tell the story, from the events rather than fixed times."""
    handoff = next(
        e
        for e in result.events
        if e.kind == "identity_matched"
        and e.camera_id == result.config.outage_camera
        and e.evidence["from_camera"] != e.camera_id
    )
    left_at = handoff.ts - handoff.evidence["gap_s"]
    outage = result.config.outage
    back = max(
        (e.ts for e in result.events if e.kind == "identity_matched" and e.ts > outage[1]),
        default=outage[1] + 1.0,
    )
    source, target, gid = handoff.evidence["from_camera"], handoff.camera_id, handoff.global_id
    return [
        (left_at - 1.2, f"{gid} is about to leave camera {source}"),
        (handoff.ts + 0.5, f"{gid} is recognised in camera {target}"),
        (sum(outage) / 2, f"Camera {result.config.outage_camera} is down"),
        (back + 0.2, "Stream is back: new local IDs, same global IDs"),
    ]


def write_stills(result: ScenarioResult, folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths, images = [], []
    for index, (moment, caption) in enumerate(key_moments(result), start=1):
        snapshot = min(result.timeline, key=lambda s: abs(s.now - moment))
        images.append(compose(result, snapshot, caption))
        paths.append(folder / f"moment-{index}.png")
        _write(paths[-1], images[-1])
    rows = [_join(images[0:2]), _join(images[2:4])]
    gap = np.full((8, rows[0].shape[1], 3), 255, np.uint8)
    paths.append(folder / "handoff.jpg")
    _write(paths[-1], np.vstack([rows[0], gap, rows[1]]))
    return paths


def _join(images: Iterable[np.ndarray]) -> np.ndarray:
    left, right = images
    return np.hstack([left, np.full((left.shape[0], 8, 3), 255, np.uint8), right])


def _write(path: Path, image: np.ndarray) -> None:
    options = [cv2.IMWRITE_JPEG_QUALITY, 88] if path.suffix == ".jpg" else []
    ok, data = cv2.imencode(path.suffix, image, options)
    if not ok:
        raise OSError(f"could not encode {path.name}")
    path.write_bytes(data.tobytes())
