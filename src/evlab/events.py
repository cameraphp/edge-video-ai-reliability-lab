"""Structured events with deterministic IDs, and an idempotent SQLite store."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DECISION_CATEGORIES = ("tracking", "identity")


def _digest(*parts: Any) -> str:
    text = json.dumps(parts, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:24]


@dataclass(frozen=True)
class Event:
    event_id: str
    run_key: str
    category: str  # stream, tracking or identity
    kind: str
    ts: float  # media time of the frame, or reader time for stream events
    camera_id: str | None
    frame_seq: int | None
    track_id: str | None
    global_id: str | None
    track_correlation_id: str | None  # one local track, from start to deletion
    identity_correlation_id: str | None  # one global identity, across cameras and tracks
    evidence: dict[str, Any]

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"), sort_keys=True)

    @property
    def is_decision(self) -> bool:
        return self.category in DECISION_CATEGORIES


class EventFactory:
    """The ID is a hash of what happened and where, so a replay produces the same ID."""

    def __init__(self, run_key: str) -> None:
        self.run_key = run_key

    def make(
        self,
        category: str,
        kind: str,
        ts: float,
        camera_id: str | None = None,
        frame_seq: int | None = None,
        track_id: str | None = None,
        global_id: str | None = None,
        evidence: dict[str, Any] | None = None,
        ordinal: int = 0,
    ) -> Event:
        """`ordinal` separates events that would otherwise share every identifying field."""
        ts = round(ts, 6)
        track_key = _digest(self.run_key, "track", track_id) if track_id else None
        identity_key = _digest(self.run_key, "identity", global_id) if global_id else None
        return Event(
            event_id=_digest(
                self.run_key, kind, ts, camera_id, frame_seq, track_id, global_id, ordinal
            ),
            run_key=self.run_key,
            category=category,
            kind=kind,
            ts=ts,
            camera_id=camera_id,
            frame_seq=frame_seq,
            track_id=track_id,
            global_id=global_id,
            track_correlation_id=track_key,
            identity_correlation_id=identity_key,
            evidence=evidence or {},
        )


class EventConflict(Exception):
    """The same event ID arrived with different content, which a true replay cannot do."""


@dataclass(frozen=True)
class WriteResult:
    added: int
    duplicates: int


class EventStore:
    def __init__(self, path: Path | str) -> None:
        self._db = sqlite3.connect(path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS events ("
            " event_id TEXT PRIMARY KEY, run_key TEXT NOT NULL, ts REAL NOT NULL,"
            " kind TEXT NOT NULL, payload TEXT NOT NULL)"
        )

    def add(self, events: Iterable[Event]) -> WriteResult:
        """Insert a batch atomically. Known events are counted and ignored."""
        added = duplicates = 0
        with self._db:
            for event in events:
                payload = event.to_json()
                cursor = self._db.execute(
                    "INSERT OR IGNORE INTO events VALUES (?, ?, ?, ?, ?)",
                    (event.event_id, event.run_key, event.ts, event.kind, payload),
                )
                if cursor.rowcount:
                    added += 1
                    continue
                stored = self._db.execute(
                    "SELECT payload FROM events WHERE event_id = ?", (event.event_id,)
                ).fetchone()[0]
                if stored != payload:
                    raise EventConflict(event.event_id)
                duplicates += 1
        return WriteResult(added, duplicates)

    def count(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM events").fetchone()[0]

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> EventStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
