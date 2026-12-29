"""Writes the output files of a scenario run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evlab.annotate import write_clip, write_stills
from evlab.events import EventStore, WriteResult
from evlab.scenario import ScenarioResult


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def write_outputs(result: ScenarioResult, out: Path) -> dict[str, bool]:
    """Write every file and return the checks, including the replay check done here."""
    out.mkdir(parents=True, exist_ok=True)
    with EventStore(out / "events.sqlite") as store:
        written = store.add(result.events)
        replay = store.add(result.events)
        stored = store.count()
    checks = result.checks | {"replaying the run added no events": replay.added == 0}

    lines = "".join(event.to_json() + "\n" for event in result.events)
    (out / "events.jsonl").write_text(lines, encoding="utf-8", newline="\n")
    result.metrics["event_store"] = {
        "added": written.added,
        "already_present": written.duplicates,
        "replay_added": replay.added,
        "stored": stored,
    }
    result.metrics["checks"] = checks
    write_json(out / "metrics.json", result.metrics)
    stills = write_stills(result, out / "frames")
    clip = write_clip(result, out / "annotated.mp4")
    names = [str(p.relative_to(out).as_posix()) for p in stills]
    report = render_report(result, checks, written, names, clip)
    (out / "report.md").write_text(report, encoding="utf-8", newline="\n")
    return checks


def render_report(
    result: ScenarioResult,
    checks: dict[str, bool],
    written: WriteResult,
    stills: list[str],
    clip: bool,
) -> str:
    m = result.metrics
    identity, wall = m["identity"], m["wall_clock"]
    lines = [
        f"# Run report: {m['scenario']}",
        "",
        f"Seed {m['seed']}, detector `{m['detector']}`, synthetic input at {m['input_fps']:g} FPS "
        f"per camera for {m['duration_s']:g} s.",
        "",
        "## Checks",
        "",
        *(f"- {'PASS' if ok else 'FAIL'}: {name}" for name, ok in checks.items()),
        "",
        "## Identity decisions",
        "",
        "| Time (s) | Track | Result | Global ID | Reason | Similarity | Rejected candidates |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for event in result.events:
        if event.kind not in ("identity_matched", "identity_no_match"):
            continue
        rejected = ", ".join(
            f"{c['global_id']} ({c['rejected']})"
            for c in event.evidence["candidates"]
            if c["rejected"]
        )
        outcome = "matched" if event.kind == "identity_matched" else "no match, new ID"
        lines.append(
            f"| {event.ts:.2f} | {event.track_id} | {outcome} | {event.global_id} "
            f"| {event.evidence['reason']} | {event.evidence.get('similarity', '-')} "
            f"| {rejected or '-'} |"
        )
    lines += [
        "",
        "## Streams and queues",
        "",
        "| Camera | In | Processed | Dropped | Max depth | Reconnects | Downtime (s) | Stale |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for camera, c in m["cameras"].items():
        lines.append(
            f"| {camera} | {c['frames_in']} | {c['frames_processed']} | {c['frames_dropped']} "
            f"| {c['max_queue_depth']} | {c['reconnects']} | {c['downtime_s']} "
            f"| {c['stale_frames_rejected']} |"
        )
    logical, work = m["logical_queue_latency"], wall["processing_latency"]
    lines += [
        "",
        "## Tracking against ground truth",
        "",
        f"- Tracked {identity['tracked_object_frames']} of {identity['visible_object_frames']} "
        f"visible object-frames ({identity['tracked_fraction']:.1%}).",
        f"- Local ID switches: {identity['local_id_switches']}. "
        f"Restarts after a long gap: {identity['local_restarts_after_gap']}.",
        f"- Global ID switches: {identity['global_id_switches']}.",
        "",
        "## Timing",
        "",
        f"- Queue wait on the logical clock (reproducible): p50 {logical['p50_ms']} ms, "
        f"p95 {logical['p95_ms']} ms.",
        f"- Processing on this machine (varies): {wall['processing_fps']} FPS, "
        f"p50 {work['p50_ms']} ms, p95 {work['p95_ms']} ms per frame.",
        "",
        "## Files",
        "",
        f"- `events.jsonl`: {len(result.events)} events, {written.added} new in `events.sqlite`.",
        f"- Stills: {', '.join(f'`{name}`' for name in stills)}.",
        "- Clip: `annotated.mp4`."
        if clip
        else "- No clip: no usable video codec here. The stills are the visual output.",
        "",
    ]
    return "\n".join(lines)
