"""Command line: run, bench, make-clip and rtsp-check."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def _run(args: argparse.Namespace) -> int:
    from evlab.events import EventConflict
    from evlab.report import write_outputs
    from evlab.scenario import ScenarioConfig, run_scenario

    config = ScenarioConfig(scenario=args.scenario, seed=args.seed, detector=args.detector)
    try:
        checks = write_outputs(run_scenario(config), args.out)
    except EventConflict:
        print(
            f"{args.out.as_posix()} holds events for this seed from a different version of the "
            "code. Choose a new --out folder."
        )
        return 2
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    print(f"Report: {(args.out / 'report.md').as_posix()}")
    return 0 if all(checks.values()) else 1


def _bench(args: argparse.Namespace) -> int:
    from evlab.bench import run_bench
    from evlab.report import write_json

    result = run_bench(args.seconds)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "bench.json", result)
    for mode in ("paced", "unpaced"):
        m = result[mode]
        latency = m["queue_plus_processing_latency"]
        print(
            f"{mode:8} {m['processed_fps_total']:>7} FPS total, p50 {latency['p50_ms']} ms, "
            f"p95 {latency['p95_ms']} ms, dropped {m['frames_dropped']} of {m['frames_in']}"
        )
    print(f"Results: {(args.out / 'bench.json').as_posix()}")
    return 0


def _make_clip(args: argparse.Namespace) -> int:
    """Write one raw synthetic camera view, for publishing as a test stream."""
    from evlab.scene import HEIGHT, WIDTH, two_camera_handoff

    scene, fps = two_camera_handoff(args.seed), 15.0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH, HEIGHT))
    if not writer.isOpened():
        print(f"Could not write {args.out.as_posix()}: folder not writable, or no usable codec")
        return 1
    for index in range(int(args.seconds * fps)):
        writer.write(scene.render(args.camera, index, index / fps))
    writer.release()
    print(f"Wrote {args.out.as_posix()}")
    return 0


def _rtsp_check(args: argparse.Namespace) -> int:
    from evlab.rtsp_check import run_rtsp_check

    return run_rtsp_check(args.url, args.frames_before, args.frames_after, args.timeout)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evlab", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run a reproducible scenario on a logical clock")
    run.add_argument("--scenario", default="two-camera-handoff", choices=["two-camera-handoff"])
    run.add_argument("--seed", type=int, default=7)
    run.add_argument("--detector", default="opencv", choices=["opencv", "mock"])
    run.add_argument("--out", type=Path, default=Path("runs/demo"))
    run.set_defaults(handler=_run)

    bench = commands.add_parser("bench", help="measure this machine with real threads")
    bench.add_argument("--seconds", type=float, default=10.0, help="length of each of two phases")
    bench.add_argument("--out", type=Path, default=Path("runs/bench"))
    bench.set_defaults(handler=_bench)

    clip = commands.add_parser("make-clip", help="write one raw synthetic camera view")
    clip.add_argument("--camera", default="B", choices=["A", "B"])
    clip.add_argument("--seed", type=int, default=7)
    clip.add_argument("--seconds", type=float, default=16.0)
    clip.add_argument("--out", type=Path, required=True)
    clip.set_defaults(handler=_make_clip)

    rtsp = commands.add_parser("rtsp-check", help="verify recovery on a live stream")
    rtsp.add_argument("--url", required=True)
    rtsp.add_argument("--frames-before", type=int, default=45)
    rtsp.add_argument("--frames-after", type=int, default=45)
    rtsp.add_argument("--timeout", type=float, default=120.0)
    rtsp.set_defaults(handler=_rtsp_check)

    args = parser.parse_args(argv)
    return args.handler(args)
