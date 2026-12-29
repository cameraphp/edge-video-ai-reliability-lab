# Baseline results

Measured on 2026-12-29. **One laptop, small synthetic images, no neural network and no video decoding. These figures say nothing about an edge device.** See [how they were measured](../docs/performance-methodology.md).

## Environment

| Item | Value |
| --- | --- |
| CPU | Intel Core i7-8650U, 1.90 GHz, 8 logical processors |
| OS | Windows 11 |
| Python, NumPy, SciPy, OpenCV | 3.13.7, 2.6.0, 1.18.1, 5.1.0 |
| Resolution | 320x240, two cameras |
| Background load | Docker Desktop was running, with no active containers from this lab |

## Benchmark

`python -m evlab bench --out runs/bench` (10 seconds per phase, OpenCV limited to one thread)

| Measure | Paced, 15 FPS per camera | Unpaced |
| --- | --- | --- |
| Frames processed per second, both cameras | 30.0 | 291.4 |
| Processing time per frame, p50 / p95 | 2.78 / 4.43 ms | 3.07 / 5.35 ms |
| Queue plus processing, p50 / p95 | 4.60 / 7.42 ms | 8.73 / 11.05 ms |
| Mean frames waiting, both queues | 0.04 | 7.99 |
| Frames in | 300 | 12,972 |
| Frames dropped | 0 | 10,050 |
| Still queued at the end | 0 | 8 |

The unpaced phase floods the queues on purpose. Its drops show the policy working, not a fault.

These values change from run to run. The table shows the first of two runs that day. The second was slower: 230.2 FPS unpaced, and 5.42 / 10.20 ms queue plus processing when paced.

## Demo

`python -m evlab run --scenario two-camera-handoff --seed 7 --out runs/demo` (OpenCV detector, 15 FPS per camera, 16 seconds)

| Measure | Camera A | Camera B |
| --- | --- | --- |
| Frames in | 240 | 208 |
| Processed | 228 | 196 |
| Dropped | 12 | 12 |
| Reconnects | 0 | 1 |
| Failed connection attempts | 0 | 3 |
| Longest retry delay | - | 0.775 s |
| Downtime | - | 2.133 s |
| Old frames rejected | 0 | 1 |

| Identity measure, against synthetic ground truth | Value |
| --- | --- |
| Visible object-frames tracked | 295 of 299 (98.7%) |
| Local ID switches | 0 |
| Local tracks restarted after the outage | 2 |
| Global ID switches | 0 |
| Events written | 35 |
| Events added by a replay | 0 |

Two runs with seed 7 wrote byte-identical event files.

## RTSP recovery

`bash scripts/rtsp_integration.sh` (Docker 29.9.3 on the same laptop, MediaMTX 1.23.0, H.264 over TCP, 320x240 at 15 FPS)

| Measure | Value |
| --- | --- |
| Frames read before the interruption | 91 |
| Failed connection attempts while the publisher was down | 8 |
| Longest retry delay (the cap here is 2 s) | 1.784 s |
| Time without frames | 12.54 s |
| New frames required, and read, after reconnecting | 45 |

The time without frames is mostly how long the script kept the publisher stopped and how long it took to restart. It is not a recovery speed.
