# Edge Video AI Reliability Lab

[![CI](https://github.com/cameraphp/edge-video-ai-reliability-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/cameraphp/edge-video-ai-reliability-lab/actions/workflows/ci.yml)

An independent lab, on synthetic data, showing how a two-camera video pipeline keeps track of objects when a camera drops out and processing falls behind.

![Four moments from the demo. Object G2 leaves camera A, is recognised in camera B, camera B disconnects, and after it returns the objects have new local IDs but the same global IDs.](docs/assets/handoff.jpg)

*Real output of the demo command below. `B-3` is a local track ID inside camera B. `G2` is the global ID that follows the object across cameras.*

## What it demonstrates

- **Recovery:** camera B disconnects for two seconds. The reader reconnects with capped backoff, rejects a leftover old frame, and the global IDs survive.
- **Overload:** when processing is too slow, the oldest frames are dropped, and every one is counted.
- **Cross-camera matching that can say no:** weak or ambiguous evidence gives "no match", not a guess.
- **Traceable decisions:** each one is an event with its scores, thresholds and rejected candidates. Replaying a run adds no duplicates.

## What it does not claim

- It is not a production system, and it has never been connected to a real camera or recorder.
- It contains no neural network. Detection is classical OpenCV image processing, and matching compares colours. **It is not a trained re-identification model.**
- Its speed figures come from a laptop and small synthetic images. They say nothing about an edge device.

## Quick start

Requires Python 3.13. No GPU, no model download, no FFmpeg install.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1        # Linux or macOS: source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m evlab run --scenario two-camera-handoff --seed 7 --out runs/demo
```

The output folder holds `report.md` (start here), `annotated.mp4`, `frames/`, `metrics.json`, `events.jsonl` and `events.sqlite`.

Tests and benchmark:

```powershell
python -m pytest -q
python -m evlab bench --out runs/bench
```

With Docker:

```bash
docker build -t evlab:local .
docker run --rm evlab:local              # the demo, printing its checks
bash scripts/rtsp_integration.sh         # recovery on a real RTSP stream
```

## Architecture

```mermaid
flowchart LR
  CA["Camera A"] --> RA["Reader<br/>reconnect, watchdog"]
  CB["Camera B<br/>scheduled faults"] --> RB["Reader<br/>reconnect, watchdog"]
  RA --> QA[["Bounded queue"]]
  RB --> QB[["Bounded queue"]]
  QA --> DET["Detector<br/>OpenCV or mock"]
  QB --> DET
  DET --> TRK["Tracker per camera<br/>Kalman, Hungarian"]
  TRK --> MATCH["Cross-camera matcher<br/>colour, route, time"]
  TRK --> EV[("Event store<br/>SQLite")]
  MATCH --> EV
  EV -.-> CLOUD["Cloud control plane"]
  classDef synthetic fill:#fff3cd,stroke:#b58900,color:#222
  classDef real fill:#d9ead3,stroke:#38761d,color:#222
  classDef design fill:#eeeeee,stroke:#888888,color:#222,stroke-dasharray:4
  class CA,CB synthetic
  class RA,RB,QA,QB,DET,TRK,MATCH,EV real
  class CLOUD design
```

Yellow is synthetic input, green is working code, and dashed grey is [design only](docs/architecture.md).

**RTSP status: verified on 2026-12-29**, locally in Docker and in [this CI run](https://github.com/cameraphp/edge-video-ai-reliability-lab/actions/runs/52632303583). The test reads a generated clip from a real RTSP server, stops the publisher, starts it again, and requires new frames to arrive. The server is a test container, not a camera.

## Backpressure, failure and recovery

| Situation | Behaviour |
| --- | --- |
| Processing too slow | The queue stays at four frames per camera, drops the oldest and counts it. Loss is shared between cameras. |
| Connection lost | Retries with growing, randomised delays that never exceed a cap. |
| Connected but silent, or repeating an old frame | A watchdog closes the stream and reconnects. |
| Outage longer than the track limit | Local tracks end. Global identities can be picked up again. |

[More detail](docs/pipeline-and-backpressure.md), including a scheduling mistake in the first version that made one camera take all the losses.

## Image processing, tracking and matching

| Step | How it works | Where it fails |
| --- | --- | --- |
| Detection | Background subtraction, threshold, morphology, contours | Touching objects merge. Stopped objects fade out. |
| Tracking | Kalman prediction, Hungarian assignment, and tentative, confirmed, lost and deleted states | Crowds and sharp turns |
| Matching | Colour histogram, allowed only on plausible routes and travel times | Two objects of the same colour: it reports "ambiguous" |

[More detail](docs/tracking-and-reid.md)

## Measured results

Demo, seed 7, scored against synthetic ground truth:

| Result | Value |
| --- | --- |
| Global ID switches | 0 |
| Visible object-frames tracked | 295 of 299 |
| Frames dropped during the slowdown | 12 per camera |
| Camera B downtime (2 s outage plus retry delay) | 2.13 s |

The scene is deliberately simple, so these show that the logic works, not how accurate it would be on real video. Timings, hardware and commands are in [the baseline results](reports/baseline-results.md), and the method is [here](docs/performance-methodology.md).

## Security, privacy and limitations

- No footage of people, no credentials and no network access in the demo.
- The Docker test network is isolated and publishes no ports.
- Following people across cameras is surveillance. A real project needs a lawful basis, retention limits and access control first.
- The full list of weaknesses is in [limitations](docs/limitations.md).

## How this applies to advisory work

The code is small, but the questions behind it come up in any multi-camera project:

- What should happen when a camera fails, and how will anyone notice?
- When the hardware cannot keep up, which frames may be lost, and is the loss visible?
- Is it worse to merge two identities or to split one?
- Can you explain afterwards why the system made a decision?
- Which figures were measured on the target device, and which are assumptions?

## License

[MIT](LICENSE). Third-party dependencies keep their own licenses.
