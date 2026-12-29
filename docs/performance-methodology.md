# How performance is measured

There are two modes, because reproducible decisions and honest timings need opposite things.

| | Scenario mode (`evlab run`) | Benchmark mode (`evlab bench`) |
| --- | --- | --- |
| Clock | Logical | Real |
| Threads | One | One reader per camera plus one worker |
| Same seed, same decisions | Yes, and tested | Not promised |
| Purpose | Prove behaviour | Describe one machine |

## Benchmark method

- Frames are drawn before the clock starts, so drawing them is not counted.
- Measured work: detection, tracking, colour features, matching and event creation. Video decoding, network and disk are **not** included.
- OpenCV is limited to one thread.
- **Paced** phase: each camera delivers 15 FPS. It shows latency under normal load.
- **Unpaced** phase: cameras deliver faster than the worker can process. It shows the processing ceiling and exercises the drop policy.
- Latency is measured per frame, from entering the queue to the end of processing. p50 is the median; p95 is the value that 95% of frames stay under.

No test asserts a speed. A test that fails because a laptop was busy teaches nothing.

## What the numbers do not tell you

They describe one laptop processing small synthetic images with a classical detector. **They say nothing about throughput on an edge device**, with a neural network, at camera resolution, or with real video decoding. Those must be measured on the target hardware.
