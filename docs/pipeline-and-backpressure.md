# Pipeline, backpressure and recovery

## When processing is too slow

Each camera has its own queue with a fixed limit (four frames by default). When it is full, the oldest frame is dropped and counted. For live video a fresh frame is worth more than a complete history, and an unbounded queue only turns overload into growing delay and memory use.

This always holds, and the tests check it after every operation:

```text
frames in = frames processed + frames dropped + frames still queued
```

The demo slows the worker down for two seconds so that drops really happen.

### A scheduling mistake worth knowing about

The first version always processed the oldest waiting frame. It looked fair and was not: one camera took all 24 drops and the other took none. Dropping the oldest frame of a full queue makes that queue look *newer*, so the other camera keeps winning. The starved camera then lost a track.

The worker now picks the camera that was served longest ago, and the loss is shared evenly. `test_overloaded_cameras_share_the_loss` guards this.

## When a stream fails

| Failure | How it is noticed | Response |
| --- | --- | --- |
| Connection drops | The read fails | Reconnect with backoff |
| Connected, but no frames arrive | Watchdog: no new frame within the limit | Close, then reconnect |
| The same old frame keeps arriving | Its timestamp is not newer, so it does not count as progress | The watchdog trips |
| A leftover frame arrives after reconnecting | Its timestamp is not newer | Rejected and logged |

**Backoff.** The delay doubles after each failed attempt, up to a cap. Each delay is then shortened by a random factor between 0.5 and 1, so a site full of cameras does not reconnect in one burst. The delay never exceeds the cap.

**What counts as recovered.** A reconnect is recorded only when a *new* frame arrives. A camera that accepts connections but sends nothing keeps backing off.

**What an outage does to tracking.** No frames arrive during an outage, so counting missed frames would not age anything. Tracks expire by elapsed time instead. When the stream returns, old tracks are deleted before matching, so an old prediction cannot claim whatever now stands in its place. Global identities last longer and can be picked up again from appearance.

## Limits of the watchdog on real streams

`OpenCVSource` blocks inside native code while it reads, so the Python watchdog cannot interrupt it. The read timeout passed to FFmpeg does that job. Network frames are stamped on arrival, so a real camera that re-sends a frozen picture is **not** detected. The frozen-frame check works only where the source supplies capture timestamps, as the synthetic one does.
