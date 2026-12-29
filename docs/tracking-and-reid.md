# Detection, tracking and cross-camera matching

## Detection

| Detector | What it is | Used for |
| --- | --- | --- |
| `opencv` (default) | Real image processing: blur, background subtraction (MOG2), threshold, morphology, contours | The demo and the benchmark |
| `mock` | Ground truth plus small seeded noise | Testing later stages on their own |

Both return the same type: box, score and class. The OpenCV score is how much of its box the moving region fills. It is not a probability. The class is always `object`.

A YOLO adapter would implement the same `detect` method. None is included, because none has been tested here.

**Where it fails.** Two touching objects become one box; a test pins this. An object that stops moving fades into the background. A camera that moves, or a sudden lighting change, would break it.

## Tracking inside one camera

1. A constant-velocity Kalman filter predicts where each track should be now.
2. The Hungarian algorithm pairs predictions with detections by box overlap. Established tracks choose before new ones.
3. Each track changes state:

```mermaid
stateDiagram-v2
  [*] --> tentative: first detection
  tentative --> confirmed: three hits in a row
  tentative --> deleted: one miss
  confirmed --> lost: no detection
  lost --> confirmed: seen again within 1 s
  lost --> deleted: unseen for more than 1 s
```

Near-identical detections of one object are merged before matching, so they cannot create a second track. Local IDs such as `B-3` are never reused.

**Where it fails.** Sharp turns during an occlusion, objects that move together, and crowds.

## Matching across cameras

This is a hand-made colour feature, **not a trained re-identification model**. It averages hue and saturation histograms from at least four clear views of the object, skipping views cut off by the image edge.

A new track is compared with every known identity. Before appearance counts, a candidate must pass these gates:

- It is not already on another track in the same camera.
- There is an allowed route between the two views.
- The travel time fits that route.
- It left and entered on the expected sides.

Then the best remaining candidate must reach a similarity of 0.75 **and** beat the runner-up by at least 0.08. Otherwise the answer is an explicit "no match" and the track gets a new global ID:

| Reason | Meaning |
| --- | --- |
| `no_reachable_candidate` | Nobody could have arrived here at this time |
| `weak_evidence` | The best candidate does not look similar enough |
| `ambiguous` | Two candidates are too close to call |

Every decision event records all candidates, their scores and why each was rejected. Identities unseen for 8 seconds expire and are never reused.

**Why refuse to guess?** Splitting one identity in two can be repaired later. Merging two different objects quietly corrupts both histories.

**Where it fails.** Two objects of the same colour cannot be told apart. Strong lighting differences between cameras would lower every score. Tracks that appear together are decided one after another, not jointly. The thresholds were chosen for this synthetic scene and have no meaning elsewhere.
