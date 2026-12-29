# Limitations

## Scope

- This is an independent lab, not a product. It has not been deployed anywhere.
- All input is synthetic. No real camera, recorder or footage of people was used.
- There is no neural network, GPU, hardware acceleration or GStreamer pipeline.
- The cloud side is a design document.

## Known weaknesses

| Area | Limitation |
| --- | --- |
| Scene | Flat coloured boxes, fixed cameras, steady light, straight paths. Real scenes are much harder. |
| Detection | Touching objects merge. Objects that stop fade into the background. |
| Tracking | Assumes near-constant speed. Not tested on crowds or sharp turns. |
| Matching | Colour only. Same-coloured objects are reported as ambiguous. |
| Matching | High similarity scores in the demo reflect an easy scene, not a strong method. |
| Matching | Routes, travel times and thresholds are set by hand for this scene. |
| Ingest | A frozen picture on a real network stream is not detected. |
| Events | IDs are stable for the same code, seed and settings. After a code change, use a new output folder. |
| Events | The store is a local SQLite file. There is no upload. |
| Accuracy | ID switches are counted against synthetic ground truth. This is not a standard tracking benchmark. |

## Privacy

Following people across cameras is surveillance, and in many places the data is legally sensitive. This lab avoids the issue by using coloured boxes. A real project would need a lawful basis, a retention limit, access control and an impact assessment before any matching is switched on.

## Security

- The Docker test network has no route outside and publishes no ports. Containers drop all Linux capabilities.
- The test stream has no login or encryption. That is acceptable only inside that isolated network.
- Stream URLs often contain passwords. The reader does not write the URL to its events, but the FFmpeg library may print its own messages.
