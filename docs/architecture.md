# Architecture: edge device plus cloud control plane

**Status: design only.** The lab implements the processing path inside the edge device, on a CPU and with synthetic cameras. Nothing in the cloud half of this page has been built.

```mermaid
flowchart LR
  subgraph EDGE["Edge device"]
    CAM["Cameras<br/>(RTSP)"] --> ING["Ingest<br/>reconnect, watchdog"]
    ING --> Q["Bounded queues"]
    Q --> CV["Detect, track, match"]
    CV --> LOG[("Local event store")]
    LOG --> UP["Uploader<br/>design only"]
    AG["Device agent<br/>design only"]
  end
  subgraph CLOUD["Cloud control plane (design only)"]
    API["Event intake<br/>deduplicates by event ID"]
    CFG["Configuration and<br/>model versions"]
    FLEET["Fleet health"]
  end
  UP -- "at-least-once" --> API
  CFG -- "signed, versioned" --> AG
  AG -- "heartbeat, metrics" --> FLEET
```

## Decisions this design makes

| Question | Choice | Reason |
| --- | --- | --- |
| Where does video stay? | On the device. Only events leave it. | Less bandwidth and much less privacy exposure. |
| What happens when the uplink fails? | Events collect in the local store and upload later. | Detection must not depend on the internet. |
| How are repeated uploads handled? | Every event has a deterministic ID and the receiver ignores known ones. | At-least-once delivery is simple; exactly-once delivery is not realistic. |
| How does configuration reach a device? | The device pulls signed, versioned bundles and keeps the last working one. | A bad rollout can be reversed without a site visit. |
| Who decides cross-camera identity? | The device, for cameras on the same site. | It keeps working offline. Matching across sites is a different problem. |

The lab proves the parts this depends on: deterministic event IDs and a store that ignores replays. The uploader, device agent and cloud services are not written.

## Questions to settle before building it for real

- How many cameras per device, at what resolution and frame rate?
- What delay is acceptable between something happening and the event arriving?
- Which mistake costs more: merging two identities, or splitting one?
- How much local storage is there, and how long may an outage last before events are lost?
- What does local law require for retention, consent and signage?
