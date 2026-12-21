# A2UI and charts in Orca

## What works today

Orca already renders agent results as native cards. [Rust](../src/a2ui.rs) constructs and validates a tree of up to 64 components, six levels deep. [Model.js](../shell-plugin/orca.presence/Model.js) and [SurfaceRenderer.qml](../shell-plugin/orca.presence/SurfaceRenderer.qml) implement the local catalog. Its 13 components include metric tiles, progress bars, rows and buttons. The [usage report](../src/daemon/surfaces.rs) can display median and p95 times for recognition, routing, execution, time to first audio and total time. A general line chart is still missing.

The [A2UI project](https://github.com/a2ui-project/a2ui) describes how agents can request native interfaces using a catalog the client understands. Orca's “v1.1” label describes its own catalog. Its complete snapshots and local actions do not implement the [upstream v1.0 message protocol](https://a2ui.org/specification/v1.0-a2ui/).

## Next iteration

1. **Make controls observable.** Use existing rows for the target and the verified outcome, such as “YouTube · Filled tab” or “Video tab closed”. Keep a failed or unavailable check distinct from success. Show a short recovery step when the browser requires a gesture.
2. **Answer one question with a chart.** For “Has Orca been slower this week?”, calculate seven daily values for median and p95 time to first audio from local timing data. Include the day, unit in milliseconds, and sample count. Leave gaps for missing days. Exclude transcripts, tab names and URLs. Honor privacy settings and explain when data is unavailable.
3. **Render it locally.** Add a bounded, read-only trend component to Rust and QML, with labeled lines and a plain row fallback. Keep data readable on a narrow display, at high scaling, with reduced motion and without color. Reject extra series, out-of-range values and unknown component types. Include fixtures for no data, a single day, equal values, gaps and spikes.
4. **Add protocol interoperability when a producer needs it.** Translate the upstream `createSurface`, `updateComponents`, `updateDataModel` and `deleteSurface` messages into validated local snapshots. Pin the supported version and catalog. Exercise the adapter with upstream examples plus invalid references, cycles, late updates after deletion and replayed actions. Keep executable code out of the payload. Route privileged actions through the existing local registry, expiry and single-use nonce checks. Viewing a chart never authorizes a desktop action.

This iteration keeps the existing renderer and wire format. The proposed chart and protocol adapter are future work.
