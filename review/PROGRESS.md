# Orca release evidence · 21 December 2026

**Provisional grade B+.** A− still requires physical-device measurements and broader interruption and privacy tests. The working tree is based on `18effa5` with uncommitted changes. The sections below record successive builds on one Apple M1 Pro Linux machine, newest first.

## Foreground control and conversation recovery

At **23:44:55 IST** the user service started the new release (daemon SHA-256 prefix `c4edaa3cd5e9`, desktop bundle `ui-26a905133fac`). The running executable, installed binaries and desktop plugin matched the build. The existing configuration was unchanged. Wake and Conversation stayed on. Brave reconnected with both `youtube_player_fullscreen` and `focused_video_close`. All four static and nine live setup checks passed.

Review of 42 recent turns on this machine showed a YouTube follow-up routed to local files, a correction treated as a tab-close request, and a lost search goal. The revised Live session keeps a bounded history of user requests across eligible reconnects, buffers up to six seconds of incoming audio while reconnecting and gives a speaker more time to finish a sentence. It excludes page content, tool results and prior grants from the handoff. Scoped controls now distinguish leaving fullscreen, closing a verified foreground video, closing the current window and sending Escape.

| Check | Result |
| --- | --- |
| Installed release | 19 isolated [replay scenarios](replay.py) passed, including simulated Hyprland and browser targets. The headless desktop checks passed, including the glow and draft expiry. |
| Browser | 55 extension tests passed. A local Chromium fixture reproduced the overlapping page, then verified the updated player covered the page, kept controls usable and restored the layout. The fixture also exercised close eligibility and draft readback. |
| Rust | 996 regular checks and four separate local model checks passed. Three paid provider evaluations were skipped. An initial debug compilation exceeded the isolated build memory limit and lost its compiler process. Reducing test debug information and using one build job completed the suite within the cap. |
| Integration | Formatting, Clippy, Rustdoc, dependency order, cross-language contracts, version parity, installer checks and installed plugin validation passed. |

Still pending are the [physical microphone, live provider and real YouTube retests](LOCAL_TEST.md). No public post was attempted. [A2UI and chart work](A2UI.md) remains a separate next step.

## Conversation, interruption and installation

At **23:07:08 IST** the local service restarted after the conversation window expired. The running daemon matched the release executable (SHA-256 prefix `d6f55e7d3655c551`), and all three installed binaries and the packaged plugin matched their build outputs. All 17 isolated replay checks passed against the installed executables. The installer confirmed UI bundle `ui-a51fbd6fd2c6`. The native shell reported a 1060 × 94 preview on DP-3 and cleared it after three seconds.

All four static and nine live checks passed. The browser reported player controls, and echo cancellation and interruption detection were active on the built-in speakers. Cloud, Conversation and wake detection were on. Installation preserved the existing config file. The previous binaries, unit and plugin were backed up locally. The user slice reported no new out-of-memory kills.

The [Now tab](now-draft.png) shows the latest eligible X draft and remaining time. Reading it does not extend its lifetime. The handoff stays in memory and expires after five minutes of inactivity on this workstation. Privacy mode disables it. Copying text can put it in system clipboard history. The [System tab](setup-checks.png) reports setup problems and offers a local speech test. Both images use synthetic data from an isolated desktop.

| Check | Result |
| --- | --- |
| Speech and conversation | Live playback targets a 40 ms software lead. With a quieter synthetic voice underneath, the detector triggered after 160 ms for “Wait, stop” and 192 ms for “Cancel”. These are detector timings. Real room echo and the delay to audible silence still need checking. |
| Continuity | Automated cases cover a correction after a detour, readback without replacement, incomplete edits, expiry, reset, the same approval across input methods and cancellation during setup. “Set a timer for ten” accepts “Minutes” once within 20 seconds, unless the user cancels or changes tasks. |
| Test suites | 981 Rust tests passed plus four installed-model checks. Three provider evaluations were skipped. The 300 text development cases are separate from the [reserved recordings](SPOKEN_EVALUATION.md). All 51 browser tests passed. Chromium verified simulated player and draft pages. No public post was attempted. |
| Installation | A clean install and an upgrade in a temporary home preserved customized settings and produced matching binaries and QML. [Installer tests](../scripts/check-install.py) cover disabled activation, stale shell recovery, an already current UI and a failed reload. |

The release benchmark used one cold and 100 warm responses, then 100 cancellations, under a 380% CPU quota and 1,750 MiB memory limit. It used the local Kokoro voice, a simulated recorder and recognizer, and a test player. The first answer took 1,058 ms to reach the first PCM write. Warm push-to-talk release to first write was 655 ms median and 835 ms p95. The largest component was speech preparation through the first write at 620 ms median. Daemon cancellation to stalled test player exit was 0.38 ms median and 0.57 ms p95. A final “Hear the time” request produced speech with no follow-up capture or extra conversational turn. Machine load and quotas differ from the earlier debug measurements.

Use `ORCA_REPLAY_BIN="$PWD/target/release" python3 -B review/benchmark.py --warm 100 --interruptions 100` with Kokoro and ONNX Runtime installed. Use the [local test guide](LOCAL_TEST.md) to check real speech, the player and a signed-in draft without publishing.

## Desktop retest and release checks

The previous local restart completed at 22:37:45 IST on 21 December. The running daemon and all three installed executables matched the release build. All 15 replay checks passed against the installed binaries. The shell reported the glow on DP-3, the connected Brave extension advertised player fullscreen, and echo cancellation and interruption detection were active on the built-in speakers.

The earlier daemon was current, but Omarchy had cached the older QML. The installer and Arch package now build content-specific QML paths. The preview on the active monitor covered 1060 × 94 logical pixels and disappeared at idle. A [native speaking example](interrupt-glow.png) uses a private headless compositor with sample text.

| Verification | Observed result |
| --- | --- |
| Serial workspace tests | 964 passed. The four local audio tests passed separately. Three provider evaluations remained disabled. |
| Synthetic speech through the installed Silero detector | “Cancel” cut after 256 ms and “Wait, stop” after 160 ms. With a synthetic residual voice starting 192 ms earlier, the detector triggered 192 ms and 160 ms after the interrupting speech began. These figures measure detector frames, excluding microphone and speaker latency. |
| Draft continuity | A clarification, a detour and an edit preserved the last usable X draft. Stale, incomplete and interrupted edits, expiry and reset prevent reuse. The no-tool recovery fixture reached the browser executor once and correctly reported its missing backend. |
| Browser | 51 extension tests passed. An isolated Chromium profile verified the live DOM on local pages with simulated addresses. The player filled the tab and restored its bounds on voice exit, Escape and navigation. A multilingual two-line draft survived editor readback. A manual edit invalidated its previous review. |
| Project lookup | The installed executables resolved voice aliases, separate project variants, an ambiguous name and an escaping symlink in a temporary home. The file opener was a test stub. |
| UI and contracts | The native shell test exercised captions, the action result, cancellation, preview takeover, edge and disabled modes. Strict Clippy, formatting, the module dependency check, version parity and cross-language contracts passed. |

The [local test guide](LOCAL_TEST.md) covers the remaining physical microphone, real account and live player checks. No public post was submitted during this run. No grade increase is justified until the physical and signed-in flows pass repeatably.

Reproduce the isolated desktop and browser checks with the following commands.

```bash
node scripts/check-browser-dom.mjs
node --test --test-concurrency=1 extension/orca-browser-bridge/tests/*.mjs
python3 -B shell-plugin/orca.presence/tests/headless.py
node shell-plugin/orca.presence/tests/model_test.mjs
ORCA_REPLAY_BIN="$HOME/.local/bin" python3 -B review/replay.py
```

## Voice continuity and browser review · 21 December 2026

The selected Rust suites passed 925 tests, including the speech fixture and two wake benchmarks. The extension passed 47 tests. Strict Clippy, formatting, plugin model tests, the module check and cross-language contracts passed. The live provider evaluations were outside this run.

The updated [native views](native-voice.png) were rendered with synthetic text in isolated Qt sessions. Tests cover brief detours, a split Cloud reply, a fresh connection, expiry, explicit reset, stale browser activity, interrupted tools and corrections. The extension ran 100 additional simulated changes to the reviewed account, draft, audience or attachments. None triggered a submission. No real post was made. The opt-in [Gemini experiments](GEMINI.md) have local wire tests only.

On this workstation the default incremental library test build exceeded its resource budget. Disabling incremental compilation and debug symbols for this package allowed the full library suite to finish with the memory cap intact. Run each command separately.

```bash
systemd-run --user --scope -q -p MemoryHigh=2220M -p MemoryMax=2304M -p MemorySwapMax=800M -p CPUQuota=160% -- nice -n 10 env CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 RAYON_NUM_THREADS=1 RUST_TEST_THREADS=1 cargo test --config 'profile.test.package.orca.debug=0' --config 'profile.test.package.orca.codegen-units=128' --locked -p orca --lib --bins --test everyday_speech
systemd-run --user --scope -q -p MemoryHigh=2220M -p MemoryMax=2304M -p MemorySwapMax=800M -p CPUQuota=160% -- nice -n 10 env CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 RAYON_NUM_THREADS=1 cargo build --config 'profile.release.package.orca.codegen-units=16' --locked --release --workspace --bins
ORCA_REPLAY_BIN="$HOME/.local/bin" python3 -B review/replay.py
```

The optimized release was installed locally at 21:33 IST and matched the running daemon byte for byte. The CLI, native host and plugin files matched as well. All four doctor checks passed. All six isolated replay scenarios passed on the installed binaries. Cloud, Conversation, wake detection and echo cancellation were active following the restart. Voice review is enabled on this desktop with a separate 64 MiB local Moonshine copy. The existing Superwhisper selection, Flash-Lite brain and live model were preserved. The Duplex preview remains off. Brave points at this checkout. Its unpacked extension needs a reload before testing the updated browser behavior.

The local speech fixture uses the installed Silero detector and Moonshine with three synthetic phrases. The positive answer, cancel and qualified correction were recognized as expected. A live microphone, speaker echo and a signed-in composer still need the [desktop checks](LOCAL_TEST.md). The desktop test should leave the draft unpublished.

## Local installation · 21 December 2026

After the debug measurements, the optimized build was installed with `./install.sh --skip-build` following `cargo build --release --locked --workspace --bins`. The running daemon matched the release executable byte for byte. The installed CLI, browser host and shell plugin also matched. The service was enabled, the browser bridge connected and all four doctor checks passed. The original configuration, environment file, keybindings and shell settings were unchanged.

All six [replay scenarios](replay.py) passed using the installed executables in temporary homes. The timer, volume and file dialogues also passed in Local mode with an unreachable model endpoint. These checks used simulated inputs. The [hands-on checklist](LOCAL_TEST.md) covers real listening, playback and interruptions.

## Voice and browser retest · 21 December 2026

The first desktop trial found two distinct browser issues. The planner sent an invalid composer ID and then conflicting target fields. Neither attempt reached approval. Later unrelated commands inherited restrictions from the same remote context. The planner now receives one target field and can correct a rejected text-field choice once. A completed answer involving untrusted output starts a fresh Cloud conversation context before the next request. This can drop continuity about the page. Approval remains in place for publishing.

During Cloud conversation, a bounded playback queue keeps microphone processing independent of PipeWire writes. The existing speech detector can stop local playback on a supported audio route. Orca reduces its own PCM amplitude by half during two-way playback on built-in speakers. Wake requests with Conversation off can allow a short reply after a question or collaborative request. Use the [retest prompts](LOCAL_TEST.md) to check the real microphone, speakers and X composer. Automated tests used no live X account.

The unrestricted test run coincided with a terminal group being killed by systemd-oomd. The repeat run used one compiler job and one test thread. The Orca library suite passed 827 tests with two benchmarks ignored. For this workstation use separate scopes for the two commands and let each finish before starting the next.

```bash
systemd-run --user --scope -q -p MemoryHigh=2150M -p MemoryMax=2304M -p MemorySwapMax=512M -p CPUQuota=160% -- nice -n 10 env CARGO_BUILD_JOBS=1 RAYON_NUM_THREADS=1 cargo test --locked --package orca --lib -- --test-threads=1
systemd-run --user --scope -q -p MemoryHigh=2150M -p MemoryMax=2304M -p MemorySwapMax=512M -p CPUQuota=160% -- nice -n 10 env CARGO_BUILD_JOBS=1 RAYON_NUM_THREADS=1 cargo build --config 'profile.release.package.orca.codegen-units=16' --locked -j 1 --release --package orca --bins
```

The updated release was installed at 20:35 IST. The active executable matched the release build, the browser reconnected, all four doctor checks passed, and six isolated scenarios passed against the installed binaries. Cloud, Conversation, wake detection and speaker echo cancellation were active after restart. The [voice control preview](voice-preview.png) uses sample text and the workstation theme. The offscreen render shows listening, interruption, follow-up and browser activity.

## What now works in the isolated daemon

| Scenario | Observed result |
| --- | --- |
| Escape or a new press while transcription is paused | Hold and toggle cancelled cleanly. No new timer, recording or delayed success appeared. |
| Kill the daemon during capture or transcription | The recorder or recognizer exited. Restart removed the abandoned WAV and preserved a user file with a similar name. Separate tests protect concurrent captures, replacements and symlinks. |
| Switch between Hybrid and Local during a delayed model response | The first request was cancelled in either direction. Only the new model got the next request. Both model endpoints were loopback fixtures. |
| Correct ten to five minutes | The timer list contained one 300-second entry. A missing unit and a compound correction prompted for clarification without creating timers. |
| Make it quieter, then ask for a little more | The same output received two lower commands. Changing the output or asking about the time first prevented a further adjustment. |
| Find a résumé and pick the second match | A single-use offer opened exactly the second file. Editing it, declining the offer or changing topics prevented a later bare selection. |
| Decline an action or ask about a tab-closing phrase | The local response made zero requests to either simulated provider. The model tool policy independently denied the tested calls. |

The [replay](replay.py) runs in [CI](../.github/workflows/ci.yml). It waits for the recorder pipe to drain, uses temporary homes and checks final state. A deliberately wrong expected timer count raised an assertion. The expanded replay completed 20 consecutive runs.

## Software timing

The [benchmark](benchmark.py) runs the real daemon, CLI, local router, espeak-ng and Kokoro v1.0 FP32 with the default voice. A synthetic recorder and recognizer issue a time question. A sink process consumes PCM without playing sound. A second sequence deliberately stalls the sink after it reads a sample, then issues cancel. Each sample must have a complete, ordered timeline. The first request starts with a fresh daemon and includes any overlap between capture and model prewarming.

| Interval | First request | Warm median | Warm p95 |
| --- | ---: | ---: | ---: |
| Release to first PCM write | 709.695 ms | 340.428 ms | 366.510 ms |
| Routing complete to first PCM write | 676.256 ms | 300.726 ms | 323.122 ms |
| Stub recognition including subprocess startup | 32.381 ms | 37.828 ms | 45.964 ms |
| Release to capture stop and WAV finalization | 0.717 ms | 0.673 ms | 1.742 ms |
| Daemon cancellation to stalled player exit | — | 0.483 ms | 0.751 ms |

The run included one initial answer, 100 warm answers and 100 additional interrupted answers. The three largest median delays were speech preparation through the first write, the recognition stub and the recording shutdown. Median routing itself took 0.095 ms. Profile synthesis and playback startup first. A real recognizer may change that priority.

These measurements exclude physical key travel, the interval before the daemon handles the request, real speech recognition, driver buffering and room acoustics. No physical microphone, headset, speaker or cloud latency has been scored. The answer changes with the clock. Recheck with a fixed spoken answer before comparing optimizations.

The two installed-model wake benchmarks also passed with deterministic input. Wake inference plus voice activity detection averaged 1.803 ms per 80 ms frame. Processing the buffered 1.44 seconds of prior audio averaged 27.88 ms. Neither measure evaluates false wakes or missed speech.

## Verification

- 921 Rust tests passed with sandbox tests required. The standard run ignored two wake benchmarks, run separately, and three live provider evaluations.
- 41 extension tests passed. The shell model, QML lint, contract, version, module dependency, formatting, Clippy, Rustdoc and whitespace checks passed.
- [Live state tests](../src/live/session.rs) ran 1,000 fixed seeds of 48 steps. The checks cover setup, blocking calls, duplicates, stale completions, microphone frames, cancellation and remote close. They also check every two-cut split of “Local mode is useful.” These are deterministic state transitions, separate from device and network tests.
- [Text development tests](../tests/everyday_speech.rs) cover 50 phrases with four forms each. The [100 reserved evaluation goals](SPOKEN_EVALUATION.md) still need independent speech recordings.

From the repository root on Linux, run the following commands. The last two require locally installed models.

```bash
cargo build --locked --bins
python3 review/replay.py
cargo test --locked --workspace --all-targets
cargo test --locked --lib wake::tests::bench_ -- --ignored --nocapture --test-threads=1
python3 -B review/benchmark.py
```

## Remaining release gates

1. Measure actual speech end, audible reply onset and silence after interruption on both machines, using both output paths. Cover wake, push-to-talk, follow-ups and echo. Keep failures in the score.
2. Exercise every cancellation boundary with real devices and test every outbound path under Local mode. Previously running jobs remain independent. Check their visibility and cancellation controls. Crash recovery here covers managed push-to-talk recordings in the current private directory.
3. Verify first run, repair guidance, provider failures, on-shell indicators, browser submissions, job approval and recovery, upgrades and rollback. No external account or paid provider was exercised.
4. Collect the reserved speech cases, run the eight-hour mixed workload and complete the opt-in seven-day pilot with ten new users on an identified release candidate. Hold promotion if any release blocker appears.
