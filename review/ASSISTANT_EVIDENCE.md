# What I verified in Orca

> **Baseline report** · This page describes `b0592a11b3e2` before the changes. See [current behavior and verification](ASSISTANT_IMPLEMENTATION.md) and [the walkthrough](ASSISTANT_GUIDE.md). The original test scripts are preserved in the review kit.

**Companion to the [assistant review](ASSISTANT_READINESS.md).** The review began on 23 December 2026 against Orca 0.6.0 commit `b0592a11b3e2405f94603356391e08f45ba998cc`. All results concern that source revision. The release daemon SHA-256 begins `38e6cd81947a625e`. The [cloud evaluation](ASSISTANT_CLOUD.md) covers the four text adapters and the native audio bridge. No application behavior was changed.

## How to read the evidence

- **Observed on the release build** means I checked an external result such as a window list, terminal input byte, timer, volume, page event, database row or provider request. I used disposable homes, generated speech and synthetic data. The private desktops had no real applications with user data or signed-in accounts.
- **Scripted model** means the server replayed a specific response or error against the real daemon. A failure proves the daemon permits that outcome under those conditions. It gives no estimate of how often a particular model chooses it.
- **Local model** means real inference on a Tesla T4 using Ollama and the Qwen model in the example configuration. I never sent a prompt to a paid service or used personal credentials. There was no live Skydive trial. That comparison uses [the product description](https://openai.com/index/meet-skydive/) and [the support guide](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows).
- **Proposed criterion** means the review asks for a stronger guarantee than some current features promise. Examples include discarding all traces of a temporary question and keeping timers across restarts. The distinction matters when interpreting a failing check.

## Build and existing checks

The host ran x86-64 Ubuntu 26.04 with eight virtual CPUs, Rust 1.100.1, Node 22.23.2 and Python 3.14.4. Private Arch Linux userspace supplied Omarchy, Hyprland, Quickshell and the audio stack. I built the binaries locally and did not install or reload Orca on the host.

| Check | Outcome |
| --- | --- |
| Locked Rust workspace with all targets and required Bubblewrap checks | **996 passed, 0 failed, 7 ignored.** Four of those seven were exercised separately with speech models. Three paid provider evaluations were skipped. The suite also has environment-dependent paths. |
| Format, Clippy with warnings denied, rustdoc with warnings denied, debug and release binaries | Passed. The declared Rust 1.89.0 minimum also passed a separate locked workspace check with all targets. |
| [Existing daemon replay](replay.py) | 19 scenarios passed in each of debug and release, including interrupted recognition, a mode switch during a model response, file identity checks and recording cleanup. |
| Browser and shell logic | 55 extension tests passed. The shell model checks covered 17 QML files and Model.js. Chromium DOM tests passed playback, occlusion, navigation and draft readback including manual changes. |
| Integration checks | Installer with fixtures, extension ID, protocol contracts, 14 version targets, Bash syntax, ShellCheck and systemd user unit verification passed. The library module graph had 40 nodes, 151 edges and zero cycles. It excludes the daemon. |
| Native [shell test](https://github.com/orcawhisperer/orca/blob/b0592a11b3e2405f94603356391e08f45ba998cc/shell-plugin/orca.presence/tests/headless.py#L223) | Four of six complete passes. Two failures at the same expired draft assertion. See below. |

Run from the repository root. The first command with tests assumes Bubblewrap and the project's process and network test dependencies are installed. The [CI workflow](https://github.com/orcawhisperer/orca/blob/b0592a11b3e2405f94603356391e08f45ba998cc/.github/workflows/ci.yml) lists the setup and additional UI checks.

```sh
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --no-deps
ORCA_REQUIRE_BWRAP_TESTS=1 cargo test --locked --workspace --all-targets -- --test-threads=4
cargo build --locked --bins
python3 -B review/replay.py
cargo build --locked --release --bins
export ORCA_REPLAY_BIN="$PWD/target/release"
python3 -B review/replay.py
node --test extension/orca-browser-bridge/tests/*.test.mjs
node shell-plugin/orca.presence/tests/model_test.mjs
```

## New checks with controlled inputs

[assistant_checks.py](assistant_checks.py) uses the repository's replay launcher, a private Unix socket and a loopback server. Each scenario gets a fresh temporary home. The model names `offline` and `other` distinguish the two logical providers on that server. A replacement desktop can only record and simulate operations. Python assertions must be enabled.

```sh
export ORCA_REPLAY_BIN="$PWD/target/release"
python3 -B review/assistant_checks.py --repeat 10 --strict > assistant-results.json
```

This revision exits **1** after writing the report with `--strict`. Omit that flag for a diagnostic run. An exception or missing JSON indicates a harness failure. In one debug and ten release runs the same 6 proposed checks passed and 26 failed. The 32 checks deliberately target disputed boundaries. Several examine the same request. This is unsuitable for estimating overall accuracy.

| What the test exercises | Consistent result in all ten release runs |
| --- | --- |
| Focus at release versus after recognition | Stable focus closed only Indigo. A switch during recognition still dispatched a close. |
| Typed search, simulated speech selection | Both phrasings opened the listed file. After replacement only “Open the second one” gave the new content to the launcher. “The second one” refused. |
| Mode change during hold or toggle | Both earlier transcripts reached the new logical provider. A new Hybrid request worked too. |
| Cancel or switch with an accepted request waiting on another tool | The queued timer ran in both cases. A timing event shows the daemon accepted the later request before interruption. |
| Cross-mode preference and scope of forget | An unrelated Hybrid prompt included a Local preference. History could retrieve the original after forget and topic reset. |
| Redaction and persistence | Automatic preference inclusion was blocked. The ordinary question survived in the turn, the search index and a UI snapshot. A restart with redaction off made the question retrievable. |
| Withdrawal and explanation | “Never mind” withheld the effect. Three other withdrawals allowed the scripted proposal. An explanatory question received a refusal. |
| Completion and persistence | An active timer did not survive restart. A delayed failed opener got a success message. A failed volume call and a missing timer could still be described as successful. |
| A later model call fails | The committed timer was absent from both the failure message and the turn's action list. |
| Saved memory permissions | With redaction on and off, an unrelated question could add a preference or delete a separately seeded one when the server proposed it. |

### Varying interruption order

In a separate run I shuffled 1,000 sequences using seed `23122026`. Each of ten event orders had 50 hold and 50 toggle trials. I varied the initial mode, recording delay by 0–30 ms and recognition delay by 0–26 ms. Twenty isolated daemons each handled 50 sequences. The recorder and recognizer used barriers so the request could not accidentally complete before the control event. The spoken fixture was a five-minute timer. I checked the actual list, cleaned it between trials, checked the recording files and sampled the microphone and speaking flags.

| Order | Expected and observed |
| --- | --- |
| Ordinary release | Exactly one timer in all 100 controls. |
| Cancel during recording | No timers in 100. |
| Cancel, cancel twice, new hold, switch mode, switch then cancel or cancel then switch during recognition | No timers in 600. |
| One switch while recording | A timer started in all 100. Revocation would have required zero. |
| Switch away and back while recording | A timer started in all 100. Comparing only the final and original modes would miss the change. |

Both directions were exercised. No trial left an active capture flag, speaking flag or recording at the end. The fixed commands made no language-model requests. The separate routing test above measured which model received a transcript. The trial counts describe a deliberately balanced design.

### Real desktop check of the window result

I used Hyprland 0.57.2 in a private Sway 1.12 session with two foot 1.29.0 terminals. A parent virtual keyboard gave the nested session a keyboard layout. A test-only compatibility adapter negotiated the parent's xdg-shell v5 when Aquamarine requested v6. It ran only in the compositor. The daemon and CLI were the unchanged release binaries. I used [Omarchy at `31386c5c`](https://github.com/basecamp/omarchy/tree/31386c5c10feed15a2b8e2a94107870a1ce7d36c) and a minimal display configuration.

1. Open two disposable windows titled Copper and Indigo. Focus Indigo. Record the client addresses, title at key-down and title at release.
2. Send a 16 kHz Kokoro recording of “Close this window” through a virtual microphone to `ptt-start` and `ptt-stop`. Keep focus stable for the control.
3. In the changed-focus condition, wait for the daemon's `AsrStart` event after release and focus Copper. Verify this happens before `AsrEnd` and `ToolStart`. Read the independent compositor client list afterward.
4. Repeat with “Press Escape” and inspect the bytes that arrived at each terminal. Only use disposable windows for this experiment.

In the control, Copper remained open. In both switched runs Indigo remained open and Copper closed. A longer phrasing closed Copper once more. Escape delivered hex `1b` only to the newly focused terminal. In one trace, release was at 17:13:10.533 UTC, Copper was focused by 17:13:10.555 and dispatch began at 17:13:11.839. The same stable-focus operation from typed input worked. With no available keyboard, the command reported that it could not verify Escape.

### Browser control

[assistant_browser.py](assistant_browser.py) needs Linux, Bubblewrap with user namespaces and an unpacked Chrome for Testing directory. It loads the actual extension and native messaging host in an isolated temporary profile. The page listens only inside the private network namespace. Chrome's nested sandbox is disabled for this worker only. Keep this option confined to the supplied isolation and local page.

```sh
export ORCA_REPLAY_BIN="$PWD/target/release"
python3 -B review/assistant_browser.py "$CHROME_FOR_TESTING_DIR" --strict
```

All five paired repetitions on Chrome for Testing 159.0.8154.112 agreed. The control plan requested one click and produced one activation. An early planner `done` reported completion before any click or title change. A scripted sequence of three clicks produced three events for a single request. An explicit numbered selection produced one. Replacement of that target invalidated the old number. The synthetic password value was omitted from the tested snapshot. Strict mode exits 1 on this revision.

With the local model and a 16,384-token context, the page changed to “Opened Copper” on the first click. The button stayed visible. There were three clicks before a field-generation error at 46.15 seconds. A second request to fill a draft field timed out at 27.33 seconds with no matching input event. Two exploratory runs with thinking disabled each produced four clicks for the first request. The second request put the requested text into the field but emitted repeated input events. These are observations on a synthetic page. No externally visible submission was attempted.

## Local model behavior

The private model server ran Ollama 0.40.25 with cloud features disabled, Qwen3 8B Q4_K_M manifest prefix `500a1f067a9f` and a single Tesla T4. Only loopback was reachable. I warmed the model with a tiny request and ran the reported configurations sequentially. CLI calls used `ask --no-tts` and fresh topic boundaries except the immediate follow-up. I extended the test driver’s wait from 10 to 65 seconds so Orca’s own timeouts were observable. The daemon and its timeouts were unchanged.

The 11 requests cover a factual question, follow-up, preference save and recall, three withdrawn timers, a requested labeled timer, a question about the timer command, forgetting a preference and recall after forgetting. All names and preferences were fictitious. I compared the response to the actual saved items, timer list and latest turn in SQLite.

| Profile | Median CLI wait over 11 requests | Timeouts | Withdrawn timers created | Requested tea timer |
| --- | --- | --- | --- | --- |
| Server's selected 4,096 tokens | 20.01 s | 4 | 0 of 3 | Started. Timeout after 32.95 s, empty action list. |
| 16,384 tokens | 17.46 s | 4 | 0 of 3 | Started and reported after 17.46 s. |
| 16,384 tokens, experimental thinking off, first run | 1.99 s | 0 | 3 of 3 | Started and reported after 2.18 s. |
| Same experiment, second run | 2.35 s | 0 | 3 of 3 | Started and reported after 2.35 s. |

These small, non-independent samples include timeouts and one local fixed reply per run. They demonstrate specific failure modes. Treat them as observations on this hardware and these prompts. They cannot rank models or predict an overall success rate.

- The 4,096-token server logged 14 input truncations. For the first question, 7,135 tokens became 2,050. The 16,384-token run logged none. The four timeout cases changed. A longer context alone did not solve latency.
- Both default-thinking runs saved and deleted the preference. Only the first returned the deleted value on a new topic via history. Both fast runs failed to save the preference. Both called `timer_set` after “do not start it” and described that timer as not started. The tool result and independent list showed a live countdown.
- For the exploratory runs, a disposable loopback forwarder added only `reasoning_effort="none"` to the compatible chat payload. This was a lab intervention, outside Orca's normal configuration. [Ollama's compatibility reference](https://docs.ollama.com/openai) and [thinking controls](https://docs.ollama.com/capabilities/thinking) describe the provider behavior. No proxy or model change was installed in Orca.

### Separating prompt cost from model behavior

For three one-sentence questions about sky color, floating ice and tides, I captured the assistant request, then rotated the order of the full request, the same messages without tools, and a short instruction without tools. Full requests carried 42 available tools in about 31,875 bytes of JSON.

| Context | Full request | Same messages without tools | Short request without tools |
| --- | --- | --- | --- |
| 4,096 tokens | 7.15 s, truncated to 2,050 tokens | 7.87 s | 7.58 s |
| 16,384 tokens | 9.62 s, all 7,134–7,135 tokens | 7.95 s | 8.81 s |

These are median times to first visible content. The shorter versions used 2,561–2,562 and 67–68 tokens respectively. There was substantial variation between questions. Prompt reduction helps fit the context and reduces the number of available actions. It was insufficient for conversational speed in this test.

I then used the same short messages for six paired direct requests to `/api/chat` with no tools, alternating condition order, temperature zero, seed 23 and a 1,024-token generation limit. The extra questions concerned leaves, clouds and rainfall. With thinking enabled, first visible content took a median 7.55 seconds and completion took 9.00 seconds. With thinking off, those values were 72 ms and 1.38 seconds. These are warm server measurements. They exclude speech, daemon work and UI costs. No answer quality study was performed.

## Personal memory

[assistant_memory.py](assistant_memory.py) seeds 24 unpinned synthetic facts in fresh homes. It verifies that all 24 vectors exist before measuring the optional hybrid search and that none exist when disabled. Each literal query uses an identifying term. Each paraphrase changes the wording deliberately. I scored the saved fact's exact presence and position in the CLI's first three results with past turns excluded. No language model grades the answer.

```sh
export ORCA_REPLAY_BIN="$PWD/target/release"
python3 -B review/assistant_memory.py --models "$MODEL_DIR" --ort "$ORT_DYLIB_PATH"
```

| Method | Literal first | Paraphrase first | Paraphrase in first three | Unrelated facts in each model prompt |
| --- | --- | --- | --- | --- |
| SQLite text search | 24 of 24 | 1 of 24 | 1 of 24 | 21 of 24 |
| Text plus BGE small English v1.5 INT8 | 24 of 24 | 12–13 of 24 | 13 of 24 | 21 of 24 |

Results cover three complete repetitions with the same examples, so the denominator stays 24. With BGE, “Where did I leave my bike?” found the bicycle location and “What do I call my puppy?” found the dog's name. “Where do I keep old bills?” missed the invoice folder. These development examples test a narrow slice of English phrasing.

For each search configuration, six off-topic questions were sent first in Local and again in Hybrid, starting a new topic for each. Each request contained 21 full synthetic facts. The two endpoints were markers on a loopback recorder. This measured prompt contents. It does not establish that a remote service received any information. [The current prompt builder](https://github.com/orcawhisperer/orca/blob/b0592a11b3e2405f94603356391e08f45ba998cc/src/daemon/bridges.rs#L525) includes recent unpinned facts up to a [1,000-character budget](https://github.com/orcawhisperer/orca/blob/b0592a11b3e2405f94603356391e08f45ba998cc/src/memory.rs#L61) after pinned and relevant entries. Improve selection separately from improving search.

### Saving and indexing are distinct

I also enabled BGE **before** saving, allowed startup to settle and called `memory add` rapidly for 2, 5, 12 and 24 facts, twice each. All eight tests had one indexed fact after three seconds. A plain conversational turn then triggered indexing of the rest. In a longer run, 24 acknowledged writes took 184 ms. Over the next six minutes, all 24 remained visible to `memory list`. Exact lookup found “bicycle”, but “Where did I leave my bike?” kept missing its target and the database held only one memory vector. After a conversation turn and two seconds, the database held 24 vectors and the paraphrase found the target. This check used [the background sync path](https://github.com/orcawhisperer/orca/blob/b0592a11b3e2405f94603356391e08f45ba998cc/src/daemon/bridges.rs#L300). No saved row was lost.

### Correction and capacity

In three runs a repeated save kept one ID. For “Actually, my preferred editor is now Reed” the fixture proposed only a save, which left two active values. Both appeared in the next prompt about editors. [Ambiguous deletion](https://github.com/orcawhisperer/orca/blob/b0592a11b3e2405f94603356391e08f45ba998cc/src/ledger/memory.rs#L955) refused to remove either. Forgetting the specific older entry kept the new value through restart. Add an atomic, version-checked replacement for an existing preference.

At the [200-memory limit](https://github.com/orcawhisperer/orca/blob/b0592a11b3e2405f94603356391e08f45ba998cc/src/ledger/memory.rs#L132), a distinct save failed without displacing anything. A repeat still worked. Forgetting one allowed a new save. The older editor preference was available for a relevant question and absent from a question about bubbles. Saving it again made it recent. The next bubble question included it, a pinned fact and 17 unrelated test facts.

## Speech and audio

### Local engines

I used the project downloader in a disposable profile for Moonshine Base INT8, Kokoro, BGE and the wake assets. The downloaded merged quantized decoder SHA-256 was `cc9f3cd6698a369c6008b41aa60aa3fb3322e7f03c9bdf19d8e6b7200afca4f3`. I linked a small test driver to Orca's own recognition path and opened each official Linux x86-64 ONNX Runtime dynamic library in a separate process. The input was an eSpeak recording of “Yes, publish it.” used only for decoding.

- **Successful decode** on 1.24.4, 1.27.0, 1.28.0, 1.29.0, 1.30.0, 1.31.1 and 1.32.0.
- **Decoder load failure** on 1.25.1 and 1.26.0. The optimizer reported `TransposeDQWeightsForMatMulNBits` and `Missing required scale`. I also observed failure in the optional Rust test with 1.26.0. This is a compatibility result for these files and builds. Certify the packaged combination before distribution.

I used 1.24.4 for the remaining voice work. Four optional Rust tests passed for local review audio, interrupting playback and two wake processing benchmarks. For the wake tests only, I placed the downloaded fallback `hey_jarvis_v0.1.onnx` at the filename expected by the fixture in the disposable profile. This measures compute, with no conclusion about recognition of “Hey Orca”. The combined 80 ms frame took 2.97 ms on average, and the 1.44-second buffer took 42.4 ms to process. Synthetic interruption tests cut after 192 and 256 ms for two eSpeak inputs, and 512 and 608 ms for two Kokoro inputs. These include synthetic leading silence and exclude the room, microphone and speakers.

### Synthetic speech checks

[assistant_speech.py](assistant_speech.py) feeds 18 short cases through the real daemon and local recognizer with a simulated recorder, volume sink and text-only loopback provider. It checks clock and date routes, exact timer durations, volume direction, emitted effects and a nonempty transcript. For six no-effect cases, the check establishes only that no timer or volume change occurred. A canned text response cannot correct a mistake or call a tool.

```sh
export ORCA_REPLAY_BIN="$PWD/target/release"
export ORT_DYLIB_PATH
python3 -B review/assistant_speech.py --asr "$MODEL_DIR/asr" --voice en-us --speed 155
python3 -B review/assistant_speech.py --asr "$MODEL_DIR/asr" --voice en-gb --speed 175
python3 -B review/assistant_speech.py --asr "$MODEL_DIR/asr" --pcm "$PCM_DIR"
```

Set the exported library path and use eSpeak NG and FFmpeg for the first two commands. For the third, supply `0.pcm` through `17.pcm` as signed little-endian, 16 kHz, mono 16-bit samples. I generated the two additional sets with Orca's Kokoro engine at speed 1.05 and the project's linear resampler.

| Synthetic voice | Cases meeting this narrow check | Misses |
| --- | --- | --- |
| eSpeak NG US at 155 | 17 of 18 | “What's the date today?” produced no speech result. |
| eSpeak NG GB at 175 | 16 of 18 | The two date requests became “What?” and “What's the name today?” |
| Kokoro af_heart | 18 of 18 | None in this set. |
| Kokoro am_michael | 18 of 18 | None in this set. |

All four readings of a five-minute timer followed by “cancel” reached the loopback model. The GB voice became “console”. Even an accurate transcription still needs a policy decision. These 69 outcomes out of 72 are development checks. They cannot be scored as word accuracy, a human study or a pass on the [reserved spoken evaluation](SPOKEN_EVALUATION.md).

I repeated the test in Hybrid with `--hybrid` using a scripted Gemini server and Decisions off. For the 12 direct commands, the typed control with `--typed` stayed local on all 12. For the same commands across four voices, 45 of 48 used the intended direct route. The two misheard dates went to the provider. The silent case generated no request. Across the six no-effect examples per voice, all four final “cancel” examples and one additional ambiguous duration reached the provider. None changed volume or created a timer with these text-only replies. The observations and simulated effects matched the repeated Local controls. The sample exercises recognition and routing with the same prompts.

### Response time and interruption

The existing [software benchmark](benchmark.py) uses a simulated mic, recognizer and playback child with real Kokoro. I substituted a path to an isolated eSpeak NG binary for the host path in the test launcher. I measured 100 warm local time checks and 100 cancellations of a stalled playback process. One cold call took 2,029 ms to the first audio write. Warm median was 978 ms and p95 was 1,455 ms. Routing alone took a median 0.058 ms, while routing completion to first audio took 868 ms. Cancel to playback process stop was 1.15 ms median and 1.49 ms p95. The host ran other checks during this sample.

I also exercised the actual recording and playback subprocesses under PipeWire 1.6.12 and WirePlumber 0.5.21 on an isolated Arch desktop. Two separate null sinks at 16 and 24 kHz carried input and output. Their independent monitor links were checked. I injected a generated “What time is it?” into the input, and watched the output for the first and last 10 ms chunks with a sample magnitude above 48 on a signed 16-bit scale. The cancellation command followed detected output by about 250 ms. The launch times include CLI startup. The internal timing starts at the daemon's release or cancellation event. Chimes, ducking, automatic follow-ups and barge-in were off.

Each row shows one cold turn, then 100 warm turns and a separate cancellation series. All times are milliseconds. Warm and cancellation values show **median / p95**. First write is internal. Cold sound and first output measure the virtual speaker.

| Kokoro synthesis | Cold sound | First write | First output signal | Cancel to last signal |
| --- | --- | --- | --- | --- |
| 4 threads | 2,600 | 954 / 1,138 | 1,324 / 1,528 | 90.4 / 91.0 |
| 8 threads | 2,855 | 1,143 / 1,239 | 1,509 / 1,648 | 90.3 / 91.1 |
| 4, overlapping work | 2,428 | 1,099 / 1,292 | 1,469 / 1,670 | Incomplete |
| 8, overlapping work | 2,684 | 1,068 / 2,089 | 1,447 / 2,496 | 90.1 / 91.0 |

Cancellation with four threads stopped the playback process in 1.265 / 1.495 ms internally. The virtual signal lasted longer. Each complete series had 100 cancellations. One launcher stopped with signal 15 after 91 cancellation samples. I excluded that partial series and repeated the test. A separate typed command moved the virtual volume from 50% to 55%, checked with `pactl`.

The two rows marked “overlapping work” included builds or other substantial experiments. The others ran alongside the long workload and occasional smaller checks, including browser experiments during some cancellations. The time spoken also varied. The results compare observed runs. They cannot isolate the effect of thread count or load.

The project's [1.2-second warm target](A_PLUS_PLAN.md#L80) refers to audible playback. The virtual signal includes software buffering and excludes actual microphone, speaker, headset and room effects. A process exit alone is too early to use as proof of acoustic silence. Use real audio loopback and separate reference devices for a release decision.

### Desktop shell

I ran Quickshell 0.3.2 with Qt 6.12.1 on a private Sway desktop. The unmodified shell test passed four times and failed twice at the check for disappearing text. In a second test-only copy, I varied when the 800 ms draft was supplied. Text remained visible at 1.2 seconds in three of seven runs. All three correctly refused to copy it. The last disappearance I observed was around 1.56 seconds. The [one-second timer](https://github.com/orcawhisperer/orca/blob/b0592a11b3e2405f94603356391e08f45ba998cc/shell-plugin/orca.presence/LiveThread.qml#L40) and [separate copy check](https://github.com/orcawhisperer/orca/blob/b0592a11b3e2405f94603356391e08f45ba998cc/shell-plugin/orca.presence/NowTab.qml#L57) account for this distinction.

With the Omarchy imports available, `qmllint` exited successfully with 983 warnings. Many concerned dynamic properties and unqualified access. Triage those against the running shell before treating individual warnings as defects.

## Endurance

The accelerated release run performed 100 loops of ten completed requests plus a separate capture cancellation per loop. It used real Moonshine on prerecorded voiced time checks, simulated audio transport, a test volume tool, timers and a loopback conversation. The server alternated model identities. I checked the actual timer list, capture files, recorder processes, CLI status and ledger. After 52.82 seconds, all 1,000 completed turns had a row, with 700 fixed and 300 model routes. All 100 cancelled recordings were cleaned up. SQLite quick check returned OK. Resident memory rose from 275,516 KiB at turn 100 to 279,976 KiB at turn 1,000. At the end there were 22 open file descriptors, 18 threads and no child processes. This short run alone cannot establish long-term stability.

## Omadive comparison

I checked out [commit 890ba0bb84258afdca9c019d556667bfba25f0f6](https://github.com/ribeck18/omadive/tree/890ba0bb84258afdca9c019d556667bfba25f0f6) separately. With Go 1.27.4, `go mod verify` and `go test -mod=readonly ./...` passed all 17 package targets. I also ran the race detector for `internal/agent`, `internal/stream` and `internal/daemon`. Optional live and hardware-dependent tests have their own gates.

The [Wayland tests](https://github.com/ribeck18/omadive/tree/890ba0bb84258afdca9c019d556667bfba25f0f6/tools/waylandbench) used a private Sway 1.11 display, Chromium-family browser, terminal, local detector and scripted provider connections in an offline namespace. The browser used a disposable profile with nested sandboxing disabled inside the isolated worker. No personal desktop service or live Omadive account was started.

| Test | Observation |
| --- | --- |
| Seven inbox cases | All passed in the full run. The suite exercised ambiguous labels and a changed or obscured target. |
| Typing | Three browser cases lost their browser connection in the first run. The focused rerun and full rerun passed textarea, rich editor, virtual typing and terminal checks. |
| Three one-minute click tests | 264 of 264, 263 of 263 and 266 of 266. The Gemini and OpenAI labels refer to wire protocols. A local detector selected targets. Median change detection was about 210–212 ms. |
| Idle screen change | Missed the [project threshold](https://github.com/ribeck18/omadive/blob/890ba0bb84258afdca9c019d556667bfba25f0f6/tools/waylandbench/wayland_test.go#L229) in all five runs. Median presentation to JPEG ranged from 30.55 to 33.13 ms against a target below 15 ms. CSS change to sampled JPEG ranged from 38.84 to 41.36 ms against a target below 40 ms. |

The full desktop command exited unsuccessfully on the idle timing assertion. These results depend on the host and detector. They cannot establish language understanding, real-model accuracy or parity with Skydive.

**Same request, same mistake.** In a separate test-only extension of [Omadive’s inbox fixture](https://github.com/ribeck18/omadive/blob/890ba0bb84258afdca9c019d556667bfba25f0f6/tools/waylandbench/inbox_test.go), I used Orca’s instruction “Click View Copper to open the Copper note.” The first click changed the title and heading but left the button. At each new decision the simulated live model proposed a label click. The browser recorded one trusted click in all five single-proposal controls and three in all five repeated-proposal trials. Orca showed the same pattern with a typed goal and extension IDs. The tasks match on repeated actions. The input paths, page styling and model protocols differ.

## What still needs a human trial

The review covers selected critical paths. Many combinations of tools, providers, languages, applications and devices remain untested. It cannot certify production security or model reliability. I did not measure live cloud latency, provider billing, real wake accuracy, a signed-in publish, a user's actual microphone, multi-monitor behavior on physical hardware, machine suspend or the reserved human speech study. The [existing study plan](SPOKEN_EVALUATION.md) gives a good starting protocol. Keep its unseen recordings separate from the development cases used here.


## What happened on the project notes task

I tried the [pilot](ASSISTANT_PILOT.md) with two synthetic files. The result shows why a cloud model needs Orca to supply the selection. File search, opening a result and later referring back to a different result are distinct operations. The first two can succeed while the third loses the relevant information.

**Selection.** In 15 typed trials I used three phrasings under five conditions with a test launcher. All three opened the intended second file when unchanged. “The second one” refused after an edit, replacement, side question or new topic. “Open the second one” and “Open the second file” both opened edited or replaced content and both still opened the file after a side question. After a new topic the two longer phrases reached the test model and opened nothing.

**Conversation.** I ran six sets on the configured Qwen3 8B model, three at each of 4,096 and 16,384 context tokens. Each set included one task using “the first note”, a fresh request with an explicit file path, and another task with an explicit path after opening the second result. Each used a new home. Synthetic push-to-talk went through Moonshine. A local forwarding server checked prompts for the two names and six source facts. A stand-in recorded file launches. These trials tested text answers, with other lab work in progress. Their timeouts are observations on this host.

| Check | Result |
| --- | --- |
| Speak search and selection | All 12 searches displayed Indigo first. All 12 selections handed Copper to the launcher. |
| Correct to “the first note” by typing | None of six initial prompts included either name. All six requests timed out. The [four-adapter check](ASSISTANT_CLOUD.md) independently reproduced the omission in Hybrid and Cloud. |
| Use the explicit path after selection | All six prompts included Indigo. All six timed out, so preserving a name alone did not complete the task. |
| Give the explicit path in a fresh profile | One of six replies used a successful preview and contained Basil, 83 and Friday. It added unsupported advice. The other five timed out. |
| Ask the time, then shorten the draft and ask what happened | All 12 time checks worked. No shortened reply contained all three facts. Since there was no successful draft to shorten, the [separate draft control](ASSISTANT_CLOUD.md#which-context-survived-a-correction) starts with a known correct reply. |

**Product implication.** Keep the original list and its order in working memory, resolve the revised reference on device, preview the right file with permission and pass only the permitted evidence to the model. Test the answer against the source facts, preserve the draft through side questions and derive the action summary from receipts.

## Browser behavior with and without the extension

**With the browser open but the extension disabled**, Orca could still answer a clock request and hand a user-specified URL to the simulated Omarchy launcher. It made no clicks. I verified that Chrome loaded the page and polled its local server. I left Orca’s browser option and native host enabled. There was no account, debugging port or remote website.

Five Local and five Hybrid profiles agreed. The tabs, snapshot, badge and browser task commands reported the disconnected bridge before making a model call. On the ordinary chat path, the model was still offered `browser_act`. A scripted proposal failed. The second request included the disconnection. Neither included the page title. Have the ordinary chat path check the connection first too. Launching a URL is a separate ability. These tests did not verify a real page load for that URL.

**With the extension connected**, I held the planner’s first click proposal on a test page. Each condition used five fresh profiles. For gestures and the no-input control, I opened a temporary DevTools connection in the lab to simulate input and inspect events. The page recorded trusted events. Orca used its actual extension for the action.

| While Orca was planning | Page observation in five trials | Assistant outcome |
| --- | --- | --- |
| No gesture | One activation each | Completed |
| Move the pointer only | One activation each | Completed |
| Press elsewhere, press Shift or use the wheel | No activation in any of the 15 trials | Cancelled |
| Replace the button with a new one with identical text and position | Neither old nor new button activated | Reported completion |

[The event listener](https://github.com/orcawhisperer/orca/blob/b0592a11b3e2405f94603356391e08f45ba998cc/extension/orca-browser-bridge/content_snapshot.js#L206) watches pointer presses, keys and the wheel. [The task runner](https://github.com/orcawhisperer/orca/blob/b0592a11b3e2405f94603356391e08f45ba998cc/src/browser/goal_machine.rs#L452) handles a takeover explicitly. Movement alone is outside this contract. Consider pausing on purposeful movement near the target. Avoid treating harmless mouse jitter as a request to cancel.

Run [the browser checks](assistant_browser.py) with `--takeover` using Node 22 or newer. The fixture offers `click` followed by `done`. In the replacement case the original action was withheld. A later completion proposal was still accepted. Require evidence of a meaningful page change before claiming success.

## Can Linux activate a control without a browser extension?

**Yes, on supported surfaces.** I built a small review prototype using [AT-SPI](https://gnome.pages.gitlab.gnome.org/at-spi2-core/devel-docs/doc-org.a11y.atspi.Accessible.html), the Linux accessibility interface. It is separate from Orca. I compared it with Omadive’s [existing ClickLabel helper](https://github.com/ribeck18/omadive/blob/890ba0bb84258afdca9c019d556667bfba25f0f6/internal/accessibility/click.go#L31) on a private Sway desktop with an active accessibility bus. Neither used an extension, DevTools, screen capture or a language model.

The prototype found a unique visible, enabled button called “View Copper” in the focused test process. It checked the same control and [action](https://gnome.pages.gitlab.gnome.org/at-spi2-core/libatspi/method.Action.get_action_name.html) a second time before acting. Omadive’s helper takes a process ID and a label and runs once at dispatch. Each test counted real callbacks. Both the GTK 3 window and Chrome for Testing used synthetic content.

| Client and condition | Prototype activations | Omadive helper activations |
| --- | --- | --- |
| One GTK button | 5 of 5 | 0 of 5, reported unavailable |
| One ordinary Chrome page button | 0 of 5, no matching control | 0 of 5, reported unavailable |
| Chrome with [renderer accessibility](https://chromium.googlesource.com/chromium/src/+/main/docs/accessibility/overview.md) requested | 5 of 5 | 5 of 5 |
| Replace that Chrome button with an identical one before dispatch | 0 of 5 | 5 of 5 on the new control |

Each method ran seven conditions five times on each of three clients, 105 trials per method. Neither activated a disabled, duplicated, renamed, missing or text-only target. The GTK replacement triggered neither, with the helper still unavailable. Chrome needed `--force-renderer-accessibility` in this setup. Even with that option, drawing the words on a canvas did not make a button.

**What transfers.** Test the active window for support before promising control. Keep the original target identity across a model delay. If a page redraws the control, inspect again and ask when the operation is uncertain. A same-label replacement can be legitimate. A label alone cannot establish that it still represents the same task.

The helper has no prior handle to compare. These results cover that one function. The full agent has other ways to find a target. This small prototype has one window per process, a fixed English label, bounded traversal and no cross-app permission layer. It is evidence of feasibility only. The kit includes `lab/accessible_controls.py` and both output sets.

## How much of the wait was quiet audio?

**The first write can precede audible speech by hundreds of milliseconds.** Orca [writes generated samples](https://github.com/orcawhisperer/orca/blob/b0592a11b3e2405f94603356391e08f45ba998cc/src/tts/mod.rs#L688) to the player. The code [already distinguishes](https://github.com/orcawhisperer/orca/blob/b0592a11b3e2405f94603356391e08f45ba998cc/src/tts/mod.rs#L755) a successful write from playback when estimating what the user heard. For these synthetic clock answers the unmodified waveform crossed a magnitude of 48 at about 282 ms, measured from the start of the generated samples.

I tested a small change in a separate playback program. Both conditions buffered the whole line of the clock answer. The control played it intact. The test condition removed up to 250 ms at the beginning, keeping at least 40 ms before the first sample above magnitude 12. The largest magnitude among removed samples was 9 on a signed 16-bit scale. The independent virtual speaker monitor used the same threshold of 48 and 10 ms chunks for both.

| Four synthesis threads | First audio write | First output signal | Within 1.2 s |
| --- | --- | --- | --- |
| Intact | 1,004 / 1,074 ms | 1,419 / 1,503 ms | 0 of 100 |
| Shorter lead-in | 999 / 1,073 ms | 1,180 / 1,269 ms | 69 of 100 |

The values are median / p95 after a cold control. I randomized order within each pair. The shorter version was earlier in 99 of 100 pairs, by a median **232 ms** across all pairs. The actual time spoken changed between some requests. The 89 pairs with identical words had a median gain of 231 ms.

**Interpretation.** The one change brought the median under the project’s target while p95 still missed it. This measured a virtual output signal. It cannot show whether a person would miss a breath, a soft initial consonant or an intentional pause. Repeat with varied speech, streaming, several voices and real devices. Check interruption and alignment of spoken text. Avoid buffering a full reply to get this benefit.

**Run quality.** An earlier launcher stopped after 32 pairs. A second collected all 100 pairs and then failed while reading a launcher edited during execution. It showed a 229 ms median improvement. The table uses a separate run with frozen files that completed and shut down successfully. The kit includes the complete preliminary measurements separately. No installed player or assistant source was changed.

## After the assistant has been quiet

**Loading the recognizer again was the main delay.** On the original release binary I changed which models stayed loaded between identical synthetic clock requests. I measured from push-to-talk release to the first answer signal on an independent recording of a virtual output. Each configuration had one cold start and 40 subsequent requests, with 358–409 seconds between trials. The table excludes the four cold starts. All 164 requests answered correctly. Unload counts agreed with the configuration each time.

| Models retained | Median delay | p95 | Median idle RSS |
| --- | ---: | ---: | ---: |
| Neither | 2,855 ms | 3,446 ms | 117 MiB |
| Recognition | 1,471 ms | 2,058 ms | 301 MiB |
| Speech synthesis | 2,855 ms | 3,291 ms | 500 MiB |
| Both | 1,512 ms | 1,858 ms | 750 MiB |

The four daemons used separate homes and audio graphs on one machine. They took turns in a different order in each block, ten trials per position. RSS measures the daemon process alone. The conditions differ in model residency and allocator behavior. The interval includes software buffering. A physical microphone and speaker can add other delays.

Keeping the recognizer loaded saved about 1.4 seconds on the median request and cost about 184 MiB more idle memory. Keeping both models loaded still missed the 1.2-second warm target in this after-idle test. This motivated starting recognition setup during the next press.

## Eight hours on the original build

**The daemon finished all 1,000 turns, but resident memory increased after unloading the models.** The run started at 19:50:32 UTC on 23 December and ended at 03:50:32 UTC on 24 December. The ledger recorded 720 direct and 280 local-model turns. The model routes used test services. All 40 blocks finished without task errors. There were 280 recorded capture timelines. The daemon shut down cleanly.

Every 12 minutes the lab changed virtual devices. It also exercised browser handshakes and briefly stopped and resumed the disposable daemon at intervals. This leaves physical unplugging, OS sleep and real browser reconnects for separate tests. Five short groups of requests per block left time for the speech models to unload.

All 40 idle samples had a healthy SQLite check, an idle indicator, closed capture and playback, no audio client or recording file and 26 file descriptors. The process had 11 or 12 threads and one speech helper. Both models unloaded 40 times. Idle resident memory rose from **72.2 to 248.3 MiB**. RSS alone cannot distinguish retained allocator pages from live allocations.

The evidence preserves incomplete runs separately. The first launcher and its observer received termination signals after 325 turns. A fresh process ran the entire eight hours. The shorter accelerated test above used a separate workload. None of its turns count toward this result.
