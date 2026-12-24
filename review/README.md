# Orca engineering and interaction review

**Current checkout · Supervised alpha** — [What changed and what still fails](ASSISTANT_IMPLEMENTATION.md) · [Try the assistant](ASSISTANT_GUIDE.md) · [What we test](ASSISTANT_COVERAGE.md) · [Check a candidate](ASSISTANT_SCORECARD.md).

Start with push-to-talk in Hybrid and a disposable desktop profile. The extension is optional for ordinary questions, drafts, timers, saved facts and native guidance. Page interaction needs the [browser bridge](../extension/orca-browser-bridge/).

## Earlier measurements

**23 December 2026** · [System-wide assistant review and release decision](ASSISTANT_READINESS.md) · [Browser extension decision](ASSISTANT_READINESS.md#should-the-browser-extension-be-required) · [Cloud-first evaluation](ASSISTANT_CLOUD.md) · [Reproduction notes and measurements](ASSISTANT_EVIDENCE.md) · [First pilot and implementation order](ASSISTANT_PILOT.md). This later review of `b0592a11b3e2` covers focus changes during speech, queued requests, provider changes during capture, memory scope and partial success. The dated results below describe earlier builds.

The [execution report](PROGRESS.md) tracks the subsequent work against the [A+ plan](A_PLUS_PLAN.md).

[Native voice card and post review](native-voice.png) · [Voice, memory and computer use plan](VOICE_FIRST.md) · [Gemini evaluation](GEMINI.md) · [Try the offline interaction preview](voice-preview.html)

## Implementation update · 21 December 2026

**Provisional grade B+ for the tested build.** The three release blockers below now pass the isolated daemon replay. Hardware voice quality, interruption latency on a real desktop and behavior with live providers still need evidence before an A+ assessment.

The [A+ release plan](A_PLUS_PLAN.md) sets priorities, proposes measurable targets and defines the evidence needed to raise the grade.

| Area | Change | Evidence |
| --- | --- | --- |
| Interruption | Hold and toggle transfer Escape and cancellation to transcription. A new press supersedes the previous request. Actions recheck cancellation after approval. | Three real daemon interruptions with stub audio left zero timers and zero recordings. Unit tests cover dispatch and routine cancellation. |
| Privacy | Each capture uses a unique owner-only file. The silent engine discards speech text. Background Live setup excludes desktop context. | Replay checks permissions, cleanup and synthetic filenames across logs, UI and stored replies. It also exercises the automatic missing-model fallback. |
| Runtime mode | A successful switch interrupts existing model and browser operations. Local blocks new agent runs and follow-ups. The shortcut skips unconfigured modes. | A delayed model response generated no further request to the old provider after the switch. The fresh turn went to the new provider and appeared as Local in Activity. |
| Everyday speech | Polite clock, timer and volume requests stay local. A recent file list accepts one explicit ordinal selection for up to 20 seconds. | The daemon replay asks without a key and dispatches to a stub file opener. Unit tests cover order, ambiguity, expiry and stale threads. |
| Cloud voice | Single-turn wake respects Conversation off. Setup shares a five-second budget. Persistent switches wait for the full utterance. | State machine tests and a loopback WebSocket verify current context before audio, binary completion and cancellation during upload. |
| Honest outcomes | An unchanged, unsubmitted search no longer succeeds on a repeated planner verdict. Local model turns have a distinct ledger route. Live timing begins at foreground setup for seeded audio or the first transcript for follow-ups. | Browser state machine, ledger and Activity tests. The locality badge describes the primary route. It cannot account for every auxiliary network operation. |

**Remaining limits.** Previously launched background jobs continue independently across mode switches. Legacy model records do not identify provider location. Mode availability means configured, so an offline local endpoint can still be selected. Startup cleanup skips legacy or unmarked recordings and shared directories. The Live timing measurement ends at a successful playback write and excludes device buffering.

## Original review before these changes

The findings and source line references below describe the earlier working tree. See the implementation update above for current behavior and the verification section for the runnable tests.

21 December 2026 · v0.6.0 · `18effa5` plus eight modified files in the working tree

**Recommendation — hold the next release for interruption and privacy fixes.** Orca already handles an unusually wide range of tasks. The biggest improvement to everyday use would be making three promises dependable. “Cancel” stops the request. “Local” describes what actually runs. “Done” means Orca has evidence of completion.

The architecture supports incremental fixes. Keep the local command router, typed tool policy, browser and Live state machines, and worktree review flow. Concentrate the next iteration on the handoffs between them. A model upgrade alone cannot resolve the failures below.

| Priority | What the user encounters | Evidence |
| --- | --- | --- |
| Release blocker | The previous model gets another request after Local is confirmed | Daemon replay |
| Release blocker | A command runs after cancellation during transcription | Daemon replay |
| Release blocker | Private filenames appear in logs when speech output falls back | Daemon replay |
| High | Conversation is off, yet a Cloud wake can keep the mic open | Code trace |
| High | A short tap can send desktop context, and cancellation can lead to a new connection | Working-tree code trace |
| High | A partial sentence changes the runtime mode | State machine replay |
| High | A successful local model turn is labeled Cloud | Daemon replay |
| High | A repeated planner verdict counts as a completed search | Existing test and code trace |

These priorities reflect impact and recoverability. The experiments establish failure cases. They do not estimate how often people encounter them.

## 1. Fix the release blockers

### Local must take effect before confirmation

I paused the first model response in Hybrid, switched to Local, waited for the CLI confirmation, then released a harmless timer-list tool call. The next request sent the tool result to the **old** model. A separate new question reached the **new** model. Both models used a mock HTTP service on loopback. The test establishes stale routing. No external disclosure was observed.

[The turn captures the orchestrator](../src/daemon/turn.rs#L751), [the swap replaces shared handles](../src/daemon/state.rs#L790), and [each later round reuses the captured provider](../src/brain/orchestrator.rs#L1167). [Browser goals](../src/daemon/bridges.rs#L1465) also retain a provider across steps. The existing [mode test](../src/daemon/tests/turn_and_state.rs#L1057) verifies the replacement handles.

Give every provider operation a mode generation and cancellation token. On a successful switch, revoke old operations, stop outstanding streams and reject new work from that generation before acknowledging Local. Check at each outbound request, retry and delayed tool completion. Keep [the documented lock order](../src/daemon/state.rs#L8) so a voice-triggered switch can finish while holding the turn lock. Test both directions, including an in-progress browser goal. Never silently replay an action that might already have executed.

Also define the scope of “zero cloud” for delegated work. [Local tool filtering](../src/tool_policy.rs#L2478) removes web search and screen inspection. [Delegation](../src/actions/moat_exec.rs#L609) can still submit a plan to a harness that uses a remote model when jobs are enabled. Block new remote and unknown harnesses in Local by default. Surface any already-running remote jobs explicitly. I did not start a real coding harness.

### Own the request from key-down to completion

With synthetic audio, I held push-to-talk, released it, waited for transcription to begin and ran `orca-ctl cancel`. The response was “Nothing active to cancel.” After the transcription stub returned, Orca started a five-minute timer. The timer list confirmed **one active timer**.

[Stopping capture](../src/daemon/input.rs#L478) clears the session and releases the Escape submap. [Transcription](../src/daemon/voice.rs#L1267) then waits with no active turn token. [The token is installed later](../src/daemon/voice.rs#L2374). A delayed result can also interfere with a newer request.

Create the request ID and cancellation token at capture start. Pass both through recognition, routing, approvals, actions and playback. Keep Escape available while work is pending. Reject a stale result before it cancels a newer turn or starts an action. Test hold and toggle against delayed recognition, rapid re-press and cancellation. The acceptance condition is zero timers and no late success cue.

[PTT also reuses one recording path](../src/audio.rs#L1277). The file remained after my test. A manual launch created it with mode `0644` inside a private `0700` directory. The [service](../systemd/orcad.service) has a stricter umask. Prefer in-memory samples where possible. For CLI transcription, use a unique [owner-only WAV](../src/audio.rs#L376) per capture and remove it on every exit path.

### A silent fallback must preserve privacy

I indexed two synthetic documents with ledger privacy enabled. The CLI returned `[redacted in privacy mode]`, while the daemon log contained both filenames. I reproduced this with the default engine missing its models and with the explicit silent engine.

[The turn redacts the stored reply and passes the original to speech](../src/daemon/turn.rs#L711). [The fallback](../src/tts/mod.rs#L201) reaches [a synthesizer that logs the reply at info level](../src/tts/piper.rs#L375). The unit routes output to the journal. Remove the text field from the silent engine. Log only the engine, outcome and timing. Exercise fallback with a unique synthetic filename and assert it is absent from logs, UI snapshots and stored replies.

## 2. Make listening and interruption predictable

**Honor Conversation off everywhere.** Cloud [push-to-talk](../src/daemon/voice.rs#L1201) reads the toggle. [Bare wake](../src/daemon/voice.rs#L1449) and [wake plus command](../src/daemon/voice.rs#L2202) hard-code a multi-turn session. [The Live bridge](../src/live/bridge.rs#L1341) opens a mic for it. [Turning conversation off](../src/daemon/ipc_handler.rs#L550) cancels the ordinary follow-up wait, which Live does not enter. The default idle timeout is 45 seconds and activity can extend it. When off, allow a bare wake to collect one command, then end capture. Test turning it off mid-session with a fake mic and assert that the stream stops before the UI reports it off.

**Separate connection setup from permission to share context.** The uncommitted [prewarm implementation](../src/daemon/voice.rs#L1072) starts even on a deferred press. [Setup](../src/live/bridge.rs#L1130) includes the active app and, by default, open app classes. Window titles are opt-in. A sub-120 ms tap can be discarded after setup has started. No speech is sent by prewarm itself. The next request can also inherit the previous desktop context because [matching](../src/live/bridge.rs#L167) checks configuration and age. Warm the transport only, then send current context once the capture qualifies. Test a tap, a focus change and a second press.

**Use one deadline and an explicit cancelled outcome.** [Waiting for prewarm](../src/daemon/voice.rs#L497) returns the same absence for cancellation, timeout and a miss. [A miss starts a new connection](../src/live/bridge.rs#L1245). Cancellation is checked after the connection and setup send, and [initial audio upload](../src/live/bridge.rs#L1311) checks mode alone. The separate five-second wait, connect and setup budgets can add up to roughly 15 seconds before fallback. That estimate comes from adding the configured timeouts. Cancel during each phase and verify no fresh connection, subsequent audio chunks or fallback turn. Keep [playback writes](../src/live/bridge.rs#L358) interruptible so a stalled player cannot hold up the session loop.

**Wait for a complete mode command.** Feeding the Live machine `local mode is great` as one transcript commits a normal turn. Feeding `local mode` followed by ` is great` emits `ModeSwitch(Local)` after the first chunk and ignores the second. [Partial text](../src/live/session.rs#L285) triggers the same command parser as a finished turn. Keep an immediate stop path, defer persistent mode changes until the utterance is final, and test every split of commands, questions and negated examples. If privacy is at stake, pause outgoing audio while resolving the candidate.

## 3. Make ordinary requests feel natural

| Observed behavior | Recommended interaction |
| --- | --- |
| “What time is it?” runs locally. “Could you tell me the time?” and “What’s the time right now?” returned a missing-key error in keyless Hybrid. | Recognize bounded polite forms of simple commands. Answer with the time. |
| “Set a five minute timer” works. “Set a five-minute timer” escalates. Success says “Started a 5 minutes timer.” | Normalize number-unit hyphens inside duration parsing. Say “Five minutes, starting now.” |
| “Find my resume” found two files locally. “Open the first one” required a configured model. Privacy mode hides the card and specifically invites a spoken selection. | Ask “I found two résumés. Which one?” Accept a clear ordinal against exactly the displayed or spoken list. Revalidate the file and consume the selection once. |
| Without a Gemini key, pressing the mode cycle shortcut in Hybrid repeatedly targets unavailable Cloud. A valid but unreachable local URL reports available. | Skip unavailable modes during cycling. Keep direct selection explanatory. Distinguish configured, reachable and unavailable. Keep basic local commands usable while offline. |

Keep changes narrow in [command normalization](../src/router_t0.rs#L1381), [timer parsing](../src/router_t0.rs#L58) and [spoken feedback](../src/actions/moat_exec.rs#L330). Avoid fuzzy matching of destructive commands. Include quoted commands and “don’t set a timer” as negative tests. For selections, reuse [the recent file context](../src/daemon/file_surfaces.rs#L1146) and [ordinal checks](../src/tool_policy.rs#L4304) before [the model configuration check](../src/daemon/turn.rs#L755). On expiry or ambiguity, ask again. [The CLI](../src/bin/orca-ctl.rs#L1481) and [System tab](../shell-plugin/orca.presence/SystemTab.qml#L253) should share the same availability rules.

**First run.** The [installer](../install.sh#L284) points people to a key, manual bindings and model listing. [Doctor](../src/bin/orca-ctl.rs#L3508) covers config, environment and sandbox dependencies. [The quick test](../README.md#L205) bypasses both speech stages. Provide a short readiness summary for recognition, spoken output, keybinding and daemon connectivity. Offer an explicit voice check with “What time is it?” before provider setup. If speech output is unavailable, show the text answer and one concrete repair action. Reserve technical detail for the drawer.

## 4. Give actions an honest outcome

**Browser.** The [search guard](../src/browser/goal_machine.rs#L805) asks for reconsideration once. [Its test](../src/browser/goal_machine.rs#L2570) explicitly accepts a second `done` on the same unsubmitted form. This permits “Already done” with zero executed steps even when the agent has seen no results. Keep the bounded retry. If evidence is still missing, return an unverified outcome such as “I filled in the search, but I can’t see results yet.” Match the wording to actual steps. Test unchanged forms, results rendered at the same URL and already completed searches. Never force a click to satisfy the check.

The working tree adds [Gemini response schemas](../src/brain/gemini.rs#L700) to [browser planning](../src/browser/goal_runner.rs#L1149) and decodes [binary Live messages](../src/live/bridge.rs#L955). Keep both changes and the local validation. Add a provider request fixture for the full browser schema. [The converter](../src/brain/gemini.rs#L1248) currently retains only the first non-null type in an array. That fits today's nullable strings. Reject unsupported unions explicitly if the schema expands.

**Delegated jobs.** Preserve [the distinction between direct edits and a reviewable worktree](../src/a2ui.rs#L57), [immutable reviewed trees](../src/worktree.rs#L591), [restart recovery](../src/jobs.rs#L3077) and [conflict recovery](../src/daemon/ui_actions.rs#L747). Mirror these states in speech. “The patch is ready for review” and “I applied the patch” describe different events. For a direct edit, say where files will change before approval. Announce a blocked job once and keep the next action in Activity. Apply the same convention to drafted versus submitted browser forms.

**Locality.** A fresh request after the switch went to the configured loopback model `after`. The actual Activity snapshot said `cloud`. [UI conversion](../src/ui_state.rs#L128) equates every brain turn with Cloud. [Usage aggregation](../src/ledger/usage.rs#L295) counts it as cloud too, and [CLI output](../src/metrics.rs#L717) labels that category Gemini. A Cloud badge alone cannot establish a network transfer. Record the provider location used for each turn separately from its route and selected mode. Track any remote auxiliary calls. Render fixed commands, local inference, remote inference and unknown legacy records consistently in the pill, Activity and usage reports.

## 5. Sequence the work and measure it

1. **Before release**, turn the three blocker reproductions into integration tests. Include microphone shutdown and cancellation during setup. Separate runtime policy enforcement from UI badges.
2. **Next**, make five everyday local tasks work across natural phrasings and corrections. Start with time, timers, volume, file selection and stopping. Test multi-turn sequences, polite forms, disfluencies, negation and interrupted answers. Track correct action, wrong action, unnecessary escalation and extra turns separately.
3. **Then**, tune latency on real devices. Measure key release or detected speech end to first successful playback write, plus the time until playback stops after interruption. Report median and p95 by mode, warm versus cold setup, and headset versus speakers. Calibrate perceived delay with a separate acoustic test.

[Live timing](../src/live/bridge.rs#L1383) currently starts after setup and initial upload, [resets at the preceding turn's commit](../src/live/bridge.rs#L834), and [records first audio before playback](../src/live/bridge.rs#L864). [The ledger stores no Live first-audio value](../src/live/bridge.rs#L808). A long pause between turns can look like slow inference. A failed player can look fast. Use one monotonic timeline per request, with distinct capture, recognition, connection, model, tool, playback and stop events. Keep private content out of measurements.

The [module graph check](../scripts/check-module-dag.py#L2) covers library modules. The most consequential races here cross daemon tasks. Model capture ownership, cancellation and mode changes as explicit transitions, following the existing Live and browser state machines. Keep runtime updates fast by testing event order with barriers, including delayed completions and restarts, without sleeps as the correctness criterion.

## Verification and replay

The current working tree passed **921 Rust tests** and **41 browser extension tests**. Five Rust tests were ignored by the suite. Three require live provider credentials. The two wake benchmarks passed separately with installed models. Formatting, Clippy and Rustdoc with warnings denied, shell model tests, QML lint, cross-language contracts, version parity and the module dependency check passed.

Run the [standalone replay](replay.py) from the project root on Linux with Python 3, a writable executable temporary directory and access to local sockets.

```bash
cargo build --locked --bins
python3 review/replay.py
```

The replay runs the actual daemon and CLI with temporary homes, stubbed audio, transcription and file launchers, synthetic documents and a loopback provider. Assertions fail on regressions. The browser and Live state machine tests run under `cargo test --locked --workspace --all-targets`.

These results cover the working tree. The installed desktop service was left untouched. Live provider compatibility, device acoustics, actual browser interaction and a clean system installation remain unverified.
