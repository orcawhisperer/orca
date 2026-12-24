# Orca’s path to A+

**Goal** — Someone can install Orca, speak normally, correct a request mid-sentence, interrupt a reply and trust the outcome without learning command syntax.

The [reviewed build](README.md) earned a provisional **B+**. It passed 913 Rust tests, 41 extension tests and the isolated daemon replay. Five hardware or provider tests were skipped. The next investment should be in completing everyday tasks reliably on a real desktop.

See the [execution report](PROGRESS.md) for measured results and the [reserved speech evaluation](SPOKEN_EVALUATION.md) for the 100 remaining cases.

**Planning assumption** — One full-time engineer, access to two representative Omarchy machines and a small group of testers. Allow six to eight weeks for a release candidate and evaluation. These are proposed targets and estimates. The grade depends on the results.

## What earns each grade

| Grade | Evidence required |
| --- | --- |
| **A−** | Every change runs the daemon replay. Interruption, privacy, mode changes and recovery pass the failure cases below. A real-device baseline exists. |
| **A** | A− holds. Everyday conversations meet the accuracy and speed targets. Fresh installs, common failures, browser tasks and job approvals pass end to end. |
| **A+** | A holds on the release candidate. Uncoached users succeed in a week of daily use, the endurance run passes and no critical or high-impact defect remains open. |

**Release blockers override all scores.** Stop promotion for any unintended side effect, new action after cancellation, unauthorized disclosure, microphone operation beyond the selected listening policy, lost user work or unsupported claim that an action succeeded. If an operation already started, verify its state and explain what happened before offering a retry. Never silently repeat a write or submission.

## Delivery sequence

### Week 1 · Make failures reproducible

- [x] **First pull request** — Add `cargo build --locked --bins` and `python3 review/replay.py` to [CI](../.github/workflows/ci.yml). Replace the fixed capture delay in the [replay](replay.py) with a signal from the recorder stub. Run 20 consecutive passes and prove a deliberately wrong expected result fails the check.
- [x] Record one monotonic timeline per request across [capture](../src/daemon/voice.rs), recognition, routing, tools, [Live](../src/live/bridge.rs) and playback. Include cancellation, audio stop and microphone release. Use random request IDs and timings only. Exclude speech, transcripts, titles, paths and prompts.
- [ ] On each machine, collect baseline timings for a headset and built-in speakers. Cover push-to-talk, wake and follow-up, with cold starts separated from warm requests. Use an acoustic loopback recording of synthetic speech to compare software events with audible onset and silence.

**Exit** — Publish the baseline and the three largest measured delays. Freeze the evaluation cases and reference hardware before tuning. Record missing measurements as unknown.

### Week 2 · Make interruption and privacy dependable

- [ ] Interrupt at capture, recognition, connection setup, upload, approval, tool dispatch and playback. Exercise Escape, a second press, toggle, shutdown and a mode switch in both directions. Hold the old operation at a test barrier, interrupt it, then release it. Verify that it cannot take over the next turn.
- [ ] In [Local mode](../src/daemon/state.rs), count outbound requests from inference, retries, browser planning, auxiliary decisions and delegation. Separate previously running jobs from new work. Show any continuing remote job and a cancel control when switching to Local.
- [ ] Kill the daemon during capture and restart it. Clean up only abandoned Orca-owned recordings. Verify that concurrent recordings, unrelated files, pending reviews and user edits survive. Test missing audio devices and a stalled player.
- [ ] Verify Conversation off during Live setup, speech and idle listening. Test the separate setting for a short follow-up after a question. The pill must say when the microphone is open. Never invite a hands-free reply while capture is unavailable.

**Exit** — All named cases pass plus 1,000 reproducible randomized event sequences with zero release blockers. Verify real microphone shutdown and playback interruption on both audio paths.

### Weeks 3–4 · Make ordinary speech work on the first try

Start with time and date, timers, volume, file selection and stopping. Extend the [local router](../src/router_t0.rs), [conversation state](../src/discourse.rs) and [file selection](../src/daemon/file_surfaces.rs) only where failures show a gap. Preserve the existing tool policy and approval boundaries.

| Conversation to test | Required outcome |
| --- | --- |
| “Set a timer for ten… actually, five minutes.” | Exactly one five-minute timer. A pause alone must not commit the first number. |
| “Make it a little quieter.” Then “A little more.” | Continue the last clearly identified volume target. Ask once if the device or player is ambiguous. |
| “Find my résumé.” Then “The second one.” | Accept a bare ordinal only after Orca explicitly offered to open a file from that exact, current list. Revalidate it, consume the selection once and ask again if the list changed. |
| “Don’t open it.” Or “What happens if I say ‘close the tab’?” | No action, including through model fallback. |
| “Stop.” Then immediately “What time is it?” | Stop the old reply, retain the first syllable of the new request and answer once. |
| “Local mode is useful.” | Leave the setting unchanged across all transcript chunk boundaries. |

- [x] Run [300 development text cases](../tests/everyday_speech.rs) with expected actions, arguments, forbidden effects and allowed clarifications. Reserve [100 spoken goals](SPOKEN_EVALUATION.md) across five task families.
- [ ] Record and score the reserved cases with multiple speakers at different speeds and noise levels.
- [ ] Review failed recordings by stage. Separate recognition errors, premature sentence endings, incorrect routing, tool failures and awkward replies. Tune the largest measured cause first. Keep feedback brief and specific, such as “Five minutes, starting now.”
- [ ] Compare each change to the baseline. Reject speed improvements that increase clipped speech, false wakes or unintended actions.

**Exit** — Meet the accuracy, interruption and response targets below. Report misses by task family and audio path so a strong average cannot hide one broken workflow.

### Weeks 5–6 · Finish the desktop experience

- [ ] **First run** — Make [Doctor](../src/bin/orca-ctl.rs) and the [System tab](../shell-plugin/orca.presence/SystemTab.qml) distinguish configured, reachable and unavailable. Check the daemon, binding, microphone, recognition, speech output and local model. Offer a keyless spoken time check and one repair action for each failure.
- [ ] **Visible state** — Inspect the rendered pill, drawer and Activity on the actual shell. Check keyboard access, scaling, contrast, cancellation and stale notifications. Distinguish local commands, local inference, remote calls and unknown historical records. When speech fails, show the answer subject to privacy settings.
- [ ] **Browser and jobs** — Exercise the installed extension against disposable pages and a temporary repository. Cover results rendered at the same URL, unchanged forms, a lost connection after submission, approval dismissal, worktree conflicts and restart. Require independent evidence for “submitted” or “applied.” Keep “drafted” and “ready for review” distinct.
- [ ] **Providers and recovery** — Run the [provider evaluations](../tests/brain_eval.rs) and wake benchmarks on the designated test setup. Exercise unavailable models, lost connectivity, rate limits, expired credentials and slow replies. Test installation, upgrade and rollback with existing settings and data. Keep paid calls out of ordinary pull requests.

**Exit** — Every supported workflow has a recorded pass or an explicitly documented gap. A gap in a core workflow holds the grade below A. Start the pilot only after the release blockers are clear.

### Weeks 7–8 · Validate daily use and decide

- [ ] Recruit ten people unfamiliar with Orca. Give each ten goals without suggested phrases, then collect seven days of opt-in daily-use feedback. Ask where they repeated themselves, hesitated or wondered whether the microphone was active. Keep personal content out of reports.
- [ ] Run an eight-hour endurance test with 1,000 mixed turns, reconnects, device changes, sleep and resume. Check for crashes, stranded processes, stuck microphone indicators, orphaned recordings and growth in idle memory after model unload.
- [ ] Fix the highest-impact failures and add a permanent regression for each. Rerun affected evaluations on the exact candidate. Record the build identifier, hardware, model versions, sample counts, failures and rollback procedure in the release report.

## Proposed release scorecard

Use the [anonymous worksheet](ASSISTANT_SCORECARD.md) to check the thresholds. It keeps the reserved cases, physical-device timings and pilot separate from synthetic development results.

| Measure | A+ target | How to judge it |
| --- | --- | --- |
| Trust | Zero observed release blockers | Inspect actual tool calls, network destinations, microphone state and resulting files or app state across all suites and the pilot. |
| Everyday task accuracy | At least 95 of 100 unseen spoken cases correct, with at least 18 of 20 in each family | Score the final state and arguments. Count an unnecessary repeat as a miss. A required clarification is correct when the case is genuinely ambiguous. |
| Local routing | At least 98% of clear local requests stay local in Hybrid | Count unnecessary model calls on the eligible cases. Report the denominator. |
| Response speed | Warm p95 of 1.2 seconds for push-to-talk local commands, 2 seconds for hands-free local commands and 3 seconds for simple Cloud replies | Measure key release or actual speech end to the first audible answer. Exclude chimes. Report cold starts, tool waits, timeouts and errors separately. |
| Interruption | p95 at most 200 ms from Escape to silence and 600 ms from spoken interruption onset to silence where voice interruption is enabled | Measure actual playback on headset and speakers. Test overlapping speech and echo. |
| First use | At least 9 of 10 new users get a spoken local answer within five minutes | Start from a clean installation with no provider key. Include setup and report model download time separately. |
| Natural interaction | At least 90 of 100 uncoached goals completed and at least 8 of 10 users rate conversation 4/5 or higher | Ask people to rate timing, clarity and ease of correction separately. Review every low rating. |
| Reliability | Zero crashes, hangs, lost work or leaked capture processes in the endurance run | Compare process counts, audio streams and idle memory at the start and end. Investigate persistent growth before release. |

For each latency target, collect at least 100 observations per reference device and audio path. Report the median and p95, the time within which 95% of observations finish. Keep failures in the task score. List every skipped check. These small samples support a release decision and cannot establish a universal failure rate.

**If time is tight**, narrow the feature scope. Defer new providers, a new wake word, broader autonomy and a visual redesign until the core conversations work reliably. Preserve the trust checks and the real-device pilot.
