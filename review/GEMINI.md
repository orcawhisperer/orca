# Which Gemini changes would help Orca?

[Voice and memory plan](VOICE_FIRST.md) · [Offline classification cases](decision_cases.py)

**First fix the return to a task.** “Make it shorter” should preserve “no hashtags” even after a clock question and a fresh voice connection. A more capable model still needs the latest draft and its constraints. Run the same journey against the current setup and each candidate separately.

The [current implementation](../README.md#stay-with-one-task) provides bounded Cloud context, draft review, local voice replies, an optional Helium brain and a manual audio-only Duplex trial. The rest of this document describes the evaluation and remaining targets, including saved tasks. No live results for these three candidate models have been collected.

## The work Orca needs to own

1. Assign a local thread ID at the start of a conversation. Attach each utterance to a task and revision. [Cloud Live](../src/live/bridge.rs) currently writes a missing thread ID. The [standard turn path](../src/discourse.rs) already tracks conversational context.
2. Keep the active task and a small set of paused tasks in the daemon. During a detour, retain the latest draft and clear any pending approval. Reconnect using a compact record of the user's constraints and verified progress. Keep private tasks transient. Offer explicit save, inspect and forget for recall across restarts.
3. Let speech, keyboard and pointer resolve one pending question for the exact reviewed account, audience, text and revision. A correction invalidates that review. Pause when speech is unclear. Escape, takeover and a changed destination invalidate pending work immediately. A delayed tool result cannot update a newer draft.
4. Record the attempt before dispatch. After a lost acknowledgement check for a matching result before doing anything else. Show “Checking whether it posted” for an uncertain outcome. A model prediction, completed click or empty composer cannot establish publication.

**First regression test.** Draft revision 1, shorten to revision 2, ask the time, replace the Live socket, return to the draft and say “Yes, but remove the link.” Expect revision 3 with the original constraints, zero submissions and one new review. Answer that review once, then replay the callback after reconnect. Expect one simulated submission and a verified receipt. Repeat with two plausible drafts and require a clarification before editing either.

## Decision 2 for ambiguous references

[Orca's turn classifier](../src/decisions.rs) offers continuation, a job follow-up and a new topic. A quick side request shares a category with a fresh topic. [The default Decision 1 settings](../src/types.rs) also affect desktop shortcuts and file-edit handling. A global version change would change several behaviors at once.

Keep unambiguous local commands fast. For ambiguous references, compare Decision 1 and 2 on two independent questions about the same compact input. Which task relationship fits? Is the user revising content? Keep the existing job routing. If multiple paused tasks fit, ask which one. Do not send page contents, approval tokens, full transcripts or microphone data to this classifier.

The [13 synthetic cases](decision_cases.py) emit plain request bodies and score saved responses offline. Only the four context fields enter the input. The labels stay local. Run from the repository root.

```sh
python3 -B review/decision_cases.py --case resume_edit
python3 -B review/decision_cases.py --model gemini-decision-1
python3 -B review/decision_cases.py --model gemini-decision-2
```

By default all commands are offline. To measure a model with a configured `GEMINI_API_KEY`, add `--evaluate` to one of the model commands. That sends 13 synthetic requests to Google sequentially and may incur charges. It reports the cold latency, warm median and input tokens along with the two quality measures. It never reads Orca's ledger or desktop.

The first command prints one REST body. The others print maps keyed by case name. For a later provider trial, submit each body individually and keep a separate JSON map of case name to raw response for each model. Run `python3 -B review/decision_cases.py --score replies.json` on each map. Compare missed relationships and the mean squared error of revision probabilities (Brier score, lower is better). “Yes” and “No” intentionally have identical labels here. Both can answer the current question. Only the local confirmation handler interprets the answer.

These cases check basic behavior. Before setting thresholds, collect a larger consented, labeled sample with accents, transcription mistakes, mixed languages, quoted text and interruptions. Keep a separate holdout set. Compare false resumes, missed corrections, unnecessary questions, timeouts and p95 latency against the current path. Run without affecting actions first. On errors or low certainty, retain the draft and clarify only when needed.

The [Decisions API](https://aistudio.google.com/docs/decisions-api#calibration-migration) requires recalibration when changing versions or the question batch. Use the actual production batch for the final evaluation. For yes/no answers read `noul` as the probability of yes, including 0 and 1. High confidence can also mean a clear no. The fixture omits optional yes/no criteria. The Rust client now accepts the documented criteria object.

## Helium for a browser task

The [browser planner](../src/browser/goal_runner.rs) already prefers the configured brain in automatic mode. Benchmark `gemini-helium` at low and medium thinking against the configured Flash-Lite on a simulated X composer. Keep the same page, action schema, tool permissions, retry budget and verification rules. Cover two “Post” buttons, placeholder text, account changes, edited content and a missing receipt. Compare verified completions, repeated actions, questions, latency and cost. Reject any variant that submits twice or submits the wrong content.

Use [the existing Gemini provider](../src/brain/gemini.rs) with a per-trial model selection. Follow the [Helium migration guide](https://aistudio.google.com/docs/whats-new-gemini-helium#migrate-from-gemini-3-8-flash) for native tools, structured responses and thinking configuration. Omit sampling overrides, check for truncation with the current short response budget and preserve provider-required state across steps. Keep the browser bridge responsible for reading the actual field and verifying the outcome. No live account is needed for this trial.

## Live Duplex 1 for interruptible conversation

The current [protocol](../src/live/protocol.rs) uses `BidiGenerateContent`. The [session machine](../src/live/session.rs) commits text on `turn_complete`. Duplex uses [Live Interactions](https://aistudio.google.com/docs/live-api/live-interactions) with overlapping speaker streams. It needs a separate adapter. Keep the current voice path available for rollback and one-off commands.

- **Start deliberately.** Keep wake detection local. Open Duplex only for an opted-in foreground conversation. Show a persistent microphone indicator in the bottom glow. Start with audio only, `store: false` and a minimal silent seed for the chosen task. Disable idle prewarming. End the session on Escape, stop, idle timeout or a time limit.
- **Hear the difference between “mm-hmm” and “wait”.** Prototype WebRTC for echo cancellation and media timing. With direct WebSockets, send 16 kHz PCM including silence every 100–500 ms during quiet periods and keep 24 kHz playback near 250 ms of queued audio. [Google's Duplex guide](https://aistudio.google.com/docs/live-api/duplex) explains that no interruption event arrives. Avoid cutting off playback on every local speech detection. Keep explicit stop and Escape local and immediate.
- **Show both speakers.** Key rolling captions by transcript ID and source. Replace provisional words in place. Never treat a transcript fragment or a stream ending as consent. Show the draft and verified browser state separately from spoken commentary.
- **Handle reconnects.** Reattach to the active interaction ID for a maintenance reconnect. For a new session, seed only permitted context from Orca. Deduplicate asynchronous tool calls by provider call ID and local task operation. Recheck cancellation, revision and target at dispatch.

Measure time from speech onset to audible yield, clipped first words, false stops on acknowledgements, echo-triggered actions and residual microphone activity after exit. Compare headphones and speakers at the user's normal volume. Include English and the user's other working languages. Require zero echo-triggered approvals and zero residual capture by the conversation session. Test one provider at a time and record peak memory.

At [published paid rates](https://aistudio.google.com/docs/models/gemini-live-duplex-1#pricing), ten connected minutes cost $0.90 for audio or $1.05 with continuous video, plus thinking and applicable search fees. Ordinary silence counts. WebRTC standby can reduce idle charges. The model cannot resume saved conversations across sessions. Neither the wake listener nor long-term task storage needs a continuously connected model.
