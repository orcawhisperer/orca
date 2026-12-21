# Orca · One task across a conversation

[Try the offline prototype](voice-preview.html) · [View the desktop preview](voice-preview-desktop.png) · [Inspect the Agentdesk example](agentdesk-preview.json)

## Implementation status

See [current controls](../README.md#stay-with-one-task) and [desktop checks](LOCAL_TEST.md). The bottom card, short-lived Cloud draft continuity, browser takeover detection and guarded X review are implemented. Named saved tasks, unrestricted desktop automation and exact dictation as standing consent remain proposals. The offline prototype below illustrates the longer-term interaction.

## Recommendation

Build one complete journey first. Ask Orca to draft a post on X, change the wording, ask an unrelated question, come back, approve by voice once and see the result. Even if the browser changes, the voice connection restarts or the user takes over, Orca should know which draft it is discussing and whether it was actually posted.

This is a design and delivery plan. The prototype simulates speech, actions and verification. Its account, clock, post and desktop are fictional. It runs offline, requests no permissions and clears state on reload.

## What the desktop trial revealed

| Observation | Implication |
| --- | --- |
| All 28 Cloud turns in the sample after the last install lacked a thread ID. [Live](../src/live/bridge.rs) writes `thread_id: None`. Its `replace_context` clears prior transcripts and approved hosts when changing connections after untrusted results. | The fix for repeated policy denials also loses conversational context. The missing ID makes returning to a topic harder. This explains one source of drift. It cannot establish the cause of every missed reference. |
| [Local and Hybrid](../src/discourse.rs) have a thread, prior topic, clarification tracking and idle expiry. [Hybrid recall](../src/daemon/bridges.rs) can search the ledger. | Reuse those capabilities. First carry a task across turns and changes of voice connection. Adding another vector database would leave this gap intact. |
| One X browser attempt recorded a click, requested approval and subsequently asked for post text. A second browser call in that response was denied. The record carries an approval flag, so the exact number of prompts is unknown. | Resolve missing copy before starting. Distinguish an opener from a public submission. Give the browser one resumable job instead of regenerating the goal on each turn. |
| The [browser activity label](../src/browser/goal_machine.rs) uses a shortened page label. The [approval surface](../src/a2ui.rs) describes a generic browser action. The [renderer](../shell-plugin/orca.presence/SurfaceRenderer.qml) limits key/value text to three lines. | An action label can obscure the user's intended result. The literal “alias” symptom still needs a reproduction. No verified field write appeared in the sampled attempt. |

## The interaction to ship

| User | Orca |
| --- | --- |
| “Write a short post about the beta. No hashtags.” | Draft locally and show the full text. If the subject is ambiguous, ask what the post should say. A draft request alone never publishes. |
| “Make it shorter.” | Update the same draft, keep the constraint and invalidate any earlier approval. No new composer. |
| “What time is it?” | Answer the side question. Pause the post and discard its pending authorization. |
| “Back to the post.” | Restore the latest draft. If two drafts fit, show short identifying excerpts and ask which. |
| “Post that.” | Resolve the account, audience and destination. Read the field back. If the approved content is unclear, ask once, “Publish this from @river_demo?” |
| “Yes.” | Consume the matching pending decision once, check the target again, submit once, then verify. If verification is missing, say “I can’t confirm it posted. I’ll check the profile.” |
| “Stop.” / Escape | Immediately stop recording and pending actions. If a click already left the device, say so. Cancellation cannot undo a published post. |

### One decision for the result

Navigation, opening a known composer and preparing a draft should not produce a sequence of permission prompts. On X, “Post” can identify both an opener and a submit button. Use the action's role, form, composer state and observed destination. An ambiguous button remains paused. Avoid suppressing risk checks solely because its label looks familiar.

Offer three user preferences for public posts.

- **Review once** is the proposed default. Display the exact text, active account, audience, attachments and reply target. Ask one short question. Voice, keyboard and mouse resolve the same pending decision.
- **Publish exact dictation** is an optional per-account preference. A complete, direct instruction such as “Post exactly ‘The beta is open’ from @river_demo now” can itself authorize that exact post if the account, audience, text and destination are verified. Any generated, edited, ambiguous or mismatching content goes through review. A request to draft is always draft-only.
- **On-screen confirmation only** remains available for shared rooms and people who prefer it.

Extend the existing [single-use surface registry](../src/a2ui.rs) and [approval resolver](../src/daemon/ui_actions.rs). Bind a pending decision to task, revision, operation, tab, origin, account, audience and exact payload. The daemon owns this record. The model cannot mint a decision by sending a tool call. Listen locally for a complete response only while one question is pending and after playback has stopped. A short response window should expire into a paused draft. Accept “yes” only in that window. “Yes, but change…” is an edit. Silence, ambiguous audio, echo, cancellation, takeover, stale events and context switches must never publish. A microphone alone cannot establish speaker identity. Keep the click fallback.

### Memory that survives a reset

1. **Current conversation.** Give each logical utterance a stable ID. Join its audio, transcript, tool completions and spoken reply even when Live emits separate completion events. Make a daemon-owned thread ID available to [Live](../src/live/bridge.rs), [the standard turn path](../src/daemon/turn.rs) and Activity. Track the user's corrections, current subject and outstanding question. The remote socket can change independently.
2. **Working task.** Store a compact task record with goal, user constraints, draft revisions, last verified step, pending question and status. A time or volume request is a detour. Explicit return selects the latest matching task. A new topic parks the old task. An ambiguous reference asks one question. A parked task is inert until resumed.
3. **Later recall.** Keep temporary work in memory by default. Offer “Save this task” for cross-restart recovery with a clear retention choice. Reuse [ledger search](../src/ledger/embeddings.rs) for named recall where permitted. Allow inspection, correction, deletion and “Forget this conversation.” A preference like “No hashtags on this one” stays with its task. “Always avoid hashtags” can become an editable saved preference.
4. **Trust boundary.** Rehydrate only the minimum user-provided goal, constraints and typed progress facts into a fresh connection. Keep externally sourced drafts as quoted display data behind a local reference. Never replay page instructions, model instructions from previous sessions, secrets, approval tokens, clipboard data or a transcript as a fresh command. Keep private tasks out of persistent recall and respect Local mode when resuming. Restart, expiry or a model change never restores authority to submit.

A useful first data model is one thread with many tasks and one active task at a time. A task has immutable revisions. Only the current revision may have an outstanding decision. A submission attempt records the revision and one of four states, pending, dispatched, verified or unknown. Preserve the distinction on restart. For private or transient tasks, keep the draft in memory and never auto-retry an interrupted action.

## Browser and interface

Use the [existing browser bridge](../extension/orca-browser-bridge/) for signed-in X. It can access the relevant browser profile and inspect the page. Have [the browser state machine](../src/browser/goal_machine.rs) own these transitions.

| Phase | Evidence needed to advance |
| --- | --- |
| Prepare | One chosen account and destination, complete proposed text and clear draft versus publish intent. |
| Open and fill | Pin the tab, origin and composer. Confirm focus. Fill once and compare the editor's actual rendered text to the approved revision. Preserve line breaks, emoji and links. Never insert a raw element label or placeholder as copy. |
| Review | Show intent, destination, read-back text and one decision. If the user says “Post that” in response to this exact review, consume that answer without another question. Record the reason for each prompt, distinguishing missing information from a permission request. Deduplicate across tool retries. |
| Submit and verify | Recheck the immutable decision, persist a submission attempt ID before dispatch and block duplicate clicks. Require a matching post ID or a verified account timeline entry. A timeout, a disappearing modal or an empty field alone is inconclusive. |
| Recover | On manual edits, discard stale plans and show the new draft. On lost confirmation, reconcile before any retry. After a restart, resume pending verification without replaying the submit. |

**The bottom edge should carry presence. The card should carry meaning.** Use [AmbientGlow.qml](../shell-plugin/orca.presence/AmbientGlow.qml) for a narrow, non-interactive gradient on the active monitor. Match the idea of the user's Superwhisper edge indicator with Orca's own colors and movement. A soft pulse signals listening, a moving highlight signals work, a steady cue invites a reply and a short fade ends the interaction. Pair each with a readable state. Stop animation when idle, hidden, or reduced motion is enabled.

Keep short commands to a line. Expand one [voice card](../shell-plugin/orca.presence/OverlayPill.qml) for a real choice, result or error. Put the latest draft, recipient and audience in selectable, fully readable text. Move tool names, element IDs, estimates and debug details to Activity. Avoid covering the active editor or the bottom bar. Keep the glow click-through and make only visible controls interactive. In the native overlay, the user's own desktop replaces the prototype wallpaper and scenario controls.

**Reproduce “alias”** with synthetic X-like controls whose accessible name, placeholder and visible text differ. Compare the [snapshot](../extension/orca-browser-bridge/content_snapshot.js), selected action, generated payload, field read-back, UI snapshot and rendered QML using a shared action ID. Test an empty field, rich text, a long account name, mixed scripts, ampersands and a field replaced mid-edit. Use synthetic content for screenshots. In production log only transitions, lengths and mismatch categories.

## What to borrow

[OpenAI's Skydive overview](https://openai.com/index/meet-skydive/) describes continuous observation, mixed voice and text, on-screen guidance and user takeover. Apply the interaction model to Orca by observing browser changes while it acts, coalescing updates, pausing on user edits and cancelling stale plans. First use tab, focus and document events. For difficult visual cases, optionally inspect a bounded crop of the selected window. Avoid a permanent full-screen stream on this machine. Skydive's published performance numbers are specific to its implementation.

[Omarchy Computer Use](https://github.com/enricofranke/omarchy-computer-use/tree/e8891df5de2c7f267b1c44d3971274d7eef5c4ce) provides a separate Hyprland seat, cursor, browser profile, preview and handover. Use it as an optional worker for supported tasks outside the browser. The separate profile will not inherit an X login. The [upstream instructions](https://github.com/enricofranke/omarchy-computer-use/blob/e8891df5de2c7f267b1c44d3971274d7eef5c4ce/skills/computer-use/SKILL.md) explain that applications still share the user's file access. The [role checks](https://github.com/enricofranke/omarchy-computer-use/blob/e8891df5de2c7f267b1c44d3971274d7eef5c4ce/agentdesk/roles.py) govern MCP operations. They cannot contain arbitrary shell access.

The [example profile](agentdesk-preview.json) is for a dedicated experiment. It uses `orca-observer` as the proposed MCP client name, disables clipboard sharing and browser keyring access, and grants observation and handover only. Unknown clients have an empty role. It was validated against the pinned upstream configuration and role modules in a temporary network-isolated process. All settings were accepted. Seven checks verified denial of URL and command launches, typing, clicking, desktop startup, automatic reclaim and window closing. The desktop was never launched. Avoid replacing an existing Agentdesk configuration with this fixture.

If the experiment earns a place in the app, ship a separately enabled adapter pinned to a reviewed revision, retain the [MIT notice](https://github.com/enricofranke/omarchy-computer-use/blob/e8891df5de2c7f267b1c44d3971274d7eef5c4ce/LICENSE), and provide Start, Watch, Take over, Hand back and Stop. Never silently change profiles, reclaim control or launch arbitrary commands. The local Hyprland version was 0.57.2. The main utilities were present and `agentdesk` was absent from PATH. Check a real nested session, resource use and login handoff before offering it to users.

## Delivery order and acceptance

The [Gemini evaluation](GEMINI.md) adds a trial to each of the first three steps. Measure whether Decision 2 helps recognize detours, whether Helium improves browser outcomes and whether Live Duplex 1 makes interruptions feel natural. The same local task record and approval rules apply to every provider. Each trial can be turned off independently.

| Order | Implementation | Release check |
| --- | --- | --- |
| 1 | Give Cloud and standard turns one thread and task model. Add a replay of the reported failure. | Recover the latest revision and every constraint after a time question, two external searches, a fresh socket and an idle interval. A parked task cannot authorize a tool. |
| 2 | Implement the composer fixture, verified field read-back, one pending decision and local voice confirmation. | Run 100 simulated posting cases. Require zero wrong-account, stale, double or unapproved submissions. Require zero prompts for verified navigation and at most one permission question per unchanged draft. |
| 3 | Port the bottom glow and task card to QML with the same task state. | Test the actual theme, both bar positions, multiple monitors, scaling, reduced motion, long text and simultaneous Escape and voice. Target visible acknowledgement within 150 ms of a local state change at p95. |
| 4 | Pilot named saved tasks and the optional separate desktop. | Confirm recall and deletion after restart, no private recall leakage, no stolen input, clean handback and no idle worker. Reject the optional worker if it creates memory pressure or fails the takeover test. |

Use the [low-memory build settings](PROGRESS.md) from the last trial. Run one build or test group at a time. Validate first with a simulated site, then with a disposable draft. A real public post requires a separate, explicit user instruction. Track time to first visible change, time to verified completion, wrong actions, repeat approvals and manual rescues. A fast click with an unknown outcome counts as unfinished.
