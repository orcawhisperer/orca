# What we test in Orca

**Scope · Supervised alpha.** This is a map of the review. For pass counts, failures and limits, see [the engineering findings](ASSISTANT_IMPLEMENTATION.md). The links in each row lead to a check or the review behind it. Most use an isolated desktop, invented data and synthetic voice. No signed-in personal session is needed.

## Voice and conversation

Start by holding a key and asking a question. Change your mind while Orca is listening, thinking or talking. The test checks what it heard, what it did and what you can still see.

| Feature | What we check | Evidence |
| --- | --- | --- |
| [Push-to-talk](assistant_microphone.py) | Hold or toggle to start. Release, cancel or lose the input. Check that capture ends and the indicator clears. | Virtual audio |
| [Wake word](assistant_wake.py) | Say “Jarvis,” give a supported command, stay silent or play similar words. Distinguish restricted wake from full assistant access. | Synthetic speech |
| [Spoken replies](assistant_timing.py) | Measure from release or the end of speech to the first words. Keep startup, warm use and long idle periods separate. | Virtual audio |
| [Interruption](assistant_checks.py) | Stop during capture, recognition, a pending action or playback. Start another request. Check for late sound and late effects. | Daemon and audio |
| [Corrections](assistant_speech.py) | Withdraw a timer, correct a number or finish with “never mind.” Check the timer list and the memory store. | Synthetic speech |
| [Follow-ups](assistant_guide.py) | Explain an answer, ask the time, return to the first topic, translate it and then clear the conversation. | Real Gemini |
| [Everyday questions](assistant_conversation.py) | Test dates, time, calculations and a multi-turn problem. Ask about a quoted instruction without executing it. | Local and Gemini |
| [Live voice](assistant_live.py) | Send generated speech. Check exact answers, one timer per request, withdrawal and timeouts. Preserve failures. | Real Gemini |
| [The Now panel](assistant_panel.py) | Inspect the current mode, try an example, type instead of speaking, stop and return to the result. | Isolated desktop |

**What remains open.** A generated voice cannot tell us whether a person across the room can wake Orca, hear a clear reply and interrupt over speaker echo. Headsets, speakers, real room noise and natural conversation still need a pilot.

## Memory and personal work

Ask Orca to remember an invented detail and draft from one of two files. Check that a choice applies only to the intended detail, file, provider and task.

| Feature | What we check | Evidence |
| --- | --- | --- |
| [Temporary notes](assistant_checks.py) | Keep a detail for this topic. Try a follow-up and start a new topic. Check that the detail was never saved permanently. | Local checks |
| [Saved facts](assistant_checks.py) | Save, recall, correct and forget a fact. Look for unintended writes when a model suggests a change. | Local checks |
| [Permission to share](assistant_memory_control.py) | Choose one fact for one answer. Reuse the permission, change the subject or edit the fact while waiting. | Recorded requests |
| [Earlier conversations](assistant_history.py) | Compare history off and on. Search by topic. Keep excerpts on the computer and close the results on reset. | Local checks |
| [Private context](assistant_providers.py) | Inspect outgoing requests for unrelated file names, desktop details, settings and note text. | Recorded requests |
| [File selection](assistant_pilot.py) | Find similar names. Open one through a test launcher and choose another for a draft. Check the actual target. | Local and Gemini |
| [Drafting](assistant_draft.py) | Preview the excerpt and destination. Approve once. Challenge the draft with misleading instructions and invented outcomes. | Local and Gemini |
| [Edit and undo](assistant_panel.py) | Shorten, make a manual change, interrupt or restore a draft. Verify that the source is unchanged and nothing was sent to a recipient. | Isolated desktop |
| [Activity and receipts](assistant_checks.py) | Compare the answer and activity entry with the observed change. Check failed tools, partial success and ambiguous results. | Controlled actions |

**What remains open.** Remembering a saved fact, searching past chats and sending context to a provider require separate choices. Tests inspect requests at the computer. They cannot prove what a remote provider later retains or deletes.

## Desktop and browser actions

Ask for help with a control. Have Orca point to it, change windows or take over yourself. A successful test depends on the resulting state, including whether anything else changed.

| Feature | What we check | Evidence |
| --- | --- | --- |
| [Native guidance](assistant_native.py) | Find one visible control by its accessible name. Refuse ambiguous or hidden targets. Highlight without clicking. | GTK desktop |
| [Apps and windows](assistant_checks.py) | Open, focus or close a target. Switch focus during a spoken request and check which window actually changed. | Private desktop |
| [System controls](assistant_checks.py) | Check volume, mute, display, brightness, night mode and other settings against reported state. Include refused or ineffective changes. | Mixed lab tests |
| [Media playback](assistant_media.py) | Exercise player controls. Check the command, selected player and response when the player fails or disappears. | Private media bus |
| [Timers](assistant_conversation.py) | Set, inspect, withdraw or cancel. Check the duration and timer count after a retry or interrupted request. | Local and Gemini |
| [Reminders](assistant_reminders.py) | Compare the requested reminder with scheduled entries. Account for delays, collisions, private labels and unconfirmed delivery. | Test scheduler |
| [Saved routines](assistant_routines.py) | Run a sequence, fail an intermediate step or stop it. Verify the remaining steps do not run after cancellation. | Controlled actions |
| [Browser bridge](assistant_browser.py) | Point, click or stop on duplicate or replaced controls. Move the pointer, scroll or type during a decision. Count actual clicks. | Chromium |
| [Delegated work](assistant_jobs.py) | Review a proposed edit. Deny, approve or cancel it. Preserve a competing edit and protect work still waiting for review. | Disposable Git |

**When to install the extension.** Leave it out for everyday questions, memory, drafts and native guidance. Add the extension and native bridge for webpage controls. A confirmed click does not establish what a site did next.

## Models, reliability and release

Use the same candidate throughout. Include disconnected services, sleep-like pauses and long idle periods. A reliable assistant must tell you when it cannot verify an outcome.

| Feature | What we check | Evidence |
| --- | --- | --- |
| [Hybrid routing](assistant_checks.py) | Keep supported commands local. Inspect what goes to the model for a general question or follow-up. Change modes mid-request. | Recorded requests |
| [Model decisions](../tests/brain_eval.rs) | Inspect tool choices and arguments. Challenge the model with misleading text. Simulate every action. | Real Gemini |
| [Web search](../src/brain/gemini.rs) | Request a search and check that a source is returned. A citation alone cannot establish accuracy. | Real Gemini |
| [Local operation](assistant_models.py) | Check the model files and run offline requests. Separate hearing, routing and answer errors. | Local models |
| [Provider failures](assistant_providers.py) | Simulate rejected credentials, rate limits and disconnects before and after an action. Look for duplicate actions on recovery. | Test providers |
| [Install and restart](assistant_install.py) | Use a fresh home, no key or missing assets. Check upgrades, rollback and state after restarts. | Isolated homes |
| [Eight-hour run](A_PLUS_PLAN.md) | Mix 1,000 turns with quiet intervals. Switch virtual audio devices, reconnect the browser bridge and pause and resume the process. | Endurance lab |
| [Other assistants](ASSISTANT_IMPLEMENTATION.md) | Compare Skydive’s published interaction design and Omadive’s code and tests. Identify what to borrow and where to limit access. | Design review |
| [Release decision](ASSISTANT_SCORECARD.md) | Require two physical setups, 100 reserved speech goals and a seven-day trial with ten new users. Keep unmeasured results blank. | Field work due |

**Why eight hours?** The clock runs in real time. The assistant spends much of it idle. We check for open recorders, stuck playback, memory growth, lost state and failures after a pause. It uses a test service and generated audio. It never needs an eight-hour recording of your room.
