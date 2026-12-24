# Your first tasks with Orca

Start with **Hybrid**, push-to-talk and a disposable desktop profile. In Hybrid, Orca transcribes speech locally, handles supported commands here and can send a question and context to a model for an answer. You can use the clock, timers and saved facts without a provider key. The [engineering review](README.md) tracks the limits of this test build.

## Hear a local answer

1. Follow the [installation instructions](../README.md#quickstart) in this checkout. Open **System → Check setup**. Try **Hear the time**. This checks speech output without opening your microphone. If you hear nothing, check the selected PipeWire sink and whether `pw-play` and `espeak-ng` are installed.
2. Open **Now** and select “What time is it?” from the examples. This fills the text box. You can change it or press Enter. The typed answer appears in the drawer.
3. Once local speech recognition is ready, hold **Super + Alt + Space**, say “What time is it?” and release. You should hear one answer. While listening or speaking, **Escape** stops the active interaction. You can also run `orca-ctl cancel`.
4. Try “Set a timer for ten minutes… actually, five minutes” in one press. Check `orca-ctl timers list`. Expect one five-minute timer. Cancel it by its displayed ID. If you see a different outcome, check what happened before retrying.

For a named timer, try “Set a timer for five minutes called green tea.” In testing, speech recognition often turned “tea” into “T.” If Orca hears a single letter as the name, it asks for the full request again with a longer name. You can type the complete command to use one letter. Check the name and duration before repeating anything.

If Orca says it missed the request, repeat the full command. For example, say “Set a timer for ten minutes” again. A bare “minutes” after a failed recording cannot finish the previous timer.

The example below uses the real drawer on a test desktop. A loopback service supplies the test model. These screenshots contain only invented data.

![Orca Now tab with Hybrid selected and four examples that fill the input](assistant-ui/ready.png)

To check setup from a terminal, run the following commands in your desktop session.

```sh
orca-ctl doctor --live
orca-ctl test-voice
orca-ctl status
```

For local recognition without Superwhisper, install ONNX Runtime and run `orca-ctl download-models --asr`. For neural speech add `--kokoro`. Check installed assets with `orca-ctl download-models --verify`. When idle, restart with `systemctl --user restart orcad.service`. Model downloads require a network connection.

## Decide what leaves the machine

| Mode | What you say | What to watch for |
| --- | --- | --- |
| Hybrid | Local transcription. Supported commands stay local. The text provider can receive other questions, conversation context and authorized tool results. | Check the text model in Now and any destination on a review before sending. |
| Cloud | Voice goes to Gemini Live, including simple requests. Typing uses the configured text provider. | A later withdrawal can stop an action. It cannot recall transmitted audio. Switch before speaking about private material. |
| Local | Local transcription and an on-device model for open questions. Local commands work without that model. | Web pages, network tools and already-running jobs may still communicate. Check active jobs separately. |

For eligible development, review [Google’s use restrictions and data terms](https://aistudio.google.com/docs/terms) and [pricing](https://aistudio.google.com/docs/pricing) before following [Gemini setup](../README.md#configuration). The API has professional and business use restrictions. Reassess provider eligibility before a consumer rollout. Keep credentials out of prompts, source code, command arguments and screenshots.

A fresh install starts with wake listening off. Keep **Conversation** off until you have tried interruption with your own microphone and speakers. When enabled, check the microphone indicator and whether the pill says **Speak to interrupt**. Try a headset first. Anyone nearby or recorded audio could trigger [hands-free listening](../README.md#optional-hands-free-listening).

## Keep the thread through a detour

In Hybrid, try “A jar holds nine blue beads and four green ones. Which color is more common? Just the color.” Ask for the time. Then ask “Why?” and “In Spanish.” Look for an explanation of the bead count and a translation of that explanation. Finish with `orca-ctl new-topic` before asking about something unrelated. Conversation history has a time limit and can omit previous answers that used private data. In the [Gemini walkthrough](ASSISTANT_IMPLEMENTATION.md#a-conversation-a-note-and-a-draft), Orca explained that there were nine blue beads and four green ones. A new topic dropped those counts from the next question.

For a quick calculation, try “What is twenty plus forty?”, “Now subtract two”, “Plus eight”, “Divide by three”, and “Show your work.” Expect 60, 58, 66, 22, then an explanation of the last step. The on-device calculator accepts simple operations on two whole numbers and carries exact fractions. Its last result is available for up to one minute. A clock check leaves it in place. An unrelated request, a missed recording, Escape or a new topic clears it. If speech recognition misses a number, include the starting number when you repeat the calculation. More complex problems can reach the configured model. Cloud voice sends the audio to Gemini Live first.

## Draft from a note

Use a temporary profile with two short text files in its indexed Documents folder. Label them “Project Notes Indigo” and “Project Notes Copper”. Put separate invented facts in each. Leave real account tabs closed.

1. Ask “Find my two project notes.” Check the order of the results. “The second one” only works after an invitation to open a file. Otherwise use “Open the second one.” A changed or expired list needs a new search.
2. Try “Actually, use the first one. Read it and draft a three-line update here. Don’t publish it.” Open **Review note**. Inspect the path, the exact text, any truncation warning and the provider. To decline, choose **Discard excerpt**.
3. Choose **Use once** to authorize the displayed text for one draft. Check **Open draft**. Ask the time, then say “Shorten that draft to one sentence.” Verify that the correct person, quantity and deadline survived.
4. Choose **Undo AI edit** or say “Restore the previous draft.” Check that the three lines return. You can undo the most recent model edit once, while the original draft is still available.
5. Edit the text and choose **Save edit**. This updates a temporary draft on this device. **Copy** writes to your desktop clipboard, where clipboard history may retain a copy. Save work you need to keep in your own document.

![Three-line unsent note draft with copy, edit, clear and hide controls](assistant-ui/draft.png)

![One-sentence draft with Undo AI edit available](assistant-ui/restore.png)

For short three-line drafts, Orca can ask the model for headings and keep the approved words in order. A later shortening can rejoin the original phrases locally. Check the meaning, especially which task a date belongs to. Other edits can need another review before a model receives the text. Saving a manual edit clears the previous undo choice.

The note list and approval each have a two-minute lifetime. A draft expires after 30 minutes. Closing the drawer can preserve an unsaved edit for the same active draft on that display. **Resume edit** appears while it still matches. Starting a new topic, restarting or switching mode or model can clear this work. No part of this exercise publishes a post or sends a message to another person.

## Give Orca a memory you control

### Keep one detail briefly

In the text box or with Hybrid push-to-talk, try “For this chat, remember that my pickup label is JuniperSC.” Check the countdown. Choose **Read note** and press **Ask**, or say “What is my pickup label in this chat?” Choose **Forget note** and press **Ask** to clear it. The buttons fill the request box and wait for you. A new topic drops a pending shortcut.

![A temporary note, its countdown and the Read note and Forget note controls](assistant-ui/temporary.png)

The note stays in memory on this device for up to two minutes. Reading it never extends its lifetime. Orca asks you to clear an existing note before replacing it. The note is separate from the conversation sent to a model. Ask for it directly. Use **Hybrid** or **Local** before speaking, since **Cloud** already sends your voice to Gemini. Keep credentials out of all notes.

### Save a fact across sessions

Use one fact per request. If the fact has a time limit or depends on another instruction, Orca can ask for clarification. Use the temporary note above for a short conversation.

Try “Remember that I prefer train travel.” Open **Now → Memories**, find the fact, correct it and choose **Save**. Pin a fact for local answers. Search can suggest similar entries. Read the proposed match before using it.

![A search for platform train returned one possible saved fact with a View button](assistant-ui/found.png)

**Use once** lets you inspect one fact and type a question. Check the provider and destination. **Send once** authorizes that fact and question for a remote answer. **Ask once** uses a local model. The answer disappears when you close the view. To remove a fact, select **Forget** and confirm. This does not erase previous exports, clipboard history or data already received by a service.

In **Local** mode, a pinned fact can accompany ordinary questions even on unrelated topics. Use `local_memory = "off"` under `[runtime]` to disable automatic context. Choose `"relevant"` to include matching saved facts or project details as well as pins. A loopback address alone cannot guarantee that your model server stays offline. Verify the server before allowing access to personal data.

Saved facts, temporary drafts, conversation context and the local activity ledger have separate lifetimes. **Recent** summarizes recent tool outcomes for the current topic. It is a short recap, so check timers, files and jobs directly when the outcome matters. See [what Orca keeps](../README.md#what-orca-keeps).

### Look up an earlier conversation

If you already keep chat text, type “Search my chat history for Copper” in **Now**. Choose **View result** to see up to three matching excerpts with dates. Read them as old conversation, including any mistakes. The search uses words from the question or reply. Try a shorter topic if nothing matches. Orca keeps the excerpts on the device and does not read them aloud.

This requires `save_turn_text = true` under `[ledger]` with privacy mode off. Keeping turn text is optional and affects future conversations. Leave the default off if you only need saved facts. Asking “What did we talk about last time?” explains how to search without opening anything. Use typed input or Hybrid push-to-talk. Live sends your voice to the provider and cannot retrieve this history.

The view expires after two minutes. **New topic** closes it and resets the thread. Changing a memory also closes the view. These controls leave the retained conversation intact. Clearing the ledger also removes eligible job records. It keeps saved memories, active jobs and work awaiting review.

## Check a reminder

On Omarchy with a working user service manager, try “Remind me in five minutes to check the bread.” Listen for confirmation of a scheduled reminder. “How many reminders do I have?” gives a count. To see the labels, ask “Show my reminders” and choose **View result** in **Now**. Privacy mode hides labels. A confirmed schedule can still miss a notification if the desktop is unavailable later. If the reply says the schedule is uncertain, check the list before trying again.

## Find a control without clicking

With a supported native app in focus, ask “Where do I click to export?” Orca looks for a single visible control with a matching accessible name. A temporary guide points to the control. You decide whether to click. Say “Clear the highlight” to remove it. If the app exposes no suitable accessibility information, the control is hidden or more than one control matches, Orca can decline. Keep the app in focus.

For a webpage, install the optional [browser extension and native bridge](../extension/orca-browser-bridge/) and try “Point to the Dark Mode switch on this page.” Page access has a wider privacy impact than opening a URL. Use a disposable browser profile to test it. If you take over, navigate or lose the connection during an action, check the site yourself before trying again. An accepted click alone cannot prove the site completed a purchase, upload or submission.
