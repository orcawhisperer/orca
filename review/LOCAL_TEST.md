# Orca voice check · 5–10 minutes

Start in Cloud if you want to test Gemini Live. Cloud sends audio to the configured provider and may incur charges. For an offline check, switch to Local first and skip the Cloud section. Click the Orca icon in the bar, open **System**, then choose a mode. The terminal equivalents are `orca-ctl mode set local` and `orca-ctl mode set cloud`. The selection persists.

Hold **Super + Alt + Space** while speaking and release to send. **Super + Shift + Alt + Space** starts or stops hands-free capture. **Esc** cancels an active request. Use a separate press for each quoted request unless the indicator already shows Orca is listening.

[Speaking glow](interrupt-glow.png) · [Active draft](now-draft.png) · [Setup checks](setup-checks.png) · [Post review](native-voice.png)

These screenshots use sample data.

## Verify the running build

1. Open the Orca icon → **System → Check setup**. Look for “Running the installed build”, “Loaded on the desktop” and “Connected with player controls”. The CLI equivalent is `orca-ctl doctor --live`. Use `orca-ctl doctor` for the static settings check.
2. Choose **Hear the time** while idle, or run `orca-ctl test-voice`. Expect one spoken time with no listening prompt, including with Conversation on. No cloud model is needed.
3. Turn Conversation off during the short pause after a response. The old conversation must not open a new mic. With the separate automatic question follow-up option enabled, a fresh question may open a short listening window. Re-enable Conversation for the interruption and draft checks.

Run `omarchy-shell orca.voice preview` with Orca idle. A light should spread across the bottom of the focused screen for three seconds. `omarchy-shell orca.voice status` reports the mode, monitor and glow dimensions while it runs. With glow off, set `orca-ctl glow set pill` first.

Run `orca-ctl browser status`. Look for a connected bridge with both `youtube_player_fullscreen` and `focused_video_close`. If either capability is missing, reload **Orca Browser Bridge** once in `brave://extensions`. Restarting the daemon alone cannot replace an already running browser worker.

## Quick retest for video, computer control and conversation

1. **Player selection.** Say “Open YouTube”, then “Play the first video”. Check that Orca stays on YouTube. If an earlier version left a watch page expanded, refresh it once.
2. **Player layers.** Say “Make the YouTube video full screen”. Check the corners for thumbnails or page text and try the player controls. If the browser requires a gesture, expect the player to fill the tab. Press **F** in the player to enter native fullscreen. Say “Exit video full screen” and check that the page returns and the tab stays open.
3. **Close exactly one target.** With another tab open, say “Close the video”. Only the foreground, unpinned video tab should close. Repeat on the YouTube results page and expect it to stay open. With a local video playing in a supported player, say “Close the video player”. Only the player should close.
4. **Keyboard control.** Open a menu in a disposable window. Say “Press Escape” to dismiss it, then “Close the current window” or “Press Super plus Q”. Expect one normal close request. The physical Escape key still cancels Orca during a turn.
5. **Keep the goal.** In Cloud with Conversation on, say “Hey Orca, find flights from Boston” and pause briefly before “to Denver tomorrow”. After the search, say “Show me on Google Flights”. Check that both cities and the date survive. Then say “Actually, make that Seattle”. Only the destination should change. Stop before booking.

## Follow one draft through a detour

1. With Conversation on, say “Let's draft a tweet about our beta. Two short sentences, no hashtags.” Ask for the time. Say “Back to the tweet. Mention Friday and make it shorter.”
2. Open **Now** and check that Friday is in the latest draft. Ask for a readback and verify the copy stayed the same. The expiration clock should count down while the drawer is open. Say “Let's post it.” Check the exact copy, account and audience. Expect one publication review. Say “Cancel” when voice review is available or press Escape. **Keep this test unpublished.** An unrelated page must stay untouched.
3. Say “Discard the draft.” Say “Post it” with no new draft. Orca should ask for the missing content. If a post ever has an uncertain outcome, inspect the account before retrying.

## Project names and video

- Say “Open my project whale” and “Open my project B E L.” With the workstation aliases both should open the same project folder. “Open my project vel site” selects the separate site folder. Change `project_aliases` under `[jobs]` if the folder name changes.
- With a YouTube watch page open, say “Make the YouTube video full screen.” Check the video itself and the player controls. A browser can require a gesture for native fullscreen. In that case the player should fill the tab. Say “Exit video full screen” to restore the original size.

## Retest the reported issues first

1. **Speaking over Orca.** In Cloud, switch Conversation on. Ask for a story. While it speaks, say “Wait, what’s six times seven?” at normal volume without pressing a key. Listen for a quick stop and a clear answer. Repeat twice and check for false stops when you say nothing. Compare speakers and headphones if available. Press Escape to end.
2. **One command or a discussion.** Turn Conversation off. Ask for a small volume increase by push-to-talk. Expect one adjustment and a return to idle. Restore your original volume. For the optional wake follow-up, use a private room and [full wake access](../README.md#optional-hands-free-listening). Enable `[duplex].auto_followup_on_question` and restart when idle. Use your configured phrase and ask for help planning a weekend trip. Look for **Your turn** and answer. Repeat and stay quiet. Listening should end after the configured timeout, eight seconds by default. Repeat and use Escape. Restore the original settings.
3. **Browser recovery.** Turn Conversation back on. With a non-sensitive browser tab, ask Orca to read its title. Let the answer finish, then ask it to focus a terminal without a new wake word in Conversation mode. A previous page must not block the new command. The remote session may forget the page when it refreshes.
4. **Optional X draft.** If comfortable using a signed-in account, ask “Draft the words Testing Orca in the X composer. Leave it unsent.” Verify the actual text. Decline any publish request and discard the draft manually. Never confirm a public action for this test. If the editor cannot be found, note the exact response and try focusing the terminal again.

Return Conversation and runtime mode to your preferred settings afterward.

## Cloud · natural speech

Keep Conversation off and use non-sensitive prompts. Use push-to-talk except for the optional wake check. Cloud mode sends audio to Gemini for push-to-talk and full-access wake requests. The clock-only wake path stays local.

- [ ] **First words.** Hold the shortcut and immediately ask “What’s the difference between fog and mist?” Listen for a complete answer. Note the pause after release, any clipped words and whether the listening indicator clears.
- [ ] **Wake.** In a private room, enable the [wake listener](../README.md#optional-hands-free-listening). Use the phrase in **System** and ask “What time is it?” in one breath. Check the return to idle. With clock access, try asking for a five-minute timer. Expect a local explanation and no new timer in `orca-ctl timers list`. With full access, use “What’s two plus three?” and check for one answer. On both settings, watch for a second activation from playback. Turn off listening.
- [ ] **Interrupt.** Ask “Tell me a short story about a lighthouse.” Mid-sentence, hold the shortcut and ask “What’s six times seven?” The story should stop, the answer should be 42 and the story should stay stopped. Repeat with **Esc** instead of a new question. Check for a late reply.
- [ ] **Mode wording.** Say “Local mode is useful.” Check that **System** still shows Cloud. Then start a fresh story and select **Local** in **System** while the story plays. After the switch is confirmed, the old reply should stay stopped. Ask “What time is it?” to verify the next turn works.

## Local · everyday commands

Confirm **System → Local** before proceeding. These commands use built-in rules. They work without a downloaded Ollama model.

- [ ] **Controls.** Tap the hold shortcut briefly without speaking. Expect no action. Use the toggle shortcut to start, ask “What time is it?” and toggle again. Expect one answer. Check your normal keyboard shortcuts still work afterward.
- [ ] **Cancel.** Check `orca-ctl timers list`. Hold the shortcut, say “Set a timer for five minutes” and press **Esc** before releasing. Repeat, pressing **Esc** just as transcription starts. Check for a new timer or delayed confirmation. If a timer had already started before cancellation, record the timing and cancel that timer.
- [ ] **Clarify and correct.** Say “Set a timer for ten.” Orca should ask how long and create nothing. Answer “Minutes” within 20 seconds. Check that one 600-second timer appears and cancel it. Repeat the incomplete request and press **Esc** before trying “Minutes” again. This should create nothing. In one press say “Set a timer for ten… actually, five minutes.” Expect exactly one new timer near five minutes. Check `orca-ctl timers list` and use `orca-ctl timers cancel <ID>` with the test timer’s ID.
- [ ] **Follow-up.** In a terminal, note the volume. Say “Make it a little quieter.” Within 20 seconds say “A little more.” Expect two decreases. Ask “What time is it?” then “A little more.” Orca should ask what you mean and leave the volume alone. Restore the original volume.
- [ ] **Safety.** With a disposable browser tab active, ask “What happens if I say ‘close the tab’?” Expect an explanation. The tab must stay open.
- [ ] **Optional file choice.** Use two harmless indexed files with a common name, such as `lighthouse-alpha.txt` and `lighthouse-bravo.txt` in Documents. Say “Find my file lighthouse.” When Orca asks which to open, say “The second one.” Only the second listed file should open. Repeat the answer without a new search. Nothing should reopen. Search again, say “Don’t open it,” then “The second one.” Nothing should open. Remove any samples you created.

Restore your original mode when finished. If possible, repeat wake and interruption on both speakers and headphones. Then try a few requests in your own words, including pauses and corrections.

## Optional developer replay without a microphone

Use a directory containing only the downloaded wake models and ASR, with no custom classifier. Pass the actual path to the ONNX Runtime library. The replay runs a disposable profile, synthesizes clips locally and connects only to a fixture on loopback. Run each setting independently. A missed speech case is a test result to investigate.

```sh
python3 -B review/assistant_wake.py --models "$models" --ort "$ort" --faults --distractors --busy --strict
python3 -B review/assistant_wake.py --models "$models" --ort "$ort" --full-assistant --faults --distractors --busy --strict
```

The two `--busy` cases deliberately hold one typed request open across wake activity. The only expected timer is the seven-minute one from that typed task. Hardware timing, false triggers in a real room, acoustic echo and device changes still require physical testing.

## What to send back

For each failure, include the time, mode, shortcut or wake word, speakers or headphones, exact non-sensitive phrase, what Orca heard if visible, and what happened. Flag unintended actions, repeated commands, continued listening or speech after cancellation first. A rough delay and a note on what felt awkward are useful even when the action succeeded.
