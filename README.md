<p align="center">
  <img src="docs/logo.png" alt="Orca brand mark" width="92" height="92">
</p>

<h1 align="center">Orca — Talk to your Omarchy desktop</h1>

<p align="center">
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/Release-v0.6.0-7c3aed.svg" alt="Release: v0.6.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/Rust-2021-orange.svg" alt="Rust 2021"></a>
  <a href="ARCHITECTURE.md"><img src="https://img.shields.io/badge/Linux-Omarchy%20%7C%20Hyprland%20%7C%20PipeWire-0ea5e9.svg" alt="Platform"></a>
  <a href="https://orcawhisperer.github.io/orca/"><img src="https://img.shields.io/badge/Docs-Interactive%20Showcase-22c55e.svg" alt="Interactive Showcase"></a>
</p>

**Orca** is an open-source assistant for **Omarchy** on Arch Linux with Hyprland, `omarchy-shell` and PipeWire. Open **Now** to type, or hold **Super + Alt + Space** to speak. Ask for the time, find a file, prepare an unsent draft or ask which control to click. Press **Escape** to interrupt an active interaction. Check **Activity** and the affected app before repeating an interrupted action.

See the live interactive showcase at **[orcawhisperer.github.io/orca](https://orcawhisperer.github.io/orca/)**, ask setup questions or share tips in **[GitHub Discussions](https://github.com/orcawhisperer/orca/discussions)**, and report bugs in **[Issues](https://github.com/orcawhisperer/orca/issues)**.

---

**[Try Orca in this checkout](review/ASSISTANT_GUIDE.md)** · Hear a local answer, try Hybrid with Gemini, review one note, correct a memory and point to a control. This checkout is a supervised alpha based on 0.6.0. Read the [engineering review](review/ASSISTANT_IMPLEMENTATION.md) and [release criteria](review/A_PLUS_PLAN.md) before relying on it with personal accounts.

## What you need

1. **An Omarchy session.** Start with a disposable profile and invented data. The [installation instructions](#quickstart) list the dependencies.
2. **A speech recognizer for Hybrid or Local voice.** Install ONNX Runtime and Moonshine with `orca-ctl download-models --asr`, or configure Superwhisper. The automatic backend prefers the built-in recognizer when available. You can type before setting up speech.
3. **A speech player.** Install `pw-play` and `espeak-ng` for basic local speech. Install Kokoro for a more natural voice.
4. **A model for open questions.** Start in **Hybrid**. Local commands and Hear the time work without a provider key. Gemini is the default for general questions. You can also configure Anthropic, OpenAI or a compatible server. Check provider eligibility, data terms and current rates before use. For Gemini, read [Google's usage restrictions](https://aistudio.google.com/docs/terms#use-restrictions) first.

**The browser extension is optional.** You can ask questions, make drafts, set timers, manage memories and open a URL without it. For page content, buttons and forms, install the [browser bridge](extension/orca-browser-bridge/) and register its native host. That gives Orca access to supported browser pages. There is no general-purpose clicker for arbitrary desktop apps.

---

## Highlights & Capabilities

| What you want to do | Where to start | What to check |
| --- | --- | --- |
| Get a quick answer | **Now** accepts a question or a spoken request. Hybrid handles supported commands locally and can send other requests to your text model. | Check the current mode and provider before sharing anything sensitive. |
| Work with a note | Ask for a file by name. Select a result, inspect the excerpt and approve one draft. Edit, copy, undo the last AI edit or clear it. | A draft is temporary. Copying can put text in clipboard history. Keep an independent copy of work you need. |
| Remember a detail | Use “For this chat, remember…” for a short-lived note. Use **Memories** to correct, pin, remove or share one saved fact for one answer. | [Retention settings](#what-orca-keeps) separately control history, saved facts and automatic local context. |
| Navigate the desktop | Ask to point to a named control in a supported native app. Use the optional browser bridge for page controls, numbered badges and supported media. | Check the target before clicking. A click receipt can confirm activation without proving the site's final state. |
| Automate a familiar task | Configure a local routine or try one of the supported desktop commands. | Review the arguments and the outcome of each step. A partial result may need manual recovery. |
| Work on code | Follow a delegated task in **Activity**. Inspect the proposed diff and decide whether to apply it. | Jobs can continue through a mode change. Cancel the job separately. Use test repositories and review the [worker isolation settings](SECURITY.md). |

Switch modes in **System**, say “Hybrid mode,” “Local mode” or “Cloud mode,” or run `orca-ctl mode cycle`. The cycle skips modes missing required configuration. A configured server can still be offline. **Cloud** sends voice to Gemini Live. **Local** can use a loopback model for questions. [Check where data goes](#local-vs-cloud-data-boundary), including optional services, active jobs and network tools.

[Wake listening](#optional-hands-free-listening) starts off. Its default permission when first enabled covers the local time and date. Keep **Conversation** off until you have verified the microphone indicator and interruption on your device. The [architecture](ARCHITECTURE.md) describes routing, the file index, memory, the desktop UI, worker isolation and the browser bridge.

---

## Real-Hardware Benchmarks

For this alpha, see the [release evidence](review/ASSISTANT_IMPLEMENTATION.md). Its voice measurements use virtual devices. A fast cancellation acknowledgement can precede actual silence.

The figures below are historical results from a previous build on (**Apple M1 Pro, 15 GiB RAM, Omarchy Arch Linux ARM64, Hyprland + PipeWire**):

| Metric | Measured Result | Notes |
| --- | --- | --- |
| **Combined Live Stack RSS** | **`677.5 MiB`** (`~825 MiB` live budget) | `orcad` `320.0 MiB` + `quickshell` `312.9 MiB` + `superwhisper` `44.6 MiB` |
| **Optional ONNX Embeddings** | Session unloaded | `bge-small-en-v1.5` INT8 lazy-loads & auto-unloads after `300 s` idle |
| **IPC CLI & Barge-In Cancel** | **`<2 ms`** | `orca-ctl` over `$XDG_RUNTIME_DIR/orca.sock` (`SO_PEERCRED`) |
| **Local File FTS5 & Tier-0** | **`<5 ms` FTS5 / `<20 ms` Routines** | 100% local execution, `$0` API cost, zero cloud roundtrips |
| **Kokoro-82M Neural TTS (FP32)** | **`~254 ms`** (short) / **`~563 ms`** (medium) | Local ONNX Runtime (`intra_threads = 8`), ~4x faster than INT8 on M1 Pro |
| **Automated Verification Suite** | **`897` Rust + `41` Browser + `15` QML** | Live kernel `bwrap`, `pasta` loopback & transient cgroup checks, FTS5/ONNX/live-WS/entity-graph tests, `0` `clippy` / `rustdoc` / `qmllint` warnings |

---

## Quickstart

### Prerequisites

- **OS:** Arch Linux / Omarchy Linux (Hyprland + PipeWire + `omarchy-shell`)
- **Build toolchain:** Rust (`cargo`, edition 2021)
- **Runtime:** `pipewire` (`pw-record`, `pw-play`), Moonshine with ONNX Runtime or `superwhisper` for local recognition, `bubblewrap` (`bwrap`) for kernel worker & PDF sandboxing
- **Recommended optional tools:** `passt` (`/usr/bin/pasta` for worker host-loopback network isolation), `poppler` (`pdftotext` for sandboxed PDF snippet indexing), `espeak-ng` (Kokoro phonemization), `wl-clipboard`, `grim`, `brightnessctl`, `nodejs` (JS/QML test suites)

The installer uses `jq`, `sha256sum` and `flock`. Install the Arch packages `jq`, `coreutils`, `util-linux` and `espeak-ng` alongside the build and audio dependencies.

### Option 1: Automated Installer (`./install.sh`)

```bash
# Start in the root of this checkout or the extracted candidate source.
# A fresh clone of the public repository may contain different code.
test -f review/ASSISTANT_IMPLEMENTATION.md && test -f Cargo.lock

# Build release binaries, install to ~/.local/bin, sync the 3-tab Omarchy shell plugin,
# scaffold ~/.config/orca/config.toml (without overwriting existing config),
# and enable/start systemd user service `orcad.service`:
./install.sh

# Optional flags:
#   ./install.sh --with-browser-host   # Also register Native Messaging host for Brave/Chromium
#   ./install.sh --skip-build          # Install already-built target/release binaries
#   ./install.sh --no-enable           # Skip service activation and desktop refresh
```

After installation, run `orca-ctl doctor --live`, then `orca-ctl test-voice`. You should hear the time through the selected output device. These checks require no microphone input or paid request. If you have eSpeak NG, Orca can speak before the neural voice files arrive. For local recognition and a higher quality voice, install ONNX Runtime and run `orca-ctl download-models --asr --kokoro`. Restart the service with `systemctl --user restart orcad.service` when idle.

**Upgrades.** `CARGO_TARGET_DIR` controls both the build and `--skip-build` source. The installer preserves existing configuration. Review new defaults in [config.example.toml](config.example.toml), particularly recording and storage options. During an automatic update, the installer checks a running systemd service for work or timers before replacing files. Finish outstanding work and retry if deferred. Keep Orca idle throughout the swap. `--no-enable` skips service checks and activation, so choose a safe restart time yourself. Earlier releases lose countdowns on exit.

**Rollback.** Keep the previous checkout and its matching build. When idle, back up your settings and state with the daemon stopped. To revert, install from that checkout with the corresponding binaries, reload the service manager and start Orca. A failed file swap attempts to restore the old installation. Later failures in browser registration or service activation require separate repair. An older daemon may ignore new settings and stored timers.

On an active Hyprland desktop the installer checks which UI the shell loaded. If the installed version is missing, it asks the shell to reload plugins once and checks again. Run `orca-ctl doctor --live` to verify the daemon, voice glow and browser connection.

To remove Orca cleanly while preserving `~/.config/orca` and `~/.local/state/orca` (add `--purge-data` to delete user config/state as well):

```bash
./uninstall.sh
```

### Option 2: Manual Build & Install

```bash
CARGO_TARGET_DIR=target cargo build --release --workspace --bins --locked
install -Dm755 target/release/orcad ~/.local/bin/orcad
install -Dm755 target/release/orca-ctl ~/.local/bin/orca-ctl
install -Dm755 target/release/orca-browser-host ~/.local/bin/orca-browser-host

# Use versioned QML paths to refresh the running shell. Requires jq.
stage="$(mktemp -d)"
bash scripts/package-presence.sh "$stage" && {
  mkdir -p ~/.config/omarchy/plugins/orca.presence
  cp -a "$stage/." ~/.config/omarchy/plugins/orca.presence/
  omarchy-shell shell reloadPlugins
}

# Optional: register Chrome/Brave Native Messaging host
orca-ctl browser install-host

# Install & enable systemd user service
install -Dm644 systemd/orcad.service ~/.config/systemd/user/orcad.service
systemctl --user daemon-reload
systemctl --user enable --now orcad.service
```

On first setup, enable Orca in the Omarchy bar settings or run `omarchy bar put orca.presence --section right`. Check the loaded service with `omarchy-shell orca.voice status`. Run `omarchy-shell orca.voice preview` for a three-second bottom glow without opening the microphone.

### Option 3: Arch Linux / Omarchy Package (`PKGBUILD`)

The [package recipe](packaging/PKGBUILD) fetches a published tag. For this unpublished candidate, build from the checkout as above. Before producing a package, point the recipe at a matching source archive and replace `SKIP` with its verified checksum. Keep the binaries, shell plugin, host and browser extension from the same build.

---

## Configuration

For eligible Gemini development, keep the key in a file that only your account can read. Add this line **inside your existing** `[gemini]` section in `~/.config/orca/config.toml`.

```toml
api_key_file = "~/.config/orca/gemini.key"
```

Use one key on a single line with no variable name. Use permission `0600` or `0400` on a regular file and `0700` on the directory. Symlinks are refused. A `GEMINI_API_KEY` environment variable takes precedence. Restart the daemon after a key change. Leave the key off the command line and out of source control.

For environment-based configuration, use a private `~/.config/orca/env` file (`0600`). Edit it directly. Use one plain `KEY=value` per line with no `export` prefix. The service manager may log a rejected line, including the secret. Configure only the providers you plan to use.

### Choosing Your Brain Provider (`[brain]`)

By default Orca uses **Gemini** (`gemini-3.5-flash-lite`) and inherits `[gemini]` settings automatically. To switch providers, edit or add a single `[brain]` section in `~/.config/orca/config.toml`:

```toml
# Anthropic Claude 5.5 (reads ANTHROPIC_API_KEY; use a workspace-scoped API key for least privilege):
[brain]
provider = "anthropic"
model = "claude-haiku-5-5"          # fast voice default; also "claude-sonnet-5-5" (between_tools thinking replay) / "claude-opus-5-5" (adaptive low effort)
# anthropic_workspace_id = ""       # optional (or ANTHROPIC_WORKSPACE_ID); not needed for workspace-scoped keys

# OpenAI (reads OPENAI_API_KEY; stateless Responses API with store = false + built-in web search):
# [brain]
# provider = "openai"
# model = "gpt-6-luna"              # or "gpt-6.1-terra" / "gpt-6.2-sol" / "gpt-6.2-astra"

# Any OpenAI-compatible server (Ollama, LM Studio, OpenRouter, etc.):
# [brain]
# provider = "openai_compatible"
# model = "ollama/qwen3:8b"
# base_url = "http://127.0.0.1:11434/v1"
# api_key = "ollama"
```

Switch models in **System** or with `orca-ctl brain set <provider> <model>`. Use `orca-ctl brain status` to inspect the selection. `orca-ctl doctor` checks configuration and permissions. A configured key alone does not verify a provider request.

### Presence & Audio Preferences

Two quick ergonomics knobs in `~/.config/orca/config.toml` (see [`config.example.toml`](config.example.toml) for all options):

```toml
[ui]
glow_mode = "pill"                  # "pill" (default) | "edge" (screen-edge glow) | "off"

[audio]
chime_volume = 0.65                 # Start/stop cue gain (0.0..=1.0; <= 0.001 mutes chimes)
```

Switch presence glow modes live anytime from the Drawer's **System** tab (`Pill | Edge | Off`) or via `orca-ctl glow set <pill|edge|off>` / `orca-ctl glow cycle`.

In the Orca drawer, open **System → Check setup**. This compares the running and installed builds, checks the audio routes and speech tools, and reports missing shortcuts, stale shell files and disconnected browser controls. In Local mode it also checks the loopback model catalog without running inference. Problems appear first, with a suggested fix.

Choose **Hear the time** when idle to test local speech without an API key. Orca plays one answer, leaves the microphone alone and keeps your current topic. Press Escape to interrupt.

Use the CLI for the same checks and the index and usage cards.

```bash
orca-ctl doctor
orca-ctl doctor --live
orca-ctl test-voice
orca-ctl status
orca-ctl ask --no-tts "what time is it"
orca-ctl files stats --card
orca-ctl usage --card
```

### Try a short conversation

In Hybrid or Local mode, hold the talk key and ask “Could you tell me the time?” Release the key to hear the answer. Try “Set a five-minute timer” and “Cancel the timer”. These commands work without a model key. Press Escape to interrupt a request, including while Orca is transcribing it.

By default, press again for each reply. To go hands-free, turn **Conversation** on in the drawer or run `orca-ctl duplex on` and start a voice turn. **Speak to interrupt** means the interruption microphone is active. If the pill says **Speaking · Mic on**, use Escape or a new press to interrupt. Run `orca-ctl duplex off` to end continuous listening. Wake-word detection has a separate switch.

To allow a short listening window after questions with Conversation off, explicitly set `auto_followup_on_question = true` in `[duplex]` and restart Orca. Existing installations may already have this enabled. Look for **Your turn**. Escape closes the window. Cloud push-to-talk stays single-turn when Conversation is off. Typed `orca-ctl ask` responses can play aloud without starting a microphone.

With files indexed, try “Find my resume”. If several files match, say “Open the second one” within 20 seconds. Orca checks the selection against the same list, opens at most one file and clears the selection. If the list expires, search again.

### Try a follow-up

With Hybrid push-to-talk, ask “Which color is more common in a bag with nine blue beads and four green ones? Just the color.” Ask for the time, then “Why?” and “In Spanish.” The clock check leaves the conversation in place. A short language switch refers to the most recent eligible answer. Results based on private data or untrusted tools may be omitted. Use `orca-ctl new-topic` for a clean start.

For two whole numbers, try “What is seven times six?”, “Plus eight” and “Show your work.” These examples run on the device in Hybrid, Local and typed chat. The calculator keeps one result for up to a minute, including exact fractions. A clock check preserves it. Escape, a missed recording, another topic or a mode switch clears it. Word problems and unsupported expressions can go to the configured model. Voice in Cloud mode goes to Live first.

The Local preset for `ollama/qwen3:8b` asks for a faster response on ordinary chat. Quantitative dialogue and tool requests can still take considerably longer. To use the server’s default reasoning settings for all questions, set `local_fast_answers = false` under `[runtime]`.

### Stay with one task

After “Set a timer for ten”, answer “Minutes” or give a different duration such as “A minute and a half”. This local clarification works once, for 20 seconds. Escape, a new topic or another request ends the offer.

In Cloud, try “Draft a two-line announcement. No hashtags.” Then ask for the time and say “Back to the announcement. Make it shorter.” The daemon keeps up to eight short user requests and one eligible quoted draft across foreground connections. Idle expiry uses the shorter of the thread and history timeouts (normally two minutes). The handoff skips private sessions, approvals, tool results, and interrupted replies. “Forget this conversation” clears the working context. Previously recorded Activity entries follow the ledger retention settings.

For a Cloud X draft, open **Now** to see the latest eligible text and time left. **Copy** puts the exact text on your clipboard. Desktop clipboard history may retain it. Opening the drawer or running `orca-ctl thread` reads the temporary draft on demand without extending the deadline. **New Topic** clears the temporary conversation. Privacy mode disables this handoff.

The bottom card shows the active operation. Click its **Esc** control or press Escape to stop. For browser tasks, a trusted click, key or scroll on the controlled page interrupts subsequent page actions. Reload the unpacked **Orca Browser Bridge** in the browser's Extensions page after updating its files.

For an original plain-text X post, check the account, audience and full draft in **Publish on X?**. A draft alone is never permission to publish. A changed composer invalidates the review. If a click has already gone out and the result is uncertain, check the profile before retrying. Duplicate protection is in memory for ten minutes and ends on daemon restart.

**Optional voice review.** Set `voice_post_review = true` in `[browser]` and restart the daemon. It uses local Silero and Moonshine models. The default Moonshine location is `[asr].models_dir` (see `orca-ctl download-models --asr`). A separate copy in its `reviews/` subdirectory takes precedence for review and leaves automatic ASR selection alone. During an active Cloud conversation, a verified account, editor and known audience allow a short spoken reply. When prompted, say **“Yes, publish”** or **“Cancel”** after the chime. A bare “yes” leaves the button available. There is no speaker identification. Keep voice review disabled in shared rooms. Keyboard or pointer review remains available when recognition fails.

### Try the Gemini options independently

- **Helium** is a selectable brain for structured planning, including browser actions. The default remains Flash-Lite. The voice model has its own setting.
- **Decision 2** can be compared with Decision 1 on [synthetic cases](review/GEMINI.md). Recalibrate before changing `[decisions].model`, which also affects desktop and browser checks.
- **Duplex 1** is an experimental audio-only chat. To opt in, set `duplex_preview = true` in `[runtime]` and restart the daemon. Leave `live_model` unchanged. In Cloud with Conversation on, manually hold the talk key and release to start. Wake and single-turn requests keep the usual provider. The preview uses a continuous microphone until Escape, exit, idle (at most 45 seconds), or three minutes total. It includes no tools, video or saved conversation history. Ordinary silence incurs [session charges](https://aistudio.google.com/docs/models/gemini-live-duplex-1#pricing) on the paid tier. Use headphones or echo cancellation. Notify others nearby before starting. Start a new preview after a maintenance disconnect.

### Opening projects by voice

Say “Open my project Orion” or “Open project O R I O N”. Orca opens a matching folder in the file manager. It looks only at immediate subdirectories of `jobs.allowed_workdirs` and leaves ambiguous matches alone. Add alternate pronunciations to the existing `[jobs]` section if speech recognition consistently mishears a name.

```toml
project_aliases = { "oh ryan" = "orion", "ore ion" = "orion" }
```

These aliases apply to project opening. They do not change dictation or select directories for coding jobs. Cloud Live includes up to 24 configured names and aliases as pronunciation hints when ledger privacy mode is off.

### Checking the voice and browser controls

| Say | Expected result |
| --- | --- |
| “Make the YouTube video full screen” | The player covers the page, including related thumbnails. Native fullscreen depends on browser gesture support. |
| “Exit video full screen” | Restore the normal page layout and keep the tab open. |
| “Close the video” | Close an identified foreground native player or the verified foreground video tab. A pinned tab stays open. |
| “Close the current window” or “Press Super plus Q” | Ask the focused app to close normally. A save dialog can still require a decision. |
| “Press Escape” | Send one Escape to the focused application. Pressing the physical Escape key during an Orca turn still cancels Orca. |

The [browser bridge](extension/orca-browser-bridge/README.md) must report both `youtube_player_fullscreen` and `focused_video_close`. Use a fresh page after upgrading from an older player expansion. See also the [native UI catalog and chart plan](review/A2UI.md).

The [local test guide](review/LOCAL_TEST.md) covers microphone interruption, copying a draft across a detour, cancellation and video fullscreen. To check the real DOM behavior offline, run `node scripts/check-browser-dom.mjs` with Chromium installed. The script uses a temporary profile, local HTML and simulated URLs. It never visits X or YouTube.

### Local `$0` Voice Routines (`~/.config/orca/routines.toml`)

Save local routines in `~/.config/orca/routines.toml` and set permissions with `chmod 600 ~/.config/orca/routines.toml`. Built-in commands such as Stop and mode changes take priority. Give each routine a unique trigger. If two routines share a phrase, Orca waits for a more specific request. Use `orca-ctl routines list` to inspect them or `orca-ctl routines run focus_mode` to choose one by name.

```toml
[[routines]]
name = "focus_mode"
triggers = ["focus mode", "deep work"]
reply = "Focus mode ready."

[[routines.steps]]
tool = "dnd_toggle"
args = { state = "on" }

[[routines.steps]]
tool = "brightness_adjust"
args = { value = "70%" }
```

Orca validates all steps first, then runs them in order. A failure stops later steps. Stop or a mode change cancels the remaining work, including for a routine started from the CLI. Completed changes stay in place. Check **Recent** before retrying. A custom reply runs only after all steps succeed. App launch commands confirm the launch request, so avoid replies that promise an app is ready.

Each routine can have up to six steps selected from the 17 entries in `ROUTINE_ALLOWED_TOOLS`. Orca rejects invalid files and symlinks. Routines cannot run shell commands, send requests to a model, use the clipboard, control a browser, edit memories or start remote jobs.

**Upgrading routines** · Remove `mic_mute_toggle` from old routines. Microphone changes need a direct request. For Do Not Disturb and Night Light, set `state` to `"on"` or `"off"` if repeated requests should leave the setting in place. Existing steps with `args = {}` still toggle.


---

## Hyprland Keybindings

Append [`hypr/bindings.snippet.lua`](hypr/bindings.snippet.lua) to `~/.config/hypr/bindings.lua` (`install.sh` never modifies your `bindings.lua` automatically) and validate:

```bash
hyprctl reload && hyprctl configerrors
```

Conflict-free voice controls configured by `hypr/bindings.snippet.lua`:

- **Hold `Super + Alt + Space`** — Push-to-Talk (hold to talk, release to send; starts capture at `t = 0 ms`, leaves `Super` + window shortcuts, `Ctrl + Space`, and Superwhisper bindings untouched; accidental taps `< 120 ms` [`audio.min_ptt_duration_ms`] are silently discarded).
- **Press `Super + Shift + Alt + Space`** to interrupt playback and start listening. Press again to stop and send.
- **Press `Escape`** — Dynamic `orca_active` submap cancel (bound **only** while Orca is actively listening or speaking via `hyprland_escape_submap = "orca_active"`). Aborts recording without transcribing or cancels speech/LLM turns immediately; when Orca is idle, `Escape` is 100% untouched in Vim and apps.
- **Press `Super + Shift + Alt + O`** — Toggle the configured local [wake listener](#optional-hands-free-listening).

---

## CLI Reference (`orca-ctl`)

```bash
# Core voice, presence, diagnostics & audio
orca-ctl doctor [--live] [--json]
orca-ctl test-voice
orca-ctl thread [--json]
orca-ctl status
orca-ctl ask [--no-tts] "<utterance>"
orca-ctl ptt-start | ptt-stop | ptt-toggle
orca-ctl wake on | off | toggle
orca-ctl duplex status | on | off | toggle [--json]
orca-ctl mode status | set <local|hybrid|cloud> | cycle
orca-ctl brain status | list | set <provider> <model>
orca-ctl glow status | set <pill|edge|off> | cycle
orca-ctl cancel
orca-ctl new-topic
orca-ctl audio aec-status [--print-config] [--json]
orca-ctl audio aec-enable | aec-disable | download-vad [--json]

# Local file discovery & index health
orca-ctl files find "<query>" [--kind document|video|audio|image|archive|folder] [--folder Documents] [--content] [--card]
orca-ctl files open [--reveal] <path>
orca-ctl files preview <path> [--card]
orca-ctl files stats [--card]
orca-ctl files reindex

# Personal memory, hybrid episodic recall, OS entity graph, routines & timers
orca-ctl memory list [--query <text>]
printf '%s\n' 'Which device do I use at work?' | orca-ctl memory search
# The search stays local. View possible matches before using a fact in one answer.
orca-ctl memory add [--category <cat>] [--pin] "<fact or preference>"
orca-ctl memory forget <id-or-query>
orca-ctl memory recall [--no-turns] [-n <limit>] "<query>"
orca-ctl memory graph [--query <text>] [-n <limit>]
orca-ctl routines list | run <name>
orca-ctl timers list | cancel [target]

# Models, usage metrics & training ledger
orca-ctl download-models --list | --asr | --embed | --kokoro | --wake | --piper
orca-ctl stats
orca-ctl usage [--days 1|7|30|all] [--card] [--json]
orca-ctl tail -n 10
orca-ctl mark-bad <turn-id> "wrong tool selected"
orca-ctl purge --older-than 30 | --all
orca-ctl export-dataset --out training.jsonl [--format training|raw] [--since-days 30] [--only-with-decisions] [--exclude-errors]

# Native MV3 browser bridge & multi-harness delegation
orca-ctl browser install-host | status | tabs | snapshot
orca-ctl browser run "Find the latest release tag"
orca-ctl browser badges show | hide | click 3
orca-ctl jobs
orca-ctl job-run --mode plan --effort low --workdir ~/Work/demo-app "Count the .rs files under src/"
orca-ctl job-show | job-cancel | job-open | job-apply | job-discard [job-id]
orca-ctl job-followup [job-id] "Also summarize the largest module"
orca-ctl ui-action <surface-id> <action-id> <nonce>
orca-ctl notify-crash <pid> <comm> <exe> <signal>
```

---

## Security & Privacy Summary

For the complete threat model, security invariants, and vulnerability disclosure policy, see **[SECURITY.md](SECURITY.md)**.

### Local vs. Cloud Data Boundary

- **On-device processing** includes PipeWire capture, Superwhisper offline ASR, Silero VAD / openWakeWord inference, Kokoro-82M / Piper neural TTS, Local `$0` Routines, Tier-0 exact commands, SQLite WAL telemetry & file index (`ledger.db`, `file_index.db`), `bwrap` `pdftotext` extraction, temporal OS entity graph, personal memory storage, and optional `bge-small-en-v1.5` INT8 ONNX embeddings.
- **Cloud voice** sends push-to-talk, Conversation and full-access wake audio to Gemini Live, including commands that could run locally in another mode. Connection setup can begin while you speak. The background connection sends the system prompt and tool declarations. Orca attaches live desktop context and audio when the session starts. If you enable `[duplex].auto_followup_on_question`, a full-access wake request can open a brief reply window after a question or a request for help planning something. The default window lasts eight seconds. Press Escape to close it.
- **Hybrid** sends the following information to your configured model when no local command or routine matches.
  1. Your spoken/typed transcript and bounded active discourse thread window (`max_history_turns`, auto-expired after `thread_idle_secs = 120`).
  2. Requested tool outputs. For desktop tasks, the app and workspace context is opt-in via `send_open_apps`. Window titles have a separate `send_window_title` switch. A delegation request can include recent job context.
- **Local** uses a loopback inference endpoint. Check how that server is configured. Switching modes blocks new delegated runs. A previously started job may still use the network. Stop it in Activity or say “Stop the background job” if only one is active.
- **Crash triage** is opt-in with `[events].crash_triage_enabled = true`. Enabling Decisions as well can send sanitized crash details to Gemini.

### What Orca keeps

A fresh install keeps turn receipts for 30 days, including route, outcome, tool names, usage and latency. The live pill can show your current question and answer. Set `[ledger].save_turn_text = true` to keep ordinary requests, replies and tool details in local history and search. `privacy_mode = true` overrides this preference, limits the details shown and disables screen inspection and automatic memory context. Changing those settings leaves existing records subject to their retention period. `orca-ctl purge` removes eligible turns and settled job records. It keeps saved facts, active jobs and work awaiting review. With retained text, type “Search my chat history for Copper” and choose **View result** in **Now**. See [chat search and reminders](review/ASSISTANT_GUIDE.md#look-up-an-earlier-conversation) for the limits.

**One temporary note.** Type “For this chat, remember that my pickup label is JuniperSC.” Read or forget it from **Now**. The buttons fill the request box for review. In Hybrid or Local, you can also say “Read my chat note” or “Forget my chat note.” This is an explicit local lookup. The note is excluded from automatic context. It expires after at most two minutes, even if read. A new topic, restart or mode change clears it. Choose Hybrid or Local before dictating private material. Live transmits audio before it can classify the request.

**Saved memories are separate.** Ask “Remember that I prefer short answers”, then review or correct the saved fact in **Now**. Saved facts can inform a local model. Sharing a fact for a remote answer requires reviewing the selected text and question. A new topic clears temporary conversation context. It does not delete saved facts. Timers, jobs, the file index and files you create have their own storage.

**Automatic context in Local.** Under `[runtime]`, `local_memory = "pinned"` allows pinned facts to accompany ordinary questions sent to your local model even when the subject differs. Choose `"off"` for explicit requests only. Choose `"relevant"` to add matching unpinned facts and, when enabled, project information. Hybrid, Cloud and privacy mode disable automatic saved memory. Check the effective setting in `orca-ctl status`. Make sure you trust the local model server with that data. Credential labels can be detected in some memory commands. Never rely on this filter to protect secrets in ordinary speech or free text.

**Temporary drafts.** Use **Open draft** to check names, quantities and deadlines. After a successful model edit, **Undo AI edit** can restore the previous draft while it is still available. A manual edit, a new source or expiry can remove that option. Copying may leave a separate copy in your clipboard history. See the [walkthrough](review/ASSISTANT_GUIDE.md#draft-from-a-note).

### Gemini use and data handling

Check [Google's current terms](https://aistudio.google.com/docs/terms) before connecting a desktop. Google restricts this API to eligible adult developers for professional or business use. Regional restrictions apply. Check both the intended audience and the project billing status. Unpaid data can be used for product improvement and reviewed by people. Paid service terms limit that use, with some logging for abuse prevention. Do not assume that using an API key establishes billing or permits consumer distribution.

### Core Defense-in-Depth Controls

- **Zero `sh -c`, zero `sudo`:** All OS/desktop/file/agent invocations use explicit `Command::new` argv arrays, `zbus` D-Bus, or Unix sockets (`NoNewPrivileges=true`).
- **Kernel `bwrap`, `/usr/bin/pasta` loopback & transient cgroup isolation (workers & PDFs):** Delegated coding harnesses run inside unique transient `systemd-run --user --scope` cgroups (`ManagedOOMSwap=kill`, `ManagedOOMMemoryPressure=kill`, `OOMPolicy=kill`) so `systemd-oomd` reaps runaway workers without touching `orcad.service`, wrapped in `/usr/bin/pasta` (`[jobs].isolate_worker_loopback = true`, blocking host `127.0.0.1` loopback services while keeping outbound internet working; falls back with a warning if `pasta` is absent), inside `bwrap` with `--ro-bind / /`, private `--tmpfs /tmp`, `--unshare-pid`, masked `$XDG_RUNTIME_DIR`, `~/.config/orca`, `~/.local/state/orca`, `~/.local/bin`, sensitive credential/browser directories, read-only `~/.gemini/antigravity-cli/settings.json`, and unconditional env scrubbing (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, and `OPENAI_API_KEY` are scrubbed by default across harnesses unless explicitly opted in under `[jobs]`). PDF text extraction runs strictly inside `bwrap` (`--unshare-net --unshare-pid`, `512 MiB` `RLIMIT_AS`, `2 s` timeout).
- **Strict `RiskClass`, `LlmTurnPolicy` taint isolation & ordinal `file_open` pinning:** Destructive/explicit-only tools are never exposed to any LLM. Reading untrusted content (`read_clipboard`, `browser_*`, `screen_inspect`, `web_search`, `system_inspect`, `get_job_details`, `file_find` snippets, `file_preview`) taints the turn, blocking memory/routine mutations and exfiltration. Metadata-only `file_find` allows at-most-once deterministic Rust ordinal pinning (`"play the first one"`) paired with a no-hallucination failed-open guard.
- **Symlink, SQLite & IPC hardening:** `O_NOFOLLOW | O_NONBLOCK` + full-ancestor symlink validation across routines, file indexing/preview, ONNX loaders, and dataset exports; `0700`/`0600` permissions + `PRAGMA secure_delete = ON`; `SO_PEERCRED` UID verification on both `orca.sock` and `browser.sock`; single-use 128-bit cryptographic nonces on interactive A2UI surfaces.

---

## Local ONNX Models (Optional for Embeddings, Wake Word & Neural TTS)

`orcad` starts cleanly and runs push-to-talk + Tier-0 + local FTS5 file search + your configured brain even before ONNX models are downloaded. Place models in `~/.local/share/orca/models/` or install via `orca-ctl download-models`. ONNX Runtime (`libonnxruntime.so`) is auto-discovered in priority order: `ORT_DYLIB_PATH` / explicit `ort_dylib_path` -> `/usr/lib/libonnxruntime.so` -> `~/.local/share/orca/lib/libonnxruntime.so` -> `/opt/superwhisper/lib/libonnxruntime.so`.

- **Local Speech-to-Text (opt-in):** `orca-ctl download-models --asr` downloads `encoder_model_quantized.onnx`, `decoder_model_merged_quantized.onnx`, and `tokenizer.json` (Moonshine Base INT8 ONNX, ~64 MiB) into `~/.local/share/orca/models/asr/` for fast resident local STT with automatic `idle_unload_secs = 300` unloading and `superwhisper` fallback.
- **Semantic Embeddings (opt-in):** `orca-ctl download-models --embed` downloads `bge-small-en-v1.5-int8.onnx` + `bge-small-en-v1.5-vocab.txt` for hybrid FTS5 + dense cosine Reciprocal Rank Fusion over indexed files and memories. Auto-unloads after `idle_unload_secs = 300`.
- **Wake word** is off by default. See [Optional hands-free listening](#optional-hands-free-listening) before enabling it.
- **Kokoro-82M TTS:** `kokoro-v1.0.onnx` (FP32 recommended; auto-falls back to `kokoro-v1.0.int8.onnx`) + `voices-v1.0.bin`. Install `espeak-ng` for best phonemization.
- **Piper Fallback TTS:** Install `piper` and place `en_US-lessac-medium.onnx` (+ `.json`) in `~/.local/share/orca/models/`.

Session unloading releases the engine. The allocator and runtime can retain memory. To check installed model files against the pinned sizes and SHA-256 digests, use `orca-ctl download-models --verify`. Add model flags to require specific groups. Custom models can appear as unverified. The downloader preserves existing files on failure.

### Optional hands-free listening

Start with push-to-talk. Wake words can be triggered by nearby people or playback. Anyone within earshot can say the phrase. Keep wake off in shared spaces and for sensitive work.

1. Check the [upstream pretrained model license](https://github.com/dscripka/openWakeWord#license) before using the downloadable “Hey Jarvis” classifier. The pretrained models are licensed under CC BY-NC-SA 4.0. Run `orca-ctl download-models --wake --asr` and then `orca-ctl download-models --verify --wake --asr`. This installs the classifier, its supporting models and Moonshine. It leaves the microphone setting unchanged.
2. Edit the existing `[wake]` section in `~/.config/orca/config.toml`. Choose `wake_model = "hey_jarvis_v0.1.onnx"` and `threshold = 0.50` as a starting point. Keep `enabled = false` to opt in each session. The default name `hey_orca.onnx` refers to a custom classifier you must supply. There is no automatic switch to a different wake phrase.
3. When idle, run `systemctl --user restart orcad`, check `orca-ctl status`, then run `orca-ctl wake on`. Try “Hey Jarvis, what time is it?” and check the answer. Use `orca-ctl wake off` to stop listening. Escape cancels the current request.

**Choose what the wake phrase can do.** This also applies when upgrading an existing installation.

| Setting under `[wake]` | After you turn on listening |
| --- | --- |
| `full_assistant = false` (default) | Moonshine handles time and date questions locally in every mode. Other requests get a reminder to use the talk key or type. This path skips the external recognizer, model provider, screen context, routines, saved facts and actions. |
| `full_assistant = true` | A wake command has the assistant capabilities of the current mode. Hybrid can send text and tool results to the configured provider. Cloud can send recorded audio, including part of the phrase, to Gemini Live. Anyone or anything that triggers the mic could initiate actions. |

For full hands-free use in a private room, set `full_assistant = true`, restart `orcad` while idle, verify the access label in **System** and turn on listening. Try a five-minute timer, check it with `orca-ctl timers list` and cancel it. Set the flag back to `false` and restart to return to clock access. Turning the listener off immediately stops waiting for new requests. Use Escape to stop a request already in progress. Changing runtime mode or toggling listening cannot grant full access.

Wake detection pauses during an active request. To interrupt, use Escape or the talk key, or speak when the Conversation indicator invites it. A bare wake can still collect one question. The optional automatic follow-up setting applies to full access.

The downloadable classifier checks the phrase using local Moonshine. It uses up to 1.6 seconds of preceding audio and a short continuation to recheck ambiguous names or earlier speech. The extra context for this check stays in memory. Custom classifiers rely on their own detection and voice activity checks. Similar names, nearby people, TV audio and recordings can still trigger a chime, a listening indicator or a reply. A wake phrase cannot prove who is speaking.

---

## Documentation & Community

- **[Architecture Deep-Dive](ARCHITECTURE.md)** — Cognitive Cascade, Plug-in Multi-Provider Brain (`src/brain/`), split decision traits, A2UI v1.1 protocol, presence glow & warm chimes, 3-tab `omarchy-shell` Drawer, Local File Index, Hybrid Memory & Entity Graph, Optional Local ONNX Embeddings, PipeWire audio pipeline, and MV3 browser bridge.
- **[Security Policy](SECURITY.md)** — Threat model, defense-in-depth controls, and responsible vulnerability disclosure.
- **[Contributing Guide](CONTRIBUTING.md)** — Developer setup, test suites, security invariants, and PR workflow.
- **[Changelog](CHANGELOG.md)** — Release history and milestone highlights.
- **[Interactive Showcase Site](https://orcawhisperer.github.io/orca/)** — Live voice demo, Omarchy theme preview for the 3-tab drawer and approval panel, privacy breakdown, install steps, and FAQ.
- **[GitHub Discussions](https://github.com/orcawhisperer/orca/discussions)** — Setup questions, routines, and community tips.
- **[Issue Tracker](https://github.com/orcawhisperer/orca/issues)** — Bug reports and `x86_64` / hardware feedback.
- **[License](LICENSE)** — Licensed under the [Apache License, Version 2.0](LICENSE).
