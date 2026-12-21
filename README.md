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

**Orca** is an open-source voice assistant for **Omarchy** (Arch Linux + Hyprland + `omarchy-shell` + PipeWire). Hold `Super + Alt + Space`, say what you want, and it moves windows, opens files, works in your browser, or hands coding jobs to Claude Code, Codex, or `agy`. Built-in commands, routines, file search, speech-to-text, and Orca's voice (Kokoro) all run on your machine.

See the live interactive showcase at **[orcawhisperer.github.io/orca](https://orcawhisperer.github.io/orca/)**, ask setup questions or share tips in **[GitHub Discussions](https://github.com/orcawhisperer/orca/discussions)**, and report bugs in **[Issues](https://github.com/orcawhisperer/orca/issues)**.

---

## What you need

1. **Omarchy Linux** — Arch Linux with Hyprland, PipeWire, and `omarchy-shell`. Built and used daily on Apple Silicon (Asahi Linux); also builds and passes tests on `x86_64`.
2. **Local Speech-to-Text (built-in or Superwhisper)** — Choose either Orca's built-in warm resident **Moonshine Base INT8 ONNX** STT (`orca-ctl download-models --asr`, ~76 MB, `0 MiB` idle RAM, zero external STT daemon required) or **Superwhisper for Linux** from Omarchy's package repository (free tier includes unlimited offline transcription; `[asr].backend = "auto"` prefers local Moonshine ONNX when installed and falls back automatically to `superwhisper`).
3. **Your choice of brain API key** (or a local OpenAI-compatible server):
   - **Gemini (default):** `GEMINI_API_KEY` (`gemini-3.5-flash-lite` — fast and **~$0.06/day** in real use: a week of 337 daily requests cost $0.39). Use a paid key with billing enabled so your requests aren't used to train Google's models. Also powers Orca's optional 230 ms Tier-0.5 turn gate (`gemini-decision-1`).
   - **Anthropic Claude 5.5:** `ANTHROPIC_API_KEY` (`claude-haiku-5-5` fast voice default, `claude-sonnet-5-5` with live-verified `between_tools` thinking replay, and `claude-opus-5-5` adaptive low effort — all with ephemeral prompt caching and built-in web search; use a **workspace-scoped** Anthropic API key for least privilege — never an org-level key — or set optional `ANTHROPIC_WORKSPACE_ID` / `anthropic_workspace_id` explicitly if required).
   - **OpenAI or OpenAI-compatible:** `OPENAI_API_KEY` (`gpt-6-luna` via the stateless Responses API with `store: false`, automatic prompt caching, and built-in web search), or any `openai_compatible` endpoint (such as Ollama, LM Studio, or OpenRouter).

   Because wake word, speech-to-text, Kokoro TTS, embeddings, routines, and built-in commands all run locally, cloud usage stays tiny. Check your own spend anytime with `orca-ctl usage`.

---

## Highlights & Capabilities

- **`Local | Hybrid | Cloud` Live Runtime Modes & Native `gemini-4-live` Voice (`[runtime]`, `src/live/`):**
  - Say “local mode”, “hybrid mode” or “cloud mode”, use the **System** tab, or run `orca-ctl mode cycle`. Cycling skips modes missing required configuration. A configured local server may still be offline.
  - **Local** uses a loopback model and blocks new background agent runs. **Hybrid** handles commands locally first and sends remaining requests to your configured model. **Cloud** streams voice to Gemini Live. Switching modes interrupts the active request. Already running background jobs continue until they finish or you cancel them.
- **Warm Resident Local Moonshine ONNX STT (`src/asr/`):**
  - Built-in quantized **Moonshine Base INT8 ONNX** speech-to-text (`orca-ctl download-models --asr`, ~76 MB, pure-Rust HuggingFace tokenizer, merged KV-cache greedy decoding) keeps voice capture warm during active sessions and auto-unloads back to **`0 MiB` RAM** after `idle_unload_secs = 300`, with automatic fallback to the `superwhisper` CLI (`[asr].backend = "auto"`).
- **Cognitive Cascade (`<20 ms` Local First -> Cloud -> Sandboxed Agents):**
  1. **Local `$0` Voice Routines (`~/.config/orca/routines.toml`, `<20 ms`):** User-defined multi-step voice macros (up to 6 steps from 18 strictly allowlisted safe local tools, hot-reloaded on mtime, zero `sh -c`, zero cloud calls).
  2. **Tier-0 Fixed Command Router (`<2 ms`, `$0`):** Deterministic parser for instant desktop, display brightness, fullscreen/floating/tiling window modes, monitor swap, audio output, weather, screen recording, browser tab actions, usage metrics, personal memory listing, routine listing, countdown timers, local file index status, and explicit-only lock/suspend.
  3. **Tier-0.5 Fast Reflex & Safety Gate (`gemini-decision-1`, optional):** When `GEMINI_API_KEY` is configured, a calibrated ~230 ms zero-output-token classifier handles natural phrasing reflex routing, discourse thread refinement, execution edit-veto, and scrubbed crash triage. When no Gemini key is set, Orca skips this tier cleanly and falls back to strict-JSON browser step selection on your configured brain.
  4. **Multi-Provider Brain (Gemini, Claude, OpenAI, or OpenAI-Compatible) + 56 Typed Tools (`59` Total Tools):** Strictly typed, zero-`sudo`, zero-`sh -c` allowlist across desktop, multi-monitor Hyprland (`window_arrange` with `move_to_monitor`/`move_app`), PipeWire, Bluetooth, Omarchy utilities, read-only system/git inspection, local file discovery/preview/open/index-status (`file_find`, `file_open`, `file_preview`, `file_index_status`), hybrid memory & entity recall (`memory_recall`), live screen vision (`grim`), built-in web search, clipboard, native browser automation, async delegation, usage analytics, timers, and routines. Destructive/explicit-only tools (`window_close_active`, `system_lock`, `system_suspend`) are excluded from the LLM completely.
  5. **Async Multi-Harness Delegation (`agy`, `claude`, `codex`) in `bwrap` + `passt` + Transient Cgroups + Git Worktrees:** Quota-aware `harness: "auto"` routing, kernel-enforced `bubblewrap` worker sandboxing wrapped in `/usr/bin/pasta` (`passt`) host-loopback network isolation and transient `systemd-run --user --scope` OOM-isolated cgroups (`ManagedOOMSwap=kill`, `ManagedOOMMemoryPressure=kill`, `OOMPolicy=kill`), unconditional secret/env scrubbing (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, and `OPENAI_API_KEY` are scrubbed by default unless explicitly opted in under `[jobs]`), read-only `plan` mode, isolated `execute` git worktrees (`~/.local/state/orca/worktrees/<job-id>`), 1-click Apply/Discard diff review, and `"Open in Terminal"` handoff.
- **Allowlist-First Local File Index (`src/files/`) & Safe Native Open:**
  - Indexes high-signal user artifacts (PDFs, office/text docs, media, archives, repo landmarks) across configurable `[files].roots` (`~/Documents`, `~/Downloads`, `~/Desktop`, `~/Videos`, `~/Music`, `~/Pictures`, `~/Work`) into an owner-only `0600` SQLite WAL + FTS5 (`unicode61`, `PRAGMA secure_delete = ON`) database (`~/.local/state/orca/file_index.db`).
  - Automatically stops at SDK/repo boundaries (`node_modules`, `target`, `.git`, `google-cloud-sdk`), honors `.orcaignore` / `CACHEDIR.TAG`, skips hidden dotfiles, symlinks (`O_NOFOLLOW | O_NONBLOCK`), and FUSE/network mounts, extracts PDF text strictly inside `bwrap` `pdftotext` (`--unshare-net --unshare-pid`, `512 MiB` `RLIMIT_AS`, `2 s` timeout), and stays live via scoped `inotify` directory watches.
  - Supports deterministic Rust ordinal `file_open` pinning (e.g., `"play the first one"`) on metadata-only results with at-most-once consumption, rejects executables/scripts/`.desktop`/`+x`/ELF/`#!` files from opening, and guards against hallucinated `"Opening..."` replies when a policy check denies opening.
- **Hybrid Memory, Temporal OS Entity Graph & Optional Local ONNX Embeddings (`src/ledger/`, `src/embed.rs`):**
  - Combines saved personal memories (`memories_fts`), episodic past-turn recall (`turns_fts`, skipping `[REDACTED]` and ephemeral `t0_fixed` turns), and a deterministic temporal OS project entity graph (`entities`/`edges` with `valid_from`/`valid_to` superseding) via `memory_recall` and query-conditioned `<user_memory>` prompt budgeting.
  - Optional quantized **`bge-small-en-v1.5` INT8 ONNX** semantic embeddings (`orca-ctl download-models --embed`) using a zero-dependency pure-Rust BERT WordPiece tokenizer, IEEE-754 `f16` SQLite BLOB storage, and Reciprocal Rank Fusion (RRF). Consumes **`0 MiB` RAM when idle** (lazy-loads on first query/index pass and auto-unloads after `idle_unload_secs = 300`), falling back seamlessly to pure FTS5 when absent.
- **Clean 3-Tab `omarchy-shell` Drawer & A2UI v1.1 Surface Engine (`shell-plugin/orca.presence/`):**
  - Strictly declarative **13-component catalog** (`card`, `column`, `row`, `text`, `badge`, `key_value`, `code_block`, `divider`, `button`, `progress_bar`, `metric_tile`, `list_row`, `copy_button`) — `"Data, Not Code"`, plain-text rendering only, authenticated with single-use 128-bit cryptographic nonces over `SO_PEERCRED`-verified `orca.sock`.
  - Clean 3-tab Drawer organized into **`Now`** (`1` — live voice state, interactive `FileResults`/`FileIndexStatus`/`MemoryList`/`UsageMetrics`/Timer cards, active thread & job glance chips), **`Activity`** (`2` — background delegated jobs & recent turns), and **`System`** (`3` — Wake/Conversation toggles, live secret-free **Brain Switcher** & 3-way **Presence Glow** `Pill | Edge | Off` controls, Local File Index status card, Usage & Telemetry KPIs), paired with configurable presence indicators (`[ui].glow_mode`: `"pill"` default, `"edge"` screen-edge glow, or `"off"`), floating `GlanceCard`, and keyboard-first Polkit-style `ApprovalOverlay` (`Enter` / `2` / `Esc`).
- **Full-Duplex Conversation Mode, 5-Second Post-Wake Wait & Resilient PipeWire Ducking (`[duplex]`):**
  - 5-second silent post-wake wait window drops the 1 s `"Hey Orca"` rolling pre-buffer and emits zero-ASR `WakeNotification::BareWake` for an instant local prompt and follow-up listening window when no command follows.
  - Auto-follow-up after clarifying questions and continuous Conversation Mode (`orca-ctl duplex toggle`) with adaptive acoustic + live-mic semantic end-of-turn continuation (`0 ms` added latency on complete turns, automatic pause extension for incomplete clauses/fillers/codes). Responsive dual-profile speaking-time barge-in uses plosive-dip hangover with automatic switching between a crisp headset profile and an AEC3-hardened built-in speaker profile (or `barge_in_headset_only = true` lockout), while playback-time heard-only barge-in history retains only the sentences that actually played with executed tool records preserved and zero bracket markers.
  - Ref-counted RAII PipeWire playback ducking lowers external media streams during voice turns while preserving Asahi's `audio_effect.j316-convolver` DSP and automatically recovering volumes across restarts/drops, alongside warm harmonic start/stop/`Cancel`/`ApprovalPrompt` chimes (`25 ms` convolver anti-clip lead-in, configurable via `[audio].chime_volume`, `0.0..=1.0`, default `0.65`).
- **Zero-CDP SPA-Resilient MV3 Browser Bridge (`orca-browser-host` + `extension/orca-browser-bridge/`):**
  - Bridges Brave/Chromium to `orcad` over `$XDG_RUNTIME_DIR/orca/browser.sock` (`0600` + `SO_PEERCRED` UID verified) with deterministic extension ID `impkpchfibifmcehmadlbcgchiaccean` and crisp bundled PNG toolbar/extension icons.
  - Preserves Gmail/SPA modal compose dialogs on 200+ row pages, resolves committed SPA navigations cleanly, renders closed Shadow DOM numbered voice badges (with post-read `ApprovalOverlay` gating), controls YouTube/HTML5 playback (`browser_media`), and drives autonomous goals via the active-brain strict-JSON planner (`[browser].planner = "auto" | "brain" | "decision"`) with bounded Vision-on-Stall screenshot recovery (`<untrusted_page_visual>` confinement), search-form anti-premature-done guard, `ApprovalOverlay` gating, and prompt-injection hard-abort.

---

## Real-Hardware Benchmarks

Measured on live daily-driver hardware (**Apple M1 Pro, 15 GiB RAM, Omarchy Arch Linux ARM64, Hyprland + PipeWire**):

| Metric | Measured Result | Notes |
| --- | --- | --- |
| **Combined Live Stack RSS** | **`677.5 MiB`** (`~825 MiB` live budget) | `orcad` `320.0 MiB` + `quickshell` `312.9 MiB` + `superwhisper` `44.6 MiB` |
| **Optional ONNX Embeddings** | **`0 MiB` idle** | `bge-small-en-v1.5` INT8 lazy-loads & auto-unloads after `300 s` idle |
| **IPC CLI & Barge-In Cancel** | **`<2 ms`** | `orca-ctl` over `$XDG_RUNTIME_DIR/orca.sock` (`SO_PEERCRED`) |
| **Local File FTS5 & Tier-0** | **`<5 ms` FTS5 / `<20 ms` Routines** | 100% local execution, `$0` API cost, zero cloud roundtrips |
| **Kokoro-82M Neural TTS (FP32)** | **`~254 ms`** (short) / **`~563 ms`** (medium) | Local ONNX Runtime (`intra_threads = 8`), ~4x faster than INT8 on M1 Pro |
| **Automated Verification Suite** | **`897` Rust + `41` Browser + `15` QML** | Live kernel `bwrap`, `pasta` loopback & transient cgroup checks, FTS5/ONNX/live-WS/entity-graph tests, `0` `clippy` / `rustdoc` / `qmllint` warnings |

---

## Quickstart

### Prerequisites

- **OS:** Arch Linux / Omarchy Linux (Hyprland + PipeWire + `omarchy-shell`)
- **Build toolchain:** Rust (`cargo`, edition 2021)
- **Runtime:** `pipewire` (`pw-record`, `pw-play`), `superwhisper` (free offline Linux tier for speech-to-text), `bubblewrap` (`bwrap`) for kernel worker & PDF sandboxing
- **Recommended optional tools:** `passt` (`/usr/bin/pasta` for worker host-loopback network isolation), `poppler` (`pdftotext` for sandboxed PDF snippet indexing), `espeak-ng` (Kokoro phonemization), `wl-clipboard`, `grim`, `brightnessctl`, `nodejs` (JS/QML test suites)

The installer uses `jq` and `sha256sum` to package the shell plugin.

### Option 1: Automated Installer (`./install.sh`)

```bash
git clone https://github.com/orcawhisperer/orca.git
cd orca

# Build release binaries, install to ~/.local/bin, sync the 3-tab Omarchy shell plugin,
# scaffold ~/.config/orca/config.toml (without overwriting existing config),
# and enable/start systemd user service `orcad.service`:
./install.sh

# Optional flags:
#   ./install.sh --with-browser-host   # Also register Native Messaging host for Brave/Chromium
#   ./install.sh --skip-build          # Install already-built target/release binaries
#   ./install.sh --no-enable           # Skip service activation and desktop refresh
```

On an active Hyprland desktop the installer checks which UI the shell loaded. If the installed version is missing, it asks the shell to reload plugins once and checks again. Run `orca-ctl doctor --live` to verify the daemon, voice glow and browser connection.

To remove Orca cleanly while preserving `~/.config/orca` and `~/.local/state/orca` (add `--purge-data` to delete user config/state as well):

```bash
./uninstall.sh
```

### Option 2: Manual Build & Install

```bash
cargo build --release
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

An Arch Linux `PKGBUILD` is included at [`packaging/PKGBUILD`](packaging/PKGBUILD) (`aarch64` and `x86_64`, installs binaries to `/usr/bin/`, systemd user unit to `/usr/lib/systemd/user/orcad.service`, and plugin/config templates to `/usr/share/orca/`).

---

## Configuration

Create private (`0700`) directories and put your chosen brain API key(s) in a `0600` environment file (never committed or passed in URLs). Write **one plain `KEY=value` per line with NO `export` prefix** (`systemd EnvironmentFile` rejects `export` lines and writes the rejected line, including the key, to the system journal):

```bash
mkdir -p -m 700 ~/.config/orca ~/.local/state/orca
mkdir -p ~/.local/share/orca/models
cp config.example.toml ~/.config/orca/config.toml

# Plain KEY=value only (NO `export` prefix; use `>>` so existing keys are preserved):
# Set GEMINI_API_KEY (default brain, also powers the fast Decisions turn gate):
printf 'GEMINI_API_KEY=your-key-here\n' >> ~/.config/orca/env
# Append Anthropic Claude with `>>` so GEMINI_API_KEY is preserved
# (use a workspace-scoped API key for least privilege — never an org-level key):
# printf 'ANTHROPIC_API_KEY=your-workspace-scoped-key\n' >> ~/.config/orca/env
# Append OpenAI with `>>` so GEMINI_API_KEY is preserved:
# printf 'OPENAI_API_KEY=your-key-here\n' >> ~/.config/orca/env
chmod 600 ~/.config/orca/env
```

### Choosing Your Brain Provider (`[brain]`)

By default Orca uses **Gemini** (`gemini-3.5-flash-lite`) and inherits `[gemini]` settings automatically. To switch brains, add a `[brain]` section to `~/.config/orca/config.toml`:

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

Keep `GEMINI_API_KEY` in `~/.config/orca/env` alongside Claude or OpenAI (append additional keys with `>>` rather than `>`) so Orca's optional 230 ms `gemini-decision-1` turn gate stays active. You can also switch brains live without restarting `orcad` from the Drawer's **System** tab or with `orca-ctl brain status|list|set <provider> <model>` (zero API keys are exposed to QML, and `[brain]` is persisted atomically). Run `orca-ctl doctor` anytime to validate your config and `~/.config/orca/env` formatting/permissions safely without printing secrets.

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

With files indexed, try “Find my resume”. If several files match, say “Open the second one” within 20 seconds. Orca checks the selection against the same list, opens at most one file and clears the selection. If the list expires, search again.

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

Define instant multi-step voice macros in `~/.config/orca/routines.toml` (`chmod 600`). Orca watches the file by mtime and executes validated safe steps sequentially in `<20 ms` at `$0` before Tier-0 or your cloud brain:

```toml
[[routines]]
name = "focus_mode"
triggers = ["focus mode", "deep work"]
reply = "Focus mode ready."

[[routines.steps]]
tool = "dnd_toggle"
args = {}

[[routines.steps]]
tool = "brightness_adjust"
args = { value = "70%" }
```

Only 18 allowlisted safe local desktop tools (`ROUTINE_ALLOWED_TOOLS`, up to 6 steps, zero `sh -c`, zero destructive/cloud/clipboard/browser/memory/delegation actions) are accepted; symlinked or invalid routine files are rejected fail-closed.

---

## Hyprland Keybindings

Append [`hypr/bindings.snippet.lua`](hypr/bindings.snippet.lua) to `~/.config/hypr/bindings.lua` (`install.sh` never modifies your `bindings.lua` automatically) and validate:

```bash
hyprctl reload && hyprctl configerrors
```

Conflict-free voice controls configured by `hypr/bindings.snippet.lua`:

- **Hold `Super + Alt + Space`** — Push-to-Talk (hold to talk, release to send; starts capture at `t = 0 ms`, leaves `Super` + window shortcuts, `Ctrl + Space`, and Superwhisper bindings untouched; accidental taps `< 120 ms` [`audio.min_ptt_duration_ms`] are silently discarded).
- **Press `Super + Shift + Alt + Space`** — Toggle Listen (starts listening with `<2 ms` barge-in if Orca is speaking; press again to stop and send).
- **Press `Escape`** — Dynamic `orca_active` submap cancel (bound **only** while Orca is actively listening or speaking via `hyprland_escape_submap = "orca_active"`). Aborts recording without transcribing or cancels speech/LLM turns immediately; when Orca is idle, `Escape` is 100% untouched in Vim and apps.
- **Press `Super + Shift + Alt + O`** — Toggle local `"Hey Orca"` wake-word listener.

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
- **Cloud voice** sends microphone audio to Gemini Live, including commands that could run locally in another mode. Connection setup can begin while you speak. The background connection sends the system prompt and tool declarations. Orca attaches live desktop context and audio when the session starts. With Conversation off, a wake request can open a brief reply window when Orca asks a question or you request help planning something. The pill shows **Your turn**. The default window is eight seconds. Press Escape to close it, or set `[duplex].auto_followup_on_question = false` to disable automatic wake follow-ups. Push-to-talk in Cloud remains single-turn with Conversation off.
- **Hybrid** sends the following information to your configured model when no local command or routine matches.
  1. Your spoken/typed transcript and bounded active discourse thread window (`max_history_turns`, auto-expired after `thread_idle_secs = 120`).
  2. Minimal desktop context by default: `active_workspace`, `active_window_class`, and deduplicated `open_apps` class names (never window titles unless you opt into `send_window_title = true`, which wraps titles in `<untrusted_window_title>` delimiters).
  3. Grounding tool outputs only when explicitly requested during a turn.
- **Provider privacy posture:** OpenAI runs through the stateless Responses API with `store: false`; Anthropic commercial API requests are not used for model training by default; and local `openai_compatible` servers (such as Ollama or LM Studio) keep prompts on your machine. If you use **Gemini**, choose a Paid Tier key (see below).
- **Proactive crash triage (opt-out via `[events].crash_triage_enabled = false`):** Scrubs host/user/command-line metadata before scoring `systemd-coredump` events with `gemini-decision-1` (when configured) and never launches paid diagnosis jobs automatically.

### Gemini API Free Tier vs. Paid Tier Terms

| Tier | Billing | Data Retention & Model Improvement / Human Review |
| --- | --- | --- |
| **Free Tier** (Google AI Studio without billing) | Free | Google may log prompts, desktop metadata, tool outputs, and responses, and may use them — including human review — to improve Google products and models. |
| **Paid Tier** (billing-enabled Google Cloud / Gemini API project) | Pay-as-you-go | Under Google's Paid Services terms, API prompts and responses are **not** used to train or improve Google models and are only retained transiently for abuse monitoring. |

For a desktop voice assistant, **use a Paid Tier Gemini API key** and enable `[ledger].privacy_mode = true` (which redacts clipboard payloads in SQLite, blocks `screen_inspect`, suppresses `<user_memory>` and episodic turn recall injection and sensitive Glance/Drawer cards, and strips sensitive reflex candidates) when handling sensitive data.

### Core Defense-in-Depth Controls

- **Zero `sh -c`, zero `sudo`:** All OS/desktop/file/agent invocations use explicit `Command::new` argv arrays, `zbus` D-Bus, or Unix sockets (`NoNewPrivileges=true`).
- **Kernel `bwrap`, `/usr/bin/pasta` loopback & transient cgroup isolation (workers & PDFs):** Delegated coding harnesses run inside unique transient `systemd-run --user --scope` cgroups (`ManagedOOMSwap=kill`, `ManagedOOMMemoryPressure=kill`, `OOMPolicy=kill`) so `systemd-oomd` reaps runaway workers without touching `orcad.service`, wrapped in `/usr/bin/pasta` (`[jobs].isolate_worker_loopback = true`, blocking host `127.0.0.1` loopback services while keeping outbound internet working; falls back with a warning if `pasta` is absent), inside `bwrap` with `--ro-bind / /`, private `--tmpfs /tmp`, `--unshare-pid`, masked `$XDG_RUNTIME_DIR`, `~/.config/orca`, `~/.local/state/orca`, `~/.local/bin`, sensitive credential/browser directories, read-only `~/.gemini/antigravity-cli/settings.json`, and unconditional env scrubbing (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, and `OPENAI_API_KEY` are scrubbed by default across harnesses unless explicitly opted in under `[jobs]`). PDF text extraction runs strictly inside `bwrap` (`--unshare-net --unshare-pid`, `512 MiB` `RLIMIT_AS`, `2 s` timeout).
- **Strict `RiskClass`, `LlmTurnPolicy` taint isolation & ordinal `file_open` pinning:** Destructive/explicit-only tools are never exposed to any LLM. Reading untrusted content (`read_clipboard`, `browser_*`, `screen_inspect`, `web_search`, `system_inspect`, `get_job_details`, `file_find` snippets, `file_preview`) taints the turn, blocking memory/routine mutations and exfiltration. Metadata-only `file_find` allows at-most-once deterministic Rust ordinal pinning (`"play the first one"`) paired with a no-hallucination failed-open guard.
- **Symlink, SQLite & IPC hardening:** `O_NOFOLLOW | O_NONBLOCK` + full-ancestor symlink validation across routines, file indexing/preview, ONNX loaders, and dataset exports; `0700`/`0600` permissions + `PRAGMA secure_delete = ON`; `SO_PEERCRED` UID verification on both `orca.sock` and `browser.sock`; single-use 128-bit cryptographic nonces on interactive A2UI surfaces.

---

## Local ONNX Models (Optional for Embeddings, Wake Word & Neural TTS)

`orcad` starts cleanly and runs push-to-talk + Tier-0 + local FTS5 file search + your configured brain even before ONNX models are downloaded. Place models in `~/.local/share/orca/models/` or install via `orca-ctl download-models`. ONNX Runtime (`libonnxruntime.so`) is auto-discovered in priority order: `ORT_DYLIB_PATH` / explicit `ort_dylib_path` -> `/usr/lib/libonnxruntime.so` -> `~/.local/share/orca/lib/libonnxruntime.so` -> `/opt/superwhisper/lib/libonnxruntime.so`.

- **Local Speech-to-Text (opt-in, `0 MiB` idle RAM):** `orca-ctl download-models --asr` downloads `encoder_model_quantized.onnx`, `decoder_model_merged_quantized.onnx`, and `tokenizer.json` (Moonshine Base INT8 ONNX, ~76 MB) into `~/.local/share/orca/models/asr/` for fast resident local STT with automatic `idle_unload_secs = 300` unloading and `superwhisper` fallback.
- **Semantic Embeddings (opt-in, `0 MiB` idle RAM):** `orca-ctl download-models --embed` downloads `bge-small-en-v1.5-int8.onnx` + `bge-small-en-v1.5-vocab.txt` for hybrid FTS5 + dense cosine Reciprocal Rank Fusion over indexed files and memories. Auto-unloads after `idle_unload_secs = 300`.
- **Wake Word (opt-in, off by default):** `silero_vad.onnx`, `melspectrogram.onnx`, `embedding_model.onnx`, and `hey_orca.onnx` (no silent fallback unless `fallback_wake_model` is explicitly set).
- **Kokoro-82M TTS:** `kokoro-v1.0.onnx` (FP32 recommended; auto-falls back to `kokoro-v1.0.int8.onnx`) + `voices-v1.0.bin`. Install `espeak-ng` for best phonemization.
- **Piper Fallback TTS:** Install `piper` and place `en_US-lessac-medium.onnx` (+ `.json`) in `~/.local/share/orca/models/`.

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
