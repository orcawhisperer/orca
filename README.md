# Orca — Local-First Voice Assistant for Omarchy Linux

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2021-orange.svg)](Cargo.toml)
[![Platform](https://img.shields.io/badge/Linux-Omarchy%20%7C%20Hyprland%20%7C%20PipeWire-0ea5e9.svg)](ARCHITECTURE.md)
[![Docs](https://img.shields.io/badge/Docs-Interactive%20Showcase-22c55e.svg)](https://orcawhisperer.github.io/orca/)

**Orca** is a low-latency, local-first desktop voice assistant daemon (`orcad`) and native [`omarchy-shell`](shell-plugin/orca.presence/) presence layer built in Rust for Omarchy Linux (Arch Linux / Hyprland / PipeWire).

Orca pairs sub-20 ms local voice execution (`$0` cloud cost) with a declarative **A2UI v1.1** surface engine, a zero-CDP Native Messaging **MV3 browser bridge**, **full-duplex conversation mode** with headset-only live barge-in, **private personal memory & countdown timers**, and **kernel-sandboxed (`bwrap`) multi-harness coding delegation** with isolated git worktrees.

> **Interactive Showcase & Docs:** [https://orcawhisperer.github.io/orca/](https://orcawhisperer.github.io/orca/)  
> **Repository:** [https://github.com/orcawhisperer/orca](https://github.com/orcawhisperer/orca)

---

## Highlights & Product Moat

- **Cognitive Cascade (`<20 ms` Local First -> Cloud -> Sandboxed Agents):**
  1. **Local `$0` Voice Routines (`~/.config/orca/routines.toml`, `<20 ms`):** User-defined multi-step voice macros (up to 6 steps from 18 strictly allowlisted safe local tools, hot-reloaded on mtime, zero `sh -c`, zero cloud calls).
  2. **Tier-0 Fixed Command Router (`<2 ms`, `$0`):** Deterministic parser for instant desktop, display brightness, fullscreen/tiling, monitor swap, audio output, weather, screen recording, browser tab actions, usage metrics, personal memory listing, routine listing, countdown timers, and explicit-only lock/suspend.
  3. **Tier-0.5 Fast Reflex & Safety Gate (`gemini-decision-1`):** Calibrated zero-output-token classifier for natural phrasing reflex routing, discourse thread refinement, and execution edit-veto.
  4. **Gemini Flash + 50 Typed Tools (`53` Total Tools):** Strictly typed, zero-`sudo`, zero-`sh -c` allowlist across desktop, Hyprland, PipeWire, Bluetooth, Omarchy utilities, read-only system/git inspection, live screen vision (`grim`), Google-grounded web search, clipboard, native browser automation, async delegation, usage analytics, personal memory, timers, and routines. Destructive/explicit-only tools (`window_close_active`, `system_lock`, `system_suspend`) are excluded from the LLM completely.
  5. **Async Multi-Harness Delegation (`agy`, `claude`, `codex`) in `bwrap` + Git Worktrees:** Quota-aware `harness: "auto"` routing, kernel-enforced `bubblewrap` worker sandboxing with unconditional secret/env scrubbing, read-only `plan` mode, isolated `execute` git worktrees (`~/.local/state/orca/worktrees/<job-id>`), 1-click Apply/Discard diff review, and `"Open in Terminal"` handoff.
- **A2UI v1.1 Declarative Surface Engine & Native `omarchy-shell` Presence (`shell-plugin/orca.presence/`):**
  - Strictly declarative **13-component catalog** (`card`, `column`, `row`, `text`, `badge`, `key_value`, `code_block`, `divider`, `button`, `progress_bar`, `metric_tile`, `list_row`, `copy_button`) — `"Data, Not Code"`, plain-text rendering only, authenticated with single-use 128-bit cryptographic nonces over `SO_PEERCRED`-verified `orca.sock`.
  - Powers the top-bar orb, voice-reactive ambient pill, keyboard-first Polkit-style **`ApprovalOverlay`** (`Enter` / `2` / `Esc`), floating non-focus-stealing **`GlanceCard`** (12 s auto-dismiss with hover-pause), and the **Drawer Usage Dashboard** (`orca-ctl usage --card`) with `usage_summary`, `p50`/`p95` latencies, token counts, estimated USD spend, and reflex promotion candidates.
- **Personal Memory, Local Routines & Countdown Timers:**
  - Private SQLite-backed personal memory (`memory_save`, `memory_list`, `memory_forget`), local `$0` voice routines (`routine_list`, `routine_run`), and race-free async countdown timers (`timer_set`, `timer_list`, `timer_cancel`) with live Glance/Drawer cards.
- **Full-Duplex Conversation Mode & Headset-Only Live Barge-In (`[duplex]`):**
  - **Auto-Follow-Up & Conversation Mode:** Opens a hands-free listening window (`350 ms` post-TTS decay, `8 s` silence timeout, `750 ms` end-of-speech endpointing, `500 ms` pre-roll) after non-tainted clarifying questions or continuously in Conversation Mode (`orca-ctl duplex toggle`). Works out of the box with adaptive RMS and upgrades automatically with `silero_vad.onnx`.
  - **Headset-Only Speaking-Time Barge-In:** Automatically pauses speaking-time voice barge-in when built-in laptop speakers are the active PipeWire sink (eliminating speaker-to-mic self-echo while keeping PTT/`Escape` and post-TTS follow-up active). On headphones, Bluetooth, or USB audio, enforces `650 ms` AEC3 convergence warmup, Silero VAD (`0.85`), RMS energy floor (`0.045`), `>= 380 ms` sustained speech, self-echo filtering, and a `<= 2` consecutive barge-in circuit breaker before cutting TTS in `<2 ms`.
  - **RAII PipeWire Playback Ducking & Opt-In WebRTC AEC:** Ducks external media streams (`duck_volume_pct = 18`, clamped `5..=80`) during voice turns while skipping Asahi's `audio_effect.j316-convolver` DSP and Orca's own `pw-play` stream, always restoring volumes on `Drop`. Opt-in reversible PipeWire WebRTC AEC (`orca-ctl audio aec-enable|aec-disable`) preserves convolver DSP via `monitor.mode = true`.
- **Zero-CDP Native MV3 Browser Bridge (`orca-browser-host` + `extension/orca-browser-bridge/`):**
  - Bridges Brave/Chromium to `orcad` over `$XDG_RUNTIME_DIR/orca/browser.sock` (`0600` + `SO_PEERCRED` UID verified). Supports tab listing/switching/control (`browser_tab_control`), sanitized DOM snapshots, Shadow DOM numbered voice badges (`orca-ctl browser badges show|hide|click <n>`), direct YouTube & HTML5 media player control (`browser_media`), and a single-RTT `gemini-decision-1` autonomous goal loop with `ApprovalOverlay` gating and automatic hard-abort on prompt injection.
- **Discourse Thread Tracker & Day-1 SQLite Training Ledger:**
  - Per-turn discourse classification (`new_topic`, `continue_thread`, `job_followup`, `ephemeral_t0`) with strict T0 isolation and `120 s` idle thread expiration.
  - Owner-only (`0700`/`0600`) SQLite WAL telemetry ledger at `~/.local/state/orca/ledger.db` with automatic `retention_days` pruning, `orca-ctl purge`, and privacy-scrubbed `schema_version: 1` JSONL dataset export (`orca-ctl export-dataset`).

---

## Real-Hardware Benchmarks

Measured on live daily-driver hardware (**Apple M1 Pro, 15 GiB RAM, Omarchy Arch Linux ARM64, Hyprland + PipeWire**):

| Metric | Measured Result | Notes |
| --- | --- | --- |
| **Combined Live Stack RSS** | **`677.5 MiB`** | `orcad` `320.0 MiB` + `quickshell` `312.9 MiB` + `superwhisper` `44.6 MiB` |
| **IPC CLI & Barge-In Cancel** | **`<2 ms`** | `orca-ctl` over `$XDG_RUNTIME_DIR/orca.sock` (`SO_PEERCRED`) |
| **Tier-0 & Local `$0` Routines** | **`<20 ms`** (`<2 ms` T0 exact) | 100% local execution, `$0` API cost, zero cloud roundtrips |
| **Kokoro-82M Neural TTS (FP32)** | **`~254 ms`** (short) / **`~563 ms`** (medium) | Local ONNX Runtime (`intra_threads = 8`), ~4x faster than INT8 on M1 Pro |
| **Automated Verification Suite** | **`392` Rust + `34` Browser + `10` QML** | Includes live kernel `bwrap` penetration checks, `0` `clippy` / `qmllint` warnings |

---

## Quickstart

### Prerequisites

- **OS:** Arch Linux / Omarchy Linux (Hyprland + PipeWire)
- **Build toolchain:** Rust (`cargo`, edition 2021)
- **Runtime:** `pipewire` (`pw-record`, `pw-play`), `bubblewrap` (`bwrap`) for kernel worker sandboxing
- **Recommended optional tools:** `superwhisper` (offline ASR), `espeak-ng` (Kokoro phonemization), `wl-clipboard`, `grim`, `brightnessctl`, `nodejs` (running JS/QML test suites)

### Option 1: Automated Installer (`./install.sh`)

```bash
git clone https://github.com/orcawhisperer/orca.git
cd orca

# Build release binaries, install to ~/.local/bin, sync the Omarchy shell plugin,
# scaffold ~/.config/orca/config.toml (without overwriting existing config),
# and enable/start systemd user service `orcad.service`:
./install.sh

# Optional flags:
#   ./install.sh --with-browser-host   # Also register Native Messaging host for Brave/Chromium
#   ./install.sh --skip-build          # Install already-built target/release binaries
#   ./install.sh --no-enable           # Skip `systemctl --user enable --now orcad.service`
```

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

# Sync native omarchy-shell presence plugin
mkdir -p ~/.config/omarchy/plugins
cp -a shell-plugin/orca.presence ~/.config/omarchy/plugins/orca.presence

# Optional: register Chrome/Brave Native Messaging host
orca-ctl browser install-host

# Install & enable systemd user service
install -Dm644 systemd/orcad.service ~/.config/systemd/user/orcad.service
systemctl --user daemon-reload
systemctl --user enable --now orcad.service
```

### Option 3: Arch Linux / Omarchy Package (`PKGBUILD`)

An Arch Linux `PKGBUILD` is included at [`packaging/PKGBUILD`](packaging/PKGBUILD) (`aarch64` and `x86_64`, installs binaries to `/usr/bin/`, systemd user unit to `/usr/lib/systemd/user/orcad.service`, and plugin/config templates to `/usr/share/orca/`).

---

## Configuration

Create private (`0700`) directories and set your Gemini API key in a `0600` environment file (never committed or passed in URLs):

```bash
mkdir -p -m 700 ~/.config/orca ~/.local/state/orca
mkdir -p ~/.local/share/orca/models
cp config.example.toml ~/.config/orca/config.toml

printf 'GEMINI_API_KEY=your-key-here\n' > ~/.config/orca/env
chmod 600 ~/.config/orca/env
```

Verify the daemon is running:

```bash
orca-ctl status
orca-ctl ask --no-tts "what time is it"
orca-ctl usage --card
```

### Local `$0` Voice Routines (`~/.config/orca/routines.toml`)

Define instant multi-step voice macros in `~/.config/orca/routines.toml` (`chmod 600`). Orca watches the file by mtime and executes validated safe steps sequentially in `<20 ms` at `$0` before Tier-0 or Gemini:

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
orca-ctl status
orca-ctl ask "what time is it"
orca-ctl ask --no-tts "switch to workspace 2"
orca-ctl ptt-start | ptt-stop | ptt-toggle
orca-ctl wake on | off | toggle
orca-ctl duplex status | on | off | toggle [--json]
orca-ctl cancel
orca-ctl new-topic
orca-ctl stats
orca-ctl usage [--days 1|7|30|all] [--card] [--json]
orca-ctl memory list [--query <text>]
orca-ctl memory add [--category <cat>] [--pin] "<fact or preference>"
orca-ctl memory forget <id-or-query>
orca-ctl routines list | run <name>
orca-ctl timers list | cancel [target]
orca-ctl tail -n 10
orca-ctl mark-bad <turn-id> "wrong tool selected"
orca-ctl purge --older-than 30 | --all
orca-ctl export-dataset --out training.jsonl [--format training|raw] [--since-days 30] [--only-with-decisions] [--exclude-errors]
orca-ctl audio aec-status [--print-config] [--json]
orca-ctl audio aec-enable | aec-disable | download-vad [--json]
orca-ctl browser install-host | status | tabs | snapshot
orca-ctl browser run "Find the latest release tag"
orca-ctl browser badges show | hide | click 3
orca-ctl download-models --list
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

- **100% local (never leaves your machine):** PipeWire microphone capture, Superwhisper offline ASR, Silero VAD / openWakeWord inference, Kokoro-82M / Piper neural TTS, Local `$0` Routines, Tier-0 exact commands, SQLite WAL ledger, and personal memory storage.
- **Sent to Gemini ONLY on Tier-0 / routine misses:**
  1. Your spoken/typed transcript and bounded active discourse thread window (`gemini.max_history_turns`, auto-expired after `thread_idle_secs = 120`).
  2. Minimal desktop context by default: `active_workspace`, `active_window_class`, and deduplicated `open_apps` class names (never window titles unless you opt into `[gemini].send_window_title = true`, which wraps titles in `<untrusted_window_title>` delimiters).
  3. Grounding tool outputs only when explicitly requested during a turn.
- **Proactive crash triage (opt-out via `[events].crash_triage_enabled = false`):** Scrubs host/user/command-line metadata before scoring `systemd-coredump` events with `gemini-decision-1` and never launches paid diagnosis jobs automatically.

### Gemini API Free Tier vs. Paid Tier Terms

| Tier | Billing | Data Retention & Model Improvement / Human Review |
| --- | --- | --- |
| **Free Tier** (Google AI Studio without billing) | Free | Google may log prompts, desktop metadata, tool outputs, and responses, and may use them — including human review — to improve Google products and models. |
| **Paid Tier** (billing-enabled Google Cloud / Gemini API project) | Pay-as-you-go | Under Google's Paid Services terms, API prompts and responses are **not** used to train or improve Google models and are only retained transiently for abuse monitoring. |

For a desktop voice assistant, **use a Paid Tier Gemini API key** and enable `[ledger].privacy_mode = true` (which redacts clipboard payloads in SQLite, blocks `screen_inspect`, suppresses `<user_memory>` prompt injection and sensitive Glance/Drawer cards, and strips sensitive reflex candidates) when handling sensitive data.

### Core Defense-in-Depth Controls

- **Zero `sh -c`, zero `sudo`:** All OS/desktop/agent invocations use explicit `Command::new` argv arrays, `zbus` D-Bus, or Unix sockets.
- **Kernel `bwrap` worker sandbox:** Delegated coding harnesses run with `--ro-bind / /`, private `--tmpfs /tmp`, `--unshare-pid`, masked `$XDG_RUNTIME_DIR`, `~/.config/orca`, `~/.local/state/orca`, `~/.local/bin`, sensitive home credential/keyring/browser/systemd directories, and sibling harness state directories, plus unconditional env scrubbing (`GOOGLE_API_KEY`, `ORCA_*`, and `GEMINI_API_KEY` under least privilege).
- **Strict `RiskClass` & untrusted-data taint propagation:** Destructive/explicit-only tools are never exposed to Gemini. Reading untrusted content (`read_clipboard`, `browser_*`, `screen_inspect`, `web_search`, `system_inspect`, `get_job_details`) taints the turn, blocking `memory_save`/`memory_forget`/`memory_list`/`routine_run`/`routine_list` and cross-tool exfiltration.
- **Symlink & IPC authentication:** `O_NOFOLLOW` + full-ancestor symlink validation on routine files and dataset exports; `0700`/`0600` permissions; `SO_PEERCRED` UID verification on both `orca.sock` and `browser.sock`; single-use 128-bit cryptographic nonces on interactive A2UI surfaces.

---

## Local ONNX Models (Optional for Wake Word & Neural TTS)

`orcad` starts cleanly and runs push-to-talk + Tier-0 + Gemini Flash even before ONNX models are downloaded. Place models in `~/.local/share/orca/models/`. ONNX Runtime (`libonnxruntime.so`) is auto-discovered in priority order: `ORT_DYLIB_PATH` / explicit `ort_dylib_path` -> `/usr/lib/libonnxruntime.so` -> `~/.local/share/orca/lib/libonnxruntime.so` -> `/opt/superwhisper/lib/libonnxruntime.so`.

- **Wake Word (opt-in, off by default):** `silero_vad.onnx`, `melspectrogram.onnx`, `embedding_model.onnx`, and `hey_orca.onnx` (no silent fallback unless `fallback_wake_model` is explicitly set).
- **Kokoro-82M TTS:** `kokoro-v1.0.onnx` (FP32 recommended; auto-falls back to `kokoro-v1.0.int8.onnx`) + `voices-v1.0.bin`. Install `espeak-ng` for best phonemization.
- **Piper Fallback TTS:** Install `piper` and place `en_US-lessac-medium.onnx` (+ `.json`) in `~/.local/share/orca/models/`.

---

## Documentation & Community

- **[Architecture Deep-Dive](ARCHITECTURE.md)** — Cognitive Cascade, A2UI v1.1 protocol, PipeWire audio & barge-in pipeline, MV3 browser bridge, and ledger/metrics architecture.
- **[Security Policy](SECURITY.md)** — Threat model, defense-in-depth controls, and responsible vulnerability disclosure.
- **[Contributing Guide](CONTRIBUTING.md)** — Developer setup, test suites, security invariants, and PR workflow.
- **[Changelog](CHANGELOG.md)** — Release history and milestone highlights.
- **[Interactive Docs Site](https://orcawhisperer.github.io/orca/)** — Live interactive A2UI v1.1 surface gallery, architecture walkthrough, and benchmarks.
- **[License](LICENSE)** — Licensed under the [Apache License, Version 2.0](LICENSE).
