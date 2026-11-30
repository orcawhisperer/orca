# Changelog

All notable changes to **Orca** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-11-30

Initial open-source release of **Orca** under the Apache License, Version 2.0.

### Added

- **Core Daemon & CLI (`orcad`, `orca-ctl`):**
  - Persistent `systemd --user` voice assistant daemon keeping HTTP/2 Gemini connections, ONNX Runtime sessions, and a SQLite WAL ledger warm.
  - Sub-2 ms Unix domain socket CLI (`$XDG_RUNTIME_DIR/orca.sock`) for push-to-talk, wake-word toggles, full-duplex control, text turns, barge-in cancel, usage reporting, memory/routines/timers management, dataset export, and job control.
- **Cognitive Cascade & 53 Typed Tools (50 Gemini-Exposed):**
  - **Local `$0` Voice Routines (`~/.config/orca/routines.toml`):** Hot-reloaded, `<20 ms` multi-step voice macros validated against 18 safe local desktop tools (`<= 6` steps, zero cloud calls).
  - **Tier-0 Fixed Command Router (`<2 ms`, `$0`):** Instant deterministic spoken controls for workspaces, window tiling/fullscreen, monitor layout, brightness, volume/audio devices, weather, screen recording, browser tabs, usage stats, personal memory listing, routines, countdown timers, and explicit-only lock/suspend.
  - **Tier-0.5 Fast Decision Gate (`gemini-decision-1`):** Calibrated zero-output-token reflex routing, discourse boundary refinement, and execution edit-veto.
  - **Cloud Gemini Flash Tool Suite:** Strictly typed OS, Hyprland, PipeWire, Bluetooth, Omarchy utility, read-only system & git inspection (`system_inspect`), live screen vision (`screen_inspect`), Google-grounded search (`web_search`), clipboard, browser, delegation, usage metrics, personal memory, routines, and timer tools.
- **A2UI v1.1 Declarative Surface Engine & Native `omarchy-shell` Presence (`shell-plugin/orca.presence/`):**
  - 13 audited declarative primitives (`card`, `column`, `row`, `text`, `badge`, `key_value`, `code_block`, `divider`, `button`, `progress_bar`, `metric_tile`, `list_row`, `copy_button`) with byte-for-byte Rust and JS validation parity.
  - Top-bar status orb, voice-reactive ambient pill, keyboard-first Polkit-style `ApprovalOverlay` (`Enter` / `2` / `Esc`), floating non-focus-stealing `GlanceCard` (12 s auto-dismiss with hover-pause), and expandable Drawer with live `usage_summary` strip.
- **Usage Metrics Intelligence & Cost/Latency Dashboard:**
  - Exact nearest-rank `p50`/`p95` stage latencies, deduplicated T0.5 and cloud token accounting, configurable USD cost estimation, top tools, and reflex promotion candidates (`orca-ctl usage [--days 1|7|30|all] [--card] [--json]`).
- **Personal Memory & Countdown Timers:**
  - Private SQLite-backed personal memory (`memory_save`, `memory_list`, `memory_forget`) with bounded `<user_memory>` prompt injection and unambiguous forget protection.
  - Race-free async countdown timers (`timer_set`, `timer_list`, `timer_cancel`) with live Glance/Drawer cards and `CancellationToken` lifecycle.
- **Zero-CDP Native MV3 Browser Bridge (`orca-browser-host`, `extension/orca-browser-bridge/`):**
  - 9 native browser tools including tab listing/switching/control (`browser_tab_control`), sanitized DOM snapshots, Shadow DOM numbered voice badges, YouTube/HTML5 `browser_media` player control, and a `jev-ultrafast` single-RTT `gemini-decision-1` autonomous goal loop with high-risk `ApprovalOverlay` gating and prompt-injection hard-abort.
- **Multi-Harness Async Delegation & Git Worktree Rollback:**
  - Asynchronous background delegation across `agy`, `claude`, and `codex` with quota-aware `harness: "auto"` routing, isolated git worktrees (`~/.local/state/orca/worktrees/<job-id>`), 1-click Apply/Discard diff review cards, and `"Open in Terminal"` handoff.
- **Full-Duplex Audio Pipeline & Local Neural TTS:**
  - PipeWire 16 kHz capture, ref-counted RAII playback ducking (preserving Asahi's `audio_effect.j316-convolver` DSP), opt-in reversible PipeWire WebRTC AEC (`orca-ctl audio aec-enable|aec-disable`), Silero VAD + optional `"Hey Orca"` openWakeWord, Kokoro-82M FP32 / Piper local neural TTS, Layer 1 auto-follow-up & Conversation Mode, and Layer 2 headset-only speaking-time live barge-in.
- **Discourse Session Tracker, Training Ledger & Crash Triage:**
  - Per-turn discourse classification (`new_topic`, `continue_thread`, `job_followup`, `ephemeral_t0`) with `120 s` idle expiry and 1-line `<prior_context>` hints.
  - SQLite WAL ledger with `retention_days` auto-pruning, `orca-ctl purge`, PII/secret-scrubbed `schema_version: 1` JSONL dataset export, and opt-out `systemd-coredump` crash triage cards.
- **Open-Source Release, Packaging & CI:**
  - Apache-2.0 licensing (`LICENSE`, `NOTICE`), conflict-free Hyprland keybindings (`Super + Alt + Space` PTT, `Super + Shift + Alt + Space` Toggle Listen, dynamic `Escape` cancel, `Super + Shift + Alt + O` wake toggle), idempotent `install.sh` / `uninstall.sh`, Arch Linux `packaging/PKGBUILD`, GitHub Actions CI, and interactive GitHub Pages showcase site.

### Security

- Enforced zero `sh -c` and zero `sudo` across all tools, daemon code, and install scripts (`NoNewPrivileges=true` in `orcad.service`).
- Hardened kernel `bwrap` worker sandbox with read-only root, private `/tmp`, sensitive credential/keyring/browser/runtime/sibling-harness masking, ancestor mount-shadowing rejection, ephemeral `--tmp-overlay` on git worktree admin directories, and unconditional secret environment scrubbing.
- Enforced `SO_PEERCRED` UID authentication on `0600` Unix sockets (`orca.sock`, `browser.sock`) and single-use 128-bit cryptographic nonces on interactive A2UI surfaces.
- Enforced `RiskClass` separation (`window_close_active`, `system_lock`, `system_suspend` excluded from LLM) and bidirectional `LlmTurnPolicy` untrusted-data taint propagation blocking memory poisoning/exfiltration, routine triggers, and cross-tool exfiltration.
- Enforced `O_NOFOLLOW` + full-ancestor symlink validation on `routines.toml` and dataset exports, owner-only `0700`/`0600` state permissions, and `[ledger].privacy_mode` redaction/suppression controls.
