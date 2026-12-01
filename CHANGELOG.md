# Changelog

All notable changes to **Orca** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.1] - 2026-12-01

### Security

- **Delegated Worker Key & Network Isolation:** Added `orcad`-owned `[jobs].agy_pass_gemini_api_key` (default `false`) with dedicated `agy_gemini_api_key_env` scoping and read-only `settings.json` bind mounts, plus `/usr/bin/pasta` host-loopback network isolation for `bwrap` coding workers.
- **Process Lifecycle & Transient Scope Hardening:** Hardened `systemd-run` worker invocation with `--expand-environment=no` and static `--description`, enforced direct `PR_SET_PDEATHSIG(SIGKILL)` child cleanup, and bypassed `uwsm-app` for paths containing `$` to avoid unit/shell expansion edge cases.
- **Read-Only `system_inspect` Git Probe Confinement:** Confined `system_inspect` git probes inside read-only `bwrap` sandboxes with gitfile, `commondir`, symlink, and config-override hardening.
- **Taint Propagation, Privacy Mode & Forensic SQLite Deletion:**
  - Switched `read_clipboard` to default-deny untrusted taint propagation.
  - Tainted `memory_recall` results, wrapped recalled turns in `<untrusted_recalled_turn>` delimiters, and excluded tainted turns from FTS5 and semantic embedding indexes.
  - Restricted `bluetooth_control` to paired devices only with explicit ambiguity errors and untrusted taint propagation.
  - Unified `is_privacy_sensitive_tool_name` across live turns, UI snapshots, ledger storage, and reflex candidate promotion, and propagated taint and `privacy_mode` redaction through `routine_run`.
  - Enforced forensic `PRAGMA secure_delete = ON` with FTS5 `'secure-delete'` and `'optimize'` maintenance before `VACUUM`.
- **Native File Open, UI & Terminal Sanitization:**
  - Added `.svg` active-content and `Terminal=true` desktop-entry interpreter guards to `file_open`.
  - Sanitized ANSI CSI/OSC and C1 control sequences across `orca-ctl files find`, `orca-ctl usage`, and `omarchy-shell` A2UI `Model.js` / `copy_button` shared-UI labels.

### Performance & Footprint

- **Event-Driven Mic-Mute Watcher:** Replaced 500 ms `wpctl` subprocess polling with a debounced PipeWire `pactl subscribe` watcher (falling back to 30 s polling only when `pactl` is unavailable), eliminating idle subprocess spawns (`0` idle spawns/hr).
- **Silence-Gated Wake Inference & Dedicated Thread:** Moved wake-word ONNX inference onto a dedicated `orca-wake-infer` OS thread with pre-allocated tensor views and added silence-gated openWakeWord CNN inference with lossless 1.44 s PCM backfill (`~28 ms` backfill, `max_score_diff < 0.0001`).
- **Lazy ONNX Sessions, Idle Unload & Heap Trimming:** Added lazy-loading and automatic idle-unloading (`[tts].idle_unload_secs = 300`) for Kokoro-82M FP32 (`with_memory_pattern(false)`) and full-duplex Silero VAD sessions with asynchronous pre-warming on push-to-talk and wake triggers, glibc `malloc_trim(0)` heap reclamation on ONNX unload (Kokoro, BGE embedder, and Silero VAD), and `MALLOC_ARENA_MAX=2` in `orcad.service` — cutting idle daemon memory footprint from ~717 MiB down to ~40–60 MiB.

### Fixed

- **PipeWire / WirePlumber Audio, Recording & Hyprland Controls:**
  - Added an event-driven `pactl subscribe` idle ducking self-healer to restore WirePlumber-persisted ducked media streams automatically.
  - Switched screen recording child processes to `Stdio::null()`, deduplicated microphone aliases with automatic PipeWire WebRTC AEC re-pinning, unified `monitor_control` selectors, enforced explicit fullscreen `set`/`unset`, and bounded workspace controls to `1..=100`.
- **Local File Search, Watcher & Quantized Semantic Embeddings:**
  - Live-calibrated `bge-small-en-v1.5` INT8 semantic thresholds (`0.61` files / `0.62` ledger) with a median-lift anti-cone gate, Latin accent folding, and full background embedding backfill.
  - Upgraded FTS5 updates to `O(log N)` rowid-keyed maintenance, preserved `nvim` `:w` saves, dynamically unwatched and purged `.orcaignore` subtrees, added watcher auto-reseed with a 15 s burst-breaker cooldown, cleaned up stale snippets, and made startup reconciliation cancellable.
- **Wake Capture, Timers & Memory Recall:**
  - Improved one-breath post-wake capture, added epoch-guarded `Escape` `cancel_active_capture()`, guarded timer completions with wake-pause and active-wake quiet-slot checks, and added a recent unpinned baseline to `<user_memory>` prompt injection.
- **MV3 Browser Bridge Resilience:**
  - Added strict exact-tab and path-prefix recovery for navigation timeouts, preserved modal `aria-describedby` context, gated compose search filtering by dialog/focus state, switched tab search to score-first ranking, and scoped tab control actions to the focused window.
- **Drawer UX, Terminal Handoff & Packaging:**
  - Made `Open Folder` non-cancelling on starting background jobs, launched terminal handoffs via `uwsm-app -t service`, preserved untruncated `Ask Again` transcript replay, and added `y` / `r` keyboard shortcuts for selected `Activity` turns.
  - Made `install.sh` binary and plugin installation atomic, rejected `systemd` `ExecStart=` metacharacters in custom `XDG_BIN_HOME`, excluded `tests/` from installed plugin and package trees, and updated `packaging/PKGBUILD` with complete runtime/optional dependencies and the MV3 browser bridge extension payload.

### Changed

- **Docs, Website & Community:** Redesigned the project website around the talking-orca mark, rewrote `README.md` in plain English with upfront requirements and real-world Gemini API usage cost estimates, and enabled GitHub Discussions.

---

## [0.2.0] - 2026-11-30

### Added

- **Local-First File Index & Safe Native Open (Milestone 7A / 7B):**
  - Added `src/files.rs` with allowlist-first artifact indexing (`document`, `video`, `audio`, `image`, `archive`, and repo/project `folder` landmarks) stored in `~/.local/state/orca/file_index.db` (`0600` SQLite WAL + FTS5 `unicode61` + `PRAGMA secure_delete = ON`).
  - Added SDK/repo boundary stop detection (`node_modules`, `target`, `.git`, high fan-out), `.orcaignore` and `CACHEDIR.TAG` opt-out handling, FUSE/NFS/SMB/9p mount skipping (`statfs`), `bwrap`-sandboxed `pdftotext` extraction (`--unshare-net --unshare-pid`, `512 MiB` `RLIMIT_AS`, `2 s` timeout), and a scoped Linux `inotify` watcher (`<= 4096` watches, `350 ms` debounce, per-dir circuit breaker).
  - Added 4 typed local file tools (`file_find`, `file_open`, `file_preview`, `file_index_status`) expanding the registry to **58 total tools (55 Gemini-exposed)**, plus CLI subcommands (`orca-ctl files find|open|preview|reindex|stats`) and A2UI v1.1 `FileResults`, `FilePreview`, and `FileIndexStatus` cards with live non-blocking scan progress (`ui_state.json` `file_index_summary`).
- **Hybrid Memory, Episodic Recall & Temporal OS Entity Graph (Milestone 7B):**
  - Added `memories_fts` and `turns_fts` (`unicode61`) full-text indexes and temporal `entities` + `edges` OS project graph tables (`valid_from`/`valid_to` superseding, `1000`-entity cap, depth-1 workspace project discovery) in `src/ledger.rs`.
  - Added `memory_recall` tool, CLI `orca-ctl memory recall` and `orca-ctl memory graph`, and query-conditioned `<user_memory>` prompt budgeting (`<= 1000` chars) in `src/memory.rs`.
- **Optional Local Quantized ONNX Semantic Embeddings (Milestone 7C):**
  - Added `src/embed.rs` (zero new Cargo crates): pure-Rust BERT WordPiece tokenizer, exact IEEE-754 `f16` vector codec & cosine similarity, pure-Rust SHA-256 content fingerprinting, deterministic Reciprocal Rank Fusion (`rrf_fuse`), lazy-loaded `bge-small-en-v1.5` INT8 ONNX engine with automatic idle unload back to **`0 MiB` RAM** (`idle_unload_secs = 300`), and opt-in downloader (`orca-ctl download-models --embed`) configured via `[embeddings]` in `config.toml`.
- **Clean 3-Tab `omarchy-shell` Drawer Redesign (Milestone 7C):**
  - Reorganized `shell-plugin/orca.presence/Panel.qml` into three clean, keyboard-navigable tabs — **`Now`** (`1`), **`Activity`** (`2`), and **`System`** (`3`) — putting active A2UI cards front-and-center, moving background jobs/history to `Activity` and toggles/file-index/usage telemetry to `System`, with full i18n coverage and zero `qmllint` warnings.
- **Multi-Monitor Window Movement & `<2 ms` Floating/Tiling Window Mode Reflexes:**
  - Extended `window_arrange` with `move_to_monitor` and `move_app` actions for seamless voice-driven multi-display Hyprland window placement.
  - Added `<2 ms` Tier-0 floating/tiling window mode reflexes (`"floating mode"`, `"switch to floating mode"`, `"window to floating mode"`, `"tiling mode"`, `"switch to tiling mode"`, `"window to tiling mode"`, `"tile this window"`, `"unfloat window"`, `"unfloat this window"`).
- **Brand Identity Icons & Interactive Community Site Refresh (Milestone 7C):**
  - Generated crisp anti-aliased rounded-squircle PNG brand icons (`16`, `32`, `48`, `128` px) for the MV3 Brave/Chromium extension (`manifest.json` `icons` + `action.default_icon` while preserving the deterministic extension ID `impkpchfibifmcehmadlbcgchiaccean`), plus matching `docs/logo.png`, `docs/favicon-32.png`, `docs/apple-touch-icon.png`, vector `docs/favicon.svg`, and `1200x630` OpenGraph `docs/og-preview.jpg`.
  - Upgraded the static community site (`docs/`) to a 6-tab interactive A2UI v1.1 gallery (`Usage Metrics`, `Local Files & Index`, `Crash Triage`, `Quick Controls`, `Memory & Recall`, `Approval Gate`), added OpenGraph/Twitter meta tags, prerequisites & RAM budget, categorized interactive `orca-ctl` CLI reference, and a collapsible troubleshooting FAQ.

### Fixed

- **5-Second Silent Post-Wake Wait & Zero-ASR `BareWake` Flow:** Replaced premature greeting interruptions after `"Hey Orca"` with a 5-second silent post-wake wait window (`MIN_POST_WAKE_LISTEN_MS = 5_000`) that drops the 1 s `"Hey Orca"` rolling pre-buffer (`<= 96 ms` continuous-speech cushion) and emits zero-ASR `WakeNotification::BareWake` for an instant local prompt and follow-up listening window without sending bare wake phrases to ASR or the LLM.
- **Deterministic Ordinal `file_open`/`file_preview` Pinning, `~/` Equivalence & No-Hallucination Guard:** Allowed unambiguous ordinal voice selections (e.g., `"play the first one"`, `"open the second video"`) on metadata-only `file_find` results via at-most-once deterministic Rust path pinning while rejecting temporal phrases, negations, directories, and snippet-tainted turns; added verbatim `~/` `display_path` tool/prompt guidance with exact tilde/real-`$HOME` pinning equivalence (rejecting traversal, `~//` overrides, forged `/home/user` paths, and XML metadata wrappers) plus `guard_failed_file_open_reply` in `src/gemini.rs` so denied/failed opens never produce false `"Opening..."` replies.
- **0-Hit `file_find` Retry Flow:** Fixed retry taint handling when an initial `file_find` returns zero hits so follow-up broadened searches succeed cleanly.
- **Gmail / SPA Browser Bridge Resilience:** Prevented bottom-of-body `role="dialog"` modals (such as Gmail Compose on 200+ row inboxes) from being evicted by snapshot action caps, and resolved committed SPA host navigations cleanly without spurious timeouts.
- **Resilient PipeWire Audio Ducking Recovery:** Hardened RAII playback ducking recovery across sink churn and interrupted turns so external media streams reliably restore volume.

### Security

- **Transient Worker OOM Cgroup Isolation & Daemon Protection:** Wrapped delegated coding harness workers in unique transient `systemd-run --user --scope` cgroups with `ManagedOOMSwap=kill`, `ManagedOOMMemoryPressure=kill`, and `OOMPolicy=kill` (with graceful fallback when user systemd is unavailable) and set `OOMScoreAdjust=-200` on `systemd/orcad.service` so `systemd-oomd` reaps runaway workers before the voice daemon.
- Enforced allowlist-first root confinement, `O_NOFOLLOW | O_NONBLOCK` + full-ancestor symlink rejection, and SQLite `PRAGMA secure_delete = ON` across `file_index.db`, `ledger.db`, inline previews, and ONNX model/vocab loaders.
- Confined local PDF text extraction strictly to unprivileged `bwrap` (`--unshare-net --unshare-pid`, `512 MiB` `RLIMIT_AS`, `2 s` timeout) and blocked executables, scripts, `.desktop` launchers, `+x` bits, and ELF/`#!` binaries from native `file_open`.

---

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
