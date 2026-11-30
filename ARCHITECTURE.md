# Orca Architecture

Orca is a local-first voice assistant split into three minimal Rust binaries (`orcad`, `orca-ctl`, `orca-browser-host`), a declarative Quickshell UI plugin (`shell-plugin/orca.presence/`), and a zero-dependency Chromium/Brave Manifest V3 extension (`extension/orca-browser-bridge/`).

---

## 1. Cognitive Cascade

Every voice or CLI turn enters a latency- and cost-ordered cascade. Deterministic local paths execute in milliseconds at `$0` before any cloud API is contacted; untrusted inputs are tracked by `LlmTurnPolicy`; and long-running engineering tasks run asynchronously inside kernel-sandboxed worktrees.

```mermaid
flowchart TD
    IN["Voice PTT / Wake / Duplex / CLI (orca-ctl)"] --> ASR["Local Offline ASR (superwhisper transcribe) or Direct Text"]
    ASR --> ROUTINES{"Local $0 Voice Routines (~/.config/orca/routines.toml)"}
    ROUTINES -- "Match (<20 ms, $0)" --> R_EXEC["Sequential Execution (<= 6 steps, 18 allowlisted local tools)"]
    ROUTINES -- "Miss" --> T0{"Tier-0 Fixed Command Router (src/router_t0.rs)"}
    T0 -- "Match (<2 ms, $0)" --> T0_EXEC["Direct Typed Action (ToolOrigin::T0Exact incl. ExplicitOnly)"]
    T0 -- "Miss" --> T05{"Tier-0.5 Fast Decision Gate (gemini-decision-1)"}
    T05 -- "Direct OS Reflex (high conf.)" --> REFLEX["Instant Safe OS Action"]
    T05 -- "Complex / Conversational" --> FLASH["Gemini Flash + 50 Typed Tools (src/gemini.rs)"]
    FLASH --> POLICY["LlmTurnPolicy Taint & RiskClass Guard (src/actions.rs)"]
    POLICY -- "ReadOnly / Safe Tool" --> TOOLS["Desktop / Browser / Vision / Search / Memory / Timers"]
    POLICY -- "delegate_task (plan/execute)" --> GATE{"Execute Mode? (Intent + Edit-Veto + ApprovalOverlay)"}
    GATE -- "Plan (RO) or Approved Execute (RW)" --> HARNESS["Async Multi-Harness (agy / claude / codex) in bwrap + Git Worktree"]
    R_EXEC --> OUT["TTS (Kokoro-82M / Piper) + A2UI Glance/Drawer + SQLite WAL Ledger"]
    T0_EXEC --> OUT
    REFLEX --> OUT
    TOOLS --> OUT
    HARNESS --> OUT
```

### Cascade Guarantees

- **Hot-reloaded Local `$0` Routines (`src/memory.rs`):** Watched by file mtime with `O_NOFOLLOW` and full-ancestor symlink validation. Every step is validated against `ROUTINE_ALLOWED_TOOLS` (`<= 6` steps, `<= 64` routines, `<= 128 KiB`).
- **Strict Tier-0 Isolation:** Ephemeral T0 utterances (e.g., `"what time is it"`, `"mute"`, `"brightness 50%"`) execute locally in `<2 ms`, emit `DiscourseMode::EphemeralT0`, and never disturb the active conversation thread.
- **Multi-Harness Agency (`src/jobs.rs`, `src/harness/`, `src/quota.rs`, `src/worktree.rs`):** Supports `agy`, `claude`, and `codex` with quota-aware `harness: "auto"` routing (`~/.local/state/omarchy/agents/usage/`), kernel `bwrap` sandboxing (`src/harness/sandbox.rs`), isolated git worktrees (`~/.local/state/orca/worktrees/<job-id>`), live step streaming into `ui_state.json`, and 1-click Apply/Discard diff review.

---

## 2. A2UI v1.1 Declarative Surface Protocol

Orca renders rich desktop overlays and cards using a **"Data, Not Code"** declarative surface engine (`src/a2ui.rs` <-> `shell-plugin/orca.presence/Model.js` & `SurfaceRenderer.qml`). No LLM output or web content ever mints UI code or markup directly.

```mermaid
flowchart LR
    BUILDER["Trusted Rust Surface Builder (src/a2ui.rs)"] --> VALIDATE["A2UI v1.1 Validator (13 primitives, depth<=6, count<=64, bidi strip)"]
    VALIDATE --> REG["SurfaceRegistry (128-bit single-use nonce + TTL)"]
    REG --> STATE["Atomic 0600 ui_state.json (~/.local/state/orca/ui_state.json)"]
    STATE --> QS["omarchy-shell Plugin (orca.presence / Quickshell)"]
    QS --> OV["ApprovalOverlay (WlrLayer.Overlay, Enter/2/Esc, 90s TTL)"]
    QS --> GL["GlanceCard (Floating non-focus-stealing, 12s hover-pause)"]
    QS --> DR["Drawer Panel (<= 6 cards + Usage Summary Strip)"]
    OV -- "User clicks / hotkey" --> CTL["orca-ctl ui-action <surface_id> <action_id> <nonce>"]
    DR -- "Action button" --> CTL
    GL -- "copy_button (client-side)" --> WLC["wl-copy (zero daemon roundtrip)"]
    CTL -- "SO_PEERCRED 0600 orca.sock" --> CONSUME["SurfaceRegistry::consume_action (constant-time nonce check + atomic burn)"]
```

### 13 Audited Component Primitives

| Category | Primitives | Security & Layout Bounds |
| --- | --- | --- |
| **Layout** | `card`, `column`, `row`, `divider` | Max tree depth `<= 6`, max total components `<= 64` |
| **Typography & Data** | `text`, `badge`, `key_value`, `code_block` | Rendered strictly with `Text.PlainText`; control chars & Unicode bidi overrides stripped; `code_block <= 4096` chars / `64` lines |
| **v1.1 Rich Metrics & Lists** | `metric_tile`, `progress_bar`, `list_row` | Clamped numeric ranges (`progress_bar.value <= 100`), bounded label/value lengths, typed semantic tone tokens |
| **Actions** | `button`, `copy_button` | `button` dispatches `ui-action` with single-use 128-bit nonce (unique `action_id` and hotkey per surface); `copy_button` allows only `secondary`/`ghost` styles and copies `<= 4096` bytes locally via `wl-copy` |

### Surface Placements & Categories

- **Placements:** `Overlay` (`ApprovalOverlay.qml`, exclusive keyboard grab for execute/browser risk confirmations) and `Drawer` (rendered in `Panel.qml` and optionally mirrored to floating `GlanceCard.qml` via `active_glance`).
- **Categories:** `approval`, `job_diff`, `crash_triage`, `info_card`, `usage_metrics`, `quick_control`, `timer`, `memory`. Singleton categories (`usage_metrics`, `timer`, `memory`) replace prior cards of the same category in the drawer so cards never pile up.
- **Realtime Presence & Audio Meter:** `ui_state.json` is written atomically (`0600`) on state transitions; the live waveform reads a RAM-tmpfs level file (`$XDG_RUNTIME_DIR/orca/level`) updated at ~15 Hz only while listening or speaking.

---

## 3. PipeWire Audio Pipeline & Full-Duplex Barge-In

Orca's audio subsystem (`src/audio.rs`, `src/duplex.rs`, `src/wake.rs`, `src/tts/`) balances sub-second responsiveness with acoustic echo resilience on Linux laptops (including Apple Silicon Asahi Linux DSP pipelines).

```mermaid
flowchart TD
    MIC["PipeWire 16 kHz Mono Capture (pw-record / orca_aec_source)"] --> RING["AudioRingBuffer (500 ms follow-up / 1000 ms wake pre-roll)"]
    MIC --> METER["RAM tmpfs Audio Level ($XDG_RUNTIME_DIR/orca/level, ~15 Hz)"]
    RING --> VAD["Silero VAD v4/v5 ONNX (32 ms frames) + Adaptive RMS Fallback"]
    RING --> OWW["Optional openWakeWord ONNX (80 ms frames, hey_orca.onnx, opt-in)"]
    DUCK["RAII AudioDucker (duck_volume_pct=18, skips j316-convolver & pw-play)"] -. "Active during listen" .-> PW["External PipeWire Playback Streams"]
    VAD --> BARGE{"Speaking-Time Barge-In Gate (barge_in_headset_only=true)"}
    BARGE -- "Built-in Laptop Speakers" --> PAUSE["Pause Voice Barge-In (PTT / Esc & Post-TTS Follow-Up stay active)"]
    BARGE -- "Headset / BT / USB + AEC Active" --> CHECK["650 ms AEC3 Warmup + VAD>=0.85 + RMS>=0.045 + >=380 ms + Self-Echo & <=2 Breaker"]
    CHECK -- "Triggered" --> CANCEL["<2 ms CancellationToken Cut of pw-play + Seamless Pre-Roll Hand-off"]
    TTS["Local Neural TTS (Kokoro-82M FP32 ONNX ~254 ms / Piper Fallback)"] --> PLAY["pw-play (24 kHz, Cancellable)"]
    PLAY -- "Ends" --> DECAY["350 ms Post-TTS Acoustic Decay -> Layer 1 Follow-Up / Conversation Mode"]
```

### Key Audio Design Choices

- **RAII Ref-Counted Ducking:** `AudioDucker` lowers external PipeWire media players during active voice turns (`duck_volume_pct = 18`, clamped `5..=80`), explicitly skips Asahi's `audio_effect.j316-convolver` DSP sink and Orca's own `pw-play` stream, and unconditionally restores original volumes when the guard drops.
- **Convolver-Safe WebRTC AEC:** `orca-ctl audio aec-enable` installs a reversible PipeWire `module-echo-cancel` config (`orca_aec_source`) with `monitor.mode = true` so hardware speaker convolver DSP stays intact.
- **Two-Layer Full-Duplex (`src/duplex.rs`):**
  - *Layer 1 (Post-TTS Follow-Up & Conversation Mode):* Automatically opens an `8 s` listening window (`750 ms` trailing silence endpointing, `500 ms` pre-roll, `max_continuous_turns = 12`) after non-tainted clarifying questions or after every turn in Conversation Mode (`orca-ctl duplex on|off|toggle`).
  - *Layer 2 (Headset-Only Live Barge-In):* Prevents built-in speaker self-echo loops automatically while delivering instant `<2 ms` voice interruption on headphones, Bluetooth, or USB headsets.
- **Local TTS (`src/tts/`):** Kokoro-82M FP32 (`kokoro-v1.0.onnx` + `voices-v1.0.bin`, `intra_threads = 8`) synthesizes short replies in `~254 ms` on Apple M1 Pro (~4x faster than INT8), with automatic INT8 and Piper fallbacks.

---

## 4. Native Messaging MV3 Browser Bridge

Instead of launching Chrome with remote debugging (`--remote-debugging-port`) or exposing CDP globally, Orca uses a least-privilege Manifest V3 extension communicating over Chrome Native Messaging and a UID-verified Unix socket.

```mermaid
flowchart LR
    ORCAD["orcad (src/browser.rs)"] <--> SOCK["$XDG_RUNTIME_DIR/orca/browser.sock (0700 dir, 0600 sock, SO_PEERCRED, NDJSON <=4 MiB)"]
    SOCK <--> HOST["orca-browser-host (src/bin/orca-browser-host.rs, 100 ms..2 s reconnect backoff)"]
    HOST <--> STDIO["Chrome Native Messaging stdio (4-byte length prefix + UTF-8 JSON <=512 KiB)"]
    STDIO <--> BG["MV3 Service Worker (background.js, ID impkpchfibifmcehmadlbcgchiaccean)"]
    BG <--> CS["Isolated-World Content Script (content_snapshot.js, WeakMap handles, Shadow DOM badges)"]
```

### Capabilities & Protocol Highlights

- **9 Typed Browser Tools:** `browser_list_tabs`, `browser_read_page`, `browser_navigate`, `browser_act`, `browser_badges`, `browser_copy_page`, `browser_switch_tab`, `browser_media` (YouTube `#movie_player` + HTML5 `<video>`/`<audio>` play/pause/mute/volume/seek/rate), and `browser_tab_control` (back/forward/reload/close/pin/duplicate).
- **`jev-ultrafast` Goal Loop:** Uses `gemini-decision-1` (zero output tokens on click/scroll/select/wait/done/blocked), pure-Rust SHA-256 semantic snapshot fingerprinting, stale-snapshot recovery (`<= 3` retries), loop guards (`<= 3` unchanged steps), low-res visual safety verification on high-risk actions, Polkit-style `ApprovalOverlay` gating (`approval_threshold = 0.50`), and automatic hard-abort on prompt injection (`injection_threshold = 0.60`).

---

## 5. Discourse, SQLite WAL Ledger & Usage Metrics

- **Discourse `SessionService` (`src/discourse.rs`):** Replaces blunt multi-minute rolling history with per-turn classification (`new_topic`, `continue_thread`, `job_followup`, `ephemeral_t0`), strict T0 isolation, `120 s` thread idle expiration, `45 s` clarifying-question follow-up window, `90 s` recent-job follow-up window, and compact 1-line `<prior_context>` hints across topic shifts.
- **SQLite WAL Telemetry Ledger (`src/ledger.rs`):** Stored at `~/.local/state/orca/ledger.db` (`0700` dir / `0600` file, bundled SQLite via `rusqlite`). Persists:
  - `turns` — per-turn route, trigger mode, discourse metadata, stage latencies, tool calls, token counts, and `mark-bad` feedback flags.
  - `api_usage` — granular cloud API events (`gemini_flash`, `gemini_decision`, `web_search`, `screen_inspect`, `crash_triage`).
  - `memories` — up to `200` private personal memory records (`<= 400` chars each, optional pinning, unambiguous deletion requiring `>= 3` chars for non-exact matches).
  - `jobs` — delegated background job lifecycle, harness, workdir/worktree metadata, and summaries.
- **Usage Metrics Intelligence (`src/metrics.rs`):** Deterministic analytics computing exact nearest-rank `p50`/`p95` stage percentiles, deduplicated T0.5/cloud token counts (preventing double-counting between `turns` and `api_usage`), configurable `UsagePricing` USD estimation, top tools, and reflex promotion candidates (`>= 3` repeated non-T0 utterances, stripping sensitive tools under `privacy_mode`). Drives `orca-ctl usage [--days 1|7|30|all] [--card] [--json]`, spoken summaries, and the Drawer `usage_summary` strip.

---

## 6. Source Module Map

| Path | Responsibility |
| --- | --- |
| `src/main.rs` | `orcad` daemon event loop, IPC dispatcher, turn orchestration, Hyprland `orca_active` submap lifecycle |
| `src/bin/orca-ctl.rs` | `<2 ms` Unix socket CLI controller with offline SQLite fallback |
| `src/bin/orca-browser-host.rs` | Chrome/Brave Native Messaging stdio <-> `browser.sock` bridge |
| `src/router_t0.rs` | `<2 ms` deterministic Tier-0 fixed command router |
| `src/memory.rs` | Local `$0` voice routines (`routines.toml`), `<user_memory>` formatting, async `TimerManager` |
| `src/decisions.rs` | Tier-0.5 `gemini-decision-1` fast reflex, discourse refinement, edit-veto, and crash/browser scoring |
| `src/gemini.rs` | Persistent HTTP/2 Gemini Flash client and tool-calling loop |
| `src/actions.rs` | 53-tool registry, `RiskClass` enforcement, `LlmTurnPolicy` taint state machine |
| `src/os_tools.rs` / `src/vision.rs` | Typed OS/Hyprland/PipeWire/Bluetooth/Omarchy/git tools, `screen_inspect`, `web_search` |
| `src/a2ui.rs` / `src/ui_state.rs` | A2UI v1.1 declarative surface engine, 128-bit nonce `SurfaceRegistry`, atomic `ui_state.json` writer |
| `src/audio.rs` / `src/duplex.rs` / `src/wake.rs` / `src/tts/` | PipeWire capture/playback, RAII ducking, WebRTC AEC helpers, Full-Duplex barge-in, Silero VAD, openWakeWord, Kokoro/Piper TTS |
| `src/browser.rs` / `extension/orca-browser-bridge/` | Zero-CDP Native Messaging bridge, `jev-ultrafast` goal loop, MV3 extension |
| `src/jobs.rs` / `src/harness/` / `src/worktree.rs` / `src/quota.rs` | Async multi-harness delegation, kernel `bwrap` worker sandbox, isolated git worktrees, quota routing |
| `src/discourse.rs` / `src/ledger.rs` / `src/metrics.rs` / `src/events.rs` | Discourse `SessionService`, SQLite WAL ledger & dataset export, usage analytics, crash triage |
| `shell-plugin/orca.presence/` | Native `omarchy-shell` Quickshell plugin (Bar orb, ambient pill, `GlanceCard`, `ApprovalOverlay`, Drawer) |
