# Orca Architecture

Orca (`v0.4.0`) is a local-first voice assistant split into three minimal Rust binaries (`orcad`, `orca-ctl`, `orca-browser-host`), a declarative 3-tab Quickshell UI plugin (`shell-plugin/orca.presence/`), and a zero-dependency Chromium/Brave Manifest V3 extension (`extension/orca-browser-bridge/`).

---

## 1. Cognitive Cascade & Plug-in Brain

Every voice or CLI turn enters a latency- and cost-ordered cascade. Deterministic local paths execute in milliseconds at `$0` before any cloud API is contacted; an optional split decision gate handles fast reflex routing and safety checks; multi-provider cloud or local LLM turns run through a single provider-agnostic `BrainOrchestrator` backed by `LlmTurnPolicy`; local file/memory lookup combines SQLite FTS5 with optional `0 MiB`-idle local ONNX embeddings; and long-running engineering tasks run asynchronously inside kernel-sandboxed worktrees.

```mermaid
flowchart TD
    IN["Voice PTT / Wake / Duplex / CLI (orca-ctl)"] --> ASR["Local Offline ASR (superwhisper transcribe) or Direct Text"]
    ASR --> ROUTINES{"Local $0 Voice Routines (~/.config/orca/routines.toml)"}
    ROUTINES -- "Match (<20 ms, $0)" --> R_EXEC["Sequential Execution (<= 6 steps, 18 allowlisted local tools)"]
    ROUTINES -- "Miss" --> T0{"Tier-0 Fixed Command Router (src/router_t0.rs)"}
    T0 -- "Match (<2 ms, $0)" --> T0_EXEC["Direct Typed Action (ToolOrigin::T0Exact incl. ExplicitOnly)"]
    T0 -- "Miss" --> T05{"Optional Tier-0.5 TurnGate (src/decisions.rs)"}
    T05 -- "Direct OS Reflex (high conf.)" --> REFLEX["Instant Safe OS Action"]
    T05 -- "Complex / Conversational / Unavailable" --> BRAIN["BrainOrchestrator + 55 LLM-Eligible Tools (src/brain/)"]
    BRAIN --> POLICY["LlmTurnPolicy Taint, RiskClass & Ordinal Pinning (src/actions.rs)"]
    POLICY -- "ReadOnly / Safe Tool" --> TOOLS["Desktop / Multi-Monitor / Files / Hybrid Memory / Browser / Vision / Timers"]
    POLICY -- "delegate_task (plan/execute)" --> GATE{"Execute Mode? (Intent + Edit-Veto + ApprovalOverlay)"}
    GATE -- "Plan (RO) or Approved Execute (RW)" --> HARNESS["Async Multi-Harness (agy / claude / codex) in bwrap + pasta + Git Worktree"]
    R_EXEC --> OUT["TTS (Kokoro-82M / Piper) + Presence Glow/Chimes + A2UI / 3-Tab Drawer + SQLite WAL Ledger"]
    T0_EXEC --> OUT
    REFLEX --> OUT
    TOOLS --> OUT
    HARNESS --> OUT
```

### Plug-in Brain Layer (`src/brain/`)

Orca decouples turn orchestration from wire transports behind `Arc<dyn BrainProvider>` while retaining `src/gemini.rs` as a zero-breaking compatibility re-export shim for legacy `crate::gemini::*` callers:

- **`src/brain/mod.rs` (`BrainProvider`, HTTP Factory & Config Builder):** Defines the `BrainProvider` trait (`stream_round`, `generate_text`, `generate_json`, `describe_image`, `web_search`, `validate_model`), a shared hardened HTTP/2 client factory (`build_provider_http_client`, `validate_provider_base_url`) enforcing `reqwest::redirect::Policy::none()`, `set_sensitive(true)` API key headers, `4 MiB` SSE/HTTP response caps, pre-delta transient `429`/`5xx` retries with jitter and `Retry-After` capping, and non-loopback `https://` across every provider (as well as `DecisionClient` and `src/vision.rs`; allowing `http://` strictly for loopback hosts with `no_proxy()`), and `build_brain_from_config` selecting the active backend from `[brain]` with seamless `[gemini]` fallback. Live IPC/CLI/Drawer brain switching (`brain_status`, `set_brain`) hot-swaps the active `BrainProvider`, `BrainOrchestrator`, `ActionExecutor`, and browser fallback without restarting `orcad`, while surgically persisting `[brain]` atomically (`0600`) and stripping stale cross-provider keys.
- **`src/brain/types.rs`:** Canonical provider-agnostic wire and telemetry types (`BrainRoundRequest`, `BrainRoundMessage`, `BrainRoundOutput`, `BrainToolCall`, `BrainToolResult`, `BrainCapabilities`, `CachingMode`, `BrainUsage`, `BrainStopReason`, and `BrainError` with `GeminiError` compatibility aliases in `src/brain/` and `src/gemini.rs`).
- **`src/brain/orchestrator.rs` (`BrainOrchestrator`):** Single shared multi-round tool orchestrator owning sliding `ConversationHistory`, streaming `SentenceSplitter`, and safety invariants across all providers:
  - **ADR-085 Lossless Within-Turn Replay:** Preserves provider-native assistant payloads across tool rounds verbatim (Gemini `thoughtSignature`, Anthropic `thinking`/`redacted_thinking` blocks, OpenAI `reasoning.encrypted_content`).
  - **Hard Stops & Mid-Tool Cancellation Hygiene:** Halts the tool loop immediately on refusal, `MaxTokens` truncation, context-window exhaustion, malformed tool calls, or other abnormal tool-bearing rounds; `ensure_matched_tool_results` synthesizes `"Cancelled by user"` (`ok: false`) entries for interrupted tool batches so strict providers never see orphaned `tool_use` blocks.
  - **Capability-Gated Startup Tool Filtering:** `filter_tools_for_capabilities` omits `screen_inspect` when `!vision` and `web_search` when `!native_web_search` while keeping deterministic tool order so prompt-cache prefixes stay stable.
  - **Three Anti-Hallucination Guards:** `guard_unminted_approval_reply` (prevents fabricated approval-overlay claims without false-triggering on benign `GlanceCard` replies), `guard_failed_browser_act_reply`, and `guard_failed_file_open_reply`.
  - **Playback-Time Heard-Only Barge-In History:** `join_heard_sentences` and `PendingInterruptionContext` record only what actually played through PipeWire on barge-in or `Escape`, preserving executed tool records and passing interruption context cleanly without injecting bracket markers into assistant text.
- **Concrete Backends:**
  - **`src/brain/gemini.rs` (`GeminiProvider`):** `gemini-3.5-flash-lite` default, implicit prompt caching with `cachedContentTokenCount` accounting, `finishReason` hardening, native Google Search grounding, multimodal vision, and lossless `thoughtSignature` replay.
  - **`src/brain/anthropic.rs` (`AnthropicProvider`):** Anthropic Messages API (`anthropic-version: 2026-10-21`) for **Claude 5.5** — `claude-haiku-5-5` fast default (`thinking: disabled`), `claude-sonnet-5-5` (`between_tools` thinking replay), and `claude-opus-5-5` (`adaptive` thinking, default `output_config.effort = "low"`), with ephemeral prompt caching over the static system + 55-tool prefix, native `web_search_20250305` billing & citations, base64 vision, model-aware effort validation, and least-privilege workspace-scoped keys (explicit `anthropic_workspace_id` opt-in only; no silent `/v1/organizations/workspaces` discovery).
  - **`src/brain/openai.rs` (`OpenAiResponsesProvider` & `OpenAiCompatProvider`):**
    - `OpenAiResponsesProvider`: `POST /v1/responses`, `gpt-6-luna` default, stateless Zero Data Retention (`store: false`) with `include: ["reasoning.encrypted_content"]`, automatic prompt caching, built-in `web_search` + citations, `input_image` vision, and strict `text.format` structured JSON.
    - `OpenAiCompatProvider`: `POST /v1/chat/completions` for local loopback (Ollama, LM Studio, vLLM, llama.cpp) and remote gateways (OpenRouter, Groq, etc.), stripping `ollama/` and `local/` prefixes on the wire, falling back cleanly on `stream_options` HTTP 400, terminating streams immediately on `[DONE]` over keep-alive connections, and never inheriting `OPENAI_API_KEY` unless explicitly configured via `[brain].api_key_env`.

### Split Decision Traits (`src/decisions.rs`)

Decision gating is split into two orthogonal traits implemented by `DecisionClient` (`gemini-decision-1`):

- **`TurnGate`:** Covers turn gating only (`evaluate_turn_cancellable`: natural-phrasing OS reflex routing, discourse refinement, and edit-veto), requiring zero browser, screenshot, or crash-triage stubs for future local System-1 classifiers.
- **`AuxiliaryDecisionGate`:** Covers independently degradable auxiliary paths (`evaluate_browser_step`, `evaluate_screenshot_safety`, `evaluate_crash`). When unavailable (for example, running Claude, OpenAI, or a local brain without `GEMINI_API_KEY`), `browser_act` degrades cleanly to `evaluate_browser_step_via_brain_json` in `src/browser.rs` (strict-JSON schema on the active `BrainProvider`, keeping `recent_actions` and snapshot text sanitized inside `<untrusted_page>` and enforcing all deterministic injection, approval, and allowlist guards).

### Cascade Guarantees

- **Declarative `TOOL_REGISTRY` — 58 Declared Tools (55 LLM-Eligible, 3 Explicit-Only Excluded):** `src/actions.rs` unifies all 58 tools in a single declarative `TOOL_REGISTRY` (`ToolRegistryEntry` with name, `RiskClass`, LLM eligibility, privacy sensitivity, JSON schema builder, argument validator, and backend/taint metadata), exposing 55 `ReadOnly`/`Safe` tools to `BrainOrchestrator`, excluding `window_close_active`, `system_lock`, and `system_suspend` from all LLM schemas (enforced only via `ToolOrigin::T0Exact`), and failing closed on unknown tool names.
- **Hot-reloaded Local `$0` Routines (`src/memory.rs`):** Watched by file mtime with `O_NOFOLLOW` and full-ancestor symlink validation. Every step is validated against `ROUTINE_ALLOWED_TOOLS` (`<= 6` steps, `<= 64` routines, `<= 128 KiB`).
- **Strict Tier-0 Isolation:** Ephemeral T0 utterances (e.g., `"what time is it"`, `"mute"`, `"brightness 50%"`) execute locally in `<2 ms`, emit `DiscourseMode::EphemeralT0`, and never disturb the active conversation thread.
- **Deterministic Ordinal `file_open` Pinning & Failed-Open Guard (`src/actions.rs`, `src/brain/orchestrator.rs`):** On metadata-only `file_find` results, Rust deterministically parses explicit single ordinals (`"first"`, `"second"`, `"last"`) from `user_transcript` (rejecting temporal phrases like `"last week"`, negations, directories, and multi-ordinals) and pins at-most-once open permission to that exact `display_path`. Snippet-tainted results stay strictly blocked. `guard_failed_file_open_reply` prevents optimistic `"Opening..."` hallucinations whenever `file_open` is denied or fails.
- **Multi-Harness Agency, `orca::proc` & `orca-ctl exec-session` (`src/proc.rs`, `src/jobs.rs`, `src/harness/`, `src/quota.rs`, `src/worktree.rs`):** Supports `agy`, `claude`, and `codex` with quota-aware `harness: "auto"` routing, kernel `bwrap` (`--unshare-user --uid 0 --gid 0 --unshare-net --info-fd --block-fd --unshare-pid --unshare-ipc --unshare-uts`, ephemeral `--tmp-overlay` on `~/.claude`/`~/.codex`/`~/.gemini`, isolated `0700` per-job `SessionStaging` read/write quarantine with `--tmpfs`/`/dev/null` cross-session/daemon masking, workdir-derived `encode_claude_project_slug` enforcement, and forged-ID-checked create-only copy-back, `--ro-bind` `<workdir>/.git` in no-worktree `Execute`, fail-closed `Execute` when `bwrap` is unavailable or lacks `--tmp-overlay` `< 0.9`) + `NoNewPrivileges`-safe PID-attached `/usr/bin/pasta` loopback isolation (`PastaNetGuard`) + transient `systemd-run --user --scope` OOM cgroups, isolated git worktrees (`~/.local/state/orca/worktrees/<job-id>`, `30 s` process-group timeouts on `git` commands, non-empty restart worktrees preserved as `pending_review`), live step streaming into `ui_state.json`, 1-click Apply/Discard diff review, centralized `orca::proc` child env scrubbing across all daemon subprocesses (plus broader worker credential scrubbing), and an internal argv-only `orca-ctl exec-session` wrapper for Activity-tab **Open** terminal handoffs (loading only opted-in harness keys from `~/.config/orca/env` in memory while preserving interactive terminal env).

---

## 2. A2UI v1.1 Declarative Surface Protocol, Presence Glow & 3-Tab Drawer

Orca renders rich desktop overlays, ambient presence cues, and cards using a **"Data, Not Code"** declarative surface engine (`src/a2ui.rs` <-> `shell-plugin/orca.presence/Model.js`, `Panel.qml`, `SurfaceRenderer.qml`). No LLM output or web content ever mints UI code or markup directly.

```mermaid
flowchart LR
    BUILDER["Trusted Rust Surface Builder (src/a2ui.rs)"] --> VALIDATE["A2UI v1.1 Validator (13 primitives, depth<=6, count<=64, bidi strip)"]
    VALIDATE --> REG["SurfaceRegistry (128-bit single-use nonce + TTL)"]
    REG --> STATE["Atomic 0600 ui_state.json (~/.local/state/orca/ui_state.json)"]
    STATE --> QS["omarchy-shell Plugin (orca.presence / Quickshell)"]
    QS --> PILL["OverlayPill + Pill Halo / Opt-In AmbientGlow (0% idle GPU/CPU)"]
    QS --> OV["ApprovalOverlay (WlrLayer.Overlay, Enter/2/Esc, 90s TTL)"]
    QS --> GL["GlanceCard (Floating non-focus-stealing, 12s/20s hover-pause)"]
    QS --> DR["3-Tab Drawer Panel (Now | Activity | System)"]
    OV -- "User clicks / hotkey" --> CTL["orca-ctl ui-action <surface_id> <action_id> <nonce>"]
    DR -- "Action button" --> CTL
    GL -- "copy_button (client-side)" --> WLC["wl-copy (zero daemon roundtrip)"]
    CTL -- "SO_PEERCRED 0600 orca.sock (IPC v1)" --> CONSUME["SurfaceRegistry::consume_action (constant-time nonce check + atomic burn)"]
```

### Theme-Aware Presence Layer (`OverlayPill.qml`, `AmbientGlow.qml`)

Configured via `[ui].glow_mode = "pill" | "edge" | "off"` (`"pill"` default), synchronized through `ui_state.json`, and switchable live without restart via `glow_status`/`set_glow_mode` IPC, `orca-ctl glow status|set <mode>|cycle`, or the Drawer's **System** tab 3-way selector (with atomic `0600` surgical config persistence):

- **`"pill"` (Default):** Renders a subtle Omarchy-accent halo behind `OverlayPill.qml` that tracks active audio levels while listening or speaking and uses a static opacity when `Style.reduceMotion` is enabled.
- **`"edge"` (Opt-In):** Mounts `AmbientGlow.qml` as a click-through `WlrLayer.Overlay` window (`WlrKeyboardFocus.None`, empty `Region {}` input mask) rendering four non-overlapping mitered trapezoid perimeter gradients tinted with `Commons.Color.accent`, degrading to a static `2 px` top accent hairline under `Style.reduceMotion`.
- **Zero Idle Cost:** Both surfaces stay completely unmapped whenever Orca is idle (`0%` idle GPU/CPU).

### 3-Tab `omarchy-shell` Drawer (`Panel.qml`)

To keep the 424 px `KeyboardPanel` drawer crisp and scannable without stacking telemetry above live actions, `Panel.qml` partitions presence into three instant keyboard-navigable tabs (switching automatically to `Now` whenever a new card arrives):

1. **`Now` (`1`):** Live voice transcript/state, interactive A2UI surfaces (`FileResults`, `FilePreview`, `FileIndexStatus`, `MemoryList`, `UsageMetrics`, `Timers`, `CrashTriage`, `JobDiff`, `QuickControl`), compact active thread chip (`New Topic`), active-jobs glance link, or a serene empty idle prompt.
2. **`Activity` (`2`):** Delegated background jobs (live elapsed timers, status pills, `Open` / `Cancel`) and expandable recent conversation turn history (`Copy`, `Ask Again`, `Flag Bad`, tool tags).
3. **`System` (`3`):** Compact grouped cards for **Voice & Presence** (engine summary, browser bridge dot, `Wake` / `Conversation` toggles, AEC3 badge, live keyboard-navigable **Brain Switcher** exposing zero API keys to QML, and 3-way **Presence Glow** `Pill | Edge | Off` selector), **Local File Index** (`file_index_summary` live status dot + `Details` trigger [`f`]), and **Usage & Telemetry** (`p50 TTFA`, `Local T0 %`, turns, today summary, `Usage` trigger [`u`]).

### 13 Audited Component Primitives

| Category | Primitives | Security & Layout Bounds |
| --- | --- | --- |
| **Layout** | `card`, `column`, `row`, `divider` | Max tree depth `<= 6`, max total components `<= 64` |
| **Typography & Data** | `text`, `badge`, `key_value`, `code_block` | Rendered strictly with `PlainText` (`Text.PlainText`); control chars & Unicode bidi overrides stripped; `code_block <= 4096` chars / `64` lines |
| **v1.1 Rich Metrics & Lists** | `metric_tile`, `progress_bar`, `list_row` | Clamped numeric ranges (`progress_bar.value <= 100`), bounded label/value lengths, typed semantic tone tokens |
| **Actions** | `button`, `copy_button` | `button` dispatches `ui-action` with single-use 128-bit nonce (unique `action_id` and hotkey per surface); `copy_button` allows only `secondary`/`ghost` styles and copies `<= 4096` bytes locally via `wl-copy` |

---

## 3. Local File Index, Hybrid Memory & Optional Local ONNX Embeddings

Orca pairs local-first file discovery (`src/files.rs`) with hybrid episodic/entity-graph memory (`src/ledger.rs`, `src/memory.rs`) and an optional zero-RAM-idle dense semantic embedding engine (`src/embed.rs`) with zero new Cargo crates.

```mermaid
flowchart TD
    ROOTS["Allowlisted User Roots (~/Documents, Downloads, Desktop, Videos, Music, Pictures, Work)"] --> WALK["Bounded Walker (O_NOFOLLOW | O_NONBLOCK, Repo/SDK Stop, .orcaignore, statfs FUSE/NFS skip)"]
    WALK --> PDF["bwrap pdftotext (--unshare-net --unshare-pid, 512 MiB RLIMIT_AS, 2s timeout)"]
    WALK --> INOTIFY["Scoped Linux inotify Watcher (<= 4096 watches, 350 ms debounce, 200/s breaker)"]
    PDF --> FDB["0600 file_index.db (SQLite WAL, secure_delete=ON, FTS5 unicode61 + f16 BLOBs)"]
    INOTIFY --> FDB
    LDB["0600 ledger.db (memories_fts, turns_fts, temporal entities/edges + f16 BLOBs)"]
    EMBED["Optional OnnxEmbedder (src/embed.rs: Pure-Rust WordPiece + bge-small-en-v1.5 INT8, 0 MiB idle -> 300s auto-unload)"]
    FDB --> RRF["Reciprocal Rank Fusion (rrf_fuse, k=60) / Graceful Pure-FTS5 Fallback"]
    LDB --> RRF
    EMBED -. "Optional dense cosine (f16 BLOBs)" .-> RRF
    RRF --> SURFACES["FileResults / FileIndexStatus / FilePreview Cards & Query-Conditioned <user_memory>"]
```

### Local File Index (`src/files.rs`)

- **Allowlist-First Classification:** Indexes only user-facing artifacts (`document`, `video`, `audio`, `image`, `archive`) plus top-level repo/project `folder` landmarks. Stops traversal cold at SDK/repo boundaries (`node_modules`, `target`, `.git`, high non-artifact fan-out `>= 500`) and honors `.orcaignore` and `CACHEDIR.TAG`.
- **Sandboxed Extraction & Safe Open:** Plaintext snippet reads are capped at `16 KiB` (`O_NOFOLLOW | O_NONBLOCK`); PDFs (`<= 50 MiB`) extract text strictly inside `bwrap` `pdftotext` (`--unshare-net --unshare-pid`, `512 MiB` `RLIMIT_AS`, `2 s` timeout, `32 KiB` stdout cap, never unsandboxed). Native open (`file_open`) rejects executables, scripts, `.svg`, `.desktop` launchers (`Terminal=true`), `+x` permissions, and ELF/`#!` headers, launching via typed argv arrays.
- **Live Non-Blocking Progress:** `FileIndex::status()` exposes aggregate per-root counts (`FileIndexStatus` -> `ui_state.json` `file_index_summary` + `FileIndexStatus` A2UI card) with zero filenames exposed and non-blocking snapshots mid-scan.

### Optional Local ONNX Embeddings (`src/embed.rs`)

- **Zero External Tokenizer Crates:** Pure-Rust BERT WordPiece tokenizer (`WordPieceTokenizer`) with `O_NOFOLLOW | O_NONBLOCK` vocab loading (`<= 4 MiB`), control/bidi stripping, Unicode punctuation splitting, greedy `##` subwords, and `[CLS] ... [SEP]` encoding (`max_seq_len = 256`).
- **Compact `f16` Vector Storage & RRF:** Exact IEEE-754 binary16 codec (`encode_f16_le` / `decode_f16_le` / zero-allocation `dot_f32_f16_le`) stores 384-dim vectors in `768 bytes` per SQLite BLOB row, paired with pure-Rust SHA-256 content fingerprinting (`content_hash_hex`) and deterministic weighted Reciprocal Rank Fusion (`rrf_fuse`, `k = 60.0`).
- **Zero-RAM Idle Guarantee:** `OnnxEmbedder::new` never initializes ONNX Runtime until the first query/indexing call; `spawn_idle_reaper` checks every `30 s` and drops the loaded session after `idle_unload_secs = 300` (`5 min`) with glibc `malloc_trim(0)`. Installed opt-in via `orca-ctl download-models --embed` (HTTPS-only, `<= 100 MiB` cap, streaming SHA-256 verification, exclusive `0600` temp file + atomic rename); absent models degrade cleanly to pure SQLite FTS5.

### Hybrid Memory, Episodic Recall & Temporal OS Entity Graph (`src/ledger.rs`, `src/memory.rs`)

- **`memories_fts` + `turns_fts` (`unicode61`):** Transactionally synced with memory saves/forgets, substantive non-tainted turns (skipping `t0_fixed`, cancelled, and `[REDACTED]` records), and retention purges, using injection-safe FTS5 query quoting (`build_safe_fts5_match`) with substring fallback.
- **Temporal OS Entity Graph (`entities` + `edges`):** Caps at `1000` nodes with `PRAGMA foreign_keys = ON`. `upsert_edge` records temporal superseding (`valid_to = now` on replaced active `(src_id, rel)` edges without deleting history), while `sync_work_project_entities` deterministically maps depth-1 project landmarks (`Cargo.toml`, `package.json`, `pyproject.toml`, `go.mod`, `CMakeLists.txt`) without following symlinks.
- **Query-Conditioned Prompt Budgeting (`src/memory.rs`):** `format_query_conditioned_memory_for_prompt` stays within `1000` chars (~40% pinned, ~45% query-relevant memories, ~15% active `[graph]` facts with slack rollover), escaping delimiters and short-circuiting cleanly under `privacy_mode`.

---

## 4. PipeWire Audio Pipeline, Warm Chimes & Full-Duplex Barge-In

Orca's audio subsystem (`src/audio.rs`, `src/duplex.rs`, `src/wake.rs`, `src/tts/`) balances sub-second responsiveness with acoustic echo resilience on Linux laptops (including Apple Silicon Asahi Linux DSP pipelines).

```mermaid
flowchart TD
    MIC["PipeWire 16 kHz Mono Capture (pw-record / orca_aec_source)"] --> RING["AudioRingBuffer (500 ms follow-up / 1000 ms wake pre-roll)"]
    MIC --> METER["RAM tmpfs Audio Level ($XDG_RUNTIME_DIR/orca/level, ~15 Hz)"]
    RING --> VAD["Silero VAD v4/v5 ONNX (32 ms frames) + Adaptive RMS Fallback"]
    RING --> OWW["Optional openWakeWord ONNX (80 ms frames, hey_orca.onnx, opt-in)"]
    DUCK["Resilient RAII AudioDucker (duck_volume_pct=18, skips j316-convolver & pw-play)"] -. "Active during listen" .-> PW["External PipeWire Playback Streams"]
    VAD --> BARGE{"Speaking-Time Barge-In Gate (barge_in_headset_only=true)"}
    BARGE -- "Built-in Laptop Speakers" --> PAUSE["Pause Voice Barge-In (PTT / Esc & Post-TTS Follow-Up stay active)"]
    BARGE -- "Headset / BT / USB + AEC Active" --> CHECK["650 ms AEC3 Warmup + VAD>=0.85 + RMS>=0.045 + >=380 ms + Self-Echo & <=2 Breaker"]
    CHECK -- "Triggered" --> CANCEL["<2 ms CancellationToken Cut of pw-play + Heard-Only History Truncation"]
    CHIME["Warm Harmonic Chimes (25 ms lead-in, [audio].chime_volume, Cancel/ApprovalPrompt)"] --> PLAY["pw-play (24 kHz, Cancellable)"]
    TTS["Local Neural TTS (Kokoro-82M FP32 ONNX ~254 ms / Piper Fallback)"] --> PLAY
    PLAY -- "Ends" --> DECAY["350 ms Post-TTS Acoustic Decay -> Layer 1 Follow-Up / Conversation Mode"]
```

### Key Audio Design Choices

- **Warm Harmonic Chimes (`src/audio.rs`):** Synthesized start, stop, subtle `Cancel`, and `ApprovalPrompt` cues using warm harmonic partials with a `25 ms` silent lead-in (`CHIME_LEAD_IN_MS = 25`) verified click-free through PipeWire convolver DSP. Gain scales via `[audio].chime_volume` (`0.0..=1.0`, default `0.65`, muted below threshold) and active chimes are cancelled automatically before TTS playback so cues never overlap speech.
- **Playback-Time Heard-Only Barge-In History (`src/tts/mod.rs`, `src/brain/orchestrator.rs`):** Tracks per-sentence playback completion against actual elapsed PipeWire playback time (accounting for pipe buffering, multi-round underrun gaps, and output latency). On voice barge-in or `Escape`, conversation history retains only the sentences the user actually heard, preserves executed tool records, and passes interruption context via `PendingInterruptionContext` with zero bracket markers injected into assistant text.
- **Resilient RAII Ref-Counted Ducking:** `AudioDucker` lowers external PipeWire media players during active voice turns (`duck_volume_pct = 18`, clamped `5..=80`), explicitly skips Asahi's `audio_effect.j316-convolver` DSP sink and Orca's own `pw-play` stream, restores original volumes reliably on `Drop`, and heals WirePlumber-persisted ducked streams via event-driven `pactl subscribe`.
- **Convolver-Safe WebRTC AEC:** `orca-ctl audio aec-enable` installs a reversible PipeWire `module-echo-cancel` config (`orca_aec_source`) with `monitor.mode = true` so hardware speaker convolver DSP stays intact.
- **Two-Layer Full-Duplex (`src/duplex.rs`):** Layer 1 opens an `8 s` post-TTS listening window (`750 ms` trailing silence endpointing, `500 ms` pre-roll, `max_continuous_turns = 12`); Layer 2 provides `<2 ms` headset-only live barge-in while eliminating built-in speaker self-echo loops.
- **Local TTS (`src/tts/`):** Kokoro-82M FP32 (`kokoro-v1.0.onnx` + `voices-v1.0.bin`, `intra_threads = 8`) synthesizes short replies in `~254 ms` on Apple M1 Pro (~4x faster than INT8), lazily loaded and auto-unloaded after `idle_unload_secs = 300`, with automatic INT8 and Piper fallbacks.

---

## 5. Native Messaging MV3 Browser Bridge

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
- **Gmail / SPA Resilience:** Snapshot prioritization guarantees bottom-of-body `role="dialog"` modals (such as Gmail Compose on 200+ row inboxes) are never evicted by the action cap, while navigation waits resolve committed SPA hosts cleanly without false timeout failures.
- **Goal Loop & Strict-JSON Fallback:** Uses `AuxiliaryDecisionGate` (`gemini-decision-1`, zero output tokens on click/scroll/select/wait/done/blocked) when available, and falls back seamlessly to `evaluate_browser_step_via_brain_json` on the active `BrainProvider` when `AuxiliaryDecisionGate` is unavailable — keeping `recent_actions` and snapshot text sanitized inside `<untrusted_page>` while preserving pure-Rust SHA-256 semantic snapshot fingerprinting, stale-snapshot recovery (`<= 3` retries), loop guards (`<= 3` unchanged steps), deterministic high-risk page/form inspection, Polkit-style `ApprovalOverlay` gating (`approval_threshold = 0.50`), and hard-abort on prompt injection (`injection_threshold = 0.60`).

---

## 6. Discourse, SQLite WAL Ledger, Cache-Aware Pricing & Evaluation

- **Discourse `SessionService` (`src/discourse.rs`):** Per-turn classification (`new_topic`, `continue_thread`, `job_followup`, `ephemeral_t0`), strict T0 isolation, `120 s` thread idle expiration, `45 s` clarifying-question follow-up window, `90 s` recent-job follow-up window, and compact 1-line `<prior_context>` hints across topic shifts.
- **SQLite WAL Telemetry Ledger (`src/ledger.rs`):** Stored at `~/.local/state/orca/ledger.db` (`0700` dir / `0600` file, `PRAGMA secure_delete = ON`, transactional `PRAGMA user_version` migrations). Persists `turns` (including `RouteKind::Brain` with transparent aggregation across both `'brain'` and legacy `'gemini_flash'` rows, plus `cache_read_tokens`, `cache_creation_tokens`, and `web_search_requests`) + `turns_fts`, `api_usage`, `memories` + `memories_fts`, temporal `entities`/`edges`, optional `f16` vector embeddings, and `jobs`, with end-of-turn ledger/usage writes offloaded via `spawn_blocking`.
- **Per-Model Cache-Aware Pricing & Telemetry (`src/metrics.rs`):** Exact nearest-rank `p50`/`p95` stage percentiles, deduplicated T0.5/brain token accounting, exact model-family cache-aware USD estimation (handling Anthropic's uncached `input_tokens` separately from Gemini/OpenAI inclusive `prompt_tokens`, `$0` local `ollama/*`/`local/*`, native web search surcharges, explicit `gemini_flash_*` pricing fields with legacy `flash_*` serde aliases, and configurable `[usage.pricing_overrides]`), top tools, and reflex promotion candidates.
- **Diagnostics (`orca-ctl doctor`):** Read-only CLI check (`orca-ctl doctor [--json]`) validating `config.toml` (including `[brain].effort` compatibility and non-fatal unknown key warnings), `~/.config/orca/env` syntax (`export`-line rejection by line number and variable name only) and `0600` permissions without ever logging or printing secret values, and `bwrap` (including `--tmp-overlay`) / `pasta` sandbox availability.
- **Multi-Run Brain Evaluation Harness (`tests/brain_eval.rs`):** Zero-side-effect `pass^3` simulated-tool evaluation and prompt-injection taint verification exercising all 55 LLM-eligible tools, real `BrainOrchestrator`, real `LlmTurnPolicy`, and production `UsagePricing` across all 4 providers: Gemini, Anthropic Claude 5.5 (including live/offline `claude-sonnet-5-5` `between_tools` two-round thinking replay), OpenAI Responses, and `OpenAiCompatProvider`.

---

## 7. Source Module Map

| Path | Responsibility |
| --- | --- |
| `src/main.rs` | Thin `orcad` entry point (`1,342` lines): CLI parsing, startup initialization, event loop, Hyprland `orca_active` submap lifecycle, and graceful shutdown wiring delegating into `src/daemon/` |
| `src/daemon/` | Modular `orcad` daemon internals: `state.rs` (`DaemonState` grouped into `VoiceState`, `BrainState`, `UiSurfaceState`, `StorageState`, `DelegationState`), `ipc_handler.rs` (5 typed domain handlers incl. live `brain_status`/`set_brain`/`glow_status`/`set_glow_mode`), `turn.rs` (named turn pipeline stages), `input.rs`, `voice.rs`, `surfaces.rs`, `ui_actions.rs`, `file_surfaces.rs`, `bridges.rs`, `crash_triage.rs`, and modular `src/daemon/tests/*` |
| `src/types.rs` / `src/ipc.rs` | Typed & versioned Unix-socket IPC (`IPC_PROTOCOL_VERSION = 1` with backward-compatible wire negotiation and unsupported-version rejection), `DaemonStatus` (`protocol_version`, `brain_model`/`brain_configured` + legacy fields), `RouteKind::Brain` (`"gemini_flash"` serde alias), and strongly-typed IPC enums (`UsageTimeframe`, `BrowserBadgesAction`, `BrainProviderKind`, `FileKind`) with 100% legacy JSON compatibility |
| `src/bin/orca-ctl.rs` | `<2 ms` Unix socket CLI controller (including `brain` and `glow` live controls), offline SQLite fallback, read-only `orca-ctl doctor` verifier, and internal argv-only `exec-session` terminal handoff wrapper |
| `src/bin/orca-browser-host.rs` | Chrome/Brave Native Messaging stdio <-> `browser.sock` bridge |
| `src/proc.rs` | Centralized scrubbed `tokio`/`std` subprocess constructors (`ORCA_SCRUBBED_ENV_KEYS`, `ORCA_*`, and custom `[brain].api_key_env`) |
| `src/router_t0.rs` | `<2 ms` deterministic Tier-0 fixed command router |
| `src/decisions.rs` | Split `TurnGate` (turn gating only) and `AuxiliaryDecisionGate` (browser step, screenshot safety, crash triage) traits + `DecisionClient` (`gemini-decision-1`) |
| `src/brain/mod.rs` | `BrainProvider` trait, shared redirect-free non-loopback-HTTPS client factory, and `build_brain_from_config` |
| `src/brain/types.rs` | Canonical provider-agnostic round, tool, capability, `BrainUsage`, `BrainStopReason`, and `BrainError` (with `GeminiError` compatibility alias) types |
| `src/brain/orchestrator.rs` | Shared `BrainOrchestrator` (ADR-085 within-turn replay, hard stops, cancellation hygiene, capability tool filtering, 3 anti-hallucination guards, heard-only barge-in history) |
| `src/brain/gemini.rs` | `GeminiProvider` (`gemini-3.5-flash-lite` default, `cachedContentTokenCount`, `finishReason` hardening, Search grounding, vision) |
| `src/brain/anthropic.rs` | `AnthropicProvider` (Claude 5.5 Haiku/Sonnet/Opus, `anthropic-version: 2026-10-21`, ephemeral prompt caching, `between_tools`/adaptive thinking, `web_search_20250305`, base64 vision) |
| `src/brain/openai.rs` | `OpenAiResponsesProvider` (`POST /v1/responses`, `store: false`, `reasoning.encrypted_content`, `web_search`, `input_image`) & `OpenAiCompatProvider` (`/v1/chat/completions`, local prefix stripping) |
| `src/gemini.rs` | Zero-breaking compatibility re-export shim for `crate::gemini::*` (incl. `GeminiError`) |
| `src/actions.rs` | Declarative 58-tool `TOOL_REGISTRY` (`ToolRegistryEntry`: 55 LLM-eligible, 3 explicit-only excluded; schema builders, argument validators, `RiskClass`, privacy sensitivity, backend/taint metadata, fail-closed unknown tool blocking), `LlmTurnPolicy` taint state machine & deterministic ordinal `file_open` pinning |
| `src/files.rs` | Allowlist-first SQLite FTS5 local file index, `bwrap` `pdftotext`, scoped `inotify` watcher, safe open & inline preview |
| `src/embed.rs` | Zero-dep pure-Rust WordPiece tokenizer, `f16` vector codec/cosine, SHA-256 fingerprinting, lazy/idle-unload ONNX `bge-small-en-v1.5` INT8 engine, RRF, and model downloader |
| `src/memory.rs` | Local `$0` voice routines (`routines.toml`), query-conditioned `<user_memory>` formatting, async `TimerManager` |
| `src/os_tools.rs` / `src/vision.rs` | Typed OS/Hyprland (incl. multi-monitor `move_to_monitor`/`move_app`)/PipeWire/Bluetooth/Omarchy/git tools, `screen_inspect`, `web_search` |
| `src/a2ui.rs` / `src/ui_state.rs` | A2UI v1.1 declarative surface engine, `UiRoute::Brain` (`"gemini_flash"` serde alias), secret-free `brain_options` & `[ui].glow_mode` sync, 128-bit nonce `SurfaceRegistry`, coalescing off-lock background `UiStatePublisher` atomic writer |
| `src/audio.rs` / `src/duplex.rs` / `src/wake.rs` / `src/tts/` | PipeWire capture/playback, warm harmonic chimes (`25 ms` lead-in), playback-time heard-only barge-in tracking, resilient RAII ducking, WebRTC AEC helpers, Full-Duplex barge-in, Silero VAD, openWakeWord, Kokoro/Piper TTS |
| `src/browser.rs` / `extension/orca-browser-bridge/` | Zero-CDP Native Messaging bridge, `AuxiliaryDecisionGate` goal loop + strict-JSON fallback (`<untrusted_page>` confinement), SPA-resilient MV3 extension |
| `src/jobs.rs` / `src/harness/` / `src/worktree.rs` / `src/quota.rs` | Async multi-harness delegation, kernel `bwrap` + per-job `SessionStaging` quarantine + `pasta` + transient cgroup worker sandbox, multi-provider key scrubbing, isolated git worktrees, quota routing |
| `src/discourse.rs` / `src/ledger.rs` / `src/metrics.rs` / `src/events.rs` | Discourse `SessionService`, SQLite WAL ledger (`RouteKind::Brain` aggregating `'brain'` + legacy `'gemini_flash'` rows, cache/search columns + FTS5 + entity graph), cache-aware per-model pricing (`gemini_flash_*` aliases + `[usage.pricing_overrides]`), crash triage |
| `shell-plugin/orca.presence/` | Native `omarchy-shell` Quickshell plugin (Bar orb, `OverlayPill` halo, opt-in `AmbientGlow`, `GlanceCard`, `ApprovalOverlay`, 3-tab `Now`/`Activity`/`System` Drawer with live Brain & Glow controls, `Model.js` `"brain"` / legacy `"gemini_flash"` normalization) |
| `tests/brain_eval.rs` | Zero-side-effect `pass^3` simulated-tool evaluation & prompt-injection taint suite across Gemini, Claude 5.5, OpenAI Responses, and `OpenAiCompatProvider` |
