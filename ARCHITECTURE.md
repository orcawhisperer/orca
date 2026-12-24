# Orca Architecture

Orca (`v0.6.0`) is a local-first voice assistant organized as a 3-crate Cargo workspace (`orca`, `orca-tcb`, `orca-browser-host`) producing three minimal Rust binaries (`orcad`, `orca-ctl`, `orca-browser-host`), a modular declarative 3-tab Quickshell UI plugin (`shell-plugin/orca.presence/`), a zero-dependency Chromium/Brave Manifest V3 extension (`extension/orca-browser-bridge/`), and a hardened systemd user service (`systemd/orcad.service`).

### Workspace & Layered DAG Invariants

- **3-Crate Cargo Workspace (`Cargo.toml`):**
  - **`crates/orca-tcb/` (`orca-tcb`):** Compiler-enforced Layer-0 Trusted Computing Base depending strictly on `std` + `libc` (`fs_safe`, `codec`, `socket_paths`); it can never import higher-level `orca` modules.
  - **`crates/orca-browser-host/` (`orca-browser-host`):** Standalone Chrome/Brave Native Messaging Host binary depending only on `orca-tcb`, Tokio, and serde — keeping the browser-facing stdio bridge minimal and decoupled from daemon internals.
  - **Root crate (`orca`):** Houses `orcad`, `orca-ctl`, and the 38-module `orca` library.
- **Zero-Cycle 38-Module DAG (`scripts/check-module-dag.py --strict --max-scc-size 0`):** Every library module in `src/lib.rs` forms a strict acyclic dependency graph (`38` modules, `136` directed edges, `0` cyclic SCCs): Layer-0 leaves (`types`, `fs_safe`, `codec`, `proc`, `ort_runtime`, `audio_level`, `endpointing`) -> Layer-1 pure security policy (`tool_policy` with Denning `TaintFlags` semilattice) -> domain subsystems (`asr/`, `brain/`, `browser/`, `files/`, `ledger/`, `os_tools/`, `harness/`, `jobs`, `a2ui`, `ui_state`) -> `actions/` -> top-level `live/` leaf (imported strictly by `src/daemon/`) -> `daemon/`.
- **Cross-Language Golden Contracts & Hardened Service:** Shared fixtures in `tests/fixtures/contracts/` are validated in both Rust (`tests/contract_golden.rs`) and Node (`scripts/check-contracts.mjs`) against the real `Model.js` and MV3 `protocol.js`; `systemd/orcad.service` enforces `UMask=0077`, `NoNewPrivileges=true`, `KeyringMode=private`, `LockPersonality=true`, `RestrictRealtime=true`, `PrivateUsers=true`, `ProtectSystem=full`, `ProtectClock=true`, `ProtectKernelModules=true`, `RestrictNamespaces=user pid net uts mnt ipc`, `RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6 AF_NETLINK`, and `SystemCallFilter` hardening while preserving PipeWire, Wayland, ONNX Runtime, and unprivileged `bwrap` + `pasta` compatibility.

---

## 1. Cognitive Cascade & Plug-in Brain

Every voice or CLI turn enters a latency- and cost-ordered cascade. Deterministic local paths execute in milliseconds at `$0` before any cloud API is contacted; an optional split decision gate handles fast reflex routing and safety checks; multi-provider cloud or local LLM turns run through a single provider-agnostic `BrainOrchestrator` backed by Layer-1 `LlmTurnPolicy` (`TaintFlags` semilattice); local file/memory lookup combines SQLite FTS5 with optional `0 MiB`-idle local ONNX embeddings; and long-running engineering tasks run asynchronously inside kernel-sandboxed worktrees.

```mermaid
flowchart TD
    IN["Voice PTT / Wake / Duplex / CLI (orca-ctl)"] --> MODE{"RuntimeMode ([runtime].mode: Local | Hybrid | Cloud)"}
    MODE -- "Cloud (Live Voice)" --> LIVE["Native gemini-4-live Engine (src/live/: RFC 6455 wss:// + Sans-IO LiveSessionMachine)"]
    MODE -- "Local (Zero-Cloud) / Hybrid" --> ASR["Local Offline ASR (Warm Moonshine ONNX / superwhisper fallback) or Direct Text"]
    LIVE --> POLICY
    ASR --> ROUTINES{"Local $0 Voice Routines (~/.config/orca/routines.toml)"}
    ROUTINES -- "Match (<20 ms, $0)" --> R_EXEC["Sequential Execution (<= 6 steps, 18 allowlisted local tools)"]
    ROUTINES -- "Miss" --> T0{"Tier-0 Fixed Command Router (src/router_t0.rs)"}
    T0 -- "Match (<2 ms, $0)" --> T0_EXEC["Direct Typed Action (ToolOrigin::T0Exact incl. ExplicitOnly)"]
    T0 -- "Miss" --> T05{"Optional Tier-0.5 TurnGate (src/decisions.rs)"}
    T05 -- "Direct OS Reflex (high conf.)" --> REFLEX["Instant Safe OS Action"]
    T05 -- "Complex / Conversational / Unavailable" --> BRAIN["BrainOrchestrator + scoped tools (src/brain/)"]
    BRAIN --> POLICY["Layer-1 LlmTurnPolicy + TaintFlags Semilattice & Ordinal Pinning (src/tool_policy.rs)"]
    POLICY -- "ReadOnly / Safe Tool" --> TOOLS["Desktop / Multi-Monitor / Files / Hybrid Memory / Browser / Vision / Timers (src/actions/)"]
    POLICY -- "delegate_task (plan/execute)" --> GATE{"Execute Mode? (Intent + Edit-Veto + ApprovalOverlay)"}
    GATE -- "Plan (RO) or Approved Execute (RW)" --> HARNESS["Async Multi-Harness (agy / claude / codex) in bwrap + pasta + Git Worktree (src/harness/sandbox/)"]
    R_EXEC --> OUT["TTS (Kokoro-82M / Piper) + Presence Glow/Chimes + A2UI / 3-Tab Drawer + SQLite WAL Ledger"]
    T0_EXEC --> OUT
    REFLEX --> OUT
    TOOLS --> OUT
    HARNESS --> OUT
```

### Live Runtime Modes (`RuntimeMode`: `Local | Hybrid | Cloud`) & Native `gemini-4-live` Engine (`src/live/`)

Configured under `[runtime]` in `config.toml` and switchable live without restarting `orcad` via voice (`"local mode"`, `"hybrid mode"`, `"cloud mode"`), IPC (`mode_status`, `set_mode`), CLI (`orca-ctl mode status|set|cycle`), or the Drawer's **System** tab 3-way selector (persisted atomically with `0600` permissions):

- **Local** constrains `BrainProvider` to the configured loopback endpoint and skips cloud decision, vision and web search calls. The daemon also blocks new agent jobs and follow-ups. Existing background jobs remain independent.
- **`Hybrid` (Default):** Runs the local-first cascade (warm Moonshine ONNX or `superwhisper` STT, Routines, Tier-0, local Kokoro/Piper TTS) and escalates misses to the configured plug-in `BrainProvider`.
- **`Cloud` (`src/live/` — Native `gemini-4-live` Voice Engine):** Streams full-duplex 16 kHz / 24 kHz PipeWire PCM audio over a zero-new-crate, zero-`unsafe` RFC 6455 client-only WebSocket (`src/live/ws.rs`, `tokio-rustls` + `rustls` `ring` + `webpki-roots`, `wss://` enforced in production, `GEMINI_API_KEY` sent strictly via `x-goog-api-key` header) driven by a pure Sans-IO `LiveSessionMachine` (`src/live/session.rs`) enforcing `1008`-safe blocking-tool mic gating, barge-in, tool cancellation, voice mode-switch/exit detection, and idle teardown. All tool calls still execute locally through `LlmTurnPolicy` + `ActionExecutor`, and pre-setup connection failures fall back seamlessly to the Hybrid pipeline.

The capture manager transfers the Escape binding and registers the turn cancellation token before releasing the session lock. Recognition, Live setup and any fallback share that token. Each temporary push-to-talk WAV has an independent owner and is removed on drop. The owner holds an exclusive lock and stores a private device and inode marker for [restart cleanup](src/audio/recording.rs). External mode changes revoke the active turn and browser operations after persistence succeeds and before confirmation. Spoken mode switches keep the turn lock through acknowledgement.

Live setup has a shared five-second budget for claiming a warm connection and performing a fresh handshake. Live records time to first audio after a successful playback write. The initial seeded turn starts timing at foreground setup. Follow-ups start at their first transcript, which excludes idle time and may omit part of speech recognition.

Enable `RUST_LOG=orca::timing=debug` to collect [request events](src/timing.rs). Each event carries a random request UUID, a fixed stage name and microseconds since that request began. Only compare offsets inside one request. The stage events contain no speech, titles, file names, prompts or tool arguments. The desktop ledger has separate retention and privacy settings. A first audio event means a PCM write succeeded. Speaker buffering and room acoustics require a separate measurement.

Local file selection uses a single-use offer tied to the current list and conversation. Only a delivered question enables a bare ordinal. The next request consumes the offer. Orca verifies the current list, card identity when displayed, file identities and allowed roots before opening. An explicit ordinal remains a separate path. Local relative speaker adjustments may continue on the next request within 20 seconds when the output probe and window class still match.

The ledger stores successful loopback model turns as `local_brain`. Activity preserves that location after mode changes. Usage counts them as local, tracks fixed commands separately in stats and groups local token counts under `local/` or `ollama/`. Legacy `brain` rows keep their original interpretation because they lack provider location.

### Warm Resident Local Moonshine ONNX STT (`src/asr/`)

`src/asr/` (`mod.rs`, `onnx.rs`, `tokenizer.rs`) provides a zero-new-crate, zero-`unsafe` local speech-to-text backend for `onnx-community/moonshine-base-ONNX` (`encoder_model_quantized.onnx`, `decoder_model_merged_quantized.onnx`, `tokenizer.json`, ~76 MB total) with a pure-Rust HuggingFace `tokenizer.json` decoder (`HfTokenizer`), merged KV-cache greedy decoding, `O_NOFOLLOW | O_NONBLOCK` loading, `orca-ctl download-models --asr` installation, and automatic idle unloading back to `0 MiB` RAM (`[asr].idle_unload_secs = 300` + `malloc_trim(0)`). `[asr].backend` defaults to `"auto"` (prefers resident Moonshine ONNX when installed and falls back cleanly to `superwhisper` CLI on missing artifacts or runtime errors without re-running on pure silence).

### Plug-in Brain Layer (`src/brain/`)

Orca decouples turn orchestration from wire transports behind `Arc<dyn BrainProvider>` while retaining `src/gemini.rs` as a deprecated compatibility re-export shim (`#[deprecated(since = "0.5.0")]`) for legacy `crate::gemini::*` callers:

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
  - **`src/brain/anthropic.rs` (`AnthropicProvider`):** Anthropic Messages API (`anthropic-version: 2026-10-21`) for **Claude 5.5** — `claude-haiku-5-5` fast default (`thinking: disabled`), `claude-sonnet-5-5` (`between_tools` thinking replay), and `claude-opus-5-5` (`adaptive` thinking, default `output_config.effort = "low"`), with ephemeral prompt caching over the system instructions and current tool declarations, native `web_search_20250305` billing & citations, base64 vision, model-aware effort validation, and least-privilege workspace-scoped keys (explicit `anthropic_workspace_id` opt-in only; no silent `/v1/organizations/workspaces` discovery).
  - **`src/brain/openai.rs` (`OpenAiResponsesProvider` & `OpenAiCompatProvider`):**
    - `OpenAiResponsesProvider`: `POST /v1/responses`, `gpt-6-luna` default, stateless Zero Data Retention (`store: false`) with `include: ["reasoning.encrypted_content"]`, automatic prompt caching, built-in `web_search` + citations, `input_image` vision, and strict `text.format` structured JSON.
    - `OpenAiCompatProvider`: `POST /v1/chat/completions` for local loopback (Ollama, LM Studio, vLLM, llama.cpp) and remote gateways (OpenRouter, Groq, etc.), stripping `ollama/` and `local/` prefixes on the wire, falling back cleanly on `stream_options` HTTP 400, terminating streams immediately on `[DONE]` over keep-alive connections, and never inheriting `OPENAI_API_KEY` unless explicitly configured via `[brain].api_key_env`.

### Split Decision Traits (`src/decisions.rs`)

Decision gating is split into two orthogonal traits implemented by `DecisionClient` (`gemini-decision-1`):

- **`TurnGate`:** Covers turn gating only (`evaluate_turn_cancellable`: natural-phrasing OS reflex routing, discourse refinement, and edit-veto), requiring zero browser, screenshot, or crash-triage stubs for future local System-1 classifiers.
- **`AuxiliaryDecisionGate`:** Covers independently degradable auxiliary paths (`evaluate_browser_step`, `evaluate_screenshot_safety`, `evaluate_crash`). When unavailable (for example, running Claude, OpenAI, or a local brain without `GEMINI_API_KEY`), `browser_act` degrades cleanly to `evaluate_browser_step_via_brain_json` in `src/browser/` (strict-JSON schema on the active `BrainProvider`, keeping `recent_actions` and snapshot text sanitized inside `<untrusted_page>` and enforcing all deterministic injection, approval, and allowlist guards).

### Cascade Guarantees

- [Tool registry](src/tool_policy.rs) defines 61 local operations, their validation, execution backend and rules for combining calls. Six stay out of model declarations. The [request filter](src/tool_policy/scope.rs) limits the 55 remaining declarations according to the current instruction. The executor checks proposed operations again. It denies model-directed personal memory access. For Cloud Live, a parameterless `focused_control` request lets the client check the user's latest transcription against the same short list of window, Escape and video commands. See the [execution rules](SECURITY.md).
- When the Live socket refreshes after a web or screen result, the daemon retains eligible user speech captured before the result. It sends the current desktop context and those inactive user notes before any audio buffered during setup. The new connection starts with no inherited approvals or web content. Reconnection audio is bounded to six seconds and dropped on cancellation or setup failure.
- **Hot-reloaded Local `$0` Routines (`src/memory.rs`):** Watched by file mtime with `O_NOFOLLOW` and full-ancestor symlink validation. Every step is validated against `ROUTINE_ALLOWED_TOOLS` (`<= 6` steps, `<= 64` routines, `<= 128 KiB`).
- **Strict Tier-0 Isolation:** Ephemeral T0 utterances (e.g., `"what time is it"`, `"mute"`, `"brightness 50%"`) execute locally in `<2 ms`, emit `DiscourseMode::EphemeralT0`, and never disturb the active conversation thread.
- **Deterministic Ordinal `file_open` Pinning & Failed-Open Guard (`src/tool_policy.rs`, `src/actions/`, `src/brain/orchestrator.rs`):** On metadata-only `file_find` results, Rust deterministically parses explicit single ordinals (`"first"`, `"second"`, `"last"`) from `user_transcript` (rejecting temporal phrases like `"last week"`, negations, directories, and multi-ordinals) and pins at-most-once open permission to that exact `display_path`. Snippet-tainted results stay strictly blocked. `guard_failed_file_open_reply` prevents optimistic `"Opening..."` hallucinations whenever `file_open` is denied or fails.
- **Multi-Harness Agency, Modular Sandbox TCB & `orca-ctl exec-session` (`src/proc.rs`, `src/jobs.rs`, `src/harness/`, `src/harness/sandbox/`, `src/quota.rs`, `src/worktree.rs`):** Supports `agy`, `claude`, and `codex` via a shared harness runner (`src/harness/runner.rs`) with quota-aware `harness: "auto"` routing, modular kernel sandbox TCB (`bwrap.rs`, `pasta.rs`, `staging.rs`, `cgroup.rs`, `env.rs`) enforcing `--unshare-user --uid 0 --gid 0 --unshare-net --info-fd --block-fd --unshare-pid --unshare-ipc --unshare-uts`, ephemeral `--tmp-overlay` on `~/.claude`/`~/.codex`/`~/.gemini`, isolated `0700` per-job `SessionStaging` read/write quarantine with `--tmpfs`/`/dev/null` cross-session/daemon masking, workdir-derived `encode_claude_project_slug` enforcement, forged-ID-checked create-only copy-back, `--ro-bind` `<workdir>/.git` in no-worktree `Execute`, fail-closed `Execute` when `bwrap` is unavailable or lacks `--tmp-overlay` `< 0.9`, `NoNewPrivileges`-safe PID-attached `/usr/bin/pasta` loopback isolation (`PastaNetGuard`), transient `systemd-run --user --scope` OOM cgroups, isolated git worktrees (`~/.local/state/orca/worktrees/<job-id>`, `30 s` process-group timeouts on `git` commands, non-empty restart worktrees preserved as `pending_review`), bounded `256`-slot `JobEvent` channels, live step streaming into `ui_state.json`, 1-click Apply/Discard diff review, centralized `orca::proc` child env scrubbing across all daemon subprocesses (plus broader worker credential scrubbing), and an internal argv-only `orca-ctl exec-session` wrapper for Activity-tab **Open** terminal handoffs.

---

## 2. Orca desktop surfaces, presence glow and drawer

The v1.1 label in Orca refers to its own local catalog. See [the A2UI comparison and next steps](review/A2UI.md) for protocol differences and the proposed chart support.

Orca renders rich desktop overlays, ambient presence cues, and cards using a **"Data, Not Code"** declarative surface engine (`src/a2ui.rs` <-> `shell-plugin/orca.presence/Model.js`, `Panel.qml`, `NowTab.qml`, `ActivityTab.qml`, `SystemTab.qml`, `OrcaCtlRunner.qml`, `SurfaceRenderer.qml`). No LLM output or web content ever mints UI code or markup directly.

```mermaid
flowchart LR
    BUILDER["Trusted Rust Surface Builder (src/a2ui.rs)"] --> VALIDATE["A2UI v1.1 Validator (13 primitives, depth<=6, count<=64, bidi strip)"]
    VALIDATE --> REG["SurfaceRegistry (128-bit single-use nonce + TTL)"]
    REG --> STATE["Atomic 0600 ui_state.json (~/.local/state/orca/ui_state.json)"]
    STATE --> QS["omarchy-shell Plugin (orca.presence / Quickshell)"]
    QS --> PILL["OverlayPill + Pill Halo / Opt-In AmbientGlow (0% idle GPU/CPU)"]
    QS --> OV["ApprovalOverlay (WlrLayer.Overlay, Enter/2/Esc, 90s TTL)"]
    QS --> GL["GlanceCard (Floating non-focus-stealing, 12s/20s hover-pause)"]
    QS --> DR["Modular 3-Tab Drawer (Panel.qml -> NowTab | ActivityTab | SystemTab + OrcaCtlRunner)"]
    OV -- "User clicks / hotkey" --> CTL["orca-ctl ui-action <surface_id> <action_id> <nonce>"]
    DR -- "Action button" --> CTL
    GL -- "copy_button (client-side)" --> WLC["Wayland clipboard via wl-copy stdin"]
    CTL -- "SO_PEERCRED 0600 orca.sock (IPC v1)" --> CONSUME["SurfaceRegistry::consume_action (constant-time nonce check + atomic burn)"]
```

### Theme-Aware Presence Layer (`OverlayPill.qml`, `AmbientGlow.qml`)

Configured via `[ui].glow_mode = "pill" | "edge" | "off"` (`"pill"` default), synchronized through `ui_state.json`, and switchable live without restart via `glow_status`/`set_glow_mode` IPC, `orca-ctl glow status|set <mode>|cycle`, or the Drawer's **System** tab 3-way selector (with atomic `0600` surgical config persistence):

- **Pill** shows a bottom-centered glow and a compact status card on the active display.
- **Edge** expands the glow along the bottom of that monitor. **Off** hides the glow while keeping status and cancellation available.
- The idle layer unmaps. `scripts/package-presence.sh` gives both QML entry points a content-derived path so plugin reloads pick up component edits.
- `omarchy-shell orca.voice status` reports the live state and dimensions. `omarchy-shell orca.voice preview` exercises the layer locally for three seconds without starting a turn.

### Modular 3-Tab `omarchy-shell` Drawer (`Panel.qml` + `NowTab.qml` / `ActivityTab.qml` / `SystemTab.qml` + `OrcaCtlRunner.qml`)

`Panel.qml` acts as a thin 424 px `KeyboardPanel` shell delegating tab bodies into three dedicated components (`NowTab.qml`, `ActivityTab.qml`, `SystemTab.qml`) and sharing a single-flight argv-only `OrcaCtlRunner.qml` helper (handling overlap guards, watchdog timeouts, and structured error extraction):

1. **`Now` (`1`, `NowTab.qml`):** Live voice transcript/state, interactive A2UI surfaces (`FileResults`, `FilePreview`, `FileIndexStatus`, `MemoryList`, `UsageMetrics`, `Timers`, `CrashTriage`, `JobDiff`, `QuickControl`), compact active thread chip (`New Topic`), active-jobs glance link, or a serene empty idle prompt.
2. **`Activity` (`2`, `ActivityTab.qml`):** Delegated background jobs (live elapsed timers, status pills, `Open` / `Cancel`) and expandable recent conversation turn history (`Copy`, `Ask Again`, `Flag Bad`, tool tags).
3. **`System` (`3`, `SystemTab.qml`):** Compact grouped cards for **Voice & Presence** (engine summary, browser bridge dot, 3-way live **Runtime Mode** `Local | Hybrid | Cloud` selector, `Wake` / `Conversation` toggles, AEC3 badge, live keyboard-navigable **Brain Switcher** exposing zero API keys to QML, and 3-way **Presence Glow** `Pill | Edge | Off` selector), **Local File Index** (`file_index_summary` live status dot + `Details` trigger [`f`]), and **Usage & Telemetry** (`p50 TTFA`, `Local T0 %`, turns, today summary, `Usage` trigger [`u`]).

### 13 Audited Component Primitives

| Category | Primitives | Security & Layout Bounds |
| --- | --- | --- |
| **Layout** | `card`, `column`, `row`, `divider` | Max tree depth `<= 6`, max total components `<= 64` |
| **Typography & Data** | `text`, `badge`, `key_value`, `code_block` | Rendered strictly with `PlainText` (`Text.PlainText`); control chars & Unicode bidi overrides stripped; `code_block <= 4096` chars / `64` lines |
| **v1.1 Rich Metrics & Lists** | `metric_tile`, `progress_bar`, `list_row` | Clamped numeric ranges (`progress_bar.value <= 100`), bounded label/value lengths, typed semantic tone tokens |
| **Actions** | `button`, `copy_button` | `button` dispatches `ui-action` with single-use 128-bit nonce (unique `action_id` and hotkey per surface); `copy_button` allows only `secondary`/`ghost` styles and copies `<= 4096` bytes locally via the Wayland clipboard via wl-copy stdin |

---

## 3. Local File Index, Hybrid Memory & Optional Local ONNX Embeddings

Orca pairs local-first file discovery (`src/files/`) with hybrid episodic/entity-graph memory (`src/ledger/`, `src/memory.rs`) and an optional zero-RAM-idle dense semantic embedding engine (`src/embed.rs`) with zero new Cargo crates.

```mermaid
flowchart TD
    ROOTS["Allowlisted User Roots (~/Documents, Downloads, Desktop, Videos, Music, Pictures, Work)"] --> WALK["Bounded Walker (O_NOFOLLOW | O_NONBLOCK, Repo/SDK Stop, .orcaignore, statfs FUSE/NFS skip)"]
    WALK --> PDF["bwrap pdftotext (--unshare-net --unshare-pid, 512 MiB RLIMIT_AS, 2s timeout)"]
    WALK --> INOTIFY["Scoped Linux inotify Watcher (<= 4096 watches, 350 ms debounce, 200/s breaker)"]
    PDF --> FDB["0600 file_index.db (SQLite WAL, secure_delete=ON, FTS5 unicode61 + f16 BLOBs)"]
    INOTIFY --> FDB
    LDB["0600 ledger.db (dedicated WAL reader, memories_fts, turns_fts, temporal entities/edges + f16 BLOBs)"]
    EMBED["Optional OnnxEmbedder (src/embed.rs: Pure-Rust WordPiece + bge-small-en-v1.5 INT8, 0 MiB idle -> 300s auto-unload)"]
    FDB --> RRF["Reciprocal Rank Fusion (rrf_fuse, k=60) / Graceful Pure-FTS5 Fallback"]
    LDB --> RRF
    EMBED -. "Optional dense cosine (f16 BLOBs)" .-> RRF
    RRF --> SURFACES["FileResults / FileIndexStatus / FilePreview Cards & Query-Conditioned <user_memory>"]
```

### Local File Index (`src/files/`)

Modularized across `mod.rs`, `index.rs`, `watcher.rs`, `search.rs`, `preview.rs`, and `tests/mod.rs`:

- **Allowlist-First Classification (`index.rs`):** Indexes only user-facing artifacts (`document`, `video`, `audio`, `image`, `archive`) plus top-level repo/project `folder` landmarks. Stops traversal cold at SDK/repo boundaries (`node_modules`, `target`, `.git`, high non-artifact fan-out `>= 500`) and honors `.orcaignore` and `CACHEDIR.TAG`.
- **Sandboxed Extraction & Safe Open (`index.rs`, `preview.rs`):** Plaintext snippet reads are capped at `16 KiB` (`O_NOFOLLOW | O_NONBLOCK`); PDFs (`<= 50 MiB`) extract text strictly inside `bwrap` `pdftotext` (`--unshare-net --unshare-pid`, `512 MiB` `RLIMIT_AS`, `2 s` timeout, `32 KiB` stdout cap, never unsandboxed). Native open (`file_open`) rejects executables, scripts, active `.svg`, `.desktop` launchers (`Terminal=true`), `+x` permissions, and ELF/`#!` headers, launching via typed argv arrays.
- **Scoped Watcher & Hybrid Search (`watcher.rs`, `search.rs`):** `WatcherState` encapsulates Linux `inotify` watch seeding, cookie-paired renames, burst circuit breaking (`>200/s`), and cooldown re-arming; `search.rs` pairs safe FTS5 BM25 with `f16` RRF dense recall and read-time `stat()` ghost pruning.
- **Live Non-Blocking Progress (`mod.rs`):** `FileIndex::status()` exposes aggregate per-root counts (`FileIndexStatus` -> `ui_state.json` `file_index_summary` + `FileIndexStatus` A2UI card) with zero filenames exposed and non-blocking snapshots mid-scan.

### Optional Local ONNX Embeddings (`src/embed.rs`)

- **Zero External Tokenizer Crates:** Pure-Rust BERT WordPiece tokenizer (`WordPieceTokenizer`) with `O_NOFOLLOW | O_NONBLOCK` vocab loading (`<= 4 MiB`), control/bidi stripping, Unicode punctuation splitting, greedy `##` subwords, and `[CLS] ... [SEP]` encoding (`max_seq_len = 256`).
- **Compact `f16` Vector Storage & RRF:** Exact IEEE-754 binary16 codec (`encode_f16_le` / `decode_f16_le` / zero-allocation `dot_f32_f16_le`) stores 384-dim vectors in `768 bytes` per SQLite BLOB row, paired with pure-Rust SHA-256 content fingerprinting (`content_hash_hex`) and deterministic weighted Reciprocal Rank Fusion (`rrf_fuse`, `k = 60.0`).
- **Zero-RAM Idle Guarantee:** `OnnxEmbedder::new` never initializes ONNX Runtime until the first query/indexing call; `spawn_idle_reaper` checks every `30 s` and drops the loaded session after `idle_unload_secs = 300` (`5 min`) with glibc `malloc_trim(0)`. Installed opt-in via `orca-ctl download-models --embed` (HTTPS-only, `<= 100 MiB` cap, streaming SHA-256 verification, exclusive `0600` temp file + atomic rename); absent models degrade cleanly to pure SQLite FTS5.

### Hybrid Memory, Episodic Recall & Temporal OS Entity Graph (`src/ledger/`, `src/memory.rs`)

- **`memories_fts` + `turns_fts` (`unicode61`):** Transactionally synced with memory saves/forgets, substantive non-tainted turns (skipping `t0_fixed`, cancelled, and `[REDACTED]` records), and retention purges, using injection-safe FTS5 query quoting (`build_safe_fts5_match`) with substring fallback.
- **Temporal OS Entity Graph (`entities` + `edges` in `src/ledger/memory.rs`):** Caps at `1000` nodes with `PRAGMA foreign_keys = ON`. `upsert_edge` records temporal superseding (`valid_to = now` on replaced active `(src_id, rel)` edges without deleting history), while `sync_work_project_entities` deterministically maps depth-1 project landmarks (`Cargo.toml`, `package.json`, `pyproject.toml`, `go.mod`, `CMakeLists.txt`) without following symlinks.
- **Query-Conditioned Prompt Budgeting (`src/memory.rs`):** `format_query_conditioned_memory_for_prompt` stays within `1000` chars (~40% pinned, ~45% query-relevant memories, ~15% active `[graph]` facts with slack rollover), escaping delimiters and short-circuiting cleanly under `privacy_mode`.

---

## 4. PipeWire Audio Pipeline, Warm Chimes & Full-Duplex Barge-In

Orca's audio subsystem (`src/audio.rs`, `src/audio_level.rs`, `src/duplex.rs`, `src/endpointing.rs`, `src/wake.rs`, `src/tts/`) balances sub-second responsiveness with acoustic echo resilience on Linux laptops (including Apple Silicon Asahi Linux DSP pipelines).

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

- **Wake admission.** A detector hit is provisional. The packaged classifier rechecks the phrase locally. A wake request can reserve only an idle turn. Foreground turns and Conversation captures hold independent suspensions, so teardown of an old capture cannot restart detection during a new task. A deliberate request invalidates queued wake audio. Listening starts disabled. Once enabled, the default path uses local recognition, replaces the transcript with a fixed label and restricts routing to a time or date response. Only a listener started with `[wake].full_assistant = true` can start Live, consult context or invoke actions.

- **Warm Harmonic Chimes (`src/audio.rs`):** Synthesized start, stop, subtle `Cancel`, and `ApprovalPrompt` cues using warm harmonic partials with a `25 ms` silent lead-in (`CHIME_LEAD_IN_MS = 25`) verified click-free through PipeWire convolver DSP. Gain scales via `[audio].chime_volume` (`0.0..=1.0`, default `0.65`, muted below threshold) and active chimes are cancelled automatically before TTS playback so cues never overlap speech.
- **Playback-Time Heard-Only Barge-In History (`src/tts/mod.rs`, `src/brain/orchestrator.rs`):** Tracks per-sentence playback completion against actual elapsed PipeWire playback time (accounting for pipe buffering, multi-round underrun gaps, and output latency). On voice barge-in or `Escape`, conversation history retains only the sentences the user actually heard, preserves executed tool records, and passes interruption context via `PendingInterruptionContext` with zero bracket markers injected into assistant text.
- **Resilient RAII Ref-Counted Ducking:** `AudioDucker` lowers external PipeWire media players during active voice turns (`duck_volume_pct = 18`, clamped `5..=80`), explicitly skips Asahi's `audio_effect.j316-convolver` DSP sink and Orca's own `pw-play` stream, restores original volumes reliably on `Drop`, and heals WirePlumber-persisted ducked streams via event-driven `pactl subscribe`.
- **Convolver-Safe WebRTC AEC:** `orca-ctl audio aec-enable` installs a reversible PipeWire `module-echo-cancel` config (`orca_aec_source`) with `monitor.mode = true` so hardware speaker convolver DSP stays intact.
- **Two-Layer Full-Duplex, Adaptive Semantic End-of-Turn & Dual-Profile Barge-In (`src/duplex.rs`, `src/endpointing.rs`):** Layer 1 opens an `8 s` post-TTS listening window (`500 ms` pre-roll, `max_continuous_turns = 12`) with adaptive acoustic patience (`AdaptiveSilenceBudget`) and `<0.1 ms` live-mic semantic turn-completeness continuation (`TurnCompletenessEvaluator`, `0 ms` added latency on complete turns, automatic grace extensions for incomplete clauses/fillers/codes); Layer 2 provides `<2 ms` live speaking-time barge-in with plosive-dip hangover and dual acoustic profiles (crisp headset profile vs. AEC3-hardened built-in speaker profile, with optional `barge_in_headset_only = true` lockout).
- **Local TTS (`src/tts/`):** Kokoro-82M FP32 (`kokoro-v1.0.onnx` + `voices-v1.0.bin`, `intra_threads = 8`) synthesizes short replies in `~254 ms` on Apple M1 Pro (~4x faster than INT8), lazily loaded and auto-unloaded after `idle_unload_secs = 300`, with automatic INT8 and Piper fallbacks.

---

## 5. Native Messaging MV3 Browser Bridge & Sans-IO Goal Machine

Instead of launching Chrome with remote debugging (`--remote-debugging-port`) or exposing CDP globally, Orca uses a least-privilege Manifest V3 extension communicating over Chrome Native Messaging and a UID-verified Unix socket.

```mermaid
flowchart LR
    ORCAD["orcad (src/browser/)"] <--> SOCK["$XDG_RUNTIME_DIR/orca/browser.sock (0700 dir, 0600 sock, SO_PEERCRED, NDJSON <=4 MiB)"]
    SOCK <--> HOST["orca-browser-host (crates/orca-browser-host/src/main.rs, 100 ms..2 s reconnect backoff)"]
    HOST <--> STDIO["Chrome Native Messaging stdio (4-byte length prefix + UTF-8 JSON <=512 KiB)"]
    STDIO <--> BG["MV3 Service Worker (background.js, ID impkpchfibifmcehmadlbcgchiaccean)"]
    BG <--> CS["Isolated-World Content Script (content_snapshot.js, WeakMap handles, Shadow DOM badges)"]
```

### Capabilities & Protocol Highlights

- **9 Typed Browser Tools:** `browser_list_tabs`, `browser_read_page`, `browser_navigate`, `browser_act`, `browser_badges`, `browser_copy_page`, `browser_switch_tab`, `browser_media` (YouTube `#movie_player` + HTML5 `<video>`/`<audio>` play/pause/mute/volume/seek/rate), and `browser_tab_control` (back/forward/reload/close/pin/duplicate).
- **Gmail / SPA Resilience:** Snapshot prioritization guarantees bottom-of-body `role="dialog"` modals (such as Gmail Compose on 200+ row inboxes) are never evicted by the action cap, while navigation waits resolve committed SPA hosts cleanly without false timeout failures.
- **Sans-IO `GoalMachine` (`src/browser/goal_machine.rs`), Active-Brain Planner & Vision-on-Stall (`src/browser/goal_runner.rs`, `src/browser/guard.rs`):** All browser goal state transitions — step/decision budgets, `orca_tcb::codec::sha256_hex` semantic snapshot stagnation (`<= 3` unchanged steps), same-target/stall detection, stale-snapshot recovery (`<= 3` retries), compose-vs-searchbox guards, scroll-edge and search-form anti-premature-done overrides, high-risk approval gating (`approval_threshold = 0.50` across `op`, `label`, `role`, `context`, and sensitive URL paths), and prompt-injection hard aborts (`injection_threshold = 0.60`) — live in a pure zero-I/O `GoalMachine` driven by `goal_runner.rs`. Configured via `[browser].planner = "auto" | "brain" | "decision"` (`"auto"` prefers the active `BrainProvider` strict-JSON planner when configured, else `AuxiliaryDecisionGate`), with bounded `<= 512 KiB` Vision-on-Stall screenshot recovery (`<untrusted_page_visual>` confinement, origin stability check, disabled under `privacy_mode` or non-vision brains) and post-read same-origin `browser_badges` `ApprovalOverlay` gating.

---

## 6. Discourse, SQLite WAL Ledger, Cache-Aware Pricing & Evaluation

- **Discourse `SessionService` (`src/discourse.rs`):** Per-turn classification (`new_topic`, `continue_thread`, `job_followup`, `ephemeral_t0`), strict T0 isolation, `120 s` thread idle expiration, `45 s` clarifying-question follow-up window, `90 s` recent-job follow-up window, and compact 1-line `<prior_context>` hints across topic shifts.
- **SQLite WAL Telemetry Ledger (`src/ledger/`):** Stored at `~/.local/state/orca/ledger.db` (`0700` dir / `0600` file, `PRAGMA secure_delete = ON`, transactional `PRAGMA user_version` migrations, and a dedicated concurrent WAL reader connection with `PRAGMA query_only = ON` so read queries never stall behind writes or embedding syncs). Modularized across `mod.rs`, `schema.rs`, `turns.rs`, `memory.rs`, `embeddings.rs`, `usage.rs`, and `tests/mod.rs`. Persists `turns` (including `RouteKind::Brain` aggregating both `'brain'` and legacy `'gemini_flash'` rows, plus `cache_read_tokens`, `cache_creation_tokens`, and `web_search_requests`) + `turns_fts`, `api_usage`, `memories` + `memories_fts`, temporal `entities`/`edges`, optional `f16` vector embeddings, and `jobs`, with end-of-turn ledger/usage writes offloaded via `spawn_blocking`.
- **Per-Model Cache-Aware Pricing & Telemetry (`src/metrics.rs`):** Exact nearest-rank `p50`/`p95` stage percentiles, deduplicated T0.5/brain token accounting, exact model-family cache-aware USD estimation (handling Anthropic's uncached `input_tokens` separately from Gemini/OpenAI inclusive `prompt_tokens`, `$0` local `ollama/*`/`local/*`, native web search surcharges, explicit `gemini_flash_*` pricing fields with legacy `flash_*` serde aliases, and configurable `[usage.pricing_overrides]`), top tools, and reflex promotion candidates.
- **Diagnostics (`orca-ctl doctor`):** Read-only CLI check (`orca-ctl doctor [--json]`) validating `config.toml` (including `[brain].effort` compatibility and non-fatal unknown key warnings), `~/.config/orca/env` syntax (`export`-line rejection by line number and variable name only) and `0600` permissions without ever logging or printing secret values, and `bwrap` (including `--tmp-overlay`) / `pasta` sandbox availability.
- **Multi-Run Brain Evaluation & Contract Gates (`tests/brain_eval.rs`, `tests/contract_golden.rs`, `scripts/`):** Zero-side-effect `pass^3` simulated-tool evaluation and prompt-injection taint verification with the full set of 55 model declarations, real `BrainOrchestrator`, real Layer-1 `LlmTurnPolicy`, and production `UsagePricing` across all 4 providers (Gemini, Claude 5.5, OpenAI Responses, `OpenAiCompatProvider`), paired with Rust <-> JS golden contract tests (`tests/contract_golden.rs` + `scripts/check-contracts.mjs`), strict 0-SCC module DAG enforcement (`scripts/check-module-dag.py`), and 14-target version parity verification (`scripts/check-versions.sh`).

---

## 7. Source Module Map

| Path | Responsibility |
| --- | --- |
| `crates/orca-tcb/` | Layer-0 Trusted Computing Base crate (`std` + `libc` only): `fs_safe.rs` (`O_NOFOLLOW`/`O_NONBLOCK` opens, Linux `inotify`/`statfs`/`rlimit`/`SO_PEERCRED`), `codec.rs` (pure-Rust FIPS 180-4 SHA-256, RFC 4648 Base64, single-line/bidi text sanitization), and `socket_paths.rs` |
| `crates/orca-browser-host/` | Standalone lean `orca-browser-host` binary crate (`src/main.rs`): Chrome/Brave Native Messaging stdio (`<= 512 KiB`) <-> `browser.sock` (`<= 4 MiB` NDJSON, `SO_PEERCRED`, exponential backoff) |
| `src/fs_safe.rs` / `src/codec.rs` / `src/ort_runtime.rs` / `src/audio_level.rs` / `src/proc.rs` | Layer-0 leaf modules: `orca-tcb` re-exports plus `scrub_text_for_training` PII/credential scrubber (`src/codec.rs`), ONNX Runtime dynamic library loader, tmpfs audio-level publisher, and centralized scrubbed `tokio`/`std` subprocess constructors (`ORCA_SCRUBBED_ENV_KEYS`, `ORCA_*`, custom `[brain].api_key_env`) |
| `src/types.rs` / `src/ipc.rs` / `src/config.rs` | Canonical domain/config types (`RuntimeMode`, `AsrBackendKind`, `BrowserPlannerMode`, `RouteKind::Brain` with `"gemini_flash"` serde alias, `TurnCacheUsage`, `GlowMode`, `BrainProviderKind`), versioned Unix-socket IPC (`IPC_PROTOCOL_VERSION = 1`, `mode_status`/`set_mode`, hard read/write deadlines & frame caps), and atomic `0600` TOML config loader/writer |
| `src/tool_policy.rs` | Layer-1 pure security policy (validates tools before execution): 61-entry `TOOL_REGISTRY` (up to 55 model declarations, 6 excluded), monotonic Denning `TaintFlags` join-semilattice, `LlmTurnPolicy`, parallel-batch isolation guard, post-read same-origin `browser_badges` approval gating, deterministic ordinal `file_open` pinning, and strict argument validators |
| `src/main.rs` | Thin `orcad` entry point: CLI parsing, startup initialization, event loop, Hyprland `orca_active` submap lifecycle, and graceful shutdown wiring delegating into `src/daemon/` |
| `src/daemon/` | Modular `orcad` daemon internals: `state.rs` (`DaemonState` grouped into `VoiceState`, `BrainState`, `UiSurfaceState`, `StorageState`, `DelegationState`), `ipc_handler.rs` (live `mode_status`/`set_mode`/`brain_status`/`set_brain`/`glow_status`/`set_glow_mode`), `turn.rs` (named turn pipeline stages), `input.rs`, `voice.rs` (Cloud `gemini-4-live` dispatch + Hybrid fallback), `surfaces.rs`, `ui_actions.rs`, `file_surfaces.rs`, `bridges.rs`, `crash_triage.rs`, and `src/daemon/tests/*` |
| `src/bin/orca-ctl.rs` | `<2 ms` Unix socket CLI controller (including `mode`, `brain`, `glow`, and `download-models --asr` controls), offline SQLite fallback, read-only `orca-ctl doctor` verifier, and internal argv-only `exec-session` terminal handoff wrapper |
| `src/asr/` | Modular local ASR subsystem: `mod.rs` (`auto`/`onnx`/`superwhisper` routing & status), `onnx.rs` (warm resident Moonshine Base INT8 ONNX encoder/merged KV-cache decoder, idle unload back to `0 MiB` RAM, `O_NOFOLLOW` downloader), and `tokenizer.rs` (zero-dep pure-Rust HuggingFace `tokenizer.json` decoder) |
| `src/live/` | Top-level leaf native `gemini-4-live` bidirectional voice engine (imported strictly by `src/daemon/`): `ws.rs` (zero-`unsafe` RFC 6455 `wss://` client over `tokio-rustls`), `protocol.rs` (`BidiGenerateContent` types), `session.rs` (pure Sans-IO `LiveSessionMachine` with `1008`-safe mic gating & barge-in), and `bridge.rs` (full-duplex PipeWire + local `LlmTurnPolicy`/`ActionExecutor` bridge) |
| `src/router_t0.rs` | `<2 ms` deterministic Tier-0 fixed command router (including live `"local/hybrid/cloud mode"` switching) |
| `src/decisions.rs` | Split `TurnGate` (turn gating only) and `AuxiliaryDecisionGate` (browser step, screenshot safety, crash triage) traits + `DecisionClient` (`gemini-decision-1`) |
| `src/brain/` (`src/gemini.rs` deprecated compat shim) | Provider-agnostic brain layer: `mod.rs` (`BrainProvider` trait, redirect-free HTTPS client factory, `build_brain_from_config`), `types.rs`, `orchestrator.rs` (`BrainOrchestrator` with ADR-085 replay, cancellation hygiene, capability filtering, 3 anti-hallucination guards, heard-only barge-in history), `gemini.rs`, `anthropic.rs` (Claude 5.5), and `openai.rs` (`OpenAiResponsesProvider` + `OpenAiCompatProvider`); `src/gemini.rs` is retained as a `#[deprecated(since = "0.5.0")]` compat shim |
| `src/actions/` | Modular tool executor delegating Layer-1 policy to `src/tool_policy.rs`: `mod.rs` (`ActionExecutor`, re-exports), `dispatch.rs` (taint-checked dispatch & parallel batch execution), `desktop.rs` (desktop/window/workspace/volume/brightness/MPRIS/clipboard/app/URL executors), `browser_exec.rs` (9 browser tool handlers), `moat_exec.rs` (assistant-moat `memory_*`/`timer_*`/`routine_*`/`get_usage_metrics`, file tools, job delegation, and `screen_inspect`/`web_search` executors), and `tests/` |
| `src/os_tools/` | Modular typed Linux/Omarchy tool backends: `mod.rs` (re-exports & shared subprocess helpers), `audio.rs` (PipeWire/`wpctl`/`pactl` audio device control & built-in speaker detection), `hyprland.rs` (`monitor_control` & `window_arrange`, incl. multi-monitor `move_to_monitor`/`move_app`), `bluetooth.rs` (`bluetoothctl` discovery/connect/disconnect/status), `system.rs` (`system_inspect`, `system_suspend`, `omarchy_utility`, `write_clipboard`, and hardened sandboxed `git` probes), and `tests.rs` |
| `src/vision.rs` | Multimodal `screen_inspect` capture/safety pipeline and `web_search` fallback |
| `src/files/` | Modular allowlist-first local file index: `mod.rs` (`FileIndex`, `FileError`, core DTOs & non-blocking `status()`), `index.rs` (`file_index.db` schema, bounded walker, `.orcaignore`/`CACHEDIR.TAG`/repo-boundary detection, `bwrap` `pdftotext`), `watcher.rs` (decomposed `WatcherState` Linux `inotify` loop), `search.rs` (FTS5 BM25 + `f16` RRF hybrid search), `preview.rs` (safe inline preview & validated native `open_file`/`reveal_file`), and `tests/mod.rs` |
| `src/ledger/` | Modular SQLite WAL telemetry & memory ledger (dedicated concurrent WAL reader): `mod.rs` (`Ledger`, `LedgerError`, DTOs, `open`/`open_in_memory`, retention/purge), `schema.rs` (DDL, WAL/PRAGMA setup, `user_version` migrations, FTS5 backfill & safe match builder), `turns.rs` (turn recording, tail/stats, feedback, private JSONL dataset export), `memory.rs` (personal memories CRUD/FTS, temporal `entities`/`edges` graph, `~/Work` project sync), `embeddings.rs` (decomposed `sync_embeddings` & hybrid RRF recall), `usage.rs` (decomposed `query_usage_snapshot_with_privacy`, API usage logging, reflex candidates), and `tests/mod.rs` |
| `src/embed.rs` | Zero-dep pure-Rust WordPiece tokenizer, `f16` vector codec/cosine, SHA-256 fingerprinting, lazy/idle-unload ONNX `bge-small-en-v1.5` INT8 engine, RRF, and model downloader |
| `src/memory.rs` / `src/discourse.rs` / `src/metrics.rs` / `src/events.rs` | Local `$0` voice routines (`routines.toml`), query-conditioned `<user_memory>` formatting, async `TimerManager`, discourse `SessionService`, cache-aware per-model pricing (`[usage.pricing_overrides]`), and systemd crash triage |
| `src/a2ui.rs` / `src/ui_state.rs` | A2UI v1.1 declarative surface engine, `UiRoute::Brain` (`"gemini_flash"` serde alias), secret-free `brain_options` & `[ui].glow_mode` sync, 128-bit nonce `SurfaceRegistry`, coalescing off-lock background `UiStatePublisher` atomic writer |
| `src/audio.rs` / `src/duplex.rs` / `src/endpointing.rs` / `src/wake.rs` / `src/tts/` | PipeWire capture/playback, warm harmonic chimes (`25 ms` lead-in), playback-time heard-only barge-in tracking, resilient RAII ducking, WebRTC AEC helpers, dual-profile Full-Duplex barge-in, adaptive acoustic + semantic end-of-turn (`TurnCompletenessEvaluator`, `AdaptiveSilenceBudget`), Silero VAD, openWakeWord, Kokoro/Piper TTS |
| `src/browser/` / `extension/orca-browser-bridge/` | Modular zero-CDP Native Messaging bridge: `mod.rs`, `bridge.rs`, `protocol.rs`, `guard.rs`, pure Sans-IO `goal_machine.rs` (`GoalMachine`), async `goal_runner.rs` (`AuxiliaryDecisionGate` + strict-JSON fallback under `<untrusted_page>` confinement), `tests/mod.rs`, and SPA-resilient MV3 extension |
| `src/jobs.rs` / `src/harness/` / `src/harness/sandbox/` / `src/worktree.rs` / `src/quota.rs` | Async multi-harness delegation (bounded `256`-slot `JobEvent` channels), shared `harness/runner.rs` (`agy`/`claude`/`codex`), modular sandbox TCB (`bwrap.rs`, `pasta.rs`, `staging.rs`, `cgroup.rs`, `env.rs`, `tests/`), isolated git worktrees, and quota routing |
| `shell-plugin/orca.presence/` | Modular `omarchy-shell` Quickshell plugin: Bar orb, `OverlayPill` halo, opt-in `AmbientGlow`, `GlanceCard`, `ApprovalOverlay`, `Panel.qml` shell + `NowTab.qml` / `ActivityTab.qml` / `SystemTab.qml` + single-flight `OrcaCtlRunner.qml`, `SurfaceRenderer.qml`, and `Model.js` |
| `systemd/orcad.service` | Hardened user service unit (`UMask=0077`, `NoNewPrivileges=true`, `PrivateUsers=true`, `ProtectSystem=full`, `RestrictNamespaces`, `RestrictAddressFamilies`, `SystemCallFilter`, `Slice=app-orca.slice`) |
| `tests/` / `scripts/` | `tests/brain_eval.rs` (`pass^3` multi-provider eval & taint suite), `tests/contract_golden.rs` + `tests/fixtures/contracts/` + `scripts/check-contracts.mjs` (cross-language Rust/QML/MV3 golden schema verification), `scripts/check-module-dag.py` (0-SCC DAG gate), and `scripts/check-versions.sh` (14-target version parity) |
