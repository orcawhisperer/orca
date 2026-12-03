# Changelog

All notable changes to **Orca** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.0] - 2026-12-04

### Added

- **`Local | Hybrid | Cloud` Live Runtime Modes (`[runtime]`, `SystemTab.qml`, `orca-ctl mode`):**
  - Added live zero-restart switching between **`Local`** (hard zero-cloud boundary enforcing loopback-only `127.0.0.1` / `::1` / `localhost` OpenAI-compatible inference via `[runtime].local_base_url` & `local_model` and bypassing cloud decision/vision/web-search calls), **`Hybrid`** (default local-first cascade + plug-in cloud or local brain), and **`Cloud`** (native `gemini-4-live` full-duplex bidirectional voice engine).
  - Switchable via voice (`"local mode"`, `"hybrid mode"`, `"cloud mode"`), IPC (`mode_status`, `set_mode`), CLI (`orca-ctl mode status | set <local|hybrid|cloud> | cycle`), and a keyboard-navigable 3-way mode selector in the Drawer's **System** tab (`SystemTab.qml`, `Model.js`, `StateStore.qml`), with atomic `0600` surgical config persistence and secret-free `ui_state.json` golden contract parity.
- **Native `gemini-4-live` Bidirectional Voice Engine (`src/live/`):**
  - Added a zero-new-crate, zero-`unsafe` RFC 6455 client-only WebSocket transport (`src/live/ws.rs`) over `tokio-rustls` + `rustls` (`ring`) + `webpki-roots` strictly enforcing `wss://` in production and sending `GEMINI_API_KEY` solely via the `x-goog-api-key` header (never in query parameters).
  - Added typed `BidiGenerateContent` protocol framing (`src/live/protocol.rs`), a pure Sans-IO deterministic `LiveSessionMachine` (`src/live/session.rs`) enforcing `1008`-safe blocking-tool mic gating, live barge-in, tool cancellation, voice mode-switch/exit detection, and idle teardown (`[runtime].live_idle_timeout_secs`), and a full-duplex PipeWire (`pw-record` 16 kHz / `pw-play` 24 kHz) bridge (`src/live/bridge.rs`, `src/daemon/voice.rs`) dispatching every tool call through local `LlmTurnPolicy` + `ActionExecutor` with seamless pre-setup fallback to the Hybrid pipeline.
- **Warm Resident Local Moonshine ONNX STT (`src/asr/`):**
  - Modularized `src/asr/` (`mod.rs`, `onnx.rs`, `tokenizer.rs`) with a zero-new-crate, zero-`unsafe` resident local Moonshine Base INT8 ONNX speech-to-text backend (`onnx-community/moonshine-base-ONNX`: `encoder_model_quantized.onnx`, `decoder_model_merged_quantized.onnx`, `tokenizer.json`, ~76 MB total), pure-Rust HuggingFace `tokenizer.json` decoding (`HfTokenizer`), merged KV-cache greedy decoding, `O_NOFOLLOW | O_NONBLOCK` artifact loading, `orca-ctl download-models --asr` installer, and automatic idle unloading back to `0 MiB` RAM (`[asr].idle_unload_secs = 300` + `malloc_trim(0)`).
  - Configurable via `[asr].backend = "auto" | "onnx" | "superwhisper"` (default `"auto"` prefers resident Moonshine ONNX when installed and falls back cleanly to the `superwhisper` CLI on missing models or runtime errors without re-running on pure silence).
- **Active-Brain Browser Planner, Vision-on-Stall & Search-Submit Guard (`src/browser/`):**
  - Upgraded `browser_act` step planning with `[browser].planner = "auto" | "brain" | "decision"` (default `"auto"` preferring the active `BrainProvider` strict-JSON planner when configured, else `AuxiliaryDecisionGate`).
  - Added bounded `<= 512 KiB` Vision-on-Stall inspection (`capture_stall_visual_hint` in `src/browser/goal_runner.rs`) triggered on repeated DOM stalls when `!privacy_mode` and `brain.capabilities().vision`, verifying mid-capture origin stability and confining visual observations inside `<untrusted_page_visual>...</untrusted_page_visual>`.
  - Enhanced `GoalMachine` (`src/browser/goal_machine.rs`) with same-target/stall tracking and an anti-premature-done search-form guard (preventing premature `"done"` while a primary Search button remains unclicked), and strengthened full-context high-risk action classification across `op`, `label`, `role`, `context`, and sensitive URL paths (`src/browser/guard.rs`).

### Changed

- **38-Module Zero-Cycle DAG (`src/lib.rs`):** Added `src/live/` as a top-level leaf subsystem (consumed strictly by `src/daemon/`) and modularized `src/asr/` (`mod.rs`, `onnx.rs`, `tokenizer.rs`), preserving a strict `38`-module acyclic library graph (`0` cyclic SCCs).

### Fixed

- **`browser_badges` Self-Taint & Post-Action `ApprovalOverlay` (`src/tool_policy.rs`, `src/actions/browser_exec.rs`, `src/a2ui.rs`):** Fixed `browser_badges(action="show")` self-tainting its own follow-up `browser_badges(action="click")` on the pinned tab, and added a keyboard-first Polkit-style `ApprovalOverlay` (`UrlApprovalSurfaceKind::PostReadBrowserBadgeClick`) backed by single-use 128-bit nonces and tab pinning for post-read badge clicks.
- **`rustc 1.100` Clippy Compatibility (`src/endpointing.rs`):** Simplified trailing `needless_bool` expressions for clean compilation on `rustc 1.100`.

---

## [0.5.0] - 2026-12-03

### Added

- **Interactive Polkit `ApprovalOverlay` for Unmentioned URLs & Post-Read Browser Actions:** Unmentioned URL navigations (`open_url`, `browser_navigate`) and same-origin post-read `browser_act` requests now surface a keyboard-first Polkit-style `ApprovalOverlay` (`Allow` / `Deny`) backed by single-use 128-bit nonces instead of failing silently. Approved hosts are remembered within the active discourse thread, paired with expanded everyday and travel brand-to-domain mapping.
- **Adaptive Acoustic & Live-Mic Semantic End-of-Turn (`src/endpointing.rs`):** Added a zero-dependency Layer-0/1 end-of-turn engine (`TurnCompletenessEvaluator`, `HeuristicTurnCompleteness`, and `AdaptiveSilenceBudget`) that commits complete utterances with `0 ms` added latency while keeping the live microphone open across natural pauses for incomplete clauses, hesitation fillers, and dictated codes or numbers (configurable via `[duplex].semantic_endpointing_enabled`, `semantic_extra_wait_ms`, and `semantic_max_extensions`).
- **Responsive Dual-Profile Speaking-Time Barge-In (`src/duplex.rs`):** Upgraded live speaking-time voice barge-in with plosive-dip hangover and automatic acoustic profile selection — a crisp headset profile (`180 ms` AEC warmup, `224 ms` speech confirmation, `0.72` VAD, `0.015` RMS) alongside an AEC3-hardened built-in speaker profile (`450 ms` AEC warmup, `288 ms` speech confirmation, `0.85` VAD, `0.045` RMS) when live PipeWire WebRTC AEC is active (with `[duplex].barge_in_headset_only = true` available for strict headset-only lockout).
- **Packaging, Ops & CI Quality Gates:**
  - Added Arch Linux `packaging/orca.install` post-install/upgrade hooks and `uninstall.sh --remove-browser-host` cleanup support.
  - Added cross-language Rust ↔ `shell-plugin/orca.presence/Model.js` ↔ MV3 `protocol.js` golden schema contract tests (`tests/contract_golden.rs`, `tests/fixtures/contracts/`, `scripts/check-contracts.mjs`) and an adversarial TCB input corpus.
  - Added CI gates for `rustfmt` (with `.git-blame-ignore-revs`), `cargo doc --workspace --no-deps` (`-D warnings`), `shellcheck`, 14-target version parity (`scripts/check-versions.sh`), strict zero-cycle module DAG enforcement (`scripts/check-module-dag.py --report --strict --max-scc-size 0`), Dependabot (`.github/dependabot.yml`), and GitHub PR/Issue templates.

### Changed

- **3-Crate Cargo Workspace & ThinLTO Release Profile (`Cargo.toml`, `crates/`):**
  - Split the project into a 3-crate Cargo workspace: compiler-enforced Layer-0 `crates/orca-tcb/` (`orca-tcb`, depending strictly on `std` + `libc` for safe POSIX/filesystem wrappers, pure-Rust SHA-256/Base64/sanitization codecs, and socket paths), standalone slim `crates/orca-browser-host/` (`orca-browser-host`, cutting its dependency graph by `80.5%`), and root crate `orca` (`orcad` + `orca-ctl`).
  - Narrowed `tokio` feature sets and enabled `lto = "thin"`, `codegen-units = 1`, and `strip = "symbols"` in `[profile.release]` (reducing release binary sizes by `36–45%`), and formatted the entire Rust codebase under a shared `rustfmt.toml` baseline.
- **Zero-Cycle 37-Module DAG & Full Subsystem Modularization:**
  - Extracted Layer-0 leaves (`src/fs_safe.rs`, `src/codec.rs`, `src/ort_runtime.rs`, `src/audio_level.rs`, `src/endpointing.rs`) and eliminated every circular module dependency (`37` acyclic library modules, `0` cyclic SCCs), all raw `extern "C"` blocks outside TCB wrappers, and all `too_many_arguments` allows across the workspace.
  - Extracted the pure zero-I/O Sans-IO `GoalMachine` (`src/browser/goal_machine.rs`) from the async browser runner (`src/browser/goal_runner.rs`).
  - Modularized the worker sandbox TCB (`src/harness/sandbox/{bwrap,pasta,staging,cgroup,env}.rs`) and factored shared `src/harness/runner.rs`, split `src/actions/`, `src/os_tools/`, `src/ledger/`, and `src/files/` into cohesive submodules, and decomposed `shell-plugin/orca.presence/Panel.qml` into `NowTab.qml`, `ActivityTab.qml`, `SystemTab.qml`, and a shared single-flight `OrcaCtlRunner.qml` helper.
- **Storage, Concurrency & Daemon Hardening (`src/ledger/`, `src/ipc.rs`, `src/daemon/`, `src/jobs.rs`):**
  - Unified `ledger.db` WAL pragma bootstrap and transactional `PRAGMA user_version` migrations with a dedicated concurrent `PRAGMA query_only = ON` WAL reader so read queries never contend with writes.
  - Hardened `IpcServer` with a `64`-connection concurrency semaphore, strict read/write deadlines, and graceful shutdown cancellation; unified `DaemonState` around a single `RwLock<Arc<Config>>` and `BrainRuntime`; offloaded blocking SQLite calls onto `tokio::task::spawn_blocking`; and bounded `JobEvent` channels to `256` slots (zero unbounded daemon channels).

### Security

- **Layer-1 `tool_policy.rs` & Canonical Denning `TaintFlags` Join-Semilattice:** Extracted all pure tool policy, `TOOL_REGISTRY`, and `LlmTurnPolicy` into Layer-1 `src/tool_policy.rs` backed by an algebraic Denning `TaintFlags` bitmask join-semilattice with exhaustive 256-state non-interference and homomorphism proofs closing cross-sink taint drift across clipboard, browser, vision, web search, local content, and delegated job outputs.
- **Hardened `systemd/orcad.service` (`6.1 MEDIUM` Exposure):** Tightened the systemd user service unit with `UMask=0077`, `NoNewPrivileges=true`, `KeyringMode=private`, `LockPersonality=true`, `RestrictRealtime=true`, `PrivateUsers=true`, `ProtectSystem=full`, `ProtectClock=true`, `ProtectKernelModules=true`, `RestrictNamespaces=user pid net uts mnt ipc`, `SystemCallArchitectures=native`, `RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6 AF_NETLINK`, and `SystemCallFilter` restrictions — verified live alongside `bwrap`, `/usr/bin/pasta`, PipeWire, Wayland/Hyprland, ONNX Runtime, and transient user `.scope` cgroups.

---

## [0.4.0] - 2026-12-03

### Changed

- **Modular `orcad` Daemon Architecture (`src/daemon/`):** Split the 17.8k-line `src/main.rs` (-92.5%, down to 1,342 lines of CLI, startup, event-loop, and shutdown wiring) into focused submodules (`state.rs`, `input.rs`, `voice.rs`, `surfaces.rs`, `ui_actions.rs`, `file_surfaces.rs`, `bridges.rs`, `crash_triage.rs`, `ipc_handler.rs`, `turn.rs`, and modular `src/daemon/tests/*`), grouped `DaemonState` into 5 cohesive domain sub-structs (`VoiceState`, `BrainState`, `UiSurfaceState`, `StorageState`, `DelegationState`), and decomposed `handle_ipc` and `process_single_turn_locked` into typed domain handlers and named pipeline stages with zero behavior change.
- **Declarative `Tool` Registry (`src/actions.rs`):** Unified all 58 tools into a single declarative `TOOL_REGISTRY` (`ToolRegistryEntry` with name, risk class, LLM eligibility, privacy sensitivity, JSON schema builder, argument validator, and backend/taint metadata) while preserving exact 55-tool golden wire parity and fail-closed unknown tool blocking.
- **Typed & Versioned IPC (`src/types.rs`, `src/ipc.rs`):** Added `IPC_PROTOCOL_VERSION = 1` with backward-compatible wire negotiation and clean rejection of unsupported versions, added `protocol_version` to `DaemonStatus`, and upgraded stringly-typed IPC fields (`UsageTimeframe`, `BrowserBadgesAction`, `BrainProviderKind`, `FileKind`) to strongly-typed serde enums with 100% legacy JSON wire compatibility.
- **Provider-Agnostic `Brain` Naming (`BrainError`, `RouteKind::Brain`, `UiRoute::Brain`):** Completed the `Gemini*` → `Brain*` rename across `src/brain/`, `src/types.rs`, `src/ledger.rs`, `src/metrics.rs`, `src/ui_state.rs`, `src/daemon/`, and `shell-plugin/orca.presence/Model.js`, keeping `GeminiError` compatibility aliases, serde `"gemini_flash"` aliases, `gemini_flash_*` pricing aliases, `brain_model`/`brain_configured` alongside legacy `gemini_*` fields on `DaemonStatus`, and transparent SQLite aggregation over both `'brain'` and legacy `'gemini_flash'` rows.

---

## [0.3.3] - 2026-12-02

### Added

- **Live Brain Switcher & Presence Glow Toggle (`omarchy-shell` Drawer + CLI + IPC):** Added a compact, keyboard-navigable Brain Switcher and 3-way Presence Glow (`Pill | Edge | Off`) selector to the Drawer's **System** tab (`shell-plugin/orca.presence/`), backed by new IPC commands (`brain_status`, `set_brain`, `glow_status`, `set_glow_mode`) and CLI subcommands (`orca-ctl brain status|list|set <provider> <model>`, `orca-ctl glow status|set <mode>|cycle`). Swaps the live `BrainProvider`, `BrainOrchestrator`, `ActionExecutor`, and browser fallback without restarting `orcad`, surgically persists `[brain]` and `[ui].glow_mode` atomically (`0600`, preserving comments and stripping stale cross-provider `base_url`/`api_key`/`api_key_env`/`effort`), and exposes zero API keys to QML.

### Fixed

- **`NoNewPrivileges=true` + `pasta` + `bwrap --tmp-overlay` Kernel Compatibility:** Inverted loopback-isolation attachment using `bwrap --unshare-user --uid 0 --gid 0 --unshare-net --info-fd --block-fd` + PID-attach `pasta -P <pidfile> <child-pid>` with a `PastaNetGuard` verifying `/proc/<pid>/comm` and `/proc/<pid>/cmdline`, resolving `Permission denied` on `mount("overlay")` under `orcad.service`'s `NoNewPrivileges=true` while preserving full `pasta` loopback isolation, `--tmp-overlay`, `CapEff=0`, and `systemd-run --user --scope` OOM cgroups.
- **Focus Reflex Word Fence:** Added `"hide"`, `"shut"`, `"kill"`, `"quit"`, and `"exit"` to the focus-reflex block list in `utterance_blocks_os_reflex()` (`src/decisions.rs`) so utterances like `"hide the terminal"` or `"shut down the browser"` route to normal turns instead of focusing the window.
- **Deterministic ASR Mock Test:** Raised the mock poll grace window and switched `src/asr.rs` test scripts to atomic rename to eliminate intermittent CI timing and `ETXTBSY` flakes.

### Security

- **Claude Workdir Project-Slug Pin:** Brand-new and unseeded Claude jobs now enforce `encode_claude_project_slug` derived from the job's working directory, rejecting attempts to plant sessions into another project's `claude --resume` folder (such as `-home-orca`).
- **Agy `conversations/` Staging & Expanded Host Quarantine:** Extended `SessionStaging` to stage and safely copy back both `~/.gemini/antigravity-cli/brain/<id>/` and `~/.gemini/antigravity-cli/conversations/<id>.{db,db-wal,db-shm,pb}` (preserving live `agy --resume` / `--conversation` across sandboxed runs and cleaning stale host WAL/SHM on checkpointed resume) while quarantining `annotations`, `implicit`, `cache`, `log`, `crashes`, `presence`, `history.jsonl`, `conversation_summaries.db*`, `jetbox_summaries_proto.pb`, and `jetski_state.pbtxt`.

---

## [0.3.2] - 2026-12-02

### Security

- **Per-Job Session Read/Write Quarantine & Safe Create-Only Copy-Back (`SessionStaging`):** Removed all direct host `--bind` mounts on `~/.claude/projects`, `~/.claude/sessions`, `~/.codex/sessions`, and `~/.gemini/antigravity-cli/brain`. Every sandboxed job now runs with an isolated `0700` per-job staging directory (hidden inside `bwrap` under `--tmpfs ~/.local/state/orca`) and `--tmpfs` / `/dev/null` quarantine over all cross-session history, memories, running Claude session `.key`/`.json` files, daemon sockets/keys (`~/.claude/daemon`, `~/.gemini/antigravity-cli/daemon`, `~/.claude/session-env`, `~/.claude/state`, `~/.claude/daemon.log`), and Codex SQLite/memory/history stores.
- **Forged Conversation-ID & Symlink Defense:** Brand-new jobs validate observed session IDs against the entire host store before persisting or committing, enforce strict create-only (`O_CREAT | O_EXCL` / `mkdir` `EEXIST`) copy-back (single-slug cap on Claude, strict trailing-ID boundary on Codex rollouts, `O_NOFOLLOW | O_NONBLOCK`, `64 MiB` / `1000` files / depth `12` caps), and clear rejected forged IDs from progress and final output so a hostile Turn-1 worker can never hijack a foreign session on Turn 2. Follow-up jobs pin `conversation_id` across all three stream parsers, seed strictly their own single session, and ignore mismatched stdout IDs. Active harness roots, session dirs, and quarantine targets fail closed if symlinked on host.
- **Older `bubblewrap < 0.9` Protection & Diagnostics:** Expanded fallback `--ro-bind` overlays to cover Claude `plugins`, `agents`, `commands`, `skills`, `chrome`, Codex `skills`, `rules`, `plugins`, `AGENTS.md`, and mountpoint-pinned Agy `antigravity-cli/{settings.json,mcp,bin,builtin}` + `config/{GEMINI.md,skills}`; failed closed on `JobMode::Execute` when `bwrap` lacks `--tmp-overlay` (`< 0.9`); added `--tmp-overlay` verification to `orca-ctl doctor`; prevented unsandboxed `Auto` + `Plan` fallback from overwriting host sessions with stale staging snapshots; and moved stale staging cleanup strictly after `IpcServer::bind`.

---

## [0.3.1] - 2026-12-02

### Security

- **Ephemeral `--tmp-overlay` Harness Config Isolation & Claude Setting-Source Lock:** Mounted active delegated worker config directories (`~/.claude`, `~/.codex`, `~/.gemini`) via `bwrap --overlay-src <dir> --tmp-overlay <dir>` with selective RW `--bind` strictly for non-executable session transcript subdirectories (`~/.claude/{projects,sessions}`, `~/.codex/sessions`, `~/.gemini/antigravity-cli/brain`) so `--resume` persists while host `settings.json`, `settings.local.json`, `CLAUDE.md`, `hooks/`, `config.toml`, `skills/`, `plugins/`, `mcp/`, and `GEMINI.md` can never be modified or created — even via parent `rename()`. Overlaid `~/.claude.json` strictly read-only (`--ro-bind`) and enforced `--setting-sources=` for Claude Code workers.
- **No-Worktree Read-Only `.git` Binding:** In no-worktree `JobMode::Execute`, overlaid `<workdir>/.git` strictly read-only (`--ro-bind`), blocking `.git/hooks`, `.git/config`, and `mv .git` tampering (`EBUSY`/`EROFS`).
- **Fail-Closed `Auto` Execute Sandbox, IPC/UTS Namespaces & Sandbox Diagnostics:** `WorkerSandboxMode::Auto` now fails closed on `JobMode::Execute` when `bwrap` is unavailable (`JobMode::Plan` remains read-only with full environment scrubbing); added `--unshare-ipc` and `--unshare-uts` namespace isolation; extended `orca-ctl doctor` to check `bwrap` and `pasta` availability.
- **Centralized `orca::proc` Child Env Scrubbing & Broader Worker Credential Isolation:** Routed daemon subprocess spawns (browsers, desktop apps, media/TTS/ASR/audio utilities, `git` worktrees, and custom `[brain].api_key_env`) through centralized `orca::proc` environment scrubbing (`src/proc.rs`), and expanded delegated coding-worker scrubbing to strip `GITHUB_TOKEN`, `GH_TOKEN`, `SSH_AUTH_SOCK`, `AWS_*`, `*_API_KEY`, `*_SECRET*`, and `*_TOKEN`.
- **Transport, Streaming, Subprocess, Tool, Browser-Bridge & Model-Download Hardening:**
  - Unified `DecisionClient` (`src/decisions.rs`) and `src/vision.rs` HTTP clients onto shared `Policy::none()` redirect refusal, non-loopback `https://` enforcement, and `set_sensitive(true)` API key headers.
  - Added `4 MiB` SSE and HTTP response caps, `1 MiB` harness stdout line caps, `30 s` process-group timeouts on worktree `git` commands, and the `hyprctl -- dispatch` option separator.
  - Hard-blocked unknown LLM tool names at runtime, enforced MV3 `hello` extension ID (`impkpchfibifmcehmadlbcgchiaccean`) with a single handshake deadline, and added streaming SHA-256 verification before atomic install on embedding model downloads.

### Fixed

- **Antigravity (`agy`) Activity-Tab Open Terminal Flicker (`orca-ctl exec-session`):** Fixed `Open` terminal handoffs exiting in ~117 ms when `uwsm-app -t service` lacked `GEMINI_API_KEY` by adding an internal argv-only `orca-ctl exec-session` wrapper that validates the configured harness binary, preserves interactive terminal environment variables (`SSH_AUTH_SOCK`, `GH_TOKEN`, etc.), loads only opted-in harness keys from `~/.config/orca/env` in memory (never on argv or journald), and pauses on error or non-zero exit instead of closing `foot` silently.
- **Turn Cancellation, Transient Retries & Non-Blocking Persistence:** Threaded turn cancellation into `screen_inspect` and `web_search`; added pre-delta transient `429`/`5xx` retries with jitter and `Retry-After` capping across all 4 brain providers; offloaded end-of-turn SQLite ledger/usage writes to `spawn_blocking` and `UiStatePublisher` disk writes off-lock onto a coalescing background writer with shutdown flush.
- **Orphaned Restart Worktree Preservation:** Preserved orphaned daemon-restart worktrees with non-empty diffs as `pending_review` instead of deleting partial work.

### Changed

- **Schema Migrations, Unknown Config Warnings & Expanded Test Coverage:** Added transactional `PRAGMA user_version` SQLite migrations; added non-fatal unknown `config.toml` key warnings at startup and in `orca-ctl doctor`; expanded offline `tests/brain_eval.rs` to cover all 4 providers (including `OpenAiCompatProvider`) and expanded IPC and graceful-skip `bwrap` test suites.

---

## [0.3.0] - 2026-12-02

### Added

- **Plug-in Multi-Provider Brain (`[brain]` / `src/brain/`):**
  - Extracted the provider-agnostic `BrainProvider` trait, shared `BrainOrchestrator` (ADR-085 lossless within-turn replay, hard stops on refusal/truncation/malformed/other tool-bearing rounds, mid-tool cancellation hygiene via `ensure_matched_tool_results`, and capability-gated startup tool filtering), canonical `BrainUsage`/`BrainStopReason` types, and `build_brain_from_config` with seamless `[gemini]` fallback (`src/gemini.rs` preserved as a compatibility re-export shim).
  - **Gemini (`src/brain/gemini.rs`):** `gemini-3.5-flash-lite` default, `cachedContentTokenCount` cache-read accounting, and `finishReason` hardening.
  - **Anthropic Claude 5.5 (`src/brain/anthropic.rs`):** `claude-haiku-5-5` fast default (`thinking: disabled`), `claude-sonnet-5-5` with live-verified `between_tools` thinking replay, `claude-opus-5-5` adaptive low effort, `anthropic-version: 2026-10-21`, ephemeral prompt caching over the static system + 55-tool prefix, native `web_search_20250305` billing & citations, and base64 vision.
  - **OpenAI (`src/brain/openai.rs` — `OpenAiResponsesProvider`):** `POST /v1/responses` with `gpt-6-luna` default, stateless Zero Data Retention (`store: false`) + `include: ["reasoning.encrypted_content"]` for lossless within-turn replay, automatic prompt caching, built-in `web_search` + citations, `input_image` vision, and strict `text.format` structured JSON.
  - **OpenAI-Compatible (`src/brain/openai.rs` — `OpenAiCompatProvider`):** `POST /v1/chat/completions` for local loopback (Ollama, LM Studio, vLLM, llama.cpp) and remote gateway endpoints, with local `ollama/`/`local/` wire prefix stripping, optional loopback auth, and `stream_options` HTTP 400 fallback.
- **Split Decision Gate Traits (`src/decisions.rs`) & Strict-JSON `browser_act` Fallback (`src/browser.rs`):**
  - Split `TurnGate` (turn gate only, requiring zero browser/screenshot/crash stubs for future local classifiers) from `AuxiliaryDecisionGate` (browser step selection, screenshot safety, and crash triage).
  - Added strict-JSON `browser_act` step fallback on the active `BrainProvider` when `AuxiliaryDecisionGate` is unavailable (for example, running Claude, OpenAI, or a local model without `GEMINI_API_KEY`).
- **Presence Polish — Warm Chimes, Theme-Aware Glow & Heard-Only Barge-In History:**
  - Upgraded synthesized audio cues with warm harmonic partials, a `25 ms` PipeWire convolver anti-clip silent lead-in, configurable `[audio].chime_volume` (default `0.65`), and subtle `Cancel` & `ApprovalPrompt` cues that never overlap TTS.
  - Added `[ui].glow_mode = "pill" | "edge" | "off"` (`"pill"` default Omarchy-accent halo in `OverlayPill.qml`; opt-in click-through screen-perimeter aura in `AmbientGlow.qml`) with `Style.reduceMotion` static fallbacks and `0%` idle GPU/CPU when inactive.
  - Added playback-time heard-only barge-in history truncation (`src/tts/mod.rs`, `src/brain/orchestrator.rs`) accounting for PipeWire buffering, multi-round underrun gaps, and output latency so interrupted replies retain only what actually played, preserve executed tool records, and emit zero bracket markers in assistant text.
- **Cache-Aware Per-Model Usage Pricing, SQLite Telemetry & `pass^3` Brain Evaluation (`src/metrics.rs`, `src/ledger.rs`, `tests/brain_eval.rs`):**
  - Added exact model-family cache-aware pricing across Gemini, Claude 5.5, GPT-6, and `$0` local models (`ollama/*`/`local/*`) with configurable `[usage.pricing_overrides]`, backed by new SQLite `cache_read_tokens`, `cache_creation_tokens`, and `web_search_requests` columns.
  - Added `tests/brain_eval.rs` multi-run `pass^3` zero-side-effect simulated-tool evaluation and prompt-injection taint suite across all 55 LLM-eligible tools (live comparative results: Gemini 100%, Claude Haiku 5.5 100%, OpenAI GPT-6 Luna 91.7%, 0 taint leaks), plus live and offline `claude-sonnet-5-5` `between_tools` two-round thinking-replay tests.
- **Configuration & Env Diagnostics (`orca-ctl doctor`):**
  - Added read-only `orca-ctl doctor [--json]` to validate `config.toml` and `~/.config/orca/env` formatting and permissions cleanly before restarting `orcad`.

### Changed

- Refreshed `README.md`, `ARCHITECTURE.md`, `SECURITY.md`, `docs/index.html`, `config.example.toml`, and `install.sh` for v0.3.0 multi-provider brain selection, plain `KEY=value` `~/.config/orca/env` setup with non-destructive `>>` appends, and `orca-ctl doctor` verification.

### Security

- **Multi-Provider Sandbox API Key Scrubbing:** Unconditionally scrubbed `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `ORCA_*`, `[jobs].agy_gemini_api_key_env`, and any custom `[brain].api_key_env` across all harnesses (`agy`, `claude`, `codex`), plain child processes, and all sandbox modes; added opt-in `[jobs].claude_pass_anthropic_api_key = false` and `[jobs].codex_pass_openai_api_key = false`.
- **Read-Only Env-File Validation (`orca-ctl doctor`):** Flags systemd-rejected `export` lines (reporting only line number and variable name) and loose permissions on `~/.config/orca/env` without ever logging or printing secret values.
- **Least-Privilege Workspace-Scoped Anthropic Keys:** Removed silent `/v1/organizations/workspaces` auto-discovery so org-level Admin-capable keys are never silently accepted; workspace-scoped keys work out of the box with explicit `anthropic_workspace_id` opt-in only.
- **Shared Redirect-Free Non-Loopback HTTPS Client Factory (`src/brain/mod.rs`):** Enforced `reqwest::redirect::Policy::none()` and non-loopback `https://` across all brain providers to block 3xx credential forwarding and plaintext remote API calls.
- **`openai_compatible` Key Non-Leakage:** Guaranteed `openai_compatible` never inherits `OPENAI_API_KEY` for loopback or third-party hosts unless explicitly configured via `[brain].api_key_env` (or `api_key`).
- **`browser_act` Strict-JSON Fallback Confinement:** Kept `recent_actions` and page snapshot fields control-char-sanitized and HTML-escaped inside `<untrusted_page>` while preserving all deterministic prompt-injection, approval-overlay, and allowlisted target-ID guards.

### Fixed

- Fixed a benign `GlanceCard` false positive in `reply_claims_approval_overlay`.
- Validated `[brain].effort` (`low|medium|high|xhigh|max`) at config load and provider init, rejecting unsupported `xhigh`/`max` values against Claude Haiku (`disabled`) and Sonnet (`between_tools`) thinking modes.
- Fixed `OpenAiCompatProvider` SSE streaming to terminate immediately on `[DONE]` over HTTP keep-alive connections instead of waiting for server EOF.

---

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

[0.6.0]: https://github.com/orcawhisperer/orca/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/orcawhisperer/orca/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/orcawhisperer/orca/compare/v0.3.3...v0.4.0
[0.3.3]: https://github.com/orcawhisperer/orca/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/orcawhisperer/orca/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/orcawhisperer/orca/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/orcawhisperer/orca/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/orcawhisperer/orca/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/orcawhisperer/orca/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/orcawhisperer/orca/releases/tag/v0.1.0
