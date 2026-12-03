# Security Policy

Orca is a local-first desktop voice assistant with access to window management, audio routing, browser automation, clipboard, screen capture, personal memory, and delegated coding agents. Because desktop assistants operate at the intersection of untrusted external inputs (web pages, clipboard text, screenshots, terminal outputs) and local system capabilities, Orca enforces **defense-in-depth** across every process boundary.

---

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.4.x` | Yes |
| `0.3.x` | Security fixes |
| `< 0.3.0` | No |

---

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues, discussions, or pull requests.**

Report vulnerabilities privately via GitHub Security Advisories:

- **Advisory URL:** `https://github.com/orcawhisperer/orca/security/advisories/new`

When reporting a vulnerability, please include:

1. Orca version (`orca-ctl --version` or commit SHA) and OS/Hyprland/PipeWire environment.
2. Affected subsystem (e.g., `bwrap` worker sandbox, `LlmTurnPolicy` taint isolation, A2UI nonce validation, IPC socket auth, MV3 browser bridge, routine/ledger file handling).
3. Minimal reproduction steps or proof-of-concept payload.
4. Security impact assessment and any suggested mitigation.

### Disclosure Process

- We aim to acknowledge private reports within **72 hours** and provide an initial triage assessment within **7 days**.
- Confirmed vulnerabilities are remediated privately with regression tests added to the Rust, QML, or MV3 browser bridge test suites before public disclosure.
- Coordinated disclosure timelines are agreed upon with the reporter prior to publishing a security advisory and release notes.

---

## Threat Model

Orca's security architecture specifically defends against:

1. **Indirect Prompt Injection:** Malicious instructions embedded in web pages (`browser_*`), search results (`web_search`), screenshots (`screen_inspect`), clipboard contents (`read_clipboard`), window titles, local git/system text (`system_inspect`), or delegated job outputs (`get_job_details`) attempting to hijack subsequent tool calls, poison personal memory, trigger routines, or exfiltrate secrets.
2. **Over-Privileged LLM Execution:** Model hallucination or manipulation attempting to close windows, lock/suspend the machine, modify files outside allowlisted repositories, or open arbitrary attacker-controlled URLs.
3. **Compromised Coding-Agent Subprocesses:** Delegated harnesses (`agy`, `claude`, `codex`) attempting to read Orca API keys, local IPC sockets, SSH/GPG/cloud credentials, browser profiles, sibling harness state, other sessions' history/keys/daemon sockets, or host `.git/hooks` / `.git/config`.
4. **Local IPC & UI Forgery:** Unprivileged local processes or malformed payloads attempting to forge A2UI approval clicks, replay expired approvals, inject markup/script into desktop cards, or connect to Orca Unix sockets as another UID.
5. **Symlink & TOCTOU Filesystem Attacks:** Malicious symlinks in config, routine, git worktree admin, or dataset export paths attempting arbitrary file read/overwrite or privilege confusion.
6. **Acoustic Self-Echo & Unintended Activation:** Laptop speaker playback looping into voice barge-in or silent wake-word fallbacks activating without explicit user opt-in.

---

## Defense-in-Depth Controls

### 1. Zero `sh -c` and Zero `sudo`

- Every external binary invoked by `orcad`, `orca-ctl`, or tool executors uses explicit `Command::new(binary).args([...])` argument vectors (including the `hyprctl -- dispatch` option separator), direct MPRIS D-Bus calls (`zbus`), or direct Unix domain sockets (Hyprland IPC).
- Interactive Activity-tab **Open** terminal handoffs use an internal argv-only `orca-ctl exec-session` wrapper that validates the configured harness binary, preserves interactive terminal environment variables (`SSH_AUTH_SOCK`, `GH_TOKEN`, etc.), and loads only opted-in harness keys from `~/.config/orca/env` in memory (never on argv or into journald).
- Orca never invokes a shell (`sh -c`, `bash -c`) and never requests or invokes `sudo` or privilege elevation.
- `systemd/orcad.service` sets `NoNewPrivileges=true`.

### 2. Kernel `bwrap` Worker Sandboxing, `/usr/bin/pasta` Loopback Isolation & Centralized Env Scrubbing

Delegated coding harnesses (`agy`, `claude`, `codex`) run under kernel-enforced unprivileged `bubblewrap` isolation (`src/harness/sandbox.rs`, `[jobs].worker_sandbox = "auto" | "bwrap" | "off"`):

- **Read-only root, namespace isolation & private `/tmp`:** Mounts `/` read-only (`--ro-bind / /`), isolates PID, IPC, and UTS namespaces (`--unshare-pid --unshare-ipc --unshare-uts --die-with-parent`), and replaces `/tmp` with a private `--tmpfs /tmp`.
- **Loopback network isolation via `/usr/bin/pasta` (`[jobs].isolate_worker_loopback = true` by default, `NoNewPrivileges`-safe):** When `passt`'s `/usr/bin/pasta` binary is installed and unprivileged user/network namespaces work on the host, Orca uses an inverted PID-attach handshake so `NoNewPrivileges=true` on `orcad.service` stays intact alongside `bwrap --tmp-overlay`: `bwrap --unshare-user --uid 0 --gid 0 --unshare-net --info-fd <W> --block-fd <R>` creates its own user/network namespaces and `--tmp-overlay` mounts first (avoiding `EACCES` on `mount("overlay")` inside a parent `pasta` userns), then Orca PID-attaches `pasta -P <pidfile> --config-net --no-map-gw --tcp-ports none --udp-ports none --tcp-ns none --udp-ns none --dns none --quiet <child-pid>` before unblocking `--block-fd`. Once unblocked, `tap0` is up, `bwrap` drops all capabilities (`CapEff=0`), host `127.0.0.1` / `::1` loopback services (such as Brave DevTools on `127.0.0.1:9222` or local dev daemons) and gateway-remapped host loopback traffic are unreachable while outbound internet connectivity continues to work (with a read-only `/run/systemd/resolve/resolv.conf` overlay over `stub-resolv.conf` on `systemd-resolved` hosts), and a `PastaNetGuard` verifies `/proc/<pid>/comm` and `/proc/<pid>/cmdline` before cleaning up the PID-attached `pasta` process and pidfile on drop. **Fallback note:** If `/usr/bin/pasta` is not installed or fails its unprivileged namespace probe (for example inside a nested sandbox without user namespaces), Orca logs a clear warning and falls back to running `bwrap` in the shared host network namespace — in that fallback configuration (or when `[jobs].isolate_worker_loopback = false`), host loopback ports remain reachable to worker processes. Install `passt` (`/usr/bin/pasta`) for full loopback isolation; `orca-ctl doctor` verifies `bwrap` (including `--tmp-overlay`) and the PID-attach `pasta` handshake.
- **Credential masking, ephemeral `--tmp-overlay` harness config isolation & per-job `SessionStaging` quarantine:** Masks `/run/user/<euid>` (hiding `orca.sock` and `browser.sock`), `~/.config/orca`, `~/.local/state/orca`, `~/.local/bin` (with read-only single-binary re-exposure only for non-symlink, non-Orca harness binaries), sensitive credential/keyring/browser/systemd directories (`.ssh`, `.gnupg`, `.aws`, `.kube`, `.docker`, `.pki`, `.password-store`, browser config dirs, `.config/systemd`, `.config/gh`, `.config/gcloud`, `.local/share/keyrings`), sensitive home credential files (`.netrc`, `.git-credentials`, `.cargo/credentials.toml`, `.npmrc`, etc.), and the **other two harnesses' state directories** (`.gemini`, `.claude`/`.claude.json`, `.codex`) before applying narrow writable binds. The active harness config directory (`~/.claude`, `~/.codex`, or `~/.gemini`) is mounted via `bwrap --overlay-src <dir> --tmp-overlay <dir>` so host `settings.json`, `settings.local.json`, `CLAUDE.md`, `hooks/`, `config.toml`, `skills/`, `plugins/`, `mcp/`, and `GEMINI.md` can never be modified or created (even via parent `rename()`). `~/.claude.json` is strictly `--ro-bind`, and Claude Code workers always receive `--setting-sources= --strict-mcp-config`.
- **Per-Job Session Read/Write Quarantine & Create-Only Copy-Back (`SessionStaging`):** Orca **never** mounts host session stores (`~/.claude/projects`, `~/.claude/sessions`, `~/.codex/sessions`, `~/.gemini/antigravity-cli/brain`) directly read-write into any worker. Instead, every sandboxed job runs with an isolated `0700` per-job staging directory (hidden inside `bwrap` under `--tmpfs ~/.local/state/orca`) and `--tmpfs` / `/dev/null` quarantine over all cross-session history, memories, running Claude session `.key`/`.json` files, daemon sockets/keys (`~/.claude/daemon`, `~/.gemini/antigravity-cli/daemon`, `~/.claude/session-env`, `~/.claude/state`, `~/.claude/daemon.log`), and Codex SQLite/memory/history stores — eliminating cross-session reads and writes.
  - **Forged conversation-ID defense, Claude workdir project-slug pin & create-only copy-back:** Brand-new jobs validate observed session IDs against the entire host store before persisting or committing, clear rejected forged IDs from progress and final output (so a hostile Turn-1 worker can never hijack a foreign session on Turn 2), and copy back strictly the job's own conversation using create-only (`O_CREAT | O_EXCL` / `mkdir` `EEXIST`) and `O_NOFOLLOW | O_NONBLOCK` writes bounded by `64 MiB` / `1000` files / depth `12` (with a single-slug cap plus workdir-derived `encode_claude_project_slug` enforcement on brand-new and unseeded Claude jobs — rejecting attempts to plant sessions into another project's `claude --resume` folder such as `-home-orca` — and strict trailing-ID boundary on Codex rollouts). Follow-up jobs pin `conversation_id` across all three stream parsers, seed strictly their own single resumed session, and ignore mismatched stdout IDs.
  - **Symlink fail-closed & stale staging hygiene:** Active harness roots, session directories, and quarantine targets fail closed if symlinked on host; stale staging cleanup runs strictly after `IpcServer::bind`; and unsandboxed `Auto` + `Plan` fallback skips staging commit so stale snapshots never overwrite host sessions.
- **Zero ancestor mount shadowing:** Enforces bidirectional overlap checks (`path.starts_with(m) || m.starts_with(path)`) so binding an ancestor directory such as `$HOME`, `~/.config`, or `~/.local/state` can never shadow masked secrets.
- **`Plan` vs. `Execute`, Read-Only `.git` & Ephemeral Git Admin Overlay:**
  - `JobMode::Plan` keeps `exec_workdir` strictly read-only (`EROFS` on writes).
  - `JobMode::Execute` binds **only** the assigned isolated git worktree (`~/.local/state/orca/worktrees/<job-id>`), validated against `[jobs].allowed_workdirs`. The worktree admin directory (`<common_dir>/worktrees/<name>`) is verified for mutual linkage, bounded non-symlink pointer files, and absence of injected `config`/`hooks`, then mounted with `--overlay-src <admin> --tmp-overlay <admin>` so `git status` succeeds in tmpfs while host `.git/worktrees/*`, `.git/hooks`, and `.git/config` remain immutable. Worktree `git` subprocesses run with `30 s` process-group timeouts, and harness stdout streams enforce a `1 MiB` per-line cap.
  - In no-worktree `JobMode::Execute`, `<workdir>/.git` is overlaid strictly read-only (`--ro-bind`), blocking `.git/hooks`, `.git/config`, and `mv .git` tampering (`EBUSY`/`EROFS`).
- **Centralized `orca::proc` scrubbing & broader worker credential scrubbing:** Every non-harness daemon subprocess (browsers, desktop apps, media/TTS/ASR/audio utilities, `git` worktrees, and OS tools) is constructed via `orca::proc` (`src/proc.rs`), unconditionally stripping `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, `ANTHROPIC_WORKSPACE_ID`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`, every `ORCA_*` variable, and any configured custom `[brain].api_key_env`. Delegated coding workers (`agy`, `claude`, `codex`) additionally strip `[jobs].agy_gemini_api_key_env`, `GITHUB_TOKEN`, `GH_TOKEN`, `SSH_AUTH_SOCK`, and ambient `AWS_*`, `*_API_KEY`, `*_SECRET*`, and `*_TOKEN` variables via both `Command::env_remove` and `bwrap --unsetenv` across **all** sandbox modes (including `worker_sandbox = "off"`). All per-harness pass-through toggles default to **`false`** (keeping `claude` and `codex` workers on user subscriptions rather than API billing unless explicitly opted in):
  - `[jobs].agy_pass_gemini_api_key = false` and optional dedicated `[jobs].agy_gemini_api_key_env` (ASCII `[A-Z0-9_]+`, injected via process env, never argv, and scrubbed from `claude`/`codex`/plain children). `GEMINI_API_KEY` is **never** passed based on `~/.gemini/antigravity-cli/settings.json`.
  - `[jobs].claude_pass_anthropic_api_key = false`: passes `ANTHROPIC_API_KEY` **only** to `claude` when explicitly set to `true` (never to `agy`, `codex`, or plain children).
  - `[jobs].codex_pass_openai_api_key = false`: passes `OPENAI_API_KEY` **only** to `codex` when explicitly set to `true` (never to `agy`, `claude`, or plain children).
  - `GOOGLE_API_KEY`, `ANTHROPIC_WORKSPACE_ID`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`, and `ORCA_*` are always scrubbed with no pass-through toggle.
  - **Secret storage guidance:** Prefer storing provider API keys in `~/.config/orca/env` (`chmod 600`, loaded by `orcad.service` and hidden inside `~/.config/orca` via `bwrap --tmpfs`) rather than exporting them in `~/.bashrc` (which lives under `$HOME` and remains readable on the read-only root mount inside sandboxes and interactive shells).
- **Fail-closed sandbox modes, `bubblewrap >= 0.9` requirement & no unsafe bypass flags:** Harnesses never receive `--dangerously-skip-permissions` or `--yolo`. `WorkerSandboxMode::Bwrap` fails closed if `bwrap` or `$HOME` resolution is unavailable; both `Bwrap` and `Auto` require `bubblewrap >= 0.9` (`--tmp-overlay`) for `JobMode::Execute` and fail closed if `bwrap` is unavailable or lacks `--tmp-overlay` (`JobMode::Plan` falls back on older `bwrap < 0.9` with expanded `--ro-bind` config/plugin/skill overlays plus full session quarantine, or remains read-only with full environment scrubbing under `Auto` when `bwrap` is absent).

### 3. `O_NOFOLLOW`, Full-Ancestor Symlink Defense & Strict Permissions

- **Routines (`~/.config/orca/routines.toml`):** `RoutineStore::load` walks **all** existing ancestor directories from root down to the leaf rejecting symlinks, opens the file with OS `O_NOFOLLOW`, enforces a `128 KiB` size cap, and writes updates atomically with `0600` permissions. Only 18 allowlisted local tools (`ROUTINE_ALLOWED_TOOLS`, `<= 6` steps) are accepted.
- **Dataset exports (`orca-ctl export-dataset`):** Refuses symlinks on output paths and writes atomically with `0600` permissions, pseudonymizing and scrubbing secrets/PII by default (`--format training`, `schema_version: 1`).
- **Private state & config directories:** `orcad` creates `~/.config/orca` and `~/.local/state/orca` with `0700`, and `ledger.db`, `ui_state.json`, `$XDG_RUNTIME_DIR/orca.sock`, and `$XDG_RUNTIME_DIR/orca/browser.sock` with `0600`.

### 4. `SO_PEERCRED` UID Verification & Single-Use 128-Bit A2UI Nonces

- **Socket peer authentication & MV3 `hello` pinning:** Both `$XDG_RUNTIME_DIR/orca.sock` (`src/ipc.rs`) and `$XDG_RUNTIME_DIR/orca/browser.sock` (`src/browser.rs`, `src/bin/orca-browser-host.rs`) verify Linux `SO_PEERCRED` peer UID == daemon effective UID before processing frames, with hard frame limits (`4 MiB` NDJSON, `512 KiB` Chrome Native Messaging stdio). The browser bridge additionally enforces an exact MV3 `hello` extension ID match (`impkpchfibifmcehmadlbcgchiaccean`) within a single handshake deadline.
- **Declarative A2UI v1.1 ("Data, Not Code"):** Surfaces are constructed solely by trusted Rust builders (`src/a2ui.rs`), restricted to 13 audited primitives (`depth <= 6`, `components <= 64`), validated identically in Rust and `shell-plugin/orca.presence/Model.js`, stripped of control/Unicode bidi characters, and rendered strictly as `Text.PlainText` (never rich text or HTML).
- **Cryptographic single-use nonces:** Every interactive surface embeds a random 128-bit (32-hex) `nonce`. `SurfaceRegistry` verifies surface ID, registered `action_id`, expiry TTL (`90 s` for `ApprovalOverlay`, `12 s` for `GlanceCard`), and constant-time nonce match, then atomically consumes the surface on action resolution to eliminate replay and cross-surface forgery.

### 5. `RiskClass` Tool Separation & Execution Gates

- `gemini_tool_declarations()` exposes **55** `ReadOnly`/`Safe` tools (out of **58** declared tools) to `BrainOrchestrator`. The 3 destructive/explicit-only tools — `window_close_active` (`ReversibleWarn`), `system_lock` (`ExplicitOnly`), and `system_suspend` (`ExplicitOnly`) — plus any unknown/unrecognized LLM tool names are omitted from declarations and hard-rejected at runtime if invoked by any LLM (including attempts to invoke `system_suspend` via `omarchy_utility`). Explicit-only tools execute only from exact local Tier-0 commands (`ToolOrigin::T0Exact`).
- LLM-initiated `delegate_task(mode="execute")` is deterministically downgraded to read-only `plan` unless **both** the raw user transcript expresses explicit edit intent **and** the `gemini-decision-1` edit-veto gate approves (`requests_file_edits >= 0.20`). Execution workdirs must pass canonicalized `[jobs].allowed_workdirs` jail checks and gate behind a Polkit-style `ApprovalOverlay` (`require_execute_approval = true`).
- LLM-initiated `open_url` verifies that the target host was explicitly mentioned in user-only transcripts (never assistant or web output) or matches `[gemini].allowed_url_hosts`, rejecting embedded credentials and non-`http(s)` schemes.
- **No-hallucination approval guard:** Orca guarantees it never tells the user an approval card is displayed unless a live `ApprovalOverlay` was genuinely minted during the turn.

### 6. Untrusted-Data Taint Propagation (`LlmTurnPolicy`)

Every LLM turn runs under an atomic taint state machine (`src/actions.rs::LlmTurnPolicy`) tracking untrusted observations across `read_clipboard`, `browser_*`, `screen_inspect`, `web_search`, `system_inspect`, `bluetooth_control`, `file_*` (`file_find` content snippets, `file_preview`), `memory_recall` (past-turn/entity recall), and `get_job_details`:

- **Anti-Memory-Poisoning & Anti-Routine-Trigger Invariant (Rule 0b):** Whenever **any** untrusted taint is active (`clipboard`, `browser`, `browser_content`, `screen`, `web_search`, `local_content`, or `job_output`), `memory_save`, `memory_forget`, `memory_list`, `routine_run`, and `routine_list` are **hard-blocked** for the remainder of the turn (including parallel function calls in the same round).
- **Cross-tool exfiltration blocking:**
  - After `read_clipboard`: enforces full default-deny (matching `screen_inspect`, `web_search`, and `local_content`), blocking all side-effecting, device/OS, media, launch, clipboard (`write_clipboard`), memory, routine, timer, delegation (`delegate_task`, `control_job`), `open_url`, `screen_inspect`, `web_search`, and all `browser_*` tools.
  - After `browser_*` tools: blocks `delegate_task`, `control_job`, `open_url`, `browser_navigate`, `read_clipboard`, `write_clipboard`, `screen_inspect`, `web_search`, `browser_badges`, `browser_copy_page`, `browser_switch_tab`, `browser_tab_control`, and mutating OS tools (allowing only a single tab-pinned `browser_act` without `start_url` after user-authorized navigation/switch, never after reading page content).
  - After `screen_inspect` or `web_search`: blocks `write_clipboard`, `open_url`, `delegate_task`, `control_job`, `read_clipboard`, cross-exfiltration between screen/search, all browser tools, and mutating OS tools; omits raw tainted outputs from sliding conversation history.
  - After `get_job_details`: wraps job output in `<untrusted_job_output>` (capped at 4 KiB) and blocks delegation, clipboard, browser, vision, web search, `open_url`, and mutating OS tools.
  - After `system_inspect`, `bluetooth_control` (device names from `list`/`status`), `file_*` content previews/snippets, or `memory_recall`: sets `local_content` taint, preventing prompt injection from repository files, git logs, radio-advertised Bluetooth device names, local document text, or recalled episodes from mutating memory, triggering routines, or exfiltrating via external or side-effecting tools.
- **MV3 Browser Bridge isolation:** Accepts strictly `http://` and `https://` URLs (rejecting `chrome://`, `brave://`, `file://`, `javascript:`, `data:`, `chrome-extension://`); excludes password, file, hidden, and sensitive-autocomplete fields from snapshots and interaction; resolves targets solely via isolated-world handle maps verified against `origin`, `snapshot_epoch`, `page_key`, `node_guard`, and `elementFromPoint` occlusion checks; renders voice badges inside a closed Shadow DOM using `textContent` only; and hard-aborts autonomous runs if `is_prompt_injection >= 0.60`.
- **`browser_act` strict-JSON fallback confinement:** When `AuxiliaryDecisionGate` is unavailable and `browser_act` falls back to `BrainProvider::generate_json` (`src/browser.rs`), `recent_actions` along with all snapshot fields (`url`, `title`, `text`, `elements`, and target labels) are control-char-sanitized, HTML-escaped, and confined strictly inside `<untrusted_page origin="...">...</untrusted_page>`, while preserving every deterministic prompt-injection hard-abort, high-risk approval-overlay, and explicit allowlisted target-ID guard.

### 7. `[ledger].privacy_mode` & Local-vs-Cloud Data Boundary

- **100% Local:** Microphone capture (`pw-record`), Superwhisper offline ASR, Silero VAD / openWakeWord (opt-in, off by default with no silent fallback), Kokoro-82M / Piper TTS, Local `$0` Routines, Tier-0 commands, SQLite WAL ledger, local file index, optional local ONNX embeddings, and personal memories.
- **Cloud Boundary (on Tier-0 / routine misses only):** Sends spoken/typed transcript, bounded active thread history, minimal desktop metadata (`active_workspace`, `active_window_class`, deduplicated `open_apps` class names; `send_window_title = false` by default), and requested grounding tool outputs to your configured brain (`gemini`, `anthropic`, `openai` with stateless `store: false`, or a local/remote `openai_compatible` server). Crash triage (`[events].crash_triage_enabled = true`) scrubs hostnames, machine/boot IDs, home paths, command lines, and credentials before scoring; set `crash_triage_enabled = false` to disable completely.
- **`[ledger].privacy_mode = true`:**
  - Redacts sensitive tool payloads and summaries before writing to SQLite — including clipboard reads/writes, `get_job_details`, `bluetooth_control`, `browser_tab_control` (and other `browser_*` tools), `file_*` (`file_find`, `file_open`, `file_preview`), `system_inspect`, `web_search`, and `memory_*`.
  - Refuses `screen_inspect` outright.
  - Suppresses `<user_memory>` prompt injection and sensitive Glance/Drawer cards (via the unified `is_privacy_sensitive_tool_name` predicate covering `memory_*`, `screen_inspect`, `web_search`, `browser_*`, `write_clipboard`, `read_clipboard`, `get_job_details`, `bluetooth_control`, `file_*`, and all `system_inspect` probes).
  - Strips sensitive tools (including `system_inspect`, `get_job_details`, `bluetooth_control`, `file_*`, and `memory_recall`) from `reflex_candidates` aggregation.
- **API Tier Guidance:** When using Gemini, prefer a **Paid Tier** API key (under Paid Services terms, prompts and responses are not used to train models) rather than an unbilled Free Tier AI Studio key. Use `[ledger].retention_days` (default `30`) and `orca-ctl purge --older-than N | --all` to control local retention.

### 8. Multi-Provider Brain Transport, Model Integrity, Key Hygiene & Diagnostics

- **Shared redirect-free non-loopback HTTPS enforcement & response caps (`src/brain/mod.rs`, `src/decisions.rs`, `src/vision.rs`):** Every brain provider (`GeminiProvider`, `AnthropicProvider`, `OpenAiResponsesProvider`, `OpenAiCompatProvider`), `DecisionClient`, and `vision.rs` uses the shared hardened HTTP/2 client factory configured with `reqwest::redirect::Policy::none()` (preventing 3xx redirects from forwarding `x-api-key`, `x-goog-api-key`, or `Authorization` headers to another host), marks API key headers `set_sensitive(true)`, caps SSE and HTTP response payloads at `4 MiB`, and rejects non-loopback `http://`, embedded URL credentials, and query/fragment components (`http://` is permitted strictly for `127.0.0.1`, `::1`, and `localhost`, with outbound proxies disabled via `no_proxy()`).
- **Verified embedding model downloads (`src/embed.rs`):** Opt-in `orca-ctl download-models --embed` enforces HTTPS-only transfers, a `100 MiB` size cap, streaming SHA-256 digest verification against pinned artifact hashes, and exclusive `0600` temp-file atomic rename.
- **Least-privilege workspace-scoped Anthropic API keys:** Orca refuses silent `/v1/organizations/workspaces` auto-discovery so org-level Admin-capable keys are never silently accepted. Use a workspace-scoped `ANTHROPIC_API_KEY` directly; `anthropic_workspace_id` / `ANTHROPIC_WORKSPACE_ID` is supported strictly as an explicit opt-in.
- **`openai_compatible` key non-leakage:** `provider = "openai_compatible"` never inherits `OPENAI_API_KEY` for loopback or third-party hosts unless explicitly configured via `[brain].api_key_env` (or `api_key`), preventing accidental OpenAI credential exfiltration to local or external endpoints.
- **Secret-free live Drawer/IPC Brain switching (`brain_status`, `set_brain`, `glow_status`, `set_glow_mode`):** `ui_state.json` (`brain_options`, `brain_provider`, `brain_model`, `brain_label`) and `brain_status` expose only display labels, provider/model identifiers, and boolean availability flags — **zero** API keys, env var names, or raw endpoints are ever exposed to QML. `set_brain` validates printable ASCII model IDs over `SO_PEERCRED`-authenticated `orca.sock`, isolates candidate configs across provider boundaries, and surgically persists `[brain]` atomically (`0600`) while stripping stale cross-provider `base_url`, `api_key`, `api_key_env`, and `effort` keys so credentials or endpoints never leak onto a newly selected provider after restart.
- **Read-only diagnostics (`orca-ctl doctor`):** `orca-ctl doctor [--json]` performs a read-only check of `config.toml` (including non-fatal warnings on unknown keys), `~/.config/orca/env` (catching systemd-rejected `export` lines by line number and variable name only and loose `!= 0600` permissions without ever logging or printing secret values), and `bwrap` (including `--tmp-overlay` support) / `pasta` sandbox availability.
