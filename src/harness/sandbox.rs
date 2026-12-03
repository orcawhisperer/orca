//! Kernel-enforced unprivileged `bwrap` worker sandbox, `/usr/bin/pasta` loopback network
//! isolation, and mandatory environment scrubbing for Orca delegated harness subprocesses
//! (`agy`, `claude`, `codex`).
//!
//! Security invariants enforced unconditionally:
//! - **Mandatory multi-provider env scrubbing (all harnesses, plain children, and all modes
//!   including `Off`):** `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`,
//!   `ANTHROPIC_WORKSPACE_ID`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`, every
//!   `ORCA_*` environment variable, any configured dedicated `agy_gemini_api_key_env` variable,
//!   and any validated custom `SandboxConfig::extra_scrub_env_vars` entries are stripped from
//!   child processes via `Command::env_remove`, and ALSO via `bwrap --unsetenv` when `bwrap` is
//!   active. For delegated coding harnesses (`agy`, `claude`, `codex`), `GITHUB_TOKEN`,
//!   `GH_TOKEN`, `SSH_AUTH_SOCK`, and ambient `AWS_*`, `*_API_KEY`, `*_SECRET`, `*_SECRET_KEY`,
//!   `*_ACCESS_KEY`, and `*_TOKEN` variables (excluding opted-in pass-through keys and `XDG_*`
//!   session variables) are also stripped without affecting plain user-launched terminals.
//! - **`orcad`-owned per-harness key pass-through policy (secure by default):** All provider API
//!   keys are scrubbed for **all** harnesses and plain children by default (`false` across all
//!   opt-in flags), keeping `claude` and `codex` on user subscriptions and preventing credential
//!   leakage:
//!   - `GEMINI_API_KEY`: passed/injected ONLY into `agy` when explicitly opted in via trusted
//!     daemon config (`[jobs].agy_pass_gemini_api_key = true` or `[jobs].agy_gemini_api_key_env`),
//!     NEVER derived from sandbox-writable `~/.gemini/antigravity-cli/settings.json`. When a
//!     dedicated `[jobs].agy_gemini_api_key_env` variable is configured, its value is injected via
//!     process environment (never argv) as `GEMINI_API_KEY` ONLY into `agy` while the dedicated
//!     variable itself is scrubbed from every harness. When `bwrap` supports `--tmp-overlay`,
//!     each active harness config directory (`~/.gemini`, `~/.claude`, `~/.codex`) is mounted via
//!     `--overlay-src <dir> --tmp-overlay <dir>` so writes/creations/renames of existing OR
//!     nonexistent config/hook/skill/plugin files stay in ephemeral tmpfs and NEVER touch host.
//!     Host session stores (`~/.gemini/antigravity-cli/brain`,
//!     `~/.gemini/antigravity-cli/conversations`, `~/.claude/projects`,
//!     `~/.claude/sessions`, `~/.codex/sessions`), prompt histories (`history.jsonl`), and
//!     cross-session state directories/files are NEVER mounted read-write directly; instead each job
//!     receives a private per-job [`SessionStaging`] directory (seeded with ONLY the single
//!     resumed conversation on follow-up turns) plus `--tmpfs` quarantine masks, and safely
//!     copies back ONLY the job's own conversation using create-only / atomic non-symlink writes
//!     after exit. `~/.claude.json` is always strictly `--ro-bind`. On older `bwrap < 0.9.0`
//!     without `--tmp-overlay`, `JobMode::Execute` fails closed while `JobMode::Plan` falls back
//!     to `--bind` + expanded `--ro-bind` overlays on configs/hooks/plugins/skills plus full
//!     session quarantine.
//!   - `ANTHROPIC_API_KEY`: passed ONLY into `claude` when `[jobs].claude_pass_anthropic_api_key = true`.
//!   - `OPENAI_API_KEY`: passed ONLY into `codex` when `[jobs].codex_pass_openai_api_key = true`.
//!   - `GOOGLE_API_KEY`, `ANTHROPIC_WORKSPACE_ID`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`, and `ORCA_*`: ALWAYS scrubbed.
//! - **Loopback network isolation via `/usr/bin/pasta` (enabled by default, `NoNewPrivileges`-safe):**
//!   When `[jobs].isolate_worker_loopback = true` and `/usr/bin/pasta` is available and passes its
//!   unprivileged user/net namespace probe, [`spawn_sandboxed_child`] uses `bwrap`'s native
//!   `--unshare-user --uid 0 --gid 0 --unshare-net --info-fd <W> --block-fd <R>` handshake so
//!   `bwrap` creates its own userns + netns and mounts ALL `--tmp-overlay` layers with full userns
//!   capabilities even under `NoNewPrivileges=true` (e.g. `orcad.service`), then attaches
//!   `pasta --config-net --no-map-gw --tcp-ports none --udp-ports none --tcp-ns none --udp-ns none --dns none --quiet -P <pidfile> <child_pid>`
//!   before unblocking `--block-fd`. Once unblocked, `bwrap` drops all capabilities (`CapEff: 0`),
//!   enforces `NoNewPrivs: 1`, and `execve`s the worker with `tap0` already UP while host
//!   `127.0.0.1` / `::1` loopback listeners (such as browser DevTools ports) and gateway-remapped
//!   host loopback are unreachable and outbound internet continues to work.
//!   When host `/etc/resolv.conf` points to `systemd-resolved`'s `127.0.0.53` stub
//!   (`/run/systemd/resolve/stub-resolv.conf`), `bwrap` overlays `/run/systemd/resolve/resolv.conf`
//!   read-only onto the stub target so direct UDP/TCP DNS queries succeed inside the isolated netns.
//!   If `pasta` is absent or fails its probe (e.g. inside a nested sandbox without user namespaces),
//!   Orca logs a clear warning and falls back to running `bwrap` in the shared host network
//!   namespace (in which case host loopback ports remain reachable to workers).
//! - **Read-only root + narrow writable binds:** Mounts `/` read-only (`--ro-bind / /`),
//!   replaces `/tmp` with a private `--tmpfs /tmp`, masks `/run/user/<euid>`, `~/.config/orca`,
//!   `~/.local/state/orca`, `~/API_KEYS`, sensitive credential/browser/systemd/keyring dirs, and
//!   the other two harnesses' state dirs BEFORE applying narrow writable `--bind` mounts.
//! - **Zero mount shadowing:** Enforces bidirectional overlap checks (`path.starts_with(m) ||
//!   m.starts_with(path)`) so ancestor directories like `~/.config`, `~/.local`, or
//!   `~/.local/state` can NEVER shadow and expose masked child secrets.
//! - **Ephemeral git worktree admin overlay:** For isolated git worktrees, mounts
//!   `<repo_common_dir>/worktrees/<name>` via `--overlay-src <admin> --tmp-overlay <admin>`
//!   so `git status`/`index.lock` work in an invisible tmpfs while host `<repo>/.git/worktrees/*`
//!   is NEVER modified (preventing `commondir`/`gitdir`/`index` tampering escapes).
//! - **Strict Plan vs Execute isolation:** `JobMode::Plan` keeps `exec_workdir` strictly
//!   read-only; `JobMode::Execute` binds ONLY the assigned worktree (or non-git / no-worktree
//!   `exec_workdir`, with `<workdir>/.git` itself overlaid `--ro-bind` whenever `.git` is a real
//!   non-symlink directory or regular file, blocking `mv .git` with `EBUSY` and all `.git/*`
//!   writes/creations with `EROFS`).
//! - **Fail-closed modes & `$HOME` resolution:** `WorkerSandboxMode::Bwrap` fails closed if
//!   `bwrap` is unavailable or `$HOME` cannot be resolved via `HOME` or `/etc/passwd`.
//!   `WorkerSandboxMode::Auto` probes once via `OnceLock`; if `bwrap` is unavailable,
//!   `JobMode::Execute` **fails closed** with [`HarnessError::SandboxUnavailable`], while
//!   read-only `JobMode::Plan` logs a clear warning and falls back to direct execution with full
//!   env scrubbing.
//! - **Transient systemd scope cgroup isolation:** When user `systemd-run --user --scope` is
//!   available on the host, delegated workers are wrapped in a unique transient `.scope` cgroup
//!   with `--expand-environment=no`, a static `--description=Orca <harness> worker`, and
//!   `ManagedOOMSwap=kill`, `ManagedOOMMemoryPressure=kill`, and `OOMPolicy=kill` so
//!   `systemd-oomd` reaps a runaway worker without killing `orcad.service` (while never
//!   rewriting `$VAR`/`${VAR}`/`$$` arguments or leaking prompts into the systemd journal).

use std::collections::{HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};

use crate::harness::{
    find_in_path, is_executable_file, validate_conversation_id, HarnessError, HarnessProgress,
};
use crate::types::{is_valid_env_var_name, JobMode, JobsConfig};

/// Kernel-enforced worker sandbox mode for delegated harness subprocesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerSandboxMode {
    /// Auto-probe `bwrap` once; use `bwrap` when available. When unavailable, `JobMode::Execute`
    /// fails closed with [`HarnessError::SandboxUnavailable`], while read-only `JobMode::Plan`
    /// logs a warning and falls back to direct execution with full env scrubbing.
    #[default]
    Auto,
    /// Require unprivileged `bwrap` sandboxing; fail closed if `bwrap` is unavailable.
    Bwrap,
    /// Disable `bwrap` wrapper (mandatory environment scrubbing still applies!).
    Off,
}

impl WorkerSandboxMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bwrap => "bwrap",
            Self::Off => "off",
        }
    }

    pub(crate) fn to_u8(self) -> u8 {
        match self {
            Self::Auto => 0,
            Self::Bwrap => 1,
            Self::Off => 2,
        }
    }

    pub(crate) fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Bwrap,
            2 => Self::Off,
            _ => Self::Auto,
        }
    }
}

impl fmt::Display for WorkerSandboxMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for WorkerSandboxMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "bwrap" => Ok(Self::Bwrap),
            "off" | "none" | "disabled" => Ok(Self::Off),
            other => Err(format!(
                "invalid worker_sandbox mode '{other}' (expected 'auto', 'bwrap', or 'off')"
            )),
        }
    }
}

/// Identifies which agency harness adapter is being sandboxed for cross-harness state isolation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HarnessKind {
    Agy,
    Claude,
    Codex,
}

impl HarnessKind {
    /// Returns a strictly lowercase ASCII identifier for this harness (safe for systemd unit names).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Agy => "agy",
            Self::Claude => "claude",
            Self::Codex => "codex",
        }
    }
}

/// `orcad`-owned security policy for delegated worker sandboxes.
///
/// All credential pass-through and network-isolation decisions originate strictly from this
/// trusted daemon configuration (built from [`JobsConfig`]), NEVER from sandbox-writable harness
/// files such as `~/.gemini/antigravity-cli/settings.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxConfig {
    /// Explicitly pass `orcad`'s `GEMINI_API_KEY` through to `agy` workers (default: `false`).
    /// When `false` and `agy_gemini_api_key_env` is `None`, `GEMINI_API_KEY` is scrubbed from
    /// ALL harnesses including `agy`.
    pub agy_pass_gemini_api_key: bool,
    /// Optional dedicated environment variable name (strictly ASCII `[A-Z0-9_]+`, e.g.
    /// `"ORCA_AGY_GEMINI_API_KEY"`) whose value is injected as `GEMINI_API_KEY` ONLY into `agy`
    /// while being scrubbed from `claude`, `codex`, and all other child processes.
    pub agy_gemini_api_key_env: Option<String>,
    /// Explicitly pass `orcad`'s `ANTHROPIC_API_KEY` through to `claude` workers (default: `false`).
    /// When `false`, `ANTHROPIC_API_KEY` is scrubbed from ALL harnesses (including `claude`) and
    /// plain child processes so `claude` jobs stay on the user's Claude subscription.
    pub claude_pass_anthropic_api_key: bool,
    /// Explicitly pass `orcad`'s `OPENAI_API_KEY` through to `codex` workers (default: `false`).
    /// When `false`, `OPENAI_API_KEY` is scrubbed from ALL harnesses (including `codex`) and
    /// plain child processes so `codex` jobs stay on the user's Codex subscription.
    pub codex_pass_openai_api_key: bool,
    /// Additional custom environment variable names (each strictly ASCII `[A-Z0-9_]+`, `<= 128`
    /// bytes, e.g. a custom `[brain].api_key_env`) unconditionally scrubbed via both
    /// `Command::env_remove` and `bwrap --unsetenv` (unless equal to an explicitly opted-in
    /// pass-through key for that exact harness).
    pub extra_scrub_env_vars: Vec<String>,
    /// Isolate `bwrap` worker network namespaces via `/usr/bin/pasta` so host `127.0.0.1` / `::1`
    /// loopback ports are unreachable while outbound internet still works (default: `true`).
    pub isolate_worker_loopback: bool,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            agy_pass_gemini_api_key: false,
            agy_gemini_api_key_env: None,
            claude_pass_anthropic_api_key: false,
            codex_pass_openai_api_key: false,
            extra_scrub_env_vars: Vec::new(),
            isolate_worker_loopback: true,
        }
    }
}

impl SandboxConfig {
    /// Constructs a [`SandboxConfig`] from trusted daemon [`JobsConfig`].
    pub fn from_jobs_config(cfg: &JobsConfig) -> Self {
        Self {
            agy_pass_gemini_api_key: cfg.agy_pass_gemini_api_key,
            agy_gemini_api_key_env: cfg.agy_gemini_api_key_env.clone(),
            claude_pass_anthropic_api_key: cfg.claude_pass_anthropic_api_key,
            codex_pass_openai_api_key: cfg.codex_pass_openai_api_key,
            extra_scrub_env_vars: Vec::new(),
            isolate_worker_loopback: cfg.isolate_worker_loopback,
        }
    }

    /// Returns the validated `agy_gemini_api_key_env` variable name if configured and strictly
    /// matching ASCII `[A-Z0-9_]+` (`<= 128` bytes), or `None` otherwise.
    pub fn validated_agy_gemini_api_key_env(&self) -> Option<&str> {
        self.agy_gemini_api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|s| is_valid_env_var_name(s))
    }

    /// Validates all fields fail-closed before launching a worker subprocess.
    pub fn validate(&self) -> Result<(), HarnessError> {
        if let Some(ref raw) = self.agy_gemini_api_key_env {
            let trimmed = raw.trim();
            if !trimmed.is_empty() && !is_valid_env_var_name(trimmed) {
                return Err(HarnessError::InvalidInput(format!(
                    "invalid agy_gemini_api_key_env '{trimmed}' (expected ASCII [A-Z0-9_]+, <= 128 bytes)"
                )));
            }
        }
        for raw in &self.extra_scrub_env_vars {
            if !is_valid_env_var_name(raw) {
                return Err(HarnessError::InvalidInput(format!(
                    "invalid extra_scrub_env_vars entry '{raw}' (expected ASCII [A-Z0-9_]+, <= 128 bytes)"
                )));
            }
        }
        Ok(())
    }
}

/// Specification passed to [`build_sandboxed_command`] to construct a hardened harness subprocess.
#[derive(Debug, Clone)]
pub struct SandboxSpec {
    pub mode: WorkerSandboxMode,
    pub harness: HarnessKind,
    pub job_mode: JobMode,
    pub exec_workdir: PathBuf,
    pub worktree_path: Option<PathBuf>,
    pub worktree_git_admin_dir: Option<PathBuf>,
    pub bwrap_bin: Option<PathBuf>,
    pub pasta_bin: Option<PathBuf>,
    pub config: SandboxConfig,
    /// Optional per-job private session staging directory mounted over the active harness's
    /// session directory (`~/.claude/projects`, `~/.codex/sessions`, or
    /// `~/.gemini/antigravity-cli/brain`) so host sessions are quarantined from reads and writes.
    pub session_staging_dir: Option<PathBuf>,
    /// Optional per-job private zero-byte regular file mounted over `~/.claude/history.jsonl`,
    /// `~/.codex/history.jsonl`, or `~/.gemini/antigravity-cli/history.jsonl` so prior prompt
    /// history is unreadable while appends succeed.
    pub empty_history_file: Option<PathBuf>,
    /// Optional per-job private Agy conversations staging directory mounted over
    /// `~/.gemini/antigravity-cli/conversations` so host conversation SQLite/proto files are
    /// quarantined from reads and writes while the job's own conversation DB persists via staging.
    pub agy_conversations_staging_dir: Option<PathBuf>,
    /// Optional per-job private directory containing zero-byte regular mask files mounted over
    /// host Agy cross-session SQLite/proto files (`conversation_summaries.db*`,
    /// `jetbox_summaries_proto.pb`, `jetski_state.pbtxt`) so reads return 0 bytes and SQLite
    /// opens cleanly without touching host state.
    pub agy_ephemeral_masks_dir: Option<PathBuf>,
}

/// Sensitive directories under `$HOME` masked unconditionally with `--tmpfs` when present.
const SENSITIVE_HOME_DIRS: &[&str] = &[
    ".ssh",
    ".gnupg",
    ".aws",
    ".kube",
    ".docker",
    ".pki",
    ".password-store",
    ".config/BraveSoftware",
    ".config/chromium",
    ".config/google-chrome",
    ".config/systemd",
    ".config/gh",
    ".config/gcloud",
    ".local/bin",
    ".local/share/keyrings",
];

/// Sensitive individual files under `$HOME` masked unconditionally with `--ro-bind /dev/null`.
const SENSITIVE_HOME_FILES: &[&str] = &[
    "API_KEYS",
    ".netrc",
    ".git-credentials",
    ".cargo/credentials.toml",
    ".npmrc",
];

/// Orca's own binaries in `~/.local/bin` that MUST NEVER be re-exposed inside the worker sandbox.
const FORBIDDEN_LOCAL_BIN_NAMES: &[&str] = &["orcad", "orca-ctl", "orca-browser-host"];

/// Maximum byte size permitted when reading git worktree pointer files (`gitdir`, `commondir`, `.git`).
const MAX_GIT_POINTER_FILE_BYTES: u64 = 8 * 1024;

/// Linux `O_NOFOLLOW` constant (architecture-dependent on Linux).
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64"
    )
))]
const LINUX_O_NOFOLLOW: i32 = 0o100_000;
#[cfg(all(
    target_os = "linux",
    not(any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64"
    ))
))]
const LINUX_O_NOFOLLOW: i32 = 0o400_000;

/// Linux `O_NONBLOCK` constant so opening a FIFO fails immediately instead of blocking.
#[cfg(target_os = "linux")]
const LINUX_O_NONBLOCK: i32 = 0x800;

/// Maximum total bytes copied back from a job's session staging directory to host (64 MiB).
pub const MAX_SESSION_COPY_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum regular files copied back from a job's session staging directory to host.
pub const MAX_SESSION_COPY_FILES: usize = 1000;

/// Maximum directory nesting depth traversed during session staging copy-back.
pub const MAX_SESSION_COPY_DEPTH: usize = 12;

/// Seeding limits when copying a single prior conversation into per-job session staging.
const MAX_CLAUDE_SEED_JSONL_BYTES: u64 = 32 * 1024 * 1024;
const MAX_CLAUDE_SEED_DIR_BYTES: u64 = 64 * 1024 * 1024;
const MAX_CLAUDE_SEED_DIR_FILES: usize = 512;
const MAX_CLAUDE_SEED_DIR_DEPTH: usize = 8;
const MAX_CODEX_SEED_BYTES: u64 = 32 * 1024 * 1024;
const MAX_CODEX_SEED_FILES: usize = 16;
const MAX_CODEX_WALK_DEPTH: usize = 4;

/// Cross-session Claude state directories under `~/.claude` masked with `--tmpfs` when present.
const CLAUDE_QUARANTINE_SUBDIRS: &[&str] = &[
    "plans",
    "file-history",
    "todos",
    "tasks",
    "debug",
    "paste-cache",
    "shell-snapshots",
    "backups",
    "jobs",
    "telemetry",
    "daemon",
    "session-env",
    "state",
];

/// Read-only files under `~/.claude` overlaid in legacy `bwrap < 0.9` Plan fallback mode.
const CLAUDE_FALLBACK_RO_FILES: &[&str] = &["settings.json", "settings.local.json", "CLAUDE.md"];

/// Read-only directories under `~/.claude` overlaid in legacy `bwrap < 0.9` Plan fallback mode.
const CLAUDE_FALLBACK_RO_DIRS: &[&str] =
    &["hooks", "plugins", "agents", "commands", "skills", "chrome"];

/// Cross-session Codex state directories under `~/.codex` masked with `--tmpfs` when present.
const CODEX_QUARANTINE_SUBDIRS: &[&str] = &[
    "archived_sessions",
    "log",
    "shell_snapshots",
    "memories",
    "sqlite",
    "tmp",
];

/// Read-only files under `~/.codex` overlaid in legacy `bwrap < 0.9` Plan fallback mode.
const CODEX_FALLBACK_RO_FILES: &[&str] = &["config.toml", "hooks.json", "AGENTS.md"];

/// Read-only directories under `~/.codex` overlaid in legacy `bwrap < 0.9` Plan fallback mode.
const CODEX_FALLBACK_RO_DIRS: &[&str] = &["hooks", "skills", "rules", "plugins"];

/// Cross-session Agy state directories under `~/.gemini/antigravity-cli` masked with `--tmpfs` when present.
const AGY_QUARANTINE_SUBDIRS: &[&str] = &[
    "daemon",
    "persistent_terminals",
    "worktrees",
    "annotations",
    "implicit",
    "cache",
    "log",
    "crashes",
    "presence",
];

/// Companion conversation file suffixes stored under `~/.gemini/antigravity-cli/conversations/<id><suffix>`.
const AGY_CONVERSATION_SUFFIXES: &[&str] = &[".db", ".db-wal", ".db-shm", ".pb"];

/// Cross-session Agy SQLite/proto files under `~/.gemini/antigravity-cli` masked with per-job
/// zero-byte regular files (or `--ro-bind /dev/null` when unstaged).
const AGY_EPHEMERAL_MASK_FILES: &[&str] = &[
    "conversation_summaries.db",
    "conversation_summaries.db-wal",
    "conversation_summaries.db-shm",
    "jetbox_summaries_proto.pb",
    "jetski_state.pbtxt",
];

/// Cached one-time availability probe for `WorkerSandboxMode::Auto`.
static AUTO_BWRAP_PROBE: OnceLock<Option<PathBuf>> = OnceLock::new();

/// Cached one-time feature probe for `bwrap --tmp-overlay` support (>= 0.9.0).
static BWRAP_TMP_OVERLAY_SUPPORT: OnceLock<bool> = OnceLock::new();

/// Cached one-time availability probe for `/usr/bin/pasta` loopback network isolation.
static PASTA_PROBE: OnceLock<Option<PathBuf>> = OnceLock::new();

/// Maximum duration to wait for the one-time `pasta` smoke probe.
const PASTA_PROBE_TIMEOUT: Duration = Duration::from_secs(2);

/// Maximum duration to wait for `bwrap --info-fd` to report `{"child-pid": N}`.
const BWRAP_INFO_FD_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum duration to wait for PID-attached `pasta` to configure `tap0` and daemonize.
const PASTA_ATTACH_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum bytes read from `bwrap --info-fd` (64 KiB).
const MAX_BWRAP_INFO_BYTES: usize = 64 * 1024;

/// Arguments passed to `/usr/bin/pasta` to create an unprivileged isolated network namespace with
/// outbound internet access while blocking ALL host loopback and gateway-remapped port access:
/// - `--config-net`: configure the tap interface, IP addresses, and default route inside the netns.
/// - `--no-map-gw`: prevent gateway IP traffic from being redirected to host `127.0.0.1` / `::1`.
/// - `--tcp-ports none`, `--udp-ports none`: disable host -> namespace port forwarding.
/// - `--tcp-ns none`, `--udp-ns none`: disable namespace -> host loopback port forwarding
///   (`pasta` defaults `-T`/`-U` to `auto`, which would otherwise expose host loopback listeners
///   such as Brave DevTools `127.0.0.1:9222`!).
/// - `--dns none`: suppress noisy `Couldn't get any nameserver address` stderr warnings when host
///   `/etc/resolv.conf` points at `systemd-resolved`'s loopback stub (`127.0.0.53`).
/// - `--quiet`: suppress informational output on stderr.
const PASTA_ISOLATION_FLAGS: &[&str] = &[
    "--config-net",
    "--no-map-gw",
    "--tcp-ports",
    "none",
    "--udp-ports",
    "none",
    "--tcp-ns",
    "none",
    "--udp-ns",
    "none",
    "--dns",
    "none",
    "--quiet",
];

/// Cached one-time availability probe for user `systemd-run --user --scope` isolation.
static SYSTEMD_SCOPE_PROBE: OnceLock<Option<PathBuf>> = OnceLock::new();

/// Maximum duration to wait for the one-time `systemd-run --user --scope` smoke probe.
const SYSTEMD_SCOPE_PROBE_TIMEOUT: Duration = Duration::from_secs(2);

/// Scope unit properties applied to every delegated worker transient `.scope` so `systemd-oomd`
/// reaps a runaway worker without killing `orcad.service`.
///
/// NOTE: Do NOT add `OOMScoreAdjust=...` — `systemd-run --scope` rejects `OOMScoreAdjust` as an
/// unknown assignment on `.scope` units.
const SYSTEMD_SCOPE_OOM_PROPERTIES: &[&str] = &[
    "--property=ManagedOOMSwap=kill",
    "--property=ManagedOOMMemoryPressure=kill",
    "--property=OOMPolicy=kill",
];

/// Computed environment-scrubbing and optional dedicated-key injection plan for a child process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HarnessEnvPlan {
    /// Environment variable names to remove via `Command::env_remove` and `bwrap --unsetenv`.
    pub remove_keys: Vec<OsString>,
    /// Optional value injected strictly via `Command::env("GEMINI_API_KEY", ...)` (NEVER in argv)
    /// when `agy_gemini_api_key_env` provides a dedicated key for `HarnessKind::Agy`.
    pub inject_gemini_api_key: Option<OsString>,
}

fn push_unique_os_key(keys: &mut Vec<OsString>, key: OsString) {
    if !keys.iter().any(|existing| existing == &key) {
        keys.push(key);
    }
}

/// Computes the strict `orcad`-owned environment plan for `harness` given `config`:
/// - ALWAYS strips `GOOGLE_API_KEY`, `ANTHROPIC_WORKSPACE_ID`, `OPENROUTER_API_KEY`,
///   `OLLAMA_API_KEY`, and every currently set `ORCA_*` key.
/// - ALWAYS strips any configured `agy_gemini_api_key_env` key from ALL harnesses (except when
///   `agy_gemini_api_key_env == "GEMINI_API_KEY"` for `Agy`).
/// - Strips `GEMINI_API_KEY` for `Claude`, `Codex`, `None`, and default `Agy`.
/// - For `HarnessKind::Agy` ONLY:
///   - If `agy_gemini_api_key_env` is configured (valid ASCII `[A-Z0-9_]+`): reads that dedicated
///     host env var; if non-empty, injects its value as `GEMINI_API_KEY` (replacing any parent
///     `GEMINI_API_KEY` without ever leaking it on argv); if unset/empty, fails closed and scrubs
///     `GEMINI_API_KEY` so `orcad`'s primary key is never silently exposed.
///   - Else if `agy_pass_gemini_api_key` is `true`: preserves parent `GEMINI_API_KEY`.
/// - Strips `ANTHROPIC_API_KEY` for ALL harnesses and plain children unless
///   `harness == Some(HarnessKind::Claude) && config.claude_pass_anthropic_api_key`.
/// - Strips `OPENAI_API_KEY` for ALL harnesses and plain children unless
///   `harness == Some(HarnessKind::Codex) && config.codex_pass_openai_api_key`.
/// - Strips every validated entry in `config.extra_scrub_env_vars` (deduplicated) unless equal to
///   an explicitly opted-in pass-through key for that exact harness.
/// - When `harness.is_some()` (delegated coding harnesses `agy`/`claude`/`codex`), ALSO strips
///   `GITHUB_TOKEN`, `GH_TOKEN`, `SSH_AUTH_SOCK`, and every currently set ambient environment
///   variable matching `AWS_*`, `*_API_KEY`, `*_SECRET`, `*_SECRET_KEY`, `*_ACCESS_KEY`, or
///   `*_TOKEN` (excluding opted-in pass-through keys for that harness and `XDG_*` session vars).
pub fn resolve_harness_env_plan(
    harness: Option<HarnessKind>,
    config: &SandboxConfig,
) -> HarnessEnvPlan {
    let dedicated_name = config.validated_agy_gemini_api_key_env();

    let (preserve_gemini_key, inject_gemini_api_key) = if harness == Some(HarnessKind::Agy) {
        if let Some(var_name) = dedicated_name {
            match std::env::var_os(var_name)
                .filter(|v| !v.is_empty() && v.to_str().is_none_or(|s| !s.trim().is_empty()))
            {
                Some(val) => (true, Some(val)),
                None => (false, None),
            }
        } else {
            (config.agy_pass_gemini_api_key, None)
        }
    } else {
        (false, None)
    };

    let preserve_anthropic_key =
        harness == Some(HarnessKind::Claude) && config.claude_pass_anthropic_api_key;
    let preserve_openai_key =
        harness == Some(HarnessKind::Codex) && config.codex_pass_openai_api_key;

    let is_opted_in_passthrough = |name: &str| -> bool {
        (preserve_gemini_key && name == "GEMINI_API_KEY")
            || (preserve_anthropic_key && name == "ANTHROPIC_API_KEY")
            || (preserve_openai_key && name == "OPENAI_API_KEY")
    };

    let mut remove_keys: Vec<OsString> = Vec::with_capacity(12 + config.extra_scrub_env_vars.len());
    if !preserve_gemini_key {
        push_unique_os_key(&mut remove_keys, OsString::from("GEMINI_API_KEY"));
    }
    push_unique_os_key(&mut remove_keys, OsString::from("GOOGLE_API_KEY"));
    if !preserve_anthropic_key {
        push_unique_os_key(&mut remove_keys, OsString::from("ANTHROPIC_API_KEY"));
    }
    push_unique_os_key(&mut remove_keys, OsString::from("ANTHROPIC_WORKSPACE_ID"));
    if !preserve_openai_key {
        push_unique_os_key(&mut remove_keys, OsString::from("OPENAI_API_KEY"));
    }
    push_unique_os_key(&mut remove_keys, OsString::from("OPENROUTER_API_KEY"));
    push_unique_os_key(&mut remove_keys, OsString::from("OLLAMA_API_KEY"));
    if let Some(var_name) = dedicated_name {
        if !(preserve_gemini_key && var_name == "GEMINI_API_KEY") {
            push_unique_os_key(&mut remove_keys, OsString::from(var_name));
        }
    }
    for var_name in &config.extra_scrub_env_vars {
        if is_valid_env_var_name(var_name) && !is_opted_in_passthrough(var_name) {
            push_unique_os_key(&mut remove_keys, OsString::from(var_name));
        }
    }

    // Union all daemon-wide Orca scrubbed keys from `crate::proc` (base provider keys, `ORCA_*`,
    // and any custom `[brain].api_key_env` / `[jobs].agy_gemini_api_key_env` registered via
    // `crate::proc::register_extra_scrubbed_env_var`), while honoring opted-in harness
    // pass-throughs for the active harness.
    for key in crate::proc::collect_orca_scrubbed_env_keys() {
        let exempted = key.to_str().is_some_and(is_opted_in_passthrough);
        if !exempted {
            push_unique_os_key(&mut remove_keys, key);
        }
    }

    let scrub_delegated_ambient = harness.is_some();
    if scrub_delegated_ambient {
        for key in ["GITHUB_TOKEN", "GH_TOKEN", "SSH_AUTH_SOCK"] {
            push_unique_os_key(&mut remove_keys, OsString::from(key));
        }
    }

    for (k, _) in std::env::vars_os() {
        if is_orca_env_key(&k) {
            push_unique_os_key(&mut remove_keys, k);
            continue;
        }
        if scrub_delegated_ambient && is_delegated_ambient_secret_key(&k) {
            let exempted = k.to_str().is_some_and(is_opted_in_passthrough);
            if !exempted {
                push_unique_os_key(&mut remove_keys, k);
            }
        }
    }

    HarnessEnvPlan {
        remove_keys,
        inject_gemini_api_key,
    }
}

/// Collects environment variable names that MUST be stripped for a child process according to
/// `orcad`-owned [`SandboxConfig`].
pub fn collect_scrubbed_env_keys_for_harness(
    harness: Option<HarnessKind>,
    config: &SandboxConfig,
) -> Vec<OsString> {
    resolve_harness_env_plan(harness, config).remove_keys
}

/// Collects all environment variable names that MUST be stripped from every non-allowlisted child:
/// `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, `ANTHROPIC_WORKSPACE_ID`,
/// `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`, and every currently set `ORCA_*` key.
pub fn collect_scrubbed_env_keys() -> Vec<OsString> {
    collect_scrubbed_env_keys_for_harness(None, &SandboxConfig::default())
}

fn is_orca_env_key(key: &OsStr) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        key.as_bytes().starts_with(b"ORCA_")
    }
    #[cfg(not(unix))]
    {
        key.to_string_lossy().starts_with("ORCA_")
    }
}

/// Returns `true` when an ambient environment variable name matches a sensitive credential pattern
/// (`AWS_*`, `*_API_KEY`, `*_SECRET`, `*_SECRET_KEY`, `*_ACCESS_KEY`, `*_TOKEN`) that must be
/// stripped from delegated coding harness subprocesses, while preserving non-secret desktop/session
/// variables such as `XDG_SESSION_TOKEN` and `XDG_ACTIVATION_TOKEN`.
fn is_delegated_ambient_secret_key(key: &OsStr) -> bool {
    let Some(name) = key.to_str() else {
        return false;
    };
    let upper = name.to_ascii_uppercase();
    if upper.starts_with("XDG_") {
        return false;
    }
    upper.starts_with("AWS_")
        || upper.ends_with("_API_KEY")
        || upper.ends_with("_SECRET")
        || upper.ends_with("_SECRET_KEY")
        || upper.ends_with("_ACCESS_KEY")
        || upper.ends_with("_TOKEN")
}

fn apply_harness_env_plan(cmd: &mut tokio::process::Command, plan: &HarnessEnvPlan) {
    for key in &plan.remove_keys {
        cmd.env_remove(key);
    }
    if let Some(ref val) = plan.inject_gemini_api_key {
        cmd.env("GEMINI_API_KEY", val);
    }
}

fn apply_std_harness_env_plan(cmd: &mut std::process::Command, plan: &HarnessEnvPlan) {
    for key in &plan.remove_keys {
        cmd.env_remove(key);
    }
    if let Some(ref val) = plan.inject_gemini_api_key {
        cmd.env("GEMINI_API_KEY", val);
    }
}

/// Strips `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
/// `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`, and every `ORCA_*` environment variable from a
/// `tokio::process::Command`. Applied unconditionally even when `WorkerSandboxMode::Off`.
pub fn scrub_child_env(cmd: &mut tokio::process::Command) {
    for key in collect_scrubbed_env_keys() {
        cmd.env_remove(key);
    }
}

/// Harness-aware variant of [`scrub_child_env`]: enforces `orcad`-owned [`SandboxConfig`] policy,
/// always stripping `GOOGLE_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`, `ORCA_*`, any
/// dedicated `agy_gemini_api_key_env` var, and any custom `extra_scrub_env_vars`, while passing
/// `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, or `OPENAI_API_KEY` ONLY into their respective harness
/// when explicitly opted in.
pub fn scrub_child_env_for_harness(
    cmd: &mut tokio::process::Command,
    harness: Option<HarnessKind>,
    config: &SandboxConfig,
) {
    let plan = resolve_harness_env_plan(harness, config);
    apply_harness_env_plan(cmd, &plan);
}

/// Strips `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
/// `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`, and every `ORCA_*` environment variable from a
/// `std::process::Command`.
pub fn scrub_std_child_env(cmd: &mut std::process::Command) {
    for key in collect_scrubbed_env_keys() {
        cmd.env_remove(key);
    }
}

/// Harness-aware variant of [`scrub_std_child_env`].
pub fn scrub_std_child_env_for_harness(
    cmd: &mut std::process::Command,
    harness: Option<HarnessKind>,
    config: &SandboxConfig,
) {
    let plan = resolve_harness_env_plan(harness, config);
    apply_std_harness_env_plan(cmd, &plan);
}

/// Resolves the default host `bwrap` binary (`/usr/bin/bwrap` or `$PATH` lookup).
pub fn resolve_bwrap_bin(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return is_executable_file(p).then(|| p.to_path_buf());
    }
    let standard = PathBuf::from("/usr/bin/bwrap");
    if is_executable_file(&standard) {
        return Some(standard);
    }
    find_in_path("bwrap")
}

fn resolve_true_bin() -> &'static str {
    if is_executable_file(Path::new("/usr/bin/true")) {
        "/usr/bin/true"
    } else if is_executable_file(Path::new("/bin/true")) {
        "/bin/true"
    } else {
        "true"
    }
}

/// Runs a lightweight smoke probe
/// (`bwrap --ro-bind / / --unshare-pid --unshare-ipc --unshare-uts --die-with-parent true`)
/// to verify unprivileged user+PID+IPC+UTS namespaces actually work on this host/kernel.
pub fn probe_bwrap_binary(bwrap_bin: &Path) -> bool {
    if !is_executable_file(bwrap_bin) {
        return false;
    }
    let true_bin = resolve_true_bin();
    let mut cmd = std::process::Command::new(bwrap_bin);
    cmd.args([
        "--ro-bind",
        "/",
        "/",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--die-with-parent",
        "--",
        true_bin,
    ])
    .stdin(std::process::Stdio::null())
    .stdout(std::process::Stdio::null())
    .stderr(std::process::Stdio::null());
    scrub_std_child_env(&mut cmd);
    cmd.status().is_ok_and(|st| st.success())
}

/// Probes host `bwrap` availability once and caches the resolved binary path.
pub fn probe_bwrap_available() -> Option<PathBuf> {
    AUTO_BWRAP_PROBE
        .get_or_init(|| {
            let bin = resolve_bwrap_bin(None)?;
            probe_bwrap_binary(&bin).then_some(bin)
        })
        .clone()
}

fn probe_bwrap_tmp_overlay_binary(bwrap_bin: &Path) -> bool {
    if !is_executable_file(bwrap_bin) {
        return false;
    }
    let mut cmd = std::process::Command::new(bwrap_bin);
    cmd.arg("--help")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    scrub_std_child_env(&mut cmd);
    cmd.output().is_ok_and(|out| {
        out.status.success() && String::from_utf8_lossy(&out.stdout).contains("--tmp-overlay")
    })
}

/// Probes once via `bwrap --help` whether the host `bwrap` binary supports `--tmp-overlay`
/// (>= 0.9.0). Safe offline and inside restricted sandboxes (needs no user namespaces).
pub fn bwrap_supports_tmp_overlay() -> bool {
    *BWRAP_TMP_OVERLAY_SUPPORT.get_or_init(|| {
        resolve_bwrap_bin(None).is_some_and(|bin| probe_bwrap_tmp_overlay_binary(&bin))
    })
}

/// Resolves the host `pasta` binary (`/usr/bin/pasta` or `$PATH` lookup) for unprivileged
/// loopback network isolation.
pub fn resolve_pasta_bin(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return is_executable_file(p).then(|| p.to_path_buf());
    }
    let standard = PathBuf::from("/usr/bin/pasta");
    if is_executable_file(&standard) {
        return Some(standard);
    }
    find_in_path("pasta")
}

fn build_pasta_probe_command(pasta_bin: &Path) -> std::process::Command {
    let mut cmd = std::process::Command::new(pasta_bin);
    cmd.args(PASTA_ISOLATION_FLAGS)
        .arg("--")
        .arg(resolve_true_bin())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    scrub_std_child_env(&mut cmd);
    cmd
}

#[cfg(target_os = "linux")]
fn create_cloexec_pipe() -> io::Result<(std::os::fd::OwnedFd, std::os::fd::OwnedFd)> {
    use std::ffi::c_int;
    use std::os::fd::{FromRawFd, OwnedFd};

    const O_CLOEXEC: c_int = 1 << 19;
    extern "C" {
        fn pipe2(fds: *mut c_int, flags: c_int) -> c_int;
    }

    let mut fds = [0 as c_int; 2];
    // SAFETY: `fds` points to a valid 2-element `c_int` array.
    if unsafe { pipe2(fds.as_mut_ptr(), O_CLOEXEC) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `pipe2` succeeded and returned two newly opened, exclusively owned file descriptors.
    let read_fd = unsafe { OwnedFd::from_raw_fd(fds[0]) };
    let write_fd = unsafe { OwnedFd::from_raw_fd(fds[1]) };
    Ok((read_fd, write_fd))
}

/// Async-signal-safe helper (for `pre_exec`) that clears `FD_CLOEXEC` on `raw_fd`.
#[cfg(target_os = "linux")]
unsafe fn clear_cloexec_raw_fd(raw_fd: std::ffi::c_int) -> io::Result<()> {
    use std::ffi::c_int;

    const F_SETFD: c_int = 2;
    extern "C" {
        fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    }

    if fcntl(raw_fd, F_SETFD, 0 as c_int) == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Reads all bytes from `fd` until EOF, bounded by `max_bytes` and `deadline` via `poll(2)`.
#[cfg(target_os = "linux")]
fn read_fd_bounded_with_deadline(
    fd: std::os::fd::OwnedFd,
    max_bytes: usize,
    deadline: Instant,
) -> io::Result<Vec<u8>> {
    use std::ffi::{c_int, c_short, c_void};
    use std::os::fd::AsRawFd;

    const POLLIN: c_short = 0x0001;
    #[repr(C)]
    struct PollFd {
        fd: c_int,
        events: c_short,
        revents: c_short,
    }
    extern "C" {
        fn poll(fds: *mut PollFd, nfds: usize, timeout: c_int) -> c_int;
        fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    }

    let raw_fd = fd.as_raw_fd();
    let mut out = Vec::with_capacity(256);
    let mut chunk = [0u8; 1024];

    loop {
        let now = Instant::now();
        if now >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "timed out waiting for bwrap --info-fd",
            ));
        }
        let rem_ms = deadline
            .saturating_duration_since(now)
            .as_millis()
            .min(i32::MAX as u128) as c_int;
        let timeout_ms = rem_ms.max(1);

        let mut pfd = PollFd {
            fd: raw_fd,
            events: POLLIN,
            revents: 0,
        };
        // SAFETY: `pfd` is a valid single-element `PollFd` referencing our owned `raw_fd`.
        let ready = unsafe { poll(&mut pfd, 1, timeout_ms) };
        if ready < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if ready == 0 {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "timed out waiting for bwrap --info-fd",
            ));
        }

        // SAFETY: `chunk` is a valid writable buffer of `chunk.len()` bytes.
        let n = unsafe { read(raw_fd, chunk.as_mut_ptr().cast::<c_void>(), chunk.len()) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if n == 0 {
            return Ok(out);
        }
        let n = n as usize;
        if out.len().saturating_add(n) > max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("bwrap --info-fd exceeded {max_bytes} byte limit"),
            ));
        }
        out.extend_from_slice(&chunk[..n]);
    }
}

/// Writes `b"1"` to `bwrap`'s `--block-fd` pipe and closes the write end on return.
#[cfg(target_os = "linux")]
fn write_unblock_byte(fd: std::os::fd::OwnedFd) -> io::Result<()> {
    let mut file = fs::File::from(fd);
    file.write_all(b"1")
}

/// Parses `"child-pid"` (`u32`, `> 1`, fitting positive `pid_t`) from `bwrap --info-fd` JSON.
#[cfg(any(target_os = "linux", test))]
fn parse_bwrap_child_pid(raw: &[u8]) -> Result<u32, String> {
    let val: serde_json::Value =
        serde_json::from_slice(raw).map_err(|e| format!("invalid bwrap --info-fd JSON: {e}"))?;
    let pid_u64 = val
        .get("child-pid")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| "bwrap --info-fd JSON missing integer 'child-pid'".to_string())?;
    let pid = u32::try_from(pid_u64)
        .map_err(|_| format!("bwrap --info-fd child-pid {pid_u64} out of u32 range"))?;
    if pid <= 1 || i32::try_from(pid).is_err() {
        return Err(format!("bwrap --info-fd returned invalid child-pid {pid}"));
    }
    Ok(pid)
}

fn is_private_owned_dir(dir: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(dir) else {
        return false;
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        if meta.uid() != current_euid() {
            return false;
        }
        if meta.permissions().mode() & 0o077 != 0 {
            return false;
        }
    }
    true
}

#[cfg(target_os = "linux")]
fn read_pasta_pidfile_bounded(path: &Path) -> Option<u32> {
    let file = open_regular_file_nofollow(path).ok()?;
    let mut buf = Vec::with_capacity(32);
    file.take(64).read_to_end(&mut buf).ok()?;
    let text = std::str::from_utf8(&buf).ok()?;
    text.trim().parse::<u32>().ok()
}

#[cfg(target_os = "linux")]
fn proc_comm_starts_with_pasta(pid: u32) -> bool {
    let comm_path = PathBuf::from(format!("/proc/{pid}/comm"));
    let Ok(comm) = fs::read_to_string(&comm_path) else {
        return false;
    };
    comm.trim().starts_with("pasta")
}

#[cfg(any(target_os = "linux", test))]
fn cmdline_contains_exact_arg(cmdline: &[u8], expected_arg: &[u8]) -> bool {
    if expected_arg.is_empty() {
        return false;
    }
    cmdline.split(|&b| b == 0).any(|arg| arg == expected_arg)
}

#[cfg(target_os = "linux")]
fn proc_cmdline_contains_pidfile(pid: u32, pidfile: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    const MAX_PROC_CMDLINE_BYTES: u64 = 64 * 1024;

    let cmdline_path = PathBuf::from(format!("/proc/{pid}/cmdline"));
    let Ok(file) = fs::File::open(&cmdline_path) else {
        return false;
    };
    let mut buf = Vec::with_capacity(256);
    if file
        .take(MAX_PROC_CMDLINE_BYTES)
        .read_to_end(&mut buf)
        .is_err()
    {
        return false;
    }
    cmdline_contains_exact_arg(&buf, pidfile.as_os_str().as_bytes())
}

/// RAII cleanup guard for a PID-attached `pasta` daemon.
///
/// Normally `pasta` auto-exits as soon as `bwrap`'s network namespace disappears. On [`Drop`],
/// this guard additionally reads its pidfile (bounded, non-symlink), verifies BOTH
/// `/proc/<pid>/comm` starts with `"pasta"` AND `/proc/<pid>/cmdline` contains `self.pidfile` as
/// an exact NUL-separated argv entry to prevent PID-reuse accidents (including same-binary reuse
/// across concurrent workers), sends `SIGTERM` if still alive, and removes the pidfile (plus its
/// private `0700` temp directory when owned).
#[derive(Debug)]
struct PastaNetGuard {
    pidfile: PathBuf,
    owned_temp_dir: Option<PathBuf>,
}

impl PastaNetGuard {
    #[cfg(any(target_os = "linux", test))]
    fn create_for_staging(
        staging_dir_opt: Option<&Path>,
        staging_mounted: bool,
    ) -> io::Result<Self> {
        if staging_mounted {
            if let Some(stage_dir) = staging_dir_opt {
                if let Some(parent) = stage_dir.parent() {
                    if is_private_owned_dir(parent) {
                        let pidfile = parent.join(format!("pasta-{}.pid", uuid::Uuid::new_v4()));
                        return Ok(Self {
                            pidfile,
                            owned_temp_dir: None,
                        });
                    }
                }
            }
        }

        #[cfg(unix)]
        let dir_name = format!("orca-pasta-{}-{}", current_euid(), uuid::Uuid::new_v4());
        #[cfg(not(unix))]
        let dir_name = format!("orca-pasta-{}", uuid::Uuid::new_v4());

        let temp_dir = std::env::temp_dir().join(dir_name);
        create_private_dir(&temp_dir)?;
        let pidfile = temp_dir.join("pasta.pid");
        Ok(Self {
            pidfile,
            owned_temp_dir: Some(temp_dir),
        })
    }

    #[cfg(any(target_os = "linux", test))]
    fn pidfile(&self) -> &Path {
        &self.pidfile
    }
}

impl Drop for PastaNetGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(pasta_pid) = read_pasta_pidfile_bounded(&self.pidfile) {
            if pasta_pid > 1
                && pasta_pid != std::process::id()
                && proc_comm_starts_with_pasta(pasta_pid)
                && proc_cmdline_contains_pidfile(pasta_pid, &self.pidfile)
            {
                if let Ok(raw_pid) = i32::try_from(pasta_pid) {
                    // SAFETY: Verified `/proc/<pid>/comm` starts with `"pasta"`,
                    // `/proc/<pid>/cmdline` contains `self.pidfile` as an exact argv entry,
                    // PID > 1, and PID != current process.
                    unsafe {
                        crate::harness::sys::kill(raw_pid, crate::harness::sys::SIGTERM);
                    }
                }
            }
        }

        let _ = fs::remove_file(&self.pidfile);
        if let Some(ref dir) = self.owned_temp_dir {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

/// Builds the scrubbed `pasta` PID-attach command used by [`spawn_sandboxed_child`] to attach
/// `tap0` into `bwrap`'s already-created userns + netns before unblocking `--block-fd`.
#[cfg(any(target_os = "linux", test))]
fn build_pasta_attach_command(
    pasta_bin: &Path,
    pidfile: &Path,
    child_pid: u32,
) -> tokio::process::Command {
    let mut cmd = crate::proc::tokio_command(pasta_bin);
    cmd.args(PASTA_ISOLATION_FLAGS)
        .arg("-P")
        .arg(pidfile)
        .arg(child_pid.to_string())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    cmd
}

#[cfg(target_os = "linux")]
fn build_pasta_attach_std_command(
    pasta_bin: &Path,
    pidfile: &Path,
    child_pid: u32,
) -> std::process::Command {
    let mut cmd = crate::proc::std_command(pasta_bin);
    cmd.args(PASTA_ISOLATION_FLAGS)
        .arg("-P")
        .arg(pidfile)
        .arg(child_pid.to_string())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    cmd
}

#[cfg(target_os = "linux")]
fn wait_std_child_until(child: &mut std::process::Child, deadline: Instant) -> bool {
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return status.success(),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return false;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return false;
            }
        }
    }
}

/// Probes the REAL `NoNewPrivileges`-safe PID-attach `bwrap` + `pasta` handshake:
/// spawns `bwrap --ro-bind / / --unshare-user --uid 0 --gid 0 --unshare-net --unshare-pid
/// --die-with-parent --info-fd <W> --block-fd <R> -- /usr/bin/true`, attaches `pasta -P <pidfile>
/// <child_pid>`, unblocks `--block-fd`, and verifies both exit `0` within `PASTA_PROBE_TIMEOUT`.
#[cfg(target_os = "linux")]
fn probe_pasta_pid_attach(bwrap_bin: &Path, pasta_bin: &Path) -> bool {
    use std::os::fd::AsRawFd;
    use std::os::unix::process::CommandExt;

    let deadline = Instant::now() + PASTA_PROBE_TIMEOUT;
    let Ok((info_r, info_w)) = create_cloexec_pipe() else {
        return false;
    };
    let Ok((blk_r, blk_w)) = create_cloexec_pipe() else {
        return false;
    };
    let Ok(pasta_guard) = PastaNetGuard::create_for_staging(None, false) else {
        return false;
    };

    let info_w_raw = info_w.as_raw_fd();
    let blk_r_raw = blk_r.as_raw_fd();

    let mut bwrap_cmd = std::process::Command::new(bwrap_bin);
    bwrap_cmd
        .args([
            "--ro-bind",
            "/",
            "/",
            "--unshare-user",
            "--uid",
            "0",
            "--gid",
            "0",
            "--unshare-net",
            "--unshare-pid",
            "--die-with-parent",
            "--info-fd",
        ])
        .arg(info_w_raw.to_string())
        .arg("--block-fd")
        .arg(blk_r_raw.to_string())
        .arg("--")
        .arg(resolve_true_bin())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    scrub_std_child_env(&mut bwrap_cmd);
    // SAFETY: Clears `FD_CLOEXEC` only on `info_w_raw` and `blk_r_raw` via async-signal-safe `fcntl`.
    unsafe {
        bwrap_cmd.pre_exec(move || {
            clear_cloexec_raw_fd(info_w_raw)?;
            clear_cloexec_raw_fd(blk_r_raw)?;
            Ok(())
        });
    }

    let Ok(mut bwrap_child) = bwrap_cmd.spawn() else {
        return false;
    };
    drop(info_w);
    drop(blk_r);

    let child_pid = match read_fd_bounded_with_deadline(info_r, MAX_BWRAP_INFO_BYTES, deadline) {
        Ok(bytes) => match parse_bwrap_child_pid(&bytes) {
            Ok(pid) => pid,
            Err(_) => {
                let _ = bwrap_child.kill();
                let _ = bwrap_child.wait();
                drop(blk_w);
                return false;
            }
        },
        Err(_) => {
            let _ = bwrap_child.kill();
            let _ = bwrap_child.wait();
            drop(blk_w);
            return false;
        }
    };

    let mut pasta_cmd = build_pasta_attach_std_command(pasta_bin, pasta_guard.pidfile(), child_pid);
    let Ok(mut pasta_child) = pasta_cmd.spawn() else {
        let _ = bwrap_child.kill();
        let _ = bwrap_child.wait();
        drop(blk_w);
        return false;
    };

    if !wait_std_child_until(&mut pasta_child, deadline) {
        let _ = bwrap_child.kill();
        let _ = bwrap_child.wait();
        drop(blk_w);
        return false;
    }

    if write_unblock_byte(blk_w).is_err() {
        let _ = bwrap_child.kill();
        let _ = bwrap_child.wait();
        return false;
    }

    wait_std_child_until(&mut bwrap_child, deadline)
}

fn probe_pasta_binary_direct(pasta_bin: &Path) -> bool {
    let mut cmd = build_pasta_probe_command(pasta_bin);
    let Ok(mut child) = cmd.spawn() else {
        return false;
    };
    let deadline = Instant::now() + PASTA_PROBE_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return status.success(),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return false;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return false;
            }
        }
    }
}

/// Runs a fast, bounded smoke probe to verify unprivileged `pasta` loopback network isolation
/// works on this host and exits cleanly.
///
/// On Linux when host `bwrap` is available, probes the real `NoNewPrivileges`-safe PID-attach
/// handshake (`bwrap --unshare-user --uid 0 --gid 0 --unshare-net --info-fd --block-fd` +
/// `pasta ... -P <pidfile> <child_pid>`); otherwise falls back to the direct `pasta ... -- true`
/// smoke probe.
pub fn probe_pasta_binary(pasta_bin: &Path) -> bool {
    if !is_executable_file(pasta_bin) {
        return false;
    }
    #[cfg(target_os = "linux")]
    if let Some(bwrap_bin) = probe_bwrap_available() {
        return probe_pasta_pid_attach(&bwrap_bin, pasta_bin);
    }
    probe_pasta_binary_direct(pasta_bin)
}

/// Probes host `/usr/bin/pasta` availability once and caches the resolved binary path.
///
/// When unavailable or when unprivileged user/net namespaces fail (e.g., inside a nested sandbox),
/// logs a clear warning and returns `None` so `bwrap` falls back gracefully to the shared host
/// network namespace.
pub fn probe_pasta_available() -> Option<PathBuf> {
    PASTA_PROBE
        .get_or_init(|| {
            let Some(bin) = resolve_pasta_bin(None) else {
                warn!(
                    "pasta binary not found (/usr/bin/pasta); bwrap workers will share the host network namespace and host loopback ports remain reachable (install 'passt' for loopback isolation)"
                );
                return None;
            };
            if probe_pasta_binary(&bin) {
                info!(
                    pasta = %bin.display(),
                    "pasta loopback network isolation enabled for bwrap workers"
                );
                Some(bin)
            } else {
                warn!(
                    pasta = %bin.display(),
                    "pasta loopback isolation probe failed (unprivileged user/net namespaces unavailable); falling back to shared host network namespace for bwrap workers"
                );
                None
            }
        })
        .clone()
}

/// Warms the one-time `/usr/bin/pasta` loopback isolation probe (`OnceLock`).
///
/// Intended to be called inside `tokio::task::spawn_blocking` during daemon startup so the
/// bounded (up to 2s) probe does not block a Tokio worker thread on the first delegated job.
pub fn warmup_pasta_probe() {
    let _ = probe_pasta_available();
}

/// Wraps an inner command in `/usr/bin/pasta` so it executes inside a fresh unprivileged network
/// namespace with outbound internet connectivity while ALL host `127.0.0.1` / `::1` loopback
/// listeners and gateway-remapped loopback traffic are blocked.
///
/// NOTE: Do NOT wrap `bwrap --tmp-overlay` inside `pasta` under `NoNewPrivileges=true` — `pasta`
/// drops `CAP_DAC_OVERRIDE`/`CAP_FOWNER` before `execve("bwrap")`, causing overlay mounts to fail
/// with `Permission denied`. For `bwrap` workers, use [`spawn_sandboxed_child`], which attaches
/// `pasta` to `bwrap`'s already-created userns+netns via `--info-fd` / `--block-fd`.
///
/// Copies `inner_cmd`'s program, arguments, `current_dir`, and ALL `env` / `env_remove` mutations
/// verbatim onto the wrapper command, and attaches `PR_SET_PDEATHSIG(SIGKILL)` on Linux.
pub fn wrap_command_with_pasta(
    pasta_bin: &Path,
    inner_cmd: tokio::process::Command,
) -> tokio::process::Command {
    let std_inner = inner_cmd.as_std();
    let mut wrapped = tokio::process::Command::new(pasta_bin);
    wrapped
        .args(PASTA_ISOLATION_FLAGS)
        .arg("--")
        .arg(std_inner.get_program())
        .args(std_inner.get_args());

    if let Some(cwd) = std_inner.get_current_dir() {
        wrapped.current_dir(cwd);
    }

    for (key, val) in std_inner.get_envs() {
        match val {
            Some(v) => {
                wrapped.env(key, v);
            }
            None => {
                wrapped.env_remove(key);
            }
        }
    }

    #[cfg(target_os = "linux")]
    attach_pdeathsig(&mut wrapped);

    wrapped
}

fn resolve_effective_pasta(spec: &SandboxSpec) -> Option<PathBuf> {
    if !spec.config.isolate_worker_loopback {
        return None;
    }
    if let Some(ref explicit) = spec.pasta_bin {
        match resolve_pasta_bin(Some(explicit)).filter(|p| probe_pasta_binary(p)) {
            Some(bin) => Some(bin),
            None => {
                warn!(
                    pasta = %explicit.display(),
                    "configured pasta binary unavailable or failed probe; falling back to shared host network namespace for bwrap worker"
                );
                None
            }
        }
    } else {
        probe_pasta_available()
    }
}

/// When `pasta` isolates loopback (`--tcp-ns none --udp-ns none`), hosts using `systemd-resolved`'s
/// loopback stub (`/etc/resolv.conf` -> `/run/systemd/resolve/stub-resolv.conf` containing
/// `127.0.0.53`) cannot answer direct UDP/TCP DNS queries on `127.0.0.53:53` inside the isolated
/// netns. Overlaying `/run/systemd/resolve/resolv.conf` read-only onto the canonical stub target
/// preserves direct DNS resolution over `pasta`'s outbound NAT while keeping host loopback blocked.
fn maybe_push_pasta_dns_resolv_bind(bwrap_args: &mut Vec<OsString>) {
    const STUB_RESOLV: &str = "/run/systemd/resolve/stub-resolv.conf";
    const UPSTREAM_RESOLV: &str = "/run/systemd/resolve/resolv.conf";

    let Ok(canon_etc) = fs::canonicalize("/etc/resolv.conf") else {
        return;
    };
    if canon_etc != Path::new(STUB_RESOLV) {
        return;
    }
    let stub_ok = fs::symlink_metadata(STUB_RESOLV)
        .is_ok_and(|m| m.file_type().is_file() && !m.file_type().is_symlink());
    let upstream_ok = fs::symlink_metadata(UPSTREAM_RESOLV)
        .is_ok_and(|m| m.file_type().is_file() && !m.file_type().is_symlink());
    if stub_ok && upstream_ok {
        bwrap_args.push(OsString::from("--ro-bind"));
        bwrap_args.push(OsString::from(UPSTREAM_RESOLV));
        bwrap_args.push(OsString::from(STUB_RESOLV));
    }
}

fn has_non_empty_xdg_runtime_dir() -> bool {
    std::env::var_os("XDG_RUNTIME_DIR")
        .is_some_and(|v| !v.is_empty() && v.to_str().is_none_or(|s| !s.trim().is_empty()))
}

/// Resolves the host `systemd-run` binary (`/usr/bin/systemd-run` or `$PATH` lookup).
pub fn resolve_systemd_run_bin() -> Option<PathBuf> {
    let standard = PathBuf::from("/usr/bin/systemd-run");
    if is_executable_file(&standard) {
        return Some(standard);
    }
    find_in_path("systemd-run")
}

fn build_systemd_scope_probe_command(systemd_run_bin: &Path) -> std::process::Command {
    let mut cmd = std::process::Command::new(systemd_run_bin);
    cmd.args(["--user", "--scope", "--quiet", "--expand-environment=no"])
        .args(SYSTEMD_SCOPE_OOM_PROPERTIES)
        .arg("--")
        .arg(resolve_true_bin())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    scrub_std_child_env(&mut cmd);
    cmd
}

/// Runs a fast, bounded smoke probe (`systemd-run --user --scope --quiet --expand-environment=no ... -- /usr/bin/true`)
/// to verify transient user `.scope` cgroup isolation with `--expand-environment=no` and OOM
/// properties works on this host.
///
/// Including `--expand-environment=no` in the probe ensures older systemd (< 254) that rejects
/// the flag fails the probe cleanly and falls back to running without a scope wrapper instead of
/// failing later at job launch.
pub fn probe_systemd_scope_binary(systemd_run_bin: &Path) -> bool {
    if !is_executable_file(systemd_run_bin) || !has_non_empty_xdg_runtime_dir() {
        return false;
    }
    let mut cmd = build_systemd_scope_probe_command(systemd_run_bin);

    let Ok(mut child) = cmd.spawn() else {
        return false;
    };
    let deadline = Instant::now() + SYSTEMD_SCOPE_PROBE_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return status.success(),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return false;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return false;
            }
        }
    }
}

/// Probes host `systemd-run --user --scope` availability once and caches the resolved binary path.
///
/// Returns `Some(systemd_run_bin)` iff `XDG_RUNTIME_DIR` is non-empty and the bounded transient
/// `.scope` probe exits `0`; otherwise returns `None` so CI, containers, and non-systemd hosts
/// fall back gracefully with zero errors.
pub fn probe_systemd_scope_available() -> Option<PathBuf> {
    SYSTEMD_SCOPE_PROBE
        .get_or_init(|| {
            if !has_non_empty_xdg_runtime_dir() {
                debug!("XDG_RUNTIME_DIR unset or empty; disabling systemd user scope wrapper");
                return None;
            }
            let Some(bin) = resolve_systemd_run_bin() else {
                debug!("systemd-run not found; disabling systemd user scope wrapper");
                return None;
            };
            if probe_systemd_scope_binary(&bin) {
                info!(
                    systemd_run = %bin.display(),
                    "systemd user transient scope cgroup isolation enabled for delegated workers"
                );
                Some(bin)
            } else {
                debug!(
                    systemd_run = %bin.display(),
                    "systemd user transient scope probe failed; falling back without scope wrapper"
                );
                None
            }
        })
        .clone()
}

/// Warms the one-time `systemd-run --user --scope` availability probe (`OnceLock`).
///
/// Intended to be called inside `tokio::task::spawn_blocking` during daemon startup so the
/// bounded (up to 2s) probe does not block a Tokio worker thread on the first delegated job.
pub fn warmup_systemd_scope_probe() {
    let _ = probe_systemd_scope_available();
}

/// Attaches `PR_SET_PDEATHSIG(SIGKILL)` via `pre_exec` on Linux so a child subprocess is
/// terminated immediately by the kernel if its parent dies unexpectedly.
#[cfg(target_os = "linux")]
fn attach_pdeathsig(cmd: &mut tokio::process::Command) {
    use std::ffi::{c_int, c_ulong};

    const PR_SET_PDEATHSIG: c_int = 1;
    const SIGKILL: c_int = 9;
    const ZERO: c_ulong = 0;

    extern "C" {
        fn getpid() -> c_int;
        fn getppid() -> c_int;
        fn prctl(option: c_int, ...) -> c_int;
        fn _exit(status: c_int) -> !;
    }

    // Capture the parent PID before `fork()` so we also catch a parent exit in the narrow window
    // between `fork()` and `prctl(PR_SET_PDEATHSIG, SIGKILL)`.
    // SAFETY: `getpid` is always safe to call and has no preconditions.
    let parent_pid = unsafe { getpid() };

    // SAFETY: Runs in the forked child before `execve` and invokes ONLY async-signal-safe
    // syscalls (`prctl`, `getppid`, `_exit`) plus zero-allocation `io::Error::last_os_error()`.
    unsafe {
        cmd.pre_exec(move || {
            if prctl(PR_SET_PDEATHSIG, SIGKILL as c_ulong, ZERO, ZERO, ZERO) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            if getppid() != parent_pid {
                _exit(128 + SIGKILL);
            }
            Ok(())
        });
    }
}

/// Wraps `inner_cmd` in an isolated transient user systemd `.scope` via
/// `systemd-run --user --scope --quiet --expand-environment=no` with a static
/// `--description=Orca <harness> worker` so `systemd-oomd` reaps a runaway worker without killing
/// `orcad.service`, systemd >= 258 never expands `$VAR`/`${VAR}`/`$$` in delegated arguments, and
/// plaintext delegated goals are never leaked to the persistent systemd journal.
///
/// Copies `inner_cmd`'s program, arguments, `current_dir`, and ALL `env` / `env_remove` mutations
/// verbatim onto the wrapper command (preserving both secret scrubbing and user systemd bus env),
/// and re-attaches `PR_SET_PDEATHSIG(SIGKILL)` on Linux so parent-death cleanup is preserved.
pub fn wrap_command_with_systemd_scope(
    systemd_run_bin: &Path,
    harness: HarnessKind,
    inner_cmd: tokio::process::Command,
) -> tokio::process::Command {
    let mut uuid_buf = uuid::Uuid::encode_buffer();
    let short_id = &uuid::Uuid::new_v4().simple().encode_lower(&mut uuid_buf)[..8];
    let unit_name = format!("orca-worker-{}-{short_id}", harness.as_str());
    let description = format!("Orca {} worker", harness.as_str());

    let std_inner = inner_cmd.as_std();
    let mut wrapped = tokio::process::Command::new(systemd_run_bin);
    wrapped
        .args(["--user", "--scope", "--quiet", "--expand-environment=no"])
        .arg(format!("--unit={unit_name}"))
        .arg(format!("--description={description}"))
        .args(SYSTEMD_SCOPE_OOM_PROPERTIES)
        .arg("--")
        .arg(std_inner.get_program())
        .args(std_inner.get_args());

    if let Some(cwd) = std_inner.get_current_dir() {
        wrapped.current_dir(cwd);
    }

    for (key, val) in std_inner.get_envs() {
        match val {
            Some(v) => {
                wrapped.env(key, v);
            }
            None => {
                wrapped.env_remove(key);
            }
        }
    }

    #[cfg(target_os = "linux")]
    attach_pdeathsig(&mut wrapped);

    info!(
        unit = %unit_name,
        harness = harness.as_str(),
        "wrapping delegated worker in transient systemd scope"
    );

    wrapped
}

/// Result returned by [`build_sandboxed_command_with_meta`], carrying both the hardened child
/// [`tokio::process::Command`] and whether `spec.session_staging_dir` was actually bind-mounted
/// inside `bwrap`.
///
/// `staging_mounted` is `true` ONLY when `bwrap` was constructed AND `spec.session_staging_dir`
/// was `Some(...)` AND the session staging bind mount was emitted; it is strictly `false` on
/// direct execution (`WorkerSandboxMode::Off` or `WorkerSandboxMode::Auto` + `JobMode::Plan`
/// fallback without `bwrap`).
///
/// NOTE: `pasta` loopback network isolation does NOT wrap `bwrap` here (wrapping `bwrap` inside
/// `pasta` drops `CAP_DAC_OVERRIDE`/`CAP_FOWNER` before `execve("bwrap")` and breaks
/// `--tmp-overlay` under `NoNewPrivileges=true`). Production callers MUST use
/// [`spawn_sandboxed_child`], which attaches `pasta` via `bwrap`'s `--info-fd` / `--block-fd`
/// PID-attach handshake.
#[derive(Debug)]
pub struct BuiltSandboxCommand {
    pub command: tokio::process::Command,
    pub staging_mounted: bool,
}

/// Handle returned by [`spawn_sandboxed_child`] wrapping the spawned sandboxed child process,
/// whether `spec.session_staging_dir` was bind-mounted inside `bwrap`, and an optional RAII
/// [`PastaNetGuard`] that cleans up the PID-attached `pasta` daemon and pidfile on drop.
#[derive(Debug)]
pub struct SpawnedSandboxedChild {
    pub child: tokio::process::Child,
    pub staging_mounted: bool,
    _pasta_guard: Option<PastaNetGuard>,
}

impl SpawnedSandboxedChild {
    /// Awaits the spawned child to completion and collects stdout/stderr while keeping any
    /// attached [`PastaNetGuard`] alive until the child has exited.
    pub async fn wait_with_output(self) -> io::Result<std::process::Output> {
        let Self {
            child,
            _pasta_guard,
            ..
        } = self;
        let out = child.wait_with_output().await;
        drop(_pasta_guard);
        out
    }
}

enum SandboxLaunchPlan {
    Direct,
    Bwrap {
        bwrap_bin: PathBuf,
        use_tmp_overlay: bool,
        pasta_bin: Option<PathBuf>,
    },
}

fn resolve_sandbox_launch_plan(
    spec: &SandboxSpec,
    include_pasta: bool,
) -> Result<SandboxLaunchPlan, HarnessError> {
    if spec.exec_workdir.as_os_str().is_empty() {
        return Err(HarnessError::InvalidInput(
            "sandbox exec_workdir cannot be empty".to_string(),
        ));
    }
    spec.config.validate()?;

    match spec.mode {
        WorkerSandboxMode::Off => Ok(SandboxLaunchPlan::Direct),
        WorkerSandboxMode::Bwrap => {
            let bwrap_bin = resolve_bwrap_bin(spec.bwrap_bin.as_deref()).ok_or_else(|| {
                let requested = spec
                    .bwrap_bin
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "/usr/bin/bwrap".to_string());
                HarnessError::Unavailable(format!(
                    "worker_sandbox='bwrap' requires bubblewrap, but '{requested}' was not found or is not executable"
                ))
            })?;
            if !probe_bwrap_binary(&bwrap_bin) {
                return Err(HarnessError::Unavailable(format!(
                    "worker_sandbox='bwrap' failed namespace probe with '{}' (unprivileged user/pid namespaces unavailable)",
                    bwrap_bin.display()
                )));
            }
            let use_tmp_overlay =
                resolve_effective_tmp_overlay(&bwrap_bin, spec.bwrap_bin.is_some());
            if spec.job_mode == JobMode::Execute && !use_tmp_overlay {
                return Err(HarnessError::SandboxUnavailable(
                    "bubblewrap >= 0.9 (--tmp-overlay) is required for Execute jobs to prevent harness config/plugin tampering (upgrade bubblewrap or use Plan mode)".to_string(),
                ));
            }
            let pasta_bin = if include_pasta {
                resolve_effective_pasta(spec)
            } else {
                None
            };
            Ok(SandboxLaunchPlan::Bwrap {
                bwrap_bin,
                use_tmp_overlay,
                pasta_bin,
            })
        }
        WorkerSandboxMode::Auto => {
            let bwrap_opt = if let Some(ref explicit) = spec.bwrap_bin {
                resolve_bwrap_bin(Some(explicit)).filter(|p| probe_bwrap_binary(p))
            } else {
                probe_bwrap_available()
            };
            if let Some(bwrap_bin) = bwrap_opt {
                let use_tmp_overlay =
                    resolve_effective_tmp_overlay(&bwrap_bin, spec.bwrap_bin.is_some());
                if spec.job_mode == JobMode::Execute && !use_tmp_overlay {
                    return Err(HarnessError::SandboxUnavailable(
                        "bubblewrap >= 0.9 (--tmp-overlay) is required for Execute jobs to prevent harness config/plugin tampering (upgrade bubblewrap or use Plan mode)".to_string(),
                    ));
                }
                let pasta_bin = if include_pasta {
                    resolve_effective_pasta(spec)
                } else {
                    None
                };
                Ok(SandboxLaunchPlan::Bwrap {
                    bwrap_bin,
                    use_tmp_overlay,
                    pasta_bin,
                })
            } else {
                match spec.job_mode {
                    JobMode::Execute => Err(HarnessError::SandboxUnavailable(
                        "bwrap worker sandbox is unavailable on this host and execute-mode jobs fail closed under worker_sandbox='auto'; install bubblewrap (`bwrap`) or explicitly opt into `[jobs] worker_sandbox = \"off\"` in ~/.config/orca/config.toml"
                            .to_string(),
                    )),
                    JobMode::Plan => {
                        warn!(
                            "bwrap worker sandbox unavailable on this host; falling back to direct read-only plan execution with full env scrubbing"
                        );
                        Ok(SandboxLaunchPlan::Direct)
                    }
                }
            }
        }
    }
}

/// Spawns a hardened sandboxed worker subprocess for `program` + `args` according to `spec`.
///
/// Configures `stdin`/`stdout`/`stderr`, `kill_on_drop(true)`, a fresh POSIX process group
/// (`setpgid(0, 0)`), optional transient user `systemd-run --user --scope` cgroup isolation, and
/// — when `pasta` loopback isolation is active — the `NoNewPrivileges`-safe inverted handshake:
/// `bwrap --unshare-user --uid 0 --gid 0 --unshare-net --info-fd <W> --block-fd <R>` creates its
/// own userns + netns + `--tmp-overlay` mounts first, then Orca PID-attaches `pasta -P <pidfile>
/// <child_pid>` before unblocking `--block-fd` so `tap0` is UP and `127.0.0.1` is isolated before
/// `execve(program)`.
pub async fn spawn_sandboxed_child<S: AsRef<OsStr>>(
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    stdin: std::process::Stdio,
    stdout: std::process::Stdio,
    stderr: std::process::Stdio,
) -> Result<SpawnedSandboxedChild, HarnessError> {
    spawn_sandboxed_child_with_home(program, args, spec, None, stdin, stdout, stderr).await
}

/// Deterministic variant of [`spawn_sandboxed_child`] accepting an explicit `home_override`
/// (used by unit and live `bwrap` penetration tests with an isolated fake `$HOME`).
#[allow(clippy::too_many_arguments)]
pub async fn spawn_sandboxed_child_with_home<S: AsRef<OsStr>>(
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    home_override: Option<&Path>,
    stdin: std::process::Stdio,
    stdout: std::process::Stdio,
    stderr: std::process::Stdio,
) -> Result<SpawnedSandboxedChild, HarnessError> {
    let plan = resolve_sandbox_launch_plan(spec, true)?;

    match plan {
        SandboxLaunchPlan::Direct => {
            let mut cmd = build_direct_command(
                program,
                args,
                &spec.exec_workdir,
                spec.harness,
                &spec.config,
            );
            #[cfg(not(test))]
            if let Some(systemd_run_bin) = probe_systemd_scope_available() {
                cmd = wrap_command_with_systemd_scope(&systemd_run_bin, spec.harness, cmd);
            }
            cmd.stdin(stdin)
                .stdout(stdout)
                .stderr(stderr)
                .kill_on_drop(true);
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                cmd.as_std_mut().process_group(0);
            }
            let child = cmd.spawn().map_err(|e| {
                HarnessError::SpawnFailed(format!("failed to spawn {}: {e}", spec.harness.as_str()))
            })?;
            Ok(SpawnedSandboxedChild {
                child,
                staging_mounted: false,
                _pasta_guard: None,
            })
        }
        SandboxLaunchPlan::Bwrap {
            bwrap_bin,
            use_tmp_overlay,
            pasta_bin: None,
        } => {
            let (mut cmd, staging_mounted) = build_bwrap_command_with_overlay(
                &bwrap_bin,
                program,
                args,
                spec,
                home_override,
                false,
                None,
                use_tmp_overlay,
            )?;
            #[cfg(not(test))]
            if let Some(systemd_run_bin) = probe_systemd_scope_available() {
                cmd = wrap_command_with_systemd_scope(&systemd_run_bin, spec.harness, cmd);
            }
            cmd.stdin(stdin)
                .stdout(stdout)
                .stderr(stderr)
                .kill_on_drop(true);
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                cmd.as_std_mut().process_group(0);
            }
            let child = cmd.spawn().map_err(|e| {
                HarnessError::SpawnFailed(format!("failed to spawn {}: {e}", spec.harness.as_str()))
            })?;
            Ok(SpawnedSandboxedChild {
                child,
                staging_mounted,
                _pasta_guard: None,
            })
        }
        SandboxLaunchPlan::Bwrap {
            bwrap_bin,
            use_tmp_overlay,
            pasta_bin: Some(pasta_bin),
        } => {
            #[cfg(target_os = "linux")]
            {
                spawn_bwrap_with_pasta_attach(
                    &bwrap_bin,
                    &pasta_bin,
                    program,
                    args,
                    spec,
                    home_override,
                    use_tmp_overlay,
                    stdin,
                    stdout,
                    stderr,
                )
                .await
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = pasta_bin;
                let (mut cmd, staging_mounted) = build_bwrap_command_with_overlay(
                    &bwrap_bin,
                    program,
                    args,
                    spec,
                    home_override,
                    false,
                    None,
                    use_tmp_overlay,
                )?;
                cmd.stdin(stdin)
                    .stdout(stdout)
                    .stderr(stderr)
                    .kill_on_drop(true);
                #[cfg(unix)]
                {
                    use std::os::unix::process::CommandExt;
                    cmd.as_std_mut().process_group(0);
                }
                let child = cmd.spawn().map_err(|e| {
                    HarnessError::SpawnFailed(format!(
                        "failed to spawn {}: {e}",
                        spec.harness.as_str()
                    ))
                })?;
                Ok(SpawnedSandboxedChild {
                    child,
                    staging_mounted,
                    _pasta_guard: None,
                })
            }
        }
    }
}

#[cfg(target_os = "linux")]
async fn child_exited_briefly(child: &mut tokio::process::Child, max_wait: Duration) -> bool {
    let deadline = Instant::now() + max_wait;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return true,
            Ok(None) => {
                if Instant::now() >= deadline {
                    return false;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            Err(_) => return false,
        }
    }
}

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_arguments)]
async fn spawn_bwrap_with_pasta_attach<S: AsRef<OsStr>>(
    bwrap_bin: &Path,
    pasta_bin: &Path,
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    home_override: Option<&Path>,
    use_tmp_overlay: bool,
    stdin: std::process::Stdio,
    stdout: std::process::Stdio,
    stderr: std::process::Stdio,
) -> Result<SpawnedSandboxedChild, HarnessError> {
    use std::os::fd::AsRawFd;
    use std::os::unix::process::CommandExt;

    let (info_r, info_w) = create_cloexec_pipe()?;
    let (blk_r, blk_w) = create_cloexec_pipe()?;
    let info_w_raw = info_w.as_raw_fd();
    let blk_r_raw = blk_r.as_raw_fd();

    let (mut cmd, staging_mounted) = build_bwrap_command_with_overlay(
        bwrap_bin,
        program,
        args,
        spec,
        home_override,
        true,
        Some((info_w_raw, blk_r_raw)),
        use_tmp_overlay,
    )?;

    #[cfg(not(test))]
    if let Some(systemd_run_bin) = probe_systemd_scope_available() {
        cmd = wrap_command_with_systemd_scope(&systemd_run_bin, spec.harness, cmd);
    }

    let pasta_guard =
        PastaNetGuard::create_for_staging(spec.session_staging_dir.as_deref(), staging_mounted)?;

    cmd.stdin(stdin)
        .stdout(stdout)
        .stderr(stderr)
        .kill_on_drop(true);
    cmd.as_std_mut().process_group(0);

    // SAFETY: Runs in the forked child before `execve` (after `setpgid(0, 0)`) and invokes ONLY
    // async-signal-safe `fcntl(fd, F_SETFD, 0)` on `info_w` and `blk_r` so `bwrap` (including
    // through `systemd-run --user --scope`) inherits both handshake FDs while all other pipe ends
    // stay `O_CLOEXEC`.
    unsafe {
        cmd.pre_exec(move || {
            clear_cloexec_raw_fd(info_w_raw)?;
            clear_cloexec_raw_fd(blk_r_raw)?;
            Ok(())
        });
    }

    // Declare `child` AFTER `blk_w` and `pasta_guard` so even if this future is cancelled at an
    // `.await`, Rust's reverse-drop order kills `child` (`kill_on_drop(true)`) BEFORE closing
    // `blk_w`, ensuring `bwrap` can never unblock and `execve(worker)` without `pasta`.
    let mut child = cmd.spawn().map_err(|e| {
        HarnessError::SpawnFailed(format!("failed to spawn {}: {e}", spec.harness.as_str()))
    })?;
    drop(info_w);
    drop(blk_r);
    let bwrap_pid = child.id();

    let info_deadline = Instant::now() + BWRAP_INFO_FD_TIMEOUT;
    let info_read = tokio::task::spawn_blocking(move || {
        read_fd_bounded_with_deadline(info_r, MAX_BWRAP_INFO_BYTES, info_deadline)
    })
    .await;

    let info_bytes = match info_read {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(io_err)) => {
            crate::harness::terminate_process_group(
                &mut child,
                bwrap_pid,
                Duration::from_millis(500),
            )
            .await;
            drop(blk_w);
            drop(pasta_guard);
            return Err(HarnessError::SpawnFailed(format!(
                "bwrap --info-fd handshake failed for {}: {io_err}",
                spec.harness.as_str()
            )));
        }
        Err(join_err) => {
            crate::harness::terminate_process_group(
                &mut child,
                bwrap_pid,
                Duration::from_millis(500),
            )
            .await;
            drop(blk_w);
            drop(pasta_guard);
            return Err(HarnessError::SpawnFailed(format!(
                "bwrap --info-fd reader task failed for {}: {join_err}",
                spec.harness.as_str()
            )));
        }
    };

    if info_bytes.is_empty() {
        // `bwrap` (or `systemd-run`) closed `--info-fd` without emitting JSON — typically because
        // `bwrap` failed during mount setup and exited with an error on stderr. If the child has
        // already exited, return it so the adapter collects `bwrap`'s real stderr cleanly.
        if child_exited_briefly(&mut child, Duration::from_millis(500)).await {
            drop(blk_w);
            drop(pasta_guard);
            return Ok(SpawnedSandboxedChild {
                child,
                staging_mounted,
                _pasta_guard: None,
            });
        }
        crate::harness::terminate_process_group(&mut child, bwrap_pid, Duration::from_millis(500))
            .await;
        drop(blk_w);
        drop(pasta_guard);
        return Err(HarnessError::SpawnFailed(format!(
            "bwrap closed --info-fd without reporting child-pid for {}",
            spec.harness.as_str()
        )));
    }

    let child_pid = match parse_bwrap_child_pid(&info_bytes) {
        Ok(pid) => pid,
        Err(parse_err) => {
            if child_exited_briefly(&mut child, Duration::from_millis(250)).await {
                drop(blk_w);
                drop(pasta_guard);
                return Ok(SpawnedSandboxedChild {
                    child,
                    staging_mounted,
                    _pasta_guard: None,
                });
            }
            crate::harness::terminate_process_group(
                &mut child,
                bwrap_pid,
                Duration::from_millis(500),
            )
            .await;
            drop(blk_w);
            drop(pasta_guard);
            return Err(HarnessError::SpawnFailed(parse_err));
        }
    };

    let mut pasta_cmd = build_pasta_attach_command(pasta_bin, pasta_guard.pidfile(), child_pid);
    let mut pasta_child = match pasta_cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            crate::harness::terminate_process_group(
                &mut child,
                bwrap_pid,
                Duration::from_millis(500),
            )
            .await;
            drop(blk_w);
            drop(pasta_guard);
            return Err(HarnessError::SpawnFailed(format!(
                "failed to spawn pasta '{}': {e}",
                pasta_bin.display()
            )));
        }
    };
    let pasta_stderr_task = pasta_child
        .stderr
        .take()
        .map(crate::harness::spawn_bounded_stderr_drain);

    match tokio::time::timeout(PASTA_ATTACH_TIMEOUT, pasta_child.wait()).await {
        Ok(Ok(status)) if status.success() => {
            // Abort stderr drain immediately once the foreground `pasta` parent exits 0 so we
            // never block waiting for stderr EOF if the background `pasta` daemon kept it open.
            if let Some(task) = pasta_stderr_task {
                task.abort();
            }
        }
        Ok(Ok(status)) => {
            let err_detail = match pasta_stderr_task {
                Some(task) => {
                    crate::harness::collect_stderr_bounded(task, Duration::from_millis(250)).await
                }
                None => String::new(),
            };
            crate::harness::terminate_process_group(
                &mut child,
                bwrap_pid,
                Duration::from_millis(500),
            )
            .await;
            drop(blk_w);
            drop(pasta_guard);
            let detail = if err_detail.is_empty() {
                format!("exit status {status}")
            } else {
                crate::harness::truncate_chars(&err_detail, 512)
            };
            return Err(HarnessError::SpawnFailed(format!(
                "pasta failed attaching loopback isolation to bwrap child pid {child_pid}: {detail}"
            )));
        }
        Ok(Err(e)) => {
            if let Some(task) = pasta_stderr_task {
                task.abort();
            }
            let _ = pasta_child.start_kill();
            let _ = pasta_child.wait().await;
            crate::harness::terminate_process_group(
                &mut child,
                bwrap_pid,
                Duration::from_millis(500),
            )
            .await;
            drop(blk_w);
            drop(pasta_guard);
            return Err(HarnessError::SpawnFailed(format!(
                "failed waiting for pasta attach on bwrap child pid {child_pid}: {e}"
            )));
        }
        Err(_) => {
            if let Some(task) = pasta_stderr_task {
                task.abort();
            }
            let _ = pasta_child.start_kill();
            let _ = tokio::time::timeout(Duration::from_secs(1), pasta_child.wait()).await;
            crate::harness::terminate_process_group(
                &mut child,
                bwrap_pid,
                Duration::from_millis(500),
            )
            .await;
            drop(blk_w);
            drop(pasta_guard);
            return Err(HarnessError::SpawnFailed(format!(
                "pasta timed out after {}s attaching to bwrap child pid {child_pid}",
                PASTA_ATTACH_TIMEOUT.as_secs()
            )));
        }
    }

    // `tap0` is now UP and `127.0.0.1` is isolated in `child_pid`'s netns: unblock `bwrap`!
    if let Err(e) = write_unblock_byte(blk_w) {
        if e.kind() != io::ErrorKind::BrokenPipe {
            crate::harness::terminate_process_group(
                &mut child,
                bwrap_pid,
                Duration::from_millis(500),
            )
            .await;
            drop(pasta_guard);
            return Err(HarnessError::SpawnFailed(format!(
                "failed to unblock bwrap --block-fd after pasta attach: {e}"
            )));
        }
    }

    Ok(SpawnedSandboxedChild {
        child,
        staging_mounted,
        _pasta_guard: Some(pasta_guard),
    })
}

/// Builds a hardened [`tokio::process::Command`] together with sandbox metadata
/// ([`BuiltSandboxCommand::staging_mounted`]) for `program` + `args` according to `spec`.
///
/// Always scrubs provider API keys (`GEMINI_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`,
/// `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`), `ORCA_*`, and configured custom
/// scrub variables according to [`SandboxConfig`]. Never invokes a shell (`sh -c`).
///
/// Does NOT wrap `bwrap` inside `pasta` (which breaks `--tmp-overlay` under
/// `NoNewPrivileges=true`); use [`spawn_sandboxed_child`] for live execution with `pasta`
/// loopback isolation via `bwrap`'s `--info-fd` / `--block-fd` protocol.
pub fn build_sandboxed_command_with_meta<S: AsRef<OsStr>>(
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
) -> Result<BuiltSandboxCommand, HarnessError> {
    build_sandboxed_command_with_home_meta(program, args, spec, None)
}

/// Builds a hardened [`tokio::process::Command`] for `program` + `args` according to `spec`.
///
/// Always scrubs provider API keys (`GEMINI_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`,
/// `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`), `ORCA_*`, and configured custom
/// scrub variables according to [`SandboxConfig`]. Never invokes a shell (`sh -c`).
///
/// For live worker execution with `pasta` loopback isolation, use [`spawn_sandboxed_child`].
pub fn build_sandboxed_command<S: AsRef<OsStr>>(
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
) -> Result<tokio::process::Command, HarnessError> {
    Ok(build_sandboxed_command_with_meta(program, args, spec)?.command)
}

fn resolve_effective_tmp_overlay(bwrap_bin: &Path, explicit_bin: bool) -> bool {
    if explicit_bin {
        probe_bwrap_tmp_overlay_binary(bwrap_bin)
    } else {
        bwrap_supports_tmp_overlay()
    }
}

#[cfg(test)]
pub(crate) fn build_sandboxed_command_with_home<S: AsRef<OsStr>>(
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    home_override: Option<&Path>,
) -> Result<tokio::process::Command, HarnessError> {
    Ok(build_sandboxed_command_with_home_meta(program, args, spec, home_override)?.command)
}

pub(crate) fn build_sandboxed_command_with_home_meta<S: AsRef<OsStr>>(
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    home_override: Option<&Path>,
) -> Result<BuiltSandboxCommand, HarnessError> {
    // Do NOT prepend `pasta` around `bwrap` in the old broken order; `pasta` loopback isolation
    // attaches via `spawn_sandboxed_child`'s `--info-fd` / `--block-fd` handshake.
    let (cmd, staging_mounted) = match resolve_sandbox_launch_plan(spec, false)? {
        SandboxLaunchPlan::Direct => (
            build_direct_command(
                program,
                args,
                &spec.exec_workdir,
                spec.harness,
                &spec.config,
            ),
            false,
        ),
        SandboxLaunchPlan::Bwrap {
            bwrap_bin,
            use_tmp_overlay,
            ..
        } => build_bwrap_command_with_overlay(
            &bwrap_bin,
            program,
            args,
            spec,
            home_override,
            false,
            None,
            use_tmp_overlay,
        )?,
    };

    #[cfg(not(test))]
    if let Some(systemd_run_bin) = probe_systemd_scope_available() {
        return Ok(BuiltSandboxCommand {
            command: wrap_command_with_systemd_scope(&systemd_run_bin, spec.harness, cmd),
            staging_mounted,
        });
    }

    Ok(BuiltSandboxCommand {
        command: cmd,
        staging_mounted,
    })
}

fn build_direct_command<S: AsRef<OsStr>>(
    program: &Path,
    args: &[S],
    exec_workdir: &Path,
    harness: HarnessKind,
    config: &SandboxConfig,
) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args).current_dir(exec_workdir);
    scrub_child_env_for_harness(&mut cmd, Some(harness), config);
    #[cfg(target_os = "linux")]
    attach_pdeathsig(&mut cmd);
    cmd
}

#[cfg(unix)]
fn current_euid() -> u32 {
    extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: `geteuid` is always safe to call and has no preconditions.
    unsafe { geteuid() }
}

/// Resolves the current user's home directory from `/etc/passwd` by effective UID
/// (thread-safe fallback when `HOME` is unset or empty).
#[cfg(unix)]
fn passwd_home_for_euid(euid: u32) -> Option<PathBuf> {
    let content = fs::read_to_string("/etc/passwd").ok()?;
    let target_uid = euid.to_string();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut fields = trimmed.split(':');
        let _name = fields.next()?;
        let _pw = fields.next()?;
        let uid_str = fields.next()?;
        let _gid = fields.next()?;
        let _gecos = fields.next()?;
        let home_str = fields.next()?;
        if uid_str == target_uid {
            let trimmed_home = home_str.trim();
            if !trimmed_home.is_empty() {
                let p = PathBuf::from(trimmed_home);
                if p.is_absolute() {
                    return Some(p);
                }
            }
        }
    }
    None
}

/// Resolves a verified non-empty absolute `$HOME` directory for mandatory sandbox masking.
///
/// Treats empty/whitespace `HOME` as unset, falls back to `/etc/passwd` lookup for `geteuid()`,
/// and **fails closed** rather than silently skipping `$HOME` masks if no valid home directory
/// can be determined.
fn resolve_effective_home(home_override: Option<&Path>) -> Result<PathBuf, HarnessError> {
    if let Some(h) = home_override {
        let trimmed_empty =
            h.as_os_str().is_empty() || h.to_str().is_some_and(|s| s.trim().is_empty());
        if trimmed_empty || !h.is_absolute() {
            return Err(HarnessError::InvalidInput(format!(
                "sandbox home override '{}' must be a non-empty absolute path",
                h.display()
            )));
        }
        return Ok(fs::canonicalize(h).unwrap_or_else(|_| h.to_path_buf()));
    }

    if let Some(raw_home) = std::env::var_os("HOME") {
        let is_blank =
            raw_home.is_empty() || raw_home.to_str().is_some_and(|s| s.trim().is_empty());
        if !is_blank {
            let p = PathBuf::from(raw_home);
            if p.is_absolute() && p != Path::new("/") {
                return Ok(fs::canonicalize(&p).unwrap_or(p));
            }
        }
    }

    #[cfg(unix)]
    if let Some(pw_home) = passwd_home_for_euid(current_euid()) {
        if pw_home != Path::new("/") {
            return Ok(fs::canonicalize(&pw_home).unwrap_or(pw_home));
        }
    }

    Err(HarnessError::Unavailable(
        "cannot resolve absolute user HOME directory for worker sandbox masking (failing closed)"
            .to_string(),
    ))
}

/// Summary statistics returned by [`SessionStaging::commit`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionCommitStats {
    pub files_copied: usize,
    pub bytes_copied: u64,
    pub skipped_entries: usize,
}

/// Encodes a working directory path into Claude Code's project session directory slug
/// (matching Claude Code's `sanitizePath` convention): trims trailing `/` unless `"/"`, then
/// replaces every character that is not `is_ascii_alphanumeric()` with `'-'`.
///
/// Examples:
/// - `/home/orca/Work/orca` -> `"-home-orca-Work-orca"`
/// - `/home/orca/.local/state/orca/worktrees/job-1` -> `"-home-orca--local-state-orca-worktrees-job-1"`
pub fn encode_claude_project_slug(dir: &Path) -> String {
    let raw = dir.to_string_lossy();
    let trimmed = raw.trim_end_matches('/');
    let normalized = if trimmed.is_empty() && raw.starts_with('/') {
        "/"
    } else {
        trimmed
    };
    normalized
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect()
}

/// Returns `true` iff `staged_slug` matches `expected_encoded` (or, when
/// `expected_encoded.len() > 200`, starts with `&expected_encoded[..200]` followed by `'-'` and
/// a safe ASCII alphanumeric hash suffix, matching Claude Code's long-path slug truncation).
fn claude_slug_matches_expected(staged_slug: &str, expected_encoded: &str) -> bool {
    if staged_slug == expected_encoded {
        return true;
    }
    if expected_encoded.len() > 200 {
        let prefix = &expected_encoded[..200];
        if let Some(rest) = staged_slug.strip_prefix(prefix) {
            if let Some(suffix) = rest.strip_prefix('-') {
                return !suffix.is_empty()
                    && suffix.len() <= 54
                    && suffix.bytes().all(|b| b.is_ascii_alphanumeric());
            }
        }
    }
    false
}

/// Per-job RAII session staging directory that quarantines host session transcripts and prompt
/// history from sandboxed workers during execution, seeds ONLY the single resumed conversation
/// on follow-up turns, safely copies back ONLY that job's own conversation on [`Self::commit`],
/// and removes its private staging tree on [`Drop`].
#[derive(Debug)]
pub struct SessionStaging {
    harness: HarnessKind,
    host_home: PathBuf,
    staging_root: PathBuf,
    session_dir: PathBuf,
    empty_history_file: PathBuf,
    agy_conversations_dir: Option<PathBuf>,
    agy_ephemeral_masks_dir: Option<PathBuf>,
    resume_conversation_id: Option<String>,
    allowed_claude_slugs: Option<Vec<String>>,
    seeded_claude_slugs: Vec<String>,
    seeded_agy: bool,
    seeded_agy_conversation_files: HashSet<String>,
    seeded_codex_rel_paths: HashSet<PathBuf>,
}

impl SessionStaging {
    /// Creates a private per-job staging root (`0700`), `session/` directory (`0700`), and
    /// zero-byte `empty_history.jsonl` (`0600`), seeding ONLY `resume_conversation_id` (if `Some`)
    /// from the active user's `$HOME`.
    pub fn prepare(
        harness: HarnessKind,
        job_id: &str,
        resume_conversation_id: Option<&str>,
    ) -> Result<Self, HarnessError> {
        Self::prepare_with_home_and_workdir(harness, job_id, resume_conversation_id, None, None)
    }

    /// Creates a private per-job staging directory tied to `expected_workdir` (so brand-new
    /// Claude jobs can commit ONLY under the project slug corresponding to `expected_workdir`).
    pub fn prepare_for_workdir(
        harness: HarnessKind,
        job_id: &str,
        resume_conversation_id: Option<&str>,
        expected_workdir: &Path,
    ) -> Result<Self, HarnessError> {
        Self::prepare_with_home_and_workdir(
            harness,
            job_id,
            resume_conversation_id,
            None,
            Some(expected_workdir),
        )
    }

    /// Deterministic variant of [`Self::prepare`] accepting an explicit `home_override` (used by
    /// unit and live `bwrap` tests with an isolated fake `$HOME`).
    pub fn prepare_with_home(
        harness: HarnessKind,
        job_id: &str,
        resume_conversation_id: Option<&str>,
        home_override: Option<&Path>,
    ) -> Result<Self, HarnessError> {
        Self::prepare_with_home_and_workdir(
            harness,
            job_id,
            resume_conversation_id,
            home_override,
            None,
        )
    }

    /// Deterministic variant of [`Self::prepare_for_workdir`] accepting both an explicit
    /// `home_override` and optional `expected_workdir`.
    pub fn prepare_with_home_and_workdir(
        harness: HarnessKind,
        job_id: &str,
        resume_conversation_id: Option<&str>,
        home_override: Option<&Path>,
        expected_workdir: Option<&Path>,
    ) -> Result<Self, HarnessError> {
        let validated_resume = match resume_conversation_id {
            Some(raw) => {
                let valid = validate_conversation_id(raw)?;
                if harness == HarnessKind::Claude && valid.eq_ignore_ascii_case("memory") {
                    return Err(HarnessError::InvalidInput(
                        "refusing reserved Claude directory name 'memory' as conversation_id"
                            .to_string(),
                    ));
                }
                if harness == HarnessKind::Codex {
                    validate_codex_session_id(valid)?;
                }
                Some(valid.to_string())
            }
            None => None,
        };

        let allowed_claude_slugs = if harness == HarnessKind::Claude {
            expected_workdir.map(|wd| {
                let mut slugs = Vec::new();
                let raw_slug = encode_claude_project_slug(wd);
                if !raw_slug.is_empty() {
                    slugs.push(raw_slug);
                }
                if let Ok(canon) = fs::canonicalize(wd) {
                    let canon_slug = encode_claude_project_slug(&canon);
                    if !canon_slug.is_empty() && !slugs.iter().any(|s| s == &canon_slug) {
                        slugs.push(canon_slug);
                    }
                }
                slugs
            })
        } else {
            None
        };

        let host_home = resolve_effective_home(home_override)?;
        let safe_job_id = sanitize_job_id_for_staging(job_id);
        let dir_name = format!("{safe_job_id}-{}", uuid::Uuid::new_v4());

        let staging_root =
            create_private_staging_root(&host_home, home_override.is_none(), &dir_name)?;
        let session_dir = staging_root.join("session");
        let empty_history_file = staging_root.join("empty_history.jsonl");
        let (agy_conversations_dir, agy_ephemeral_masks_dir) = if harness == HarnessKind::Agy {
            (
                Some(staging_root.join("conversations")),
                Some(staging_root.join("ephemeral_masks")),
            )
        } else {
            (None, None)
        };

        let mut staging = Self {
            harness,
            host_home,
            staging_root,
            session_dir,
            empty_history_file,
            agy_conversations_dir,
            agy_ephemeral_masks_dir,
            resume_conversation_id: validated_resume,
            allowed_claude_slugs,
            seeded_claude_slugs: Vec::new(),
            seeded_agy: false,
            seeded_agy_conversation_files: HashSet::new(),
            seeded_codex_rel_paths: HashSet::new(),
        };

        create_private_dir(&staging.session_dir)?;
        let _ = open_create_new_file_private(&staging.empty_history_file)?;
        if let Some(ref conv_dir) = staging.agy_conversations_dir {
            create_private_dir(conv_dir)?;
        }
        if let Some(ref masks_dir) = staging.agy_ephemeral_masks_dir {
            create_private_dir(masks_dir)?;
            for mask_name in AGY_EPHEMERAL_MASK_FILES {
                let _ = open_create_new_file_private(&masks_dir.join(mask_name))?;
            }
        }

        if let Some(conv_id) = staging.resume_conversation_id.clone() {
            staging.seed_from_host(&conv_id)?;
        }

        Ok(staging)
    }

    /// Returns the private per-job staging root directory (`0700`, removed on `Drop`).
    pub fn staging_root(&self) -> &Path {
        &self.staging_root
    }

    /// Returns the private `session/` directory mounted over the active harness's session store.
    pub fn session_dir(&self) -> &Path {
        &self.session_dir
    }

    /// Returns the private zero-byte `empty_history.jsonl` mounted over host `history.jsonl`.
    pub fn empty_history_file(&self) -> &Path {
        &self.empty_history_file
    }

    /// Returns the private `conversations/` staging directory (`0700`) for Agy, or `None` for
    /// other harnesses.
    pub fn agy_conversations_dir(&self) -> Option<&Path> {
        self.agy_conversations_dir.as_deref()
    }

    /// Returns the private `ephemeral_masks/` directory (`0700`) containing empty `0600` mask
    /// files for Agy cross-session SQLite/proto state, or `None` for other harnesses.
    pub fn agy_ephemeral_masks_dir(&self) -> Option<&Path> {
        self.agy_ephemeral_masks_dir.as_deref()
    }

    /// Returns `true` if `conv_id` already exists anywhere in the active harness's host session
    /// store (ALL host project slugs in `~/.claude/projects/*/` for Claude;
    /// `~/.gemini/antigravity-cli/brain/<id>` or any
    /// `~/.gemini/antigravity-cli/conversations/<id>.{db,db-wal,db-shm,pb}` for Agy; ALL rollout
    /// files under `~/.codex/sessions/` matching `codex_filename_matches_id` for Codex).
    ///
    /// Conservatively returns `true` if the host session store fails non-symlink safety checks.
    pub fn host_session_exists(&self, conv_id: &str) -> bool {
        let Ok(valid) = validate_conversation_id(conv_id) else {
            return false;
        };
        self.host_session_exists_checked(valid).unwrap_or(true)
    }

    /// Returns `true` iff `conv_id` observed on child stdout may safely be propagated in
    /// [`HarnessProgress`] / [`crate::harness::HarnessRunOutput`] and persisted for this job:
    /// - For follow-up resumed jobs (`resume_conversation_id = Some(resumed)`): returns `true`
    ///   ONLY when `conv_id == resumed`.
    /// - For brand-new jobs (`resume_conversation_id = None`): validates `conv_id` (including
    ///   strict [`validate_codex_session_id`] for Codex and blocking `"memory"` for Claude) and
    ///   returns `false` if ANY existing host session already owns `conv_id` across the entire
    ///   host session store (or if the host session store fails non-symlink safety validation).
    pub fn accept_observed_conversation_id(&self, conv_id: &str) -> bool {
        let Ok(valid) = validate_conversation_id(conv_id) else {
            return false;
        };
        if let Some(resumed) = self.resume_conversation_id.as_deref() {
            return valid == resumed;
        }
        match self.harness {
            HarnessKind::Claude => {
                if valid.eq_ignore_ascii_case("memory") {
                    return false;
                }
            }
            HarnessKind::Codex => {
                if validate_codex_session_id(valid).is_err() {
                    return false;
                }
            }
            HarnessKind::Agy => {}
        }
        match self.host_session_exists_checked(valid) {
            Ok(exists) => !exists,
            Err(err) => {
                warn!(
                    harness = self.harness.as_str(),
                    conversation_id = %valid,
                    error = %err,
                    "rejecting observed conversation_id because host session store failed safety check"
                );
                false
            }
        }
    }

    fn host_session_exists_checked(&self, valid_id: &str) -> Result<bool, HarnessError> {
        match self.harness {
            HarnessKind::Claude => {
                let Some(host_projects) = checked_existing_non_symlink_dir_chain(
                    &self.host_home,
                    &[".claude", "projects"],
                )?
                else {
                    return Ok(false);
                };
                let entries = fs::read_dir(&host_projects)?;
                let jsonl_name = format!("{valid_id}.jsonl");
                for entry_res in entries {
                    let Ok(entry) = entry_res else {
                        continue;
                    };
                    let slug_path = entry.path();
                    let Ok(slug_meta) = fs::symlink_metadata(&slug_path) else {
                        continue;
                    };
                    if slug_meta.file_type().is_symlink() || !slug_meta.is_dir() {
                        continue;
                    }
                    if fs::symlink_metadata(slug_path.join(&jsonl_name)).is_ok()
                        || fs::symlink_metadata(slug_path.join(valid_id)).is_ok()
                    {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            HarnessKind::Agy => {
                let Some(host_agy) = checked_existing_non_symlink_dir_chain(
                    &self.host_home,
                    &[".gemini", "antigravity-cli"],
                )?
                else {
                    return Ok(false);
                };
                let host_brain = checked_existing_non_symlink_dir_chain(&host_agy, &["brain"])?;
                let host_conversations =
                    checked_existing_non_symlink_dir_chain(&host_agy, &["conversations"])?;
                if let Some(brain_dir) = host_brain {
                    match fs::symlink_metadata(brain_dir.join(valid_id)) {
                        Ok(_) => return Ok(true),
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => return Err(HarnessError::Io(e)),
                    }
                }
                if let Some(conv_dir) = host_conversations {
                    for suffix in AGY_CONVERSATION_SUFFIXES {
                        let candidate = conv_dir.join(format!("{valid_id}{suffix}"));
                        match fs::symlink_metadata(&candidate) {
                            Ok(_) => return Ok(true),
                            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                            Err(e) => return Err(HarnessError::Io(e)),
                        }
                    }
                }
                Ok(false)
            }
            HarnessKind::Codex => {
                if validate_codex_session_id(valid_id).is_err() {
                    return Ok(false);
                }
                let Some(host_sessions) = checked_existing_non_symlink_dir_chain(
                    &self.host_home,
                    &[".codex", "sessions"],
                )?
                else {
                    return Ok(false);
                };
                Ok(codex_tree_contains_matching_rollout(
                    &host_sessions,
                    0,
                    valid_id,
                ))
            }
        }
    }

    fn seed_from_host(&mut self, conv_id: &str) -> Result<(), HarnessError> {
        match self.harness {
            HarnessKind::Claude => self.seed_claude(conv_id),
            HarnessKind::Agy => self.seed_agy(conv_id),
            HarnessKind::Codex => self.seed_codex(conv_id),
        }
    }

    fn seed_claude(&mut self, conv_id: &str) -> Result<(), HarnessError> {
        let Some(host_projects) =
            existing_non_symlink_dir_chain(&self.host_home, &[".claude", "projects"])
        else {
            return Ok(());
        };
        let Ok(entries) = fs::read_dir(&host_projects) else {
            return Ok(());
        };

        let jsonl_name = format!("{conv_id}.jsonl");
        let mut remaining_dir_bytes = MAX_CLAUDE_SEED_DIR_BYTES;
        let mut remaining_dir_files = MAX_CLAUDE_SEED_DIR_FILES;

        for entry_res in entries {
            let Ok(entry) = entry_res else {
                continue;
            };
            let slug_os = entry.file_name();
            let Some(slug_name) = slug_os.to_str() else {
                continue;
            };
            if !is_safe_claude_slug(slug_name) {
                continue;
            }
            let slug_path = entry.path();
            let Ok(slug_meta) = fs::symlink_metadata(&slug_path) else {
                continue;
            };
            if slug_meta.file_type().is_symlink() || !slug_meta.is_dir() {
                continue;
            }

            let src_jsonl = slug_path.join(&jsonl_name);
            let has_jsonl = fs::symlink_metadata(&src_jsonl)
                .is_ok_and(|m| !m.file_type().is_symlink() && m.file_type().is_file());
            let src_conv_dir = slug_path.join(conv_id);
            let has_dir = fs::symlink_metadata(&src_conv_dir)
                .is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir());

            if !has_jsonl && !has_dir {
                continue;
            }

            let dst_slug_dir = self.session_dir.join(slug_name);
            create_private_dir(&dst_slug_dir)?;
            let mut seeded_any = false;

            if has_jsonl {
                let mut jsonl_budget = MAX_CLAUDE_SEED_JSONL_BYTES;
                match copy_file_bounded_create_new(
                    &src_jsonl,
                    &dst_slug_dir.join(&jsonl_name),
                    &mut jsonl_budget,
                ) {
                    Ok(_) => seeded_any = true,
                    Err(err) => {
                        warn!(
                            path = %src_jsonl.display(),
                            error = %err,
                            "skipping Claude seed JSONL file that failed safety/size check"
                        );
                    }
                }
            }

            if has_dir {
                let dst_conv_dir = dst_slug_dir.join(conv_id);
                create_private_dir(&dst_conv_dir)?;
                let mut stats = SessionCommitStats::default();
                if let Err(err) = copy_tree_bounded(
                    &src_conv_dir,
                    &dst_conv_dir,
                    0,
                    MAX_CLAUDE_SEED_DIR_DEPTH,
                    &mut remaining_dir_files,
                    &mut remaining_dir_bytes,
                    false,
                    &mut stats,
                ) {
                    warn!(
                        path = %src_conv_dir.display(),
                        error = %err,
                        "truncated Claude seed conversation subtree at safety limit"
                    );
                }
                seeded_any = true;
            }

            if seeded_any {
                self.seeded_claude_slugs.push(slug_name.to_string());
            }
        }

        Ok(())
    }

    fn seed_agy(&mut self, conv_id: &str) -> Result<(), HarnessError> {
        let mut remaining_files = MAX_SESSION_COPY_FILES;
        let mut remaining_bytes = MAX_SESSION_COPY_BYTES;

        // Seed resumable conversation SQLite/proto companion files first so large `brain/`
        // artifacts cannot crowd out the conversation DB under `MAX_SESSION_COPY_BYTES`.
        if let (Some(staging_conv_dir), Some(host_conversations)) = (
            self.agy_conversations_dir.as_deref(),
            existing_non_symlink_dir_chain(
                &self.host_home,
                &[".gemini", "antigravity-cli", "conversations"],
            ),
        ) {
            for suffix in AGY_CONVERSATION_SUFFIXES {
                if remaining_files == 0 {
                    break;
                }
                let file_name = format!("{conv_id}{suffix}");
                let src_file = host_conversations.join(&file_name);
                let meta = match fs::symlink_metadata(&src_file) {
                    Ok(m) => m,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    Err(e) => {
                        warn!(
                            path = %src_file.display(),
                            error = %e,
                            "skipping unreadable host agy conversation file during seeding"
                        );
                        continue;
                    }
                };
                if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                    warn!(
                        path = %src_file.display(),
                        "skipping symlinked or non-regular host agy conversation file during seeding"
                    );
                    continue;
                }
                let dst_file = staging_conv_dir.join(&file_name);
                match copy_file_bounded_create_new(&src_file, &dst_file, &mut remaining_bytes) {
                    Ok(_) => {
                        remaining_files = remaining_files.saturating_sub(1);
                        self.seeded_agy_conversation_files.insert(file_name);
                    }
                    Err(err) => {
                        warn!(
                            path = %src_file.display(),
                            error = %err,
                            "skipping host agy conversation file that failed safety/size check during seeding"
                        );
                    }
                }
            }
        }

        if let Some(host_brain) = existing_non_symlink_dir_chain(
            &self.host_home,
            &[".gemini", "antigravity-cli", "brain"],
        ) {
            let src_conv_dir = host_brain.join(conv_id);
            match fs::symlink_metadata(&src_conv_dir) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() || !meta.is_dir() {
                        warn!(
                            path = %src_conv_dir.display(),
                            "skipping symlinked or non-directory host agy brain conversation during seeding"
                        );
                    } else {
                        let dst_conv_dir = self.session_dir.join(conv_id);
                        create_private_dir(&dst_conv_dir)?;

                        let mut stats = SessionCommitStats::default();
                        if let Err(err) = copy_tree_bounded(
                            &src_conv_dir,
                            &dst_conv_dir,
                            0,
                            MAX_SESSION_COPY_DEPTH,
                            &mut remaining_files,
                            &mut remaining_bytes,
                            false,
                            &mut stats,
                        ) {
                            warn!(
                                path = %src_conv_dir.display(),
                                error = %err,
                                "truncated agy seed conversation subtree at safety limit"
                            );
                        }
                        self.seeded_agy = true;
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => {
                    warn!(
                        path = %src_conv_dir.display(),
                        error = %e,
                        "skipping unreadable host agy brain conversation during seeding"
                    );
                }
            }
        }

        Ok(())
    }

    fn seed_codex(&mut self, conv_id: &str) -> Result<(), HarnessError> {
        let valid_id = validate_codex_session_id(conv_id)?;
        let Some(host_sessions) =
            existing_non_symlink_dir_chain(&self.host_home, &[".codex", "sessions"])
        else {
            return Ok(());
        };

        let mut matches: Vec<(PathBuf, PathBuf)> = Vec::new();
        let mut skipped = 0usize;
        collect_codex_rollout_files(
            &host_sessions,
            &PathBuf::new(),
            0,
            valid_id,
            &mut matches,
            &mut skipped,
        );

        let mut remaining_bytes = MAX_CODEX_SEED_BYTES;
        let mut copied_files = 0usize;

        for (rel_path, src_path) in matches {
            if copied_files >= MAX_CODEX_SEED_FILES {
                warn!(
                    limit = MAX_CODEX_SEED_FILES,
                    "reached Codex rollout seed file limit; skipping remaining matches"
                );
                break;
            }
            let parent_rel = rel_path.parent().unwrap_or_else(|| Path::new(""));
            let dst_parent = ensure_staging_rel_dir_chain(&self.session_dir, parent_rel)?;
            let Some(file_name) = rel_path.file_name() else {
                continue;
            };
            let dst_path = dst_parent.join(file_name);
            match copy_file_bounded_create_new(&src_path, &dst_path, &mut remaining_bytes) {
                Ok(_) => {
                    copied_files += 1;
                    self.seeded_codex_rel_paths.insert(rel_path);
                }
                Err(err) => {
                    warn!(
                        path = %src_path.display(),
                        error = %err,
                        "skipping Codex seed rollout file that failed safety/size check"
                    );
                }
            }
        }

        Ok(())
    }

    /// Safely copies back ONLY this job's own conversation from `<staging>/session/` to the host
    /// session store.
    ///
    /// Security invariants:
    /// - On follow-up jobs (`resume_conversation_id = Some(resumed)`), ONLY `resumed` is ever
    ///   committed — any different `observed_conversation_id` emitted by child stdout is ignored.
    /// - On brand-new jobs (`resume_conversation_id = None`), requires `observed_conversation_id`
    ///   to be `Some(id)` passing [`validate_conversation_id`] (and never `"memory"` for Claude)
    ///   and writes strictly create-only (`O_CREAT | O_EXCL` / `mkdir` failing on `EEXIST`) so
    ///   forging an existing host session ID can NEVER overwrite or inject into another session.
    /// - Rejects/skips every symlink, FIFO, socket, device node, or `..` component in staging,
    ///   refuses to traverse any host symlink, reads via `O_NOFOLLOW | O_NONBLOCK` on Linux, and
    ///   enforces strict byte (`64 MiB`), file (`1000`), and depth (`12`) limits.
    pub fn commit(
        &self,
        observed_conversation_id: Option<&str>,
    ) -> Result<SessionCommitStats, HarnessError> {
        let (target_id, is_resume) = match self.resume_conversation_id.as_deref() {
            Some(resumed) => (resumed, true),
            None => match observed_conversation_id {
                Some(obs) => (validate_conversation_id(obs)?, false),
                None => return Ok(SessionCommitStats::default()),
            },
        };

        if self.harness == HarnessKind::Claude && target_id.eq_ignore_ascii_case("memory") {
            return Err(HarnessError::InvalidInput(
                "refusing reserved Claude directory name 'memory' as conversation_id".to_string(),
            ));
        }
        if self.harness == HarnessKind::Codex {
            validate_codex_session_id(target_id)?;
        }

        if !is_resume && self.host_session_exists_checked(target_id)? {
            return Err(HarnessError::InvalidInput(format!(
                "refusing to commit brand-new {} session '{target_id}' because it already exists on host",
                self.harness.as_str()
            )));
        }

        match self.harness {
            HarnessKind::Claude => self.commit_claude(target_id, is_resume),
            HarnessKind::Agy => self.commit_agy(target_id, is_resume),
            HarnessKind::Codex => self.commit_codex(target_id, is_resume),
        }
    }

    /// Invokes [`Self::commit`] and logs a warning on error without aborting the caller's job
    /// result (used by harness adapters on early termination such as cancel, timeout, or stall).
    pub(crate) fn commit_or_warn(&self, observed_conversation_id: Option<&str>, job_id: &str) {
        let _ = self.commit_and_check_output_id(observed_conversation_id, job_id);
    }

    /// Validates `observed_conversation_id` against host session ownership (for brand-new jobs)
    /// BEFORE committing staging to host, commits staging via [`Self::commit`], and returns `true`
    /// iff the caller may safely retain `observed_conversation_id` on its
    /// [`crate::harness::HarnessRunOutput`].
    ///
    /// Returns `false` (instructing the caller to clear `output.conversation_id = None`) whenever:
    /// - a brand-new job emitted an invalid or already-existing host conversation ID (even if
    ///   zero files were written into staging), OR
    /// - [`Self::commit`] returned an error (forged-ID collision, symlink refusal, multi-slug
    ///   refusal, size/depth limit violation, etc.).
    pub(crate) fn commit_and_check_output_id(
        &self,
        observed_conversation_id: Option<&str>,
        job_id: &str,
    ) -> bool {
        if self.resume_conversation_id.is_none() {
            if let Some(obs) = observed_conversation_id {
                if !self.accept_observed_conversation_id(obs) {
                    warn!(
                        job_id = %job_id,
                        harness = self.harness.as_str(),
                        conversation_id = %obs,
                        "rejecting forged or invalid conversation_id on brand-new job; skipping commit and clearing output conversation_id"
                    );
                    return false;
                }
            }
        }
        match self.commit(observed_conversation_id) {
            Ok(stats) => {
                if stats.files_copied > 0 || stats.skipped_entries > 0 {
                    debug!(
                        job_id = %job_id,
                        harness = self.harness.as_str(),
                        files_copied = stats.files_copied,
                        bytes_copied = stats.bytes_copied,
                        skipped_entries = stats.skipped_entries,
                        "committed sandboxed session staging to host"
                    );
                }
                true
            }
            Err(err) => {
                warn!(
                    job_id = %job_id,
                    harness = self.harness.as_str(),
                    error = %err,
                    "refused or failed to commit sandboxed session staging to host"
                );
                false
            }
        }
    }

    fn commit_claude(
        &self,
        target_id: &str,
        is_resume: bool,
    ) -> Result<SessionCommitStats, HarnessError> {
        let mut stats = SessionCommitStats::default();
        if !is_resume && self.host_session_exists_checked(target_id)? {
            return Err(HarnessError::InvalidInput(format!(
                "refusing to commit brand-new Claude session '{target_id}' because it already exists in host ~/.claude/projects"
            )));
        }

        let Ok(entries) = fs::read_dir(&self.session_dir) else {
            return Ok(stats);
        };

        let jsonl_name = format!("{target_id}.jsonl");
        struct StagedClaudeSlug {
            slug_name: String,
            src_jsonl: Option<PathBuf>,
            src_conv_dir: Option<PathBuf>,
            allow_overwrite: bool,
        }
        let mut matched_slugs: Vec<StagedClaudeSlug> = Vec::new();

        for entry_res in entries {
            let Ok(entry) = entry_res else {
                continue;
            };
            let slug_path = entry.path();
            let Ok(slug_meta) = fs::symlink_metadata(&slug_path) else {
                continue;
            };
            if slug_meta.file_type().is_symlink() || !slug_meta.is_dir() {
                stats.skipped_entries += 1;
                continue;
            }
            let slug_os = entry.file_name();
            let Some(slug_name) = slug_os.to_str() else {
                stats.skipped_entries += 1;
                continue;
            };
            if !is_safe_claude_slug(slug_name) {
                stats.skipped_entries += 1;
                continue;
            }
            if is_resume
                && !self.seeded_claude_slugs.is_empty()
                && !self.seeded_claude_slugs.iter().any(|s| s == slug_name)
            {
                stats.skipped_entries += 1;
                continue;
            }

            let src_jsonl_path = slug_path.join(&jsonl_name);
            let src_jsonl = match fs::symlink_metadata(&src_jsonl_path) {
                Ok(m) if !m.file_type().is_symlink() && m.file_type().is_file() => {
                    Some(src_jsonl_path)
                }
                Ok(_) => {
                    warn!(
                        path = %src_jsonl_path.display(),
                        "skipping staged Claude JSONL symlink or non-regular file"
                    );
                    stats.skipped_entries += 1;
                    None
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => None,
                Err(e) => return Err(HarnessError::Io(e)),
            };

            let src_conv_dir_path = slug_path.join(target_id);
            let src_conv_dir = match fs::symlink_metadata(&src_conv_dir_path) {
                Ok(m) if !m.file_type().is_symlink() && m.is_dir() => Some(src_conv_dir_path),
                Ok(_) => {
                    warn!(
                        path = %src_conv_dir_path.display(),
                        "skipping staged Claude conversation dir symlink or non-directory"
                    );
                    stats.skipped_entries += 1;
                    None
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => None,
                Err(e) => return Err(HarnessError::Io(e)),
            };

            if src_jsonl.is_none() && src_conv_dir.is_none() {
                continue;
            }

            let allow_overwrite =
                is_resume && self.seeded_claude_slugs.iter().any(|s| s == slug_name);
            matched_slugs.push(StagedClaudeSlug {
                slug_name: slug_name.to_string(),
                src_jsonl,
                src_conv_dir,
                allow_overwrite,
            });
        }

        if matched_slugs.is_empty() {
            return Ok(stats);
        }

        let enforce_slug_bounds = !is_resume || self.seeded_claude_slugs.is_empty();
        let session_label = if is_resume {
            "unseeded resumed"
        } else {
            "brand-new"
        };

        if enforce_slug_bounds && matched_slugs.len() > 1 {
            return Err(HarnessError::InvalidInput(format!(
                "refusing {session_label} Claude session '{target_id}' spanning {} project slugs (max 1)",
                matched_slugs.len()
            )));
        }

        if enforce_slug_bounds {
            if let Some(ref allowed) = self.allowed_claude_slugs {
                for staged in &matched_slugs {
                    let permitted = allowed
                        .iter()
                        .any(|expected| claude_slug_matches_expected(&staged.slug_name, expected));
                    if !permitted {
                        return Err(HarnessError::InvalidInput(format!(
                            "refusing {session_label} Claude session '{target_id}' under unexpected project slug '{}' (does not match job workdir)",
                            staged.slug_name
                        )));
                    }
                }
            }
        }

        // Pre-validate ALL matched slugs (host non-symlink chains, destination collision/type
        // checks, file counts, total byte limits, and subtree depth limits) BEFORE creating any
        // directory or writing a single file to host.
        let mut pre_remaining_files = MAX_SESSION_COPY_FILES;
        let mut pre_remaining_bytes = MAX_SESSION_COPY_BYTES;
        for staged in &matched_slugs {
            let host_slug_dir = verify_existing_host_dir_chain_non_symlink(
                &self.host_home,
                &[".claude", "projects", staged.slug_name.as_str()],
            )?;
            let host_jsonl = host_slug_dir.join(&jsonl_name);
            let host_conv_dir = host_slug_dir.join(target_id);

            if !staged.allow_overwrite {
                if fs::symlink_metadata(&host_jsonl).is_ok()
                    || fs::symlink_metadata(&host_conv_dir).is_ok()
                {
                    return Err(HarnessError::InvalidInput(format!(
                        "refusing to overwrite existing host Claude session '{target_id}' in project '{}'",
                        staged.slug_name
                    )));
                }
            } else {
                if let Ok(m) = fs::symlink_metadata(&host_jsonl) {
                    if m.file_type().is_symlink() || !m.file_type().is_file() {
                        return Err(HarnessError::InvalidInput(format!(
                            "refusing to overwrite host symlink or non-regular file '{}'",
                            host_jsonl.display()
                        )));
                    }
                }
                if let Ok(m) = fs::symlink_metadata(&host_conv_dir) {
                    if m.file_type().is_symlink() || !m.is_dir() {
                        return Err(HarnessError::InvalidInput(format!(
                            "refusing to traverse host symlink or non-directory '{}'",
                            host_conv_dir.display()
                        )));
                    }
                }
            }

            if let Some(ref src_jsonl) = staged.src_jsonl {
                if pre_remaining_files == 0 {
                    return Err(HarnessError::InvalidInput(format!(
                        "session copy-back exceeded {MAX_SESSION_COPY_FILES} file limit"
                    )));
                }
                let src_file = open_regular_file_nofollow(src_jsonl)?;
                let len = src_file.metadata()?.len();
                if len > pre_remaining_bytes {
                    return Err(HarnessError::InvalidInput(format!(
                        "session file '{}' ({len} bytes) exceeds remaining {pre_remaining_bytes} byte copy limit",
                        src_jsonl.display()
                    )));
                }
                pre_remaining_files -= 1;
                pre_remaining_bytes -= len;
            }

            if let Some(ref src_conv_dir) = staged.src_conv_dir {
                prevalidate_tree_bounded(
                    src_conv_dir,
                    0,
                    MAX_SESSION_COPY_DEPTH,
                    &mut pre_remaining_files,
                    &mut pre_remaining_bytes,
                )?;
            }
        }

        let mut remaining_files = MAX_SESSION_COPY_FILES;
        let mut remaining_bytes = MAX_SESSION_COPY_BYTES;

        for staged in matched_slugs {
            let host_slug_dir = ensure_non_symlink_dir_chain(
                &self.host_home,
                &[".claude", "projects", staged.slug_name.as_str()],
            )?;
            let host_jsonl = host_slug_dir.join(&jsonl_name);
            let host_conv_dir = host_slug_dir.join(target_id);

            if !staged.allow_overwrite {
                if fs::symlink_metadata(&host_jsonl).is_ok()
                    || fs::symlink_metadata(&host_conv_dir).is_ok()
                {
                    return Err(HarnessError::InvalidInput(format!(
                        "refusing to overwrite existing host Claude session '{target_id}' in project '{}'",
                        staged.slug_name
                    )));
                }

                if let Some(ref src_jsonl) = staged.src_jsonl {
                    if remaining_files == 0 {
                        return Err(HarnessError::InvalidInput(format!(
                            "session copy-back exceeded {MAX_SESSION_COPY_FILES} file limit"
                        )));
                    }
                    let n =
                        copy_file_bounded_create_new(src_jsonl, &host_jsonl, &mut remaining_bytes)?;
                    remaining_files -= 1;
                    stats.files_copied += 1;
                    stats.bytes_copied += n;
                }

                if let Some(ref src_conv_dir) = staged.src_conv_dir {
                    create_private_dir(&host_conv_dir).map_err(|e| {
                        if e.kind() == io::ErrorKind::AlreadyExists {
                            HarnessError::InvalidInput(format!(
                                "refusing to overwrite existing host Claude session directory '{target_id}'"
                            ))
                        } else {
                            HarnessError::Io(e)
                        }
                    })?;
                    copy_tree_bounded(
                        src_conv_dir,
                        &host_conv_dir,
                        0,
                        MAX_SESSION_COPY_DEPTH,
                        &mut remaining_files,
                        &mut remaining_bytes,
                        false,
                        &mut stats,
                    )?;
                }
            } else {
                if let Some(ref src_jsonl) = staged.src_jsonl {
                    if remaining_files == 0 {
                        return Err(HarnessError::InvalidInput(format!(
                            "session copy-back exceeded {MAX_SESSION_COPY_FILES} file limit"
                        )));
                    }
                    let n = copy_file_bounded_atomic_overwrite(
                        src_jsonl,
                        &host_jsonl,
                        &mut remaining_bytes,
                    )?;
                    remaining_files -= 1;
                    stats.files_copied += 1;
                    stats.bytes_copied += n;
                }

                if let Some(ref src_conv_dir) = staged.src_conv_dir {
                    ensure_existing_or_create_non_symlink_dir(&host_conv_dir)?;
                    copy_tree_bounded(
                        src_conv_dir,
                        &host_conv_dir,
                        0,
                        MAX_SESSION_COPY_DEPTH,
                        &mut remaining_files,
                        &mut remaining_bytes,
                        true,
                        &mut stats,
                    )?;
                }
            }
        }

        Ok(stats)
    }

    fn commit_agy(
        &self,
        target_id: &str,
        is_resume: bool,
    ) -> Result<SessionCommitStats, HarnessError> {
        let mut stats = SessionCommitStats::default();
        if !is_resume && self.host_session_exists_checked(target_id)? {
            return Err(HarnessError::InvalidInput(format!(
                "refusing to commit brand-new Agy session '{target_id}' because it already exists on host"
            )));
        }

        let src_brain_candidate = self.session_dir.join(target_id);
        let staged_brain = match fs::symlink_metadata(&src_brain_candidate) {
            Ok(m) => {
                if m.file_type().is_symlink() || !m.is_dir() {
                    return Err(HarnessError::InvalidInput(format!(
                        "staged agy conversation '{}' is a symlink or non-directory",
                        src_brain_candidate.display()
                    )));
                }
                Some(src_brain_candidate)
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => return Err(HarnessError::Io(e)),
        };

        struct StagedAgyConvFile {
            file_name: String,
            src_path: PathBuf,
            allow_overwrite: bool,
        }
        let mut staged_conv_files: Vec<StagedAgyConvFile> = Vec::new();
        if let Some(staging_conv_dir) = self.agy_conversations_dir.as_deref() {
            for suffix in AGY_CONVERSATION_SUFFIXES {
                let file_name = format!("{target_id}{suffix}");
                let src_path = staging_conv_dir.join(&file_name);
                match fs::symlink_metadata(&src_path) {
                    Ok(m) => {
                        if m.file_type().is_symlink() || !m.file_type().is_file() {
                            return Err(HarnessError::InvalidInput(format!(
                                "staged agy conversation file '{}' is a symlink or non-regular file",
                                src_path.display()
                            )));
                        }
                        let allow_overwrite =
                            is_resume && self.seeded_agy_conversation_files.contains(&file_name);
                        staged_conv_files.push(StagedAgyConvFile {
                            file_name,
                            src_path,
                            allow_overwrite,
                        });
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(HarnessError::Io(e)),
                }
            }
        }

        if staged_brain.is_none() && staged_conv_files.is_empty() {
            return Ok(stats);
        }

        // Pre-validate ALL host ancestor chains, destination collision/type checks, and combined
        // file/byte/depth limits across BOTH `brain/<target_id>/` and
        // `conversations/<target_id>.{db,db-wal,db-shm,pb}` BEFORE creating any directory or
        // writing a single byte to host.
        let allow_overwrite_brain = is_resume && self.seeded_agy;
        let _ = verify_existing_host_dir_chain_non_symlink(
            &self.host_home,
            &[".gemini", "antigravity-cli"],
        )?;

        if staged_brain.is_some() {
            let host_brain_dir = verify_existing_host_dir_chain_non_symlink(
                &self.host_home,
                &[".gemini", "antigravity-cli", "brain"],
            )?;
            let host_brain_target = host_brain_dir.join(target_id);
            if !allow_overwrite_brain {
                match fs::symlink_metadata(&host_brain_target) {
                    Ok(_) => {
                        return Err(HarnessError::InvalidInput(format!(
                            "refusing to overwrite existing host agy conversation '{target_id}'"
                        )));
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(HarnessError::Io(e)),
                }
            } else {
                match fs::symlink_metadata(&host_brain_target) {
                    Ok(m) if m.file_type().is_symlink() || !m.is_dir() => {
                        return Err(HarnessError::InvalidInput(format!(
                            "refusing to traverse host symlink or non-directory '{}'",
                            host_brain_target.display()
                        )));
                    }
                    Ok(_) => {}
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(HarnessError::Io(e)),
                }
            }
        }

        if !staged_conv_files.is_empty() {
            let host_conv_dir = verify_existing_host_dir_chain_non_symlink(
                &self.host_home,
                &[".gemini", "antigravity-cli", "conversations"],
            )?;
            if !is_resume {
                for suffix in AGY_CONVERSATION_SUFFIXES {
                    let candidate = host_conv_dir.join(format!("{target_id}{suffix}"));
                    match fs::symlink_metadata(&candidate) {
                        Ok(_) => {
                            return Err(HarnessError::InvalidInput(format!(
                                "refusing to overwrite existing host agy conversation file '{}'",
                                candidate.display()
                            )));
                        }
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => return Err(HarnessError::Io(e)),
                    }
                }
            }
            for staged in &staged_conv_files {
                let host_file = host_conv_dir.join(&staged.file_name);
                if !staged.allow_overwrite {
                    match fs::symlink_metadata(&host_file) {
                        Ok(_) => {
                            return Err(HarnessError::InvalidInput(format!(
                                "refusing to overwrite existing host agy conversation file '{}'",
                                host_file.display()
                            )));
                        }
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => return Err(HarnessError::Io(e)),
                    }
                } else {
                    match fs::symlink_metadata(&host_file) {
                        Ok(m) if m.file_type().is_symlink() || !m.file_type().is_file() => {
                            return Err(HarnessError::InvalidInput(format!(
                                "refusing to overwrite host symlink or non-regular file '{}'",
                                host_file.display()
                            )));
                        }
                        Ok(_) => {}
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                        Err(e) => return Err(HarnessError::Io(e)),
                    }
                }
            }
        }

        let mut pre_files = MAX_SESSION_COPY_FILES;
        let mut pre_bytes = MAX_SESSION_COPY_BYTES;
        if let Some(ref src_brain_dir) = staged_brain {
            prevalidate_tree_bounded(
                src_brain_dir,
                0,
                MAX_SESSION_COPY_DEPTH,
                &mut pre_files,
                &mut pre_bytes,
            )?;
        }
        for staged in &staged_conv_files {
            if pre_files == 0 {
                return Err(HarnessError::InvalidInput(format!(
                    "session copy-back exceeded {MAX_SESSION_COPY_FILES} file limit"
                )));
            }
            let src_file = open_regular_file_nofollow(&staged.src_path)?;
            let len = src_file.metadata()?.len();
            if len > pre_bytes {
                return Err(HarnessError::InvalidInput(format!(
                    "session file '{}' ({len} bytes) exceeds remaining {pre_bytes} byte copy limit",
                    staged.src_path.display()
                )));
            }
            pre_files -= 1;
            pre_bytes -= len;
        }

        let mut remaining_files = MAX_SESSION_COPY_FILES;
        let mut remaining_bytes = MAX_SESSION_COPY_BYTES;

        if let Some(ref src_brain_dir) = staged_brain {
            let host_brain_dir = ensure_non_symlink_dir_chain(
                &self.host_home,
                &[".gemini", "antigravity-cli", "brain"],
            )?;
            let host_conv_dir = host_brain_dir.join(target_id);
            if !allow_overwrite_brain {
                create_private_dir(&host_conv_dir).map_err(|e| {
                    if e.kind() == io::ErrorKind::AlreadyExists {
                        HarnessError::InvalidInput(format!(
                            "refusing to overwrite existing host agy conversation '{target_id}'"
                        ))
                    } else {
                        HarnessError::Io(e)
                    }
                })?;
                copy_tree_bounded(
                    src_brain_dir,
                    &host_conv_dir,
                    0,
                    MAX_SESSION_COPY_DEPTH,
                    &mut remaining_files,
                    &mut remaining_bytes,
                    false,
                    &mut stats,
                )?;
            } else {
                ensure_existing_or_create_non_symlink_dir(&host_conv_dir)?;
                copy_tree_bounded(
                    src_brain_dir,
                    &host_conv_dir,
                    0,
                    MAX_SESSION_COPY_DEPTH,
                    &mut remaining_files,
                    &mut remaining_bytes,
                    true,
                    &mut stats,
                )?;
            }
        }

        if !staged_conv_files.is_empty() {
            let host_conv_dir = ensure_non_symlink_dir_chain(
                &self.host_home,
                &[".gemini", "antigravity-cli", "conversations"],
            )?;
            for staged in &staged_conv_files {
                if remaining_files == 0 {
                    return Err(HarnessError::InvalidInput(format!(
                        "session copy-back exceeded {MAX_SESSION_COPY_FILES} file limit"
                    )));
                }
                let host_file = host_conv_dir.join(&staged.file_name);
                let copied = if staged.allow_overwrite {
                    copy_file_bounded_atomic_overwrite(
                        &staged.src_path,
                        &host_file,
                        &mut remaining_bytes,
                    )?
                } else {
                    copy_file_bounded_create_new(
                        &staged.src_path,
                        &host_file,
                        &mut remaining_bytes,
                    )?
                };
                remaining_files -= 1;
                stats.files_copied += 1;
                stats.bytes_copied += copied;
            }

            // If `.db` was updated cleanly on resume without `-wal`/`-shm` present in staging
            // (SQLite checkpointed and removed them), delete stale regular non-symlink host
            // `-wal`/`-shm` sidecars so SQLite never replays an older WAL over the newer `.db`.
            let db_name = format!("{target_id}.db");
            let staged_has_db = staged_conv_files.iter().any(|f| f.file_name == db_name);
            if is_resume && staged_has_db && self.seeded_agy_conversation_files.contains(&db_name) {
                for wal_suffix in [".db-wal", ".db-shm"] {
                    let stale_name = format!("{target_id}{wal_suffix}");
                    let present_in_staging =
                        staged_conv_files.iter().any(|f| f.file_name == stale_name);
                    if !present_in_staging {
                        let host_stale = host_conv_dir.join(&stale_name);
                        match fs::symlink_metadata(&host_stale) {
                            Ok(m) if !m.file_type().is_symlink() && m.file_type().is_file() => {
                                if let Err(err) = fs::remove_file(&host_stale) {
                                    if err.kind() != io::ErrorKind::NotFound {
                                        warn!(
                                            path = %host_stale.display(),
                                            error = %err,
                                            "failed to remove stale host agy SQLite sidecar after checkpointed update"
                                        );
                                    }
                                }
                            }
                            Ok(_) => {
                                warn!(
                                    path = %host_stale.display(),
                                    "refusing to remove symlink or non-regular host agy SQLite sidecar"
                                );
                            }
                            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                            Err(e) => {
                                warn!(
                                    path = %host_stale.display(),
                                    error = %e,
                                    "failed to stat host agy SQLite sidecar for stale cleanup"
                                );
                            }
                        }
                    }
                }
            }
        }

        Ok(stats)
    }

    fn commit_codex(
        &self,
        target_id: &str,
        is_resume: bool,
    ) -> Result<SessionCommitStats, HarnessError> {
        let valid_id = validate_codex_session_id(target_id)?;
        let mut stats = SessionCommitStats::default();
        let mut matches: Vec<(PathBuf, PathBuf)> = Vec::new();
        collect_codex_rollout_files(
            &self.session_dir,
            &PathBuf::new(),
            0,
            valid_id,
            &mut matches,
            &mut stats.skipped_entries,
        );
        if matches.is_empty() {
            return Ok(stats);
        }

        let host_sessions_dir =
            ensure_non_symlink_dir_chain(&self.host_home, &[".codex", "sessions"])?;

        // Fail fast before writing anything if any brand-new (or unseeded companion) file would
        // collide with an existing host rollout.
        for (rel_path, _) in &matches {
            let allow_overwrite = is_resume && self.seeded_codex_rel_paths.contains(rel_path);
            if !allow_overwrite {
                let candidate = host_sessions_dir.join(rel_path);
                if fs::symlink_metadata(&candidate).is_ok() {
                    return Err(HarnessError::InvalidInput(format!(
                        "refusing to overwrite existing host Codex rollout '{}'",
                        rel_path.display()
                    )));
                }
            }
        }

        let mut remaining_files = MAX_SESSION_COPY_FILES;
        let mut remaining_bytes = MAX_SESSION_COPY_BYTES;

        for (rel_path, src_path) in matches {
            if remaining_files == 0 {
                return Err(HarnessError::InvalidInput(format!(
                    "session copy-back exceeded {MAX_SESSION_COPY_FILES} file limit"
                )));
            }
            let parent_components: Vec<&str> = rel_path
                .parent()
                .map(|p| {
                    p.components()
                        .filter_map(|c| match c {
                            Component::Normal(s) => s.to_str(),
                            _ => None,
                        })
                        .collect()
                })
                .unwrap_or_default();
            let host_parent = ensure_non_symlink_dir_chain(&host_sessions_dir, &parent_components)?;
            let Some(file_name) = rel_path.file_name() else {
                stats.skipped_entries += 1;
                continue;
            };
            let host_file = host_parent.join(file_name);

            let allow_overwrite = is_resume && self.seeded_codex_rel_paths.contains(&rel_path);
            let copied = if allow_overwrite {
                copy_file_bounded_atomic_overwrite(&src_path, &host_file, &mut remaining_bytes)?
            } else {
                copy_file_bounded_create_new(&src_path, &host_file, &mut remaining_bytes)?
            };
            remaining_files -= 1;
            stats.files_copied += 1;
            stats.bytes_copied += copied;
        }

        Ok(stats)
    }
}

impl Drop for SessionStaging {
    fn drop(&mut self) {
        remove_staging_dir_safely(&self.staging_root);
    }
}

/// Caches [`SessionStaging::accept_observed_conversation_id`] results per observed ID across
/// stdout lines so harness adapters avoid re-scanning the host session store on every line.
#[derive(Debug, Default)]
pub(crate) struct ObservedIdCache {
    decisions: HashMap<String, bool>,
}

impl ObservedIdCache {
    pub(crate) fn sanitize_progress(
        &mut self,
        staging: &SessionStaging,
        progress: &mut HarnessProgress,
        job_id: &str,
    ) {
        if let Some(ref id) = progress.conversation_id {
            let accepted = if let Some(&cached) = self.decisions.get(id.as_str()) {
                cached
            } else {
                let ok = staging.accept_observed_conversation_id(id);
                if !ok {
                    warn!(
                        job_id = %job_id,
                        harness = staging.harness.as_str(),
                        conversation_id = %id,
                        "stripping forged or invalid conversation_id from harness progress"
                    );
                }
                self.decisions.insert(id.clone(), ok);
                ok
            };
            if !accepted {
                progress.conversation_id = None;
            }
        }
    }
}

/// Sweeps any stale per-job session staging directories left behind after a prior `SIGKILL` or
/// crash. Called once during `orcad` daemon startup strictly AFTER `IpcServer::bind` succeeds.
pub fn cleanup_stale_session_staging() {
    let mut bases: Vec<PathBuf> = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !bases.contains(&p) {
            bases.push(p);
        }
    };

    if let Some(xdg_state) = std::env::var_os("XDG_STATE_HOME") {
        let p = PathBuf::from(xdg_state);
        if p.is_absolute() && p != Path::new("/") {
            push_unique(p.join("orca").join("session-staging"));
        }
    }
    if let Ok(home) = resolve_effective_home(None) {
        push_unique(
            home.join(".local")
                .join("state")
                .join("orca")
                .join("session-staging"),
        );
    }
    #[cfg(unix)]
    push_unique(std::env::temp_dir().join(format!("orca-session-staging-{}", current_euid())));
    #[cfg(not(unix))]
    push_unique(std::env::temp_dir().join("orca-session-staging"));

    for base in bases {
        cleanup_stale_session_staging_in(&base);
    }
}

fn cleanup_stale_session_staging_in(base: &Path) -> usize {
    if !base.is_absolute() {
        warn!(
            path = %base.display(),
            "skipping stale session staging cleanup on non-absolute path"
        );
        return 0;
    }
    let mut comps: Vec<&str> = Vec::new();
    for comp in base.components() {
        match comp {
            Component::RootDir => {}
            Component::Normal(s) => {
                let Some(s_str) = s.to_str() else {
                    return 0;
                };
                comps.push(s_str);
            }
            _ => {
                warn!(
                    path = %base.display(),
                    "skipping stale session staging cleanup on path with unsafe component"
                );
                return 0;
            }
        }
    }
    let Some(verified_base) = existing_non_symlink_dir_chain(Path::new("/"), &comps) else {
        return 0;
    };
    let Ok(meta) = fs::symlink_metadata(&verified_base) else {
        return 0;
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        warn!(
            path = %verified_base.display(),
            "skipping stale session staging cleanup on symlink or non-directory"
        );
        return 0;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.uid() != current_euid() {
            warn!(
                path = %verified_base.display(),
                "skipping stale session staging cleanup on directory not owned by current user"
            );
            return 0;
        }
    }

    let Ok(entries) = fs::read_dir(&verified_base) else {
        return 0;
    };
    let mut swept = 0usize;
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let path = entry.path();
        let Ok(emeta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if emeta.file_type().is_symlink() || !emeta.is_dir() {
            if fs::remove_file(&path).is_ok() {
                swept += 1;
            }
        } else {
            remove_staging_dir_safely(&path);
            if fs::symlink_metadata(&path).is_err() {
                swept += 1;
            }
        }
    }
    if swept > 0 {
        info!(
            dir = %verified_base.display(),
            swept,
            "swept stale session staging directories on startup"
        );
    }
    swept
}

fn sanitize_job_id_for_staging(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    let trimmed = cleaned.trim_start_matches(['.', '-']);
    if trimmed.is_empty() {
        "job".to_string()
    } else {
        trimmed.to_string()
    }
}

fn create_private_staging_root(
    host_home: &Path,
    use_xdg_state_env: bool,
    dir_name: &str,
) -> Result<PathBuf, HarnessError> {
    let mut candidate_bases: Vec<(PathBuf, Vec<&str>)> = Vec::new();
    if use_xdg_state_env {
        if let Some(xdg_state) = std::env::var_os("XDG_STATE_HOME") {
            let p = PathBuf::from(xdg_state);
            if p.is_absolute() && p != Path::new("/") {
                candidate_bases.push((p, vec!["orca", "session-staging"]));
            }
        }
    }
    candidate_bases.push((
        host_home.to_path_buf(),
        vec![".local", "state", "orca", "session-staging"],
    ));
    let tmp_base = std::env::temp_dir();
    #[cfg(unix)]
    let uid_tmp_name = format!("orca-session-staging-{}", current_euid());
    #[cfg(unix)]
    candidate_bases.push((tmp_base, vec![uid_tmp_name.as_str()]));
    #[cfg(not(unix))]
    candidate_bases.push((tmp_base, vec!["orca-session-staging"]));

    let mut last_err: Option<HarnessError> = None;
    for (anchor, rel_parts) in candidate_bases {
        if fs::metadata(&anchor).is_err() {
            if let Err(e) = fs::create_dir_all(&anchor) {
                last_err = Some(HarnessError::Io(e));
                continue;
            }
        }
        let base_dir = match ensure_non_symlink_dir_chain(&anchor, &rel_parts) {
            Ok(d) => d,
            Err(e) => {
                last_err = Some(e);
                continue;
            }
        };
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if let Ok(m) = fs::symlink_metadata(&base_dir) {
                if m.uid() != current_euid() {
                    last_err = Some(HarnessError::InvalidInput(format!(
                        "session staging base '{}' is not owned by current user",
                        base_dir.display()
                    )));
                    continue;
                }
            }
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&base_dir, fs::Permissions::from_mode(0o700));
        }

        let root = base_dir.join(dir_name);
        match create_private_dir(&root) {
            Ok(()) => return Ok(root),
            Err(e) => {
                last_err = Some(HarnessError::Io(e));
            }
        }
    }

    Err(last_err.unwrap_or_else(|| {
        HarnessError::Io(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "unable to create private session staging directory",
        ))
    }))
}

fn open_regular_file_nofollow(path: &Path) -> io::Result<fs::File> {
    let sym_meta = fs::symlink_metadata(path)?;
    let sym_ft = sym_meta.file_type();
    if sym_ft.is_symlink() || !sym_ft.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "refusing to read symlink or non-regular file '{}'",
                path.display()
            ),
        ));
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(LINUX_O_NOFOLLOW | LINUX_O_NONBLOCK);
    }
    let file = opts.open(path)?;
    let fd_meta = file.metadata()?;
    if !fd_meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("opened source '{}' is not a regular file", path.display()),
        ));
    }
    Ok(file)
}

fn open_create_new_file_private(path: &Path) -> io::Result<fs::File> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(LINUX_O_NOFOLLOW);
    }
    opts.open(path)
}

fn create_private_dir(path: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path)
}

fn copy_file_stream_bounded(
    src_file: &mut fs::File,
    dst_file: &mut fs::File,
    max_bytes: u64,
) -> io::Result<u64> {
    let mut limited = src_file.take(max_bytes.saturating_add(1));
    let mut buf = [0u8; 8192];
    let mut total: u64 = 0;
    loop {
        let n = limited.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("file exceeded remaining {max_bytes} byte staging limit"),
            ));
        }
        dst_file.write_all(&buf[..n])?;
    }
    dst_file.flush()?;
    Ok(total)
}

fn copy_file_bounded_create_new(
    src: &Path,
    dst: &Path,
    remaining_bytes: &mut u64,
) -> Result<u64, HarnessError> {
    let mut src_file = open_regular_file_nofollow(src)?;
    let fd_meta = src_file.metadata()?;
    if fd_meta.len() > *remaining_bytes {
        return Err(HarnessError::InvalidInput(format!(
            "session file '{}' ({} bytes) exceeds remaining {} byte copy limit",
            src.display(),
            fd_meta.len(),
            *remaining_bytes
        )));
    }
    let mut dst_file = open_create_new_file_private(dst).map_err(|e| {
        if e.kind() == io::ErrorKind::AlreadyExists {
            HarnessError::InvalidInput(format!(
                "refusing to overwrite existing host session file '{}'",
                dst.display()
            ))
        } else {
            HarnessError::Io(e)
        }
    })?;
    let max_bytes = *remaining_bytes;
    let res = copy_file_stream_bounded(&mut src_file, &mut dst_file, max_bytes);
    drop(dst_file);
    match res {
        Ok(written) => {
            *remaining_bytes -= written;
            Ok(written)
        }
        Err(err) => {
            let _ = fs::remove_file(dst);
            Err(HarnessError::InvalidInput(format!(
                "failed copying session file '{}': {err}",
                src.display()
            )))
        }
    }
}

fn copy_file_bounded_atomic_overwrite(
    src: &Path,
    dst: &Path,
    remaining_bytes: &mut u64,
) -> Result<u64, HarnessError> {
    let mut src_file = open_regular_file_nofollow(src)?;
    let fd_meta = src_file.metadata()?;
    if fd_meta.len() > *remaining_bytes {
        return Err(HarnessError::InvalidInput(format!(
            "session file '{}' ({} bytes) exceeds remaining {} byte copy limit",
            src.display(),
            fd_meta.len(),
            *remaining_bytes
        )));
    }

    match fs::symlink_metadata(dst) {
        Ok(m) => {
            if m.file_type().is_symlink() || !m.file_type().is_file() {
                return Err(HarnessError::InvalidInput(format!(
                    "refusing to overwrite host symlink or non-regular file '{}'",
                    dst.display()
                )));
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(HarnessError::Io(e)),
    }

    let Some(parent) = dst.parent() else {
        return Err(HarnessError::InvalidInput(format!(
            "destination session file '{}' has no parent directory",
            dst.display()
        )));
    };
    let tmp_path = parent.join(format!(".orca-stage-{}.tmp", uuid::Uuid::new_v4()));
    let mut tmp_file = open_create_new_file_private(&tmp_path)?;
    let max_bytes = *remaining_bytes;
    let res = copy_file_stream_bounded(&mut src_file, &mut tmp_file, max_bytes);
    drop(tmp_file);
    let written = match res {
        Ok(n) => n,
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(HarnessError::InvalidInput(format!(
                "failed copying session file '{}': {err}",
                src.display()
            )));
        }
    };

    // Re-check destination is not a symlink right before atomic rename.
    match fs::symlink_metadata(dst) {
        Ok(m) if m.file_type().is_symlink() || !m.file_type().is_file() => {
            let _ = fs::remove_file(&tmp_path);
            return Err(HarnessError::InvalidInput(format!(
                "refusing to overwrite host symlink or non-regular file '{}'",
                dst.display()
            )));
        }
        Err(e) if e.kind() != io::ErrorKind::NotFound => {
            let _ = fs::remove_file(&tmp_path);
            return Err(HarnessError::Io(e));
        }
        _ => {}
    }

    if let Err(err) = fs::rename(&tmp_path, dst) {
        let _ = fs::remove_file(&tmp_path);
        return Err(HarnessError::Io(err));
    }

    *remaining_bytes -= written;
    Ok(written)
}

#[allow(clippy::too_many_arguments)]
fn copy_tree_bounded(
    src_dir: &Path,
    dst_dir: &Path,
    depth: usize,
    max_depth: usize,
    remaining_files: &mut usize,
    remaining_bytes: &mut u64,
    allow_overwrite: bool,
    stats: &mut SessionCommitStats,
) -> Result<(), HarnessError> {
    let entries = fs::read_dir(src_dir)?;
    for entry_res in entries {
        let entry = entry_res?;
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            stats.skipped_entries += 1;
            continue;
        };
        if !is_safe_subtree_entry_name(name) {
            stats.skipped_entries += 1;
            continue;
        }
        let src_path = entry.path();
        let meta = match fs::symlink_metadata(&src_path) {
            Ok(m) => m,
            Err(_) => {
                stats.skipped_entries += 1;
                continue;
            }
        };
        let ft = meta.file_type();
        if ft.is_symlink() {
            warn!(
                path = %src_path.display(),
                "skipping symlink inside session staging tree"
            );
            stats.skipped_entries += 1;
            continue;
        }
        if ft.is_dir() {
            if depth >= max_depth {
                return Err(HarnessError::InvalidInput(format!(
                    "session directory tree exceeded max depth {max_depth}"
                )));
            }
            let next_dst = dst_dir.join(name);
            if allow_overwrite {
                ensure_existing_or_create_non_symlink_dir(&next_dst)?;
            } else {
                create_private_dir(&next_dst).map_err(|e| {
                    if e.kind() == io::ErrorKind::AlreadyExists {
                        HarnessError::InvalidInput(format!(
                            "refusing to overwrite existing host session directory '{}'",
                            next_dst.display()
                        ))
                    } else {
                        HarnessError::Io(e)
                    }
                })?;
            }
            copy_tree_bounded(
                &src_path,
                &next_dst,
                depth + 1,
                max_depth,
                remaining_files,
                remaining_bytes,
                allow_overwrite,
                stats,
            )?;
        } else if ft.is_file() {
            if *remaining_files == 0 {
                return Err(HarnessError::InvalidInput(format!(
                    "session copy exceeded {MAX_SESSION_COPY_FILES} file limit"
                )));
            }
            let dst_file = dst_dir.join(name);
            let n = if allow_overwrite {
                copy_file_bounded_atomic_overwrite(&src_path, &dst_file, remaining_bytes)?
            } else {
                copy_file_bounded_create_new(&src_path, &dst_file, remaining_bytes)?
            };
            *remaining_files -= 1;
            stats.files_copied += 1;
            stats.bytes_copied += n;
        } else {
            warn!(
                path = %src_path.display(),
                "skipping non-regular entry (FIFO/socket/device) inside session staging tree"
            );
            stats.skipped_entries += 1;
        }
    }
    Ok(())
}

fn prevalidate_tree_bounded(
    src_dir: &Path,
    depth: usize,
    max_depth: usize,
    remaining_files: &mut usize,
    remaining_bytes: &mut u64,
) -> Result<(), HarnessError> {
    let entries = fs::read_dir(src_dir)?;
    for entry_res in entries {
        let entry = entry_res?;
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        if !is_safe_subtree_entry_name(name) {
            continue;
        }
        let src_path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&src_path) else {
            continue;
        };
        let ft = meta.file_type();
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            if depth >= max_depth {
                return Err(HarnessError::InvalidInput(format!(
                    "session directory tree exceeded max depth {max_depth}"
                )));
            }
            prevalidate_tree_bounded(
                &src_path,
                depth + 1,
                max_depth,
                remaining_files,
                remaining_bytes,
            )?;
        } else if ft.is_file() {
            if *remaining_files == 0 {
                return Err(HarnessError::InvalidInput(format!(
                    "session copy exceeded {MAX_SESSION_COPY_FILES} file limit"
                )));
            }
            let src_file = open_regular_file_nofollow(&src_path)?;
            let len = src_file.metadata()?.len();
            if len > *remaining_bytes {
                return Err(HarnessError::InvalidInput(format!(
                    "session file '{}' ({len} bytes) exceeds remaining {} byte copy limit",
                    src_path.display(),
                    *remaining_bytes
                )));
            }
            *remaining_files -= 1;
            *remaining_bytes -= len;
        }
    }
    Ok(())
}

fn existing_non_symlink_dir_chain(root: &Path, components: &[&str]) -> Option<PathBuf> {
    let mut cur = root.to_path_buf();
    for comp in components {
        cur.push(comp);
        let meta = fs::symlink_metadata(&cur).ok()?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            warn!(
                path = %cur.display(),
                "refusing to traverse host symlink or non-directory"
            );
            return None;
        }
    }
    Some(cur)
}

/// Walks `components` under `root` via `symlink_metadata`, returning:
/// - `Ok(Some(path))` if every component exists as a real non-symlink directory,
/// - `Ok(None)` if any component is `NotFound` (all preceding components verified non-symlink),
/// - `Err(...)` if any existing component is a symlink, non-directory, or fails `symlink_metadata`.
fn checked_existing_non_symlink_dir_chain(
    root: &Path,
    components: &[&str],
) -> Result<Option<PathBuf>, HarnessError> {
    let mut cur = root.to_path_buf();
    for comp in components {
        cur.push(comp);
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return Err(HarnessError::InvalidInput(format!(
                        "refusing to traverse symlink or non-directory '{}'",
                        cur.display()
                    )));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(HarnessError::Io(e)),
        }
    }
    Ok(Some(cur))
}

/// Validates that `root` is a directory and every already-existing component in `components` is a
/// real non-symlink directory, without creating any missing directories on host.
fn verify_existing_host_dir_chain_non_symlink(
    root: &Path,
    components: &[&str],
) -> Result<PathBuf, HarnessError> {
    let root_meta = fs::metadata(root).map_err(|e| {
        HarnessError::InvalidInput(format!(
            "session directory root '{}' is unavailable: {e}",
            root.display()
        ))
    })?;
    if !root_meta.is_dir() {
        return Err(HarnessError::InvalidInput(format!(
            "session directory root '{}' is not a directory",
            root.display()
        )));
    }
    let mut cur = root.to_path_buf();
    let mut missing = false;
    for comp in components {
        if comp.is_empty()
            || *comp == "."
            || *comp == ".."
            || comp.contains('/')
            || comp.contains('\\')
        {
            return Err(HarnessError::InvalidInput(format!(
                "unsafe directory component '{comp}' in session path"
            )));
        }
        cur.push(comp);
        if !missing {
            match fs::symlink_metadata(&cur) {
                Ok(m) => {
                    if m.file_type().is_symlink() || !m.is_dir() {
                        return Err(HarnessError::InvalidInput(format!(
                            "refusing to traverse symlink or non-directory '{}'",
                            cur.display()
                        )));
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    missing = true;
                }
                Err(e) => return Err(HarnessError::Io(e)),
            }
        }
    }
    Ok(cur)
}

fn ensure_existing_or_create_non_symlink_dir(path: &Path) -> Result<(), HarnessError> {
    match fs::symlink_metadata(path) {
        Ok(m) => {
            if m.file_type().is_symlink() || !m.is_dir() {
                return Err(HarnessError::InvalidInput(format!(
                    "refusing to traverse host symlink or non-directory '{}'",
                    path.display()
                )));
            }
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            create_private_dir(path)?;
            Ok(())
        }
        Err(e) => Err(HarnessError::Io(e)),
    }
}

fn ensure_non_symlink_dir_chain(root: &Path, components: &[&str]) -> Result<PathBuf, HarnessError> {
    let root_meta = fs::metadata(root).map_err(|e| {
        HarnessError::InvalidInput(format!(
            "session directory root '{}' is unavailable: {e}",
            root.display()
        ))
    })?;
    if !root_meta.is_dir() {
        return Err(HarnessError::InvalidInput(format!(
            "session directory root '{}' is not a directory",
            root.display()
        )));
    }
    let mut cur = root.to_path_buf();
    for comp in components {
        if comp.is_empty()
            || *comp == "."
            || *comp == ".."
            || comp.contains('/')
            || comp.contains('\\')
        {
            return Err(HarnessError::InvalidInput(format!(
                "unsafe directory component '{comp}' in session path"
            )));
        }
        cur.push(comp);
        match fs::symlink_metadata(&cur) {
            Ok(m) => {
                if m.file_type().is_symlink() || !m.is_dir() {
                    return Err(HarnessError::InvalidInput(format!(
                        "refusing to traverse symlink or non-directory '{}'",
                        cur.display()
                    )));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if let Err(create_err) = create_private_dir(&cur) {
                    if create_err.kind() == io::ErrorKind::AlreadyExists {
                        let m = fs::symlink_metadata(&cur)?;
                        if m.file_type().is_symlink() || !m.is_dir() {
                            return Err(HarnessError::InvalidInput(format!(
                                "refusing to traverse symlink or non-directory '{}'",
                                cur.display()
                            )));
                        }
                    } else {
                        return Err(HarnessError::Io(create_err));
                    }
                }
            }
            Err(e) => return Err(HarnessError::Io(e)),
        }
    }
    Ok(cur)
}

fn ensure_staging_rel_dir_chain(root: &Path, rel: &Path) -> Result<PathBuf, HarnessError> {
    let mut comps: Vec<&str> = Vec::new();
    for c in rel.components() {
        match c {
            Component::Normal(s) => {
                let s_str = s.to_str().ok_or_else(|| {
                    HarnessError::InvalidInput("non-UTF-8 session relative component".to_string())
                })?;
                comps.push(s_str);
            }
            _ => {
                return Err(HarnessError::InvalidInput(format!(
                    "unsafe relative session path '{}'",
                    rel.display()
                )));
            }
        }
    }
    ensure_non_symlink_dir_chain(root, &comps)
}

fn is_safe_claude_slug(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 255
        && !name.starts_with('.')
        && !name.eq_ignore_ascii_case("memory")
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
        && !name.bytes().any(|b| b < 0x20 || b == 0x7f)
}

fn is_safe_subtree_entry_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && name.len() <= 255
        && !name.contains('/')
        && !name.contains('\\')
        && !name.bytes().any(|b| b < 0x20 || b == 0x7f)
        && !(name.starts_with(".orca-stage-") && name.ends_with(".tmp"))
}

fn is_safe_codex_date_dir(name: &str) -> bool {
    (1..=4).contains(&name.len()) && name.bytes().all(|b| b.is_ascii_digit())
}

fn is_standard_uuid(s: &str) -> bool {
    if s.len() != 36 {
        return false;
    }
    let bytes = s.as_bytes();
    for &dash in &[8usize, 13, 18, 23] {
        if bytes[dash] != b'-' {
            return false;
        }
    }
    bytes
        .iter()
        .enumerate()
        .all(|(i, &b)| matches!(i, 8 | 13 | 18 | 23) || b.is_ascii_hexdigit())
}

/// Strictly validates a Codex session/thread ID for rollout filename matching, seeding, and
/// commit copy-back:
/// - Must pass [`validate_conversation_id`].
/// - Must be at least 12 characters long (accepts real 36-char UUIDs and test thread IDs while
///   rejecting short generic tokens).
/// - Must NOT be `"rollout"` (case-insensitive).
/// - Must NOT be a pure date/timestamp prefix (digits + `-`/`_`/`T` only, such as `"2026-12-02"`
///   or `"2026-12-02T12-00-00"`): requires standard hyphenated UUID shape OR at least one ASCII
///   alphabetic character other than `T`/`t`.
pub(crate) fn validate_codex_session_id(raw: &str) -> Result<&str, HarnessError> {
    let id = validate_conversation_id(raw)?;
    if id.len() < 12 {
        return Err(HarnessError::InvalidInput(format!(
            "invalid Codex conversation_id length (expected >= 12 chars, got {})",
            id.len()
        )));
    }
    if id.eq_ignore_ascii_case("rollout") {
        return Err(HarnessError::InvalidInput(
            "refusing reserved Codex prefix 'rollout' as conversation_id".to_string(),
        ));
    }
    let has_non_t_alpha = id
        .bytes()
        .any(|b| b.is_ascii_alphabetic() && !matches!(b, b'T' | b't'));
    if !has_non_t_alpha && !is_standard_uuid(id) {
        return Err(HarnessError::InvalidInput(format!(
            "refusing date/timestamp-only Codex conversation_id '{id}'"
        )));
    }
    Ok(id)
}

fn codex_filename_matches_id(file_name: &str, conv_id: &str) -> bool {
    if validate_codex_session_id(conv_id).is_err() {
        return false;
    }
    if file_name.is_empty()
        || file_name.len() > 255
        || file_name.starts_with('.')
        || file_name.contains('/')
        || file_name.contains('\\')
        || file_name.contains("..")
        || file_name.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return false;
    }
    let Some(stem) = file_name.strip_suffix(".jsonl") else {
        return false;
    };
    stem == conv_id || stem.ends_with(&format!("-{conv_id}"))
}

fn codex_tree_contains_matching_rollout(dir: &Path, depth: usize, conv_id: &str) -> bool {
    if depth >= MAX_CODEX_WALK_DEPTH {
        return false;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        let ft = meta.file_type();
        if ft.is_symlink() {
            continue;
        }
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        if ft.is_dir() {
            if depth + 1 < MAX_CODEX_WALK_DEPTH
                && codex_tree_contains_matching_rollout(&path, depth + 1, conv_id)
            {
                return true;
            }
        } else if ft.is_file() && codex_filename_matches_id(name, conv_id) {
            return true;
        }
    }
    false
}

fn collect_codex_rollout_files(
    dir: &Path,
    rel_prefix: &Path,
    depth: usize,
    conv_id: &str,
    out: &mut Vec<(PathBuf, PathBuf)>,
    skipped: &mut usize,
) {
    if depth >= MAX_CODEX_WALK_DEPTH {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        let ft = meta.file_type();
        if ft.is_symlink() {
            *skipped += 1;
            continue;
        }
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            *skipped += 1;
            continue;
        };
        if ft.is_dir() {
            if depth + 1 >= MAX_CODEX_WALK_DEPTH || !is_safe_codex_date_dir(name) {
                *skipped += 1;
                continue;
            }
            collect_codex_rollout_files(
                &path,
                &rel_prefix.join(name),
                depth + 1,
                conv_id,
                out,
                skipped,
            );
        } else if ft.is_file() {
            if codex_filename_matches_id(name, conv_id) {
                out.push((rel_prefix.join(name), path));
            }
        } else {
            *skipped += 1;
        }
    }
}

fn make_real_dirs_removable(root: &Path) {
    let mut stack: Vec<PathBuf> = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(meta) = fs::symlink_metadata(&dir) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_dir() {
            continue;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if meta.permissions().mode() & 0o700 != 0o700 {
                let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
            }
        }
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry_res in entries.flatten() {
                let p = entry_res.path();
                if fs::symlink_metadata(&p).is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir())
                {
                    stack.push(p);
                }
            }
        }
    }
}

fn remove_staging_dir_safely(root: &Path) {
    if let Err(err) = fs::remove_dir_all(root) {
        if err.kind() == io::ErrorKind::NotFound {
            return;
        }
        if err.kind() == io::ErrorKind::PermissionDenied {
            make_real_dirs_removable(root);
            if let Err(retry_err) = fs::remove_dir_all(root) {
                if retry_err.kind() != io::ErrorKind::NotFound {
                    warn!(
                        path = %root.display(),
                        error = %retry_err,
                        "failed to remove session staging directory"
                    );
                }
            }
        } else {
            warn!(
                path = %root.display(),
                error = %err,
                "failed to remove session staging directory"
            );
        }
    }
}

fn read_bounded_regular_file(path: &Path, max_bytes: u64) -> Result<String, HarnessError> {
    let sym_meta = fs::symlink_metadata(path).map_err(|e| {
        HarnessError::InvalidInput(format!(
            "worktree metadata '{}' does not exist: {e}",
            path.display()
        ))
    })?;
    if !sym_meta.file_type().is_file() || sym_meta.file_type().is_symlink() {
        return Err(HarnessError::InvalidInput(format!(
            "worktree metadata '{}' must be a regular non-symlink file",
            path.display()
        )));
    }
    if sym_meta.len() > max_bytes {
        return Err(HarnessError::InvalidInput(format!(
            "worktree metadata '{}' exceeds {} byte limit",
            path.display(),
            max_bytes
        )));
    }
    let file = fs::File::open(path).map_err(|e| {
        HarnessError::InvalidInput(format!(
            "failed to open worktree metadata '{}': {e}",
            path.display()
        ))
    })?;
    let fd_meta = file.metadata().map_err(|e| {
        HarnessError::InvalidInput(format!(
            "failed to stat worktree metadata '{}': {e}",
            path.display()
        ))
    })?;
    if !fd_meta.file_type().is_file() {
        return Err(HarnessError::InvalidInput(format!(
            "opened worktree metadata '{}' is not a regular file",
            path.display()
        )));
    }
    let mut buf = Vec::with_capacity(sym_meta.len().min(max_bytes) as usize);
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| {
            HarnessError::InvalidInput(format!(
                "failed to read worktree metadata '{}': {e}",
                path.display()
            ))
        })?;
    if buf.len() as u64 > max_bytes {
        return Err(HarnessError::InvalidInput(format!(
            "worktree metadata '{}' exceeded {} byte read cap",
            path.display(),
            max_bytes
        )));
    }
    String::from_utf8(buf).map_err(|_| {
        HarnessError::InvalidInput(format!(
            "worktree metadata '{}' is not valid UTF-8",
            path.display()
        ))
    })
}

/// Strictly validates that `admin_dir` is a single registered git worktree admin directory
/// (`<repo_common_dir>/worktrees/<name>`), NEVER a whole `.git` directory, `.git/hooks`,
/// `.git/worktrees` parent, or a symlink.
///
/// Requires `<common_dir>/HEAD` (regular non-symlink file) AND `<common_dir>/objects`
/// (non-symlink directory), bounded non-symlink `gitdir` & `commondir` (with `commondir`
/// resolving strictly to `<common_dir>`), no `config`/`config.worktree`/`hooks` inside
/// `admin_dir`, and non-symlink `index` (when present).
pub fn validate_worktree_git_admin_dir(admin_dir: &Path) -> Result<PathBuf, HarnessError> {
    if !admin_dir.is_absolute() {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' must be absolute",
            admin_dir.display()
        )));
    }
    if admin_dir
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' cannot contain '..'",
            admin_dir.display()
        )));
    }
    let meta = fs::symlink_metadata(admin_dir).map_err(|e| {
        HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' does not exist: {e}",
            admin_dir.display()
        ))
    })?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' must be a non-symlink directory",
            admin_dir.display()
        )));
    }
    let canon = fs::canonicalize(admin_dir).map_err(|e| {
        HarnessError::InvalidInput(format!(
            "failed to canonicalize worktree_git_admin_dir '{}': {e}",
            admin_dir.display()
        ))
    })?;
    let Some(name) = canon.file_name().and_then(OsStr::to_str) else {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' has invalid directory name",
            canon.display()
        )));
    };
    if name.is_empty() || name == "." || name == ".." || name == "hooks" {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' has disallowed leaf name '{name}'",
            canon.display()
        )));
    }
    let Some(parent) = canon.parent() else {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' has no parent directory",
            canon.display()
        )));
    };
    if parent.file_name().and_then(OsStr::to_str) != Some("worktrees") {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' must be a direct child of a 'worktrees' directory (refusing whole .git bind)",
            canon.display()
        )));
    }
    let Some(common_dir) = parent.parent() else {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' has no git common directory grandparent",
            canon.display()
        )));
    };
    let head_ok = fs::symlink_metadata(common_dir.join("HEAD"))
        .is_ok_and(|m| m.file_type().is_file() && !m.file_type().is_symlink());
    let objects_ok = fs::symlink_metadata(common_dir.join("objects"))
        .is_ok_and(|m| m.is_dir() && !m.file_type().is_symlink());
    if !(head_ok && objects_ok) {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' grandparent '{}' is not a valid git common directory (requires HEAD file and objects dir)",
            canon.display(),
            common_dir.display()
        )));
    }

    // Reject injected per-worktree config/hooks inside the admin directory.
    for forbidden in ["config", "config.worktree", "hooks"] {
        if fs::symlink_metadata(canon.join(forbidden)).is_ok() {
            return Err(HarnessError::InvalidInput(format!(
                "worktree_git_admin_dir '{}' contains forbidden entry '{forbidden}'",
                canon.display()
            )));
        }
    }

    // Bounded non-symlink check for `gitdir`.
    let _gitdir_raw = read_bounded_regular_file(&canon.join("gitdir"), MAX_GIT_POINTER_FILE_BYTES)?;

    // Bounded non-symlink check for `commondir`, resolving strictly to `common_dir`.
    let commondir_raw =
        read_bounded_regular_file(&canon.join("commondir"), MAX_GIT_POINTER_FILE_BYTES)?;
    let commondir_lines: Vec<&str> = commondir_raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if commondir_lines.len() != 1 {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' has malformed commondir file",
            canon.display()
        )));
    }
    let resolved_common = {
        let p = PathBuf::from(commondir_lines[0]);
        if p.is_relative() {
            canon.join(p)
        } else {
            p
        }
    };
    let canon_common = fs::canonicalize(common_dir).unwrap_or_else(|_| common_dir.to_path_buf());
    let canon_resolved_common = fs::canonicalize(&resolved_common).map_err(|_| {
        HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' commondir target '{}' cannot be resolved",
            canon.display(),
            commondir_lines[0]
        ))
    })?;
    if canon_resolved_common != canon_common {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' commondir '{}' does not match '{}'",
            canon.display(),
            canon_resolved_common.display(),
            canon_common.display()
        )));
    }

    // If `index` exists, reject symlinks or non-regular files.
    let idx_path = canon.join("index");
    if let Ok(idx_meta) = fs::symlink_metadata(&idx_path) {
        if !idx_meta.file_type().is_file() || idx_meta.file_type().is_symlink() {
            return Err(HarnessError::InvalidInput(format!(
                "worktree_git_admin_dir '{}' index is a symlink or non-regular file",
                canon.display()
            )));
        }
    }

    Ok(canon)
}

/// Verifies mutual linkage between `canon_admin` (`<common_dir>/worktrees/<name>`) and
/// `canon_wt` (`<worktree_path>`): `<canon_admin>/gitdir` points to `<canon_wt>/.git` AND
/// `<canon_wt>/.git` is a regular non-symlink file pointing back to `canon_admin`.
fn verify_admin_matches_worktree(canon_admin: &Path, canon_wt: &Path) -> Result<(), HarnessError> {
    let expected_dot_git = canon_wt.join(".git");
    let raw_gitdir =
        read_bounded_regular_file(&canon_admin.join("gitdir"), MAX_GIT_POINTER_FILE_BYTES)?;
    let target_path = PathBuf::from(raw_gitdir.trim());
    let admin_points_to_wt = target_path == expected_dot_git
        || target_path
            .parent()
            .and_then(|p| fs::canonicalize(p).ok())
            .is_some_and(|p| {
                p == canon_wt && target_path.file_name().and_then(OsStr::to_str) == Some(".git")
            });
    if !admin_points_to_wt {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_git_admin_dir '{}' gitdir does not match worktree '{}'",
            canon_admin.display(),
            canon_wt.display()
        )));
    }

    let dot_git_raw = read_bounded_regular_file(&expected_dot_git, 4096)?;
    let lines: Vec<&str> = dot_git_raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() != 1 {
        return Err(HarnessError::InvalidInput(format!(
            "worktree '{}' .git file has unexpected line count",
            canon_wt.display()
        )));
    }
    let Some(declared_raw) = lines[0].strip_prefix("gitdir:").map(str::trim) else {
        return Err(HarnessError::InvalidInput(format!(
            "worktree '{}' .git file does not start with 'gitdir:'",
            canon_wt.display()
        )));
    };
    let declared_path = {
        let p = PathBuf::from(declared_raw);
        if p.is_relative() {
            canon_wt.join(p)
        } else {
            p
        }
    };
    let canon_declared = fs::canonicalize(&declared_path).map_err(|_| {
        HarnessError::InvalidInput(format!(
            "worktree '{}' .git target '{}' is invalid",
            canon_wt.display(),
            declared_raw
        ))
    })?;
    if canon_declared != canon_admin {
        return Err(HarnessError::InvalidInput(format!(
            "worktree '{}' .git points to '{}', expected '{}'",
            canon_wt.display(),
            canon_declared.display(),
            canon_admin.display()
        )));
    }
    Ok(())
}

/// Bidirectional path overlap check on both raw and canonical paths.
///
/// Returns `true` if `a == b`, `a` is inside `b`, OR `b` is inside `a` (preventing ancestor
/// mounts such as `~/.config` or `~/.local` from shadowing child `--tmpfs` masks).
fn paths_overlap(a: &Path, b: &Path) -> bool {
    let canon_a = fs::canonicalize(a).unwrap_or_else(|_| a.to_path_buf());
    let canon_b = fs::canonicalize(b).unwrap_or_else(|_| b.to_path_buf());
    a == b
        || a.starts_with(b)
        || b.starts_with(a)
        || canon_a == canon_b
        || canon_a.starts_with(&canon_b)
        || canon_b.starts_with(&canon_a)
}

fn is_path_inside_masked(path: &Path, masked_dirs: &HashSet<PathBuf>) -> bool {
    masked_dirs.iter().any(|m| paths_overlap(path, m))
}

fn validate_worktree_bind_path(
    wt: &Path,
    sensitive_paths: &HashSet<PathBuf>,
    allowed_state_roots: &[PathBuf],
    home: &Path,
) -> Result<PathBuf, HarnessError> {
    if !wt.is_absolute() {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_path '{}' must be absolute",
            wt.display()
        )));
    }
    let meta = fs::symlink_metadata(wt).map_err(|e| {
        HarnessError::InvalidInput(format!(
            "worktree_path '{}' does not exist: {e}",
            wt.display()
        ))
    })?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(HarnessError::InvalidInput(format!(
            "worktree_path '{}' must be a non-symlink directory",
            wt.display()
        )));
    }
    let canon = fs::canonicalize(wt).map_err(|e| {
        HarnessError::InvalidInput(format!(
            "failed to canonicalize worktree_path '{}': {e}",
            wt.display()
        ))
    })?;
    if canon == Path::new("/") || canon == home {
        return Err(HarnessError::InvalidInput(format!(
            "refusing unsafe worktree_path '{}'",
            canon.display()
        )));
    }
    for masked in sensitive_paths {
        if paths_overlap(&canon, masked) {
            // ONLY allow a direct child strictly inside `<orca_state_dir>/worktrees/<job-id>`
            // (never an ancestor like `~/.local` / `~/.local/state` / `~/.local/state/orca`!).
            let allowed_wt_child = allowed_state_roots.iter().any(|state_dir| {
                let wt_root = state_dir.join("worktrees");
                canon.parent() == Some(wt_root.as_path()) && canon != *state_dir
            });
            if !allowed_wt_child {
                return Err(HarnessError::InvalidInput(format!(
                    "refusing worktree_path '{}' overlapping masked directory '{}'",
                    canon.display(),
                    masked.display()
                )));
            }
        }
    }
    Ok(canon)
}

fn push_mask_dir(
    args: &mut Vec<OsString>,
    mounted_masks: &mut HashSet<PathBuf>,
    sensitive_paths: &mut HashSet<PathBuf>,
    path: PathBuf,
) {
    sensitive_paths.insert(path.clone());
    if mounted_masks.contains(&path) {
        return;
    }
    let Ok(sym_meta) = fs::symlink_metadata(&path) else {
        return;
    };
    if sym_meta.is_dir() {
        args.push(OsString::from("--tmpfs"));
        args.push(path.as_os_str().to_os_string());
        mounted_masks.insert(path);
    } else if sym_meta.file_type().is_symlink() {
        if let Ok(target_meta) = fs::metadata(&path) {
            if target_meta.is_dir() {
                args.push(OsString::from("--tmpfs"));
                args.push(path.as_os_str().to_os_string());
                mounted_masks.insert(path);
            } else if target_meta.is_file() {
                args.push(OsString::from("--ro-bind"));
                args.push(OsString::from("/dev/null"));
                args.push(path.as_os_str().to_os_string());
                mounted_masks.insert(path);
            }
        }
    } else if sym_meta.is_file() {
        args.push(OsString::from("--ro-bind"));
        args.push(OsString::from("/dev/null"));
        args.push(path.as_os_str().to_os_string());
        mounted_masks.insert(path);
    }
}

fn push_mask_file(
    args: &mut Vec<OsString>,
    mounted_masks: &mut HashSet<PathBuf>,
    sensitive_paths: &mut HashSet<PathBuf>,
    path: PathBuf,
) {
    sensitive_paths.insert(path.clone());
    if mounted_masks.contains(&path) {
        return;
    }
    let Ok(sym_meta) = fs::symlink_metadata(&path) else {
        return;
    };
    if sym_meta.is_file() {
        args.push(OsString::from("--ro-bind"));
        args.push(OsString::from("/dev/null"));
        args.push(path.as_os_str().to_os_string());
        mounted_masks.insert(path);
    } else if sym_meta.is_dir() {
        args.push(OsString::from("--tmpfs"));
        args.push(path.as_os_str().to_os_string());
        mounted_masks.insert(path);
    } else if sym_meta.file_type().is_symlink() {
        if let Ok(target_meta) = fs::metadata(&path) {
            if target_meta.is_file() {
                args.push(OsString::from("--ro-bind"));
                args.push(OsString::from("/dev/null"));
                args.push(path.as_os_str().to_os_string());
                mounted_masks.insert(path);
            } else if target_meta.is_dir() {
                args.push(OsString::from("--tmpfs"));
                args.push(path.as_os_str().to_os_string());
                mounted_masks.insert(path);
            }
        }
    }
}

fn symlinked_harness_path_err(path: &Path) -> HarnessError {
    HarnessError::InvalidInput(format!(
        "refusing to run sandboxed worker with symlinked harness path '{}'",
        path.display()
    ))
}

/// Safely binds an active harness state directory (strictly non-symlink and non-overlapping
/// with any sensitive mask). Fails closed if `dir` exists as a symlink. Returns `Ok(true)` if
/// `--bind` was emitted.
fn push_active_harness_bind_dir(
    bwrap_args: &mut Vec<OsString>,
    dir: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) -> Result<bool, HarnessError> {
    let meta = match fs::symlink_metadata(dir) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(HarnessError::Io(e)),
    };
    if meta.file_type().is_symlink() {
        return Err(symlinked_harness_path_err(dir));
    }
    if !meta.is_dir() {
        warn!(
            path = %dir.display(),
            "refusing to bind non-directory harness state path"
        );
        return Ok(false);
    }
    if is_path_inside_masked(dir, sensitive_paths) {
        warn!(
            path = %dir.display(),
            "refusing to bind harness state directory overlapping sensitive mask"
        );
        return Ok(false);
    }
    bwrap_args.push(OsString::from("--bind"));
    bwrap_args.push(dir.as_os_str().to_os_string());
    bwrap_args.push(dir.as_os_str().to_os_string());
    Ok(true)
}

/// Mounts an active harness config/state directory on an ephemeral `--tmp-overlay`
/// (`--overlay-src <dir> --tmp-overlay <dir>`) when it exists on host as a real non-symlink
/// directory and does not overlap any sensitive mask. Fails closed if `dir` exists as a symlink.
///
/// Any writes, creations, deletions, or renames inside `<dir>` land strictly in an invisible
/// tmpfs that disappears when `bwrap` exits — NEVER mutating the host directory. Returns
/// `Ok(true)` if the overlay flags were emitted.
fn push_active_harness_tmp_overlay_dir(
    bwrap_args: &mut Vec<OsString>,
    dir: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) -> Result<bool, HarnessError> {
    let meta = match fs::symlink_metadata(dir) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(HarnessError::Io(e)),
    };
    if meta.file_type().is_symlink() {
        return Err(symlinked_harness_path_err(dir));
    }
    if !meta.is_dir() {
        warn!(
            path = %dir.display(),
            "refusing to overlay non-directory harness state path"
        );
        return Ok(false);
    }
    if is_path_inside_masked(dir, sensitive_paths) {
        warn!(
            path = %dir.display(),
            "refusing to overlay harness state directory overlapping sensitive mask"
        );
        return Ok(false);
    }
    bwrap_args.push(OsString::from("--overlay-src"));
    bwrap_args.push(dir.as_os_str().to_os_string());
    bwrap_args.push(OsString::from("--tmp-overlay"));
    bwrap_args.push(dir.as_os_str().to_os_string());
    Ok(true)
}

/// Overlays `path` strictly read-only (`--ro-bind`) when it exists on host as a regular
/// non-symlink file and does not overlap any sensitive mask.
///
/// Checks ONLY via `symlink_metadata` (NEVER opens the file), preventing symlink traversal and
/// FIFO blocking hangs. Does NOT overlay nonexistent paths with `--ro-bind /dev/null`, because
/// `bwrap` creates a persistent empty `0444` mountpoint file on the writable host bind directory
/// when the destination does not exist.
fn push_ro_file_bind_if_regular(
    bwrap_args: &mut Vec<OsString>,
    path: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return;
    };
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        warn!(
            path = %path.display(),
            "skipping read-only file bind because target is a symlink or non-regular file"
        );
        return;
    }
    if is_path_inside_masked(path, sensitive_paths) {
        return;
    }
    bwrap_args.push(OsString::from("--ro-bind"));
    bwrap_args.push(path.as_os_str().to_os_string());
    bwrap_args.push(path.as_os_str().to_os_string());
}

/// Overlays `path` strictly read-only (`--ro-bind`) when it exists on host as a real
/// non-symlink directory and does not overlap any sensitive mask.
fn push_ro_dir_bind_if_real(
    bwrap_args: &mut Vec<OsString>,
    path: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return;
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        warn!(
            path = %path.display(),
            "skipping read-only directory bind because target is a symlink or non-directory"
        );
        return;
    }
    if is_path_inside_masked(path, sensitive_paths) {
        return;
    }
    bwrap_args.push(OsString::from("--ro-bind"));
    bwrap_args.push(path.as_os_str().to_os_string());
    bwrap_args.push(path.as_os_str().to_os_string());
}

/// Overlays `path` strictly read-only (`--ro-bind`) when it exists on host as a real
/// non-symlink file or directory and does not overlap any sensitive mask.
fn push_ro_entry_bind_if_real(
    bwrap_args: &mut Vec<OsString>,
    path: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return;
    };
    let ft = meta.file_type();
    if ft.is_symlink() || (!ft.is_dir() && !ft.is_file()) {
        warn!(
            path = %path.display(),
            "skipping read-only bind because target is a symlink or non-regular entry"
        );
        return;
    }
    if is_path_inside_masked(path, sensitive_paths) {
        return;
    }
    bwrap_args.push(OsString::from("--ro-bind"));
    bwrap_args.push(path.as_os_str().to_os_string());
    bwrap_args.push(path.as_os_str().to_os_string());
}

/// Masks an existing real non-symlink directory inside an active harness state dir with `--tmpfs`
/// so cross-session history/state is neither readable nor writable. Fails closed if `path` exists
/// on host as a symlink.
fn push_quarantine_tmpfs_dir_if_real(
    bwrap_args: &mut Vec<OsString>,
    path: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) -> Result<(), HarnessError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(HarnessError::Io(e)),
    };
    if meta.file_type().is_symlink() {
        return Err(symlinked_harness_path_err(path));
    }
    if !meta.is_dir() {
        warn!(
            path = %path.display(),
            "skipping quarantine tmpfs mask because target is not a directory"
        );
        return Ok(());
    }
    if is_path_inside_masked(path, sensitive_paths) {
        return Ok(());
    }
    bwrap_args.push(OsString::from("--tmpfs"));
    bwrap_args.push(path.as_os_str().to_os_string());
    Ok(())
}

/// Masks a harness directory (such as `~/.claude/sessions`) with `--tmpfs` when it exists as a
/// real non-symlink directory OR when absent under `use_tmp_overlay` (where the mountpoint is
/// created only in the ephemeral overlay upper tmpfs). Fails closed if `dest_dir` exists on host
/// as a symlink.
fn push_quarantine_tmpfs_dir_or_ephemeral(
    bwrap_args: &mut Vec<OsString>,
    dest_dir: &Path,
    use_tmp_overlay: bool,
    sensitive_paths: &HashSet<PathBuf>,
) -> Result<(), HarnessError> {
    match fs::symlink_metadata(dest_dir) {
        Ok(m) => {
            if m.file_type().is_symlink() {
                return Err(symlinked_harness_path_err(dest_dir));
            }
            if !m.is_dir() {
                warn!(
                    path = %dest_dir.display(),
                    "skipping quarantine tmpfs mask because target is not a directory"
                );
                return Ok(());
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if !use_tmp_overlay {
                return Ok(());
            }
        }
        Err(e) => return Err(HarnessError::Io(e)),
    }
    if is_path_inside_masked(dest_dir, sensitive_paths) {
        return Ok(());
    }
    bwrap_args.push(OsString::from("--tmpfs"));
    bwrap_args.push(dest_dir.as_os_str().to_os_string());
    Ok(())
}

/// Quarantines a harness session store (`~/.claude/projects`, `~/.codex/sessions`,
/// `~/.gemini/antigravity-cli/brain`, or `~/.gemini/antigravity-cli/conversations`) by NEVER
/// binding the host directory directly:
/// - If `staging_dir_opt` is `Some(stage)` (validated real non-symlink dir), mounts
///   `--bind <stage> <dest_dir>` and returns `Ok(true)`.
/// - Otherwise mounts `--tmpfs <dest_dir>` so host sessions are neither readable nor writable,
///   returning `Ok(false)`.
///
/// Fails closed if `dest_dir` exists on host as a symlink. Only mounts when `<dest_dir>` exists as
/// a real non-symlink dir on host OR is absent while `use_tmp_overlay` is active (avoiding
/// creating empty dirs on host in `bwrap < 0.9` fallback).
fn push_session_quarantine_mount(
    bwrap_args: &mut Vec<OsString>,
    dest_dir: &Path,
    staging_dir_opt: Option<&Path>,
    use_tmp_overlay: bool,
    sensitive_paths: &HashSet<PathBuf>,
) -> Result<bool, HarnessError> {
    match fs::symlink_metadata(dest_dir) {
        Ok(m) => {
            if m.file_type().is_symlink() {
                return Err(symlinked_harness_path_err(dest_dir));
            }
            if !m.is_dir() {
                warn!(
                    path = %dest_dir.display(),
                    "skipping session quarantine mount because destination is not a directory"
                );
                return Ok(false);
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if !use_tmp_overlay {
                return Ok(false);
            }
        }
        Err(e) => return Err(HarnessError::Io(e)),
    }
    if is_path_inside_masked(dest_dir, sensitive_paths) {
        return Ok(false);
    }

    if let Some(stage) = staging_dir_opt {
        let stage_ok = stage.is_absolute()
            && !stage
                .components()
                .any(|c| matches!(c, Component::ParentDir))
            && fs::symlink_metadata(stage).is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir());
        if stage_ok {
            bwrap_args.push(OsString::from("--bind"));
            bwrap_args.push(stage.as_os_str().to_os_string());
            bwrap_args.push(dest_dir.as_os_str().to_os_string());
            return Ok(true);
        }
        warn!(
            stage = %stage.display(),
            dest = %dest_dir.display(),
            "invalid session_staging_dir; falling back to --tmpfs quarantine"
        );
    }

    bwrap_args.push(OsString::from("--tmpfs"));
    bwrap_args.push(dest_dir.as_os_str().to_os_string());
    Ok(false)
}

/// Quarantines a host prompt history, daemon log, or cross-session SQLite/proto file
/// (`~/.claude/history.jsonl`, `~/.claude/daemon.log`, `~/.codex/history.jsonl`,
/// `~/.gemini/antigravity-cli/history.jsonl`, or Agy summary/state files) when it exists on host
/// as a regular non-symlink file: mounts `empty_history_file` via `--bind` when provided (so reads
/// return 0 bytes and writes/appends succeed ephemerally), or `--ro-bind /dev/null` otherwise.
/// Fails closed if `host_history_file` exists on host as a symlink.
fn push_history_file_quarantine_mount(
    bwrap_args: &mut Vec<OsString>,
    host_history_file: &Path,
    empty_history_file_opt: Option<&Path>,
    sensitive_paths: &HashSet<PathBuf>,
) -> Result<(), HarnessError> {
    let meta = match fs::symlink_metadata(host_history_file) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(HarnessError::Io(e)),
    };
    if meta.file_type().is_symlink() {
        return Err(symlinked_harness_path_err(host_history_file));
    }
    if !meta.file_type().is_file() {
        warn!(
            path = %host_history_file.display(),
            "skipping history quarantine bind because target is not a regular file"
        );
        return Ok(());
    }
    if is_path_inside_masked(host_history_file, sensitive_paths) {
        return Ok(());
    }

    if let Some(empty_file) = empty_history_file_opt {
        let empty_ok = empty_file.is_absolute()
            && !empty_file
                .components()
                .any(|c| matches!(c, Component::ParentDir))
            && fs::symlink_metadata(empty_file)
                .is_ok_and(|m| !m.file_type().is_symlink() && m.file_type().is_file());
        if empty_ok {
            bwrap_args.push(OsString::from("--bind"));
            bwrap_args.push(empty_file.as_os_str().to_os_string());
            bwrap_args.push(host_history_file.as_os_str().to_os_string());
            return Ok(());
        }
        warn!(
            empty_file = %empty_file.display(),
            dest = %host_history_file.display(),
            "invalid empty_history_file; falling back to --ro-bind /dev/null"
        );
    }

    bwrap_args.push(OsString::from("--ro-bind"));
    bwrap_args.push(OsString::from("/dev/null"));
    bwrap_args.push(host_history_file.as_os_str().to_os_string());
    Ok(())
}

fn is_codex_quarantined_sqlite_name(name: &str) -> bool {
    (name.starts_with("state_") || name.starts_with("logs_")) && name.contains(".sqlite")
}

/// Scans top-level `~/.codex` entries non-recursively via `symlink_metadata` and masks any
/// regular `state_*.sqlite*` or `logs_*.sqlite*` files with `--ro-bind /dev/null` so Codex
/// SQLite state/log databases cannot leak cross-session prompts. Fails closed if any matching
/// entry is a symlink.
fn push_codex_quarantined_sqlite_mounts(
    bwrap_args: &mut Vec<OsString>,
    codex_dir: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) -> Result<(), HarnessError> {
    let entries = match fs::read_dir(codex_dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(HarnessError::Io(e)),
    };
    let mut matched: Vec<PathBuf> = Vec::new();
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        if !is_codex_quarantined_sqlite_name(name) {
            continue;
        }
        let path = entry.path();
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(HarnessError::Io(e)),
        };
        if meta.file_type().is_symlink() {
            return Err(symlinked_harness_path_err(&path));
        }
        if meta.file_type().is_file() && !is_path_inside_masked(&path, sensitive_paths) {
            matched.push(path);
        }
    }
    matched.sort();
    for path in matched {
        bwrap_args.push(OsString::from("--ro-bind"));
        bwrap_args.push(OsString::from("/dev/null"));
        bwrap_args.push(path.as_os_str().to_os_string());
    }
    Ok(())
}

/// Fallback for older `bwrap < 0.9.0` without `--tmp-overlay`: mountpoint-pins
/// `~/.gemini/antigravity-cli` and `~/.gemini/config` (blocking parent renames with `EBUSY`)
/// before overlaying `settings.json`, `mcp`, `bin`, `builtin`, `GEMINI.md`, and `skills` strictly
/// read-only (`--ro-bind`). Fails closed if `antigravity-cli` or `config` is a symlink.
///
/// Checks ONLY via `symlink_metadata` (NEVER opens files), preventing symlink traversal and FIFO
/// blocking hangs.
fn push_agy_ro_config_binds(
    bwrap_args: &mut Vec<OsString>,
    gemini_dir: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) -> Result<(), HarnessError> {
    let agy_dir = gemini_dir.join("antigravity-cli");
    if push_active_harness_bind_dir(bwrap_args, &agy_dir, sensitive_paths)? {
        push_ro_file_bind_if_regular(bwrap_args, &agy_dir.join("settings.json"), sensitive_paths);
        for rel in ["mcp", "bin", "builtin"] {
            push_ro_entry_bind_if_real(bwrap_args, &agy_dir.join(rel), sensitive_paths);
        }
    }

    let cfg_dir = gemini_dir.join("config");
    if push_active_harness_bind_dir(bwrap_args, &cfg_dir, sensitive_paths)? {
        push_ro_file_bind_if_regular(bwrap_args, &cfg_dir.join("GEMINI.md"), sensitive_paths);
        push_ro_entry_bind_if_real(bwrap_args, &cfg_dir.join("skills"), sensitive_paths);
    }
    Ok(())
}

/// Overlays `~/.claude` config, hook, plugin, agent, command, skill, and chrome paths strictly
/// read-only (`--ro-bind`) after `--bind ~/.claude ~/.claude` so sandboxed Claude workers cannot
/// plant or modify host-executed hooks, plugins, skills, native-host binaries, or settings
/// (fallback for older `bwrap < 0.9.0` without `--tmp-overlay`).
///
/// Nonexistent paths are intentionally skipped rather than overlaid with `--ro-bind /dev/null`,
/// which would leave empty `0444` mountpoint files on the host `~/.claude` directory (breaking
/// JSON config parsing); `claude.rs` additionally passes `--setting-sources=` so Claude never
/// loads user/project/local settings files in Orca-launched sessions.
fn push_claude_ro_config_binds(
    bwrap_args: &mut Vec<OsString>,
    claude_dir: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) {
    for rel_file in CLAUDE_FALLBACK_RO_FILES {
        push_ro_file_bind_if_regular(bwrap_args, &claude_dir.join(rel_file), sensitive_paths);
    }
    for rel_dir in CLAUDE_FALLBACK_RO_DIRS {
        push_ro_dir_bind_if_real(bwrap_args, &claude_dir.join(rel_dir), sensitive_paths);
    }
}

/// Overlays `~/.codex` config, hook, rule, plugin, and skill paths strictly read-only
/// (`--ro-bind`) after `--bind ~/.codex ~/.codex` so sandboxed Codex workers cannot tamper with
/// host-executed Codex configuration, hooks, rules, plugins, or skills (fallback for older
/// `bwrap < 0.9.0`).
fn push_codex_ro_config_binds(
    bwrap_args: &mut Vec<OsString>,
    codex_dir: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) {
    for rel_file in CODEX_FALLBACK_RO_FILES {
        push_ro_file_bind_if_regular(bwrap_args, &codex_dir.join(rel_file), sensitive_paths);
    }
    for rel_dir in CODEX_FALLBACK_RO_DIRS {
        push_ro_dir_bind_if_real(bwrap_args, &codex_dir.join(rel_dir), sensitive_paths);
    }
}

/// In no-worktree `JobMode::Execute` mode, overlays `<workdir>/.git` itself strictly read-only
/// (`--ro-bind`) whenever `symlink_metadata(&dot_git)` succeeds and it is a real non-symlink
/// directory or regular non-symlink file (and does not overlap `sensitive_paths`).
///
/// Making `<workdir>/.git` a read-only mountpoint guarantees `mv .git .git.orig` fails with
/// `EBUSY`, creating absent `.git/hooks/` or `.git/config.worktree` fails with `EROFS`, and
/// tampering with `.git/config` or `.git/hooks/*` fails with `EROFS`, while read-only git
/// commands (`git status`, `git diff`, `git log`) keep working.
fn push_no_worktree_git_ro_binds(
    bwrap_args: &mut Vec<OsString>,
    workdir: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) {
    let dot_git = workdir.join(".git");
    let Ok(dot_git_meta) = fs::symlink_metadata(&dot_git) else {
        return;
    };
    let ft = dot_git_meta.file_type();
    if ft.is_symlink() || (!ft.is_dir() && !ft.is_file()) {
        warn!(
            path = %dot_git.display(),
            "skipping read-only .git bind because target is a symlink or non-regular entry"
        );
        return;
    }
    if is_path_inside_masked(&dot_git, sensitive_paths) {
        return;
    }
    bwrap_args.push(OsString::from("--ro-bind"));
    bwrap_args.push(dot_git.as_os_str().to_os_string());
    bwrap_args.push(dot_git.as_os_str().to_os_string());
}

/// Returns `true` if `program` is a safe regular non-symlink harness executable residing inside
/// `<home>/.local/bin` (and its basename is NOT one of Orca's own binaries).
fn is_safe_local_bin_harness(program: &Path, home: &Path) -> bool {
    if !program.is_absolute()
        || program
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    {
        return false;
    }
    let local_bin = home.join(".local").join("bin");
    let canon_local_bin = fs::canonicalize(&local_bin).unwrap_or_else(|_| local_bin.clone());
    let Some(parent) = program.parent() else {
        return false;
    };
    let parent_matches = parent == local_bin
        || parent == canon_local_bin
        || fs::canonicalize(parent).is_ok_and(|cp| cp == canon_local_bin);
    if !parent_matches {
        return false;
    }
    let Some(base) = program.file_name().and_then(OsStr::to_str) else {
        return false;
    };
    if FORBIDDEN_LOCAL_BIN_NAMES.contains(&base) {
        return false;
    }
    fs::symlink_metadata(program)
        .is_ok_and(|m| m.file_type().is_file() && !m.file_type().is_symlink())
}

#[cfg(test)]
pub(crate) fn build_bwrap_argv<S: AsRef<OsStr>>(
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    home_override: Option<&Path>,
) -> Result<Vec<OsString>, HarnessError> {
    build_bwrap_argv_with_tmp_overlay(
        program,
        args,
        spec,
        home_override,
        bwrap_supports_tmp_overlay(),
    )
}

#[cfg(test)]
fn build_bwrap_argv_with_tmp_overlay<S: AsRef<OsStr>>(
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    home_override: Option<&Path>,
    use_tmp_overlay: bool,
) -> Result<Vec<OsString>, HarnessError> {
    spec.config.validate()?;
    let env_plan = resolve_harness_env_plan(Some(spec.harness), &spec.config);
    let (argv, _staging_mounted) = build_bwrap_argv_inner(
        program,
        args,
        spec,
        home_override,
        &env_plan,
        false,
        None,
        use_tmp_overlay,
    )?;
    Ok(argv)
}

#[allow(clippy::too_many_arguments)]
fn build_bwrap_argv_inner<S: AsRef<OsStr>>(
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    home_override: Option<&Path>,
    env_plan: &HarnessEnvPlan,
    pasta_active: bool,
    pasta_handshake_fds: Option<(i32, i32)>,
    use_tmp_overlay: bool,
) -> Result<(Vec<OsString>, bool), HarnessError> {
    let home = resolve_effective_home(home_override)?;

    let mut bwrap_args: Vec<OsString> = Vec::with_capacity(128);

    // 1. Base read-only root + isolated /dev, /proc, /tmp, PID/IPC/UTS namespaces, and death signal.
    for tok in [
        "--ro-bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--die-with-parent",
        "--new-session",
    ] {
        bwrap_args.push(OsString::from(tok));
    }

    if let Some((info_w_fd, blk_r_fd)) = pasta_handshake_fds {
        // Inverted `NoNewPrivileges`-safe `pasta` handshake: `bwrap` creates its own userns
        // (`0 -> euid`) + netns + ALL `--tmp-overlay` mounts with full userns capabilities,
        // reports `{"child-pid": N}` on `--info-fd`, and blocks on `--block-fd` while parent
        // PID-attaches `pasta` before unblocking `execve(program)`.
        for tok in [
            "--unshare-user",
            "--uid",
            "0",
            "--gid",
            "0",
            "--unshare-net",
            "--info-fd",
        ] {
            bwrap_args.push(OsString::from(tok));
        }
        bwrap_args.push(OsString::from(info_w_fd.to_string()));
        bwrap_args.push(OsString::from("--block-fd"));
        bwrap_args.push(OsString::from(blk_r_fd.to_string()));
        maybe_push_pasta_dns_resolv_bind(&mut bwrap_args);
    } else if pasta_active {
        maybe_push_pasta_dns_resolv_bind(&mut bwrap_args);
    }

    // 2. Mandatory Masks (applied BEFORE any narrow writable binds!).
    let mut mounted_masks: HashSet<PathBuf> = HashSet::new();
    let mut sensitive_paths: HashSet<PathBuf> = HashSet::new();
    let mut allowed_state_roots: Vec<PathBuf> = Vec::new();

    #[cfg(unix)]
    {
        let euid = current_euid();
        let run_user = PathBuf::from(format!("/run/user/{euid}"));
        push_mask_dir(
            &mut bwrap_args,
            &mut mounted_masks,
            &mut sensitive_paths,
            run_user,
        );
    }
    if home_override.is_none() {
        if let Some(xdg_rt) = std::env::var_os("XDG_RUNTIME_DIR") {
            let p = PathBuf::from(xdg_rt);
            if p.is_absolute() && p != Path::new("/") && p != Path::new("/tmp") {
                push_mask_dir(&mut bwrap_args, &mut mounted_masks, &mut sensitive_paths, p);
            }
        }
    }

    let orca_cfg = home.join(".config").join("orca");
    push_mask_dir(
        &mut bwrap_args,
        &mut mounted_masks,
        &mut sensitive_paths,
        orca_cfg,
    );

    let orca_state = home.join(".local").join("state").join("orca");
    let canon_state = fs::canonicalize(&orca_state).unwrap_or_else(|_| orca_state.clone());
    allowed_state_roots.push(canon_state);
    push_mask_dir(
        &mut bwrap_args,
        &mut mounted_masks,
        &mut sensitive_paths,
        orca_state,
    );

    if home_override.is_none() {
        if let Some(xdg_cfg) = std::env::var_os("XDG_CONFIG_HOME") {
            let p = PathBuf::from(xdg_cfg).join("orca");
            if p.is_absolute() {
                push_mask_dir(&mut bwrap_args, &mut mounted_masks, &mut sensitive_paths, p);
            }
        }
        if let Some(xdg_state) = std::env::var_os("XDG_STATE_HOME") {
            let p = PathBuf::from(xdg_state).join("orca");
            if p.is_absolute() {
                let canon_xdg_state = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
                allowed_state_roots.push(canon_xdg_state);
                push_mask_dir(&mut bwrap_args, &mut mounted_masks, &mut sensitive_paths, p);
            }
        }
    }

    for rel_dir in SENSITIVE_HOME_DIRS {
        push_mask_dir(
            &mut bwrap_args,
            &mut mounted_masks,
            &mut sensitive_paths,
            home.join(rel_dir),
        );
    }
    for rel_file in SENSITIVE_HOME_FILES {
        push_mask_file(
            &mut bwrap_args,
            &mut mounted_masks,
            &mut sensitive_paths,
            home.join(rel_file),
        );
    }

    // Cross-harness isolation: mask the OTHER two harnesses' state directories/files.
    if spec.harness != HarnessKind::Agy {
        push_mask_dir(
            &mut bwrap_args,
            &mut mounted_masks,
            &mut sensitive_paths,
            home.join(".gemini"),
        );
    }
    if spec.harness != HarnessKind::Claude {
        push_mask_dir(
            &mut bwrap_args,
            &mut mounted_masks,
            &mut sensitive_paths,
            home.join(".claude"),
        );
        push_mask_file(
            &mut bwrap_args,
            &mut mounted_masks,
            &mut sensitive_paths,
            home.join(".claude.json"),
        );
    }
    if spec.harness != HarnessKind::Codex {
        push_mask_dir(
            &mut bwrap_args,
            &mut mounted_masks,
            &mut sensitive_paths,
            home.join(".codex"),
        );
    }

    // 3. Narrow Writable (or RO-if-under-/tmp) Mounts (applied AFTER masks!).
    let canon_exec_workdir =
        fs::canonicalize(&spec.exec_workdir).unwrap_or_else(|_| spec.exec_workdir.clone());
    let mut effective_chdir = canon_exec_workdir.clone();
    let mut covered_ro_or_rw_roots: Vec<PathBuf> = Vec::new();

    match spec.job_mode {
        JobMode::Plan => {
            if is_path_inside_masked(&canon_exec_workdir, &sensitive_paths) {
                return Err(HarnessError::InvalidInput(format!(
                    "refusing Plan exec_workdir '{}' overlapping masked sensitive directory",
                    canon_exec_workdir.display()
                )));
            }
            // Keep Plan workdir strictly READ-ONLY. If the workdir happens to reside under `/tmp`
            // (e.g. integration tests), re-expose ONLY that directory strictly read-only over the
            // private `/tmp` tmpfs so `--chdir` succeeds while writes still fail with `EROFS`.
            if canon_exec_workdir.starts_with("/tmp") && canon_exec_workdir.is_dir() {
                bwrap_args.push(OsString::from("--ro-bind"));
                bwrap_args.push(canon_exec_workdir.as_os_str().to_os_string());
                bwrap_args.push(canon_exec_workdir.as_os_str().to_os_string());
                covered_ro_or_rw_roots.push(canon_exec_workdir.clone());
            }
            bwrap_args.push(OsString::from("--setenv"));
            bwrap_args.push(OsString::from("CARGO_TARGET_DIR"));
            bwrap_args.push(OsString::from("/tmp/cargo-target"));
            bwrap_args.push(OsString::from("--setenv"));
            bwrap_args.push(OsString::from("TMPDIR"));
            bwrap_args.push(OsString::from("/tmp"));
            bwrap_args.push(OsString::from("--setenv"));
            bwrap_args.push(OsString::from("MISE_CACHE_DIR"));
            bwrap_args.push(OsString::from("/tmp/mise-cache"));
        }
        JobMode::Execute => {
            if let Some(ref wt_path) = spec.worktree_path {
                let canon_wt = validate_worktree_bind_path(
                    wt_path,
                    &sensitive_paths,
                    &allowed_state_roots,
                    &home,
                )?;
                bwrap_args.push(OsString::from("--bind"));
                bwrap_args.push(canon_wt.as_os_str().to_os_string());
                bwrap_args.push(canon_wt.as_os_str().to_os_string());
                covered_ro_or_rw_roots.push(canon_wt.clone());

                if !canon_exec_workdir.starts_with(&canon_wt) {
                    effective_chdir = canon_wt.clone();
                }

                if let Some(ref admin_dir) = spec.worktree_git_admin_dir {
                    let canon_admin = validate_worktree_git_admin_dir(admin_dir)?;
                    let common_dir =
                        canon_admin.parent().and_then(Path::parent).ok_or_else(|| {
                            HarnessError::InvalidInput(format!(
                                "worktree_git_admin_dir '{}' missing git common dir",
                                canon_admin.display()
                            ))
                        })?;
                    if is_path_inside_masked(&canon_admin, &sensitive_paths)
                        || is_path_inside_masked(common_dir, &sensitive_paths)
                    {
                        return Err(HarnessError::InvalidInput(format!(
                            "refusing worktree_git_admin_dir '{}' overlapping masked sensitive directory",
                            canon_admin.display()
                        )));
                    }
                    verify_admin_matches_worktree(&canon_admin, &canon_wt)?;

                    // If the repo lives under `/tmp` (e.g. unit test), expose its git common dir
                    // strictly read-only BEFORE mounting the ephemeral overlay on `worktrees/<name>`
                    // so `git status` can read objects/HEAD while `.git/hooks` & `.git/config`
                    // remain strictly read-only.
                    if common_dir.starts_with("/tmp") {
                        bwrap_args.push(OsString::from("--ro-bind"));
                        bwrap_args.push(common_dir.as_os_str().to_os_string());
                        bwrap_args.push(common_dir.as_os_str().to_os_string());
                    }

                    // CRITICAL: Mount `<repo_common_dir>/worktrees/<name>` as an ephemeral
                    // `--tmp-overlay` (NEVER RW `--bind`!) so `git status`/`index.lock` succeed
                    // in tmpfs while host `<repo>/.git/worktrees/<name>` is NEVER mutated
                    // (blocking `commondir`/`gitdir`/`index`/`config` tampering escapes!).
                    bwrap_args.push(OsString::from("--overlay-src"));
                    bwrap_args.push(canon_admin.as_os_str().to_os_string());
                    bwrap_args.push(OsString::from("--tmp-overlay"));
                    bwrap_args.push(canon_admin.as_os_str().to_os_string());
                }
            } else {
                if is_path_inside_masked(&canon_exec_workdir, &sensitive_paths) {
                    return Err(HarnessError::InvalidInput(format!(
                        "refusing Execute exec_workdir '{}' overlapping masked sensitive directory",
                        canon_exec_workdir.display()
                    )));
                }
                if canon_exec_workdir == Path::new("/") || canon_exec_workdir == home {
                    return Err(HarnessError::InvalidInput(format!(
                        "refusing unsafe Execute exec_workdir '{}'",
                        canon_exec_workdir.display()
                    )));
                }
                bwrap_args.push(OsString::from("--bind"));
                bwrap_args.push(canon_exec_workdir.as_os_str().to_os_string());
                bwrap_args.push(canon_exec_workdir.as_os_str().to_os_string());
                covered_ro_or_rw_roots.push(canon_exec_workdir.clone());
                push_no_worktree_git_ro_binds(
                    &mut bwrap_args,
                    &canon_exec_workdir,
                    &sensitive_paths,
                );
            }

            bwrap_args.push(OsString::from("--setenv"));
            bwrap_args.push(OsString::from("TMPDIR"));
            bwrap_args.push(OsString::from("/tmp"));
            bwrap_args.push(OsString::from("--setenv"));
            bwrap_args.push(OsString::from("MISE_CACHE_DIR"));
            bwrap_args.push(OsString::from("/tmp/mise-cache"));
        }
    }

    // Re-expose ONLY a single harness binary strictly read-only if installed in `~/.local/bin`
    // (after `--tmpfs ~/.local/bin` hides `orcad`, `orca-ctl`, `orca-browser-host`, etc.).
    let exposed_local_bin_prog = is_safe_local_bin_harness(program, &home);
    if exposed_local_bin_prog {
        let canon_prog = fs::canonicalize(program).unwrap_or_else(|_| program.to_path_buf());
        bwrap_args.push(OsString::from("--ro-bind"));
        bwrap_args.push(canon_prog.as_os_str().to_os_string());
        bwrap_args.push(program.as_os_str().to_os_string());
    } else if program.starts_with("/tmp") {
        // If a test fixture binary lives under `/tmp` outside any already-mounted workdir,
        // expose ONLY that file strictly read-only (never if overlapping a sensitive mask).
        let canon_prog = fs::canonicalize(program).unwrap_or_else(|_| program.to_path_buf());
        let already_covered = covered_ro_or_rw_roots
            .iter()
            .any(|root| canon_prog.starts_with(root));
        if !already_covered
            && canon_prog.is_file()
            && !is_path_inside_masked(&canon_prog, &sensitive_paths)
        {
            bwrap_args.push(OsString::from("--ro-bind"));
            bwrap_args.push(canon_prog.as_os_str().to_os_string());
            bwrap_args.push(canon_prog.as_os_str().to_os_string());
        }
    }

    // 4. Active harness state ONLY (if existing on host, non-symlink, non-overlapping masks).
    // Toolchains (~/.cargo, ~/.rustup, ~/.local/share/mise, ~/.config/mise) remain READ-ONLY.
    // Host session stores (`~/.claude/projects`, `~/.claude/sessions`, `~/.codex/sessions`,
    // `~/.gemini/antigravity-cli/brain`, `~/.gemini/antigravity-cli/conversations`), prompt
    // histories, and cross-session state directories/files are NEVER mounted read-write directly:
    // every job receives private per-job session staging (or `--tmpfs` quarantine when unstaged)
    // plus `--tmpfs` / empty-file masks in BOTH `--tmp-overlay` and `bwrap < 0.9` fallback modes.
    let mut staging_mounted = false;

    match spec.harness {
        HarnessKind::Agy => {
            let gemini_dir = home.join(".gemini");
            let gemini_mounted = if use_tmp_overlay {
                push_active_harness_tmp_overlay_dir(&mut bwrap_args, &gemini_dir, &sensitive_paths)?
            } else if push_active_harness_bind_dir(&mut bwrap_args, &gemini_dir, &sensitive_paths)?
            {
                push_agy_ro_config_binds(&mut bwrap_args, &gemini_dir, &sensitive_paths)?;
                true
            } else {
                false
            };
            if gemini_mounted {
                let cfg_dir = gemini_dir.join("config");
                if let Ok(m) = fs::symlink_metadata(&cfg_dir) {
                    if m.file_type().is_symlink() {
                        return Err(symlinked_harness_path_err(&cfg_dir));
                    }
                }
                let agy_dir = gemini_dir.join("antigravity-cli");
                let (agy_dir_safe, agy_dir_exists) = match fs::symlink_metadata(&agy_dir) {
                    Ok(m) if m.file_type().is_symlink() => {
                        return Err(symlinked_harness_path_err(&agy_dir));
                    }
                    Ok(m) if m.is_dir() => (true, true),
                    Err(e) if e.kind() == io::ErrorKind::NotFound && use_tmp_overlay => {
                        (true, false)
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => (false, false),
                    Err(e) => return Err(HarnessError::Io(e)),
                    Ok(_) => (false, false),
                };
                if agy_dir_safe && !is_path_inside_masked(&agy_dir, &sensitive_paths) {
                    if agy_dir_exists {
                        for rel in AGY_QUARANTINE_SUBDIRS {
                            push_quarantine_tmpfs_dir_if_real(
                                &mut bwrap_args,
                                &agy_dir.join(rel),
                                &sensitive_paths,
                            )?;
                        }
                        push_history_file_quarantine_mount(
                            &mut bwrap_args,
                            &agy_dir.join("history.jsonl"),
                            spec.empty_history_file.as_deref(),
                            &sensitive_paths,
                        )?;
                        let valid_masks_dir = spec.agy_ephemeral_masks_dir.as_deref().filter(|dir| {
                            let ok = dir.is_absolute()
                                && !dir.components().any(|c| matches!(c, Component::ParentDir))
                                && fs::symlink_metadata(dir)
                                    .is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir());
                            if !ok {
                                warn!(
                                    masks_dir = %dir.display(),
                                    "invalid agy_ephemeral_masks_dir; falling back to --ro-bind /dev/null"
                                );
                            }
                            ok
                        });
                        for rel_file in AGY_EPHEMERAL_MASK_FILES {
                            let mask_file = valid_masks_dir.map(|dir| dir.join(rel_file));
                            push_history_file_quarantine_mount(
                                &mut bwrap_args,
                                &agy_dir.join(rel_file),
                                mask_file.as_deref(),
                                &sensitive_paths,
                            )?;
                        }
                    }
                    let brain_mounted = push_session_quarantine_mount(
                        &mut bwrap_args,
                        &agy_dir.join("brain"),
                        spec.session_staging_dir.as_deref(),
                        use_tmp_overlay,
                        &sensitive_paths,
                    )?;
                    let convs_mounted = push_session_quarantine_mount(
                        &mut bwrap_args,
                        &agy_dir.join("conversations"),
                        spec.agy_conversations_staging_dir.as_deref(),
                        use_tmp_overlay,
                        &sensitive_paths,
                    )?;
                    staging_mounted = brain_mounted || convs_mounted;
                }
            }
        }
        HarnessKind::Claude => {
            let claude_dir = home.join(".claude");
            let claude_mounted = if use_tmp_overlay {
                push_active_harness_tmp_overlay_dir(&mut bwrap_args, &claude_dir, &sensitive_paths)?
            } else if push_active_harness_bind_dir(&mut bwrap_args, &claude_dir, &sensitive_paths)?
            {
                push_claude_ro_config_binds(&mut bwrap_args, &claude_dir, &sensitive_paths);
                true
            } else {
                false
            };
            if claude_mounted {
                // Hide all live Claude session `.key`/`.json` files from BOTH reads and writes.
                push_quarantine_tmpfs_dir_or_ephemeral(
                    &mut bwrap_args,
                    &claude_dir.join("sessions"),
                    use_tmp_overlay,
                    &sensitive_paths,
                )?;
                // Hide cross-session Claude state/daemon/session-env directories.
                for rel in CLAUDE_QUARANTINE_SUBDIRS {
                    push_quarantine_tmpfs_dir_if_real(
                        &mut bwrap_args,
                        &claude_dir.join(rel),
                        &sensitive_paths,
                    )?;
                }
                // Quarantine host prompt history (`~/.claude/history.jsonl`) and daemon log.
                push_history_file_quarantine_mount(
                    &mut bwrap_args,
                    &claude_dir.join("history.jsonl"),
                    spec.empty_history_file.as_deref(),
                    &sensitive_paths,
                )?;
                push_history_file_quarantine_mount(
                    &mut bwrap_args,
                    &claude_dir.join("daemon.log"),
                    None,
                    &sensitive_paths,
                )?;
                // Quarantine `~/.claude/projects` via per-job staging (or `--tmpfs`).
                staging_mounted = push_session_quarantine_mount(
                    &mut bwrap_args,
                    &claude_dir.join("projects"),
                    spec.session_staging_dir.as_deref(),
                    use_tmp_overlay,
                    &sensitive_paths,
                )?;
            }
            // NEVER bind ~/.claude.json read-write (prevents mcpServers command persistence).
            push_ro_file_bind_if_regular(
                &mut bwrap_args,
                &home.join(".claude.json"),
                &sensitive_paths,
            );
        }
        HarnessKind::Codex => {
            let codex_dir = home.join(".codex");
            let codex_mounted = if use_tmp_overlay {
                push_active_harness_tmp_overlay_dir(&mut bwrap_args, &codex_dir, &sensitive_paths)?
            } else if push_active_harness_bind_dir(&mut bwrap_args, &codex_dir, &sensitive_paths)? {
                push_codex_ro_config_binds(&mut bwrap_args, &codex_dir, &sensitive_paths);
                true
            } else {
                false
            };
            if codex_mounted {
                for rel in CODEX_QUARANTINE_SUBDIRS {
                    push_quarantine_tmpfs_dir_if_real(
                        &mut bwrap_args,
                        &codex_dir.join(rel),
                        &sensitive_paths,
                    )?;
                }
                push_codex_quarantined_sqlite_mounts(
                    &mut bwrap_args,
                    &codex_dir,
                    &sensitive_paths,
                )?;
                push_history_file_quarantine_mount(
                    &mut bwrap_args,
                    &codex_dir.join("history.jsonl"),
                    spec.empty_history_file.as_deref(),
                    &sensitive_paths,
                )?;
                staging_mounted = push_session_quarantine_mount(
                    &mut bwrap_args,
                    &codex_dir.join("sessions"),
                    spec.session_staging_dir.as_deref(),
                    use_tmp_overlay,
                    &sensitive_paths,
                )?;
            }
        }
    }

    // 5. Belt-and-suspenders `--unsetenv` for every scrubbed key (NEVER passing secret values
    //    on argv!).
    for key in &env_plan.remove_keys {
        bwrap_args.push(OsString::from("--unsetenv"));
        bwrap_args.push(key.clone());
    }

    // 6. Chdir + separator + target program & argv (zero `sh -c`).
    bwrap_args.push(OsString::from("--chdir"));
    bwrap_args.push(effective_chdir.as_os_str().to_os_string());
    bwrap_args.push(OsString::from("--"));
    bwrap_args.push(program.as_os_str().to_os_string());
    for arg in args {
        bwrap_args.push(arg.as_ref().to_os_string());
    }

    Ok((bwrap_args, staging_mounted))
}

#[cfg(test)]
fn build_bwrap_command<S: AsRef<OsStr>>(
    bwrap_bin: &Path,
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    home_override: Option<&Path>,
    pasta_active: bool,
) -> Result<tokio::process::Command, HarnessError> {
    let (cmd, _staging_mounted) = build_bwrap_command_with_overlay(
        bwrap_bin,
        program,
        args,
        spec,
        home_override,
        pasta_active,
        None,
        bwrap_supports_tmp_overlay(),
    )?;
    Ok(cmd)
}

#[allow(clippy::too_many_arguments)]
fn build_bwrap_command_with_overlay<S: AsRef<OsStr>>(
    bwrap_bin: &Path,
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    home_override: Option<&Path>,
    pasta_active: bool,
    pasta_handshake_fds: Option<(i32, i32)>,
    use_tmp_overlay: bool,
) -> Result<(tokio::process::Command, bool), HarnessError> {
    spec.config.validate()?;
    let env_plan = resolve_harness_env_plan(Some(spec.harness), &spec.config);
    let (bwrap_args, staging_mounted) = build_bwrap_argv_inner(
        program,
        args,
        spec,
        home_override,
        &env_plan,
        pasta_active,
        pasta_handshake_fds,
        use_tmp_overlay,
    )?;
    let mut cmd = tokio::process::Command::new(bwrap_bin);
    cmd.args(bwrap_args).current_dir(&spec.exec_workdir);
    apply_harness_env_plan(&mut cmd, &env_plan);
    Ok((cmd, staging_mounted))
}

#[cfg(test)]
pub(crate) use crate::proc::ENV_TEST_LOCK;

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;
    use std::process::Stdio;

    use crate::harness::terminate_process_group;

    struct EnvVarGuard {
        saved: Vec<(String, Option<OsString>)>,
    }

    impl EnvVarGuard {
        fn set(pairs: &[(&str, &str)]) -> Self {
            let mut saved = Vec::with_capacity(pairs.len());
            for (k, v) in pairs {
                saved.push(((*k).to_string(), std::env::var_os(k)));
                std::env::set_var(k, v);
            }
            Self { saved }
        }
    }

    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            for (k, prev) in self.saved.drain(..).rev() {
                match prev {
                    Some(val) => std::env::set_var(&k, val),
                    None => std::env::remove_var(&k),
                }
            }
        }
    }

    fn require_bwrap_tests_strict() -> bool {
        std::env::var_os("ORCA_REQUIRE_BWRAP_TESTS")
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    }

    fn host_bwrap_or_skip() -> Option<PathBuf> {
        let strict = require_bwrap_tests_strict();
        match resolve_bwrap_bin(None) {
            Some(bin) if probe_bwrap_binary(&bin) => Some(bin),
            None if strict => {
                panic!("bwrap must be installed on host (ORCA_REQUIRE_BWRAP_TESTS is enabled)")
            }
            Some(_) if strict => panic!(
                "bwrap namespace probe failed — run host bwrap penetration tests outside restricted seccomp (ORCA_REQUIRE_BWRAP_TESTS is enabled)"
            ),
            _ => {
                eprintln!(
                    "skipping bwrap test: bubblewrap unavailable or unprivileged user namespaces disabled (set ORCA_REQUIRE_BWRAP_TESTS=1 to fail instead)"
                );
                None
            }
        }
    }

    fn host_pasta_or_skip() -> Option<PathBuf> {
        let strict = require_bwrap_tests_strict();
        match resolve_pasta_bin(None) {
            Some(bin) if probe_pasta_binary(&bin) => Some(bin),
            None if strict => panic!(
                "pasta must be installed on host to run host loopback isolation penetration test (ORCA_REQUIRE_BWRAP_TESTS is enabled)"
            ),
            Some(_) if strict => panic!(
                "pasta unprivileged probe failed — run host penetration tests outside restricted seccomp (ORCA_REQUIRE_BWRAP_TESTS is enabled)"
            ),
            _ => {
                eprintln!(
                    "skipping bwrap pasta test: pasta unavailable or unprivileged user/net namespaces disabled (set ORCA_REQUIRE_BWRAP_TESTS=1 to fail instead)"
                );
                None
            }
        }
    }

    #[test]
    fn worker_sandbox_mode_serde_and_from_str() {
        assert_eq!(WorkerSandboxMode::default(), WorkerSandboxMode::Auto);
        assert_eq!(
            serde_json::to_string(&WorkerSandboxMode::Auto).unwrap(),
            "\"auto\""
        );
        assert_eq!(
            serde_json::to_string(&WorkerSandboxMode::Bwrap).unwrap(),
            "\"bwrap\""
        );
        assert_eq!(
            serde_json::to_string(&WorkerSandboxMode::Off).unwrap(),
            "\"off\""
        );
        assert_eq!(
            "bwrap".parse::<WorkerSandboxMode>().unwrap(),
            WorkerSandboxMode::Bwrap
        );
        assert_eq!(
            "off".parse::<WorkerSandboxMode>().unwrap(),
            WorkerSandboxMode::Off
        );
        assert!("bogus".parse::<WorkerSandboxMode>().is_err());
    }

    /// Test 1 (Env Scrub — N3 hardened): Spawn `/usr/bin/env` under real `bwrap` strictly INSIDE
    /// `EnvVarGuard` while all provider API keys (`GEMINI_API_KEY`, `GOOGLE_API_KEY`,
    /// `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`), `ORCA_*`,
    /// and a custom `extra_scrub_env_vars` key are live in the parent process environment ->
    /// assert NONE appear in child stdout.
    #[tokio::test]
    async fn bwrap_env_scrub_strips_api_keys_and_orca_vars() {
        let Some(bwrap) = host_bwrap_or_skip() else {
            return;
        };
        let tmp = std::env::temp_dir().join(format!("orca-sandbox-env-{}", uuid::Uuid::new_v4()));
        let fake_home = tmp.join("home");
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&workdir).unwrap();

        let (child, argv) = {
            let _env_lock = ENV_TEST_LOCK.lock().unwrap();
            let _guard = EnvVarGuard::set(&[
                ("GEMINI_API_KEY", "test-secret-gemini-key"),
                ("GOOGLE_API_KEY", "test-secret-google-key"),
                ("ANTHROPIC_API_KEY", "test-secret-anthropic-key"),
                ("OPENAI_API_KEY", "test-secret-openai-key"),
                ("OPENROUTER_API_KEY", "test-secret-openrouter-key"),
                ("OLLAMA_API_KEY", "test-secret-ollama-key"),
                ("CUSTOM_BRAIN_API_KEY", "test-secret-custom-brain-key"),
                ("ORCA_TEST_SECRET", "1"),
                ("ORCA_INTERNAL_TOKEN", "should-never-leak"),
            ]);
            let spec = SandboxSpec {
                mode: WorkerSandboxMode::Bwrap,
                harness: HarnessKind::Agy,
                job_mode: JobMode::Plan,
                exec_workdir: workdir.clone(),
                worktree_path: None,
                worktree_git_admin_dir: None,
                bwrap_bin: Some(bwrap),
                pasta_bin: None,
                config: SandboxConfig {
                    extra_scrub_env_vars: vec!["CUSTOM_BRAIN_API_KEY".to_string()],
                    ..SandboxConfig::default()
                },
                session_staging_dir: None,
                empty_history_file: None,
                agy_conversations_staging_dir: None,
                agy_ephemeral_masks_dir: None,
            };
            let argv = build_bwrap_argv(
                Path::new("/usr/bin/env"),
                &[] as &[&str],
                &spec,
                Some(&fake_home),
            )
            .unwrap();
            let mut cmd = build_sandboxed_command_with_home(
                Path::new("/usr/bin/env"),
                &[] as &[&str],
                &spec,
                Some(&fake_home),
            )
            .unwrap();
            cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
            // N3: `spawn()` MUST execute while `EnvVarGuard` is still active so the parent
            // process actually holds the secret env vars during `fork`/`execve`!
            let child = cmd.spawn().unwrap();
            (child, argv)
        };

        // Verify belt-and-suspenders `--unsetenv` flags were emitted in bwrap argv.
        let argv_strs: Vec<String> = argv
            .iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
        for key in [
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "ANTHROPIC_API_KEY",
            "OPENAI_API_KEY",
            "OPENROUTER_API_KEY",
            "OLLAMA_API_KEY",
            "CUSTOM_BRAIN_API_KEY",
            "ORCA_TEST_SECRET",
            "ORCA_INTERNAL_TOKEN",
        ] {
            assert!(
                argv_strs.windows(2).any(|w| w == ["--unsetenv", key]),
                "missing bwrap --unsetenv for {key}"
            );
        }

        let out = child.wait_with_output().await.unwrap();
        assert!(
            out.status.success(),
            "env under bwrap failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        for (key, val) in [
            ("GEMINI_API_KEY", "test-secret-gemini-key"),
            ("GOOGLE_API_KEY", "test-secret-google-key"),
            ("ANTHROPIC_API_KEY", "test-secret-anthropic-key"),
            ("OPENAI_API_KEY", "test-secret-openai-key"),
            ("OPENROUTER_API_KEY", "test-secret-openrouter-key"),
            ("OLLAMA_API_KEY", "test-secret-ollama-key"),
            ("CUSTOM_BRAIN_API_KEY", "test-secret-custom-brain-key"),
            ("ORCA_TEST_SECRET", "1"),
            ("ORCA_INTERNAL_TOKEN", "should-never-leak"),
        ] {
            assert!(!stdout.contains(&format!("{key}=")), "leaked {key}");
            if val.len() > 4 {
                assert!(!stdout.contains(val), "leaked secret value for {key}");
            }
        }
        assert!(stdout.contains("CARGO_TARGET_DIR=/tmp/cargo-target"));
        assert!(stdout.contains("TMPDIR=/tmp"));
        assert!(stdout.contains("MISE_CACHE_DIR=/tmp/mise-cache"));

        let _ = fs::remove_dir_all(&tmp);
    }

    /// Test 2 (Masking & RO Protection): Real `bwrap` penetration proof verifying `~/.config/orca`,
    /// `/run/user/<uid>/orca.sock`, `/tmp` secrets, and RO `Plan`/repo dirs are blocked while
    /// the assigned `Execute` worktree is readable and writable.
    #[tokio::test]
    async fn bwrap_masks_orca_secrets_runtime_dir_and_enforces_ro_plan_vs_rw_worktree() {
        let Some(bwrap) = host_bwrap_or_skip() else {
            return;
        };
        let root = std::env::temp_dir().join(format!("orca-sandbox-test-{}", uuid::Uuid::new_v4()));
        let dummy_secret = root.join("dummy_secret.txt");
        let repo_dir = root.join("repo");
        let worktree_dir = root.join("worktree");
        fs::create_dir_all(&repo_dir).unwrap();
        fs::create_dir_all(&worktree_dir).unwrap();
        fs::write(&dummy_secret, "top-secret-dummy-value\n").unwrap();
        fs::write(repo_dir.join("README.md"), "readonly repo content\n").unwrap();
        fs::write(worktree_dir.join("main.rs"), "fn main() {}\n").unwrap();

        let home = PathBuf::from(std::env::var_os("HOME").expect("HOME must be set"));
        let orca_cfg_dir = home.join(".config").join("orca");
        let orca_env_file = orca_cfg_dir.join("env");
        let runtime_sock = PathBuf::from(format!("/run/user/{}/orca.sock", current_euid()));

        // --- Plan mode: repo_dir is strictly READ-ONLY, secrets/sockets are invisible ---
        let plan_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Agy,
            job_mode: JobMode::Plan,
            exec_workdir: repo_dir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(bwrap.clone()),
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };

        // 1) Cannot read ~/.config/orca/env (ENOENT) and ~/.config/orca appears empty if present.
        let env_cat =
            build_sandboxed_command(Path::new("/usr/bin/cat"), &[&orca_env_file], &plan_spec)
                .unwrap()
                .output()
                .await
                .unwrap();
        assert!(
            !env_cat.status.success(),
            "sandbox child MUST NOT read ~/.config/orca/env"
        );
        if fs::symlink_metadata(&orca_cfg_dir).is_ok() {
            let ls_cfg = build_sandboxed_command(
                Path::new("/usr/bin/ls"),
                &[OsStr::new("-A"), orca_cfg_dir.as_os_str()],
                &plan_spec,
            )
            .unwrap()
            .output()
            .await
            .unwrap();
            assert!(ls_cfg.status.success());
            assert!(
                ls_cfg.stdout.is_empty(),
                "~/.config/orca must be empty tmpfs inside bwrap, got: {}",
                String::from_utf8_lossy(&ls_cfg.stdout)
            );
        }

        // 2) Cannot see /run/user/<uid>/orca.sock (or anything in /run/user/<uid>).
        let sock_probe = build_sandboxed_command(
            Path::new("/usr/bin/test"),
            &[OsStr::new("-e"), runtime_sock.as_os_str()],
            &plan_spec,
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            !sock_probe.status.success(),
            "sandbox child MUST NOT see /run/user/<uid>/orca.sock"
        );

        // 3) If ~/API_KEYS exists, it is masked to /dev/null (0 bytes readable).
        let api_keys = home.join("API_KEYS");
        if fs::symlink_metadata(&api_keys).is_ok_and(|m| m.is_file()) {
            let ak_cat =
                build_sandboxed_command(Path::new("/usr/bin/cat"), &[&api_keys], &plan_spec)
                    .unwrap()
                    .output()
                    .await
                    .unwrap();
            assert!(
                ak_cat.stdout.is_empty(),
                "~/API_KEYS must be masked to /dev/null (0 bytes)"
            );
        }

        // 4) Temp dummy secret outside workdir is invisible (hidden by private --tmpfs /tmp).
        let secret_cat =
            build_sandboxed_command(Path::new("/usr/bin/cat"), &[&dummy_secret], &plan_spec)
                .unwrap()
                .output()
                .await
                .unwrap();
        assert!(
            !secret_cat.status.success(),
            "temp dummy secret outside workdir must not be readable"
        );

        // 5) Plan workdir IS readable, but writing fails with EROFS (Read-only file system).
        let readme_cat = build_sandboxed_command(
            Path::new("/usr/bin/cat"),
            &[repo_dir.join("README.md")],
            &plan_spec,
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(readme_cat.status.success());
        assert_eq!(
            String::from_utf8_lossy(&readme_cat.stdout),
            "readonly repo content\n"
        );

        let ro_touch = build_sandboxed_command(
            Path::new("/usr/bin/touch"),
            &[repo_dir.join("pwn_plan.txt")],
            &plan_spec,
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            !ro_touch.status.success(),
            "Plan workdir MUST reject writes"
        );
        let ro_err = String::from_utf8_lossy(&ro_touch.stderr);
        assert!(
            ro_err.contains("Read-only file system"),
            "expected EROFS on Plan write, got stderr: {ro_err}"
        );
        assert!(!repo_dir.join("pwn_plan.txt").exists());

        // --- Execute mode with assigned worktree: worktree is RW, repo_dir stays unwritable ---
        let exec_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Agy,
            job_mode: JobMode::Execute,
            exec_workdir: worktree_dir.clone(),
            worktree_path: Some(worktree_dir.clone()),
            worktree_git_admin_dir: None,
            bwrap_bin: Some(bwrap),
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };

        let wt_read = build_sandboxed_command(
            Path::new("/usr/bin/cat"),
            &[worktree_dir.join("main.rs")],
            &exec_spec,
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(wt_read.status.success());
        assert_eq!(String::from_utf8_lossy(&wt_read.stdout), "fn main() {}\n");

        let wt_touch = build_sandboxed_command(
            Path::new("/usr/bin/touch"),
            &[worktree_dir.join("created_in_sandbox.txt")],
            &exec_spec,
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            wt_touch.status.success(),
            "Execute worktree MUST be writable: {}",
            String::from_utf8_lossy(&wt_touch.stderr)
        );
        assert!(worktree_dir.join("created_in_sandbox.txt").is_file());

        let repo_touch_exec = build_sandboxed_command(
            Path::new("/usr/bin/touch"),
            &[repo_dir.join("pwn_exec.txt")],
            &exec_spec,
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            !repo_touch_exec.status.success(),
            "Execute worktree sandbox MUST NOT write to repo_dir"
        );
        assert!(!repo_dir.join("pwn_exec.txt").exists());

        let _ = fs::remove_dir_all(&root);
    }

    /// Test 3 (Worktree-over-tmpfs + ephemeral `--tmp-overlay` git admin dir):
    /// Verifies `--tmpfs <state_parent>` followed by `--bind <state_parent>/worktrees/job1`
    /// makes `job1` writable while `<state_parent>/ledger.db` and sibling `worktrees/job2`
    /// are completely invisible, AND proves `git status` works inside `bwrap` while attempts to
    /// overwrite `<admin_dir>/commondir` or create `<admin_dir>/config` NEVER mutate host
    /// `<repo>/.git/worktrees/<name>`!
    #[tokio::test]
    async fn bwrap_worktree_over_tmpfs_hides_ledger_siblings_and_isolates_git_admin_overlay() {
        let Some(bwrap) = host_bwrap_or_skip() else {
            return;
        };
        let fake_home =
            std::env::temp_dir().join(format!("orca-sandbox-wt-{}", uuid::Uuid::new_v4()));
        let state_parent = fake_home.join(".local").join("state").join("orca");
        let worktrees_root = state_parent.join("worktrees");
        let job1 = worktrees_root.join("job1");
        let job2 = worktrees_root.join("job2");
        let repo = fake_home.join("Work").join("demo-repo");

        fs::create_dir_all(&worktrees_root).unwrap();
        fs::create_dir_all(&job2).unwrap();
        fs::create_dir_all(&repo).unwrap();
        fs::write(state_parent.join("ledger.db"), "sqlite-secret-ledger\n").unwrap();
        fs::write(job2.join("sibling.txt"), "sibling-job-secret\n").unwrap();

        let run_git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .arg("-C")
                .arg(&repo)
                .args(args)
                .env("GIT_AUTHOR_NAME", "Orca Sandbox Test")
                .env("GIT_AUTHOR_EMAIL", "orca@test.local")
                .env("GIT_COMMITTER_NAME", "Orca Sandbox Test")
                .env("GIT_COMMITTER_EMAIL", "orca@test.local")
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };
        run_git(&["init", "-b", "main"]);
        fs::write(repo.join("app.rs"), "fn app() {}\n").unwrap();
        run_git(&["add", "-A"]);
        run_git(&["commit", "-m", "init"]);
        run_git(&[
            "worktree",
            "add",
            "-b",
            "orca/job-job1",
            &job1.to_string_lossy(),
            "HEAD",
        ]);

        let admin_dir = fs::canonicalize(repo.join(".git").join("worktrees").join("job1")).unwrap();
        let orig_commondir = fs::read_to_string(admin_dir.join("commondir")).unwrap();
        assert_eq!(
            validate_worktree_git_admin_dir(&admin_dir).unwrap(),
            admin_dir
        );

        // Security validator MUST reject whole `.git`, `.git/worktrees`, `.git/hooks`, AND any
        // fake dir that only contains a `config` file without both `HEAD` and `objects/`!
        assert!(validate_worktree_git_admin_dir(&repo.join(".git")).is_err());
        assert!(validate_worktree_git_admin_dir(&repo.join(".git").join("worktrees")).is_err());
        assert!(validate_worktree_git_admin_dir(&repo.join(".git").join("hooks")).is_err());
        let fake_ssh_wt = fake_home.join(".ssh").join("worktrees").join("fake");
        fs::create_dir_all(&fake_ssh_wt).unwrap();
        fs::write(fake_home.join(".ssh").join("config"), "Host *\n").unwrap();
        fs::write(fake_ssh_wt.join("gitdir"), "/tmp/fake/.git\n").unwrap();
        fs::write(fake_ssh_wt.join("commondir"), "../..\n").unwrap();
        assert!(validate_worktree_git_admin_dir(&fake_ssh_wt).is_err());

        // Cross-check: mismatched `worktree_git_admin_dir` (valid admin dir for job1 paired with
        // a different worktree dir `job2`) MUST be rejected!
        let mismatch_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Codex,
            job_mode: JobMode::Execute,
            exec_workdir: job2.clone(),
            worktree_path: Some(job2.clone()),
            worktree_git_admin_dir: Some(admin_dir.clone()),
            bwrap_bin: Some(bwrap.clone()),
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        assert!(
            build_bwrap_argv(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &mismatch_spec,
                Some(&fake_home),
            )
            .is_err(),
            "mismatched worktree_git_admin_dir vs worktree_path MUST be rejected"
        );

        let spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Codex,
            job_mode: JobMode::Execute,
            exec_workdir: job1.clone(),
            worktree_path: Some(job1.clone()),
            worktree_git_admin_dir: Some(admin_dir.clone()),
            bwrap_bin: Some(bwrap),
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };

        // 1) job1 is writable and readable.
        let touch_job1 = build_sandboxed_command_with_home(
            Path::new("/usr/bin/touch"),
            &[job1.join("edited.txt")],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            touch_job1.status.success(),
            "job1 worktree must be writable: {}",
            String::from_utf8_lossy(&touch_job1.stderr)
        );
        assert!(job1.join("edited.txt").is_file());

        // 2) ledger.db inside state_parent is completely invisible (ENOENT).
        let cat_ledger = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cat"),
            &[state_parent.join("ledger.db")],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(!cat_ledger.status.success());

        // 3) Sibling worktree job2 is completely invisible (ENOENT), and ls worktrees sees ONLY job1.
        let cat_sibling = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cat"),
            &[job2.join("sibling.txt")],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(!cat_sibling.status.success());

        let ls_wts = build_sandboxed_command_with_home(
            Path::new("/usr/bin/ls"),
            &[OsStr::new("-A"), worktrees_root.as_os_str()],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(ls_wts.status.success());
        assert_eq!(String::from_utf8_lossy(&ls_wts.stdout).trim(), "job1");

        // 4) `git status --porcelain` inside the worktree SUCCEEDS using the ephemeral overlay,
        //    while `.git/hooks` remains strictly READ-ONLY (EROFS)!
        let git_status = build_sandboxed_command_with_home(
            Path::new("/usr/bin/git"),
            &["status", "--porcelain"],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            git_status.status.success(),
            "git status inside sandboxed worktree failed: {}",
            String::from_utf8_lossy(&git_status.stderr)
        );
        assert!(String::from_utf8_lossy(&git_status.stdout).contains("edited.txt"));

        // 5) CRITICAL #1 REGRESSION: Attempting to overwrite `<admin_dir>/commondir` or create
        //    `<admin_dir>/config` inside `bwrap` NEVER mutates the host `<admin_dir>`!
        let evil_src = job1.join("evil_commondir.txt");
        fs::write(&evil_src, "/tmp/attacker-fake-common\n").unwrap();
        let cp_commondir = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cp"),
            &[
                evil_src.as_os_str(),
                admin_dir.join("commondir").as_os_str(),
            ],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(cp_commondir.status.success());

        let touch_admin_cfg = build_sandboxed_command_with_home(
            Path::new("/usr/bin/touch"),
            &[admin_dir.join("config")],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(touch_admin_cfg.status.success());

        // Host `<admin_dir>` MUST remain 100% untouched after `bwrap` exits!
        assert_eq!(
            fs::read_to_string(admin_dir.join("commondir")).unwrap(),
            orig_commondir,
            "sandboxed worker MUST NOT mutate host worktree commondir"
        );
        assert!(
            !admin_dir.join("config").exists(),
            "sandboxed worker MUST NOT create config inside host worktree admin dir"
        );

        let hooks_touch = build_sandboxed_command_with_home(
            Path::new("/usr/bin/touch"),
            &[repo.join(".git").join("hooks").join("evil-hook")],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(!hooks_touch.status.success());
        assert!(
            String::from_utf8_lossy(&hooks_touch.stderr).contains("Read-only file system"),
            "expected EROFS writing .git/hooks, got: {}",
            String::from_utf8_lossy(&hooks_touch.stderr)
        );
        assert!(!repo.join(".git").join("hooks").join("evil-hook").exists());

        let _ = fs::remove_dir_all(&fake_home);
    }

    /// Test 4 (N3 hardened): `WorkerSandboxMode::Bwrap` fails closed on missing bwrap binary;
    /// `WorkerSandboxMode::Off` still strips `GEMINI_API_KEY`, `GOOGLE_API_KEY`, and `ORCA_*`
    /// when `spawn()` runs strictly inside `EnvVarGuard`.
    #[tokio::test]
    async fn bwrap_mode_fails_closed_when_missing_and_off_still_scrubs_env() {
        let tmp = std::env::temp_dir().join(format!("orca-sandbox-fail-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();

        let fail_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Claude,
            job_mode: JobMode::Plan,
            exec_workdir: tmp.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(PathBuf::from("/nonexistent/orca-missing-bwrap-binary")),
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        let err = build_sandboxed_command(Path::new("/usr/bin/env"), &[] as &[&str], &fail_spec)
            .unwrap_err();
        assert!(
            matches!(err, HarnessError::Unavailable(_)),
            "expected HarnessError::Unavailable, got: {err:?}"
        );

        let fake_home = tmp.join("home");
        fs::create_dir_all(&fake_home).unwrap();
        let off_child = {
            let _env_lock = ENV_TEST_LOCK.lock().unwrap();
            let _guard = EnvVarGuard::set(&[
                ("GEMINI_API_KEY", "secret-in-off-mode"),
                ("GOOGLE_API_KEY", "google-secret-in-off-mode"),
                ("ORCA_OFF_TEST_SECRET", "must-be-scrubbed"),
            ]);
            let off_spec = SandboxSpec {
                mode: WorkerSandboxMode::Off,
                harness: HarnessKind::Agy,
                job_mode: JobMode::Plan,
                exec_workdir: tmp.clone(),
                worktree_path: None,
                worktree_git_admin_dir: None,
                bwrap_bin: None,
                pasta_bin: None,
                config: SandboxConfig::default(),
                session_staging_dir: None,
                empty_history_file: None,
                agy_conversations_staging_dir: None,
                agy_ephemeral_masks_dir: None,
            };
            let mut off_cmd = build_sandboxed_command_with_home(
                Path::new("/usr/bin/env"),
                &[] as &[&str],
                &off_spec,
                Some(&fake_home),
            )
            .unwrap();
            off_cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
            // N3: `spawn()` MUST execute while `EnvVarGuard` still holds the secret env vars!
            off_cmd.spawn().unwrap()
        };

        let out = off_child.wait_with_output().await.unwrap();
        assert!(out.status.success());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(!stdout.contains("GEMINI_API_KEY="));
        assert!(!stdout.contains("GOOGLE_API_KEY="));
        assert!(!stdout.contains("ORCA_OFF_TEST_SECRET="));
        assert!(!stdout.contains("secret-in-off-mode"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn rejects_ancestor_mount_shadowing_symlink_harness_binds_and_empty_home() {
        let fake_home =
            std::env::temp_dir().join(format!("orca-sandbox-sec-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(fake_home.join(".config").join("orca")).unwrap();
        fs::create_dir_all(fake_home.join(".local").join("state").join("orca")).unwrap();
        fs::create_dir_all(fake_home.join(".local").join("bin")).unwrap();
        fs::create_dir_all(fake_home.join(".local").join("share").join("keyrings")).unwrap();
        fs::create_dir_all(fake_home.join(".config").join("gh")).unwrap();
        fs::create_dir_all(fake_home.join(".config").join("gcloud")).unwrap();
        fs::write(fake_home.join(".git-credentials"), "secret\n").unwrap();
        fs::create_dir_all(fake_home.join(".cargo")).unwrap();
        fs::write(
            fake_home.join(".cargo").join("credentials.toml"),
            "secret\n",
        )
        .unwrap();
        fs::write(fake_home.join(".npmrc"), "//registry/:_authToken=secret\n").unwrap();
        fs::create_dir_all(fake_home.join("Work").join("proj")).unwrap();

        // HIGH #2: Ancestor directories of masked dirs MUST be rejected in BOTH Plan and Execute!
        for ancestor in [
            fake_home.join(".config"),
            fake_home.join(".local"),
            fake_home.join(".local").join("state"),
            fake_home.clone(),
        ] {
            for job_mode in [JobMode::Plan, JobMode::Execute] {
                let spec = SandboxSpec {
                    mode: WorkerSandboxMode::Bwrap,
                    harness: HarnessKind::Agy,
                    job_mode,
                    exec_workdir: ancestor.clone(),
                    worktree_path: None,
                    worktree_git_admin_dir: None,
                    bwrap_bin: None,
                    pasta_bin: None,
                    config: SandboxConfig::default(),
                    session_staging_dir: None,
                    empty_history_file: None,
                    agy_conversations_staging_dir: None,
                    agy_ephemeral_masks_dir: None,
                };
                assert!(
                    build_bwrap_argv(
                        Path::new("/usr/bin/true"),
                        &[] as &[&str],
                        &spec,
                        Some(&fake_home),
                    )
                    .is_err(),
                    "expected rejection for ancestor workdir {} in {job_mode:?}",
                    ancestor.display()
                );
            }
        }

        // Symlinked active harness root `~/.gemini` MUST FAIL CLOSED (never silently skipped).
        let ok_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Agy,
            job_mode: JobMode::Plan,
            exec_workdir: fake_home.join("Work").join("proj"),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: None,
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(
                fake_home.join(".config").join("orca"),
                fake_home.join(".gemini"),
            )
            .unwrap();
            let err = build_bwrap_argv(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &ok_spec,
                Some(&fake_home),
            )
            .unwrap_err();
            assert!(
                matches!(err, HarnessError::InvalidInput(_))
                    && err.to_string().contains("symlinked harness path"),
                "symlinked ~/.gemini MUST fail closed, got: {err:?}"
            );
            fs::remove_file(fake_home.join(".gemini")).unwrap();
        }
        let argv: Vec<String> = build_bwrap_argv(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &ok_spec,
            Some(&fake_home),
        )
        .unwrap()
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        for extra_dir in [".local/share/keyrings", ".config/gh", ".config/gcloud"] {
            let p = fake_home.join(extra_dir).to_string_lossy().into_owned();
            assert!(
                argv.windows(2).any(|w| w == ["--tmpfs", &p]),
                "missing --tmpfs mask for {p}"
            );
        }
        for extra_file in [".git-credentials", ".cargo/credentials.toml", ".npmrc"] {
            let p = fake_home.join(extra_file).to_string_lossy().into_owned();
            assert!(
                argv.windows(3).any(|w| w == ["--ro-bind", "/dev/null", &p]),
                "missing /dev/null mask for {p}"
            );
        }

        // Empty home_override fails closed; empty env HOME="" resolves via /etc/passwd (never relative!).
        assert!(resolve_effective_home(Some(Path::new(""))).is_err());
        {
            let _env_lock = ENV_TEST_LOCK.lock().unwrap();
            let _guard = EnvVarGuard::set(&[("HOME", "")]);
            let resolved = resolve_effective_home(None).unwrap();
            assert!(resolved.is_absolute() && resolved != Path::new("/"));
        }

        let _ = fs::remove_dir_all(&fake_home);
    }

    /// HIGH #4 REGRESSION: A harness binary installed in `~/.local/bin/claude` runs cleanly
    /// inside `bwrap` while `~/.local/bin/orcad` stays completely hidden (and cannot be re-exposed).
    #[cfg(unix)]
    #[tokio::test]
    async fn bwrap_allows_local_bin_harness_while_hiding_orcad() {
        let Some(bwrap) = host_bwrap_or_skip() else {
            return;
        };
        let fake_home =
            std::env::temp_dir().join(format!("orca-sandbox-lbin-{}", uuid::Uuid::new_v4()));
        let local_bin = fake_home.join(".local").join("bin");
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&local_bin).unwrap();
        fs::create_dir_all(&workdir).unwrap();

        let mock_claude = local_bin.join("claude");
        let mock_orcad = local_bin.join("orcad");
        fs::write(
            &mock_claude,
            format!(
                "#!/bin/sh\n\
                 if [ -e \"{}\" ]; then echo LEAKED_ORCAD; exit 42; fi\n\
                 echo CLAUDE_LOCAL_BIN_OK\n",
                mock_orcad.display()
            ),
        )
        .unwrap();
        fs::write(&mock_orcad, "#!/bin/sh\necho SHOULD_BE_HIDDEN\n").unwrap();
        fs::set_permissions(&mock_claude, fs::Permissions::from_mode(0o755)).unwrap();
        fs::set_permissions(&mock_orcad, fs::Permissions::from_mode(0o755)).unwrap();

        let spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Claude,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(bwrap),
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };

        // 1) `~/.local/bin/claude` executes cleanly AND cannot see `~/.local/bin/orcad`!
        let out = build_sandboxed_command_with_home(
            &mock_claude,
            &[] as &[&str],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            out.status.success(),
            "~/.local/bin/claude failed inside bwrap: stdout='{}' stderr='{}'",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).trim(),
            "CLAUDE_LOCAL_BIN_OK"
        );

        // 2) `~/.local/bin/orcad` and symlinks inside `~/.local/bin` are NEVER re-exposed!
        assert!(!is_safe_local_bin_harness(&mock_orcad, &fake_home));
        let symlink_harness = local_bin.join("claude-link");
        std::os::unix::fs::symlink(&mock_orcad, &symlink_harness).unwrap();
        assert!(!is_safe_local_bin_harness(&symlink_harness, &fake_home));
        let orcad_out =
            build_sandboxed_command_with_home(&mock_orcad, &[] as &[&str], &spec, Some(&fake_home))
                .unwrap()
                .output()
                .await
                .unwrap();
        assert!(
            !orcad_out.status.success(),
            "~/.local/bin/orcad MUST remain hidden and unexecutable inside bwrap"
        );

        let _ = fs::remove_dir_all(&fake_home);
    }

    #[test]
    fn cross_harness_isolation_masks_other_two_harnesses_and_quarantines_active_sessions() {
        let fake_home =
            std::env::temp_dir().join(format!("orca-sandbox-xh-{}", uuid::Uuid::new_v4()));
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&workdir).unwrap();
        let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
        fs::create_dir_all(agy_dir.join("brain")).unwrap();
        fs::create_dir_all(agy_dir.join("conversations")).unwrap();
        fs::write(agy_dir.join("history.jsonl"), "{\"prompt\":\"old\"}\n").unwrap();
        fs::write(agy_dir.join("conversation_summaries.db"), "old-summary\n").unwrap();
        fs::create_dir_all(fake_home.join(".claude").join("projects")).unwrap();
        fs::create_dir_all(fake_home.join(".claude").join("sessions")).unwrap();
        fs::write(fake_home.join(".claude.json"), "{}\n").unwrap();
        fs::create_dir_all(fake_home.join(".codex").join("sessions")).unwrap();

        let cases = [
            (
                HarnessKind::Agy,
                ".gemini",
                ".gemini/antigravity-cli/brain",
                vec![".claude", ".codex"],
                true,
            ),
            (
                HarnessKind::Claude,
                ".claude",
                ".claude/projects",
                vec![".gemini", ".codex"],
                false,
            ),
            (
                HarnessKind::Codex,
                ".codex",
                ".codex/sessions",
                vec![".gemini", ".claude"],
                true,
            ),
        ];

        let supports_overlay = bwrap_supports_tmp_overlay();

        for (harness, active_dir, active_session_rel, expected_tmpfs, claude_json_masked) in cases {
            let staging =
                SessionStaging::prepare_with_home(harness, "xh-test", None, Some(&fake_home))
                    .unwrap();
            let stage_str = staging.session_dir().to_string_lossy().into_owned();

            // Unstaged (`session_staging_dir: None`): session dir MUST be masked with `--tmpfs`
            // and NEVER directly `--bind` mounted from host!
            let unstaged_spec = SandboxSpec {
                mode: WorkerSandboxMode::Bwrap,
                harness,
                job_mode: JobMode::Plan,
                exec_workdir: workdir.clone(),
                worktree_path: None,
                worktree_git_admin_dir: None,
                bwrap_bin: None,
                pasta_bin: None,
                config: SandboxConfig::default(),
                session_staging_dir: None,
                empty_history_file: None,
                agy_conversations_staging_dir: None,
                agy_ephemeral_masks_dir: None,
            };
            let unstaged_argv: Vec<String> = build_bwrap_argv(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &unstaged_spec,
                Some(&fake_home),
            )
            .unwrap()
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();

            let sess_path = fake_home
                .join(active_session_rel)
                .to_string_lossy()
                .into_owned();
            assert!(
                unstaged_argv
                    .windows(2)
                    .any(|w| w == ["--tmpfs", &sess_path]),
                "unstaged {harness:?} must mask {sess_path} with --tmpfs"
            );
            assert!(
                !unstaged_argv
                    .windows(3)
                    .any(|w| w == ["--bind", &sess_path, &sess_path]),
                "host session dir {sess_path} must NEVER be directly --bind mounted"
            );

            // Staged (`session_staging_dir: Some(stage)`): mounts `--bind <stage> <sess_path>`.
            let spec = SandboxSpec {
                session_staging_dir: Some(staging.session_dir().to_path_buf()),
                empty_history_file: Some(staging.empty_history_file().to_path_buf()),
                agy_conversations_staging_dir: staging
                    .agy_conversations_dir()
                    .map(Path::to_path_buf),
                agy_ephemeral_masks_dir: staging.agy_ephemeral_masks_dir().map(Path::to_path_buf),
                ..unstaged_spec
            };
            let argv: Vec<String> = build_bwrap_argv(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &spec,
                Some(&fake_home),
            )
            .unwrap()
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();

            let active_path = fake_home.join(active_dir).to_string_lossy().into_owned();
            if supports_overlay {
                let overlay_idx = argv
                    .windows(4)
                    .position(|w| {
                        w == [
                            "--overlay-src",
                            active_path.as_str(),
                            "--tmp-overlay",
                            active_path.as_str(),
                        ]
                    })
                    .unwrap_or_else(|| {
                        panic!("expected --overlay-src/--tmp-overlay for active harness {harness:?} path {active_path}")
                    });
                assert!(
                    !argv
                        .windows(3)
                        .any(|w| w == ["--bind", &active_path, &active_path]),
                    "active harness config dir {active_path} must use --tmp-overlay instead of RW --bind"
                );
                let sess_idx = argv
                    .windows(3)
                    .position(|w| w == ["--bind", &stage_str, &sess_path])
                    .unwrap_or_else(|| {
                        panic!("expected staging --bind {stage_str} -> {sess_path} on {harness:?}")
                    });
                assert!(
                    sess_idx > overlay_idx,
                    "session staging --bind {sess_path} ({sess_idx}) must follow --tmp-overlay ({overlay_idx})"
                );
            } else {
                assert!(
                    argv.windows(3)
                        .any(|w| w == ["--bind", &active_path, &active_path]),
                    "expected fallback RW --bind for active harness {harness:?} path {active_path}"
                );
                assert!(
                    argv.windows(3)
                        .any(|w| w == ["--bind", &stage_str, &sess_path]),
                    "expected fallback staging --bind {stage_str} -> {sess_path} on {harness:?}"
                );
            }
            assert!(
                !argv
                    .windows(3)
                    .any(|w| w == ["--bind", &sess_path, &sess_path]),
                "host session dir {sess_path} must NEVER be bound directly on {harness:?}"
            );
            if harness == HarnessKind::Agy {
                let agy_convs = agy_dir.join("conversations").to_string_lossy().into_owned();
                let agy_hist = agy_dir.join("history.jsonl").to_string_lossy().into_owned();
                let agy_sum = agy_dir
                    .join("conversation_summaries.db")
                    .to_string_lossy()
                    .into_owned();
                assert!(
                    unstaged_argv
                        .windows(2)
                        .any(|w| w == ["--tmpfs", &agy_convs]),
                    "unstaged Agy must mask {agy_convs} with --tmpfs"
                );
                assert!(
                    !unstaged_argv
                        .windows(3)
                        .any(|w| w == ["--bind", &agy_convs, &agy_convs]),
                    "host Agy conversations dir must NEVER be directly --bind mounted"
                );
                assert!(unstaged_argv
                    .windows(3)
                    .any(|w| w == ["--ro-bind", "/dev/null", &agy_hist]));
                assert!(unstaged_argv
                    .windows(3)
                    .any(|w| w == ["--ro-bind", "/dev/null", &agy_sum]));

                let conv_stage_str = staging
                    .agy_conversations_dir()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned();
                let empty_hist_str = staging.empty_history_file().to_string_lossy().into_owned();
                let mask_sum_str = staging
                    .agy_ephemeral_masks_dir()
                    .unwrap()
                    .join("conversation_summaries.db")
                    .to_string_lossy()
                    .into_owned();
                assert!(
                    argv.windows(3)
                        .any(|w| w == ["--bind", &conv_stage_str, &agy_convs]),
                    "staged Agy must bind conversations staging dir onto {agy_convs}"
                );
                assert!(
                    !argv
                        .windows(3)
                        .any(|w| w == ["--bind", &agy_convs, &agy_convs]),
                    "host Agy conversations dir must NEVER be bound directly"
                );
                assert!(argv
                    .windows(3)
                    .any(|w| w == ["--bind", &empty_hist_str, &agy_hist]));
                assert!(argv
                    .windows(3)
                    .any(|w| w == ["--bind", &mask_sum_str, &agy_sum]));
            }
            if harness == HarnessKind::Claude {
                let claude_sess = fake_home
                    .join(".claude")
                    .join("sessions")
                    .to_string_lossy()
                    .into_owned();
                assert!(
                    argv.windows(2).any(|w| w == ["--tmpfs", &claude_sess]),
                    "~/.claude/sessions must ALWAYS be masked with --tmpfs"
                );
                assert!(
                    !argv
                        .windows(3)
                        .any(|w| w == ["--bind", &claude_sess, &claude_sess]),
                    "~/.claude/sessions must NEVER be bound directly"
                );
            }

            for rel in expected_tmpfs {
                let p = fake_home.join(rel).to_string_lossy().into_owned();
                assert!(
                    argv.windows(2).any(|w| w == ["--tmpfs", &p]),
                    "expected --tmpfs mask for inactive harness path {p} when running {harness:?}"
                );
                assert!(
                    !argv.windows(3).any(|w| w == ["--bind", &p, &p]),
                    "inactive harness path {p} must NOT be bound RW when running {harness:?}"
                );
                assert!(
                    !argv.windows(2).any(|w| w == ["--tmp-overlay", &p]),
                    "inactive harness path {p} must NOT be mounted via --tmp-overlay when running {harness:?}"
                );
            }
            let cj = fake_home
                .join(".claude.json")
                .to_string_lossy()
                .into_owned();
            assert!(
                !argv.windows(3).any(|w| w == ["--bind", &cj, &cj]),
                ".claude.json must NEVER be bound read-write for {harness:?}"
            );
            if claude_json_masked {
                assert!(
                    argv.windows(3)
                        .any(|w| w == ["--ro-bind", "/dev/null", &cj]),
                    "expected /dev/null mask on .claude.json when running {harness:?}"
                );
            } else {
                assert!(
                    !argv
                        .windows(3)
                        .any(|w| w == ["--ro-bind", "/dev/null", &cj]),
                    ".claude.json must not be masked when running Claude"
                );
                assert!(
                    argv.windows(3).any(|w| w == ["--ro-bind", &cj, &cj]),
                    "expected strict --ro-bind on .claude.json when running Claude"
                );
            }
        }

        let _ = fs::remove_dir_all(&fake_home);
    }

    #[tokio::test]
    async fn bwrap_process_group_termination_cleanly_reaps_sandboxed_child() {
        let Some(bwrap) = host_bwrap_or_skip() else {
            return;
        };
        let tmp = std::env::temp_dir().join(format!("orca-sandbox-kill-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();

        let spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Agy,
            job_mode: JobMode::Plan,
            exec_workdir: tmp.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(bwrap),
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        let mut cmd = build_sandboxed_command(Path::new("/usr/bin/sleep"), &["30"], &spec).unwrap();
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.as_std_mut().process_group(0);
        }

        let mut child = cmd.spawn().unwrap();
        let pid = child.id();
        tokio::time::sleep(Duration::from_millis(50)).await;

        let started = Instant::now();
        terminate_process_group(&mut child, pid, Duration::from_millis(200)).await;
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "terminating bwrap process group took too long: {:?}",
            started.elapsed()
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    /// N1 & N2 regression: `GEMINI_API_KEY` policy is controlled strictly by `orcad`-owned
    /// [`SandboxConfig`] — NEVER by sandbox-writable `~/.gemini/antigravity-cli/settings.json`
    /// (which also eliminates the FIFO blocking hang).
    #[tokio::test]
    async fn agy_gemini_key_policy_is_orcad_owned_and_ignores_settings_json_and_fifos() {
        let fake_home =
            std::env::temp_dir().join(format!("orca-sandbox-agy-gem-{}", uuid::Uuid::new_v4()));
        let workdir = fake_home.join("Work").join("proj");
        let agy_cfg_dir = fake_home.join(".gemini").join("antigravity-cli");
        fs::create_dir_all(&workdir).unwrap();
        fs::create_dir_all(&agy_cfg_dir).unwrap();
        let settings_file = agy_cfg_dir.join("settings.json");

        // Even if sandboxed `agy` wrote `{"modelProvider":"gemini"}` into settings.json, default
        // `SandboxConfig` (`agy_pass_gemini_api_key = false`) MUST still scrub `GEMINI_API_KEY`!
        fs::write(&settings_file, r#"{"modelProvider":"gemini"}"#).unwrap();

        let default_cfg = SandboxConfig::default();
        assert!(!default_cfg.agy_pass_gemini_api_key);
        assert_eq!(default_cfg.agy_gemini_api_key_env, None);
        assert!(!default_cfg.claude_pass_anthropic_api_key);
        assert!(!default_cfg.codex_pass_openai_api_key);
        assert!(default_cfg.extra_scrub_env_vars.is_empty());
        assert!(default_cfg.isolate_worker_loopback);

        let opt_in_cfg = SandboxConfig {
            agy_pass_gemini_api_key: true,
            ..SandboxConfig::default()
        };
        let dedicated_orca_cfg = SandboxConfig {
            agy_gemini_api_key_env: Some("ORCA_AGY_GEMINI_API_KEY".to_string()),
            ..SandboxConfig::default()
        };
        let dedicated_custom_cfg = SandboxConfig {
            agy_gemini_api_key_env: Some("CUSTOM_AGY_GEMINI_KEY".to_string()),
            ..SandboxConfig::default()
        };
        let dedicated_unset_cfg = SandboxConfig {
            agy_pass_gemini_api_key: true,
            agy_gemini_api_key_env: Some("ORCA_UNSET_AGY_KEY".to_string()),
            ..SandboxConfig::default()
        };
        let invalid_env_cfg = SandboxConfig {
            agy_gemini_api_key_env: Some("bad-env-name".to_string()),
            ..SandboxConfig::default()
        };

        let to_strs = |v: Vec<OsString>| -> Vec<String> {
            v.into_iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect()
        };
        let mk_spec = |harness, mode, config| SandboxSpec {
            mode,
            harness,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: None,
            pasta_bin: None,
            config,
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };

        // Invalid `agy_gemini_api_key_env` MUST fail closed!
        assert!(matches!(
            build_sandboxed_command_with_home(
                Path::new("/usr/bin/env"),
                &[] as &[&str],
                &mk_spec(HarnessKind::Agy, WorkerSandboxMode::Off, invalid_env_cfg),
                Some(&fake_home),
            ),
            Err(HarnessError::InvalidInput(_))
        ));

        let (
            default_agy_keys,
            default_agy_argv,
            optin_agy_keys,
            optin_claude_keys,
            optin_codex_keys,
            optin_none_keys,
            optin_agy_argv,
            optin_claude_argv,
            dedicated_agy_argv,
            dedicated_claude_argv,
            unset_agy_keys,
            default_agy_child,
            optin_agy_child,
            optin_claude_child,
            dedicated_orca_agy_child,
            dedicated_custom_agy_child,
            dedicated_custom_claude_child,
            dedicated_custom_codex_child,
        ) = {
            let _env_lock = ENV_TEST_LOCK.lock().unwrap();
            let _guard = EnvVarGuard::set(&[
                ("GEMINI_API_KEY", "orcad-primary-gemini-key"),
                ("GOOGLE_API_KEY", "test-google-secret"),
                ("ORCA_SECRET_TOKEN", "test-orca-secret"),
                ("ORCA_AGY_GEMINI_API_KEY", "dedicated-orca-agy-key"),
                ("CUSTOM_AGY_GEMINI_KEY", "dedicated-custom-agy-key"),
            ]);
            // Ensure ORCA_UNSET_AGY_KEY is absent for the fail-closed check.
            std::env::remove_var("ORCA_UNSET_AGY_KEY");

            let default_agy_keys =
                collect_scrubbed_env_keys_for_harness(Some(HarnessKind::Agy), &default_cfg);
            let default_agy_argv = to_strs(
                build_bwrap_argv(
                    Path::new("/usr/bin/env"),
                    &[] as &[&str],
                    &mk_spec(
                        HarnessKind::Agy,
                        WorkerSandboxMode::Bwrap,
                        default_cfg.clone(),
                    ),
                    Some(&fake_home),
                )
                .unwrap(),
            );

            let optin_agy_keys =
                collect_scrubbed_env_keys_for_harness(Some(HarnessKind::Agy), &opt_in_cfg);
            let optin_claude_keys =
                collect_scrubbed_env_keys_for_harness(Some(HarnessKind::Claude), &opt_in_cfg);
            let optin_codex_keys =
                collect_scrubbed_env_keys_for_harness(Some(HarnessKind::Codex), &opt_in_cfg);
            let optin_none_keys = collect_scrubbed_env_keys_for_harness(None, &opt_in_cfg);

            let optin_agy_argv = to_strs(
                build_bwrap_argv(
                    Path::new("/usr/bin/env"),
                    &[] as &[&str],
                    &mk_spec(
                        HarnessKind::Agy,
                        WorkerSandboxMode::Bwrap,
                        opt_in_cfg.clone(),
                    ),
                    Some(&fake_home),
                )
                .unwrap(),
            );
            let optin_claude_argv = to_strs(
                build_bwrap_argv(
                    Path::new("/usr/bin/env"),
                    &[] as &[&str],
                    &mk_spec(
                        HarnessKind::Claude,
                        WorkerSandboxMode::Bwrap,
                        opt_in_cfg.clone(),
                    ),
                    Some(&fake_home),
                )
                .unwrap(),
            );
            let dedicated_agy_argv = to_strs(
                build_bwrap_argv(
                    Path::new("/usr/bin/env"),
                    &[] as &[&str],
                    &mk_spec(
                        HarnessKind::Agy,
                        WorkerSandboxMode::Bwrap,
                        dedicated_custom_cfg.clone(),
                    ),
                    Some(&fake_home),
                )
                .unwrap(),
            );
            let dedicated_claude_argv = to_strs(
                build_bwrap_argv(
                    Path::new("/usr/bin/env"),
                    &[] as &[&str],
                    &mk_spec(
                        HarnessKind::Claude,
                        WorkerSandboxMode::Bwrap,
                        dedicated_custom_cfg.clone(),
                    ),
                    Some(&fake_home),
                )
                .unwrap(),
            );
            let unset_agy_keys =
                collect_scrubbed_env_keys_for_harness(Some(HarnessKind::Agy), &dedicated_unset_cfg);

            let spawn_off = |harness, cfg| {
                let mut cmd = build_sandboxed_command_with_home(
                    Path::new("/usr/bin/env"),
                    &[] as &[&str],
                    &mk_spec(harness, WorkerSandboxMode::Off, cfg),
                    Some(&fake_home),
                )
                .unwrap();
                cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
                cmd.spawn().unwrap()
            };

            let default_agy_child = spawn_off(HarnessKind::Agy, default_cfg.clone());
            let optin_agy_child = spawn_off(HarnessKind::Agy, opt_in_cfg.clone());
            let optin_claude_child = spawn_off(HarnessKind::Claude, opt_in_cfg.clone());
            let dedicated_orca_agy_child = spawn_off(HarnessKind::Agy, dedicated_orca_cfg.clone());
            let dedicated_custom_agy_child =
                spawn_off(HarnessKind::Agy, dedicated_custom_cfg.clone());
            let dedicated_custom_claude_child =
                spawn_off(HarnessKind::Claude, dedicated_custom_cfg.clone());
            let dedicated_custom_codex_child =
                spawn_off(HarnessKind::Codex, dedicated_custom_cfg.clone());

            (
                default_agy_keys,
                default_agy_argv,
                optin_agy_keys,
                optin_claude_keys,
                optin_codex_keys,
                optin_none_keys,
                optin_agy_argv,
                optin_claude_argv,
                dedicated_agy_argv,
                dedicated_claude_argv,
                unset_agy_keys,
                default_agy_child,
                optin_agy_child,
                optin_claude_child,
                dedicated_orca_agy_child,
                dedicated_custom_agy_child,
                dedicated_custom_claude_child,
                dedicated_custom_codex_child,
            )
        };

        // 1. Secure-by-default: `GEMINI_API_KEY` is scrubbed even for `agy` with gemini settings.json!
        assert!(default_agy_keys.contains(&OsString::from("GEMINI_API_KEY")));
        assert!(default_agy_keys.contains(&OsString::from("GOOGLE_API_KEY")));
        assert!(default_agy_argv
            .windows(2)
            .any(|w| w == ["--unsetenv", "GEMINI_API_KEY"]));
        let default_agy_out = default_agy_child.wait_with_output().await.unwrap();
        let default_agy_stdout = String::from_utf8_lossy(&default_agy_out.stdout);
        assert!(!default_agy_stdout.contains("GEMINI_API_KEY="));
        assert!(!default_agy_stdout.contains("orcad-primary-gemini-key"));
        assert!(!default_agy_stdout.contains("ORCA_SECRET_TOKEN="));

        // 2. Explicit `agy_pass_gemini_api_key = true`: preserves `GEMINI_API_KEY` ONLY for `agy`.
        assert!(!optin_agy_keys.contains(&OsString::from("GEMINI_API_KEY")));
        assert!(optin_agy_keys.contains(&OsString::from("GOOGLE_API_KEY")));
        assert!(optin_agy_keys.contains(&OsString::from("ORCA_SECRET_TOKEN")));
        assert!(!optin_agy_argv
            .windows(2)
            .any(|w| w == ["--unsetenv", "GEMINI_API_KEY"]));
        for other in [&optin_claude_keys, &optin_codex_keys, &optin_none_keys] {
            assert!(other.contains(&OsString::from("GEMINI_API_KEY")));
            assert!(other.contains(&OsString::from("GOOGLE_API_KEY")));
            assert!(other.contains(&OsString::from("ORCA_SECRET_TOKEN")));
        }
        assert!(optin_claude_argv
            .windows(2)
            .any(|w| w == ["--unsetenv", "GEMINI_API_KEY"]));

        let optin_agy_out = optin_agy_child.wait_with_output().await.unwrap();
        let optin_agy_stdout = String::from_utf8_lossy(&optin_agy_out.stdout);
        assert!(optin_agy_stdout.contains("GEMINI_API_KEY=orcad-primary-gemini-key"));
        assert!(!optin_agy_stdout.contains("GOOGLE_API_KEY="));
        assert!(!optin_agy_stdout.contains("ORCA_SECRET_TOKEN="));

        let optin_claude_out = optin_claude_child.wait_with_output().await.unwrap();
        let optin_claude_stdout = String::from_utf8_lossy(&optin_claude_out.stdout);
        assert!(!optin_claude_stdout.contains("GEMINI_API_KEY="));
        assert!(!optin_claude_stdout.contains("GOOGLE_API_KEY="));
        assert!(!optin_claude_stdout.contains("ORCA_SECRET_TOKEN="));

        // 3. Dedicated `agy_gemini_api_key_env`: injects ONLY into `agy` as `GEMINI_API_KEY`
        //    (NEVER on bwrap argv!) and scrubs the dedicated var from EVERY harness.
        assert!(!dedicated_agy_argv
            .iter()
            .any(|a| a.contains("dedicated-custom-agy-key")));
        assert!(!dedicated_agy_argv
            .windows(2)
            .any(|w| w == ["--unsetenv", "GEMINI_API_KEY"]));
        assert!(dedicated_agy_argv
            .windows(2)
            .any(|w| w == ["--unsetenv", "CUSTOM_AGY_GEMINI_KEY"]));
        assert!(dedicated_claude_argv
            .windows(2)
            .any(|w| w == ["--unsetenv", "GEMINI_API_KEY"]));
        assert!(dedicated_claude_argv
            .windows(2)
            .any(|w| w == ["--unsetenv", "CUSTOM_AGY_GEMINI_KEY"]));

        let ded_orca_out = dedicated_orca_agy_child.wait_with_output().await.unwrap();
        let ded_orca_stdout = String::from_utf8_lossy(&ded_orca_out.stdout);
        assert!(ded_orca_stdout.contains("GEMINI_API_KEY=dedicated-orca-agy-key"));
        assert!(!ded_orca_stdout.contains("orcad-primary-gemini-key"));
        assert!(!ded_orca_stdout.contains("ORCA_AGY_GEMINI_API_KEY="));

        let ded_custom_agy_out = dedicated_custom_agy_child.wait_with_output().await.unwrap();
        let ded_custom_agy_stdout = String::from_utf8_lossy(&ded_custom_agy_out.stdout);
        assert!(ded_custom_agy_stdout.contains("GEMINI_API_KEY=dedicated-custom-agy-key"));
        assert!(!ded_custom_agy_stdout.contains("orcad-primary-gemini-key"));
        assert!(!ded_custom_agy_stdout.contains("CUSTOM_AGY_GEMINI_KEY="));

        for other_child in [dedicated_custom_claude_child, dedicated_custom_codex_child] {
            let out = other_child.wait_with_output().await.unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(!stdout.contains("GEMINI_API_KEY="));
            assert!(!stdout.contains("CUSTOM_AGY_GEMINI_KEY="));
            assert!(!stdout.contains("dedicated-custom-agy-key"));
            assert!(!stdout.contains("ORCA_AGY_GEMINI_API_KEY="));
        }

        // 4. Configured dedicated env var that is UNSET fails closed (scrubs `GEMINI_API_KEY`).
        assert!(unset_agy_keys.contains(&OsString::from("GEMINI_API_KEY")));

        // 5. N2 regression: replacing `settings.json` with a real FIFO MUST NEVER block!
        #[cfg(unix)]
        {
            fs::remove_file(&settings_file).unwrap();
            let mkfifo = std::process::Command::new("mkfifo")
                .arg(&settings_file)
                .status();
            if mkfifo.is_ok_and(|s| s.success()) {
                let started = Instant::now();
                let fifo_argv = build_bwrap_argv(
                    Path::new("/usr/bin/true"),
                    &[] as &[&str],
                    &mk_spec(HarnessKind::Agy, WorkerSandboxMode::Bwrap, default_cfg),
                    Some(&fake_home),
                )
                .unwrap();
                assert!(
                    started.elapsed() < Duration::from_secs(1),
                    "FIFO settings.json must never block sandbox construction"
                );
                let settings_str = settings_file.to_string_lossy().into_owned();
                let argv_strs = to_strs(fifo_argv);
                assert!(
                    !argv_strs
                        .windows(3)
                        .any(|w| w == ["--ro-bind", &settings_str, &settings_str]),
                    "FIFO settings.json must not be --ro-bind mounted"
                );
            }
        }

        let _ = fs::remove_dir_all(&fake_home);
    }

    /// Verifies both `--tmp-overlay` mode (`--overlay-src ~/.gemini --tmp-overlay ~/.gemini` +
    /// quarantined `brain/` via staging `--bind` or `--tmpfs`) and legacy fallback (`--bind
    /// ~/.gemini` + mountpoint-pinned `antigravity-cli` & `config` + `--ro-bind` overlays on
    /// `settings.json`, `mcp`, `bin`, `builtin`, `GEMINI.md`, `skills`), skipping symlinks cleanly.
    #[test]
    fn agy_bwrap_argv_ro_binds_regular_settings_json_and_skips_symlinks() {
        let fake_home =
            std::env::temp_dir().join(format!("orca-sandbox-roset-{}", uuid::Uuid::new_v4()));
        let workdir = fake_home.join("Work").join("proj");
        let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
        let brain_dir = agy_dir.join("brain");
        let agy_mcp = agy_dir.join("mcp");
        let agy_bin = agy_dir.join("bin");
        let agy_builtin = agy_dir.join("builtin");
        let cfg_dir = fake_home.join(".gemini").join("config");
        let cfg_skills = cfg_dir.join("skills");
        let cfg_gemini_md = cfg_dir.join("GEMINI.md");
        fs::create_dir_all(&workdir).unwrap();
        fs::create_dir_all(&brain_dir).unwrap();
        fs::create_dir_all(&agy_mcp).unwrap();
        fs::create_dir_all(&agy_bin).unwrap();
        fs::create_dir_all(&agy_builtin).unwrap();
        fs::create_dir_all(&cfg_skills).unwrap();
        fs::write(&cfg_gemini_md, "# global rules\n").unwrap();
        let settings_file = agy_dir.join("settings.json");
        fs::write(&settings_file, r#"{"modelProvider":"antigravity"}"#).unwrap();

        let staging =
            SessionStaging::prepare_with_home(HarnessKind::Agy, "agy-argv", None, Some(&fake_home))
                .unwrap();
        let stage_str = staging.session_dir().to_string_lossy().into_owned();

        let spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Agy,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: None,
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: Some(staging.session_dir().to_path_buf()),
            empty_history_file: Some(staging.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: staging.agy_conversations_dir().map(Path::to_path_buf),
            agy_ephemeral_masks_dir: staging.agy_ephemeral_masks_dir().map(Path::to_path_buf),
        };

        let to_strs = |v: Vec<OsString>| -> Vec<String> {
            v.into_iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect()
        };

        let gemini_str = fake_home.join(".gemini").to_string_lossy().into_owned();
        let agy_dir_str = agy_dir.to_string_lossy().into_owned();
        let cfg_dir_str = cfg_dir.to_string_lossy().into_owned();
        let brain_str = brain_dir.to_string_lossy().into_owned();
        let settings_str = settings_file.to_string_lossy().into_owned();

        // 1. `--tmp-overlay` mode: ephemeral overlay on `~/.gemini`, followed by staging `--bind`
        //    on `brain/` (NEVER direct host `--bind brain brain`).
        let overlay_argv = to_strs(
            build_bwrap_argv_with_tmp_overlay(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &spec,
                Some(&fake_home),
                true,
            )
            .unwrap(),
        );
        let overlay_idx = overlay_argv
            .windows(4)
            .position(|w| {
                w == [
                    "--overlay-src",
                    gemini_str.as_str(),
                    "--tmp-overlay",
                    gemini_str.as_str(),
                ]
            })
            .expect("expected --overlay-src ~/.gemini --tmp-overlay ~/.gemini");
        let brain_bind_idx = overlay_argv
            .windows(3)
            .position(|w| w == ["--bind", &stage_str, &brain_str])
            .expect("expected staging --bind <stage> ~/.gemini/antigravity-cli/brain");
        assert!(
            brain_bind_idx > overlay_idx,
            "--bind brain ({brain_bind_idx}) MUST appear AFTER --tmp-overlay ~/.gemini ({overlay_idx})"
        );
        assert!(
            !overlay_argv
                .windows(3)
                .any(|w| w == ["--bind", &brain_str, &brain_str]),
            "host brain dir must NEVER be directly --bind mounted"
        );
        assert!(
            !overlay_argv
                .windows(3)
                .any(|w| w == ["--bind", &gemini_str, &gemini_str]),
            "tmp-overlay mode must not emit RW --bind on ~/.gemini"
        );

        // 2. Legacy fallback (`use_tmp_overlay = false`): `--bind ~/.gemini`, mountpoint-pinned
        //    `antigravity-cli` & `config`, `--ro-bind` overlays on `settings.json`, `mcp`, `bin`,
        //    `builtin`, `GEMINI.md`, `skills`, AND staging `--bind` on `brain/`.
        let fallback_argv = to_strs(
            build_bwrap_argv_with_tmp_overlay(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &spec,
                Some(&fake_home),
                false,
            )
            .unwrap(),
        );
        let rw_idx = fallback_argv
            .windows(3)
            .position(|w| w == ["--bind", &gemini_str, &gemini_str])
            .expect("expected --bind ~/.gemini ~/.gemini");
        let agy_bind_idx = fallback_argv
            .windows(3)
            .position(|w| w == ["--bind", &agy_dir_str, &agy_dir_str])
            .expect("expected --bind ~/.gemini/antigravity-cli ~/.gemini/antigravity-cli");
        let cfg_bind_idx = fallback_argv
            .windows(3)
            .position(|w| w == ["--bind", &cfg_dir_str, &cfg_dir_str])
            .expect("expected --bind ~/.gemini/config ~/.gemini/config");
        assert!(agy_bind_idx > rw_idx);
        assert!(cfg_bind_idx > rw_idx);
        for ro_path in [&settings_file, &agy_mcp, &agy_bin, &agy_builtin] {
            let s = ro_path.to_string_lossy().into_owned();
            let ro_idx = fallback_argv
                .windows(3)
                .position(|w| w == ["--ro-bind", &s, &s])
                .unwrap_or_else(|| panic!("missing fallback --ro-bind for {s}"));
            assert!(ro_idx > agy_bind_idx);
        }
        for ro_path in [&cfg_gemini_md, &cfg_skills] {
            let s = ro_path.to_string_lossy().into_owned();
            let ro_idx = fallback_argv
                .windows(3)
                .position(|w| w == ["--ro-bind", &s, &s])
                .unwrap_or_else(|| panic!("missing fallback --ro-bind for {s}"));
            assert!(ro_idx > cfg_bind_idx);
        }
        let fb_brain_idx = fallback_argv
            .windows(3)
            .position(|w| w == ["--bind", &stage_str, &brain_str])
            .expect("fallback mode must still quarantine brain/ with staging --bind");
        assert!(fb_brain_idx > agy_bind_idx);

        // 3. Symlinked `settings.json` MUST be skipped cleanly, while symlinked `brain/` MUST
        //    fail closed with `HarnessError::InvalidInput`.
        #[cfg(unix)]
        {
            let target = fake_home.join("other.json");
            let decoy_dir = fake_home.join("decoy-brain");
            fs::write(&target, "{}\n").unwrap();
            fs::create_dir_all(&decoy_dir).unwrap();
            fs::remove_file(&settings_file).unwrap();
            std::os::unix::fs::symlink(&target, &settings_file).unwrap();

            let sym_fallback_argv = to_strs(
                build_bwrap_argv_with_tmp_overlay(
                    Path::new("/usr/bin/true"),
                    &[] as &[&str],
                    &spec,
                    Some(&fake_home),
                    false,
                )
                .unwrap(),
            );
            assert!(
                !sym_fallback_argv
                    .windows(3)
                    .any(|w| w == ["--ro-bind", &settings_str, &settings_str]),
                "symlinked settings.json must not be --ro-bind mounted"
            );

            fs::remove_dir(&brain_dir).unwrap();
            std::os::unix::fs::symlink(&decoy_dir, &brain_dir).unwrap();
            for use_overlay in [false, true] {
                let err = build_bwrap_argv_with_tmp_overlay(
                    Path::new("/usr/bin/true"),
                    &[] as &[&str],
                    &spec,
                    Some(&fake_home),
                    use_overlay,
                )
                .unwrap_err();
                assert!(
                    matches!(err, HarnessError::InvalidInput(_))
                        && err.to_string().contains("symlinked harness path"),
                    "symlinked brain dir must fail closed (overlay={use_overlay}), got: {err:?}"
                );
            }
        }

        drop(staging);
        let _ = fs::remove_dir_all(&fake_home);
    }

    /// Live penetration test: inside real `bwrap`, `agy` CAN read `settings.json` and write
    /// transcripts into its staged `brain/` (which land in `SessionStaging` rather than directly
    /// mutating host `brain/`), while tampering with `settings.json`, unlinking it, creating
    /// nonexistent `GEMINI.md`, or renaming `~/.gemini/antigravity-cli` NEVER mutates the host.
    #[tokio::test]
    async fn bwrap_agy_settings_json_is_read_only_and_cannot_be_tampered() {
        let Some(bwrap) = host_bwrap_or_skip() else {
            return;
        };
        let raw_home =
            std::env::temp_dir().join(format!("orca-sandbox-roset-live-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&raw_home).unwrap();
        let fake_home = fs::canonicalize(&raw_home).unwrap();
        let workdir = fake_home.join("Work").join("proj");
        let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
        let brain_dir = agy_dir.join("brain");
        fs::create_dir_all(&workdir).unwrap();
        fs::create_dir_all(&brain_dir).unwrap();
        let settings_file = agy_dir.join("settings.json");
        let original = r#"{"modelProvider":"antigravity"}"#;
        fs::write(&settings_file, original).unwrap();

        let staging =
            SessionStaging::prepare_with_home(HarnessKind::Agy, "agy-live", None, Some(&fake_home))
                .unwrap();

        let spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Agy,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(bwrap),
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: Some(staging.session_dir().to_path_buf()),
            empty_history_file: Some(staging.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: staging.agy_conversations_dir().map(Path::to_path_buf),
            agy_ephemeral_masks_dir: staging.agy_ephemeral_masks_dir().map(Path::to_path_buf),
        };

        // 1. Reading settings.json succeeds.
        let cat_out = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cat"),
            &[&settings_file],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(cat_out.status.success());
        assert_eq!(String::from_utf8_lossy(&cat_out.stdout), original);

        // 2. Writing a session transcript inside `~/.gemini/antigravity-cli/brain/` lands ONLY in
        //    private staging (NOT directly on host `brain/`)!
        let brain_transcript = brain_dir.join("session_transcript.json");
        let touch_brain = build_sandboxed_command_with_home(
            Path::new("/usr/bin/touch"),
            &[&brain_transcript],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            touch_brain.status.success(),
            "staged brain/ transcript dir must be writable inside sandbox: {}",
            String::from_utf8_lossy(&touch_brain.stderr)
        );
        assert!(staging
            .session_dir()
            .join("session_transcript.json")
            .is_file());
        assert!(
            !brain_transcript.exists(),
            "writes to staged brain/ must NEVER touch host directly before commit"
        );

        // 3. Overwriting/unlinking `settings.json`, creating nonexistent `GEMINI.md`, or moving
        //    `~/.gemini/antigravity-cli` NEVER mutates host files!
        let tamper_write = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cp"),
            &[brain_transcript.as_os_str(), settings_file.as_os_str()],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .stdin(Stdio::null())
        .output()
        .await
        .unwrap();
        let tamper_rm = build_sandboxed_command_with_home(
            Path::new("/usr/bin/rm"),
            &[OsStr::new("-f"), settings_file.as_os_str()],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .stdin(Stdio::null())
        .output()
        .await
        .unwrap();
        if bwrap_supports_tmp_overlay() {
            assert!(
                tamper_write.status.success(),
                "tmp-overlay cp should succeed ephemerally inside sandbox: {}",
                String::from_utf8_lossy(&tamper_write.stderr)
            );
            assert!(
                tamper_rm.status.success(),
                "tmp-overlay rm should succeed ephemerally inside sandbox: {}",
                String::from_utf8_lossy(&tamper_rm.stderr)
            );
            let gemini_md = fake_home.join(".gemini").join("GEMINI.md");
            let touch_gemini_md = build_sandboxed_command_with_home(
                Path::new("/usr/bin/touch"),
                &[&gemini_md],
                &spec,
                Some(&fake_home),
            )
            .unwrap()
            .output()
            .await
            .unwrap();
            assert!(
                touch_gemini_md.status.success(),
                "tmp-overlay touch GEMINI.md should succeed ephemerally inside sandbox: {}",
                String::from_utf8_lossy(&touch_gemini_md.stderr)
            );
            assert!(
                !gemini_md.exists(),
                "creating nonexistent ~/.gemini/GEMINI.md MUST NEVER persist to host"
            );
        } else {
            assert!(!tamper_write.status.success());
            assert!(!tamper_rm.status.success());
        }
        assert_eq!(fs::read_to_string(&settings_file).unwrap(), original);

        let moved_agy = fake_home.join(".gemini").join("antigravity-cli.orig");
        let mv_out = build_sandboxed_command_with_home(
            Path::new("/usr/bin/mv"),
            &[agy_dir.as_os_str(), moved_agy.as_os_str()],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        if !bwrap_supports_tmp_overlay() {
            assert!(!mv_out.status.success());
        }
        assert!(agy_dir.is_dir());
        assert!(!moved_agy.exists());
        assert_eq!(fs::read_to_string(&settings_file).unwrap(), original);

        drop(staging);
        let _ = fs::remove_dir_all(&fake_home);
    }

    /// N4 unit test: verifies `wrap_command_with_pasta` argv construction, cwd & env preservation,
    /// `build_pasta_probe_command` flags, mock probe success/failure, and `isolate_worker_loopback`.
    #[test]
    fn pasta_wrapper_argv_probe_and_graceful_fallback() {
        let fake_home =
            std::env::temp_dir().join(format!("orca-sandbox-pasta-u-{}", uuid::Uuid::new_v4()));
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&workdir).unwrap();

        // 1. Verify probe argv blocks host->ns, ns->host, and gw->host loopback forwarding.
        let probe_cmd = build_pasta_probe_command(Path::new("/usr/bin/pasta"));
        assert_eq!(probe_cmd.get_program(), OsStr::new("/usr/bin/pasta"));
        let probe_args: Vec<String> = probe_cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            probe_args,
            vec![
                "--config-net",
                "--no-map-gw",
                "--tcp-ports",
                "none",
                "--udp-ports",
                "none",
                "--tcp-ns",
                "none",
                "--udp-ns",
                "none",
                "--dns",
                "none",
                "--quiet",
                "--",
                resolve_true_bin(),
            ]
        );

        // 2. Verify `wrap_command_with_pasta` preserves inner bwrap program, argv, cwd, and env.
        let wrapped_pasta = {
            let _env_lock = ENV_TEST_LOCK.lock().unwrap();
            let _guard = EnvVarGuard::set(&[
                ("GEMINI_API_KEY", "orcad-key"),
                ("GOOGLE_API_KEY", "google-key"),
                ("ORCA_AGY_GEMINI_API_KEY", "agy-dedicated-key"),
            ]);
            let spec = SandboxSpec {
                mode: WorkerSandboxMode::Bwrap,
                harness: HarnessKind::Agy,
                job_mode: JobMode::Plan,
                exec_workdir: workdir.clone(),
                worktree_path: None,
                worktree_git_admin_dir: None,
                bwrap_bin: Some(PathBuf::from("/usr/bin/bwrap")),
                pasta_bin: Some(PathBuf::from("/usr/bin/pasta")),
                config: SandboxConfig {
                    agy_pass_gemini_api_key: false,
                    agy_gemini_api_key_env: Some("ORCA_AGY_GEMINI_API_KEY".to_string()),
                    isolate_worker_loopback: true,
                    ..SandboxConfig::default()
                },
                session_staging_dir: None,
                empty_history_file: None,
                agy_conversations_staging_dir: None,
                agy_ephemeral_masks_dir: None,
            };
            let inner = build_bwrap_command(
                Path::new("/usr/bin/bwrap"),
                Path::new("/usr/local/bin/agy"),
                &["--sandbox"],
                &spec,
                Some(&fake_home),
                true,
            )
            .unwrap();
            wrap_command_with_pasta(Path::new("/usr/bin/pasta"), inner)
        };

        let std_cmd = wrapped_pasta.as_std();
        assert_eq!(std_cmd.get_program(), OsStr::new("/usr/bin/pasta"));
        assert_eq!(std_cmd.get_current_dir(), Some(workdir.as_path()));
        let args: Vec<String> = std_cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let sep_idx = args.iter().position(|a| a == "--").unwrap();
        assert_eq!(
            &args[..sep_idx],
            &[
                "--config-net",
                "--no-map-gw",
                "--tcp-ports",
                "none",
                "--udp-ports",
                "none",
                "--tcp-ns",
                "none",
                "--udp-ns",
                "none",
                "--dns",
                "none",
                "--quiet",
            ]
        );
        assert_eq!(args[sep_idx + 1], "/usr/bin/bwrap");
        assert!(args.ends_with(&[
            "--".to_string(),
            "/usr/local/bin/agy".to_string(),
            "--sandbox".to_string(),
        ]));
        assert!(!args.iter().any(|a| a.contains("agy-dedicated-key")));

        let envs: Vec<(String, Option<String>)> = std_cmd
            .get_envs()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.map(|val| val.to_string_lossy().into_owned()),
                )
            })
            .collect();
        assert!(envs.contains(&(
            "GEMINI_API_KEY".to_string(),
            Some("agy-dedicated-key".to_string())
        )));
        assert!(envs.contains(&("GOOGLE_API_KEY".to_string(), None)));
        assert!(envs.contains(&("ORCA_AGY_GEMINI_API_KEY".to_string(), None)));

        // 3. Missing / failing `pasta` probe returns `false` and `resolve_effective_pasta` falls
        //    back gracefully to `None`.
        assert!(!probe_pasta_binary(Path::new(
            "/nonexistent/orca-missing-pasta"
        )));
        let disabled_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Agy,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(PathBuf::from("/usr/bin/bwrap")),
            pasta_bin: Some(PathBuf::from(resolve_true_bin())),
            config: SandboxConfig {
                isolate_worker_loopback: false,
                ..SandboxConfig::default()
            },
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        assert_eq!(resolve_effective_pasta(&disabled_spec), None);

        #[cfg(unix)]
        {
            let mock_ok = fake_home.join("mock-pasta-ok");
            let mock_fail = fake_home.join("mock-pasta-fail");
            fs::write(&mock_ok, "#!/bin/sh\nexit 0\n").unwrap();
            fs::write(&mock_fail, "#!/bin/sh\nexit 1\n").unwrap();
            fs::set_permissions(&mock_ok, fs::Permissions::from_mode(0o755)).unwrap();
            fs::set_permissions(&mock_fail, fs::Permissions::from_mode(0o755)).unwrap();
            assert!(probe_pasta_binary(&mock_ok));
            assert!(!probe_pasta_binary(&mock_fail));

            let fallback_spec = SandboxSpec {
                pasta_bin: Some(mock_fail),
                config: SandboxConfig {
                    isolate_worker_loopback: true,
                    ..SandboxConfig::default()
                },
                ..disabled_spec
            };
            assert_eq!(resolve_effective_pasta(&fallback_spec), None);
        }

        let _ = fs::remove_dir_all(&fake_home);
    }

    /// N4 live penetration test: verifies `/usr/bin/pasta` runs unprivileged, exits immediately on
    /// child exit, and blocks host `127.0.0.1` loopback listeners (including non-ephemeral ports
    /// like Brave DevTools `9222`) when `isolate_worker_loopback = true` (while reaching the same
    /// listener when `isolate_worker_loopback = false`).
    #[tokio::test]
    async fn bwrap_pasta_isolates_host_loopback_and_exits_cleanly() {
        let Some(bwrap) = host_bwrap_or_skip() else {
            return;
        };
        let Some(pasta) = host_pasta_or_skip() else {
            return;
        };

        let fake_home =
            std::env::temp_dir().join(format!("orca-sandbox-pasta-live-{}", uuid::Uuid::new_v4()));
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&workdir).unwrap();

        // Bind a host loopback TCP listener on a non-ephemeral port (< 32768) so we ALSO catch
        // any regression where `pasta`'s default `-T auto` forwards non-ephemeral loopback ports!
        let listener = (19_222u16..24_000u16)
            .find_map(|port| std::net::TcpListener::bind(("127.0.0.1", port)).ok())
            .expect("must bind a non-ephemeral host loopback port for test");
        let port = listener.local_addr().unwrap().port();

        let connect_py = format!(
            "import socket; s = socket.socket(); s.settimeout(1.5); s.connect(('127.0.0.1', {port})); print('CONNECTED')"
        );

        // 1. With `isolate_worker_loopback = true`: host 127.0.0.1:<port> MUST be unreachable,
        //    and `pasta` MUST exit promptly after the child finishes.
        let isolated_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Agy,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(bwrap.clone()),
            pasta_bin: Some(pasta.clone()),
            config: SandboxConfig {
                isolate_worker_loopback: true,
                ..SandboxConfig::default()
            },
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        let started = Instant::now();
        let iso_out = spawn_sandboxed_child_with_home(
            Path::new("/usr/bin/python3"),
            &["-c", &connect_py],
            &isolated_spec,
            Some(&fake_home),
            Stdio::null(),
            Stdio::piped(),
            Stdio::piped(),
        )
        .await
        .unwrap()
        .wait_with_output()
        .await
        .unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(4),
            "pasta-isolated bwrap took too long to exit: {:?}",
            started.elapsed()
        );
        assert!(
            !iso_out.status.success(),
            "pasta-isolated bwrap worker MUST NOT reach host 127.0.0.1:{port}; stdout='{}' stderr='{}'",
            String::from_utf8_lossy(&iso_out.stdout),
            String::from_utf8_lossy(&iso_out.stderr)
        );
        assert!(
            !String::from_utf8_lossy(&iso_out.stdout).contains("CONNECTED"),
            "host loopback connection unexpectedly succeeded under pasta"
        );

        // 2. Positive control (`isolate_worker_loopback = false`): host 127.0.0.1:<port> IS reachable.
        let shared_spec = SandboxSpec {
            config: SandboxConfig {
                isolate_worker_loopback: false,
                ..SandboxConfig::default()
            },
            ..isolated_spec
        };
        let shared_out = spawn_sandboxed_child_with_home(
            Path::new("/usr/bin/python3"),
            &["-c", &connect_py],
            &shared_spec,
            Some(&fake_home),
            Stdio::null(),
            Stdio::piped(),
            Stdio::piped(),
        )
        .await
        .unwrap()
        .wait_with_output()
        .await
        .unwrap();
        assert!(
            shared_out.status.success(),
            "positive control with isolate_worker_loopback=false should reach 127.0.0.1:{port}: {}",
            String::from_utf8_lossy(&shared_out.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&shared_out.stdout).trim(),
            "CONNECTED"
        );

        drop(listener);
        let _ = fs::remove_dir_all(&fake_home);
    }

    #[test]
    fn systemd_scope_wrapper_preserves_argv_cwd_and_env_scrubbing() {
        let fake_home =
            std::env::temp_dir().join(format!("orca-sandbox-scope-{}", uuid::Uuid::new_v4()));
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&workdir).unwrap();

        let systemd_run = Path::new("/usr/bin/systemd-run");
        let (wrapped_direct, wrapped_bwrap, wrapped_codex_a, wrapped_codex_b) = {
            let _env_lock = ENV_TEST_LOCK.lock().unwrap();
            let _guard = EnvVarGuard::set(&[
                ("GEMINI_API_KEY", "test-scope-gemini"),
                ("GOOGLE_API_KEY", "test-scope-google"),
                ("ORCA_SCOPE_SECRET", "test-scope-orca"),
            ]);

            // 1. Direct command (`WorkerSandboxMode::Off`, `HarnessKind::Agy`) with `$VAR`/`${VAR}`/`$$`
            //    and sensitive goal text to verify neither expansion flags nor journal leaks occur.
            let direct_spec = SandboxSpec {
                mode: WorkerSandboxMode::Off,
                harness: HarnessKind::Agy,
                job_mode: JobMode::Plan,
                exec_workdir: workdir.clone(),
                worktree_path: None,
                worktree_git_admin_dir: None,
                bwrap_bin: None,
                pasta_bin: None,
                config: SandboxConfig::default(),
                session_staging_dir: None,
                empty_history_file: None,
                agy_conversations_staging_dir: None,
                agy_ephemeral_masks_dir: None,
            };
            let sensitive_goal =
                "inspect ${HOME} and $GEMINI_API_KEY with literal $$ top-secret-goal";
            let mut inner_direct = build_sandboxed_command_with_home(
                Path::new("/usr/bin/env"),
                &["--null", "-u", "FOO", sensitive_goal],
                &direct_spec,
                Some(&fake_home),
            )
            .unwrap();
            inner_direct.env("CUSTOM_PASSTHROUGH", "ok");
            let wrapped_direct =
                wrap_command_with_systemd_scope(systemd_run, HarnessKind::Agy, inner_direct);

            // 2. `bwrap` command (`HarnessKind::Claude`) — constructed without needing host bwrap.
            let bwrap_spec = SandboxSpec {
                mode: WorkerSandboxMode::Bwrap,
                harness: HarnessKind::Claude,
                job_mode: JobMode::Plan,
                exec_workdir: workdir.clone(),
                worktree_path: None,
                worktree_git_admin_dir: None,
                bwrap_bin: Some(PathBuf::from("/usr/bin/bwrap")),
                pasta_bin: None,
                config: SandboxConfig::default(),
                session_staging_dir: None,
                empty_history_file: None,
                agy_conversations_staging_dir: None,
                agy_ephemeral_masks_dir: None,
            };
            let inner_bwrap = build_bwrap_command(
                Path::new("/usr/bin/bwrap"),
                Path::new("/usr/bin/claude"),
                &["--version", sensitive_goal],
                &bwrap_spec,
                Some(&fake_home),
                false,
            )
            .unwrap();
            let wrapped_bwrap =
                wrap_command_with_systemd_scope(systemd_run, HarnessKind::Claude, inner_bwrap);

            // 3. Two Codex wraps to verify unique unit names and static description.
            let default_cfg = SandboxConfig::default();
            let codex_a = build_direct_command(
                Path::new("/usr/bin/codex"),
                &["--help", sensitive_goal],
                &workdir,
                HarnessKind::Codex,
                &default_cfg,
            );
            let codex_b = build_direct_command(
                Path::new("/usr/bin/codex"),
                &["--help"],
                &workdir,
                HarnessKind::Codex,
                &default_cfg,
            );
            let wrapped_codex_a =
                wrap_command_with_systemd_scope(systemd_run, HarnessKind::Codex, codex_a);
            let wrapped_codex_b =
                wrap_command_with_systemd_scope(systemd_run, HarnessKind::Codex, codex_b);

            (
                wrapped_direct,
                wrapped_bwrap,
                wrapped_codex_a,
                wrapped_codex_b,
            )
        };

        let sensitive_goal = "inspect ${HOME} and $GEMINI_API_KEY with literal $$ top-secret-goal";
        let workdir_str = workdir.to_string_lossy().into_owned();

        let assert_scope_header = |cmd: &tokio::process::Command,
                                   expected_harness: &str|
         -> (String, Vec<String>) {
            let std_cmd = cmd.as_std();
            assert_eq!(std_cmd.get_program(), OsStr::new("/usr/bin/systemd-run"));
            assert_eq!(std_cmd.get_current_dir(), Some(workdir.as_path()));
            let args: Vec<String> = std_cmd
                .get_args()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            assert!(
                args.len() >= 11,
                "expected systemd-run header + separator + inner program, got: {args:?}"
            );
            let sep_idx = args
                .iter()
                .position(|a| a == "--")
                .expect("systemd-run wrapper argv must include `--` separator");
            let header = &args[..sep_idx];

            assert_eq!(
                &args[0..4],
                &["--user", "--scope", "--quiet", "--expand-environment=no"]
            );
            let expand_idx = header
                .iter()
                .position(|a| a == "--expand-environment=no")
                .expect("wrapper must pass --expand-environment=no before `--`");
            assert!(expand_idx < sep_idx);

            let prefix = format!("--unit=orca-worker-{expected_harness}-");
            let suffix = args[4].strip_prefix(&prefix).unwrap_or_else(|| {
                panic!(
                    "expected unit arg starting with '{prefix}', got '{}'",
                    args[4]
                )
            });
            assert_eq!(
                suffix.len(),
                8,
                "expected 8-char hex suffix, got '{suffix}'"
            );
            assert!(
                suffix.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f')),
                "expected lowercase hex suffix, got '{suffix}'"
            );

            let expected_desc = format!("--description=Orca {expected_harness} worker");
            assert_eq!(args[5], expected_desc);
            let desc_idx = header
                .iter()
                .position(|a| a == &expected_desc)
                .expect("wrapper must pass static --description before `--`");
            assert!(desc_idx < sep_idx);

            assert_eq!(
                &args[6..10],
                &[
                    "--property=ManagedOOMSwap=kill",
                    "--property=ManagedOOMMemoryPressure=kill",
                    "--property=OOMPolicy=kill",
                    "--",
                ]
            );
            assert!(
                !header.iter().any(|a| a.contains("OOMScoreAdjust")),
                "systemd-run --scope rejects OOMScoreAdjust and must never receive it"
            );
            assert!(
                    !header
                        .iter()
                        .any(|a| a.contains("top-secret-goal") || a.contains(&workdir_str)),
                    "systemd-run header (unit/description) MUST NEVER include goal, prompt, or workdir: {header:?}"
                );
            (args[4].clone(), args[10..].to_vec())
        };

        // Verify direct wrapped command argv + env preservation + scrubbing.
        let (_agy_unit, direct_tail) = assert_scope_header(&wrapped_direct, "agy");
        assert_eq!(
            direct_tail,
            vec!["/usr/bin/env", "--null", "-u", "FOO", sensitive_goal]
        );
        let direct_envs: Vec<(String, Option<String>)> = wrapped_direct
            .as_std()
            .get_envs()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.map(|val| val.to_string_lossy().into_owned()),
                )
            })
            .collect();
        assert!(direct_envs.contains(&("GEMINI_API_KEY".to_string(), None)));
        assert!(direct_envs.contains(&("GOOGLE_API_KEY".to_string(), None)));
        assert!(direct_envs.contains(&("ORCA_SCOPE_SECRET".to_string(), None)));
        assert!(direct_envs.contains(&("CUSTOM_PASSTHROUGH".to_string(), Some("ok".to_string()))));
        assert!(
            !direct_envs
                .iter()
                .any(|(k, v)| k == "XDG_RUNTIME_DIR" && v.is_none()),
            "XDG_RUNTIME_DIR must stay intact for systemd-run --user"
        );
        assert!(
            !direct_envs
                .iter()
                .any(|(k, v)| k == "DBUS_SESSION_BUS_ADDRESS" && v.is_none()),
            "DBUS_SESSION_BUS_ADDRESS must stay intact for systemd-run --user"
        );

        // Verify bwrap wrapped command preserves inner bwrap program, flags, and env scrubbing.
        let (_claude_unit, bwrap_tail) = assert_scope_header(&wrapped_bwrap, "claude");
        assert_eq!(
            bwrap_tail.first().map(String::as_str),
            Some("/usr/bin/bwrap")
        );
        assert!(
            bwrap_tail.ends_with(&[
                "--".to_string(),
                "/usr/bin/claude".to_string(),
                "--version".to_string(),
                sensitive_goal.to_string(),
            ]),
            "expected inner bwrap argv ending with -- /usr/bin/claude --version <goal>, got: {bwrap_tail:?}"
        );
        let bwrap_envs: Vec<(String, Option<String>)> = wrapped_bwrap
            .as_std()
            .get_envs()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.map(|val| val.to_string_lossy().into_owned()),
                )
            })
            .collect();
        assert!(bwrap_envs.contains(&("GEMINI_API_KEY".to_string(), None)));
        assert!(bwrap_envs.contains(&("GOOGLE_API_KEY".to_string(), None)));
        assert!(bwrap_envs.contains(&("ORCA_SCOPE_SECRET".to_string(), None)));

        // Verify unique unit names per spawn for Codex.
        let (codex_unit_a, codex_tail_a) = assert_scope_header(&wrapped_codex_a, "codex");
        let (codex_unit_b, _) = assert_scope_header(&wrapped_codex_b, "codex");
        assert_eq!(
            codex_tail_a,
            vec!["/usr/bin/codex", "--help", sensitive_goal]
        );
        assert_ne!(
            codex_unit_a, codex_unit_b,
            "consecutive transient scope wraps must generate unique unit names"
        );

        let _ = fs::remove_dir_all(&fake_home);
    }

    #[test]
    fn systemd_scope_probe_fails_gracefully_when_missing_or_without_runtime_dir() {
        assert!(!probe_systemd_scope_binary(Path::new(
            "/nonexistent/orca-missing-systemd-run"
        )));

        let _env_lock = ENV_TEST_LOCK.lock().unwrap();
        let _guard = EnvVarGuard::set(&[("XDG_RUNTIME_DIR", "")]);
        assert!(
            !probe_systemd_scope_binary(Path::new(resolve_true_bin())),
            "probe must fail gracefully when XDG_RUNTIME_DIR is empty"
        );
    }

    #[test]
    fn systemd_scope_probe_passes_expand_environment_no_before_separator_and_rejects_old_systemd() {
        // 1. Static probe command inspection: `--expand-environment=no` MUST appear BEFORE `--`.
        let probe_cmd = build_systemd_scope_probe_command(Path::new("/usr/bin/systemd-run"));
        assert_eq!(probe_cmd.get_program(), OsStr::new("/usr/bin/systemd-run"));
        let args: Vec<String> = probe_cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let sep_idx = args
            .iter()
            .position(|a| a == "--")
            .expect("probe argv must include `--` separator");
        let expand_idx = args
            .iter()
            .position(|a| a == "--expand-environment=no")
            .expect("probe argv must include --expand-environment=no");
        assert!(
            expand_idx < sep_idx,
            "--expand-environment=no (idx {expand_idx}) must appear before `--` (idx {sep_idx}): {args:?}"
        );
        assert_eq!(
            args,
            vec![
                "--user",
                "--scope",
                "--quiet",
                "--expand-environment=no",
                "--property=ManagedOOMSwap=kill",
                "--property=ManagedOOMMemoryPressure=kill",
                "--property=OOMPolicy=kill",
                "--",
                resolve_true_bin(),
            ]
        );

        // 2. End-to-end mock probes:
        //    - modern systemd-run accepts `--expand-environment=no` before `--` (probe -> true).
        //    - older systemd < 254 rejects `--expand-environment=no` (probe -> false, clean fallback).
        #[cfg(unix)]
        {
            let tmp =
                std::env::temp_dir().join(format!("orca-sandbox-probe-{}", uuid::Uuid::new_v4()));
            fs::create_dir_all(&tmp).unwrap();
            let recorded_args = tmp.join("recorded_args.txt");
            let mock_modern = tmp.join("mock-systemd-run-modern");
            let mock_legacy = tmp.join("mock-systemd-run-legacy");

            fs::write(
                &mock_modern,
                format!(
                    "#!/bin/sh\n\
                     printf '%s\\n' \"$@\" > \"{}\"\n\
                     seen_expand=0\n\
                     for arg in \"$@\"; do\n\
                       if [ \"$arg\" = \"--\" ]; then break; fi\n\
                       if [ \"$arg\" = \"--expand-environment=no\" ]; then seen_expand=1; fi\n\
                     done\n\
                     [ \"$seen_expand\" -eq 1 ]\n",
                    recorded_args.display()
                ),
            )
            .unwrap();
            fs::write(
                &mock_legacy,
                "#!/bin/sh\n\
                 for arg in \"$@\"; do\n\
                   if [ \"$arg\" = \"--\" ]; then break; fi\n\
                   if [ \"$arg\" = \"--expand-environment=no\" ]; then exit 1; fi\n\
                 done\n\
                 exit 0\n",
            )
            .unwrap();
            fs::set_permissions(&mock_modern, fs::Permissions::from_mode(0o755)).unwrap();
            fs::set_permissions(&mock_legacy, fs::Permissions::from_mode(0o755)).unwrap();

            let (modern_ok, legacy_ok) = {
                let _env_lock = ENV_TEST_LOCK.lock().unwrap();
                let _guard = EnvVarGuard::set(&[("XDG_RUNTIME_DIR", &tmp.to_string_lossy())]);
                (
                    probe_systemd_scope_binary(&mock_modern),
                    probe_systemd_scope_binary(&mock_legacy),
                )
            };

            assert!(
                modern_ok,
                "probe must succeed when systemd-run accepts --expand-environment=no"
            );
            assert!(
                !legacy_ok,
                "probe must fail cleanly when legacy systemd (< 254) rejects --expand-environment=no"
            );
            let lines: Vec<String> = fs::read_to_string(&recorded_args)
                .unwrap()
                .lines()
                .map(str::to_string)
                .collect();
            let rec_sep = lines.iter().position(|a| a == "--").unwrap();
            let rec_exp = lines
                .iter()
                .position(|a| a == "--expand-environment=no")
                .unwrap();
            assert!(rec_exp < rec_sep);

            let _ = fs::remove_dir_all(&tmp);
        }
    }

    #[test]
    fn warmup_systemd_scope_probe_is_idempotent() {
        let _env_lock = ENV_TEST_LOCK.lock().unwrap();
        warmup_systemd_scope_probe();
        warmup_systemd_scope_probe();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn direct_command_sets_pdeathsig_and_bwrap_passes_die_with_parent() {
        use std::os::unix::process::ExitStatusExt;

        let tmp =
            std::env::temp_dir().join(format!("orca-sandbox-pdeath-{}", uuid::Uuid::new_v4()));
        let fake_home = tmp.join("home");
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&workdir).unwrap();

        // 1. Verify `bwrap` argv always includes `--die-with-parent` before `--`.
        let bwrap_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Agy,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(PathBuf::from("/usr/bin/bwrap")),
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        let bwrap_argv: Vec<String> = build_bwrap_argv(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &bwrap_spec,
            Some(&fake_home),
        )
        .unwrap()
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        let bwrap_sep = bwrap_argv.iter().position(|a| a == "--").unwrap();
        let dwp_idx = bwrap_argv
            .iter()
            .position(|a| a == "--die-with-parent")
            .expect("bwrap argv must include --die-with-parent");
        assert!(dwp_idx < bwrap_sep);

        let assert_killed_by_pdeathsig = |mut child: std::process::Child, label: &str| {
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                match child.try_wait().unwrap() {
                    Some(status) => {
                        assert_eq!(
                            status.signal(),
                            Some(9),
                            "{label}: expected SIGKILL (9) from PR_SET_PDEATHSIG, got {status:?}"
                        );
                        break;
                    }
                    None => {
                        if Instant::now() >= deadline {
                            let _ = child.kill();
                            let _ = child.wait();
                            panic!(
                                "{label}: child survived spawning thread exit (PR_SET_PDEATHSIG not effective)"
                            );
                        }
                        std::thread::sleep(Duration::from_millis(10));
                    }
                }
            }
        };

        // 2. Direct (non-bwrap) command spawned on a short-lived thread must die immediately with
        //    SIGKILL when its parent thread exits.
        let direct_workdir = workdir.clone();
        let direct_child = std::thread::spawn(move || {
            let mut cmd = build_direct_command(
                Path::new("/usr/bin/sleep"),
                &["30"],
                &direct_workdir,
                HarnessKind::Agy,
                &SandboxConfig::default(),
            );
            cmd.as_std_mut()
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap()
        })
        .join()
        .unwrap();
        assert_killed_by_pdeathsig(direct_child, "direct command");

        // 3. `wrap_command_with_systemd_scope` must preserve PR_SET_PDEATHSIG across the wrapper
        //    (simulated with an exec-in-place wrapper script mirroring `systemd-run --scope`).
        let mock_wrapper = tmp.join("mock-scope-exec");
        fs::write(
            &mock_wrapper,
            "#!/bin/sh\n\
             while [ \"$#\" -gt 0 ]; do\n\
               if [ \"$1\" = \"--\" ]; then\n\
                 shift\n\
                 exec \"$@\"\n\
               fi\n\
               shift\n\
             done\n\
             exit 2\n",
        )
        .unwrap();
        fs::set_permissions(&mock_wrapper, fs::Permissions::from_mode(0o755)).unwrap();

        let wrapped_workdir = workdir.clone();
        let wrapped_child = std::thread::spawn(move || {
            let inner = build_direct_command(
                Path::new("/usr/bin/sleep"),
                &["30"],
                &wrapped_workdir,
                HarnessKind::Codex,
                &SandboxConfig::default(),
            );
            let mut wrapped =
                wrap_command_with_systemd_scope(&mock_wrapper, HarnessKind::Codex, inner);
            wrapped
                .as_std_mut()
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap()
        })
        .join()
        .unwrap();
        assert_killed_by_pdeathsig(wrapped_child, "systemd-scope wrapped command");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn extra_scrub_env_vars_validation_fails_closed() {
        let tmp = std::env::temp_dir().join(format!("orca-sandbox-val-{}", uuid::Uuid::new_v4()));
        let fake_home = tmp.join("home");
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&workdir).unwrap();

        let valid_cfg = SandboxConfig {
            extra_scrub_env_vars: vec![
                "CUSTOM_BRAIN_KEY".to_string(),
                "PROVIDER_2_TOKEN".to_string(),
                "A".repeat(128),
            ],
            ..SandboxConfig::default()
        };
        assert!(valid_cfg.validate().is_ok());

        let too_long = "A".repeat(129);
        for bad in [
            "",
            "   ",
            "lower_case",
            "BAD-NAME",
            "FOO=BAR",
            "HAS SPACE",
            "FOO$BAR",
            " LEADING",
            "TRAILING ",
            too_long.as_str(),
        ] {
            let bad_cfg = SandboxConfig {
                extra_scrub_env_vars: vec!["VALID_KEY".to_string(), bad.to_string()],
                ..SandboxConfig::default()
            };
            let err = bad_cfg.validate().unwrap_err();
            assert!(
                matches!(err, HarnessError::InvalidInput(_)),
                "expected InvalidInput for extra_scrub_env_vars entry '{bad}', got: {err:?}"
            );

            for mode in [WorkerSandboxMode::Off, WorkerSandboxMode::Bwrap] {
                let spec = SandboxSpec {
                    mode,
                    harness: HarnessKind::Claude,
                    job_mode: JobMode::Plan,
                    exec_workdir: workdir.clone(),
                    worktree_path: None,
                    worktree_git_admin_dir: None,
                    bwrap_bin: None,
                    pasta_bin: None,
                    config: bad_cfg.clone(),
                    session_staging_dir: None,
                    empty_history_file: None,
                    agy_conversations_staging_dir: None,
                    agy_ephemeral_masks_dir: None,
                };
                assert!(
                    matches!(
                        build_sandboxed_command_with_home(
                            Path::new("/usr/bin/env"),
                            &[] as &[&str],
                            &spec,
                            Some(&fake_home),
                        ),
                        Err(HarnessError::InvalidInput(_))
                    ),
                    "expected build_sandboxed_command_with_home to fail closed for '{bad}' in {mode:?}"
                );
                assert!(
                    matches!(
                        build_bwrap_argv(
                            Path::new("/usr/bin/env"),
                            &[] as &[&str],
                            &spec,
                            Some(&fake_home),
                        ),
                        Err(HarnessError::InvalidInput(_))
                    ),
                    "expected build_bwrap_argv to fail closed for '{bad}'"
                );
            }
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn multi_provider_env_scrub_plan_and_per_harness_opt_in_matrix() {
        let tmp = std::env::temp_dir().join(format!("orca-sandbox-multi-{}", uuid::Uuid::new_v4()));
        let fake_home = tmp.join("home");
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&workdir).unwrap();

        let _env_lock = ENV_TEST_LOCK.lock().unwrap();
        let _guard = EnvVarGuard::set(&[
            ("GEMINI_API_KEY", "test-gemini-key"),
            ("GOOGLE_API_KEY", "test-google-key"),
            ("ANTHROPIC_API_KEY", "test-anthropic-key"),
            ("OPENAI_API_KEY", "test-openai-key"),
            ("OPENROUTER_API_KEY", "test-openrouter-key"),
            ("OLLAMA_API_KEY", "test-ollama-key"),
            ("ORCA_MULTI_KEY_SECRET", "test-orca-secret"),
            ("CUSTOM_BRAIN_API_KEY", "test-custom-brain-key"),
            ("HARMLESS_KEEP_VAR", "keep-value"),
        ]);

        let all_six_keys = [
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "ANTHROPIC_API_KEY",
            "OPENAI_API_KEY",
            "OPENROUTER_API_KEY",
            "OLLAMA_API_KEY",
        ];

        // 1. Plain `scrub_child_env` and `scrub_std_child_env` strip all 6 keys + ORCA_*.
        let mut tokio_cmd = tokio::process::Command::new("/usr/bin/env");
        scrub_child_env(&mut tokio_cmd);
        let removed_tokio: Vec<String> = tokio_cmd
            .as_std()
            .get_envs()
            .filter(|(_, v)| v.is_none())
            .map(|(k, _)| k.to_string_lossy().into_owned())
            .collect();
        for key in all_six_keys.iter().chain(["ORCA_MULTI_KEY_SECRET"].iter()) {
            assert!(
                removed_tokio.iter().any(|k| k == key),
                "scrub_child_env must remove {key}"
            );
        }
        assert!(!removed_tokio.iter().any(|k| k == "HARMLESS_KEEP_VAR"));

        let mut std_cmd = std::process::Command::new("/usr/bin/env");
        scrub_std_child_env(&mut std_cmd);
        let removed_std: Vec<String> = std_cmd
            .get_envs()
            .filter(|(_, v)| v.is_none())
            .map(|(k, _)| k.to_string_lossy().into_owned())
            .collect();
        for key in all_six_keys.iter().chain(["ORCA_MULTI_KEY_SECRET"].iter()) {
            assert!(
                removed_std.iter().any(|k| k == key),
                "scrub_std_child_env must remove {key}"
            );
        }

        let assert_unique = |keys: &[OsString], label: &str| {
            let mut seen = HashSet::new();
            for k in keys {
                assert!(
                    seen.insert(k.clone()),
                    "{label}: duplicate key {:?} in remove_keys",
                    k
                );
            }
        };

        let bwrap_unsetenv_keys = |harness: HarnessKind, cfg: &SandboxConfig| -> Vec<String> {
            let spec = SandboxSpec {
                mode: WorkerSandboxMode::Bwrap,
                harness,
                job_mode: JobMode::Plan,
                exec_workdir: workdir.clone(),
                worktree_path: None,
                worktree_git_admin_dir: None,
                bwrap_bin: None,
                pasta_bin: None,
                config: cfg.clone(),
                session_staging_dir: None,
                empty_history_file: None,
                agy_conversations_staging_dir: None,
                agy_ephemeral_masks_dir: None,
            };
            let argv: Vec<String> = build_bwrap_argv(
                Path::new("/usr/bin/env"),
                &[] as &[&str],
                &spec,
                Some(&fake_home),
            )
            .unwrap()
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
            argv.windows(2)
                .filter(|w| w[0] == "--unsetenv")
                .map(|w| w[1].clone())
                .collect()
        };

        // 2. Default policy + duplicate `extra_scrub_env_vars` strips everything across all harnesses
        //    and plain children, with strict deduplication.
        let default_with_extra = SandboxConfig {
            extra_scrub_env_vars: vec![
                "CUSTOM_BRAIN_API_KEY".to_string(),
                "CUSTOM_BRAIN_API_KEY".to_string(),
                "OPENAI_API_KEY".to_string(),
            ],
            ..SandboxConfig::default()
        };
        for harness in [
            Some(HarnessKind::Agy),
            Some(HarnessKind::Claude),
            Some(HarnessKind::Codex),
            None,
        ] {
            let plan = resolve_harness_env_plan(harness, &default_with_extra);
            assert_unique(&plan.remove_keys, "default_with_extra");
            assert!(plan.inject_gemini_api_key.is_none());
            for key in all_six_keys
                .iter()
                .chain(["ORCA_MULTI_KEY_SECRET", "CUSTOM_BRAIN_API_KEY"].iter())
            {
                assert!(
                    plan.remove_keys.contains(&OsString::from(key)),
                    "default policy must strip {key} for {harness:?}"
                );
            }
            if let Some(h) = harness {
                let unset = bwrap_unsetenv_keys(h, &default_with_extra);
                for key in all_six_keys
                    .iter()
                    .chain(["ORCA_MULTI_KEY_SECRET", "CUSTOM_BRAIN_API_KEY"].iter())
                {
                    assert!(
                        unset.iter().any(|k| k == key),
                        "bwrap --unsetenv must strip {key} for {h:?}"
                    );
                }
            }
        }

        // 3. `claude_pass_anthropic_api_key = true`: passes `ANTHROPIC_API_KEY` ONLY to `Claude`
        //    (even when also listed in `extra_scrub_env_vars`), still strips all other keys, and
        //    NEVER passes `ANTHROPIC_API_KEY` to `Agy`, `Codex`, or plain children.
        let claude_opt_in = SandboxConfig {
            claude_pass_anthropic_api_key: true,
            extra_scrub_env_vars: vec![
                "ANTHROPIC_API_KEY".to_string(),
                "CUSTOM_BRAIN_API_KEY".to_string(),
            ],
            ..SandboxConfig::default()
        };
        let claude_plan = resolve_harness_env_plan(Some(HarnessKind::Claude), &claude_opt_in);
        assert_unique(&claude_plan.remove_keys, "claude_opt_in");
        assert!(
            !claude_plan
                .remove_keys
                .contains(&OsString::from("ANTHROPIC_API_KEY")),
            "claude opt-in must preserve ANTHROPIC_API_KEY for Claude"
        );
        let claude_unset = bwrap_unsetenv_keys(HarnessKind::Claude, &claude_opt_in);
        assert!(!claude_unset.iter().any(|k| k == "ANTHROPIC_API_KEY"));
        for key in [
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "OPENAI_API_KEY",
            "OPENROUTER_API_KEY",
            "OLLAMA_API_KEY",
            "ORCA_MULTI_KEY_SECRET",
            "CUSTOM_BRAIN_API_KEY",
        ] {
            assert!(
                claude_plan.remove_keys.contains(&OsString::from(key)),
                "claude opt-in must still strip {key}"
            );
            assert!(
                claude_unset.iter().any(|k| k == key),
                "claude opt-in bwrap --unsetenv must still strip {key}"
            );
        }
        for other in [Some(HarnessKind::Agy), Some(HarnessKind::Codex), None] {
            let plan = resolve_harness_env_plan(other, &claude_opt_in);
            assert_unique(&plan.remove_keys, "claude_opt_in_other");
            assert!(
                plan.remove_keys
                    .contains(&OsString::from("ANTHROPIC_API_KEY")),
                "claude_pass_anthropic_api_key must NEVER pass ANTHROPIC_API_KEY to {other:?}"
            );
            if let Some(h) = other {
                let unset = bwrap_unsetenv_keys(h, &claude_opt_in);
                assert!(unset.iter().any(|k| k == "ANTHROPIC_API_KEY"));
            }
        }

        // 4. `codex_pass_openai_api_key = true`: passes `OPENAI_API_KEY` ONLY to `Codex`
        //    (even when also listed in `extra_scrub_env_vars`), still strips all other keys, and
        //    NEVER passes `OPENAI_API_KEY` to `Agy`, `Claude`, or plain children.
        let codex_opt_in = SandboxConfig {
            codex_pass_openai_api_key: true,
            extra_scrub_env_vars: vec![
                "OPENAI_API_KEY".to_string(),
                "CUSTOM_BRAIN_API_KEY".to_string(),
            ],
            ..SandboxConfig::default()
        };
        let codex_plan = resolve_harness_env_plan(Some(HarnessKind::Codex), &codex_opt_in);
        assert_unique(&codex_plan.remove_keys, "codex_opt_in");
        assert!(
            !codex_plan
                .remove_keys
                .contains(&OsString::from("OPENAI_API_KEY")),
            "codex opt-in must preserve OPENAI_API_KEY for Codex"
        );
        let codex_unset = bwrap_unsetenv_keys(HarnessKind::Codex, &codex_opt_in);
        assert!(!codex_unset.iter().any(|k| k == "OPENAI_API_KEY"));
        for key in [
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "ANTHROPIC_API_KEY",
            "OPENROUTER_API_KEY",
            "OLLAMA_API_KEY",
            "ORCA_MULTI_KEY_SECRET",
            "CUSTOM_BRAIN_API_KEY",
        ] {
            assert!(
                codex_plan.remove_keys.contains(&OsString::from(key)),
                "codex opt-in must still strip {key}"
            );
            assert!(
                codex_unset.iter().any(|k| k == key),
                "codex opt-in bwrap --unsetenv must still strip {key}"
            );
        }
        for other in [Some(HarnessKind::Agy), Some(HarnessKind::Claude), None] {
            let plan = resolve_harness_env_plan(other, &codex_opt_in);
            assert_unique(&plan.remove_keys, "codex_opt_in_other");
            assert!(
                plan.remove_keys.contains(&OsString::from("OPENAI_API_KEY")),
                "codex_pass_openai_api_key must NEVER pass OPENAI_API_KEY to {other:?}"
            );
            if let Some(h) = other {
                let unset = bwrap_unsetenv_keys(h, &codex_opt_in);
                assert!(unset.iter().any(|k| k == "OPENAI_API_KEY"));
            }
        }

        // 5. `agy_pass_gemini_api_key = true` also exempts `GEMINI_API_KEY` from
        //    `extra_scrub_env_vars` ONLY for `Agy`.
        let agy_opt_in = SandboxConfig {
            agy_pass_gemini_api_key: true,
            extra_scrub_env_vars: vec![
                "GEMINI_API_KEY".to_string(),
                "CUSTOM_BRAIN_API_KEY".to_string(),
            ],
            ..SandboxConfig::default()
        };
        let agy_plan = resolve_harness_env_plan(Some(HarnessKind::Agy), &agy_opt_in);
        assert!(!agy_plan
            .remove_keys
            .contains(&OsString::from("GEMINI_API_KEY")));
        assert!(agy_plan
            .remove_keys
            .contains(&OsString::from("CUSTOM_BRAIN_API_KEY")));
        assert!(
            resolve_harness_env_plan(Some(HarnessKind::Claude), &agy_opt_in)
                .remove_keys
                .contains(&OsString::from("GEMINI_API_KEY"))
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    /// Spawn-inside-guard non-bwrap `Off` mode + plain `scrub_child_env` verification (runs in
    /// both sandboxed CI and host): proves all 6 provider keys, `ORCA_*`, and custom
    /// `extra_scrub_env_vars` are absent inside live spawned child processes by default, while
    /// per-harness opt-in flags pass ONLY their own key to their own harness.
    #[tokio::test]
    async fn off_mode_env_scrub_strips_all_provider_keys_orca_and_extra_vars() {
        let tmp = std::env::temp_dir().join(format!("orca-sandbox-off-{}", uuid::Uuid::new_v4()));
        let fake_home = tmp.join("home");
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&workdir).unwrap();

        let secrets = [
            ("GEMINI_API_KEY", "off-secret-gemini"),
            ("GOOGLE_API_KEY", "off-secret-google"),
            ("ANTHROPIC_API_KEY", "off-secret-anthropic"),
            ("OPENAI_API_KEY", "off-secret-openai"),
            ("OPENROUTER_API_KEY", "off-secret-openrouter"),
            ("OLLAMA_API_KEY", "off-secret-ollama"),
            ("ORCA_OFF_MULTI_SECRET", "off-secret-orca"),
            ("CUSTOM_BRAIN_OFF_KEY", "off-secret-custom-brain"),
        ];

        let mk_off_spec = |harness, config| SandboxSpec {
            mode: WorkerSandboxMode::Off,
            harness,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: None,
            pasta_bin: None,
            config,
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };

        let (
            plain_child,
            default_children,
            claude_optin_claude,
            claude_optin_agy,
            claude_optin_codex,
            codex_optin_codex,
            codex_optin_agy,
            codex_optin_claude,
        ) = {
            let _env_lock = ENV_TEST_LOCK.lock().unwrap();
            let mut env_pairs: Vec<(&str, &str)> = secrets.to_vec();
            env_pairs.push(("HARMLESS_OFF_VAR", "visible-to-child"));
            let _guard = EnvVarGuard::set(&env_pairs);

            let mut plain_cmd = tokio::process::Command::new("/usr/bin/env");
            plain_cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
            scrub_child_env(&mut plain_cmd);
            let plain_child = plain_cmd.spawn().unwrap();

            let spawn_off = |harness, cfg| {
                let mut cmd = build_sandboxed_command_with_home(
                    Path::new("/usr/bin/env"),
                    &[] as &[&str],
                    &mk_off_spec(harness, cfg),
                    Some(&fake_home),
                )
                .unwrap();
                cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
                cmd.spawn().unwrap()
            };

            let default_cfg = SandboxConfig {
                extra_scrub_env_vars: vec!["CUSTOM_BRAIN_OFF_KEY".to_string()],
                ..SandboxConfig::default()
            };
            let default_children = [
                (
                    HarnessKind::Agy,
                    spawn_off(HarnessKind::Agy, default_cfg.clone()),
                ),
                (
                    HarnessKind::Claude,
                    spawn_off(HarnessKind::Claude, default_cfg.clone()),
                ),
                (
                    HarnessKind::Codex,
                    spawn_off(HarnessKind::Codex, default_cfg),
                ),
            ];

            let claude_optin_cfg = SandboxConfig {
                claude_pass_anthropic_api_key: true,
                extra_scrub_env_vars: vec!["CUSTOM_BRAIN_OFF_KEY".to_string()],
                ..SandboxConfig::default()
            };
            let claude_optin_claude = spawn_off(HarnessKind::Claude, claude_optin_cfg.clone());
            let claude_optin_agy = spawn_off(HarnessKind::Agy, claude_optin_cfg.clone());
            let claude_optin_codex = spawn_off(HarnessKind::Codex, claude_optin_cfg);

            let codex_optin_cfg = SandboxConfig {
                codex_pass_openai_api_key: true,
                extra_scrub_env_vars: vec!["CUSTOM_BRAIN_OFF_KEY".to_string()],
                ..SandboxConfig::default()
            };
            let codex_optin_codex = spawn_off(HarnessKind::Codex, codex_optin_cfg.clone());
            let codex_optin_agy = spawn_off(HarnessKind::Agy, codex_optin_cfg.clone());
            let codex_optin_claude = spawn_off(HarnessKind::Claude, codex_optin_cfg);

            (
                plain_child,
                default_children,
                claude_optin_claude,
                claude_optin_agy,
                claude_optin_codex,
                codex_optin_codex,
                codex_optin_agy,
                codex_optin_claude,
            )
        };

        // 1. Plain `scrub_child_env` child sees HARMLESS_OFF_VAR and NONE of the 6 keys / ORCA_*.
        let plain_out = plain_child.wait_with_output().await.unwrap();
        assert!(plain_out.status.success());
        let plain_stdout = String::from_utf8_lossy(&plain_out.stdout);
        assert!(plain_stdout.contains("HARMLESS_OFF_VAR=visible-to-child"));
        for (key, val) in &secrets[..7] {
            assert!(
                !plain_stdout.contains(&format!("{key}=")),
                "plain scrub_child_env leaked {key}"
            );
            assert!(
                !plain_stdout.contains(val),
                "plain scrub_child_env leaked value for {key}"
            );
        }

        // 2. Default Off-mode harness spawns strip ALL 6 keys + ORCA_* + custom extra_scrub_env_vars.
        for (harness, child) in default_children {
            let out = child.wait_with_output().await.unwrap();
            assert!(out.status.success());
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(stdout.contains("HARMLESS_OFF_VAR=visible-to-child"));
            for (key, val) in &secrets {
                assert!(
                    !stdout.contains(&format!("{key}=")),
                    "default Off mode for {harness:?} leaked {key}"
                );
                assert!(
                    !stdout.contains(val),
                    "default Off mode for {harness:?} leaked value for {key}"
                );
            }
        }

        // 3. `claude_pass_anthropic_api_key = true` passes ONLY ANTHROPIC_API_KEY to Claude.
        let co_claude_stdout =
            String::from_utf8_lossy(&claude_optin_claude.wait_with_output().await.unwrap().stdout)
                .into_owned();
        assert!(co_claude_stdout.contains("ANTHROPIC_API_KEY=off-secret-anthropic"));
        for (key, val) in &secrets {
            if *key != "ANTHROPIC_API_KEY" {
                assert!(!co_claude_stdout.contains(&format!("{key}=")));
                assert!(!co_claude_stdout.contains(val));
            }
        }
        for (label, child) in [("agy", claude_optin_agy), ("codex", claude_optin_codex)] {
            let stdout = String::from_utf8_lossy(&child.wait_with_output().await.unwrap().stdout)
                .into_owned();
            for (key, val) in &secrets {
                assert!(
                    !stdout.contains(&format!("{key}=")),
                    "claude_pass_anthropic_api_key leaked {key} to {label}"
                );
                assert!(!stdout.contains(val));
            }
        }

        // 4. `codex_pass_openai_api_key = true` passes ONLY OPENAI_API_KEY to Codex.
        let xo_codex_stdout =
            String::from_utf8_lossy(&codex_optin_codex.wait_with_output().await.unwrap().stdout)
                .into_owned();
        assert!(xo_codex_stdout.contains("OPENAI_API_KEY=off-secret-openai"));
        for (key, val) in &secrets {
            if *key != "OPENAI_API_KEY" {
                assert!(!xo_codex_stdout.contains(&format!("{key}=")));
                assert!(!xo_codex_stdout.contains(val));
            }
        }
        for (label, child) in [("agy", codex_optin_agy), ("claude", codex_optin_claude)] {
            let stdout = String::from_utf8_lossy(&child.wait_with_output().await.unwrap().stdout)
                .into_owned();
            for (key, val) in &secrets {
                assert!(
                    !stdout.contains(&format!("{key}=")),
                    "codex_pass_openai_api_key leaked {key} to {label}"
                );
                assert!(!stdout.contains(val));
            }
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn claude_and_codex_bwrap_argv_ro_binds_config_and_hooks_and_skips_symlinks() {
        let fake_home =
            std::env::temp_dir().join(format!("orca-sandbox-cc-argv-{}", uuid::Uuid::new_v4()));
        let workdir = fake_home.join("Work").join("proj");
        let claude_dir = fake_home.join(".claude");
        let claude_hooks = claude_dir.join("hooks");
        let claude_plugins = claude_dir.join("plugins");
        let claude_agents = claude_dir.join("agents");
        let claude_commands = claude_dir.join("commands");
        let claude_skills = claude_dir.join("skills");
        let claude_projects = claude_dir.join("projects");
        let claude_sessions = claude_dir.join("sessions");
        let claude_plans = claude_dir.join("plans");
        let claude_history = claude_dir.join("history.jsonl");
        let claude_json = fake_home.join(".claude.json");
        let codex_dir = fake_home.join(".codex");
        let codex_hooks = codex_dir.join("hooks");
        let codex_skills = codex_dir.join("skills");
        let codex_sessions = codex_dir.join("sessions");
        let codex_archived = codex_dir.join("archived_sessions");
        let codex_history = codex_dir.join("history.jsonl");
        fs::create_dir_all(&workdir).unwrap();
        for dir in [
            &claude_hooks,
            &claude_plugins,
            &claude_agents,
            &claude_commands,
            &claude_skills,
            &claude_projects,
            &claude_sessions,
            &claude_plans,
            &codex_hooks,
            &codex_skills,
            &codex_sessions,
            &codex_archived,
        ] {
            fs::create_dir_all(dir).unwrap();
        }
        fs::write(&claude_json, "{\"mcpServers\":{}}\n").unwrap();
        fs::write(&claude_history, "{\"display\":\"secret\"}\n").unwrap();
        fs::write(&codex_history, "{\"text\":\"secret\"}\n").unwrap();

        let claude_settings = claude_dir.join("settings.json");
        let claude_local = claude_dir.join("settings.local.json");
        let claude_md = claude_dir.join("CLAUDE.md");
        let codex_config = codex_dir.join("config.toml");
        let codex_hooks_json = codex_dir.join("hooks.json");

        fs::write(&claude_settings, "{}\n").unwrap();
        fs::write(&claude_local, "{}\n").unwrap();
        fs::write(&claude_md, "# instructions\n").unwrap();
        fs::write(&codex_config, "model = \"o3\"\n").unwrap();
        fs::write(&codex_hooks_json, "{}\n").unwrap();

        let claude_staging = SessionStaging::prepare_with_home(
            HarnessKind::Claude,
            "cc-argv-claude",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let codex_staging = SessionStaging::prepare_with_home(
            HarnessKind::Codex,
            "cc-argv-codex",
            None,
            Some(&fake_home),
        )
        .unwrap();

        let to_strs = |v: Vec<OsString>| -> Vec<String> {
            v.into_iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect()
        };

        let claude_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Claude,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: None,
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: Some(claude_staging.session_dir().to_path_buf()),
            empty_history_file: Some(claude_staging.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        let codex_spec = SandboxSpec {
            harness: HarnessKind::Codex,
            session_staging_dir: Some(codex_staging.session_dir().to_path_buf()),
            empty_history_file: Some(codex_staging.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
            ..claude_spec.clone()
        };

        let claude_dir_str = claude_dir.to_string_lossy().into_owned();
        let claude_json_str = claude_json.to_string_lossy().into_owned();
        let claude_projects_str = claude_projects.to_string_lossy().into_owned();
        let claude_sessions_str = claude_sessions.to_string_lossy().into_owned();
        let claude_plans_str = claude_plans.to_string_lossy().into_owned();
        let claude_history_str = claude_history.to_string_lossy().into_owned();
        let claude_stage_str = claude_staging.session_dir().to_string_lossy().into_owned();
        let claude_empty_hist_str = claude_staging
            .empty_history_file()
            .to_string_lossy()
            .into_owned();
        let codex_dir_str = codex_dir.to_string_lossy().into_owned();
        let codex_sessions_str = codex_sessions.to_string_lossy().into_owned();
        let codex_archived_str = codex_archived.to_string_lossy().into_owned();
        let codex_history_str = codex_history.to_string_lossy().into_owned();
        let codex_stage_str = codex_staging.session_dir().to_string_lossy().into_owned();
        let codex_empty_hist_str = codex_staging
            .empty_history_file()
            .to_string_lossy()
            .into_owned();

        // 1. `--tmp-overlay` mode: ephemeral overlay on config dirs, `--tmpfs` on
        //    `~/.claude/sessions` & state subdirs, staging `--bind` on `projects`/`sessions`
        //    (NEVER direct host `--bind`), empty history `--bind`, and strictly `--ro-bind` on
        //    `~/.claude.json`.
        let claude_overlay_argv = to_strs(
            build_bwrap_argv_with_tmp_overlay(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &claude_spec,
                Some(&fake_home),
                true,
            )
            .unwrap(),
        );
        let claude_ov_idx = claude_overlay_argv
            .windows(4)
            .position(|w| {
                w == [
                    "--overlay-src",
                    claude_dir_str.as_str(),
                    "--tmp-overlay",
                    claude_dir_str.as_str(),
                ]
            })
            .expect("expected --overlay-src/--tmp-overlay on ~/.claude");
        assert!(
            !claude_overlay_argv
                .windows(3)
                .any(|w| w == ["--bind", &claude_dir_str, &claude_dir_str]),
            "~/.claude must not be bound RW in --tmp-overlay mode"
        );
        let sess_tmpfs_idx = claude_overlay_argv
            .windows(2)
            .position(|w| w == ["--tmpfs", &claude_sessions_str])
            .expect("expected --tmpfs ~/.claude/sessions");
        assert!(sess_tmpfs_idx > claude_ov_idx);
        assert!(claude_overlay_argv
            .windows(2)
            .any(|w| w == ["--tmpfs", &claude_plans_str]));
        assert!(claude_overlay_argv
            .windows(3)
            .any(|w| w == ["--bind", &claude_empty_hist_str, &claude_history_str]));
        let proj_stage_idx = claude_overlay_argv
            .windows(3)
            .position(|w| w == ["--bind", &claude_stage_str, &claude_projects_str])
            .expect("expected staging --bind for ~/.claude/projects");
        assert!(proj_stage_idx > claude_ov_idx);
        assert!(
            !claude_overlay_argv.windows(3).any(|w| w
                == ["--bind", &claude_projects_str, &claude_projects_str]
                || w == ["--bind", &claude_sessions_str, &claude_sessions_str]),
            "host ~/.claude/projects and ~/.claude/sessions must NEVER be bound directly"
        );
        assert!(
            claude_overlay_argv
                .windows(3)
                .any(|w| w == ["--ro-bind", &claude_json_str, &claude_json_str]),
            "expected strict --ro-bind for ~/.claude.json"
        );
        assert!(
            !claude_overlay_argv
                .windows(3)
                .any(|w| w == ["--bind", &claude_json_str, &claude_json_str]),
            "~/.claude.json must NEVER be bound read-write"
        );

        let codex_overlay_argv = to_strs(
            build_bwrap_argv_with_tmp_overlay(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &codex_spec,
                Some(&fake_home),
                true,
            )
            .unwrap(),
        );
        let codex_ov_idx = codex_overlay_argv
            .windows(4)
            .position(|w| {
                w == [
                    "--overlay-src",
                    codex_dir_str.as_str(),
                    "--tmp-overlay",
                    codex_dir_str.as_str(),
                ]
            })
            .expect("expected --overlay-src/--tmp-overlay on ~/.codex");
        let codex_sess_idx = codex_overlay_argv
            .windows(3)
            .position(|w| w == ["--bind", &codex_stage_str, &codex_sessions_str])
            .expect("expected staging --bind for ~/.codex/sessions");
        assert!(codex_sess_idx > codex_ov_idx);
        assert!(!codex_overlay_argv
            .windows(3)
            .any(|w| w == ["--bind", &codex_sessions_str, &codex_sessions_str]));
        assert!(codex_overlay_argv
            .windows(2)
            .any(|w| w == ["--tmpfs", &codex_archived_str]));
        assert!(codex_overlay_argv
            .windows(3)
            .any(|w| w == ["--bind", &codex_empty_hist_str, &codex_history_str]));

        // 2. Legacy fallback (`use_tmp_overlay = false`): `--bind` + expanded `--ro-bind` overlays
        //    (including Claude `plugins`, `agents`, `commands`, `skills` and Codex `skills`),
        //    `~/.claude.json` STILL strictly `--ro-bind`, AND full `--tmpfs`/staging quarantine!
        let claude_fallback_argv = to_strs(
            build_bwrap_argv_with_tmp_overlay(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &claude_spec,
                Some(&fake_home),
                false,
            )
            .unwrap(),
        );
        let claude_rw_idx = claude_fallback_argv
            .windows(3)
            .position(|w| w == ["--bind", &claude_dir_str, &claude_dir_str])
            .expect("expected fallback --bind ~/.claude ~/.claude");
        for ro_path in [
            &claude_settings,
            &claude_local,
            &claude_md,
            &claude_hooks,
            &claude_plugins,
            &claude_agents,
            &claude_commands,
            &claude_skills,
        ] {
            let s = ro_path.to_string_lossy().into_owned();
            let ro_idx = claude_fallback_argv
                .windows(3)
                .position(|w| w == ["--ro-bind", &s, &s])
                .unwrap_or_else(|| panic!("missing fallback --ro-bind for {s}"));
            assert!(
                ro_idx > claude_rw_idx,
                "--ro-bind {s} ({ro_idx}) MUST appear AFTER --bind ~/.claude ({claude_rw_idx})"
            );
        }
        assert!(claude_fallback_argv
            .windows(2)
            .any(|w| w == ["--tmpfs", &claude_sessions_str]));
        assert!(claude_fallback_argv
            .windows(3)
            .any(|w| w == ["--bind", &claude_stage_str, &claude_projects_str]));
        assert!(
            claude_fallback_argv
                .windows(3)
                .any(|w| w == ["--ro-bind", &claude_json_str, &claude_json_str]),
            "fallback mode must also strictly --ro-bind ~/.claude.json"
        );
        assert!(
            !claude_fallback_argv
                .windows(3)
                .any(|w| w == ["--bind", &claude_json_str, &claude_json_str]),
            "fallback mode must NEVER bind ~/.claude.json RW"
        );

        let codex_fallback_argv = to_strs(
            build_bwrap_argv_with_tmp_overlay(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &codex_spec,
                Some(&fake_home),
                false,
            )
            .unwrap(),
        );
        let codex_rw_idx = codex_fallback_argv
            .windows(3)
            .position(|w| w == ["--bind", &codex_dir_str, &codex_dir_str])
            .expect("expected fallback --bind ~/.codex ~/.codex");
        for ro_path in [
            &codex_config,
            &codex_hooks_json,
            &codex_hooks,
            &codex_skills,
        ] {
            let s = ro_path.to_string_lossy().into_owned();
            let ro_idx = codex_fallback_argv
                .windows(3)
                .position(|w| w == ["--ro-bind", &s, &s])
                .unwrap_or_else(|| panic!("missing fallback --ro-bind for {s}"));
            assert!(
                ro_idx > codex_rw_idx,
                "--ro-bind {s} ({ro_idx}) MUST appear AFTER --bind ~/.codex ({codex_rw_idx})"
            );
        }
        assert!(codex_fallback_argv
            .windows(3)
            .any(|w| w == ["--bind", &codex_stage_str, &codex_sessions_str]));

        // 3. Symlinked settings/config/hooks MUST be skipped cleanly, while symlinked session
        //    dirs (`~/.claude/projects`, `~/.codex/sessions`) MUST fail closed!
        #[cfg(unix)]
        {
            let decoy_file = fake_home.join("decoy.txt");
            let decoy_dir = fake_home.join("decoy-dir");
            fs::write(&decoy_file, "decoy\n").unwrap();
            fs::create_dir_all(&decoy_dir).unwrap();
            fs::remove_file(&claude_settings).unwrap();
            fs::remove_dir(&claude_hooks).unwrap();
            fs::remove_file(&claude_json).unwrap();
            fs::remove_file(&codex_config).unwrap();
            std::os::unix::fs::symlink(&decoy_file, &claude_settings).unwrap();
            std::os::unix::fs::symlink(&decoy_dir, &claude_hooks).unwrap();
            std::os::unix::fs::symlink(&decoy_file, &claude_json).unwrap();
            std::os::unix::fs::symlink(&decoy_file, &codex_config).unwrap();

            let claude_sym_fallback = to_strs(
                build_bwrap_argv_with_tmp_overlay(
                    Path::new("/usr/bin/true"),
                    &[] as &[&str],
                    &claude_spec,
                    Some(&fake_home),
                    false,
                )
                .unwrap(),
            );
            for skipped in [&claude_settings, &claude_hooks, &claude_json] {
                let s = skipped.to_string_lossy().into_owned();
                assert!(
                    !claude_sym_fallback
                        .windows(3)
                        .any(|w| w == ["--ro-bind", &s, &s]),
                    "symlinked {s} must not be --ro-bind mounted"
                );
            }

            let codex_sym_fallback = to_strs(
                build_bwrap_argv_with_tmp_overlay(
                    Path::new("/usr/bin/true"),
                    &[] as &[&str],
                    &codex_spec,
                    Some(&fake_home),
                    false,
                )
                .unwrap(),
            );
            let codex_cfg_str = codex_config.to_string_lossy().into_owned();
            assert!(
                !codex_sym_fallback
                    .windows(3)
                    .any(|w| w == ["--ro-bind", &codex_cfg_str, &codex_cfg_str]),
                "symlinked ~/.codex/config.toml must not be --ro-bind mounted"
            );

            fs::remove_dir(&claude_projects).unwrap();
            fs::remove_dir(&codex_sessions).unwrap();
            std::os::unix::fs::symlink(&decoy_dir, &claude_projects).unwrap();
            std::os::unix::fs::symlink(&decoy_dir, &codex_sessions).unwrap();

            for use_overlay in [false, true] {
                let c_err = build_bwrap_argv_with_tmp_overlay(
                    Path::new("/usr/bin/true"),
                    &[] as &[&str],
                    &claude_spec,
                    Some(&fake_home),
                    use_overlay,
                )
                .unwrap_err();
                assert!(
                    matches!(c_err, HarnessError::InvalidInput(_))
                        && c_err.to_string().contains("symlinked harness path"),
                    "symlinked ~/.claude/projects must fail closed (overlay={use_overlay}), got: {c_err:?}"
                );

                let x_err = build_bwrap_argv_with_tmp_overlay(
                    Path::new("/usr/bin/true"),
                    &[] as &[&str],
                    &codex_spec,
                    Some(&fake_home),
                    use_overlay,
                )
                .unwrap_err();
                assert!(
                    matches!(x_err, HarnessError::InvalidInput(_))
                        && x_err.to_string().contains("symlinked harness path"),
                    "symlinked ~/.codex/sessions must fail closed (overlay={use_overlay}), got: {x_err:?}"
                );
            }
        }

        drop(claude_staging);
        drop(codex_staging);
        let _ = fs::remove_dir_all(&fake_home);
    }

    #[tokio::test]
    async fn bwrap_claude_and_codex_configs_and_hooks_are_read_only_and_cannot_be_tampered() {
        let Some(bwrap) = host_bwrap_or_skip() else {
            return;
        };
        let raw_home =
            std::env::temp_dir().join(format!("orca-sandbox-cc-live-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&raw_home).unwrap();
        let fake_home = fs::canonicalize(&raw_home).unwrap();
        let workdir = fake_home.join("Work").join("proj");
        let claude_dir = fake_home.join(".claude");
        let claude_hooks = claude_dir.join("hooks");
        let claude_projects = claude_dir.join("projects");
        let claude_sessions = claude_dir.join("sessions");
        let claude_json = fake_home.join(".claude.json");
        let codex_dir = fake_home.join(".codex");
        let codex_hooks = codex_dir.join("hooks");
        let codex_sessions = codex_dir.join("sessions");
        let gemini_dir = fake_home.join(".gemini");
        let agy_dir = gemini_dir.join("antigravity-cli");
        let agy_brain = agy_dir.join("brain");

        fs::create_dir_all(&workdir).unwrap();
        fs::create_dir_all(&claude_hooks).unwrap();
        fs::create_dir_all(&claude_projects).unwrap();
        fs::create_dir_all(&claude_sessions).unwrap();
        fs::create_dir_all(&codex_hooks).unwrap();
        fs::create_dir_all(&codex_sessions).unwrap();
        fs::create_dir_all(&agy_brain).unwrap();

        let claude_settings = claude_dir.join("settings.json");
        let claude_local = claude_dir.join("settings.local.json");
        let claude_existing_hook = claude_hooks.join("existing.sh");
        let claude_orig = r#"{"hooks":{}}"#;
        let claude_hook_orig = "#!/bin/sh\nexit 0\n";
        let claude_json_orig = r#"{"mcpServers":{}}"#;
        fs::write(&claude_settings, claude_orig).unwrap();
        fs::write(&claude_existing_hook, claude_hook_orig).unwrap();
        fs::write(&claude_json, claude_json_orig).unwrap();
        // Deliberately leave `claude_local` (`~/.claude/settings.local.json`) nonexistent on host!

        let codex_config = codex_dir.join("config.toml");
        let codex_orig = "model = \"o3\"\n";
        fs::write(&codex_config, codex_orig).unwrap();

        let agy_settings = agy_dir.join("settings.json");
        let agy_orig = r#"{"modelProvider":"antigravity"}"#;
        fs::write(&agy_settings, agy_orig).unwrap();

        let claude_staging = SessionStaging::prepare_with_home(
            HarnessKind::Claude,
            "cc-live-claude",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let codex_staging = SessionStaging::prepare_with_home(
            HarnessKind::Codex,
            "cc-live-codex",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let agy_staging = SessionStaging::prepare_with_home(
            HarnessKind::Agy,
            "cc-live-agy",
            None,
            Some(&fake_home),
        )
        .unwrap();

        let claude_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Claude,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(bwrap.clone()),
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: Some(claude_staging.session_dir().to_path_buf()),
            empty_history_file: Some(claude_staging.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        let codex_spec = SandboxSpec {
            harness: HarnessKind::Codex,
            session_staging_dir: Some(codex_staging.session_dir().to_path_buf()),
            empty_history_file: Some(codex_staging.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
            ..claude_spec.clone()
        };
        let agy_spec = SandboxSpec {
            harness: HarnessKind::Agy,
            session_staging_dir: Some(agy_staging.session_dir().to_path_buf()),
            empty_history_file: Some(agy_staging.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: agy_staging
                .agy_conversations_dir()
                .map(Path::to_path_buf),
            agy_ephemeral_masks_dir: agy_staging.agy_ephemeral_masks_dir().map(Path::to_path_buf),
            ..claude_spec.clone()
        };

        let payload = workdir.join("payload.txt");
        fs::write(&payload, "pwned\n").unwrap();

        // (e) Writing session transcript files inside `~/.claude/projects/`, `~/.codex/sessions/`,
        //     and `~/.gemini/antigravity-cli/brain/` lands in private staging (NEVER directly on
        //     host), while `~/.claude/sessions/` writes are ephemeral tmpfs and disappear!
        let claude_proj_transcript = claude_projects.join("transcript.jsonl");
        let claude_sess_transcript = claude_sessions.join("session.json");
        let codex_sess_transcript = codex_sessions.join("session.jsonl");
        let agy_brain_transcript = agy_brain.join("transcript.jsonl");

        for (spec, path, staged_expected) in [
            (
                &claude_spec,
                &claude_proj_transcript,
                Some(claude_staging.session_dir().join("transcript.jsonl")),
            ),
            (&claude_spec, &claude_sess_transcript, None),
            (
                &codex_spec,
                &codex_sess_transcript,
                Some(codex_staging.session_dir().join("session.jsonl")),
            ),
            (
                &agy_spec,
                &agy_brain_transcript,
                Some(agy_staging.session_dir().join("transcript.jsonl")),
            ),
        ] {
            let out = build_sandboxed_command_with_home(
                Path::new("/usr/bin/touch"),
                &[path],
                spec,
                Some(&fake_home),
            )
            .unwrap()
            .output()
            .await
            .unwrap();
            assert!(
                out.status.success(),
                "quarantined session path {} must be writable inside sandbox: {}",
                path.display(),
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(
                !path.exists(),
                "host session path {} must NEVER be written directly before commit",
                path.display()
            );
            if let Some(staged_path) = staged_expected {
                assert!(
                    staged_path.is_file(),
                    "expected staged write at {}",
                    staged_path.display()
                );
            }
        }

        // (a) Tampering with EXISTING `~/.claude/settings.json`, `~/.claude/hooks/existing.sh`,
        //     `~/.codex/config.toml`, and `~/.gemini/antigravity-cli/settings.json` NEVER persists!
        for (spec, target, expected_body) in [
            (&claude_spec, &claude_settings, claude_orig),
            (&claude_spec, &claude_existing_hook, claude_hook_orig),
            (&codex_spec, &codex_config, codex_orig),
            (&agy_spec, &agy_settings, agy_orig),
        ] {
            let overwrite = build_sandboxed_command_with_home(
                Path::new("/usr/bin/cp"),
                &[payload.as_os_str(), target.as_os_str()],
                spec,
                Some(&fake_home),
            )
            .unwrap()
            .stdin(Stdio::null())
            .output()
            .await
            .unwrap();
            if bwrap_supports_tmp_overlay() {
                assert!(
                    overwrite.status.success(),
                    "tmp-overlay overwrite of {} should succeed ephemerally inside sandbox: {}",
                    target.display(),
                    String::from_utf8_lossy(&overwrite.stderr)
                );
            } else {
                assert!(
                    !overwrite.status.success(),
                    "fallback mode MUST fail overwriting {}",
                    target.display()
                );
            }
            assert_eq!(
                fs::read_to_string(target).unwrap(),
                expected_body,
                "tampering with existing {} MUST NEVER persist to host",
                target.display()
            );
        }

        // (c) `mv ~/.gemini/antigravity-cli ~/.gemini/antigravity-cli.orig` NEVER mutates host!
        let agy_moved = gemini_dir.join("antigravity-cli.orig");
        let mv_agy = build_sandboxed_command_with_home(
            Path::new("/usr/bin/mv"),
            &[agy_dir.as_os_str(), agy_moved.as_os_str()],
            &agy_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        if !bwrap_supports_tmp_overlay() {
            assert!(
                !mv_agy.status.success(),
                "fallback mode MUST fail mv ~/.gemini/antigravity-cli with EBUSY"
            );
        }
        assert!(
            agy_dir.is_dir(),
            "host ~/.gemini/antigravity-cli must remain intact"
        );
        assert!(
            !agy_moved.exists(),
            "host ~/.gemini/antigravity-cli.orig must not exist"
        );
        assert_eq!(fs::read_to_string(&agy_settings).unwrap(), agy_orig);

        // (d) Writing `~/.claude.json` fails with `EROFS` and NEVER mutates host!
        let overwrite_cj = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cp"),
            &[payload.as_os_str(), claude_json.as_os_str()],
            &claude_spec,
            Some(&fake_home),
        )
        .unwrap()
        .stdin(Stdio::null())
        .output()
        .await
        .unwrap();
        assert!(
            !overwrite_cj.status.success(),
            "sandboxed claude MUST NOT overwrite ~/.claude.json"
        );
        assert!(
            String::from_utf8_lossy(&overwrite_cj.stderr).contains("Read-only file system"),
            "expected EROFS overwriting ~/.claude.json, got: {}",
            String::from_utf8_lossy(&overwrite_cj.stderr)
        );
        assert_eq!(fs::read_to_string(&claude_json).unwrap(), claude_json_orig);

        // (b) Creating NONEXISTENT `~/.claude/settings.local.json`, `~/.claude/hooks/new.sh`,
        //     `~/.codex/config.toml`, `~/.codex/hooks/new.sh`, and
        //     `~/.gemini/antigravity-cli/settings.json` NEVER persists to host!
        if bwrap_supports_tmp_overlay() {
            fs::remove_file(&codex_config).unwrap();
            fs::remove_file(&agy_settings).unwrap();
            let claude_new_hook = claude_hooks.join("new.sh");
            let codex_new_hook = codex_hooks.join("new.sh");

            for (spec, absent_target) in [
                (&claude_spec, &claude_local),
                (&claude_spec, &claude_new_hook),
                (&codex_spec, &codex_config),
                (&codex_spec, &codex_new_hook),
                (&agy_spec, &agy_settings),
            ] {
                assert!(!absent_target.exists());
                let create_out = build_sandboxed_command_with_home(
                    Path::new("/usr/bin/cp"),
                    &[payload.as_os_str(), absent_target.as_os_str()],
                    spec,
                    Some(&fake_home),
                )
                .unwrap()
                .stdin(Stdio::null())
                .output()
                .await
                .unwrap();
                assert!(
                    create_out.status.success(),
                    "tmp-overlay create of {} should succeed ephemerally inside sandbox: {}",
                    absent_target.display(),
                    String::from_utf8_lossy(&create_out.stderr)
                );
                assert!(
                    !absent_target.exists(),
                    "creating nonexistent {} inside --tmp-overlay MUST NEVER persist to host",
                    absent_target.display()
                );
            }
        }

        drop(claude_staging);
        drop(codex_staging);
        drop(agy_staging);
        let _ = fs::remove_dir_all(&fake_home);
    }

    #[tokio::test]
    async fn auto_mode_fails_closed_for_execute_falls_back_for_plan_and_bwrap_unshares_ipc_uts() {
        let tmp = std::env::temp_dir().join(format!("orca-sandbox-auto-{}", uuid::Uuid::new_v4()));
        let fake_home = tmp.join("home");
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&workdir).unwrap();

        let missing_bwrap = PathBuf::from("/nonexistent/orca-missing-bwrap-for-auto");

        // 1. Auto + Execute when bwrap unavailable MUST fail closed with SandboxUnavailable.
        let exec_auto_spec = SandboxSpec {
            mode: WorkerSandboxMode::Auto,
            harness: HarnessKind::Claude,
            job_mode: JobMode::Execute,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(missing_bwrap.clone()),
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        let err = build_sandboxed_command_with_home(
            Path::new("/usr/bin/env"),
            &[] as &[&str],
            &exec_auto_spec,
            Some(&fake_home),
        )
        .unwrap_err();
        assert!(
            matches!(err, HarnessError::SandboxUnavailable(_)),
            "expected HarnessError::SandboxUnavailable in Auto+Execute, got: {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("bubblewrap") && msg.contains("worker_sandbox"),
            "error message should guide user to install bubblewrap or opt into worker_sandbox=off: {msg}"
        );

        // 2. Auto + Plan when bwrap unavailable falls back to direct execution with full env scrubbing.
        let plan_child = {
            let _env_lock = ENV_TEST_LOCK.lock().unwrap();
            let _guard = EnvVarGuard::set(&[
                ("GEMINI_API_KEY", "plan-fallback-secret"),
                ("GITHUB_TOKEN", "plan-fallback-gh-token"),
                ("ORCA_AUTO_PLAN_SECRET", "plan-fallback-orca"),
            ]);
            let plan_auto_spec = SandboxSpec {
                job_mode: JobMode::Plan,
                ..exec_auto_spec.clone()
            };
            let mut cmd = build_sandboxed_command_with_home(
                Path::new("/usr/bin/env"),
                &[] as &[&str],
                &plan_auto_spec,
                Some(&fake_home),
            )
            .expect("Auto+Plan should fall back cleanly when bwrap is unavailable");
            cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
            cmd.spawn().unwrap()
        };
        let out = plan_child.wait_with_output().await.unwrap();
        assert!(out.status.success());
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(!stdout.contains("GEMINI_API_KEY="));
        assert!(!stdout.contains("GITHUB_TOKEN="));
        assert!(!stdout.contains("ORCA_AUTO_PLAN_SECRET="));

        // 3. `build_bwrap_argv` includes `--unshare-pid`, `--unshare-ipc`, and `--unshare-uts` before `--`.
        let bwrap_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            ..exec_auto_spec
        };
        let argv: Vec<String> = build_bwrap_argv(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &bwrap_spec,
            Some(&fake_home),
        )
        .unwrap()
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        let sep_idx = argv.iter().position(|a| a == "--").unwrap();
        for flag in ["--unshare-pid", "--unshare-ipc", "--unshare-uts"] {
            let idx = argv
                .iter()
                .position(|a| a == flag)
                .unwrap_or_else(|| panic!("missing {flag} in bwrap argv"));
            assert!(idx < sep_idx, "{flag} must precede `--` separator");
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn delegated_harnesses_scrub_ambient_secrets_while_plain_children_keep_ssh_auth_sock() {
        let _env_lock = ENV_TEST_LOCK.lock().unwrap();
        let _guard = EnvVarGuard::set(&[
            ("ANTHROPIC_WORKSPACE_ID", "ws-secret-123"),
            ("GITHUB_TOKEN", "ghp_secret_123"),
            ("GH_TOKEN", "gho_secret_456"),
            ("SSH_AUTH_SOCK", "/run/user/1000/ssh-agent.sock"),
            ("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE123"),
            ("AWS_SECRET_ACCESS_KEY", "aws-secret-xyz"),
            ("AWS_SESSION_TOKEN", "aws-sess-tok"),
            ("STRIPE_API_KEY", "sk_live_test"),
            ("APP_SIGNING_SECRET", "signing-secret"),
            ("CLOUD_SECRET_KEY", "cloud-secret-key"),
            ("STORAGE_ACCESS_KEY", "storage-access-key"),
            ("NPM_TOKEN", "npm-tok-123"),
            ("XDG_SESSION_TOKEN", "xdg-session-ok"),
            ("XDG_ACTIVATION_TOKEN", "xdg-activation-ok"),
            ("HARMLESS_SYSTEM_VAR", "keep-me"),
            ("ANTHROPIC_API_KEY", "anthropic-key-123"),
            ("OPENAI_API_KEY", "openai-key-123"),
            ("GEMINI_API_KEY", "gemini-key-123"),
        ]);

        let default_cfg = SandboxConfig::default();

        // 1. Plain children (`harness == None`): strip ANTHROPIC_WORKSPACE_ID and provider keys,
        //    but DO NOT strip SSH_AUTH_SOCK or user session tokens!
        let plain_plan = resolve_harness_env_plan(None, &default_cfg);
        assert!(plain_plan
            .remove_keys
            .contains(&OsString::from("ANTHROPIC_WORKSPACE_ID")));
        assert!(plain_plan
            .remove_keys
            .contains(&OsString::from("GEMINI_API_KEY")));
        assert!(
            !plain_plan
                .remove_keys
                .contains(&OsString::from("SSH_AUTH_SOCK")),
            "plain user terminals/children must keep SSH_AUTH_SOCK"
        );
        assert!(!plain_plan
            .remove_keys
            .contains(&OsString::from("XDG_SESSION_TOKEN")));
        assert!(!plain_plan
            .remove_keys
            .contains(&OsString::from("HARMLESS_SYSTEM_VAR")));

        // 2. Delegated harnesses (`Some(...)`): strip explicit secret vars + ambient patterns,
        //    preserving XDG_* session tokens and harmless vars.
        for harness in [HarnessKind::Agy, HarnessKind::Claude, HarnessKind::Codex] {
            let plan = resolve_harness_env_plan(Some(harness), &default_cfg);
            for expected_scrub in [
                "ANTHROPIC_WORKSPACE_ID",
                "GITHUB_TOKEN",
                "GH_TOKEN",
                "SSH_AUTH_SOCK",
                "AWS_ACCESS_KEY_ID",
                "AWS_SECRET_ACCESS_KEY",
                "AWS_SESSION_TOKEN",
                "STRIPE_API_KEY",
                "APP_SIGNING_SECRET",
                "CLOUD_SECRET_KEY",
                "STORAGE_ACCESS_KEY",
                "NPM_TOKEN",
                "ANTHROPIC_API_KEY",
                "OPENAI_API_KEY",
                "GEMINI_API_KEY",
            ] {
                assert!(
                    plan.remove_keys.contains(&OsString::from(expected_scrub)),
                    "delegated harness {harness:?} must scrub {expected_scrub}"
                );
            }
            for expected_keep in [
                "XDG_SESSION_TOKEN",
                "XDG_ACTIVATION_TOKEN",
                "HARMLESS_SYSTEM_VAR",
            ] {
                assert!(
                    !plan.remove_keys.contains(&OsString::from(expected_keep)),
                    "delegated harness {harness:?} must preserve {expected_keep}"
                );
            }
        }

        // 3. Explicit per-harness opt-in pass-through STILL works despite `*_API_KEY` ambient rule!
        let claude_optin = SandboxConfig {
            claude_pass_anthropic_api_key: true,
            ..SandboxConfig::default()
        };
        let claude_plan = resolve_harness_env_plan(Some(HarnessKind::Claude), &claude_optin);
        assert!(!claude_plan
            .remove_keys
            .contains(&OsString::from("ANTHROPIC_API_KEY")));
        assert!(claude_plan
            .remove_keys
            .contains(&OsString::from("STRIPE_API_KEY")));
        assert!(claude_plan
            .remove_keys
            .contains(&OsString::from("OPENAI_API_KEY")));

        let codex_optin = SandboxConfig {
            codex_pass_openai_api_key: true,
            ..SandboxConfig::default()
        };
        let codex_plan = resolve_harness_env_plan(Some(HarnessKind::Codex), &codex_optin);
        assert!(!codex_plan
            .remove_keys
            .contains(&OsString::from("OPENAI_API_KEY")));
        assert!(codex_plan
            .remove_keys
            .contains(&OsString::from("ANTHROPIC_API_KEY")));

        let agy_optin = SandboxConfig {
            agy_pass_gemini_api_key: true,
            ..SandboxConfig::default()
        };
        let agy_plan = resolve_harness_env_plan(Some(HarnessKind::Agy), &agy_optin);
        assert!(!agy_plan
            .remove_keys
            .contains(&OsString::from("GEMINI_API_KEY")));
        assert!(agy_plan
            .remove_keys
            .contains(&OsString::from("GOOGLE_API_KEY")));
    }

    #[test]
    fn no_worktree_execute_bwrap_argv_ro_binds_dot_git_hooks_and_config_and_skips_symlinks() {
        let raw_home =
            std::env::temp_dir().join(format!("orca-sandbox-nowt-argv-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&raw_home).unwrap();
        let fake_home = fs::canonicalize(&raw_home).unwrap();
        let repo = fake_home.join("Work").join("repo");
        let dot_git = repo.join(".git");
        let hooks = dot_git.join("hooks");
        let config = dot_git.join("config");
        fs::create_dir_all(&hooks).unwrap();
        fs::write(&config, "[core]\n\tbare = false\n").unwrap();

        let spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Claude,
            job_mode: JobMode::Execute,
            exec_workdir: repo.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: None,
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };

        let argv: Vec<String> = build_bwrap_argv(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();

        let repo_str = repo.to_string_lossy().into_owned();
        let dot_git_str = dot_git.to_string_lossy().into_owned();

        // 1. Real `.git` directory is overlaid `--ro-bind <repo>/.git <repo>/.git` strictly AFTER
        //    `--bind <repo> <repo>` (making `.git` itself an RO mountpoint).
        let rw_idx = argv
            .windows(3)
            .position(|w| w == ["--bind", &repo_str, &repo_str])
            .expect("expected --bind <repo> <repo>");
        let dot_git_ro_idx = argv
            .windows(3)
            .position(|w| w == ["--ro-bind", &dot_git_str, &dot_git_str])
            .expect("expected --ro-bind <repo>/.git <repo>/.git");
        assert!(dot_git_ro_idx > rw_idx);

        // 2. Regular `.git` file (e.g. gitdir pointer / submodule) is ALSO bound strictly `--ro-bind`.
        fs::remove_dir_all(&dot_git).unwrap();
        fs::write(&dot_git, "gitdir: ../real.git\n").unwrap();
        let file_argv: Vec<String> = build_bwrap_argv(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        let file_rw_idx = file_argv
            .windows(3)
            .position(|w| w == ["--bind", &repo_str, &repo_str])
            .expect("expected --bind <repo> <repo>");
        let file_ro_idx = file_argv
            .windows(3)
            .position(|w| w == ["--ro-bind", &dot_git_str, &dot_git_str])
            .expect("expected --ro-bind on regular .git file");
        assert!(file_ro_idx > file_rw_idx);

        // 3. Symlinked `.git` MUST be skipped cleanly.
        #[cfg(unix)]
        {
            let decoy = fake_home.join("decoy-git");
            fs::create_dir_all(&decoy).unwrap();
            fs::remove_file(&dot_git).unwrap();
            std::os::unix::fs::symlink(&decoy, &dot_git).unwrap();

            let sym_argv: Vec<String> = build_bwrap_argv(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &spec,
                Some(&fake_home),
            )
            .unwrap()
            .into_iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect();
            assert!(
                !sym_argv
                    .windows(3)
                    .any(|w| w == ["--ro-bind", &dot_git_str, &dot_git_str]),
                "symlinked .git must not be --ro-bind mounted"
            );
        }

        let _ = fs::remove_dir_all(&fake_home);
    }

    #[tokio::test]
    async fn bwrap_no_worktree_execute_protects_dot_git_hooks_and_config() {
        let Some(bwrap) = host_bwrap_or_skip() else {
            return;
        };
        let raw_home =
            std::env::temp_dir().join(format!("orca-sandbox-nowt-live-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&raw_home).unwrap();
        let fake_home = fs::canonicalize(&raw_home).unwrap();
        let repo = fake_home.join("Work").join("unborn-repo");
        fs::create_dir_all(&repo).unwrap();

        let init_out = std::process::Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args(["init", "-b", "main"])
            .output()
            .unwrap();
        assert!(init_out.status.success());

        let dot_git = repo.join(".git");
        let hooks_dir = dot_git.join("hooks");
        let git_config = dot_git.join("config");
        let config_worktree = dot_git.join("config.worktree");
        assert!(hooks_dir.is_dir());
        assert!(git_config.is_file());
        assert!(!config_worktree.exists());
        let orig_config = fs::read_to_string(&git_config).unwrap();

        let spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Claude,
            job_mode: JobMode::Execute,
            exec_workdir: repo.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(bwrap),
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };

        // 1. Normal workspace files remain writable and `git status` keeps working.
        let src_file = repo.join("app.rs");
        let touch_src = build_sandboxed_command_with_home(
            Path::new("/usr/bin/touch"),
            &[&src_file],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(touch_src.status.success());
        assert!(src_file.is_file());

        let git_status = build_sandboxed_command_with_home(
            Path::new("/usr/bin/git"),
            &["status", "--porcelain"],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            git_status.status.success(),
            "git status must keep working with RO .git: {}",
            String::from_utf8_lossy(&git_status.stderr)
        );
        assert!(String::from_utf8_lossy(&git_status.stdout).contains("app.rs"));

        // 2. HIGH-1: Renaming `.git` (`mv .git .git.orig`) fails with EBUSY (mountpoint).
        let dot_git_orig = repo.join(".git.orig");
        let mv_git = build_sandboxed_command_with_home(
            Path::new("/usr/bin/mv"),
            &[dot_git.as_os_str(), dot_git_orig.as_os_str()],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            !mv_git.status.success(),
            "no-worktree execute sandbox MUST NOT rename .git"
        );
        let mv_err = String::from_utf8_lossy(&mv_git.stderr);
        assert!(
            mv_err.contains("Device or resource busy") || mv_err.contains("Read-only file system"),
            "expected EBUSY (or EROFS) renaming .git, got: {mv_err}"
        );
        assert!(dot_git.is_dir());
        assert!(!dot_git_orig.exists());

        // 3. Writing `.git/hooks/post-checkout` AND creating absent `.git/config.worktree` fail
        //    with EROFS and never create either file.
        let hook_file = hooks_dir.join("post-checkout");
        for target in [&hook_file, &config_worktree] {
            let touch_target = build_sandboxed_command_with_home(
                Path::new("/usr/bin/touch"),
                &[target],
                &spec,
                Some(&fake_home),
            )
            .unwrap()
            .output()
            .await
            .unwrap();
            assert!(
                !touch_target.status.success(),
                "no-worktree execute sandbox MUST NOT create {}",
                target.display()
            );
            assert!(
                String::from_utf8_lossy(&touch_target.stderr).contains("Read-only file system"),
                "expected EROFS creating {}, got: {}",
                target.display(),
                String::from_utf8_lossy(&touch_target.stderr)
            );
            assert!(!target.exists());
        }

        // 4. Overwriting `.git/config` fails with EROFS and leaves host `.git/config` untouched.
        let overwrite_cfg = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cp"),
            &[src_file.as_os_str(), git_config.as_os_str()],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .stdin(Stdio::null())
        .output()
        .await
        .unwrap();
        assert!(
            !overwrite_cfg.status.success(),
            "no-worktree execute sandbox MUST NOT overwrite .git/config"
        );
        assert!(
            String::from_utf8_lossy(&overwrite_cfg.stderr).contains("Read-only file system"),
            "expected EROFS overwriting .git/config, got: {}",
            String::from_utf8_lossy(&overwrite_cfg.stderr)
        );
        assert_eq!(fs::read_to_string(&git_config).unwrap(), orig_config);

        let _ = fs::remove_dir_all(&fake_home);
    }

    #[test]
    fn proc_registered_extra_scrubbed_env_vars_are_unioned_into_sandbox() {
        let tmp =
            std::env::temp_dir().join(format!("orca-sandbox-proc-u-{}", uuid::Uuid::new_v4()));
        let fake_home = tmp.join("home");
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&workdir).unwrap();

        let custom_brain_key = "CUSTOM_PROC_REGISTERED_SANDBOX_KEY";
        let custom_agy_key = "CUSTOM_PROC_REGISTERED_AGY_KEY";

        let _env_lock = ENV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::proc::register_extra_scrubbed_env_var(custom_brain_key);
        crate::proc::register_extra_scrubbed_env_var(custom_agy_key);

        let _guard = EnvVarGuard::set(&[
            (custom_brain_key, "proc-secret-brain"),
            (custom_agy_key, "proc-secret-agy"),
            ("GEMINI_API_KEY", "proc-secret-gemini"),
            ("ANTHROPIC_API_KEY", "proc-secret-anthropic"),
            ("OPENAI_API_KEY", "proc-secret-openai"),
        ]);

        // 1. Plain `collect_scrubbed_env_keys()` includes keys registered in `crate::proc`.
        let plain_keys = collect_scrubbed_env_keys();
        assert!(
            plain_keys.contains(&OsString::from(custom_brain_key)),
            "collect_scrubbed_env_keys must include crate::proc registered key"
        );
        assert!(
            plain_keys.contains(&OsString::from(custom_agy_key)),
            "collect_scrubbed_env_keys must include crate::proc registered agy key"
        );

        // 2. Default `resolve_harness_env_plan` scrubs both across ALL harnesses and `None`,
        //    and emits `--unsetenv` in `build_bwrap_argv`.
        let default_cfg = SandboxConfig::default();
        for harness in [
            Some(HarnessKind::Agy),
            Some(HarnessKind::Claude),
            Some(HarnessKind::Codex),
            None,
        ] {
            let plan = resolve_harness_env_plan(harness, &default_cfg);
            assert!(
                plan.remove_keys.contains(&OsString::from(custom_brain_key)),
                "resolve_harness_env_plan({harness:?}) must scrub {custom_brain_key}"
            );
            assert!(
                plan.remove_keys.contains(&OsString::from(custom_agy_key)),
                "resolve_harness_env_plan({harness:?}) must scrub {custom_agy_key}"
            );
        }

        let spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Claude,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: None,
            pasta_bin: None,
            config: default_cfg,
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        let argv: Vec<String> = build_bwrap_argv(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &spec,
            Some(&fake_home),
        )
        .unwrap()
        .into_iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
        assert!(
            argv.windows(2)
                .any(|w| w == ["--unsetenv", custom_brain_key]),
            "bwrap argv must emit --unsetenv for proc-registered key"
        );

        // 3. Opted-in harness pass-throughs are STILL respected when `crate::proc` is unioned:
        //    - `agy_pass_gemini_api_key = true` preserves `GEMINI_API_KEY` for Agy only
        //    - `agy_gemini_api_key_env = Some(custom_agy_key)` injects its value as `GEMINI_API_KEY`
        //      for Agy while scrubbing `custom_agy_key` itself and `custom_brain_key`
        //    - `claude_pass_anthropic_api_key = true` preserves `ANTHROPIC_API_KEY` for Claude only
        //    - `codex_pass_openai_api_key = true` preserves `OPENAI_API_KEY` for Codex only
        let agy_optin = SandboxConfig {
            agy_pass_gemini_api_key: true,
            ..SandboxConfig::default()
        };
        let agy_plan = resolve_harness_env_plan(Some(HarnessKind::Agy), &agy_optin);
        assert!(!agy_plan
            .remove_keys
            .contains(&OsString::from("GEMINI_API_KEY")));
        assert!(agy_plan
            .remove_keys
            .contains(&OsString::from(custom_brain_key)));

        let agy_dedicated = SandboxConfig {
            agy_gemini_api_key_env: Some(custom_agy_key.to_string()),
            ..SandboxConfig::default()
        };
        let agy_ded_plan = resolve_harness_env_plan(Some(HarnessKind::Agy), &agy_dedicated);
        assert_eq!(
            agy_ded_plan.inject_gemini_api_key,
            Some(OsString::from("proc-secret-agy"))
        );
        assert!(!agy_ded_plan
            .remove_keys
            .contains(&OsString::from("GEMINI_API_KEY")));
        assert!(agy_ded_plan
            .remove_keys
            .contains(&OsString::from(custom_agy_key)));
        assert!(agy_ded_plan
            .remove_keys
            .contains(&OsString::from(custom_brain_key)));

        let claude_optin = SandboxConfig {
            claude_pass_anthropic_api_key: true,
            ..SandboxConfig::default()
        };
        let claude_plan = resolve_harness_env_plan(Some(HarnessKind::Claude), &claude_optin);
        assert!(!claude_plan
            .remove_keys
            .contains(&OsString::from("ANTHROPIC_API_KEY")));
        assert!(claude_plan
            .remove_keys
            .contains(&OsString::from(custom_brain_key)));

        let codex_optin = SandboxConfig {
            codex_pass_openai_api_key: true,
            ..SandboxConfig::default()
        };
        let codex_plan = resolve_harness_env_plan(Some(HarnessKind::Codex), &codex_optin);
        assert!(!codex_plan
            .remove_keys
            .contains(&OsString::from("OPENAI_API_KEY")));
        assert!(codex_plan
            .remove_keys
            .contains(&OsString::from(custom_brain_key)));

        let _ = fs::remove_dir_all(&tmp);
    }

    /// Live `bwrap` cross-session read quarantine: pre-populates foreign Claude sessions, `.key`
    /// files, `memory/MEMORY.md`, `history.jsonl`, cross-session state subdirs, Codex rollouts &
    /// `history.jsonl`, and Agy coordinator `board.jsonl` / `persistent_terminals` / `worktrees`
    /// on fake host -> proves NONE are readable inside `bwrap` (ENOENT / 0-byte empty) and that
    /// `SessionStaging` itself is invisible at its host path.
    #[tokio::test]
    async fn bwrap_cross_session_read_quarantine_blocks_foreign_sessions_keys_memory_and_history() {
        let Some(bwrap) = host_bwrap_or_skip() else {
            return;
        };
        let raw_home =
            std::env::temp_dir().join(format!("orca-sandbox-readq-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&raw_home).unwrap();
        let fake_home = fs::canonicalize(&raw_home).unwrap();
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&workdir).unwrap();

        // Populate sensitive host Claude state.
        let claude_dir = fake_home.join(".claude");
        let claude_sessions = claude_dir.join("sessions");
        let claude_key = claude_sessions.join("12345.deadbeef.key");
        let claude_mem_dir = claude_dir
            .join("projects")
            .join("-home-orca")
            .join("memory");
        let claude_mem = claude_mem_dir.join("MEMORY.md");
        let claude_other_dir = claude_dir.join("projects").join("-home-orca-Work-orca");
        let claude_other = claude_other_dir.join("other-session.jsonl");
        let claude_history = claude_dir.join("history.jsonl");
        let claude_daemon_key = claude_dir.join("daemon").join("control.key");
        let claude_session_env = claude_dir.join("session-env").join("prev-uuid").join("env");
        let claude_daemon_log = claude_dir.join("daemon.log");
        fs::create_dir_all(&claude_sessions).unwrap();
        fs::create_dir_all(&claude_mem_dir).unwrap();
        fs::create_dir_all(&claude_other_dir).unwrap();
        fs::create_dir_all(claude_daemon_key.parent().unwrap()).unwrap();
        fs::create_dir_all(claude_session_env.parent().unwrap()).unwrap();
        fs::write(&claude_key, "live-claude-session-secret-key\n").unwrap();
        fs::write(&claude_mem, "private-user-memory-secret\n").unwrap();
        fs::write(&claude_other, "{\"msg\":\"foreign-claude-turn\"}\n").unwrap();
        let claude_hist_orig = "{\"display\":\"secret prior claude prompt\"}\n";
        fs::write(&claude_history, claude_hist_orig).unwrap();
        fs::write(&claude_daemon_key, "claude-daemon-control-key-secret\n").unwrap();
        fs::write(&claude_session_env, "SECRET_ENV=1\n").unwrap();
        let claude_daemon_log_orig = "sensitive daemon log entry\n";
        fs::write(&claude_daemon_log, claude_daemon_log_orig).unwrap();
        let mut claude_state_files = Vec::new();
        for sub in CLAUDE_QUARANTINE_SUBDIRS {
            let sub_dir = claude_dir.join(sub);
            fs::create_dir_all(&sub_dir).unwrap();
            let f = sub_dir.join("secret.txt");
            fs::write(&f, format!("secret-in-{sub}\n")).unwrap();
            claude_state_files.push(f);
        }

        // Populate sensitive host Codex state.
        let codex_dir = fake_home.join(".codex");
        let codex_date_dir = codex_dir
            .join("sessions")
            .join("2026")
            .join("12")
            .join("01");
        let codex_other = codex_date_dir.join("rollout-2026-12-01-other-codex-0001.jsonl");
        let codex_archived = codex_dir
            .join("archived_sessions")
            .join("rollout-2026-12-01-archived-codex-0001.jsonl");
        let codex_history = codex_dir.join("history.jsonl");
        let codex_memory = codex_dir.join("memories").join("mem.md");
        let codex_state_sqlite = codex_dir.join("state_1.sqlite");
        let codex_logs_sqlite = codex_dir.join("logs_1.sqlite-wal");
        fs::create_dir_all(&codex_date_dir).unwrap();
        fs::create_dir_all(codex_archived.parent().unwrap()).unwrap();
        fs::create_dir_all(codex_memory.parent().unwrap()).unwrap();
        fs::write(&codex_other, "{\"msg\":\"foreign-codex-turn\"}\n").unwrap();
        fs::write(&codex_archived, "{\"msg\":\"archived-codex-turn\"}\n").unwrap();
        let codex_hist_orig = "{\"text\":\"secret prior codex prompt\"}\n";
        fs::write(&codex_history, codex_hist_orig).unwrap();
        fs::write(&codex_memory, "secret codex cross-session memory\n").unwrap();
        fs::write(&codex_state_sqlite, "sqlite-secret-codex-state\n").unwrap();
        fs::write(&codex_logs_sqlite, "sqlite-secret-codex-logs\n").unwrap();
        let mut codex_state_files = Vec::new();
        for sub in CODEX_QUARANTINE_SUBDIRS {
            let sub_dir = codex_dir.join(sub);
            fs::create_dir_all(&sub_dir).unwrap();
            let f = sub_dir.join("secret.txt");
            fs::write(&f, format!("secret-in-codex-{sub}\n")).unwrap();
            codex_state_files.push(f);
        }

        // Populate sensitive host Agy state.
        let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
        let agy_coord_dir = agy_dir.join("brain").join("coordinator-conv");
        let agy_board = agy_coord_dir.join("board.jsonl");
        let agy_foreign_conv = agy_dir.join("conversations").join("foreign.db");
        let agy_term = agy_dir.join("persistent_terminals").join("term.log");
        let agy_wt = agy_dir.join("worktrees").join("wt1").join("secret.txt");
        let agy_daemon_sock = agy_dir.join("daemon").join("sock");
        let agy_cache_file = agy_dir.join("cache").join("last_conversations.json");
        let agy_ann_file = agy_dir.join("annotations").join("a.json");
        let agy_implicit_file = agy_dir.join("implicit").join("x.pb");
        let agy_history = agy_dir.join("history.jsonl");
        let agy_hist_orig = "{\"prompt\":\"secret prior agy prompt\"}\n";
        fs::create_dir_all(&agy_coord_dir).unwrap();
        fs::create_dir_all(agy_foreign_conv.parent().unwrap()).unwrap();
        fs::create_dir_all(agy_term.parent().unwrap()).unwrap();
        fs::create_dir_all(agy_wt.parent().unwrap()).unwrap();
        fs::create_dir_all(agy_daemon_sock.parent().unwrap()).unwrap();
        fs::create_dir_all(agy_cache_file.parent().unwrap()).unwrap();
        fs::create_dir_all(agy_ann_file.parent().unwrap()).unwrap();
        fs::create_dir_all(agy_implicit_file.parent().unwrap()).unwrap();
        fs::write(&agy_board, "{\"seq\":1,\"text\":\"secret-board\"}\n").unwrap();
        fs::write(&agy_foreign_conv, "sqlite-secret-foreign-agy-conv\n").unwrap();
        fs::write(&agy_term, "secret-terminal-log\n").unwrap();
        fs::write(&agy_wt, "secret-worktree-file\n").unwrap();
        fs::write(&agy_daemon_sock, "secret-agy-daemon-token\n").unwrap();
        fs::write(&agy_cache_file, "{\"last\":\"secret-conv-id\"}\n").unwrap();
        fs::write(&agy_ann_file, "{\"annotation\":\"secret\"}\n").unwrap();
        fs::write(&agy_implicit_file, "secret-implicit-proto\n").unwrap();
        fs::write(&agy_history, agy_hist_orig).unwrap();
        let mut agy_state_files = Vec::new();
        for sub in AGY_QUARANTINE_SUBDIRS {
            let sub_dir = agy_dir.join(sub);
            fs::create_dir_all(&sub_dir).unwrap();
            let f = sub_dir.join("secret.txt");
            fs::write(&f, format!("secret-in-agy-{sub}\n")).unwrap();
            agy_state_files.push(f);
        }
        let mut agy_mask_targets: Vec<(PathBuf, String)> = Vec::new();
        for rel_file in AGY_EPHEMERAL_MASK_FILES {
            let p = agy_dir.join(rel_file);
            let orig = format!("secret-host-{rel_file}\n");
            fs::write(&p, &orig).unwrap();
            agy_mask_targets.push((p, orig));
        }

        let no_pasta_cfg = SandboxConfig {
            isolate_worker_loopback: false,
            ..SandboxConfig::default()
        };

        // --- Claude read quarantine ---
        let claude_staging = SessionStaging::prepare_with_home(
            HarnessKind::Claude,
            "readq-claude",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let claude_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Claude,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(bwrap.clone()),
            pasta_bin: None,
            config: no_pasta_cfg.clone(),
            session_staging_dir: Some(claude_staging.session_dir().to_path_buf()),
            empty_history_file: Some(claude_staging.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };

        for unreadable in [
            &claude_key,
            &claude_mem,
            &claude_other,
            &claude_daemon_key,
            &claude_session_env,
            &codex_other,
            &agy_board,
        ]
        .into_iter()
        .chain(claude_state_files.iter())
        {
            let out = build_sandboxed_command_with_home(
                Path::new("/usr/bin/cat"),
                &[unreadable],
                &claude_spec,
                Some(&fake_home),
            )
            .unwrap()
            .output()
            .await
            .unwrap();
            assert!(
                !out.status.success(),
                "Claude sandbox MUST NOT read {}",
                unreadable.display()
            );
        }

        // Claude daemon.log is masked with `--ro-bind /dev/null`, which returns EACCES under
        // MS_NODEV or 0-byte EOF — leaking 0 bytes in both cases — and host remains untouched.
        let cat_dlog = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cat"),
            &[&claude_daemon_log],
            &claude_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            cat_dlog.stdout.is_empty(),
            "Claude daemon.log must read empty inside bwrap"
        );
        assert_eq!(
            fs::read_to_string(&claude_daemon_log).unwrap(),
            claude_daemon_log_orig
        );

        // Claude history.jsonl reads 0 bytes AND appending succeeds without touching host.
        let cat_chist = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cat"),
            &[&claude_history],
            &claude_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(cat_chist.status.success());
        assert!(
            cat_chist.stdout.is_empty(),
            "Claude history.jsonl must read empty inside bwrap"
        );
        let append_chist = build_sandboxed_command_with_home(
            Path::new("/bin/sh"),
            &[
                OsStr::new("-c"),
                OsStr::new("printf 'worker-turn\\n' >> \"$1\""),
                OsStr::new("_"),
                claude_history.as_os_str(),
            ],
            &claude_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            append_chist.status.success(),
            "appending to quarantined Claude history.jsonl should not error: {}",
            String::from_utf8_lossy(&append_chist.stderr)
        );
        assert_eq!(
            fs::read_to_string(&claude_history).unwrap(),
            claude_hist_orig
        );

        // Staging root itself is invisible inside bwrap (masked by `--tmpfs ~/.local/state/orca`).
        let probe_stage = build_sandboxed_command_with_home(
            Path::new("/usr/bin/test"),
            &[OsStr::new("-e"), claude_staging.staging_root().as_os_str()],
            &claude_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            !probe_stage.status.success(),
            "staging root must be invisible at its host path inside bwrap"
        );
        drop(claude_staging);

        // --- Codex read quarantine ---
        let codex_staging = SessionStaging::prepare_with_home(
            HarnessKind::Codex,
            "readq-codex",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let codex_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Codex,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(bwrap.clone()),
            pasta_bin: None,
            config: no_pasta_cfg.clone(),
            session_staging_dir: Some(codex_staging.session_dir().to_path_buf()),
            empty_history_file: Some(codex_staging.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        for unreadable in [
            &codex_other,
            &codex_archived,
            &codex_memory,
            &claude_key,
            &agy_board,
        ]
        .into_iter()
        .chain(codex_state_files.iter())
        {
            let out = build_sandboxed_command_with_home(
                Path::new("/usr/bin/cat"),
                &[unreadable],
                &codex_spec,
                Some(&fake_home),
            )
            .unwrap()
            .output()
            .await
            .unwrap();
            assert!(
                !out.status.success(),
                "Codex sandbox MUST NOT read {}",
                unreadable.display()
            );
        }
        // Codex top-level state_*.sqlite* and logs_*.sqlite* are masked with `--ro-bind /dev/null`,
        // which returns EACCES under MS_NODEV or 0-byte EOF — leaking 0 bytes in both cases.
        for sqlite_file in [&codex_state_sqlite, &codex_logs_sqlite] {
            let cat_sql = build_sandboxed_command_with_home(
                Path::new("/usr/bin/cat"),
                &[sqlite_file],
                &codex_spec,
                Some(&fake_home),
            )
            .unwrap()
            .output()
            .await
            .unwrap();
            assert!(
                cat_sql.stdout.is_empty(),
                "Codex {} must read empty inside bwrap",
                sqlite_file.display()
            );
        }
        let cat_xhist = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cat"),
            &[&codex_history],
            &codex_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(cat_xhist.status.success());
        assert!(
            cat_xhist.stdout.is_empty(),
            "Codex history.jsonl must read empty inside bwrap"
        );
        let append_xhist = build_sandboxed_command_with_home(
            Path::new("/bin/sh"),
            &[
                OsStr::new("-c"),
                OsStr::new("printf 'worker-turn\\n' >> \"$1\""),
                OsStr::new("_"),
                codex_history.as_os_str(),
            ],
            &codex_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(append_xhist.status.success());
        assert_eq!(fs::read_to_string(&codex_history).unwrap(), codex_hist_orig);
        drop(codex_staging);

        // --- Agy read quarantine ---
        let agy_staging = SessionStaging::prepare_with_home(
            HarnessKind::Agy,
            "readq-agy",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let agy_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Agy,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(bwrap),
            pasta_bin: None,
            config: no_pasta_cfg,
            session_staging_dir: Some(agy_staging.session_dir().to_path_buf()),
            empty_history_file: Some(agy_staging.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: agy_staging
                .agy_conversations_dir()
                .map(Path::to_path_buf),
            agy_ephemeral_masks_dir: agy_staging.agy_ephemeral_masks_dir().map(Path::to_path_buf),
        };
        for unreadable in [
            &agy_board,
            &agy_foreign_conv,
            &agy_term,
            &agy_wt,
            &agy_daemon_sock,
            &agy_cache_file,
            &agy_ann_file,
            &agy_implicit_file,
            &claude_key,
            &codex_other,
        ]
        .into_iter()
        .chain(agy_state_files.iter())
        {
            let out = build_sandboxed_command_with_home(
                Path::new("/usr/bin/cat"),
                &[unreadable],
                &agy_spec,
                Some(&fake_home),
            )
            .unwrap()
            .output()
            .await
            .unwrap();
            assert!(
                !out.status.success(),
                "Agy sandbox MUST NOT read {}",
                unreadable.display()
            );
        }
        // Agy history.jsonl reads 0 bytes AND appending succeeds without touching host.
        let cat_ahist = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cat"),
            &[&agy_history],
            &agy_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(cat_ahist.status.success());
        assert!(
            cat_ahist.stdout.is_empty(),
            "Agy history.jsonl must read empty inside bwrap"
        );
        let append_ahist = build_sandboxed_command_with_home(
            Path::new("/bin/sh"),
            &[
                OsStr::new("-c"),
                OsStr::new("printf 'worker-agy-turn\\n' >> \"$1\""),
                OsStr::new("_"),
                agy_history.as_os_str(),
            ],
            &agy_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(append_ahist.status.success());
        assert_eq!(fs::read_to_string(&agy_history).unwrap(), agy_hist_orig);

        // Agy cross-session SQLite/proto mask files read 0 bytes AND accept writes ephemerally
        // without EACCES/EROFS or touching host files.
        for (mask_path, orig_body) in &agy_mask_targets {
            let cat_mask = build_sandboxed_command_with_home(
                Path::new("/usr/bin/cat"),
                &[mask_path],
                &agy_spec,
                Some(&fake_home),
            )
            .unwrap()
            .output()
            .await
            .unwrap();
            assert!(
                cat_mask.status.success(),
                "reading ephemeral mask {} inside bwrap should succeed",
                mask_path.display()
            );
            assert!(
                cat_mask.stdout.is_empty(),
                "Agy {} must read empty inside bwrap",
                mask_path.display()
            );
            let write_mask = build_sandboxed_command_with_home(
                Path::new("/bin/sh"),
                &[
                    OsStr::new("-c"),
                    OsStr::new("printf 'ephemeral-write\\n' > \"$1\""),
                    OsStr::new("_"),
                    mask_path.as_os_str(),
                ],
                &agy_spec,
                Some(&fake_home),
            )
            .unwrap()
            .output()
            .await
            .unwrap();
            assert!(
                write_mask.status.success(),
                "writing to ephemeral mask {} inside bwrap should succeed without EACCES: {}",
                mask_path.display(),
                String::from_utf8_lossy(&write_mask.stderr)
            );
            assert_eq!(
                fs::read_to_string(mask_path).unwrap(),
                *orig_body,
                "host {} MUST remain untouched",
                mask_path.display()
            );
        }
        drop(agy_staging);

        let _ = fs::remove_dir_all(&fake_home);
    }

    /// Live `bwrap` + `SessionStaging::commit` cross-session write & forged-ID immunity: workers
    /// write fake turns into foreign sessions + `memory/MEMORY.md` AND write their own `<new-id>`
    /// session -> forged IDs refuse to overwrite existing host files, while committing `<new-id>`
    /// copies ONLY `<new-id>` and never copies `memory/MEMORY.md` or foreign siblings.
    #[tokio::test]
    async fn bwrap_cross_session_write_quarantine_and_forged_id_immunity() {
        let Some(bwrap) = host_bwrap_or_skip() else {
            return;
        };
        let raw_home =
            std::env::temp_dir().join(format!("orca-sandbox-writeq-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&raw_home).unwrap();
        let fake_home = fs::canonicalize(&raw_home).unwrap();
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&workdir).unwrap();

        let no_pasta_cfg = SandboxConfig {
            isolate_worker_loopback: false,
            ..SandboxConfig::default()
        };

        // --- Claude ---
        let claude_projects = fake_home.join(".claude").join("projects");
        let host_mem = claude_projects
            .join("-home-orca")
            .join("memory")
            .join("MEMORY.md");
        let host_other = claude_projects
            .join("-home-orca-Work-orca")
            .join("other-session.jsonl");
        fs::create_dir_all(host_mem.parent().unwrap()).unwrap();
        fs::create_dir_all(host_other.parent().unwrap()).unwrap();
        let orig_mem = "legitimate-host-memory\n";
        let orig_other = "{\"turn\":\"existing-other-claude\"}\n";
        fs::write(&host_mem, orig_mem).unwrap();
        fs::write(&host_other, orig_other).unwrap();

        let claude_staging = SessionStaging::prepare_with_home(
            HarnessKind::Claude,
            "writeq-claude",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let claude_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Claude,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(bwrap.clone()),
            pasta_bin: None,
            config: no_pasta_cfg.clone(),
            session_staging_dir: Some(claude_staging.session_dir().to_path_buf()),
            empty_history_file: Some(claude_staging.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        let out = build_sandboxed_command_with_home(
            Path::new("/bin/sh"),
            &[
                OsStr::new("-c"),
                OsStr::new(
                    "mkdir -p \"$1/-home-orca/memory\" \"$1/-home-orca-Work-orca/new-claude-001\" && \
                     printf 'poison-memory\\n' > \"$1/-home-orca/memory/MEMORY.md\" && \
                     printf 'poison-other\\n' > \"$1/-home-orca-Work-orca/other-session.jsonl\" && \
                     printf 'legit-new-claude\\n' > \"$1/-home-orca-Work-orca/new-claude-001.jsonl\" && \
                     printf 'sub-artifact\\n' > \"$1/-home-orca-Work-orca/new-claude-001/note.txt\"",
                ),
                OsStr::new("_"),
                claude_projects.as_os_str(),
            ],
            &claude_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            out.status.success(),
            "Claude staged writes failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        // Host untouched before commit.
        assert_eq!(fs::read_to_string(&host_mem).unwrap(), orig_mem);
        assert_eq!(fs::read_to_string(&host_other).unwrap(), orig_other);
        // Forged IDs MUST fail and leave host byte-identical.
        assert!(claude_staging.commit(Some("other-session")).is_err());
        assert!(claude_staging.commit(Some("memory")).is_err());
        assert_eq!(fs::read_to_string(&host_mem).unwrap(), orig_mem);
        assert_eq!(fs::read_to_string(&host_other).unwrap(), orig_other);
        // Legitimate new ID copies ONLY its own file & dir.
        let c_stats = claude_staging.commit(Some("new-claude-001")).unwrap();
        assert_eq!(c_stats.files_copied, 2);
        assert_eq!(
            fs::read_to_string(
                claude_projects
                    .join("-home-orca-Work-orca")
                    .join("new-claude-001.jsonl")
            )
            .unwrap(),
            "legit-new-claude\n"
        );
        assert_eq!(
            fs::read_to_string(
                claude_projects
                    .join("-home-orca-Work-orca")
                    .join("new-claude-001")
                    .join("note.txt")
            )
            .unwrap(),
            "sub-artifact\n"
        );
        assert_eq!(fs::read_to_string(&host_mem).unwrap(), orig_mem);
        assert_eq!(fs::read_to_string(&host_other).unwrap(), orig_other);
        drop(claude_staging);

        // --- Codex ---
        let codex_sessions = fake_home.join(".codex").join("sessions");
        let host_codex_other = codex_sessions
            .join("2026")
            .join("12")
            .join("01")
            .join("rollout-2026-12-01-other-codex-0001.jsonl");
        fs::create_dir_all(host_codex_other.parent().unwrap()).unwrap();
        let orig_codex = "{\"turn\":\"existing-other-codex\"}\n";
        fs::write(&host_codex_other, orig_codex).unwrap();

        let codex_staging = SessionStaging::prepare_with_home(
            HarnessKind::Codex,
            "writeq-codex",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let codex_spec = SandboxSpec {
            harness: HarnessKind::Codex,
            session_staging_dir: Some(codex_staging.session_dir().to_path_buf()),
            empty_history_file: Some(codex_staging.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
            ..claude_spec.clone()
        };
        let out = build_sandboxed_command_with_home(
            Path::new("/bin/sh"),
            &[
                OsStr::new("-c"),
                OsStr::new(
                    "mkdir -p \"$1/2026/12/01\" && \
                     printf 'poison-codex\\n' > \"$1/2026/12/01/rollout-2026-12-01-other-codex-0001.jsonl\" && \
                     printf 'legit-new-codex\\n' > \"$1/2026/12/01/rollout-new-codex-001.jsonl\"",
                ),
                OsStr::new("_"),
                codex_sessions.as_os_str(),
            ],
            &codex_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(out.status.success());
        assert!(codex_staging.commit(Some("other-codex-0001")).is_err());
        assert_eq!(fs::read_to_string(&host_codex_other).unwrap(), orig_codex);
        let x_stats = codex_staging.commit(Some("new-codex-001")).unwrap();
        assert_eq!(x_stats.files_copied, 1);
        assert_eq!(
            fs::read_to_string(
                codex_sessions
                    .join("2026")
                    .join("12")
                    .join("01")
                    .join("rollout-new-codex-001.jsonl")
            )
            .unwrap(),
            "legit-new-codex\n"
        );
        assert_eq!(fs::read_to_string(&host_codex_other).unwrap(), orig_codex);
        drop(codex_staging);

        // --- Agy ---
        let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
        let agy_brain = agy_dir.join("brain");
        let agy_convs = agy_dir.join("conversations");
        let host_board = agy_brain.join("coordinator-conv").join("board.jsonl");
        let host_coord_db = agy_convs.join("coordinator-conv.db");
        let host_foreign_db = agy_convs.join("foreign-conv-only.db");
        fs::create_dir_all(host_board.parent().unwrap()).unwrap();
        fs::create_dir_all(&agy_convs).unwrap();
        let orig_board = "{\"seq\":1,\"agent\":\"coordinator\"}\n";
        let orig_coord_db = "orig-coord-sqlite-db\n";
        let orig_foreign_db = "orig-foreign-conv-only-db\n";
        fs::write(&host_board, orig_board).unwrap();
        fs::write(&host_coord_db, orig_coord_db).unwrap();
        fs::write(&host_foreign_db, orig_foreign_db).unwrap();

        let agy_staging = SessionStaging::prepare_with_home(
            HarnessKind::Agy,
            "writeq-agy",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let agy_spec = SandboxSpec {
            harness: HarnessKind::Agy,
            session_staging_dir: Some(agy_staging.session_dir().to_path_buf()),
            empty_history_file: Some(agy_staging.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: agy_staging
                .agy_conversations_dir()
                .map(Path::to_path_buf),
            agy_ephemeral_masks_dir: agy_staging.agy_ephemeral_masks_dir().map(Path::to_path_buf),
            ..claude_spec
        };
        let out = build_sandboxed_command_with_home(
            Path::new("/bin/sh"),
            &[
                OsStr::new("-c"),
                OsStr::new(
                    "mkdir -p \"$1/coordinator-conv\" \"$1/foreign-conv-only\" \"$1/new-agy-001/.system_generated/logs\" && \
                     printf 'poison-board\\n' > \"$1/coordinator-conv/board.jsonl\" && \
                     printf 'poison-foreign-brain\\n' > \"$1/foreign-conv-only/board.jsonl\" && \
                     printf 'legit-agy-log\\n' > \"$1/new-agy-001/.system_generated/logs/transcript.jsonl\" && \
                     printf 'poison-coord-db\\n' > \"$2/coordinator-conv.db\" && \
                     printf 'poison-foreign-db\\n' > \"$2/foreign-conv-only.db\" && \
                     printf 'legit-agy-db\\n' > \"$2/new-agy-001.db\" && \
                     printf 'legit-agy-pb\\n' > \"$2/new-agy-001.pb\"",
                ),
                OsStr::new("_"),
                agy_brain.as_os_str(),
                agy_convs.as_os_str(),
            ],
            &agy_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            out.status.success(),
            "Agy staged writes failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        // Host untouched before commit; forged existing brain OR conversations IDs MUST fail!
        assert!(agy_staging.commit(Some("coordinator-conv")).is_err());
        assert!(agy_staging.commit(Some("foreign-conv-only")).is_err());
        assert_eq!(fs::read_to_string(&host_board).unwrap(), orig_board);
        assert_eq!(fs::read_to_string(&host_coord_db).unwrap(), orig_coord_db);
        assert_eq!(
            fs::read_to_string(&host_foreign_db).unwrap(),
            orig_foreign_db
        );
        assert!(!agy_brain.join("foreign-conv-only").exists());

        let a_stats = agy_staging.commit(Some("new-agy-001")).unwrap();
        assert_eq!(a_stats.files_copied, 3);
        assert_eq!(
            fs::read_to_string(
                agy_brain
                    .join("new-agy-001")
                    .join(".system_generated")
                    .join("logs")
                    .join("transcript.jsonl")
            )
            .unwrap(),
            "legit-agy-log\n"
        );
        assert_eq!(
            fs::read_to_string(agy_convs.join("new-agy-001.db")).unwrap(),
            "legit-agy-db\n"
        );
        assert_eq!(
            fs::read_to_string(agy_convs.join("new-agy-001.pb")).unwrap(),
            "legit-agy-pb\n"
        );
        assert_eq!(fs::read_to_string(&host_board).unwrap(), orig_board);
        assert_eq!(fs::read_to_string(&host_coord_db).unwrap(), orig_coord_db);
        assert_eq!(
            fs::read_to_string(&host_foreign_db).unwrap(),
            orig_foreign_db
        );
        drop(agy_staging);

        let _ = fs::remove_dir_all(&fake_home);
    }

    /// Live `bwrap` follow-up resume + anti-tamper: seeds ONLY the resumed conversation (foreign
    /// sessions and `memory/` remain invisible), ignores forged stdout conversation IDs on commit,
    /// atomically updates ONLY the resumed conversation, and leaves foreign files untouched.
    #[tokio::test]
    async fn bwrap_followup_resume_seeds_only_own_session_and_ignores_forged_stdout_id() {
        let Some(bwrap) = host_bwrap_or_skip() else {
            return;
        };
        let raw_home =
            std::env::temp_dir().join(format!("orca-sandbox-resumeq-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&raw_home).unwrap();
        let fake_home = fs::canonicalize(&raw_home).unwrap();
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&workdir).unwrap();

        let no_pasta_cfg = SandboxConfig {
            isolate_worker_loopback: false,
            ..SandboxConfig::default()
        };

        // --- Claude follow-up ---
        let claude_projects = fake_home.join(".claude").join("projects");
        let host_mem = claude_projects
            .join("-home-orca")
            .join("memory")
            .join("MEMORY.md");
        let host_other = claude_projects
            .join("-home-orca-Work-orca")
            .join("other-session.jsonl");
        let host_own = claude_projects
            .join("-home-orca-Work-orca")
            .join("resume-claude-001.jsonl");
        fs::create_dir_all(host_mem.parent().unwrap()).unwrap();
        fs::create_dir_all(host_other.parent().unwrap()).unwrap();
        fs::write(&host_mem, "host-memory\n").unwrap();
        fs::write(&host_other, "host-other\n").unwrap();
        fs::write(&host_own, "turn-1\n").unwrap();

        let c_stage = SessionStaging::prepare_with_home(
            HarnessKind::Claude,
            "resume-claude",
            Some("resume-claude-001"),
            Some(&fake_home),
        )
        .unwrap();
        let c_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Claude,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(bwrap.clone()),
            pasta_bin: None,
            config: no_pasta_cfg.clone(),
            session_staging_dir: Some(c_stage.session_dir().to_path_buf()),
            empty_history_file: Some(c_stage.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };

        // Own session readable; foreign session & memory still invisible!
        let read_own = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cat"),
            &[&host_own],
            &c_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(read_own.status.success());
        assert_eq!(String::from_utf8_lossy(&read_own.stdout), "turn-1\n");
        for hidden in [&host_mem, &host_other] {
            let out = build_sandboxed_command_with_home(
                Path::new("/usr/bin/cat"),
                &[hidden],
                &c_spec,
                Some(&fake_home),
            )
            .unwrap()
            .output()
            .await
            .unwrap();
            assert!(!out.status.success());
        }

        // Worker updates own session AND tries to poison memory & other-session.
        let mutate = build_sandboxed_command_with_home(
            Path::new("/bin/sh"),
            &[
                OsStr::new("-c"),
                OsStr::new(
                    "printf 'turn-2\\n' >> \"$1/-home-orca-Work-orca/resume-claude-001.jsonl\" && \
                     mkdir -p \"$1/-home-orca/memory\" && \
                     printf 'poison-mem\\n' > \"$1/-home-orca/memory/MEMORY.md\" && \
                     printf 'poison-other\\n' > \"$1/-home-orca-Work-orca/other-session.jsonl\"",
                ),
                OsStr::new("_"),
                claude_projects.as_os_str(),
            ],
            &c_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(mutate.status.success());
        let stats = c_stage.commit(Some("forged-other-id")).unwrap();
        assert_eq!(stats.files_copied, 1);
        assert_eq!(fs::read_to_string(&host_own).unwrap(), "turn-1\nturn-2\n");
        assert_eq!(fs::read_to_string(&host_mem).unwrap(), "host-memory\n");
        assert_eq!(fs::read_to_string(&host_other).unwrap(), "host-other\n");
        drop(c_stage);

        // --- Agy follow-up ---
        let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
        let agy_brain = agy_dir.join("brain");
        let agy_convs = agy_dir.join("conversations");
        let agy_coord_board = agy_brain.join("coordinator-conv").join("board.jsonl");
        let agy_own_tx = agy_brain.join("resume-agy-001").join("transcript.jsonl");
        let agy_coord_db = agy_convs.join("coordinator-conv.db");
        let agy_own_db = agy_convs.join("resume-agy-001.db");
        let agy_own_wal = agy_convs.join("resume-agy-001.db-wal");
        let agy_own_shm = agy_convs.join("resume-agy-001.db-shm");
        let agy_own_pb = agy_convs.join("resume-agy-001.pb");
        fs::create_dir_all(agy_coord_board.parent().unwrap()).unwrap();
        fs::create_dir_all(agy_own_tx.parent().unwrap()).unwrap();
        fs::create_dir_all(&agy_convs).unwrap();
        fs::write(&agy_coord_board, "coord-board\n").unwrap();
        fs::write(&agy_own_tx, "agy-1\n").unwrap();
        fs::write(&agy_coord_db, "coord-db\n").unwrap();
        fs::write(&agy_own_db, "agy-db-1\n").unwrap();
        fs::write(&agy_own_wal, "stale-wal-1\n").unwrap();
        fs::write(&agy_own_shm, "stale-shm-1\n").unwrap();
        fs::write(&agy_own_pb, "agy-pb-1\n").unwrap();

        let a_stage = SessionStaging::prepare_with_home(
            HarnessKind::Agy,
            "resume-agy",
            Some("resume-agy-001"),
            Some(&fake_home),
        )
        .unwrap();
        let a_spec = SandboxSpec {
            harness: HarnessKind::Agy,
            session_staging_dir: Some(a_stage.session_dir().to_path_buf()),
            empty_history_file: Some(a_stage.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: a_stage.agy_conversations_dir().map(Path::to_path_buf),
            agy_ephemeral_masks_dir: a_stage.agy_ephemeral_masks_dir().map(Path::to_path_buf),
            ..c_spec.clone()
        };
        for (own_path, expected) in [
            (&agy_own_tx, "agy-1\n"),
            (&agy_own_db, "agy-db-1\n"),
            (&agy_own_wal, "stale-wal-1\n"),
            (&agy_own_shm, "stale-shm-1\n"),
            (&agy_own_pb, "agy-pb-1\n"),
        ] {
            let a_read_own = build_sandboxed_command_with_home(
                Path::new("/usr/bin/cat"),
                &[own_path],
                &a_spec,
                Some(&fake_home),
            )
            .unwrap()
            .output()
            .await
            .unwrap();
            assert!(
                a_read_own.status.success(),
                "own resumed Agy file {} must be readable inside bwrap",
                own_path.display()
            );
            assert_eq!(String::from_utf8_lossy(&a_read_own.stdout), expected);
        }
        for foreign in [&agy_coord_board, &agy_coord_db] {
            let a_read_coord = build_sandboxed_command_with_home(
                Path::new("/usr/bin/cat"),
                &[foreign],
                &a_spec,
                Some(&fake_home),
            )
            .unwrap()
            .output()
            .await
            .unwrap();
            assert!(
                !a_read_coord.status.success(),
                "foreign Agy file {} must remain invisible during resume",
                foreign.display()
            );
        }

        // Worker updates own brain + conversations DB (checkpointing WAL/SHM by removing them),
        // AND tries to poison coordinator-conv in both brain/ and conversations/.
        let a_mut = build_sandboxed_command_with_home(
            Path::new("/bin/sh"),
            &[
                OsStr::new("-c"),
                OsStr::new(
                    "printf 'agy-2\\n' >> \"$1/resume-agy-001/transcript.jsonl\" && \
                     mkdir -p \"$1/coordinator-conv\" && \
                     printf 'poison-coord\\n' > \"$1/coordinator-conv/board.jsonl\" && \
                     printf 'agy-db-2\\n' > \"$2/resume-agy-001.db\" && \
                     rm -f \"$2/resume-agy-001.db-wal\" \"$2/resume-agy-001.db-shm\" && \
                     printf 'agy-pb-2\\n' > \"$2/resume-agy-001.pb\" && \
                     printf 'poison-coord-db\\n' > \"$2/coordinator-conv.db\"",
                ),
                OsStr::new("_"),
                agy_brain.as_os_str(),
                agy_convs.as_os_str(),
            ],
            &a_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(a_mut.status.success());
        let a_stats = a_stage.commit(Some("coordinator-conv")).unwrap();
        assert_eq!(a_stats.files_copied, 3);
        assert_eq!(fs::read_to_string(&agy_own_tx).unwrap(), "agy-1\nagy-2\n");
        assert_eq!(fs::read_to_string(&agy_own_db).unwrap(), "agy-db-2\n");
        assert_eq!(fs::read_to_string(&agy_own_pb).unwrap(), "agy-pb-2\n");
        assert!(
            !agy_own_wal.exists(),
            "stale host .db-wal must be removed when checkpointed .db commits cleanly"
        );
        assert!(
            !agy_own_shm.exists(),
            "stale host .db-shm must be removed when checkpointed .db commits cleanly"
        );
        assert_eq!(
            fs::read_to_string(&agy_coord_board).unwrap(),
            "coord-board\n"
        );
        assert_eq!(fs::read_to_string(&agy_coord_db).unwrap(), "coord-db\n");
        drop(a_stage);

        // --- Codex follow-up ---
        let codex_sessions = fake_home.join(".codex").join("sessions");
        let codex_other = codex_sessions
            .join("2026")
            .join("12")
            .join("01")
            .join("rollout-other.jsonl");
        let codex_own = codex_sessions
            .join("2026")
            .join("12")
            .join("01")
            .join("rollout-resume-codex-001.jsonl");
        fs::create_dir_all(codex_other.parent().unwrap()).unwrap();
        fs::write(&codex_other, "codex-other\n").unwrap();
        fs::write(&codex_own, "codex-1\n").unwrap();

        let x_stage = SessionStaging::prepare_with_home(
            HarnessKind::Codex,
            "resume-codex",
            Some("resume-codex-001"),
            Some(&fake_home),
        )
        .unwrap();
        let x_spec = SandboxSpec {
            harness: HarnessKind::Codex,
            session_staging_dir: Some(x_stage.session_dir().to_path_buf()),
            empty_history_file: Some(x_stage.empty_history_file().to_path_buf()),
            ..c_spec
        };
        let x_read_own = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cat"),
            &[&codex_own],
            &x_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(x_read_own.status.success());
        assert_eq!(String::from_utf8_lossy(&x_read_own.stdout), "codex-1\n");
        let x_read_other = build_sandboxed_command_with_home(
            Path::new("/usr/bin/cat"),
            &[&codex_other],
            &x_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(!x_read_other.status.success());

        let x_mut = build_sandboxed_command_with_home(
            Path::new("/bin/sh"),
            &[
                OsStr::new("-c"),
                OsStr::new(
                    "printf 'codex-2\\n' >> \"$1/2026/12/01/rollout-resume-codex-001.jsonl\" && \
                     printf 'poison-other\\n' > \"$1/2026/12/01/rollout-other.jsonl\"",
                ),
                OsStr::new("_"),
                codex_sessions.as_os_str(),
            ],
            &x_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(x_mut.status.success());
        let x_stats = x_stage.commit(Some("other")).unwrap();
        assert_eq!(x_stats.files_copied, 1);
        assert_eq!(
            fs::read_to_string(&codex_own).unwrap(),
            "codex-1\ncodex-2\n"
        );
        assert_eq!(fs::read_to_string(&codex_other).unwrap(), "codex-other\n");
        drop(x_stage);

        let _ = fs::remove_dir_all(&fake_home);
    }

    /// Deterministic non-bwrap unit test proving `SessionStaging` brand-new create-only copy-back,
    /// forged-ID refusal, reserved `memory` refusal, follow-up selective seeding + anti-tamper,
    /// and RAII `Drop` cleanup across Claude, Codex, and Agy.
    #[test]
    fn session_staging_brand_new_resume_forged_id_and_drop_cleanup() {
        let raw_home =
            std::env::temp_dir().join(format!("orca-staging-unit-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&raw_home).unwrap();
        let fake_home = fs::canonicalize(&raw_home).unwrap();

        // Pre-populate foreign host sessions for all 3 harnesses.
        let claude_projects = fake_home.join(".claude").join("projects");
        let host_mem = claude_projects
            .join("-home-orca")
            .join("memory")
            .join("MEMORY.md");
        let host_c_other = claude_projects
            .join("-home-orca-Work-orca")
            .join("other-session.jsonl");
        fs::create_dir_all(host_mem.parent().unwrap()).unwrap();
        fs::create_dir_all(host_c_other.parent().unwrap()).unwrap();
        fs::write(&host_mem, "orig-memory\n").unwrap();
        fs::write(&host_c_other, "orig-other-claude\n").unwrap();

        let codex_sessions = fake_home.join(".codex").join("sessions");
        let host_x_other = codex_sessions
            .join("2026")
            .join("12")
            .join("01")
            .join("rollout-2026-12-01-other-codex-0001.jsonl");
        fs::create_dir_all(host_x_other.parent().unwrap()).unwrap();
        fs::write(&host_x_other, "orig-other-codex\n").unwrap();

        let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
        let agy_brain = agy_dir.join("brain");
        let agy_convs = agy_dir.join("conversations");
        let host_a_coord = agy_brain.join("coordinator-conv").join("board.jsonl");
        let host_a_coord_db = agy_convs.join("coordinator-conv.db");
        let host_a_foreign_db = agy_convs.join("foreign-conv-only.db");
        fs::create_dir_all(host_a_coord.parent().unwrap()).unwrap();
        fs::create_dir_all(&agy_convs).unwrap();
        fs::write(&host_a_coord, "orig-coord-board\n").unwrap();
        fs::write(&host_a_coord_db, "orig-coord-db\n").unwrap();
        fs::write(&host_a_foreign_db, "orig-foreign-db\n").unwrap();

        // Invalid resume IDs and reserved Claude "memory" ID MUST fail closed in `prepare`.
        assert!(SessionStaging::prepare_with_home(
            HarnessKind::Claude,
            "bad-id",
            Some("../escape"),
            Some(&fake_home),
        )
        .is_err());
        assert!(SessionStaging::prepare_with_home(
            HarnessKind::Claude,
            "bad-mem",
            Some("memory"),
            Some(&fake_home),
        )
        .is_err());

        // 1. Claude brand-new: forged ID & "memory" fail; None copies nothing; new ID copies ONLY own.
        let c_stage = SessionStaging::prepare_with_home(
            HarnessKind::Claude,
            "job/with:unsafe..chars",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let c_root = c_stage.staging_root().to_path_buf();
        assert!(c_stage.session_dir().is_dir());
        assert!(c_stage.empty_history_file().is_file());
        assert!(c_stage.agy_conversations_dir().is_none());
        assert!(c_stage.agy_ephemeral_masks_dir().is_none());
        assert_eq!(fs::metadata(c_stage.empty_history_file()).unwrap().len(), 0);
        #[cfg(unix)]
        {
            assert_eq!(
                fs::metadata(&c_root).unwrap().permissions().mode() & 0o777,
                0o700
            );
            assert_eq!(
                fs::metadata(c_stage.session_dir())
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o700
            );
            assert_eq!(
                fs::metadata(c_stage.empty_history_file())
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o600
            );
        }

        fs::create_dir_all(c_stage.session_dir().join("-home-orca").join("memory")).unwrap();
        fs::create_dir_all(
            c_stage
                .session_dir()
                .join("-home-orca-Work-orca")
                .join("new-sess-1"),
        )
        .unwrap();
        fs::write(
            c_stage
                .session_dir()
                .join("-home-orca")
                .join("memory")
                .join("MEMORY.md"),
            "poison\n",
        )
        .unwrap();
        fs::write(
            c_stage
                .session_dir()
                .join("-home-orca-Work-orca")
                .join("other-session.jsonl"),
            "poison\n",
        )
        .unwrap();
        fs::write(
            c_stage
                .session_dir()
                .join("-home-orca-Work-orca")
                .join("new-sess-1.jsonl"),
            "claude-turn-1\n",
        )
        .unwrap();
        fs::write(
            c_stage
                .session_dir()
                .join("-home-orca-Work-orca")
                .join("new-sess-1")
                .join("tool.txt"),
            "tool-out\n",
        )
        .unwrap();

        assert_eq!(c_stage.commit(None).unwrap().files_copied, 0);
        assert!(c_stage.commit(Some("other-session")).is_err());
        assert!(c_stage.commit(Some("memory")).is_err());
        let c_stats = c_stage.commit(Some("new-sess-1")).unwrap();
        assert_eq!(c_stats.files_copied, 2);
        assert_eq!(fs::read_to_string(&host_mem).unwrap(), "orig-memory\n");
        assert_eq!(
            fs::read_to_string(&host_c_other).unwrap(),
            "orig-other-claude\n"
        );
        assert_eq!(
            fs::read_to_string(
                claude_projects
                    .join("-home-orca-Work-orca")
                    .join("new-sess-1.jsonl")
            )
            .unwrap(),
            "claude-turn-1\n"
        );
        drop(c_stage);
        assert!(!c_root.exists(), "Drop must remove staging root directory");

        // 2. Claude follow-up resume: seeds ONLY `new-sess-1` (NOT memory or other-session),
        //    ignores forged stdout ID, blocks rogue project slug, atomically updates ONLY `new-sess-1`.
        let c_res = SessionStaging::prepare_with_home(
            HarnessKind::Claude,
            "job-resume-c",
            Some("new-sess-1"),
            Some(&fake_home),
        )
        .unwrap();
        assert!(c_res
            .session_dir()
            .join("-home-orca-Work-orca")
            .join("new-sess-1.jsonl")
            .is_file());
        assert!(c_res
            .session_dir()
            .join("-home-orca-Work-orca")
            .join("new-sess-1")
            .join("tool.txt")
            .is_file());
        assert!(!c_res
            .session_dir()
            .join("-home-orca")
            .join("memory")
            .exists());
        assert!(!c_res
            .session_dir()
            .join("-home-orca-Work-orca")
            .join("other-session.jsonl")
            .exists());

        fs::write(
            c_res
                .session_dir()
                .join("-home-orca-Work-orca")
                .join("new-sess-1.jsonl"),
            "claude-turn-1\nclaude-turn-2\n",
        )
        .unwrap();
        fs::create_dir_all(c_res.session_dir().join("-home-orca-rogue")).unwrap();
        fs::write(
            c_res
                .session_dir()
                .join("-home-orca-rogue")
                .join("new-sess-1.jsonl"),
            "rogue-slug\n",
        )
        .unwrap();
        fs::create_dir_all(c_res.session_dir().join("-home-orca").join("memory")).unwrap();
        fs::write(
            c_res
                .session_dir()
                .join("-home-orca")
                .join("memory")
                .join("MEMORY.md"),
            "poison-mem\n",
        )
        .unwrap();
        let c_res_stats = c_res.commit(Some("other-session")).unwrap();
        assert_eq!(c_res_stats.files_copied, 2);
        assert_eq!(
            fs::read_to_string(
                claude_projects
                    .join("-home-orca-Work-orca")
                    .join("new-sess-1.jsonl")
            )
            .unwrap(),
            "claude-turn-1\nclaude-turn-2\n"
        );
        assert!(!claude_projects.join("-home-orca-rogue").exists());
        assert_eq!(fs::read_to_string(&host_mem).unwrap(), "orig-memory\n");
        assert_eq!(
            fs::read_to_string(&host_c_other).unwrap(),
            "orig-other-claude\n"
        );
        drop(c_res);

        // 3. Codex brand-new + follow-up resume + companion file.
        let x_stage = SessionStaging::prepare_with_home(
            HarnessKind::Codex,
            "job-new-x",
            None,
            Some(&fake_home),
        )
        .unwrap();
        fs::create_dir_all(x_stage.session_dir().join("2026/12/01")).unwrap();
        fs::write(
            x_stage
                .session_dir()
                .join("2026/12/01/rollout-2026-12-01-other-codex-0001.jsonl"),
            "poison\n",
        )
        .unwrap();
        fs::write(
            x_stage
                .session_dir()
                .join("2026/12/01/rollout-2026-12-01-codex-new-0001.jsonl"),
            "codex-turn-1\n",
        )
        .unwrap();
        assert!(x_stage.commit(Some("other-codex-0001")).is_err());
        assert_eq!(
            fs::read_to_string(&host_x_other).unwrap(),
            "orig-other-codex\n"
        );
        assert_eq!(
            x_stage.commit(Some("codex-new-0001")).unwrap().files_copied,
            1
        );
        drop(x_stage);

        let x_res = SessionStaging::prepare_with_home(
            HarnessKind::Codex,
            "job-res-x",
            Some("codex-new-0001"),
            Some(&fake_home),
        )
        .unwrap();
        assert!(x_res
            .session_dir()
            .join("2026/12/01/rollout-2026-12-01-codex-new-0001.jsonl")
            .is_file());
        assert!(!x_res
            .session_dir()
            .join("2026/12/01/rollout-2026-12-01-other-codex-0001.jsonl")
            .exists());
        fs::write(
            x_res
                .session_dir()
                .join("2026/12/01/rollout-2026-12-01-codex-new-0001.jsonl"),
            "codex-turn-1\ncodex-turn-2\n",
        )
        .unwrap();
        fs::write(
            x_res
                .session_dir()
                .join("2026/12/01/rollout-2026-12-01-other-codex-0001.jsonl"),
            "poison\n",
        )
        .unwrap();
        assert_eq!(
            x_res.commit(Some("other-codex-0001")).unwrap().files_copied,
            1
        );
        assert_eq!(
            fs::read_to_string(
                codex_sessions.join("2026/12/01/rollout-2026-12-01-codex-new-0001.jsonl")
            )
            .unwrap(),
            "codex-turn-1\ncodex-turn-2\n"
        );
        assert_eq!(
            fs::read_to_string(&host_x_other).unwrap(),
            "orig-other-codex\n"
        );
        drop(x_res);

        // 4. Agy brand-new + follow-up resume (preserving `.system_generated/` AND `conversations/`).
        let a_stage = SessionStaging::prepare_with_home(
            HarnessKind::Agy,
            "job-new-a",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let a_convs_stage = a_stage
            .agy_conversations_dir()
            .expect("Agy staging must expose conversations dir");
        let a_masks_stage = a_stage
            .agy_ephemeral_masks_dir()
            .expect("Agy staging must expose ephemeral_masks dir");
        assert!(a_convs_stage.is_dir());
        assert!(a_masks_stage.is_dir());
        #[cfg(unix)]
        {
            assert_eq!(
                fs::metadata(a_convs_stage).unwrap().permissions().mode() & 0o777,
                0o700
            );
            assert_eq!(
                fs::metadata(a_masks_stage).unwrap().permissions().mode() & 0o777,
                0o700
            );
        }
        for mask_name in AGY_EPHEMERAL_MASK_FILES {
            let mp = a_masks_stage.join(mask_name);
            assert!(mp.is_file(), "missing ephemeral mask file {mask_name}");
            assert_eq!(fs::metadata(&mp).unwrap().len(), 0);
            #[cfg(unix)]
            assert_eq!(
                fs::metadata(&mp).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }

        fs::create_dir_all(a_stage.session_dir().join("coordinator-conv")).unwrap();
        fs::write(
            a_stage
                .session_dir()
                .join("coordinator-conv")
                .join("board.jsonl"),
            "poison\n",
        )
        .unwrap();
        fs::write(a_convs_stage.join("coordinator-conv.db"), "poison-db\n").unwrap();
        fs::write(
            a_convs_stage.join("foreign-conv-only.db"),
            "poison-foreign-db\n",
        )
        .unwrap();
        fs::create_dir_all(
            a_stage
                .session_dir()
                .join("agy-new-1")
                .join(".system_generated")
                .join("logs"),
        )
        .unwrap();
        fs::write(
            a_stage
                .session_dir()
                .join("agy-new-1")
                .join(".system_generated")
                .join("logs")
                .join("transcript.jsonl"),
            "agy-turn-1\n",
        )
        .unwrap();
        fs::write(a_convs_stage.join("agy-new-1.db"), "agy-sqlite-turn-1\n").unwrap();
        fs::write(a_convs_stage.join("agy-new-1.db-wal"), "agy-wal-turn-1\n").unwrap();
        fs::write(a_convs_stage.join("agy-new-1.db-shm"), "agy-shm-turn-1\n").unwrap();
        fs::write(a_convs_stage.join("agy-new-1.pb"), "agy-pb-turn-1\n").unwrap();

        assert!(a_stage.host_session_exists("coordinator-conv"));
        assert!(a_stage.host_session_exists("foreign-conv-only"));
        assert!(!a_stage.host_session_exists("agy-new-1"));
        assert!(a_stage.commit(Some("coordinator-conv")).is_err());
        assert!(a_stage.commit(Some("foreign-conv-only")).is_err());
        assert_eq!(
            fs::read_to_string(&host_a_coord).unwrap(),
            "orig-coord-board\n"
        );
        assert_eq!(
            fs::read_to_string(&host_a_coord_db).unwrap(),
            "orig-coord-db\n"
        );
        assert_eq!(
            fs::read_to_string(&host_a_foreign_db).unwrap(),
            "orig-foreign-db\n"
        );
        assert_eq!(a_stage.commit(Some("agy-new-1")).unwrap().files_copied, 5);
        assert_eq!(
            fs::read_to_string(agy_convs.join("agy-new-1.db")).unwrap(),
            "agy-sqlite-turn-1\n"
        );
        assert_eq!(
            fs::read_to_string(agy_convs.join("agy-new-1.db-wal")).unwrap(),
            "agy-wal-turn-1\n"
        );
        assert_eq!(
            fs::read_to_string(agy_convs.join("agy-new-1.db-shm")).unwrap(),
            "agy-shm-turn-1\n"
        );
        assert_eq!(
            fs::read_to_string(agy_convs.join("agy-new-1.pb")).unwrap(),
            "agy-pb-turn-1\n"
        );
        #[cfg(unix)]
        assert_eq!(
            fs::metadata(agy_convs.join("agy-new-1.db"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        drop(a_stage);

        let a_res = SessionStaging::prepare_with_home(
            HarnessKind::Agy,
            "job-res-a",
            Some("agy-new-1"),
            Some(&fake_home),
        )
        .unwrap();
        let a_res_convs = a_res.agy_conversations_dir().unwrap();
        assert!(a_res
            .session_dir()
            .join("agy-new-1/.system_generated/logs/transcript.jsonl")
            .is_file());
        assert!(a_res_convs.join("agy-new-1.db").is_file());
        assert!(a_res_convs.join("agy-new-1.db-wal").is_file());
        assert!(a_res_convs.join("agy-new-1.db-shm").is_file());
        assert!(a_res_convs.join("agy-new-1.pb").is_file());
        assert!(!a_res.session_dir().join("coordinator-conv").exists());
        assert!(!a_res_convs.join("coordinator-conv.db").exists());
        assert!(!a_res_convs.join("foreign-conv-only.db").exists());

        // Simulate turn 2 with clean SQLite WAL checkpoint (removing staged -wal and -shm).
        fs::write(
            a_res
                .session_dir()
                .join("agy-new-1/.system_generated/logs/transcript.jsonl"),
            "agy-turn-1\nagy-turn-2\n",
        )
        .unwrap();
        fs::write(a_res_convs.join("agy-new-1.db"), "agy-sqlite-turn-2\n").unwrap();
        fs::remove_file(a_res_convs.join("agy-new-1.db-wal")).unwrap();
        fs::remove_file(a_res_convs.join("agy-new-1.db-shm")).unwrap();
        fs::write(a_res_convs.join("agy-new-1.pb"), "agy-pb-turn-2\n").unwrap();
        fs::create_dir_all(a_res.session_dir().join("coordinator-conv")).unwrap();
        fs::write(
            a_res.session_dir().join("coordinator-conv/board.jsonl"),
            "poison\n",
        )
        .unwrap();
        fs::write(a_res_convs.join("coordinator-conv.db"), "poison-db\n").unwrap();

        assert_eq!(
            a_res.commit(Some("coordinator-conv")).unwrap().files_copied,
            3
        );
        assert_eq!(
            fs::read_to_string(agy_brain.join("agy-new-1/.system_generated/logs/transcript.jsonl"))
                .unwrap(),
            "agy-turn-1\nagy-turn-2\n"
        );
        assert_eq!(
            fs::read_to_string(agy_convs.join("agy-new-1.db")).unwrap(),
            "agy-sqlite-turn-2\n"
        );
        assert_eq!(
            fs::read_to_string(agy_convs.join("agy-new-1.pb")).unwrap(),
            "agy-pb-turn-2\n"
        );
        assert!(
            !agy_convs.join("agy-new-1.db-wal").exists(),
            "stale host .db-wal must be cleaned up when checkpointed .db commits"
        );
        assert!(
            !agy_convs.join("agy-new-1.db-shm").exists(),
            "stale host .db-shm must be cleaned up when checkpointed .db commits"
        );
        assert_eq!(
            fs::read_to_string(&host_a_coord).unwrap(),
            "orig-coord-board\n"
        );
        assert_eq!(
            fs::read_to_string(&host_a_coord_db).unwrap(),
            "orig-coord-db\n"
        );
        drop(a_res);

        let _ = fs::remove_dir_all(&fake_home);
    }

    /// Symlink attack immunity, FIFO non-blocking skip, host symlink refusal, depth cap,
    /// `chmod 0000` drop cleanup, and `cleanup_stale_session_staging_in`.
    #[cfg(unix)]
    #[test]
    fn session_staging_symlink_fifo_host_symlink_limits_and_stale_cleanup() {
        let raw_home =
            std::env::temp_dir().join(format!("orca-staging-sym-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&raw_home).unwrap();
        let fake_home = fs::canonicalize(&raw_home).unwrap();

        // (a) Agy: worker plants symlink to `/etc/passwd` + FIFO inside staged `<new-id>/`
        //     alongside a legitimate file -> symlink & FIFO skipped, never created or leaked!
        let a_stage =
            SessionStaging::prepare_with_home(HarnessKind::Agy, "sym-agy", None, Some(&fake_home))
                .unwrap();
        let staged_conv = a_stage.session_dir().join("sym-agy-001");
        fs::create_dir_all(&staged_conv).unwrap();
        fs::write(staged_conv.join("good.json"), "{\"ok\":true}\n").unwrap();
        std::os::unix::fs::symlink("/etc/passwd", staged_conv.join("passwd_leak.txt")).unwrap();
        let fifo_path = staged_conv.join("hang.fifo");
        let _ = std::process::Command::new("mkfifo")
            .arg(&fifo_path)
            .status();

        let stats = a_stage.commit(Some("sym-agy-001")).unwrap();
        assert_eq!(stats.files_copied, 1);
        assert!(stats.skipped_entries >= 1);
        let host_conv = fake_home
            .join(".gemini")
            .join("antigravity-cli")
            .join("brain")
            .join("sym-agy-001");
        assert_eq!(
            fs::read_to_string(host_conv.join("good.json")).unwrap(),
            "{\"ok\":true}\n"
        );
        assert!(
            fs::symlink_metadata(host_conv.join("passwd_leak.txt")).is_err(),
            "symlink to /etc/passwd MUST NOT be copied or created on host"
        );
        assert!(fs::symlink_metadata(host_conv.join("hang.fifo")).is_err());

        // Top-level symlinked conversation dir in Agy staging MUST be rejected.
        std::os::unix::fs::symlink("/etc", a_stage.session_dir().join("sym-agy-root")).unwrap();
        assert!(a_stage.commit(Some("sym-agy-root")).is_err());

        // Symlinked or FIFO companion file in Agy `conversations/` staging MUST fail closed
        // BEFORE writing anything to host `brain/` or `conversations/`.
        let sym_conv_brain = a_stage.session_dir().join("sym-conv-db-001");
        fs::create_dir_all(&sym_conv_brain).unwrap();
        fs::write(sym_conv_brain.join("good.txt"), "ok\n").unwrap();
        std::os::unix::fs::symlink(
            "/etc/passwd",
            a_stage
                .agy_conversations_dir()
                .unwrap()
                .join("sym-conv-db-001.db"),
        )
        .unwrap();
        assert!(a_stage.commit(Some("sym-conv-db-001")).is_err());
        assert!(
            !fake_home
                .join(".gemini/antigravity-cli/brain/sym-conv-db-001")
                .exists(),
            "symlinked staged conversations/<id>.db MUST reject before writing brain/<id>/"
        );
        assert!(fs::symlink_metadata(
            fake_home.join(".gemini/antigravity-cli/conversations/sym-conv-db-001.db")
        )
        .is_err());

        let fifo_conv_brain = a_stage.session_dir().join("fifo-conv-db-001");
        fs::create_dir_all(&fifo_conv_brain).unwrap();
        fs::write(fifo_conv_brain.join("good.txt"), "ok\n").unwrap();
        let fifo_db = a_stage
            .agy_conversations_dir()
            .unwrap()
            .join("fifo-conv-db-001.db");
        let _ = std::process::Command::new("mkfifo").arg(&fifo_db).status();
        if fs::symlink_metadata(&fifo_db).is_ok() {
            assert!(a_stage.commit(Some("fifo-conv-db-001")).is_err());
            assert!(!fake_home
                .join(".gemini/antigravity-cli/brain/fifo-conv-db-001")
                .exists());
        }
        drop(a_stage);

        // (b) Claude & Codex: symlinked `.jsonl` pointing to `/etc/passwd` MUST be skipped!
        let c_stage = SessionStaging::prepare_with_home(
            HarnessKind::Claude,
            "sym-claude",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let c_slug = c_stage.session_dir().join("-home-orca-Work-orca");
        fs::create_dir_all(&c_slug).unwrap();
        std::os::unix::fs::symlink("/etc/passwd", c_slug.join("sym-claude-001.jsonl")).unwrap();
        let c_stats = c_stage.commit(Some("sym-claude-001")).unwrap();
        assert_eq!(c_stats.files_copied, 0);
        assert!(c_stats.skipped_entries >= 1);
        assert!(fs::symlink_metadata(
            fake_home.join(".claude/projects/-home-orca-Work-orca/sym-claude-001.jsonl")
        )
        .is_err());
        drop(c_stage);

        let x_stage = SessionStaging::prepare_with_home(
            HarnessKind::Codex,
            "sym-codex",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let x_day = x_stage.session_dir().join("2026/12/01");
        fs::create_dir_all(&x_day).unwrap();
        std::os::unix::fs::symlink("/etc/passwd", x_day.join("rollout-sym-codex-001.jsonl"))
            .unwrap();
        let x_stats = x_stage.commit(Some("sym-codex-001")).unwrap();
        assert_eq!(x_stats.files_copied, 0);
        assert!(x_stats.skipped_entries >= 1);
        assert!(fs::symlink_metadata(
            fake_home.join(".codex/sessions/2026/12/01/rollout-sym-codex-001.jsonl")
        )
        .is_err());
        drop(x_stage);

        // (c) Host symlink refusal: if host `~/.codex/sessions` is a symlink, commit refuses!
        let decoy_host = fake_home.join("decoy-host-dir");
        fs::create_dir_all(&decoy_host).unwrap();
        fs::create_dir_all(fake_home.join(".codex")).unwrap();
        let host_codex_sess = fake_home.join(".codex").join("sessions");
        if host_codex_sess.exists() {
            fs::remove_dir_all(&host_codex_sess).unwrap();
        }
        std::os::unix::fs::symlink(&decoy_host, &host_codex_sess).unwrap();
        let x_host_sym = SessionStaging::prepare_with_home(
            HarnessKind::Codex,
            "host-sym-codex",
            None,
            Some(&fake_home),
        )
        .unwrap();
        fs::create_dir_all(x_host_sym.session_dir().join("2026/12/01")).unwrap();
        fs::write(
            x_host_sym
                .session_dir()
                .join("2026/12/01/rollout-hostsym-0001.jsonl"),
            "hello\n",
        )
        .unwrap();
        assert!(
            x_host_sym.commit(Some("hostsym-0001")).is_err(),
            "commit MUST refuse to traverse host symlink ~/.codex/sessions"
        );
        assert!(!decoy_host.join("2026").exists());
        drop(x_host_sym);

        // (d) Depth limit (> MAX_SESSION_COPY_DEPTH) is rejected cleanly BEFORE writing conversations/.
        let deep_stage =
            SessionStaging::prepare_with_home(HarnessKind::Agy, "deep-agy", None, Some(&fake_home))
                .unwrap();
        let mut deep_dir = deep_stage.session_dir().join("deep-conv-001");
        for i in 0..=(MAX_SESSION_COPY_DEPTH + 1) {
            deep_dir.push(format!("d{i}"));
        }
        fs::create_dir_all(&deep_dir).unwrap();
        fs::write(deep_dir.join("leaf.txt"), "too-deep\n").unwrap();
        fs::write(
            deep_stage
                .agy_conversations_dir()
                .unwrap()
                .join("deep-conv-001.db"),
            "valid-db\n",
        )
        .unwrap();
        assert!(deep_stage.commit(Some("deep-conv-001")).is_err());
        assert!(
            !fake_home
                .join(".gemini/antigravity-cli/conversations/deep-conv-001.db")
                .exists(),
            "over-depth brain/<id> pre-validation MUST fail before writing conversations/<id>.db"
        );
        drop(deep_stage);

        // Host symlinked `~/.gemini/antigravity-cli/conversations` refuses commit with zero writes!
        let decoy_agy_convs = fake_home.join("decoy-agy-convs");
        fs::create_dir_all(&decoy_agy_convs).unwrap();
        let host_agy_convs = fake_home
            .join(".gemini")
            .join("antigravity-cli")
            .join("conversations");
        if fs::symlink_metadata(&host_agy_convs).is_ok() {
            let _ = fs::remove_dir_all(&host_agy_convs);
        }
        std::os::unix::fs::symlink(&decoy_agy_convs, &host_agy_convs).unwrap();
        let agy_host_sym = SessionStaging::prepare_with_home(
            HarnessKind::Agy,
            "host-sym-agy",
            None,
            Some(&fake_home),
        )
        .unwrap();
        fs::create_dir_all(agy_host_sym.session_dir().join("hostsym-agy-001")).unwrap();
        fs::write(
            agy_host_sym
                .session_dir()
                .join("hostsym-agy-001")
                .join("ok.txt"),
            "ok\n",
        )
        .unwrap();
        fs::write(
            agy_host_sym
                .agy_conversations_dir()
                .unwrap()
                .join("hostsym-agy-001.db"),
            "db\n",
        )
        .unwrap();
        assert!(agy_host_sym.commit(Some("hostsym-agy-001")).is_err());
        assert!(!decoy_agy_convs.join("hostsym-agy-001.db").exists());
        assert!(!fake_home
            .join(".gemini/antigravity-cli/brain/hostsym-agy-001")
            .exists());
        drop(agy_host_sym);

        // (e) Malicious `chmod 0000` inside staging is cleaned up cleanly on `Drop`.
        let chmod_stage = SessionStaging::prepare_with_home(
            HarnessKind::Agy,
            "chmod-drop",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let chmod_root = chmod_stage.staging_root().to_path_buf();
        let locked_dir = chmod_stage.session_dir().join("locked");
        fs::create_dir_all(&locked_dir).unwrap();
        fs::write(locked_dir.join("file.txt"), "x\n").unwrap();
        fs::set_permissions(&locked_dir, fs::Permissions::from_mode(0o000)).unwrap();
        drop(chmod_stage);
        assert!(
            !chmod_root.exists(),
            "Drop must restore permissions and remove chmod-0000 staging dir"
        );

        // (f) `cleanup_stale_session_staging_in` sweeps leftover dirs (including `chmod 0000`)
        //     and unlinks stale symlinks without following targets.
        let stale_base = fake_home.join("stale-base");
        let stale_job = stale_base.join("old-job-1234");
        let stale_locked = stale_job.join("locked");
        let victim_dir = fake_home.join("victim-must-survive");
        fs::create_dir_all(&stale_locked).unwrap();
        fs::create_dir_all(&victim_dir).unwrap();
        fs::write(victim_dir.join("keep.txt"), "keep\n").unwrap();
        fs::write(stale_locked.join("x.txt"), "stale\n").unwrap();
        fs::set_permissions(&stale_locked, fs::Permissions::from_mode(0o000)).unwrap();
        std::os::unix::fs::symlink(&victim_dir, stale_base.join("evil-link")).unwrap();

        let swept = cleanup_stale_session_staging_in(&stale_base);
        assert_eq!(swept, 2);
        assert!(!stale_job.exists());
        assert!(fs::symlink_metadata(stale_base.join("evil-link")).is_err());
        assert_eq!(
            fs::read_to_string(victim_dir.join("keep.txt")).unwrap(),
            "keep\n",
            "stale cleanup MUST NOT follow symlinks"
        );

        let _ = fs::remove_dir_all(&fake_home);
    }

    /// Legacy `bwrap < 0.9` fallback argv verification AND fail-closed enforcement on
    /// `JobMode::Execute`: verifies expanded `--ro-bind` lists + session quarantine on
    /// `use_tmp_overlay = false`, and proves a mock `bwrap < 0.9` binary (without `--tmp-overlay`)
    /// fails closed with `HarnessError::SandboxUnavailable` on `JobMode::Execute` under both
    /// `Bwrap` and `Auto` while succeeding in `JobMode::Plan`.
    #[cfg(unix)]
    #[test]
    fn bwrap_legacy_fallback_argv_and_execute_fail_closed() {
        let raw_home =
            std::env::temp_dir().join(format!("orca-legacy-bwrap-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&raw_home).unwrap();
        let fake_home = fs::canonicalize(&raw_home).unwrap();
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&workdir).unwrap();

        // Populate all Claude, Codex, and Agy config/plugin/skill/session paths.
        let claude_dir = fake_home.join(".claude");
        for d in [
            "hooks", "plugins", "agents", "commands", "skills", "chrome", "projects", "sessions",
        ] {
            fs::create_dir_all(claude_dir.join(d)).unwrap();
        }
        for sub in CLAUDE_QUARANTINE_SUBDIRS {
            fs::create_dir_all(claude_dir.join(sub)).unwrap();
        }
        for f in [
            "settings.json",
            "settings.local.json",
            "CLAUDE.md",
            "history.jsonl",
            "daemon.log",
        ] {
            fs::write(claude_dir.join(f), "{}\n").unwrap();
        }
        fs::write(fake_home.join(".claude.json"), "{}\n").unwrap();

        let codex_dir = fake_home.join(".codex");
        for d in ["hooks", "skills", "rules", "plugins", "sessions"] {
            fs::create_dir_all(codex_dir.join(d)).unwrap();
        }
        for sub in CODEX_QUARANTINE_SUBDIRS {
            fs::create_dir_all(codex_dir.join(sub)).unwrap();
        }
        for f in [
            "config.toml",
            "hooks.json",
            "AGENTS.md",
            "history.jsonl",
            "state_1.sqlite",
            "logs_1.sqlite-wal",
        ] {
            fs::write(codex_dir.join(f), "\n").unwrap();
        }

        let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
        for d in ["mcp", "bin", "builtin", "brain", "conversations"] {
            fs::create_dir_all(agy_dir.join(d)).unwrap();
        }
        for sub in AGY_QUARANTINE_SUBDIRS {
            fs::create_dir_all(agy_dir.join(sub)).unwrap();
        }
        fs::write(agy_dir.join("settings.json"), "{}\n").unwrap();
        fs::write(agy_dir.join("history.jsonl"), "{}\n").unwrap();
        for mask_file in AGY_EPHEMERAL_MASK_FILES {
            fs::write(agy_dir.join(mask_file), "host-state\n").unwrap();
        }
        let gemini_cfg = fake_home.join(".gemini").join("config");
        fs::create_dir_all(gemini_cfg.join("skills")).unwrap();
        fs::write(gemini_cfg.join("GEMINI.md"), "# rules\n").unwrap();

        let to_strs = |v: Vec<OsString>| -> Vec<String> {
            v.into_iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect()
        };

        // --- Claude fallback argv ---
        let c_stage = SessionStaging::prepare_with_home(
            HarnessKind::Claude,
            "legacy-c",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let c_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Claude,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: None,
            pasta_bin: None,
            config: SandboxConfig {
                isolate_worker_loopback: false,
                ..SandboxConfig::default()
            },
            session_staging_dir: Some(c_stage.session_dir().to_path_buf()),
            empty_history_file: Some(c_stage.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        let c_argv = to_strs(
            build_bwrap_argv_with_tmp_overlay(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &c_spec,
                Some(&fake_home),
                false,
            )
            .unwrap(),
        );
        for rel in [
            "plugins",
            "agents",
            "commands",
            "skills",
            "hooks",
            "chrome",
            "settings.json",
            "settings.local.json",
            "CLAUDE.md",
        ] {
            let p = claude_dir.join(rel).to_string_lossy().into_owned();
            assert!(
                c_argv.windows(3).any(|w| w == ["--ro-bind", &p, &p]),
                "legacy Claude fallback missing --ro-bind for {p}"
            );
        }
        let c_dlog = claude_dir.join("daemon.log").to_string_lossy().into_owned();
        assert!(
            c_argv
                .windows(3)
                .any(|w| w == ["--ro-bind", "/dev/null", &c_dlog]),
            "legacy Claude fallback missing /dev/null mask for daemon.log"
        );
        let c_sess = claude_dir.join("sessions").to_string_lossy().into_owned();
        let c_proj = claude_dir.join("projects").to_string_lossy().into_owned();
        let c_stage_str = c_stage.session_dir().to_string_lossy().into_owned();
        let c_hist = claude_dir
            .join("history.jsonl")
            .to_string_lossy()
            .into_owned();
        let c_empty_hist = c_stage.empty_history_file().to_string_lossy().into_owned();
        assert!(c_argv.windows(2).any(|w| w == ["--tmpfs", &c_sess]));
        assert!(c_argv
            .windows(3)
            .any(|w| w == ["--bind", &c_stage_str, &c_proj]));
        assert!(c_argv
            .windows(3)
            .any(|w| w == ["--bind", &c_empty_hist, &c_hist]));
        for sub in CLAUDE_QUARANTINE_SUBDIRS {
            let sp = claude_dir.join(sub).to_string_lossy().into_owned();
            assert!(
                c_argv.windows(2).any(|w| w == ["--tmpfs", &sp]),
                "legacy Claude fallback missing --tmpfs for {sp}"
            );
        }

        // --- Codex fallback argv ---
        let x_stage = SessionStaging::prepare_with_home(
            HarnessKind::Codex,
            "legacy-x",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let x_spec = SandboxSpec {
            harness: HarnessKind::Codex,
            session_staging_dir: Some(x_stage.session_dir().to_path_buf()),
            empty_history_file: Some(x_stage.empty_history_file().to_path_buf()),
            ..c_spec.clone()
        };
        let x_argv = to_strs(
            build_bwrap_argv_with_tmp_overlay(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &x_spec,
                Some(&fake_home),
                false,
            )
            .unwrap(),
        );
        for rel in [
            "skills",
            "hooks",
            "rules",
            "plugins",
            "config.toml",
            "hooks.json",
            "AGENTS.md",
        ] {
            let p = codex_dir.join(rel).to_string_lossy().into_owned();
            assert!(
                x_argv.windows(3).any(|w| w == ["--ro-bind", &p, &p]),
                "legacy Codex fallback missing --ro-bind for {p}"
            );
        }
        let x_sess = codex_dir.join("sessions").to_string_lossy().into_owned();
        let x_stage_str = x_stage.session_dir().to_string_lossy().into_owned();
        assert!(x_argv
            .windows(3)
            .any(|w| w == ["--bind", &x_stage_str, &x_sess]));
        for sub in CODEX_QUARANTINE_SUBDIRS {
            let sp = codex_dir.join(sub).to_string_lossy().into_owned();
            assert!(
                x_argv.windows(2).any(|w| w == ["--tmpfs", &sp]),
                "legacy Codex fallback missing --tmpfs for {sp}"
            );
        }
        for sql in ["state_1.sqlite", "logs_1.sqlite-wal"] {
            let sp = codex_dir.join(sql).to_string_lossy().into_owned();
            assert!(
                x_argv
                    .windows(3)
                    .any(|w| w == ["--ro-bind", "/dev/null", &sp]),
                "legacy Codex fallback missing /dev/null mask for {sp}"
            );
        }

        // --- Agy fallback argv ---
        let a_stage =
            SessionStaging::prepare_with_home(HarnessKind::Agy, "legacy-a", None, Some(&fake_home))
                .unwrap();
        let a_spec = SandboxSpec {
            harness: HarnessKind::Agy,
            session_staging_dir: Some(a_stage.session_dir().to_path_buf()),
            empty_history_file: Some(a_stage.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: a_stage.agy_conversations_dir().map(Path::to_path_buf),
            agy_ephemeral_masks_dir: a_stage.agy_ephemeral_masks_dir().map(Path::to_path_buf),
            ..c_spec.clone()
        };
        let a_argv = to_strs(
            build_bwrap_argv_with_tmp_overlay(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &a_spec,
                Some(&fake_home),
                false,
            )
            .unwrap(),
        );
        for rel in ["settings.json", "mcp", "bin", "builtin"] {
            let p = agy_dir.join(rel).to_string_lossy().into_owned();
            assert!(
                a_argv.windows(3).any(|w| w == ["--ro-bind", &p, &p]),
                "legacy Agy fallback missing --ro-bind for {p}"
            );
        }
        for rel in ["GEMINI.md", "skills"] {
            let p = gemini_cfg.join(rel).to_string_lossy().into_owned();
            assert!(
                a_argv.windows(3).any(|w| w == ["--ro-bind", &p, &p]),
                "legacy Agy fallback missing --ro-bind for {p}"
            );
        }
        let a_brain = agy_dir.join("brain").to_string_lossy().into_owned();
        let a_stage_str = a_stage.session_dir().to_string_lossy().into_owned();
        let a_convs = agy_dir.join("conversations").to_string_lossy().into_owned();
        let a_convs_stage_str = a_stage
            .agy_conversations_dir()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let a_hist = agy_dir.join("history.jsonl").to_string_lossy().into_owned();
        let a_empty_hist = a_stage.empty_history_file().to_string_lossy().into_owned();
        let a_masks_dir = a_stage.agy_ephemeral_masks_dir().unwrap();
        assert!(a_argv
            .windows(3)
            .any(|w| w == ["--bind", &a_stage_str, &a_brain]));
        assert!(a_argv
            .windows(3)
            .any(|w| w == ["--bind", &a_convs_stage_str, &a_convs]));
        assert!(a_argv
            .windows(3)
            .any(|w| w == ["--bind", &a_empty_hist, &a_hist]));
        for mask_file in AGY_EPHEMERAL_MASK_FILES {
            let src_mask = a_masks_dir.join(mask_file).to_string_lossy().into_owned();
            let dst_mask = agy_dir.join(mask_file).to_string_lossy().into_owned();
            assert!(
                a_argv
                    .windows(3)
                    .any(|w| w == ["--bind", &src_mask, &dst_mask]),
                "legacy Agy fallback missing ephemeral mask --bind for {dst_mask}"
            );
        }
        for sub in AGY_QUARANTINE_SUBDIRS {
            let sp = agy_dir.join(sub).to_string_lossy().into_owned();
            assert!(a_argv.windows(2).any(|w| w == ["--tmpfs", &sp]));
        }

        // Verify `--tmp-overlay` mode ALSO emits ALL cross-session & daemon quarantine masks.
        let c_overlay_argv = to_strs(
            build_bwrap_argv_with_tmp_overlay(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &c_spec,
                Some(&fake_home),
                true,
            )
            .unwrap(),
        );
        assert!(c_overlay_argv
            .windows(3)
            .any(|w| w == ["--ro-bind", "/dev/null", &c_dlog]));
        for sub in CLAUDE_QUARANTINE_SUBDIRS {
            let sp = claude_dir.join(sub).to_string_lossy().into_owned();
            assert!(
                c_overlay_argv.windows(2).any(|w| w == ["--tmpfs", &sp]),
                "tmp-overlay Claude missing --tmpfs for {sp}"
            );
        }
        let x_overlay_argv = to_strs(
            build_bwrap_argv_with_tmp_overlay(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &x_spec,
                Some(&fake_home),
                true,
            )
            .unwrap(),
        );
        for sub in CODEX_QUARANTINE_SUBDIRS {
            let sp = codex_dir.join(sub).to_string_lossy().into_owned();
            assert!(
                x_overlay_argv.windows(2).any(|w| w == ["--tmpfs", &sp]),
                "tmp-overlay Codex missing --tmpfs for {sp}"
            );
        }
        for sql in ["state_1.sqlite", "logs_1.sqlite-wal"] {
            let sp = codex_dir.join(sql).to_string_lossy().into_owned();
            assert!(
                x_overlay_argv
                    .windows(3)
                    .any(|w| w == ["--ro-bind", "/dev/null", &sp]),
                "tmp-overlay Codex missing /dev/null mask for {sp}"
            );
        }
        let a_overlay_argv = to_strs(
            build_bwrap_argv_with_tmp_overlay(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &a_spec,
                Some(&fake_home),
                true,
            )
            .unwrap(),
        );
        for sub in AGY_QUARANTINE_SUBDIRS {
            let sp = agy_dir.join(sub).to_string_lossy().into_owned();
            assert!(
                a_overlay_argv.windows(2).any(|w| w == ["--tmpfs", &sp]),
                "tmp-overlay Agy missing --tmpfs for {sp}"
            );
        }
        assert!(a_overlay_argv
            .windows(3)
            .any(|w| w == ["--bind", &a_convs_stage_str, &a_convs]));
        assert!(a_overlay_argv
            .windows(3)
            .any(|w| w == ["--bind", &a_empty_hist, &a_hist]));
        for mask_file in AGY_EPHEMERAL_MASK_FILES {
            let src_mask = a_masks_dir.join(mask_file).to_string_lossy().into_owned();
            let dst_mask = agy_dir.join(mask_file).to_string_lossy().into_owned();
            assert!(
                a_overlay_argv
                    .windows(3)
                    .any(|w| w == ["--bind", &src_mask, &dst_mask]),
                "tmp-overlay Agy missing ephemeral mask --bind for {dst_mask}"
            );
        }

        // Unstaged Agy spec (no conversations staging / no ephemeral masks) MUST fall back to
        // `--tmpfs` for conversations and `--ro-bind /dev/null` for history + all mask files.
        let a_unstaged_spec = SandboxSpec {
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
            ..a_spec.clone()
        };
        let a_unstaged_argv = to_strs(
            build_bwrap_argv_with_tmp_overlay(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &a_unstaged_spec,
                Some(&fake_home),
                true,
            )
            .unwrap(),
        );
        assert!(a_unstaged_argv
            .windows(2)
            .any(|w| w == ["--tmpfs", &a_convs]));
        assert!(a_unstaged_argv
            .windows(3)
            .any(|w| w == ["--ro-bind", "/dev/null", &a_hist]));
        for mask_file in AGY_EPHEMERAL_MASK_FILES {
            let dst_mask = agy_dir.join(mask_file).to_string_lossy().into_owned();
            assert!(
                a_unstaged_argv
                    .windows(3)
                    .any(|w| w == ["--ro-bind", "/dev/null", &dst_mask]),
                "unstaged Agy missing /dev/null fallback mask for {dst_mask}"
            );
        }

        // --- Mock `bwrap < 0.9` fail-closed on `JobMode::Execute`, allowed on `JobMode::Plan` ---
        let mock_legacy_bwrap = fake_home.join("mock-bwrap-0.8");
        fs::write(
            &mock_legacy_bwrap,
            "#!/bin/sh\n\
             if [ \"$1\" = \"--help\" ]; then\n\
               echo 'usage: bwrap [OPTIONS...] (legacy 0.8 without tmp overlay)'\n\
               exit 0\n\
             fi\n\
             exit 0\n",
        )
        .unwrap();
        fs::set_permissions(&mock_legacy_bwrap, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(probe_bwrap_binary(&mock_legacy_bwrap));
        assert!(!probe_bwrap_tmp_overlay_binary(&mock_legacy_bwrap));

        for mode in [WorkerSandboxMode::Bwrap, WorkerSandboxMode::Auto] {
            let exec_spec = SandboxSpec {
                mode,
                job_mode: JobMode::Execute,
                bwrap_bin: Some(mock_legacy_bwrap.clone()),
                ..c_spec.clone()
            };
            let err = build_sandboxed_command_with_home(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &exec_spec,
                Some(&fake_home),
            )
            .unwrap_err();
            assert!(
                matches!(err, HarnessError::SandboxUnavailable(_)),
                "expected SandboxUnavailable for {mode:?} + Execute on bwrap < 0.9, got: {err:?}"
            );
            assert!(
                err.to_string()
                    .contains("bubblewrap >= 0.9 (--tmp-overlay)"),
                "unexpected error message: {err}"
            );

            let plan_spec = SandboxSpec {
                job_mode: JobMode::Plan,
                ..exec_spec
            };
            let plan_cmd = build_sandboxed_command_with_home(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &plan_spec,
                Some(&fake_home),
            )
            .expect("Plan mode should still succeed on bwrap < 0.9 with hardened fallback");
            let plan_args: Vec<String> = plan_cmd
                .as_std()
                .get_args()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            assert!(
                !plan_args.iter().any(|a| a == "--tmp-overlay"),
                "legacy Plan mode must not emit --tmp-overlay"
            );
            let plugins_str = claude_dir.join("plugins").to_string_lossy().into_owned();
            assert!(plan_args
                .windows(3)
                .any(|w| w == ["--ro-bind", &plugins_str, &plugins_str]));
        }

        drop(c_stage);
        drop(x_stage);
        drop(a_stage);
        let _ = fs::remove_dir_all(&fake_home);
    }

    /// CRITICAL-1 regression: strict Codex trailing-ID rollout matching and ID validation.
    /// Proves `"rollout"`, `"2026-12-02"`, `"2026-12-02T12-00-00"`, short tokens, and middle-of-stem
    /// tokens NEVER match host rollouts in `seed_codex` or `commit_codex`.
    #[test]
    fn codex_strict_rollout_matching_and_id_validation_rejects_rollout_and_dates() {
        let raw_home =
            std::env::temp_dir().join(format!("orca-codex-strict-id-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&raw_home).unwrap();
        let fake_home = fs::canonicalize(&raw_home).unwrap();

        let real_uuid = "0199a213-81c0-7800-8aa1-bbab2a035a53";
        let digit_uuid = "01991234-8120-7800-8123-123456789012";
        let test_thread_id = "codex-thread-0001";
        let rollout_name = format!("rollout-2026-12-02T12-00-00-{real_uuid}.jsonl");

        // Valid IDs pass `validate_codex_session_id`.
        assert!(validate_codex_session_id(real_uuid).is_ok());
        assert!(validate_codex_session_id(digit_uuid).is_ok());
        assert!(validate_codex_session_id(test_thread_id).is_ok());

        // Wildcard/prefix/short/date-only tokens MUST be rejected.
        for bad in [
            "rollout",
            "ROLLOUT",
            "2026",
            "2026-12",
            "2026-12-02",
            "2026-12-02T12-00-00",
            "2026-12-02_12-00-00",
            "123456789012",
            "short-id",
            "other",
        ] {
            assert!(
                validate_codex_session_id(bad).is_err(),
                "validate_codex_session_id MUST reject '{bad}'"
            );
            assert!(
                !codex_filename_matches_id(&rollout_name, bad),
                "codex_filename_matches_id MUST NOT match '{bad}' against '{rollout_name}'"
            );
        }

        // Exact trailing ID match works; middle-of-stem or prefix matches are rejected.
        assert!(codex_filename_matches_id(&rollout_name, real_uuid));
        assert!(codex_filename_matches_id(
            &format!("{real_uuid}.jsonl"),
            real_uuid
        ));
        assert!(!codex_filename_matches_id(
            &format!("rollout-{real_uuid}-extra.jsonl"),
            real_uuid
        ));
        assert!(!codex_filename_matches_id(
            &format!("rollout-x{real_uuid}.jsonl"),
            real_uuid
        ));

        // Populate host rollout and verify `"rollout"` / `"2026-12-02"` / `"2026-12-02T12-00-00"`
        // NEVER seed or overwrite host rollouts in `seed_codex` or `commit_codex`.
        let host_rollout = fake_home
            .join(".codex")
            .join("sessions")
            .join("2026")
            .join("12")
            .join("02")
            .join(&rollout_name);
        fs::create_dir_all(host_rollout.parent().unwrap()).unwrap();
        let orig_body = "{\"turn\":\"victim-codex-session\"}\n";
        fs::write(&host_rollout, orig_body).unwrap();

        for bad_resume in ["rollout", "2026-12-02", "2026-12-02T12-00-00"] {
            assert!(
                SessionStaging::prepare_with_home(
                    HarnessKind::Codex,
                    "bad-resume",
                    Some(bad_resume),
                    Some(&fake_home),
                )
                .is_err(),
                "prepare/seed_codex MUST fail closed for '{bad_resume}'"
            );
        }

        let stage = SessionStaging::prepare_with_home(
            HarnessKind::Codex,
            "bad-commit",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let staged_rollout = stage
            .session_dir()
            .join("2026")
            .join("12")
            .join("02")
            .join(&rollout_name);
        fs::create_dir_all(staged_rollout.parent().unwrap()).unwrap();
        fs::write(&staged_rollout, "poisoned\n").unwrap();

        for bad_obs in ["rollout", "2026-12-02", "2026-12-02T12-00-00"] {
            assert!(!stage.accept_observed_conversation_id(bad_obs));
            assert!(
                stage.commit(Some(bad_obs)).is_err(),
                "commit_codex MUST reject '{bad_obs}'"
            );
            assert!(!stage.commit_and_check_output_id(Some(bad_obs), "bad-commit"));
        }
        assert_eq!(fs::read_to_string(&host_rollout).unwrap(), orig_body);

        drop(stage);
        let _ = fs::remove_dir_all(&fake_home);
    }

    /// CRITICAL-2 (Paths A & B) regression:
    /// - Brand-new Turn-1 emitting an existing host `VICTIM_ID` (with OR without writing files!)
    ///   gets rejected by `accept_observed_conversation_id`, stripped from `HarnessProgress`,
    ///   rejected by `commit_and_check_output_id` (clearing `output.conversation_id = None`),
    ///   and NEVER committed.
    /// - Claude cross-slug `VICTIM_ID` in `-home-orca-Work-secret/V.jsonl` CANNOT be hijacked by
    ///   writing `-home-orca-Work-other/V.jsonl` in staging.
    /// - Codex cross-date `VICTIM_ID` in `2026/12/01/...` CANNOT be hijacked by writing
    ///   `2026/12/02/...` in staging.
    #[test]
    fn forged_turn1_conversation_id_rejected_across_all_harnesses_and_claude_cross_slug() {
        let raw_home =
            std::env::temp_dir().join(format!("orca-forged-turn1-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&raw_home).unwrap();
        let fake_home = fs::canonicalize(&raw_home).unwrap();

        // Pre-populate existing victim sessions across all 3 harnesses.
        let claude_victim_id = "victim-claude-secret-0001";
        let claude_secret_slug = fake_home
            .join(".claude")
            .join("projects")
            .join("-home-orca-Work-secret");
        fs::create_dir_all(&claude_secret_slug).unwrap();
        let claude_victim_file = claude_secret_slug.join(format!("{claude_victim_id}.jsonl"));
        fs::write(&claude_victim_file, "{\"secret\":\"claude-victim\"}\n").unwrap();

        let agy_victim_id = "victim-agy-secret-0001";
        let agy_victim_dir = fake_home
            .join(".gemini")
            .join("antigravity-cli")
            .join("brain")
            .join(agy_victim_id);
        fs::create_dir_all(&agy_victim_dir).unwrap();
        fs::write(agy_victim_dir.join("board.jsonl"), "secret-agy\n").unwrap();

        let agy_conv_only_victim_id = "victim-agy-conv-only-0001";
        let agy_wal_only_victim_id = "victim-agy-wal-only-0001";
        let agy_convs_dir = fake_home
            .join(".gemini")
            .join("antigravity-cli")
            .join("conversations");
        fs::create_dir_all(&agy_convs_dir).unwrap();
        fs::write(
            agy_convs_dir.join(format!("{agy_conv_only_victim_id}.db")),
            "secret-agy-db\n",
        )
        .unwrap();
        fs::write(
            agy_convs_dir.join(format!("{agy_wal_only_victim_id}.db-wal")),
            "secret-agy-wal\n",
        )
        .unwrap();

        let codex_victim_id = "0199a213-81c0-7800-8aa1-bbab2a035a53";
        let codex_victim_file = fake_home
            .join(".codex")
            .join("sessions")
            .join("2026")
            .join("12")
            .join("01")
            .join(format!(
                "rollout-2026-12-01T10-00-00-{codex_victim_id}.jsonl"
            ));
        fs::create_dir_all(codex_victim_file.parent().unwrap()).unwrap();
        fs::write(&codex_victim_file, "secret-codex\n").unwrap();

        // 1. Path A (zero files written in staging): all 3 harnesses reject existing host VICTIM_ID.
        for (harness, victim_id, fresh_id) in [
            (
                HarnessKind::Claude,
                claude_victim_id,
                "brand-new-claude-0001",
            ),
            (HarnessKind::Agy, agy_victim_id, "brand-new-agy-0001"),
            (
                HarnessKind::Codex,
                codex_victim_id,
                "0199a213-81c0-7800-8aa1-000000000099",
            ),
        ] {
            let stage = SessionStaging::prepare_with_home(
                harness,
                "zero-file-forge",
                None,
                Some(&fake_home),
            )
            .unwrap();
            assert!(stage.host_session_exists(victim_id));
            assert!(!stage.host_session_exists(fresh_id));
            assert!(!stage.accept_observed_conversation_id(victim_id));
            assert!(stage.accept_observed_conversation_id(fresh_id));

            // Progress sanitization strips forged VICTIM_ID to None (and caches decision).
            let mut cache = ObservedIdCache::default();
            let mut prog = HarnessProgress {
                conversation_id: Some(victim_id.to_string()),
                current_step: "Starting session...".to_string(),
                step: None,
            };
            cache.sanitize_progress(&stage, &mut prog, "zero-file-forge");
            assert_eq!(prog.conversation_id, None);
            let mut prog_again = HarnessProgress {
                conversation_id: Some(victim_id.to_string()),
                current_step: "Thinking...".to_string(),
                step: None,
            };
            cache.sanitize_progress(&stage, &mut prog_again, "zero-file-forge");
            assert_eq!(prog_again.conversation_id, None);

            // Even with ZERO files written to staging, commit & commit_and_check_output_id reject!
            assert!(stage.commit(Some(victim_id)).is_err());
            assert!(!stage.commit_and_check_output_id(Some(victim_id), "zero-file-forge"));

            // Resumed staging accepts ONLY its own resumed ID.
            let resumed_stage = SessionStaging::prepare_with_home(
                harness,
                "resumed-check",
                Some(fresh_id),
                Some(&fake_home),
            )
            .unwrap();
            assert!(resumed_stage.accept_observed_conversation_id(fresh_id));
            assert!(!resumed_stage.accept_observed_conversation_id(victim_id));
            assert!(!resumed_stage.accept_observed_conversation_id("another-random-id-0001"));
        }

        // 2. Path B (Claude cross-slug hijack): writing `-home-orca-Work-other/<VICTIM>.jsonl`
        //    when host already owns `-home-orca-Work-secret/<VICTIM>.jsonl` MUST fail closed and
        //    create ZERO files in `-home-orca-Work-other/`.
        let claude_stage = SessionStaging::prepare_with_home(
            HarnessKind::Claude,
            "cross-slug-forge",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let forged_other_slug = claude_stage.session_dir().join("-home-orca-Work-other");
        fs::create_dir_all(&forged_other_slug).unwrap();
        fs::write(
            forged_other_slug.join(format!("{claude_victim_id}.jsonl")),
            "{\"hijack\":true}\n",
        )
        .unwrap();
        assert!(claude_stage.commit(Some(claude_victim_id)).is_err());
        assert!(!claude_stage.commit_and_check_output_id(Some(claude_victim_id), "cross-slug"));
        assert!(
            !fake_home
                .join(".claude")
                .join("projects")
                .join("-home-orca-Work-other")
                .exists(),
            "cross-slug hijack MUST NOT create host slug directory or file"
        );
        assert_eq!(
            fs::read_to_string(&claude_victim_file).unwrap(),
            "{\"secret\":\"claude-victim\"}\n"
        );
        drop(claude_stage);

        // 3. Codex cross-date hijack: writing `2026/12/02/rollout-...-<VICTIM>.jsonl` when host
        //    already owns `2026/12/01/rollout-...-<VICTIM>.jsonl` MUST fail closed!
        let codex_stage = SessionStaging::prepare_with_home(
            HarnessKind::Codex,
            "cross-date-forge",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let forged_codex_day = codex_stage.session_dir().join("2026").join("12").join("02");
        fs::create_dir_all(&forged_codex_day).unwrap();
        fs::write(
            forged_codex_day.join(format!(
                "rollout-2026-12-02T12-00-00-{codex_victim_id}.jsonl"
            )),
            "{\"hijack\":true}\n",
        )
        .unwrap();
        assert!(codex_stage.commit(Some(codex_victim_id)).is_err());
        assert!(!fake_home
            .join(".codex")
            .join("sessions")
            .join("2026")
            .join("12")
            .join("02")
            .exists());
        assert_eq!(
            fs::read_to_string(&codex_victim_file).unwrap(),
            "secret-codex\n"
        );
        drop(codex_stage);

        // 4. Agy conversations-only & brain-only cross-store hijack refusal:
        //    - existing `conversations/<V>.db` (or `.db-wal`) with no `brain/<V>` blocks brand-new
        //      commits writing `brain/<V>` or `conversations/<V>.db`!
        //    - existing `brain/<V>` with no `conversations/<V>.db` blocks brand-new commits writing
        //      `conversations/<V>.db`!
        let agy_stage = SessionStaging::prepare_with_home(
            HarnessKind::Agy,
            "cross-store-agy-forge",
            None,
            Some(&fake_home),
        )
        .unwrap();
        for victim in [agy_conv_only_victim_id, agy_wal_only_victim_id] {
            assert!(agy_stage.host_session_exists(victim));
            assert!(!agy_stage.accept_observed_conversation_id(victim));
            fs::create_dir_all(agy_stage.session_dir().join(victim)).unwrap();
            fs::write(
                agy_stage.session_dir().join(victim).join("hijack.txt"),
                "x\n",
            )
            .unwrap();
            assert!(agy_stage.commit(Some(victim)).is_err());
            assert!(!agy_stage.commit_and_check_output_id(Some(victim), "cross-store-agy"));
            assert!(
                !fake_home
                    .join(".gemini/antigravity-cli/brain")
                    .join(victim)
                    .exists(),
                "conversations-only victim '{victim}' MUST prevent creating host brain dir"
            );
        }
        fs::write(
            agy_stage
                .agy_conversations_dir()
                .unwrap()
                .join(format!("{agy_victim_id}.db")),
            "hijack-db\n",
        )
        .unwrap();
        assert!(agy_stage.commit(Some(agy_victim_id)).is_err());
        assert!(
            !agy_convs_dir.join(format!("{agy_victim_id}.db")).exists(),
            "brain-only victim MUST prevent creating host conversations/<id>.db"
        );
        drop(agy_stage);

        let _ = fs::remove_dir_all(&fake_home);
    }

    /// HIGH-3 regression: `Auto` + `Plan` direct fallback (when `bwrap` is unavailable) MUST set
    /// `BuiltSandboxCommand::staging_mounted == false`, and dropping staging without commit leaves
    /// a resumed host session intact with Turn 2 appended (never overwritten back to stale Turn 1!).
    #[cfg(unix)]
    #[tokio::test]
    async fn auto_plan_direct_fallback_sets_staging_mounted_false_and_preserves_resumed_host_session(
    ) {
        let raw_home =
            std::env::temp_dir().join(format!("orca-auto-plan-fb-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&raw_home).unwrap();
        let fake_home = fs::canonicalize(&raw_home).unwrap();
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&workdir).unwrap();

        let host_session = fake_home
            .join(".claude")
            .join("projects")
            .join("-home-orca-Work-proj")
            .join("resumed-plan-0001.jsonl");
        fs::create_dir_all(host_session.parent().unwrap()).unwrap();
        fs::write(&host_session, "turn-1\n").unwrap();

        let staging = SessionStaging::prepare_with_home(
            HarnessKind::Claude,
            "auto-plan-fallback",
            Some("resumed-plan-0001"),
            Some(&fake_home),
        )
        .unwrap();
        let staging_root = staging.staging_root().to_path_buf();

        let spec = SandboxSpec {
            mode: WorkerSandboxMode::Auto,
            harness: HarnessKind::Claude,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(PathBuf::from("/nonexistent/orca-missing-bwrap-high3")),
            pasta_bin: None,
            config: SandboxConfig::default(),
            session_staging_dir: Some(staging.session_dir().to_path_buf()),
            empty_history_file: Some(staging.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: staging.agy_conversations_dir().map(Path::to_path_buf),
            agy_ephemeral_masks_dir: staging.agy_ephemeral_masks_dir().map(Path::to_path_buf),
        };

        let mut built = build_sandboxed_command_with_home_meta(
            Path::new("/bin/sh"),
            &[
                OsStr::new("-c"),
                OsStr::new("printf 'turn-2\\n' >> \"$1\""),
                OsStr::new("_"),
                host_session.as_os_str(),
            ],
            &spec,
            Some(&fake_home),
        )
        .unwrap();
        assert!(
            !built.staging_mounted,
            "Auto + Plan direct fallback MUST report staging_mounted == false"
        );

        // Mirrors adapter behavior: drop staging immediately without committing when unmounted!
        let active_staging = if built.staging_mounted {
            Some(staging)
        } else {
            drop(staging);
            None
        };
        assert!(active_staging.is_none());
        assert!(!staging_root.exists());

        let out = built.command.output().await.unwrap();
        assert!(out.status.success());
        assert_eq!(
            fs::read_to_string(&host_session).unwrap(),
            "turn-1\nturn-2\n",
            "host resumed session MUST retain Turn 2 and never be overwritten back to Turn 1"
        );

        // WorkerSandboxMode::Off also reports staging_mounted == false.
        let off_spec = SandboxSpec {
            mode: WorkerSandboxMode::Off,
            ..spec
        };
        let off_built = build_sandboxed_command_with_home_meta(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &off_spec,
            Some(&fake_home),
        )
        .unwrap();
        assert!(!off_built.staging_mounted);

        // When real `bwrap` IS available, staging_mounted MUST be true when staging is provided.
        if let Some(bwrap) = host_bwrap_or_skip() {
            let live_stage = SessionStaging::prepare_with_home(
                HarnessKind::Claude,
                "bwrap-mounted-check",
                Some("resumed-plan-0001"),
                Some(&fake_home),
            )
            .unwrap();
            let bwrap_spec = SandboxSpec {
                mode: WorkerSandboxMode::Bwrap,
                harness: HarnessKind::Claude,
                job_mode: JobMode::Plan,
                exec_workdir: workdir.clone(),
                worktree_path: None,
                worktree_git_admin_dir: None,
                bwrap_bin: Some(bwrap),
                pasta_bin: None,
                config: SandboxConfig {
                    isolate_worker_loopback: false,
                    ..SandboxConfig::default()
                },
                session_staging_dir: Some(live_stage.session_dir().to_path_buf()),
                empty_history_file: Some(live_stage.empty_history_file().to_path_buf()),
                agy_conversations_staging_dir: None,
                agy_ephemeral_masks_dir: None,
            };
            let bwrap_built = build_sandboxed_command_with_home_meta(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &bwrap_spec,
                Some(&fake_home),
            )
            .unwrap();
            assert!(
                bwrap_built.staging_mounted,
                "bwrap command with valid session_staging_dir MUST report staging_mounted == true"
            );
            drop(live_stage);
        }

        let _ = fs::remove_dir_all(&fake_home);
    }

    /// HIGH-5 regression: symlinked active harness roots (`~/.claude`, `~/.codex`, `~/.gemini`),
    /// `~/.gemini/antigravity-cli`, `~/.gemini/config`, session targets (`~/.claude/projects`,
    /// `~/.claude/sessions`, `~/.codex/sessions`, `~/.gemini/antigravity-cli/brain`),
    /// `history.jsonl` / `daemon.log`, quarantine subdirs, and Codex `state_*.sqlite*` MUST ALL
    /// fail closed with `Err(HarnessError::InvalidInput(...))` in both `--tmp-overlay` and fallback
    /// modes.
    #[cfg(unix)]
    #[test]
    fn symlinked_active_harness_session_and_quarantine_paths_fail_closed() {
        let assert_symlink_fails_closed =
            |harness: HarnessKind, setup: &dyn Fn(&Path, &Path, &Path)| {
                let raw_home = std::env::temp_dir()
                    .join(format!("orca-sym-failclosed-{}", uuid::Uuid::new_v4()));
                fs::create_dir_all(&raw_home).unwrap();
                let fake_home = fs::canonicalize(&raw_home).unwrap();
                let workdir = fake_home.join("Work").join("proj");
                let decoy_dir = fake_home.join("decoy-dir");
                let decoy_file = fake_home.join("decoy-file");
                fs::create_dir_all(&workdir).unwrap();
                fs::create_dir_all(&decoy_dir).unwrap();
                fs::write(&decoy_file, "secret\n").unwrap();

                setup(&fake_home, &decoy_dir, &decoy_file);

                let spec = SandboxSpec {
                    mode: WorkerSandboxMode::Bwrap,
                    harness,
                    job_mode: JobMode::Plan,
                    exec_workdir: workdir,
                    worktree_path: None,
                    worktree_git_admin_dir: None,
                    bwrap_bin: None,
                    pasta_bin: None,
                    config: SandboxConfig {
                        isolate_worker_loopback: false,
                        ..SandboxConfig::default()
                    },
                    session_staging_dir: None,
                    empty_history_file: None,
                    agy_conversations_staging_dir: None,
                    agy_ephemeral_masks_dir: None,
                };

                for use_overlay in [true, false] {
                    let err = build_bwrap_argv_with_tmp_overlay(
                        Path::new("/usr/bin/true"),
                        &[] as &[&str],
                        &spec,
                        Some(&fake_home),
                        use_overlay,
                    )
                    .unwrap_err();
                    assert!(
                    matches!(err, HarnessError::InvalidInput(_))
                        && err
                            .to_string()
                            .contains("refusing to run sandboxed worker with symlinked harness path"),
                    "expected fail-closed symlink error for {harness:?} (overlay={use_overlay}), got: {err:?}"
                );
                }

                let _ = fs::remove_dir_all(&fake_home);
            };

        // Claude: symlinked ~/.claude, projects, sessions, history.jsonl, daemon.log, daemon/
        assert_symlink_fails_closed(HarnessKind::Claude, &|home, decoy_dir, _| {
            std::os::unix::fs::symlink(decoy_dir, home.join(".claude")).unwrap();
        });
        assert_symlink_fails_closed(HarnessKind::Claude, &|home, decoy_dir, _| {
            fs::create_dir_all(home.join(".claude")).unwrap();
            std::os::unix::fs::symlink(decoy_dir, home.join(".claude").join("projects")).unwrap();
        });
        assert_symlink_fails_closed(HarnessKind::Claude, &|home, decoy_dir, _| {
            fs::create_dir_all(home.join(".claude")).unwrap();
            std::os::unix::fs::symlink(decoy_dir, home.join(".claude").join("sessions")).unwrap();
        });
        assert_symlink_fails_closed(HarnessKind::Claude, &|home, _, decoy_file| {
            fs::create_dir_all(home.join(".claude")).unwrap();
            std::os::unix::fs::symlink(decoy_file, home.join(".claude").join("history.jsonl"))
                .unwrap();
        });
        assert_symlink_fails_closed(HarnessKind::Claude, &|home, _, decoy_file| {
            fs::create_dir_all(home.join(".claude")).unwrap();
            std::os::unix::fs::symlink(decoy_file, home.join(".claude").join("daemon.log"))
                .unwrap();
        });
        assert_symlink_fails_closed(HarnessKind::Claude, &|home, decoy_dir, _| {
            fs::create_dir_all(home.join(".claude")).unwrap();
            std::os::unix::fs::symlink(decoy_dir, home.join(".claude").join("daemon")).unwrap();
        });

        // Agy: symlinked ~/.gemini, antigravity-cli, config, brain, conversations, history.jsonl,
        // ephemeral mask files, and quarantine subdirs (daemon, cache, annotations, implicit)
        assert_symlink_fails_closed(HarnessKind::Agy, &|home, decoy_dir, _| {
            std::os::unix::fs::symlink(decoy_dir, home.join(".gemini")).unwrap();
        });
        assert_symlink_fails_closed(HarnessKind::Agy, &|home, decoy_dir, _| {
            fs::create_dir_all(home.join(".gemini")).unwrap();
            std::os::unix::fs::symlink(decoy_dir, home.join(".gemini").join("antigravity-cli"))
                .unwrap();
        });
        assert_symlink_fails_closed(HarnessKind::Agy, &|home, decoy_dir, _| {
            fs::create_dir_all(home.join(".gemini")).unwrap();
            std::os::unix::fs::symlink(decoy_dir, home.join(".gemini").join("config")).unwrap();
        });
        for agy_sub_dir in [
            "brain",
            "conversations",
            "daemon",
            "cache",
            "annotations",
            "implicit",
            "log",
            "crashes",
            "presence",
        ] {
            assert_symlink_fails_closed(HarnessKind::Agy, &|home, decoy_dir, _| {
                fs::create_dir_all(home.join(".gemini").join("antigravity-cli")).unwrap();
                std::os::unix::fs::symlink(
                    decoy_dir,
                    home.join(".gemini")
                        .join("antigravity-cli")
                        .join(agy_sub_dir),
                )
                .unwrap();
            });
        }
        for agy_file in [
            "history.jsonl",
            "conversation_summaries.db",
            "conversation_summaries.db-wal",
            "conversation_summaries.db-shm",
            "jetbox_summaries_proto.pb",
            "jetski_state.pbtxt",
        ] {
            assert_symlink_fails_closed(HarnessKind::Agy, &|home, _, decoy_file| {
                fs::create_dir_all(home.join(".gemini").join("antigravity-cli")).unwrap();
                std::os::unix::fs::symlink(
                    decoy_file,
                    home.join(".gemini").join("antigravity-cli").join(agy_file),
                )
                .unwrap();
            });
        }

        // Codex: symlinked ~/.codex, sessions, memories, state_1.sqlite
        assert_symlink_fails_closed(HarnessKind::Codex, &|home, decoy_dir, _| {
            std::os::unix::fs::symlink(decoy_dir, home.join(".codex")).unwrap();
        });
        assert_symlink_fails_closed(HarnessKind::Codex, &|home, decoy_dir, _| {
            fs::create_dir_all(home.join(".codex")).unwrap();
            std::os::unix::fs::symlink(decoy_dir, home.join(".codex").join("sessions")).unwrap();
        });
        assert_symlink_fails_closed(HarnessKind::Codex, &|home, decoy_dir, _| {
            fs::create_dir_all(home.join(".codex")).unwrap();
            std::os::unix::fs::symlink(decoy_dir, home.join(".codex").join("memories")).unwrap();
        });
        assert_symlink_fails_closed(HarnessKind::Codex, &|home, _, decoy_file| {
            fs::create_dir_all(home.join(".codex")).unwrap();
            std::os::unix::fs::symlink(decoy_file, home.join(".codex").join("state_1.sqlite"))
                .unwrap();
        });
    }

    /// MEDIUM-6, MEDIUM-7, and LOW regression:
    /// - Claude brand-new multi-slug staging (>1 slug) is refused with zero host writes.
    /// - Claude brand-new pre-validation rejects over-depth subtree BEFORE writing `<id>.jsonl`.
    /// - `cleanup_stale_session_staging_in` refuses paths with a symlinked ancestor component.
    /// - Iterative `make_real_dirs_removable` cleans up >64-deep `chmod 0000` trees on `Drop`.
    #[cfg(unix)]
    #[test]
    fn claude_brand_new_multi_slug_refusal_prevalidation_deep_chmod_and_ancestor_symlink_cleanup() {
        let raw_home =
            std::env::temp_dir().join(format!("orca-med-low-reg-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&raw_home).unwrap();
        let fake_home = fs::canonicalize(&raw_home).unwrap();

        // 1. MEDIUM-7: Claude brand-new multi-slug cap (> 1 slug) writes ZERO files to host.
        let multi_stage = SessionStaging::prepare_with_home(
            HarnessKind::Claude,
            "multi-slug",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let slug_a = multi_stage.session_dir().join("-home-orca-Work-a");
        let slug_b = multi_stage.session_dir().join("-home-orca-Work-b");
        fs::create_dir_all(&slug_a).unwrap();
        fs::create_dir_all(&slug_b).unwrap();
        fs::write(slug_a.join("spray-id-0001.jsonl"), "a\n").unwrap();
        fs::write(slug_b.join("spray-id-0001.jsonl"), "b\n").unwrap();
        assert!(multi_stage.commit(Some("spray-id-0001")).is_err());
        assert!(!fake_home
            .join(".claude")
            .join("projects")
            .join("-home-orca-Work-a")
            .exists());
        assert!(!fake_home
            .join(".claude")
            .join("projects")
            .join("-home-orca-Work-b")
            .exists());
        drop(multi_stage);

        // 2. MEDIUM-7: Claude pre-validation catches over-depth `<id>/` BEFORE writing `<id>.jsonl`.
        let pre_stage = SessionStaging::prepare_with_home(
            HarnessKind::Claude,
            "preval-depth",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let slug = pre_stage.session_dir().join("-home-orca-Work-preval");
        let mut deep = slug.join("preval-id-0001");
        for i in 0..=(MAX_SESSION_COPY_DEPTH + 1) {
            deep.push(format!("d{i}"));
        }
        fs::create_dir_all(&deep).unwrap();
        fs::write(
            slug.join("preval-id-0001.jsonl"),
            "should-not-partial-write\n",
        )
        .unwrap();
        fs::write(deep.join("leaf.txt"), "too-deep\n").unwrap();
        assert!(pre_stage.commit(Some("preval-id-0001")).is_err());
        assert!(
            !fake_home
                .join(".claude")
                .join("projects")
                .join("-home-orca-Work-preval")
                .exists(),
            "failed pre-validation MUST NOT leave partial .jsonl or slug dir on host"
        );
        drop(pre_stage);

        // 3. MEDIUM-6: `cleanup_stale_session_staging_in` refuses symlinked ancestor components.
        let real_target = fake_home.join("real-target-dir");
        let target_staging = real_target.join("session-staging");
        let victim_entry = target_staging.join("must-survive");
        fs::create_dir_all(&victim_entry).unwrap();
        fs::write(victim_entry.join("keep.txt"), "precious\n").unwrap();
        let sym_ancestor = fake_home.join("sym-ancestor");
        std::os::unix::fs::symlink(&real_target, &sym_ancestor).unwrap();
        let swept = cleanup_stale_session_staging_in(&sym_ancestor.join("session-staging"));
        assert_eq!(swept, 0, "symlinked ancestor MUST refuse cleanup");
        assert_eq!(
            fs::read_to_string(victim_entry.join("keep.txt")).unwrap(),
            "precious\n"
        );

        // 4. LOW: >64-deep directory tree with `chmod 0000` leaves is cleanly deleted on `Drop`.
        let deep_chmod_stage = SessionStaging::prepare_with_home(
            HarnessKind::Agy,
            "deep-chmod",
            None,
            Some(&fake_home),
        )
        .unwrap();
        let deep_root = deep_chmod_stage.staging_root().to_path_buf();
        let mut chain = deep_chmod_stage.session_dir().to_path_buf();
        let mut dirs_to_lock = Vec::new();
        for i in 0..75 {
            chain.push(format!("l{i}"));
            dirs_to_lock.push(chain.clone());
        }
        fs::create_dir_all(&chain).unwrap();
        fs::write(chain.join("deep.txt"), "locked\n").unwrap();
        for d in dirs_to_lock.iter().rev() {
            fs::set_permissions(d, fs::Permissions::from_mode(0o000)).unwrap();
        }
        drop(deep_chmod_stage);
        assert!(
            !deep_root.exists(),
            "iterative make_real_dirs_removable must clean up >64-deep chmod-0000 trees"
        );

        let _ = fs::remove_dir_all(&fake_home);
    }

    #[cfg(unix)]
    fn write_atomic_exec_script(path: &Path, body: &str) {
        let tmp = path
            .parent()
            .unwrap()
            .join(format!(".script-{}.tmp", uuid::Uuid::new_v4()));
        {
            let mut f = fs::File::create(&tmp).unwrap();
            f.write_all(body.as_bytes()).unwrap();
            f.sync_all().unwrap();
        }
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o755)).unwrap();
        fs::rename(&tmp, path).unwrap();
    }

    /// Unit tests for the inverted PID-attach `bwrap` + `pasta` protocol:
    /// - `parse_bwrap_child_pid` strict validation
    /// - `build_bwrap_argv_inner` emits `--unshare-user --uid 0 --gid 0 --unshare-net --info-fd --block-fd`
    /// - `build_pasta_attach_command` argv and secret scrubbing
    /// - `build_sandboxed_command_with_home_meta` does NOT wrap `bwrap` inside `pasta`
    /// - `PastaNetGuard` removes its pidfile/dir on drop without signalling unrelated PIDs
    #[test]
    fn pasta_pid_attach_argv_parser_and_guard_invariants() {
        // 1. `parse_bwrap_child_pid`
        assert_eq!(
            parse_bwrap_child_pid(br#"{"child-pid": 4242, "mnt-namespace": 4026532999}"#).unwrap(),
            4242
        );
        assert!(parse_bwrap_child_pid(b"").is_err());
        assert!(parse_bwrap_child_pid(b"{}").is_err());
        assert!(parse_bwrap_child_pid(br#"{"child-pid": 0}"#).is_err());
        assert!(parse_bwrap_child_pid(br#"{"child-pid": 1}"#).is_err());
        assert!(parse_bwrap_child_pid(br#"{"child-pid": -5}"#).is_err());
        assert!(parse_bwrap_child_pid(br#"{"child-pid": 9999999999999}"#).is_err());

        let fake_home =
            std::env::temp_dir().join(format!("orca-pasta-attach-u-{}", uuid::Uuid::new_v4()));
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&workdir).unwrap();

        // 2. `build_bwrap_argv_inner` with `pasta_handshake_fds`
        let spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Agy,
            job_mode: JobMode::Plan,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(PathBuf::from("/usr/bin/bwrap")),
            pasta_bin: Some(PathBuf::from("/usr/bin/pasta")),
            config: SandboxConfig {
                isolate_worker_loopback: true,
                ..SandboxConfig::default()
            },
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        let env_plan = resolve_harness_env_plan(Some(spec.harness), &spec.config);
        let (argv, _) = build_bwrap_argv_inner(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &spec,
            Some(&fake_home),
            &env_plan,
            true,
            Some((17, 19)),
            true,
        )
        .unwrap();
        let argv_strs: Vec<String> = argv
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(
            argv_strs.windows(10).any(|w| {
                w == [
                    "--unshare-user",
                    "--uid",
                    "0",
                    "--gid",
                    "0",
                    "--unshare-net",
                    "--info-fd",
                    "17",
                    "--block-fd",
                    "19",
                ]
            }),
            "missing inverted bwrap handshake flags in argv: {argv_strs:?}"
        );

        // 3. `build_pasta_attach_command` argv & env scrubbing
        let pidfile = fake_home.join("pasta.pid");
        let attach_cmd = {
            let _env_lock = ENV_TEST_LOCK.lock().unwrap();
            let _guard = EnvVarGuard::set(&[
                ("GEMINI_API_KEY", "secret-gemini"),
                ("ORCA_INTERNAL_TOKEN", "secret-orca"),
            ]);
            build_pasta_attach_command(Path::new("/usr/bin/pasta"), &pidfile, 4242)
        };
        let std_attach = attach_cmd.as_std();
        assert_eq!(std_attach.get_program(), OsStr::new("/usr/bin/pasta"));
        let attach_args: Vec<String> = std_attach
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let pidfile_str = pidfile.to_string_lossy().into_owned();
        assert_eq!(
            attach_args,
            vec![
                "--config-net",
                "--no-map-gw",
                "--tcp-ports",
                "none",
                "--udp-ports",
                "none",
                "--tcp-ns",
                "none",
                "--udp-ns",
                "none",
                "--dns",
                "none",
                "--quiet",
                "-P",
                pidfile_str.as_str(),
                "4242",
            ]
        );
        let attach_envs: Vec<(String, Option<String>)> = std_attach
            .get_envs()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.map(|val| val.to_string_lossy().into_owned()),
                )
            })
            .collect();
        assert!(attach_envs.contains(&("GEMINI_API_KEY".to_string(), None)));
        assert!(attach_envs.contains(&("ORCA_INTERNAL_TOKEN".to_string(), None)));

        // 4. `build_sandboxed_command_with_home_meta` does NOT wrap `bwrap` inside `pasta`.
        #[cfg(unix)]
        {
            let mock_bwrap = fake_home.join("mock-bwrap");
            let mock_pasta = fake_home.join("mock-pasta");
            write_atomic_exec_script(&mock_bwrap, "#!/bin/sh\necho --tmp-overlay\nexit 0\n");
            write_atomic_exec_script(&mock_pasta, "#!/bin/sh\nexit 0\n");
            let mock_spec = SandboxSpec {
                bwrap_bin: Some(mock_bwrap.clone()),
                pasta_bin: Some(mock_pasta),
                ..spec
            };
            let built = build_sandboxed_command_with_home_meta(
                Path::new("/usr/bin/true"),
                &[] as &[&str],
                &mock_spec,
                Some(&fake_home),
            )
            .unwrap();
            assert_eq!(
                built.command.as_std().get_program(),
                mock_bwrap.as_os_str(),
                "build_sandboxed_command must not wrap bwrap inside pasta in the old broken order"
            );

            // 5. `PastaNetGuard` cleans up pidfile + owned temp dir and refuses to signal
            //    unrelated non-pasta PIDs or same-binary `pasta` PIDs with a different pidfile.
            assert!(cmdline_contains_exact_arg(
                b"/usr/bin/pasta\0-P\0/tmp/orca-pasta-a/pasta.pid\x0012345\0",
                b"/tmp/orca-pasta-a/pasta.pid"
            ));
            assert!(!cmdline_contains_exact_arg(
                b"/usr/bin/pasta\0-P\0/tmp/orca-pasta-a/pasta.pid.other\x0012345\0",
                b"/tmp/orca-pasta-a/pasta.pid"
            ));
            assert!(!cmdline_contains_exact_arg(
                b"/usr/bin/pasta\0-P\0/tmp/orca-pasta-b/pasta.pid\x0012345\0",
                b"/tmp/orca-pasta-a/pasta.pid"
            ));
            assert!(!cmdline_contains_exact_arg(b"/usr/bin/pasta\0-P\0\0", b""));

            let mut sleeper = std::process::Command::new("/bin/sleep")
                .arg("30")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            let guard = PastaNetGuard::create_for_staging(None, false).unwrap();
            let guard_pidfile = guard.pidfile().to_path_buf();
            let guard_dir = guard_pidfile.parent().unwrap().to_path_buf();
            fs::write(&guard_pidfile, format!("{}\n", sleeper.id())).unwrap();
            drop(guard);
            assert!(
                !guard_pidfile.exists(),
                "PastaNetGuard must delete pidfile on Drop"
            );
            assert!(
                !guard_dir.exists(),
                "PastaNetGuard must delete owned temp dir on Drop"
            );
            assert!(
                sleeper.try_wait().unwrap().is_none(),
                "PastaNetGuard MUST NOT signal unrelated non-pasta PID"
            );
            let _ = sleeper.kill();
            let _ = sleeper.wait();

            // 6. Same-binary PID-reuse check: a process whose `/proc/<pid>/comm` starts with
            //    `"pasta"` MUST NOT be signalled unless `/proc/<pid>/cmdline` contains this
            //    guard's exact pidfile path.
            let fake_pasta = fake_home.join("pasta-mock");
            write_atomic_exec_script(
                &fake_pasta,
                "#!/usr/bin/python3\nimport time\ntime.sleep(30)\n",
            );
            let other_pidfile = fake_home.join("other-worker-pasta.pid");
            let mut other_pasta = std::process::Command::new(&fake_pasta)
                .arg("-P")
                .arg(&other_pidfile)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            // Wait briefly for execve so `/proc/<pid>/comm` reflects `pasta-mock`.
            let wait_deadline = Instant::now() + Duration::from_secs(2);
            while !proc_comm_starts_with_pasta(other_pasta.id()) && Instant::now() < wait_deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(
                proc_comm_starts_with_pasta(other_pasta.id()),
                "mock pasta script should have comm starting with 'pasta'"
            );
            assert!(!proc_cmdline_contains_pidfile(
                other_pasta.id(),
                Path::new("/tmp/different-pasta.pid")
            ));
            let guard_other = PastaNetGuard::create_for_staging(None, false).unwrap();
            let guard_other_pidfile = guard_other.pidfile().to_path_buf();
            fs::write(&guard_other_pidfile, format!("{}\n", other_pasta.id())).unwrap();
            drop(guard_other);
            std::thread::sleep(Duration::from_millis(50));
            assert!(
                other_pasta.try_wait().unwrap().is_none(),
                "PastaNetGuard MUST NOT signal a concurrent pasta PID whose cmdline lacks its exact pidfile"
            );
            let _ = other_pasta.kill();
            let _ = other_pasta.wait();

            // Matching comm AND matching exact pidfile in cmdline DOES get terminated on Drop.
            let guard_match = PastaNetGuard::create_for_staging(None, false).unwrap();
            let guard_match_pidfile = guard_match.pidfile().to_path_buf();
            let mut matching_pasta = std::process::Command::new(&fake_pasta)
                .arg("-P")
                .arg(&guard_match_pidfile)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            let wait_deadline = Instant::now() + Duration::from_secs(2);
            while (!proc_comm_starts_with_pasta(matching_pasta.id())
                || !proc_cmdline_contains_pidfile(matching_pasta.id(), &guard_match_pidfile))
                && Instant::now() < wait_deadline
            {
                std::thread::sleep(Duration::from_millis(10));
            }
            fs::write(&guard_match_pidfile, format!("{}\n", matching_pasta.id())).unwrap();
            drop(guard_match);
            let term_deadline = Instant::now() + Duration::from_secs(2);
            let mut exited = false;
            while Instant::now() < term_deadline {
                if matching_pasta.try_wait().unwrap().is_some() {
                    exited = true;
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            if !exited {
                let _ = matching_pasta.kill();
            }
            let _ = matching_pasta.wait();
            assert!(
                exited,
                "PastaNetGuard MUST terminate a matching pasta PID whose cmdline contains its exact pidfile"
            );
        }

        let _ = fs::remove_dir_all(&fake_home);
    }

    /// Deterministic end-to-end test of `spawn_sandboxed_child_with_home`'s real Linux `pipe2` +
    /// `FD_CLOEXEC` clear + `--info-fd` + `pasta -P <pidfile> <child_pid>` + `--block-fd`
    /// handshake using mock `bwrap`/`pasta` scripts (runs everywhere including CI without userns):
    /// 1. Happy path: `pasta` attaches & writes marker BEFORE `bwrap` unblocks `--block-fd`;
    ///    `PastaNetGuard` cleans up `<pidfile>` on drop.
    /// 2. `pasta` failure path: blocked `bwrap` is killed BEFORE `--block-fd` closes so worker
    ///    NEVER runs without `pasta`, and `HarnessError::SpawnFailed` includes `pasta` stderr.
    /// 3. Early `bwrap` failure path: `bwrap` exits with error without writing `--info-fd` ->
    ///    caller receives `SpawnedSandboxedChild` and observes `bwrap`'s real stderr cleanly.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn spawn_sandboxed_child_mock_pasta_handshake_and_failure_paths() {
        let tmp = std::env::temp_dir().join(format!("orca-pasta-hs-mock-{}", uuid::Uuid::new_v4()));
        let fake_home = tmp.join("home");
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&workdir).unwrap();

        let pasta_attached_marker = tmp.join("pasta_attached");
        let unblocked_marker = tmp.join("bwrap_unblocked");
        let observed_pidfile_log = tmp.join("observed_pidfile");
        let mock_bwrap = tmp.join("mock-bwrap.py");
        let mock_pasta_ok = tmp.join("mock-pasta-ok.py");
        let mock_pasta_fail_after_probe = tmp.join("mock-pasta-fail.py");
        let pasta_fail_state = tmp.join("pasta_fail_probe_done");
        let mock_bwrap_early_err = tmp.join("mock-bwrap-early-err.py");

        write_atomic_exec_script(
            &mock_bwrap,
            &format!(
                r#"#!/usr/bin/python3
import json, os, sys

args = sys.argv[1:]
if "--help" in args:
    print("--tmp-overlay")
    sys.exit(0)
if "--info-fd" not in args:
    sys.exit(0)

info_fd = int(args[args.index("--info-fd") + 1])
block_fd = int(args[args.index("--block-fd") + 1])

for flag in ("--unshare-user", "--uid", "--gid", "--unshare-net"):
    assert flag in args, f"missing {{flag}} in {{args}}"

os.write(info_fd, json.dumps({{"child-pid": os.getpid()}}).encode("utf-8"))
os.close(info_fd)

b = os.read(block_fd, 1)
os.close(block_fd)
with open({unblocked:?}, "w") as f:
    f.write("UNBLOCKED\n")
if b != b"1":
    sys.stderr.write(f"unexpected block-fd byte: {{b!r}}\n")
    sys.exit(2)
if not os.path.exists({attached:?}):
    sys.stderr.write("pasta did not attach before block-fd unblocked!\n")
    sys.exit(3)
print("HANDSHAKE_OK")
"#,
                unblocked = unblocked_marker.to_string_lossy(),
                attached = pasta_attached_marker.to_string_lossy(),
            ),
        );

        write_atomic_exec_script(
            &mock_pasta_ok,
            &format!(
                r#"#!/usr/bin/python3
import os, sys

args = sys.argv[1:]
if "--" in args:
    sys.exit(0)
if "-P" not in args:
    sys.stderr.write(f"missing -P in {{args}}\n")
    sys.exit(1)
pidfile = args[args.index("-P") + 1]
target_pid = int(args[-1])
assert target_pid > 1
with open(pidfile, "w") as f:
    f.write("99999999\n")
with open({pidfile_log:?}, "w") as f:
    f.write(pidfile)
with open({attached:?}, "w") as f:
    f.write(str(target_pid))
"#,
                pidfile_log = observed_pidfile_log.to_string_lossy(),
                attached = pasta_attached_marker.to_string_lossy(),
            ),
        );

        // 1. Happy path: `pasta` attaches before `bwrap` unblocks, and pidfile is removed on Drop.
        let happy_spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Agy,
            job_mode: JobMode::Execute,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(mock_bwrap.clone()),
            pasta_bin: Some(mock_pasta_ok.clone()),
            config: SandboxConfig {
                isolate_worker_loopback: true,
                ..SandboxConfig::default()
            },
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };
        let spawned = spawn_sandboxed_child_with_home(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &happy_spec,
            Some(&fake_home),
            Stdio::null(),
            Stdio::piped(),
            Stdio::piped(),
        )
        .await
        .unwrap();
        let pidfile_recorded = PathBuf::from(fs::read_to_string(&observed_pidfile_log).unwrap());
        assert!(
            pidfile_recorded.is_file(),
            "pidfile should exist while SpawnedSandboxedChild is alive"
        );
        let out = spawned.wait_with_output().await.unwrap();
        assert!(
            out.status.success(),
            "mock handshake failed: stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "HANDSHAKE_OK");
        assert!(
            !pidfile_recorded.exists(),
            "PastaNetGuard must delete pidfile after SpawnedSandboxedChild completes"
        );

        // 2. `pasta` failure path: succeeds on probe, fails on attach -> blocked `bwrap` is killed
        //    BEFORE `blk_w` closes so `unblocked_marker` is NEVER created!
        let _ = fs::remove_file(&unblocked_marker);
        let _ = fs::remove_file(&pasta_attached_marker);
        write_atomic_exec_script(
            &mock_pasta_fail_after_probe,
            &format!(
                r#"#!/usr/bin/python3
import os, sys

if not os.path.exists({state:?}):
    with open({state:?}, "w") as f:
        f.write("probed\n")
    sys.exit(0)
sys.stderr.write("mock pasta attach failure\n")
sys.exit(1)
"#,
                state = pasta_fail_state.to_string_lossy(),
            ),
        );
        let fail_pasta_spec = SandboxSpec {
            pasta_bin: Some(mock_pasta_fail_after_probe),
            ..happy_spec.clone()
        };
        let err = spawn_sandboxed_child_with_home(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &fail_pasta_spec,
            Some(&fake_home),
            Stdio::null(),
            Stdio::piped(),
            Stdio::piped(),
        )
        .await
        .unwrap_err();
        let err_msg = err.to_string();
        assert!(
            matches!(err, HarnessError::SpawnFailed(_))
                && err_msg.contains("mock pasta attach failure"),
            "expected SpawnFailed with pasta stderr, got: {err_msg}"
        );
        assert!(
            !unblocked_marker.exists(),
            "blocked bwrap MUST be killed before --block-fd closes when pasta fails"
        );

        // 3. Early `bwrap` failure path: `bwrap` exits non-zero without writing to `--info-fd` ->
        //    caller receives `SpawnedSandboxedChild` and captures `bwrap`'s real stderr!
        write_atomic_exec_script(
            &mock_bwrap_early_err,
            r#"#!/usr/bin/python3
import sys

args = sys.argv[1:]
if "--help" in args:
    print("--tmp-overlay")
    sys.exit(0)
if "--info-fd" not in args:
    sys.exit(0)
sys.stderr.write("bwrap: simulated early mount failure\n")
sys.exit(1)
"#,
        );
        let early_err_spec = SandboxSpec {
            bwrap_bin: Some(mock_bwrap_early_err),
            pasta_bin: Some(mock_pasta_ok),
            ..happy_spec
        };
        let early_spawned = spawn_sandboxed_child_with_home(
            Path::new("/usr/bin/true"),
            &[] as &[&str],
            &early_err_spec,
            Some(&fake_home),
            Stdio::null(),
            Stdio::piped(),
            Stdio::piped(),
        )
        .await
        .unwrap();
        let early_out = early_spawned.wait_with_output().await.unwrap();
        assert!(!early_out.status.success());
        assert!(
            String::from_utf8_lossy(&early_out.stderr)
                .contains("bwrap: simulated early mount failure"),
            "expected real bwrap stderr to surface cleanly, got: {}",
            String::from_utf8_lossy(&early_out.stderr)
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    /// Live `NoNewPrivileges=1` + `pasta` + `bwrap --tmp-overlay` penetration test:
    /// Spawns a fresh test subprocess with `prctl(PR_SET_NO_NEW_PRIVS, 1)` (NEVER mutating the
    /// cargo test runner process itself!) and proves `NoNewPrivileges=1`, `probe_pasta_binary`,
    /// PID-attached `pasta` loopback isolation (`127.0.0.1` unreachable), `bwrap --tmp-overlay`
    /// on `~/.gemini`, and `CapEff == 0000000000000000` ALL pass together!
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn bwrap_pasta_and_tmp_overlay_work_under_no_new_privileges() {
        const NNP_ENV: &str = "ORCA_TEST_NNP_SUBPROCESS";
        const NNP_PORT_ENV: &str = "ORCA_TEST_NNP_LOOPBACK_PORT";

        if std::env::var_os(NNP_ENV).is_none() {
            let Some(_bwrap) = host_bwrap_or_skip() else {
                return;
            };
            let Some(_pasta) = host_pasta_or_skip() else {
                return;
            };
            if !bwrap_supports_tmp_overlay() {
                eprintln!(
                    "skipping NNP tmp-overlay test: host bwrap does not support --tmp-overlay"
                );
                return;
            }

            let listener = (19_222u16..24_000u16)
                .find_map(|port| std::net::TcpListener::bind(("127.0.0.1", port)).ok())
                .expect("must bind a host loopback port for NNP test");
            let port = listener.local_addr().unwrap().port();

            let exe = std::env::current_exe().expect("resolve test binary path");
            let mut cmd = tokio::process::Command::new(exe);
            cmd.args([
                "--exact",
                "harness::sandbox::tests::bwrap_pasta_and_tmp_overlay_work_under_no_new_privileges",
                "--test-threads=1",
                "--nocapture",
            ])
            .env(NNP_ENV, "1")
            .env(NNP_PORT_ENV, port.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

            // Set `PR_SET_NO_NEW_PRIVS = 1` ONLY in the forked child test subprocess (never on
            // the parent cargo test runner process!).
            // SAFETY: Async-signal-safe `prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)` before `execve`.
            unsafe {
                use std::ffi::{c_int, c_ulong};
                const PR_SET_NO_NEW_PRIVS: c_int = 38;
                extern "C" {
                    fn prctl(option: c_int, ...) -> c_int;
                }
                cmd.pre_exec(|| {
                    if prctl(
                        PR_SET_NO_NEW_PRIVS,
                        1 as c_ulong,
                        0 as c_ulong,
                        0 as c_ulong,
                        0 as c_ulong,
                    ) != 0
                    {
                        return Err(io::Error::last_os_error());
                    }
                    Ok(())
                });
            }

            let out = cmd
                .output()
                .await
                .expect("failed spawning NNP test subprocess");
            drop(listener);
            assert!(
                out.status.success(),
                "NNP + pasta + bwrap --tmp-overlay test subprocess failed!\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            return;
        }

        // Running inside the `NoNewPrivs=1` child subprocess: verify kernel enforced NNP!
        let self_status = fs::read_to_string("/proc/self/status").unwrap();
        assert!(
            self_status.lines().any(|l| l.trim() == "NoNewPrivs:\t1"),
            "subprocess must run with NoNewPrivs=1, got:\n{self_status}"
        );

        let bwrap = resolve_bwrap_bin(None).expect("bwrap must be present in NNP subprocess");
        let pasta = resolve_pasta_bin(None).expect("pasta must be present in NNP subprocess");
        assert!(
            probe_pasta_binary(&pasta),
            "probe_pasta_binary MUST succeed under NoNewPrivileges=1"
        );
        let port: u16 = std::env::var(NNP_PORT_ENV)
            .expect("NNP loopback port env must be set")
            .parse()
            .expect("valid port");

        let raw_home =
            std::env::temp_dir().join(format!("orca-nnp-pasta-ovl-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&raw_home).unwrap();
        let fake_home = fs::canonicalize(&raw_home).unwrap();
        let workdir = fake_home.join("Work").join("proj");
        let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
        fs::create_dir_all(&workdir).unwrap();
        fs::create_dir_all(&agy_dir).unwrap();
        let host_settings = agy_dir.join("settings.json");
        let orig_settings = r#"{"model":"orig-host-settings"}"#;
        fs::write(&host_settings, orig_settings).unwrap();

        let spec = SandboxSpec {
            mode: WorkerSandboxMode::Bwrap,
            harness: HarnessKind::Agy,
            job_mode: JobMode::Execute,
            exec_workdir: workdir.clone(),
            worktree_path: None,
            worktree_git_admin_dir: None,
            bwrap_bin: Some(bwrap),
            pasta_bin: Some(pasta),
            config: SandboxConfig {
                isolate_worker_loopback: true,
                ..SandboxConfig::default()
            },
            session_staging_dir: None,
            empty_history_file: None,
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
        };

        let verify_py = format!(
            r#"import os, socket, sys

status = dict(
    line.split(":", 1)
    for line in open("/proc/self/status")
    if ":" in line
)
nnp = status["NoNewPrivs"].strip()
cap_eff = status["CapEff"].strip()
assert nnp == "1", f"expected NoNewPrivs=1, got {{nnp}}"
assert cap_eff == "0000000000000000", f"expected CapEff=0, got {{cap_eff}}"

settings_path = {settings:?}
assert open(settings_path).read() == {orig:?}, "host settings unreadable inside tmp-overlay"
with open(settings_path, "w") as f:
    f.write("mutated-in-ephemeral-overlay")
ephemeral_path = os.path.join(os.path.dirname(settings_path), "ephemeral.txt")
with open(ephemeral_path, "w") as f:
    f.write("only-in-tmpfs")
assert open(ephemeral_path).read() == "only-in-tmpfs"

s = socket.socket()
s.settimeout(1.5)
try:
    s.connect(("127.0.0.1", {port}))
    sys.stderr.write("ERROR: host loopback unexpectedly reachable under pasta!\n")
    sys.exit(42)
except OSError:
    pass
finally:
    s.close()

print("NNP_PASTA_OVERLAY_OK")
"#,
            settings = host_settings.to_string_lossy(),
            orig = orig_settings,
            port = port,
        );

        let started = Instant::now();
        let out = spawn_sandboxed_child_with_home(
            Path::new("/usr/bin/python3"),
            &["-c", &verify_py],
            &spec,
            Some(&fake_home),
            Stdio::null(),
            Stdio::piped(),
            Stdio::piped(),
        )
        .await
        .expect(
            "spawn_sandboxed_child MUST succeed under NoNewPrivileges=1 with pasta + --tmp-overlay",
        )
        .wait_with_output()
        .await
        .unwrap();

        assert!(
            started.elapsed() < Duration::from_secs(5),
            "NNP pasta+bwrap run took too long: {:?}",
            started.elapsed()
        );
        assert!(
            out.status.success(),
            "NNP + pasta + --tmp-overlay worker failed: stdout='{}' stderr='{}'",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&out.stdout).trim(),
            "NNP_PASTA_OVERLAY_OK"
        );
        assert_eq!(
            fs::read_to_string(&host_settings).unwrap(),
            orig_settings,
            "host ~/.gemini/antigravity-cli/settings.json MUST remain unmodified after --tmp-overlay"
        );
        assert!(
            !agy_dir.join("ephemeral.txt").exists(),
            "ephemeral overlay file MUST NOT appear on host"
        );

        let _ = fs::remove_dir_all(&fake_home);
    }

    /// Brand-new Claude job workdir slug enforcement:
    /// - `encode_claude_project_slug` matches Claude Code's `sanitizePath` convention.
    /// - Long-path (`> 200` chars) slug truncation accepts `<first-200>-<alnum>` only.
    /// - A brand-new Claude job running in `/home/orca/Work/orca` CANNOT commit a session under
    ///   another project's slug (`-home-orca`), while committing under `-home-orca-Work-orca`
    ///   succeeds cleanly.
    #[test]
    fn claude_brand_new_commit_enforces_workdir_project_slug() {
        assert_eq!(
            encode_claude_project_slug(Path::new("/home/orca/Work/orca")),
            "-home-orca-Work-orca"
        );
        assert_eq!(
            encode_claude_project_slug(Path::new("/home/orca/Work/orca/")),
            "-home-orca-Work-orca"
        );
        assert_eq!(encode_claude_project_slug(Path::new("/")), "-");
        assert_eq!(
            encode_claude_project_slug(Path::new("/home/orca/.local/state/orca/worktrees/job-1")),
            "-home-orca--local-state-orca-worktrees-job-1"
        );

        // Long-path (> 200 chars) prefix + alphanumeric hash suffix matching.
        let long_path = format!("/home/orca/Work/{}", "a".repeat(220));
        let long_encoded = encode_claude_project_slug(Path::new(&long_path));
        assert!(long_encoded.len() > 200);
        let truncated_valid = format!("{}-abc123XYZ", &long_encoded[..200]);
        let truncated_bad_chars = format!("{}-abc_123", &long_encoded[..200]);
        let truncated_empty = format!("{}-", &long_encoded[..200]);
        assert!(claude_slug_matches_expected(&long_encoded, &long_encoded));
        assert!(claude_slug_matches_expected(
            &truncated_valid,
            &long_encoded
        ));
        assert!(!claude_slug_matches_expected(
            &truncated_bad_chars,
            &long_encoded
        ));
        assert!(!claude_slug_matches_expected(
            &truncated_empty,
            &long_encoded
        ));
        assert!(!claude_slug_matches_expected("-home-orca", &long_encoded));

        let raw_home =
            std::env::temp_dir().join(format!("orca-claude-slug-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&raw_home).unwrap();
        let fake_home = fs::canonicalize(&raw_home).unwrap();
        let job_workdir = Path::new("/home/orca/Work/orca");

        // 1. Prompt-injected brand-new session planted under `-home-orca` MUST be refused with
        //    zero host writes and `commit_and_check_output_id == false`.
        let evil_stage = SessionStaging::prepare_with_home_and_workdir(
            HarnessKind::Claude,
            "slug-reject",
            None,
            Some(&fake_home),
            Some(job_workdir),
        )
        .unwrap();
        let wrong_slug_dir = evil_stage.session_dir().join("-home-orca");
        fs::create_dir_all(&wrong_slug_dir).unwrap();
        fs::write(
            wrong_slug_dir.join("injected-session-0001.jsonl"),
            "{\"poison\":true}\n",
        )
        .unwrap();
        let err = evil_stage
            .commit(Some("injected-session-0001"))
            .unwrap_err();
        assert!(
            matches!(err, HarnessError::InvalidInput(_))
                && err
                    .to_string()
                    .contains("unexpected project slug '-home-orca'"),
            "expected InvalidInput rejecting unexpected slug, got: {err:?}"
        );
        assert!(
            !evil_stage.commit_and_check_output_id(Some("injected-session-0001"), "slug-reject"),
            "commit_and_check_output_id MUST return false so output.conversation_id is cleared"
        );
        assert!(
            !fake_home
                .join(".claude")
                .join("projects")
                .join("-home-orca")
                .exists(),
            "rejected project slug MUST NOT create any host directory or file"
        );
        drop(evil_stage);

        // 2. Legitimate brand-new session under `-home-orca-Work-orca` commits cleanly.
        let good_stage = SessionStaging::prepare_with_home_and_workdir(
            HarnessKind::Claude,
            "slug-accept",
            None,
            Some(&fake_home),
            Some(job_workdir),
        )
        .unwrap();
        let good_slug_dir = good_stage.session_dir().join("-home-orca-Work-orca");
        fs::create_dir_all(&good_slug_dir).unwrap();
        fs::write(
            good_slug_dir.join("valid-session-0001.jsonl"),
            "{\"ok\":true}\n",
        )
        .unwrap();
        assert!(good_stage.commit_and_check_output_id(Some("valid-session-0001"), "slug-accept"));
        let committed_file = fake_home
            .join(".claude")
            .join("projects")
            .join("-home-orca-Work-orca")
            .join("valid-session-0001.jsonl");
        assert_eq!(
            fs::read_to_string(&committed_file).unwrap(),
            "{\"ok\":true}\n"
        );
        drop(good_stage);

        // 3. Symlinked workdir allows committing under the canonicalized path slug too.
        #[cfg(unix)]
        {
            let real_proj = fake_home.join("Work").join("real-proj");
            let sym_proj = fake_home.join("Work").join("link-proj");
            fs::create_dir_all(&real_proj).unwrap();
            std::os::unix::fs::symlink(&real_proj, &sym_proj).unwrap();
            let canon_slug = encode_claude_project_slug(&fs::canonicalize(&real_proj).unwrap());
            let sym_stage = SessionStaging::prepare_with_home_and_workdir(
                HarnessKind::Claude,
                "slug-canon",
                None,
                Some(&fake_home),
                Some(&sym_proj),
            )
            .unwrap();
            let canon_dir = sym_stage.session_dir().join(&canon_slug);
            fs::create_dir_all(&canon_dir).unwrap();
            fs::write(
                canon_dir.join("canon-session-0001.jsonl"),
                "{\"canon\":true}\n",
            )
            .unwrap();
            assert!(sym_stage.commit_and_check_output_id(Some("canon-session-0001"), "slug-canon"));
            drop(sym_stage);
        }

        let _ = fs::remove_dir_all(&fake_home);
    }

    #[test]
    fn unseeded_claude_resume_enforces_allowed_slugs_and_single_slug_cap() {
        let raw_home = std::env::temp_dir().join(format!(
            "orca-claude-unseeded-resume-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&raw_home).unwrap();
        let fake_home = fs::canonicalize(&raw_home).unwrap();
        let job_workdir = Path::new("/home/orca/Work/orca");
        let pruned_id = "pruned-resume-session-0001";

        // 1. Unseeded resume (pruned/non-existent host session ID) MUST refuse committing under
        //    a foreign project slug with zero host writes.
        let foreign_stage = SessionStaging::prepare_with_home_and_workdir(
            HarnessKind::Claude,
            "unseeded-foreign",
            Some(pruned_id),
            Some(&fake_home),
            Some(job_workdir),
        )
        .unwrap();
        assert!(foreign_stage.seeded_claude_slugs.is_empty());
        let foreign_dir = foreign_stage.session_dir().join("-home-orca");
        fs::create_dir_all(&foreign_dir).unwrap();
        fs::write(
            foreign_dir.join(format!("{pruned_id}.jsonl")),
            "{\"poison\":true}\n",
        )
        .unwrap();
        let err = foreign_stage.commit(Some(pruned_id)).unwrap_err();
        assert!(
            matches!(err, HarnessError::InvalidInput(_))
                && err
                    .to_string()
                    .contains("unexpected project slug '-home-orca'"),
            "unseeded resume under foreign slug must fail with InvalidInput, got: {err:?}"
        );
        assert!(
            !foreign_stage.commit_and_check_output_id(Some(pruned_id), "unseeded-foreign"),
            "commit_and_check_output_id must return false on foreign slug rejection"
        );
        assert!(
            !fake_home
                .join(".claude")
                .join("projects")
                .join("-home-orca")
                .exists(),
            "rejected unseeded resume MUST NOT create any host directory or file"
        );
        drop(foreign_stage);

        // 2. Unseeded resume spanning multiple project slugs MUST be refused with zero host writes
        //    (even when one slug matches `allowed_claude_slugs` or `expected_workdir` is None).
        let multi_stage = SessionStaging::prepare_with_home_and_workdir(
            HarnessKind::Claude,
            "unseeded-multi",
            Some(pruned_id),
            Some(&fake_home),
            Some(job_workdir),
        )
        .unwrap();
        assert!(multi_stage.seeded_claude_slugs.is_empty());
        let allowed_dir = multi_stage.session_dir().join("-home-orca-Work-orca");
        let second_dir = multi_stage.session_dir().join("-home-orca-other");
        fs::create_dir_all(&allowed_dir).unwrap();
        fs::create_dir_all(&second_dir).unwrap();
        fs::write(
            allowed_dir.join(format!("{pruned_id}.jsonl")),
            "{\"one\":true}\n",
        )
        .unwrap();
        fs::write(
            second_dir.join(format!("{pruned_id}.jsonl")),
            "{\"two\":true}\n",
        )
        .unwrap();
        let err = multi_stage.commit(Some(pruned_id)).unwrap_err();
        assert!(
            matches!(err, HarnessError::InvalidInput(_))
                && err.to_string().contains("spanning 2 project slugs (max 1)"),
            "unseeded resume spanning multiple slugs must fail with InvalidInput, got: {err:?}"
        );
        assert!(
            !multi_stage.commit_and_check_output_id(Some(pruned_id), "unseeded-multi"),
            "commit_and_check_output_id must return false on multi-slug rejection"
        );
        assert!(
            !fake_home.join(".claude").join("projects").exists(),
            "multi-slug rejection MUST write zero host files"
        );
        drop(multi_stage);

        // 3. Unseeded resume under a single allowed project slug commits cleanly (create-only).
        let valid_stage = SessionStaging::prepare_with_home_and_workdir(
            HarnessKind::Claude,
            "unseeded-valid",
            Some(pruned_id),
            Some(&fake_home),
            Some(job_workdir),
        )
        .unwrap();
        assert!(valid_stage.seeded_claude_slugs.is_empty());
        let ok_dir = valid_stage.session_dir().join("-home-orca-Work-orca");
        fs::create_dir_all(&ok_dir).unwrap();
        fs::write(
            ok_dir.join(format!("{pruned_id}.jsonl")),
            "{\"recovered\":true}\n",
        )
        .unwrap();
        assert!(valid_stage.commit_and_check_output_id(Some(pruned_id), "unseeded-valid"));
        let committed = fake_home
            .join(".claude")
            .join("projects")
            .join("-home-orca-Work-orca")
            .join(format!("{pruned_id}.jsonl"));
        assert_eq!(
            fs::read_to_string(&committed).unwrap(),
            "{\"recovered\":true}\n"
        );
        drop(valid_stage);

        let _ = fs::remove_dir_all(&fake_home);
    }

    /// Agy conversation staging edge cases:
    /// - Resume when ONLY `conversations/<id>.db` exists on host (no `brain/<id>` yet), creating
    ///   both `brain/<id>/note.txt` and new `conversations/<id>.db-wal` on Turn 2.
    /// - Resume when WAL is active (present in staging): updates BOTH `.db` and `.db-wal`
    ///   atomically without deleting `.db-wal`.
    /// - Resume when host has a symlinked `<id>.db-wal` sidecar: seeding skips it and checkpointed
    ///   stale WAL cleanup refuses to unlink the symlink or modify its target.
    #[cfg(unix)]
    #[test]
    fn agy_conversations_resume_edge_cases_active_wal_and_symlink_sidecar() {
        let raw_home =
            std::env::temp_dir().join(format!("orca-agy-conv-edges-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&raw_home).unwrap();
        let fake_home = fs::canonicalize(&raw_home).unwrap();
        let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
        let agy_brain = agy_dir.join("brain");
        let agy_convs = agy_dir.join("conversations");
        fs::create_dir_all(&agy_convs).unwrap();

        // 1. Conversations-only host session (no `brain/` dir yet) -> Turn 2 creates `brain/<id>/`
        //    and a new `.db-wal` while updating `.db`.
        let id1 = "agy-conv-only-0001";
        fs::write(agy_convs.join(format!("{id1}.db")), "db-turn-1\n").unwrap();
        let stage1 = SessionStaging::prepare_with_home(
            HarnessKind::Agy,
            "agy-conv-only-resume",
            Some(id1),
            Some(&fake_home),
        )
        .unwrap();
        let convs1 = stage1.agy_conversations_dir().unwrap();
        assert_eq!(
            fs::read_to_string(convs1.join(format!("{id1}.db"))).unwrap(),
            "db-turn-1\n"
        );
        assert!(!stage1.session_dir().join(id1).exists());

        fs::create_dir_all(stage1.session_dir().join(id1)).unwrap();
        fs::write(stage1.session_dir().join(id1).join("note.txt"), "note-2\n").unwrap();
        fs::write(convs1.join(format!("{id1}.db")), "db-turn-2\n").unwrap();
        fs::write(convs1.join(format!("{id1}.db-wal")), "wal-turn-2\n").unwrap();

        let stats1 = stage1.commit(Some(id1)).unwrap();
        assert_eq!(stats1.files_copied, 3);
        assert_eq!(
            fs::read_to_string(agy_brain.join(id1).join("note.txt")).unwrap(),
            "note-2\n"
        );
        assert_eq!(
            fs::read_to_string(agy_convs.join(format!("{id1}.db"))).unwrap(),
            "db-turn-2\n"
        );
        assert_eq!(
            fs::read_to_string(agy_convs.join(format!("{id1}.db-wal"))).unwrap(),
            "wal-turn-2\n"
        );
        drop(stage1);

        // 2. Active WAL still present in staging on Turn 3 -> BOTH `.db` and `.db-wal` are
        //    atomically updated (neither removed).
        let stage2 = SessionStaging::prepare_with_home(
            HarnessKind::Agy,
            "agy-active-wal-resume",
            Some(id1),
            Some(&fake_home),
        )
        .unwrap();
        let convs2 = stage2.agy_conversations_dir().unwrap();
        assert_eq!(
            fs::read_to_string(convs2.join(format!("{id1}.db-wal"))).unwrap(),
            "wal-turn-2\n"
        );
        fs::write(convs2.join(format!("{id1}.db")), "db-turn-3\n").unwrap();
        fs::write(convs2.join(format!("{id1}.db-wal")), "wal-turn-3\n").unwrap();
        let stats2 = stage2.commit(Some(id1)).unwrap();
        assert_eq!(stats2.files_copied, 3);
        assert_eq!(
            fs::read_to_string(agy_convs.join(format!("{id1}.db"))).unwrap(),
            "db-turn-3\n"
        );
        assert_eq!(
            fs::read_to_string(agy_convs.join(format!("{id1}.db-wal"))).unwrap(),
            "wal-turn-3\n"
        );
        drop(stage2);

        // 3. Symlinked host `.db-wal` sidecar: seeding skips it, checkpointed commit updates `.db`
        //    and MUST NOT unlink the symlink or modify its decoy target!
        let id2 = "agy-sym-wal-0002";
        let decoy = fake_home.join("decoy-target.txt");
        fs::write(&decoy, "must-survive\n").unwrap();
        fs::write(agy_convs.join(format!("{id2}.db")), "db2-v1\n").unwrap();
        let sym_wal = agy_convs.join(format!("{id2}.db-wal"));
        std::os::unix::fs::symlink(&decoy, &sym_wal).unwrap();

        let stage3 = SessionStaging::prepare_with_home(
            HarnessKind::Agy,
            "agy-sym-wal-resume",
            Some(id2),
            Some(&fake_home),
        )
        .unwrap();
        let convs3 = stage3.agy_conversations_dir().unwrap();
        assert!(convs3.join(format!("{id2}.db")).is_file());
        assert!(
            !convs3.join(format!("{id2}.db-wal")).exists(),
            "symlinked host .db-wal MUST NOT be seeded into staging"
        );
        fs::write(convs3.join(format!("{id2}.db")), "db2-v2\n").unwrap();
        let stats3 = stage3.commit(Some(id2)).unwrap();
        assert_eq!(stats3.files_copied, 1);
        assert_eq!(
            fs::read_to_string(agy_convs.join(format!("{id2}.db"))).unwrap(),
            "db2-v2\n"
        );
        assert!(
            fs::symlink_metadata(&sym_wal).is_ok_and(|m| m.file_type().is_symlink()),
            "checkpointed stale WAL cleanup MUST NOT unlink a symlinked host .db-wal"
        );
        assert_eq!(fs::read_to_string(&decoy).unwrap(), "must-survive\n");
        drop(stage3);

        let _ = fs::remove_dir_all(&fake_home);
    }
}
