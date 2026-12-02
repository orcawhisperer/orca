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
//!     nonexistent config/hook/skill/plugin files stay in ephemeral tmpfs and NEVER touch host,
//!     while ONLY non-executable session transcript subdirs (`~/.gemini/antigravity-cli/brain`,
//!     `~/.claude/{projects,sessions}`, `~/.codex/sessions`) are `--bind` mounted for `--resume`,
//!     and `~/.claude.json` is strictly `--ro-bind`. On older `bwrap < 0.9.0` without
//!     `--tmp-overlay`, falls back to `--bind` + `--ro-bind` overlays (including `--bind` on
//!     `~/.gemini/antigravity-cli` before `--ro-bind .../settings.json` to block parent renames).
//!   - `ANTHROPIC_API_KEY`: passed ONLY into `claude` when `[jobs].claude_pass_anthropic_api_key = true`.
//!   - `OPENAI_API_KEY`: passed ONLY into `codex` when `[jobs].codex_pass_openai_api_key = true`.
//!   - `GOOGLE_API_KEY`, `ANTHROPIC_WORKSPACE_ID`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`, and `ORCA_*`: ALWAYS scrubbed.
//! - **Loopback network isolation via `/usr/bin/pasta` (enabled by default):** When
//!   `[jobs].isolate_worker_loopback = true` and `/usr/bin/pasta` is available and passes its
//!   unprivileged user/net namespace probe, `bwrap` workers are wrapped in
//!   `pasta --config-net --no-map-gw --tcp-ports none --udp-ports none --tcp-ns none --udp-ns none --dns none --quiet --`
//!   so host `127.0.0.1` / `::1` loopback listeners (such as browser DevTools ports) and
//!   gateway-remapped host loopback are unreachable while outbound internet continues to work.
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

use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};

use crate::harness::{find_in_path, is_executable_file, HarnessError};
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

/// Cached one-time availability probe for `WorkerSandboxMode::Auto`.
static AUTO_BWRAP_PROBE: OnceLock<Option<PathBuf>> = OnceLock::new();

/// Cached one-time feature probe for `bwrap --tmp-overlay` support (>= 0.9.0).
static BWRAP_TMP_OVERLAY_SUPPORT: OnceLock<bool> = OnceLock::new();

/// Cached one-time availability probe for `/usr/bin/pasta` loopback network isolation.
static PASTA_PROBE: OnceLock<Option<PathBuf>> = OnceLock::new();

/// Maximum duration to wait for the one-time `pasta` smoke probe.
const PASTA_PROBE_TIMEOUT: Duration = Duration::from_secs(2);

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

    let mut remove_keys: Vec<OsString> =
        Vec::with_capacity(12 + config.extra_scrub_env_vars.len());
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

/// Runs a fast, bounded smoke probe (`pasta --config-net --no-map-gw --tcp-ports none
/// --udp-ports none --tcp-ns none --udp-ns none --dns none --quiet -- /usr/bin/true`) to verify
/// unprivileged user+net namespace isolation via `pasta` works on this host and exits cleanly.
pub fn probe_pasta_binary(pasta_bin: &Path) -> bool {
    if !is_executable_file(pasta_bin) {
        return false;
    }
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

/// Wraps an inner command (typically `bwrap`) in `/usr/bin/pasta` so the worker executes inside a
/// fresh unprivileged network namespace with outbound internet connectivity while ALL host
/// `127.0.0.1` / `::1` loopback listeners and gateway-remapped loopback traffic are blocked.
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

/// Builds a hardened [`tokio::process::Command`] for `program` + `args` according to `spec`.
///
/// Always scrubs provider API keys (`GEMINI_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`,
/// `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`), `ORCA_*`, and configured custom
/// scrub variables according to [`SandboxConfig`]. Never invokes a shell (`sh -c`).
pub fn build_sandboxed_command<S: AsRef<OsStr>>(
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
) -> Result<tokio::process::Command, HarnessError> {
    build_sandboxed_command_with_home(program, args, spec, None)
}

pub(crate) fn build_sandboxed_command_with_home<S: AsRef<OsStr>>(
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    home_override: Option<&Path>,
) -> Result<tokio::process::Command, HarnessError> {
    if spec.exec_workdir.as_os_str().is_empty() {
        return Err(HarnessError::InvalidInput(
            "sandbox exec_workdir cannot be empty".to_string(),
        ));
    }
    spec.config.validate()?;

    let cmd = match spec.mode {
        WorkerSandboxMode::Off => build_direct_command(
            program,
            args,
            &spec.exec_workdir,
            spec.harness,
            &spec.config,
        ),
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
            let pasta_opt = resolve_effective_pasta(spec);
            let inner = build_bwrap_command(
                &bwrap_bin,
                program,
                args,
                spec,
                home_override,
                pasta_opt.is_some(),
            )?;
            match pasta_opt {
                Some(pasta_bin) => wrap_command_with_pasta(&pasta_bin, inner),
                None => inner,
            }
        }
        WorkerSandboxMode::Auto => {
            let bwrap_opt = if let Some(ref explicit) = spec.bwrap_bin {
                resolve_bwrap_bin(Some(explicit)).filter(|p| probe_bwrap_binary(p))
            } else {
                probe_bwrap_available()
            };
            if let Some(bwrap_bin) = bwrap_opt {
                let pasta_opt = resolve_effective_pasta(spec);
                let inner = build_bwrap_command(
                    &bwrap_bin,
                    program,
                    args,
                    spec,
                    home_override,
                    pasta_opt.is_some(),
                )?;
                match pasta_opt {
                    Some(pasta_bin) => wrap_command_with_pasta(&pasta_bin, inner),
                    None => inner,
                }
            } else {
                match spec.job_mode {
                    JobMode::Execute => {
                        return Err(HarnessError::SandboxUnavailable(
                            "bwrap worker sandbox is unavailable on this host and execute-mode jobs fail closed under worker_sandbox='auto'; install bubblewrap (`bwrap`) or explicitly opt into `[jobs] worker_sandbox = \"off\"` in ~/.config/orca/config.toml"
                                .to_string(),
                        ));
                    }
                    JobMode::Plan => {
                        warn!(
                            "bwrap worker sandbox unavailable on this host; falling back to direct read-only plan execution with full env scrubbing"
                        );
                        build_direct_command(
                            program,
                            args,
                            &spec.exec_workdir,
                            spec.harness,
                            &spec.config,
                        )
                    }
                }
            }
        }
    };

    #[cfg(not(test))]
    if let Some(systemd_run_bin) = probe_systemd_scope_available() {
        return Ok(wrap_command_with_systemd_scope(
            &systemd_run_bin,
            spec.harness,
            cmd,
        ));
    }

    Ok(cmd)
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
        let trimmed_empty = h.as_os_str().is_empty()
            || h.to_str().is_some_and(|s| s.trim().is_empty());
        if trimmed_empty || !h.is_absolute() {
            return Err(HarnessError::InvalidInput(format!(
                "sandbox home override '{}' must be a non-empty absolute path",
                h.display()
            )));
        }
        return Ok(fs::canonicalize(h).unwrap_or_else(|_| h.to_path_buf()));
    }

    if let Some(raw_home) = std::env::var_os("HOME") {
        let is_blank = raw_home.is_empty()
            || raw_home.to_str().is_some_and(|s| s.trim().is_empty());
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

/// Safely binds an active harness state directory (strictly non-symlink and non-overlapping
/// with any sensitive mask). Returns `true` if `--bind` was emitted.
fn push_active_harness_bind_dir(
    bwrap_args: &mut Vec<OsString>,
    dir: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) -> bool {
    let Ok(meta) = fs::symlink_metadata(dir) else {
        return false;
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        warn!(
            path = %dir.display(),
            "refusing to bind symlinked or non-directory harness state path"
        );
        return false;
    }
    if is_path_inside_masked(dir, sensitive_paths) {
        warn!(
            path = %dir.display(),
            "refusing to bind harness state directory overlapping sensitive mask"
        );
        return false;
    }
    bwrap_args.push(OsString::from("--bind"));
    bwrap_args.push(dir.as_os_str().to_os_string());
    bwrap_args.push(dir.as_os_str().to_os_string());
    true
}

/// Mounts an active harness config/state directory on an ephemeral `--tmp-overlay`
/// (`--overlay-src <dir> --tmp-overlay <dir>`) when it exists on host as a real non-symlink
/// directory and does not overlap any sensitive mask.
///
/// Any writes, creations, deletions, or renames inside `<dir>` land strictly in an invisible
/// tmpfs that disappears when `bwrap` exits — NEVER mutating the host directory. Returns `true`
/// if the overlay flags were emitted.
fn push_active_harness_tmp_overlay_dir(
    bwrap_args: &mut Vec<OsString>,
    dir: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) -> bool {
    let Ok(meta) = fs::symlink_metadata(dir) else {
        return false;
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        warn!(
            path = %dir.display(),
            "refusing to overlay symlinked or non-directory harness state path"
        );
        return false;
    }
    if is_path_inside_masked(dir, sensitive_paths) {
        warn!(
            path = %dir.display(),
            "refusing to overlay harness state directory overlapping sensitive mask"
        );
        return false;
    }
    bwrap_args.push(OsString::from("--overlay-src"));
    bwrap_args.push(dir.as_os_str().to_os_string());
    bwrap_args.push(OsString::from("--tmp-overlay"));
    bwrap_args.push(dir.as_os_str().to_os_string());
    true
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

/// Fallback for older `bwrap < 0.9.0` without `--tmp-overlay`: emits
/// `--bind <gemini_dir>/antigravity-cli <gemini_dir>/antigravity-cli` (making it a mountpoint so
/// `mv ~/.gemini/antigravity-cli` fails with `EBUSY`) BEFORE overlaying
/// `<gemini_dir>/antigravity-cli/settings.json` strictly read-only (`--ro-bind`).
///
/// Checks ONLY via `symlink_metadata` (NEVER opens the file), preventing symlink traversal and
/// FIFO blocking hangs.
fn push_agy_ro_settings_bind(
    bwrap_args: &mut Vec<OsString>,
    gemini_dir: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) {
    let agy_dir = gemini_dir.join("antigravity-cli");
    if !push_active_harness_bind_dir(bwrap_args, &agy_dir, sensitive_paths) {
        return;
    }

    push_ro_file_bind_if_regular(bwrap_args, &agy_dir.join("settings.json"), sensitive_paths);
}

/// Overlays `~/.claude` config and hook paths (`settings.json`, `settings.local.json`,
/// `CLAUDE.md`, `hooks/`) strictly read-only (`--ro-bind`) after `--bind ~/.claude ~/.claude` so
/// sandboxed Claude workers cannot plant or modify host-executed hooks or settings (fallback for
/// older `bwrap < 0.9.0` without `--tmp-overlay`).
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
    for rel_file in ["settings.json", "settings.local.json", "CLAUDE.md"] {
        push_ro_file_bind_if_regular(bwrap_args, &claude_dir.join(rel_file), sensitive_paths);
    }
    push_ro_dir_bind_if_real(bwrap_args, &claude_dir.join("hooks"), sensitive_paths);
}

/// Overlays `~/.codex` config and hook paths (`config.toml`, `hooks/`, `hooks.json`) strictly
/// read-only (`--ro-bind`) after `--bind ~/.codex ~/.codex` so sandboxed Codex workers cannot
/// tamper with host-executed Codex configuration or hooks (fallback for older `bwrap < 0.9.0`).
fn push_codex_ro_config_binds(
    bwrap_args: &mut Vec<OsString>,
    codex_dir: &Path,
    sensitive_paths: &HashSet<PathBuf>,
) {
    for rel_file in ["config.toml", "hooks.json"] {
        push_ro_file_bind_if_regular(bwrap_args, &codex_dir.join(rel_file), sensitive_paths);
    }
    push_ro_dir_bind_if_real(bwrap_args, &codex_dir.join("hooks"), sensitive_paths);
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
    build_bwrap_argv_with_tmp_overlay(program, args, spec, home_override, bwrap_supports_tmp_overlay())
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
    build_bwrap_argv_inner(
        program,
        args,
        spec,
        home_override,
        &env_plan,
        false,
        use_tmp_overlay,
    )
}

fn build_bwrap_argv_inner<S: AsRef<OsStr>>(
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    home_override: Option<&Path>,
    env_plan: &HarnessEnvPlan,
    pasta_active: bool,
    use_tmp_overlay: bool,
) -> Result<Vec<OsString>, HarnessError> {
    let home = resolve_effective_home(home_override)?;

    let mut bwrap_args: Vec<OsString> = Vec::with_capacity(116);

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

    if pasta_active {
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
                push_mask_dir(
                    &mut bwrap_args,
                    &mut mounted_masks,
                    &mut sensitive_paths,
                    p,
                );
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
                push_mask_dir(
                    &mut bwrap_args,
                    &mut mounted_masks,
                    &mut sensitive_paths,
                    p,
                );
            }
        }
        if let Some(xdg_state) = std::env::var_os("XDG_STATE_HOME") {
            let p = PathBuf::from(xdg_state).join("orca");
            if p.is_absolute() {
                let canon_xdg_state = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
                allowed_state_roots.push(canon_xdg_state);
                push_mask_dir(
                    &mut bwrap_args,
                    &mut mounted_masks,
                    &mut sensitive_paths,
                    p,
                );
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
                    let common_dir = canon_admin.parent().and_then(Path::parent).ok_or_else(|| {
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
    // When `bwrap` supports `--tmp-overlay`, mount each active harness config dir on an ephemeral
    // tmpfs overlay so writes/creations/renames of existing OR nonexistent config/hook/skill/plugin
    // files NEVER persist to host, then selectively `--bind` ONLY the safe, non-executable session
    // transcript subdir so "Open in terminal" (`--resume`) persists cleanly.
    match spec.harness {
        HarnessKind::Agy => {
            let gemini_dir = home.join(".gemini");
            if use_tmp_overlay {
                if push_active_harness_tmp_overlay_dir(
                    &mut bwrap_args,
                    &gemini_dir,
                    &sensitive_paths,
                ) {
                    let agy_dir = gemini_dir.join("antigravity-cli");
                    let agy_dir_real = fs::symlink_metadata(&agy_dir)
                        .is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir())
                        && !is_path_inside_masked(&agy_dir, &sensitive_paths);
                    if agy_dir_real {
                        push_active_harness_bind_dir(
                            &mut bwrap_args,
                            &agy_dir.join("brain"),
                            &sensitive_paths,
                        );
                    }
                }
            } else if push_active_harness_bind_dir(&mut bwrap_args, &gemini_dir, &sensitive_paths) {
                push_agy_ro_settings_bind(&mut bwrap_args, &gemini_dir, &sensitive_paths);
            }
        }
        HarnessKind::Claude => {
            let claude_dir = home.join(".claude");
            if use_tmp_overlay {
                if push_active_harness_tmp_overlay_dir(
                    &mut bwrap_args,
                    &claude_dir,
                    &sensitive_paths,
                ) {
                    for rel_session in ["projects", "sessions"] {
                        push_active_harness_bind_dir(
                            &mut bwrap_args,
                            &claude_dir.join(rel_session),
                            &sensitive_paths,
                        );
                    }
                }
            } else if push_active_harness_bind_dir(&mut bwrap_args, &claude_dir, &sensitive_paths) {
                push_claude_ro_config_binds(&mut bwrap_args, &claude_dir, &sensitive_paths);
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
            if use_tmp_overlay {
                if push_active_harness_tmp_overlay_dir(
                    &mut bwrap_args,
                    &codex_dir,
                    &sensitive_paths,
                ) {
                    push_active_harness_bind_dir(
                        &mut bwrap_args,
                        &codex_dir.join("sessions"),
                        &sensitive_paths,
                    );
                }
            } else if push_active_harness_bind_dir(&mut bwrap_args, &codex_dir, &sensitive_paths) {
                push_codex_ro_config_binds(&mut bwrap_args, &codex_dir, &sensitive_paths);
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

    Ok(bwrap_args)
}

fn build_bwrap_command<S: AsRef<OsStr>>(
    bwrap_bin: &Path,
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    home_override: Option<&Path>,
    pasta_active: bool,
) -> Result<tokio::process::Command, HarnessError> {
    spec.config.validate()?;
    let env_plan = resolve_harness_env_plan(Some(spec.harness), &spec.config);
    let bwrap_args = build_bwrap_argv_inner(
        program,
        args,
        spec,
        home_override,
        &env_plan,
        pasta_active,
        bwrap_supports_tmp_overlay(),
    )?;
    let mut cmd = tokio::process::Command::new(bwrap_bin);
    cmd.args(bwrap_args).current_dir(&spec.exec_workdir);
    apply_harness_env_plan(&mut cmd, &env_plan);
    Ok(cmd)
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
        };

        // 1) Cannot read ~/.config/orca/env (ENOENT) and ~/.config/orca appears empty if present.
        let env_cat = build_sandboxed_command(Path::new("/usr/bin/cat"), &[&orca_env_file], &plan_spec)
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
            let ak_cat = build_sandboxed_command(Path::new("/usr/bin/cat"), &[&api_keys], &plan_spec)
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
        assert_eq!(validate_worktree_git_admin_dir(&admin_dir).unwrap(), admin_dir);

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
            &[evil_src.as_os_str(), admin_dir.join("commondir").as_os_str()],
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
        fs::write(fake_home.join(".cargo").join("credentials.toml"), "secret\n").unwrap();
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

        // MEDIUM #6: Symlinked `~/.gemini` MUST NOT be bound RW; extra masks MUST be emitted!
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(
                fake_home.join(".config").join("orca"),
                fake_home.join(".gemini"),
            )
            .unwrap();
        }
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
        };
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
        let gemini_str = fake_home.join(".gemini").to_string_lossy().into_owned();
        assert!(
            !argv.windows(3).any(|w| w == ["--bind", &gemini_str, &gemini_str]),
            "symlinked ~/.gemini MUST NOT be bound RW"
        );
        assert!(
            !argv
                .windows(2)
                .any(|w| w == ["--tmp-overlay", &gemini_str] || w == ["--overlay-src", &gemini_str]),
            "symlinked ~/.gemini MUST NOT be mounted via --tmp-overlay"
        );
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
        let orcad_out = build_sandboxed_command_with_home(
            &mock_orcad,
            &[] as &[&str],
            &spec,
            Some(&fake_home),
        )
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
    fn cross_harness_isolation_masks_other_two_harnesses_and_binds_only_active() {
        let fake_home =
            std::env::temp_dir().join(format!("orca-sandbox-xh-{}", uuid::Uuid::new_v4()));
        let workdir = fake_home.join("Work").join("proj");
        fs::create_dir_all(&workdir).unwrap();
        fs::create_dir_all(
            fake_home
                .join(".gemini")
                .join("antigravity-cli")
                .join("brain"),
        )
        .unwrap();
        fs::create_dir_all(fake_home.join(".claude").join("projects")).unwrap();
        fs::create_dir_all(fake_home.join(".claude").join("sessions")).unwrap();
        fs::write(fake_home.join(".claude.json"), "{}\n").unwrap();
        fs::create_dir_all(fake_home.join(".codex").join("sessions")).unwrap();

        let cases = [
            (
                HarnessKind::Agy,
                ".gemini",
                vec![".gemini/antigravity-cli/brain"],
                vec![".claude", ".codex"],
                true,
            ),
            (
                HarnessKind::Claude,
                ".claude",
                vec![".claude/projects", ".claude/sessions"],
                vec![".gemini", ".codex"],
                false,
            ),
            (
                HarnessKind::Codex,
                ".codex",
                vec![".codex/sessions"],
                vec![".gemini", ".claude"],
                true,
            ),
        ];

        let supports_overlay = bwrap_supports_tmp_overlay();

        for (harness, active_dir, expected_sessions, expected_tmpfs, claude_json_masked) in cases {
            let spec = SandboxSpec {
                mode: WorkerSandboxMode::Bwrap,
                harness,
                job_mode: JobMode::Plan,
                exec_workdir: workdir.clone(),
                worktree_path: None,
                worktree_git_admin_dir: None,
                bwrap_bin: None,
                pasta_bin: None,
                config: SandboxConfig::default(),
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
                for rel_sess in expected_sessions {
                    let sess_path = fake_home.join(rel_sess).to_string_lossy().into_owned();
                    let sess_idx = argv
                        .windows(3)
                        .position(|w| w == ["--bind", &sess_path, &sess_path])
                        .unwrap_or_else(|| {
                            panic!("expected RW --bind for session dir {sess_path} on {harness:?}")
                        });
                    assert!(
                        sess_idx > overlay_idx,
                        "session dir --bind {sess_path} ({sess_idx}) must follow --tmp-overlay ({overlay_idx})"
                    );
                }
            } else {
                assert!(
                    argv.windows(3)
                        .any(|w| w == ["--bind", &active_path, &active_path]),
                    "expected fallback RW --bind for active harness {harness:?} path {active_path}"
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
            let cj = fake_home.join(".claude.json").to_string_lossy().into_owned();
            assert!(
                !argv.windows(3).any(|w| w == ["--bind", &cj, &cj]),
                ".claude.json must NEVER be bound read-write for {harness:?}"
            );
            if claude_json_masked {
                assert!(
                    argv.windows(3).any(|w| w == ["--ro-bind", "/dev/null", &cj]),
                    "expected /dev/null mask on .claude.json when running {harness:?}"
                );
            } else {
                assert!(
                    !argv.windows(3).any(|w| w == ["--ro-bind", "/dev/null", &cj]),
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
                    &mk_spec(HarnessKind::Agy, WorkerSandboxMode::Bwrap, default_cfg.clone()),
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
                    &mk_spec(HarnessKind::Agy, WorkerSandboxMode::Bwrap, opt_in_cfg.clone()),
                    Some(&fake_home),
                )
                .unwrap(),
            );
            let optin_claude_argv = to_strs(
                build_bwrap_argv(
                    Path::new("/usr/bin/env"),
                    &[] as &[&str],
                    &mk_spec(HarnessKind::Claude, WorkerSandboxMode::Bwrap, opt_in_cfg.clone()),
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
            let unset_agy_keys = collect_scrubbed_env_keys_for_harness(
                Some(HarnessKind::Agy),
                &dedicated_unset_cfg,
            );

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
            let dedicated_orca_agy_child =
                spawn_off(HarnessKind::Agy, dedicated_orca_cfg.clone());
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

    /// N1 & HIGH-1/2 regression: verifies both `--tmp-overlay` mode (`--overlay-src ~/.gemini
    /// --tmp-overlay ~/.gemini` + selective `--bind ~/.gemini/antigravity-cli/brain`) and legacy
    /// fallback (`--bind ~/.gemini` + `--bind ~/.gemini/antigravity-cli` BEFORE `--ro-bind
    /// settings.json`), skipping symlinks cleanly in both modes.
    #[test]
    fn agy_bwrap_argv_ro_binds_regular_settings_json_and_skips_symlinks() {
        let fake_home =
            std::env::temp_dir().join(format!("orca-sandbox-roset-{}", uuid::Uuid::new_v4()));
        let workdir = fake_home.join("Work").join("proj");
        let agy_dir = fake_home.join(".gemini").join("antigravity-cli");
        let brain_dir = agy_dir.join("brain");
        fs::create_dir_all(&workdir).unwrap();
        fs::create_dir_all(&brain_dir).unwrap();
        let settings_file = agy_dir.join("settings.json");
        fs::write(&settings_file, r#"{"modelProvider":"antigravity"}"#).unwrap();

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
        };

        let to_strs = |v: Vec<OsString>| -> Vec<String> {
            v.into_iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect()
        };

        let gemini_str = fake_home.join(".gemini").to_string_lossy().into_owned();
        let agy_dir_str = agy_dir.to_string_lossy().into_owned();
        let brain_str = brain_dir.to_string_lossy().into_owned();
        let settings_str = settings_file.to_string_lossy().into_owned();

        // 1. `--tmp-overlay` mode: ephemeral overlay on `~/.gemini`, followed by `--bind` on `brain/`.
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
            .position(|w| w == ["--bind", &brain_str, &brain_str])
            .expect("expected --bind ~/.gemini/antigravity-cli/brain");
        assert!(
            brain_bind_idx > overlay_idx,
            "--bind brain ({brain_bind_idx}) MUST appear AFTER --tmp-overlay ~/.gemini ({overlay_idx})"
        );
        assert!(
            !overlay_argv
                .windows(3)
                .any(|w| w == ["--bind", &gemini_str, &gemini_str]),
            "tmp-overlay mode must not emit RW --bind on ~/.gemini"
        );

        // 2. Legacy fallback (`use_tmp_overlay = false`): `--bind ~/.gemini`, then
        //    `--bind ~/.gemini/antigravity-cli` (blocks parent rename with EBUSY), then
        //    `--ro-bind settings.json`.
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
        let ro_idx = fallback_argv
            .windows(3)
            .position(|w| w == ["--ro-bind", &settings_str, &settings_str])
            .expect("expected --ro-bind settings.json settings.json");
        assert!(
            agy_bind_idx > rw_idx,
            "--bind antigravity-cli ({agy_bind_idx}) MUST appear AFTER --bind ~/.gemini ({rw_idx})"
        );
        assert!(
            ro_idx > agy_bind_idx,
            "--ro-bind settings.json ({ro_idx}) MUST appear AFTER --bind antigravity-cli ({agy_bind_idx})"
        );

        // 3. Symlinked `settings.json` and symlinked `brain/` MUST be skipped cleanly.
        #[cfg(unix)]
        {
            let target = fake_home.join("other.json");
            let decoy_dir = fake_home.join("decoy-brain");
            fs::write(&target, "{}\n").unwrap();
            fs::create_dir_all(&decoy_dir).unwrap();
            fs::remove_file(&settings_file).unwrap();
            fs::remove_dir(&brain_dir).unwrap();
            std::os::unix::fs::symlink(&target, &settings_file).unwrap();
            std::os::unix::fs::symlink(&decoy_dir, &brain_dir).unwrap();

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

            let sym_overlay_argv = to_strs(
                build_bwrap_argv_with_tmp_overlay(
                    Path::new("/usr/bin/true"),
                    &[] as &[&str],
                    &spec,
                    Some(&fake_home),
                    true,
                )
                .unwrap(),
            );
            assert!(
                !sym_overlay_argv
                    .windows(3)
                    .any(|w| w == ["--bind", &brain_str, &brain_str]),
                "symlinked brain dir must not be --bind mounted"
            );
        }

        let _ = fs::remove_dir_all(&fake_home);
    }

    /// N1 & HIGH-1/2 live penetration test: inside real `bwrap`, `agy` CAN read `settings.json`
    /// and persist session transcripts under `~/.gemini/antigravity-cli/brain/`, while tampering
    /// with `settings.json`, unlinking it, creating nonexistent `GEMINI.md`, or renaming
    /// `~/.gemini/antigravity-cli` NEVER mutates the host.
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

        // 2. Writing a session transcript file in `~/.gemini/antigravity-cli/brain/` DOES persist!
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
            "brain/ transcript dir must be writable: {}",
            String::from_utf8_lossy(&touch_brain.stderr)
        );
        assert!(brain_transcript.is_file());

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
        };
        let started = Instant::now();
        let iso_out = build_sandboxed_command_with_home(
            Path::new("/usr/bin/python3"),
            &["-c", &connect_py],
            &isolated_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(4),
            "pasta-wrapped bwrap took too long to exit: {:?}",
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
        let shared_out = build_sandboxed_command_with_home(
            Path::new("/usr/bin/python3"),
            &["-c", &connect_py],
            &shared_spec,
            Some(&fake_home),
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            shared_out.status.success(),
            "positive control with isolate_worker_loopback=false should reach 127.0.0.1:{port}: {}",
            String::from_utf8_lossy(&shared_out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&shared_out.stdout).trim(), "CONNECTED");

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

        let sensitive_goal =
            "inspect ${HOME} and $GEMINI_API_KEY with literal $$ top-secret-goal";
        let workdir_str = workdir.to_string_lossy().into_owned();

        let assert_scope_header =
            |cmd: &tokio::process::Command, expected_harness: &str| -> (String, Vec<String>) {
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
                let suffix = args[4]
                    .strip_prefix(&prefix)
                    .unwrap_or_else(|| {
                        panic!("expected unit arg starting with '{prefix}', got '{}'", args[4])
                    });
                assert_eq!(suffix.len(), 8, "expected 8-char hex suffix, got '{suffix}'");
                assert!(
                    suffix
                        .chars()
                        .all(|c| matches!(c, '0'..='9' | 'a'..='f')),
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
        assert!(direct_envs.contains(&(
            "CUSTOM_PASSTHROUGH".to_string(),
            Some("ok".to_string())
        )));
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
        assert_eq!(bwrap_tail.first().map(String::as_str), Some("/usr/bin/bwrap"));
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
            let tmp = std::env::temp_dir()
                .join(format!("orca-sandbox-probe-{}", uuid::Uuid::new_v4()));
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
        let tmp =
            std::env::temp_dir().join(format!("orca-sandbox-multi-{}", uuid::Uuid::new_v4()));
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
                (HarnessKind::Agy, spawn_off(HarnessKind::Agy, default_cfg.clone())),
                (
                    HarnessKind::Claude,
                    spawn_off(HarnessKind::Claude, default_cfg.clone()),
                ),
                (HarnessKind::Codex, spawn_off(HarnessKind::Codex, default_cfg)),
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
            let stdout =
                String::from_utf8_lossy(&child.wait_with_output().await.unwrap().stdout)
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
            let stdout =
                String::from_utf8_lossy(&child.wait_with_output().await.unwrap().stdout)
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
        let claude_projects = claude_dir.join("projects");
        let claude_sessions = claude_dir.join("sessions");
        let claude_json = fake_home.join(".claude.json");
        let codex_dir = fake_home.join(".codex");
        let codex_hooks = codex_dir.join("hooks");
        let codex_sessions = codex_dir.join("sessions");
        fs::create_dir_all(&workdir).unwrap();
        fs::create_dir_all(&claude_hooks).unwrap();
        fs::create_dir_all(&claude_projects).unwrap();
        fs::create_dir_all(&claude_sessions).unwrap();
        fs::write(&claude_json, "{\"mcpServers\":{}}\n").unwrap();
        fs::create_dir_all(&codex_hooks).unwrap();
        fs::create_dir_all(&codex_sessions).unwrap();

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
        };
        let codex_spec = SandboxSpec {
            harness: HarnessKind::Codex,
            ..claude_spec.clone()
        };

        let claude_dir_str = claude_dir.to_string_lossy().into_owned();
        let claude_json_str = claude_json.to_string_lossy().into_owned();
        let claude_projects_str = claude_projects.to_string_lossy().into_owned();
        let claude_sessions_str = claude_sessions.to_string_lossy().into_owned();
        let codex_dir_str = codex_dir.to_string_lossy().into_owned();
        let codex_sessions_str = codex_sessions.to_string_lossy().into_owned();

        // 1. `--tmp-overlay` mode: ephemeral overlay on config dirs, selective RW `--bind` ONLY
        //    on session transcript subdirs, and strictly `--ro-bind` on `~/.claude.json`.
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
        for sess in [&claude_projects_str, &claude_sessions_str] {
            let idx = claude_overlay_argv
                .windows(3)
                .position(|w| w == ["--bind", sess, sess])
                .unwrap_or_else(|| panic!("expected --bind for Claude session dir {sess}"));
            assert!(idx > claude_ov_idx);
        }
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
            .position(|w| w == ["--bind", &codex_sessions_str, &codex_sessions_str])
            .expect("expected --bind for ~/.codex/sessions");
        assert!(codex_sess_idx > codex_ov_idx);

        // 2. Legacy fallback (`use_tmp_overlay = false`): `--bind` + `--ro-bind` overlays on
        //    existing config/hooks, and `~/.claude.json` STILL strictly `--ro-bind`.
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
        for ro_path in [&claude_settings, &claude_local, &claude_md, &claude_hooks] {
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
        for ro_path in [&codex_config, &codex_hooks_json, &codex_hooks] {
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

        // 3. Symlinked settings/config/hooks/session dirs MUST be skipped cleanly (never followed).
        #[cfg(unix)]
        {
            let decoy_file = fake_home.join("decoy.txt");
            let decoy_dir = fake_home.join("decoy-dir");
            fs::write(&decoy_file, "decoy\n").unwrap();
            fs::create_dir_all(&decoy_dir).unwrap();
            fs::remove_file(&claude_settings).unwrap();
            fs::remove_dir(&claude_hooks).unwrap();
            fs::remove_dir(&claude_projects).unwrap();
            fs::remove_file(&claude_json).unwrap();
            fs::remove_file(&codex_config).unwrap();
            fs::remove_dir(&codex_sessions).unwrap();
            std::os::unix::fs::symlink(&decoy_file, &claude_settings).unwrap();
            std::os::unix::fs::symlink(&decoy_dir, &claude_hooks).unwrap();
            std::os::unix::fs::symlink(&decoy_dir, &claude_projects).unwrap();
            std::os::unix::fs::symlink(&decoy_file, &claude_json).unwrap();
            std::os::unix::fs::symlink(&decoy_file, &codex_config).unwrap();
            std::os::unix::fs::symlink(&decoy_dir, &codex_sessions).unwrap();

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

            let claude_sym_overlay = to_strs(
                build_bwrap_argv_with_tmp_overlay(
                    Path::new("/usr/bin/true"),
                    &[] as &[&str],
                    &claude_spec,
                    Some(&fake_home),
                    true,
                )
                .unwrap(),
            );
            assert!(
                !claude_sym_overlay
                    .windows(3)
                    .any(|w| w == ["--bind", &claude_projects_str, &claude_projects_str]),
                "symlinked ~/.claude/projects must not be --bind mounted"
            );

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

            let codex_sym_overlay = to_strs(
                build_bwrap_argv_with_tmp_overlay(
                    Path::new("/usr/bin/true"),
                    &[] as &[&str],
                    &codex_spec,
                    Some(&fake_home),
                    true,
                )
                .unwrap(),
            );
            assert!(
                !codex_sym_overlay
                    .windows(3)
                    .any(|w| w == ["--bind", &codex_sessions_str, &codex_sessions_str]),
                "symlinked ~/.codex/sessions must not be --bind mounted"
            );
        }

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
        };
        let codex_spec = SandboxSpec {
            harness: HarnessKind::Codex,
            ..claude_spec.clone()
        };
        let agy_spec = SandboxSpec {
            harness: HarnessKind::Agy,
            ..claude_spec.clone()
        };

        let payload = workdir.join("payload.txt");
        fs::write(&payload, "pwned\n").unwrap();

        // (e) Writing session transcript files inside `~/.claude/projects/`, `~/.claude/sessions/`,
        //     `~/.codex/sessions/`, and `~/.gemini/antigravity-cli/brain/` DOES persist to host!
        let claude_proj_transcript = claude_projects.join("transcript.jsonl");
        let claude_sess_transcript = claude_sessions.join("session.json");
        let codex_sess_transcript = codex_sessions.join("session.jsonl");
        let agy_brain_transcript = agy_brain.join("transcript.jsonl");

        for (spec, path) in [
            (&claude_spec, &claude_proj_transcript),
            (&claude_spec, &claude_sess_transcript),
            (&codex_spec, &codex_sess_transcript),
            (&agy_spec, &agy_brain_transcript),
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
                "session transcript path {} must be writable: {}",
                path.display(),
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(
                path.is_file(),
                "session transcript {} MUST persist to host",
                path.display()
            );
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
        assert!(agy_dir.is_dir(), "host ~/.gemini/antigravity-cli must remain intact");
        assert!(!agy_moved.exists(), "host ~/.gemini/antigravity-cli.orig must not exist");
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

        let _ = fs::remove_dir_all(&fake_home);
    }

    #[tokio::test]
    async fn auto_mode_fails_closed_for_execute_falls_back_for_plan_and_bwrap_unshares_ipc_uts() {
        let tmp =
            std::env::temp_dir().join(format!("orca-sandbox-auto-{}", uuid::Uuid::new_v4()));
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
            for expected_keep in ["XDG_SESSION_TOKEN", "XDG_ACTIVATION_TOKEN", "HARMLESS_SYSTEM_VAR"]
            {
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
        let tmp = std::env::temp_dir().join(format!("orca-sandbox-proc-u-{}", uuid::Uuid::new_v4()));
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
        assert!(!agy_plan.remove_keys.contains(&OsString::from("GEMINI_API_KEY")));
        assert!(agy_plan.remove_keys.contains(&OsString::from(custom_brain_key)));

        let agy_dedicated = SandboxConfig {
            agy_gemini_api_key_env: Some(custom_agy_key.to_string()),
            ..SandboxConfig::default()
        };
        let agy_ded_plan = resolve_harness_env_plan(Some(HarnessKind::Agy), &agy_dedicated);
        assert_eq!(
            agy_ded_plan.inject_gemini_api_key,
            Some(OsString::from("proc-secret-agy"))
        );
        assert!(!agy_ded_plan.remove_keys.contains(&OsString::from("GEMINI_API_KEY")));
        assert!(agy_ded_plan.remove_keys.contains(&OsString::from(custom_agy_key)));
        assert!(agy_ded_plan.remove_keys.contains(&OsString::from(custom_brain_key)));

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
}
