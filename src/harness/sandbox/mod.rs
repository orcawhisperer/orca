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

mod bwrap;
mod cgroup;
mod env;
mod pasta;
mod staging;
#[cfg(test)]
mod tests;

use std::ffi::OsStr;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use tracing::warn;

#[cfg(unix)]
use crate::fs_safe;
pub use crate::fs_safe::{probe_bwrap_available, probe_bwrap_binary, resolve_bwrap_bin};
use crate::harness::HarnessError;
pub use crate::types::WorkerSandboxMode;
use crate::types::{is_valid_env_var_name, JobMode, JobsConfig};

#[cfg(test)]
pub(crate) use bwrap::build_bwrap_argv;
pub use bwrap::{bwrap_supports_tmp_overlay, validate_worktree_git_admin_dir};
pub use cgroup::{
    probe_systemd_scope_available, probe_systemd_scope_binary, resolve_systemd_run_bin,
    warmup_systemd_scope_probe, wrap_command_with_systemd_scope,
};
pub use env::{
    collect_scrubbed_env_keys, collect_scrubbed_env_keys_for_harness, resolve_harness_env_plan,
    scrub_child_env, scrub_child_env_for_harness, scrub_std_child_env,
    scrub_std_child_env_for_harness, HarnessEnvPlan,
};
pub use pasta::{
    probe_pasta_available, probe_pasta_binary, resolve_pasta_bin, warmup_pasta_probe,
    wrap_command_with_pasta,
};
#[cfg(test)]
pub(crate) use staging::validate_codex_session_id;
pub(crate) use staging::ObservedIdCache;
pub use staging::{
    cleanup_stale_session_staging, encode_claude_project_slug, SessionCommitStats, SessionStaging,
    MAX_SESSION_COPY_BYTES, MAX_SESSION_COPY_DEPTH, MAX_SESSION_COPY_FILES,
};

use bwrap::{build_bwrap_command_with_overlay, resolve_effective_tmp_overlay, BwrapBuildOptions};
#[cfg(target_os = "linux")]
use cgroup::attach_pdeathsig;
use pasta::{resolve_effective_pasta, PastaNetGuard};
#[cfg(target_os = "linux")]
use pasta::{spawn_bwrap_with_pasta_attach, PastaBwrapSpawn};

#[cfg(test)]
pub(crate) use crate::proc::ENV_TEST_LOCK;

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
/// `PastaNetGuard` that cleans up the PID-attached `pasta` daemon and pidfile on drop.
#[derive(Debug)]
pub struct SpawnedSandboxedChild {
    pub child: tokio::process::Child,
    pub staging_mounted: bool,
    _pasta_guard: Option<PastaNetGuard>,
}

impl SpawnedSandboxedChild {
    /// Awaits the spawned child to completion and collects stdout/stderr while keeping any
    /// attached `PastaNetGuard` alive until the child has exited.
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
                    JobMode::Plan if !crate::proc::protected_files().is_empty() => {
                        Err(HarnessError::SandboxUnavailable(
                            "A configured provider key file requires Bubblewrap for background jobs. Install bwrap and try again.".into()
                        ))
                    }
                    JobMode::Plan => {
                        warn!(
                            "bwrap worker sandbox unavailable on this host; falling back to a direct plan without filesystem isolation, with environment scrubbing"
                        );
                        Ok(SandboxLaunchPlan::Direct)
                    }
                }
            }
        }
    }
}

/// Standard I/O configuration passed to [`spawn_sandboxed_child_with_home`].
pub struct ChildStdio {
    pub stdin: std::process::Stdio,
    pub stdout: std::process::Stdio,
    pub stderr: std::process::Stdio,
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
    spawn_sandboxed_child_with_home(
        program,
        args,
        spec,
        None,
        ChildStdio {
            stdin,
            stdout,
            stderr,
        },
    )
    .await
}

/// Deterministic variant of [`spawn_sandboxed_child`] accepting an explicit `home_override`
/// (used by unit and live `bwrap` penetration tests with an isolated fake `$HOME`).
pub async fn spawn_sandboxed_child_with_home<S: AsRef<OsStr>>(
    program: &Path,
    args: &[S],
    spec: &SandboxSpec,
    home_override: Option<&Path>,
    stdio: ChildStdio,
) -> Result<SpawnedSandboxedChild, HarnessError> {
    let ChildStdio {
        stdin,
        stdout,
        stderr,
    } = stdio;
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
                BwrapBuildOptions {
                    home_override,
                    pasta_active: false,
                    pasta_handshake_fds: None,
                    use_tmp_overlay,
                },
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
                    program,
                    args,
                    spec,
                    PastaBwrapSpawn {
                        bwrap_bin: &bwrap_bin,
                        pasta_bin: &pasta_bin,
                        home_override,
                        use_tmp_overlay,
                    },
                    ChildStdio {
                        stdin,
                        stdout,
                        stderr,
                    },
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
                    BwrapBuildOptions {
                        home_override,
                        pasta_active: false,
                        pasta_handshake_fds: None,
                        use_tmp_overlay,
                    },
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
            BwrapBuildOptions {
                home_override,
                pasta_active: false,
                pasta_handshake_fds: None,
                use_tmp_overlay,
            },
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

pub(super) fn build_direct_command<S: AsRef<OsStr>>(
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
pub(super) fn current_euid() -> u32 {
    fs_safe::current_euid()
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
pub(super) fn resolve_effective_home(
    home_override: Option<&Path>,
) -> Result<PathBuf, HarnessError> {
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
