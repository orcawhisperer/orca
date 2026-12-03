//! Shared execution scaffolding for Orca's pluggable agency harnesses (`agy`, `claude`, `codex`).
//!
//! Centralizes:
//! - Binary resolution & adapter runtime configuration ([`HarnessRunnerConfig`])
//! - Terminal-launch wrapper construction and detached spawning
//!   ([`build_harness_terminal_launch_command`], [`HarnessRunnerConfig::open_in_terminal`],
//!   [`HarnessRunnerConfig::open_directory_in_terminal`])
//! - Sandboxed subprocess setup (`SessionStaging` + `PastaNetGuard` + `spawn_sandboxed_child`),
//!   bounded NDJSON stream reading, idle/total/post-result watchdogs, forged-ID sanitization, and
//!   cancellation/timeout/copy-back teardown ([`run_sandboxed_harness_job`]).
//!
//! Adapter-specific CLI argv builders, flag security verifiers, and NDJSON stream parsers remain
//! isolated inside `agy.rs`, `claude.rs`, and `codex.rs`.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use tokio::io::BufReader;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::warn;

use crate::harness::sandbox::{
    spawn_sandboxed_child, HarnessKind, ObservedIdCache, SandboxConfig, SandboxSpec, SessionStaging,
};
use crate::harness::{
    build_plain_terminal_command, build_terminal_wrapper_command_with_ctl, collect_stderr_bounded,
    find_in_path, is_executable_file, read_bounded_line, resolve_orca_ctl_bin,
    resolve_uwsm_app_bin, resolve_xdg_terminal_exec_bin, spawn_bounded_stderr_drain,
    spawn_detached_for_harness, terminate_process_group, truncate_chars, validate_conversation_id,
    BoundedLine, HarnessError, HarnessProgress, HarnessRunOutput, HarnessRunRequest,
    TerminalLauncherEnv, WorkerSandboxMode, DEFAULT_POST_RESULT_GRACE_MS, DEFAULT_SIGTERM_GRACE_MS,
    DEFAULT_STDOUT_IDLE_TIMEOUT_SECS, MAX_HARNESS_LINE_BYTES, STDERR_DRAIN_TIMEOUT,
};
use crate::types::JobMode;

/// Shared runtime configuration embedded by `AgyAdapter`, `ClaudeAdapter`, and `CodexAdapter`.
#[derive(Debug, Clone)]
pub(crate) struct HarnessRunnerConfig {
    pub(crate) bin_override: Option<PathBuf>,
    pub(crate) idle_timeout: Duration,
    pub(crate) term_grace: Duration,
    pub(crate) post_result_grace: Duration,
    pub(crate) uwsm_app_bin_override: Option<PathBuf>,
    pub(crate) xdg_terminal_exec_bin_override: Option<PathBuf>,
    pub(crate) sandbox_config: SandboxConfig,
}

impl Default for HarnessRunnerConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl HarnessRunnerConfig {
    pub(crate) fn new() -> Self {
        Self {
            bin_override: None,
            idle_timeout: Duration::from_secs(DEFAULT_STDOUT_IDLE_TIMEOUT_SECS),
            term_grace: Duration::from_millis(DEFAULT_SIGTERM_GRACE_MS),
            post_result_grace: Duration::from_millis(DEFAULT_POST_RESULT_GRACE_MS),
            uwsm_app_bin_override: None,
            xdg_terminal_exec_bin_override: None,
            sandbox_config: SandboxConfig::default(),
        }
    }

    pub(crate) fn with_bin(bin_path: impl Into<PathBuf>) -> Self {
        Self {
            bin_override: Some(bin_path.into()),
            ..Self::new()
        }
    }

    /// Resolves the executable path for `kind`, probing any explicit override first, then `$PATH`,
    /// then standard mise/local/system install locations so `orcad.service` discovers harnesses
    /// even under a minimal systemd `PATH`.
    pub(crate) fn resolve_bin(&self, kind: HarnessKind) -> Option<PathBuf> {
        if let Some(ref explicit) = self.bin_override {
            return is_executable_file(explicit).then(|| explicit.clone());
        }
        let bin_name = kind.as_str();
        if let Some(found) = find_in_path(bin_name) {
            return Some(found);
        }

        let home = std::env::var_os("HOME").map(PathBuf::from);
        let mut candidates = Vec::new();
        if let Some(h) = home {
            match kind {
                HarnessKind::Agy => {
                    candidates.push(
                        h.join(".local")
                            .join("share")
                            .join("mise")
                            .join("installs")
                            .join("antigravity-cli")
                            .join("latest")
                            .join("agy"),
                    );
                    candidates.push(
                        h.join(".local")
                            .join("share")
                            .join("mise")
                            .join("shims")
                            .join("agy"),
                    );
                    candidates.push(h.join(".local").join("bin").join("agy"));
                }
                HarnessKind::Claude => {
                    candidates.push(
                        h.join(".local")
                            .join("share")
                            .join("mise")
                            .join("installs")
                            .join("claude")
                            .join("latest")
                            .join("claude"),
                    );
                    candidates.push(
                        h.join(".local")
                            .join("share")
                            .join("mise")
                            .join("shims")
                            .join("claude"),
                    );
                    candidates.push(
                        h.join(".local")
                            .join("share")
                            .join("mise")
                            .join("command-wrappers")
                            .join("bin")
                            .join("claude"),
                    );
                    candidates.push(h.join(".local").join("bin").join("claude"));
                }
                HarnessKind::Codex => {
                    candidates.push(
                        h.join(".local")
                            .join("share")
                            .join("mise")
                            .join("installs")
                            .join("codex")
                            .join("latest")
                            .join("bin")
                            .join("codex"),
                    );
                    candidates.push(
                        h.join(".local")
                            .join("share")
                            .join("mise")
                            .join("installs")
                            .join("codex")
                            .join("latest")
                            .join("codex"),
                    );
                    candidates.push(
                        h.join(".local")
                            .join("share")
                            .join("mise")
                            .join("shims")
                            .join("codex"),
                    );
                    candidates.push(
                        h.join(".local")
                            .join("share")
                            .join("mise")
                            .join("command-wrappers")
                            .join("bin")
                            .join("codex"),
                    );
                    candidates.push(h.join(".local").join("bin").join("codex"));
                }
            }
        }
        candidates.push(PathBuf::from("/usr/local/bin").join(bin_name));
        candidates.push(PathBuf::from("/usr/bin").join(bin_name));

        candidates.into_iter().find(|p| is_executable_file(p))
    }

    /// Launches a detached interactive terminal resumed on `conversation_id` for `kind`, using
    /// `build_verified_flags` to produce and security-verify the adapter-specific CLI flags.
    pub(crate) fn open_in_terminal<F>(
        &self,
        kind: HarnessKind,
        harness_bin: &Path,
        conversation_id: &str,
        workdir: Option<&Path>,
        build_verified_flags: F,
    ) -> Result<(), HarnessError>
    where
        F: FnOnce(&str) -> Result<Vec<String>, HarnessError>,
    {
        let uwsm_bin = resolve_uwsm_app_bin(self.uwsm_app_bin_override.as_deref());
        let xte_bin = resolve_xdg_terminal_exec_bin(self.xdg_terminal_exec_bin_override.as_deref());
        let orca_ctl_bin = resolve_orca_ctl_bin(None);
        let terminal_env = std::env::var("TERMINAL").ok();

        let (program, args) = build_harness_terminal_launch_command(
            TerminalLaunchRequest {
                launcher: TerminalLauncherEnv {
                    uwsm_app_bin: uwsm_bin.as_deref(),
                    xdg_terminal_exec_bin: xte_bin.as_deref(),
                    terminal_env: terminal_env.as_deref(),
                },
                harness_kind: kind,
                harness_bin,
                conversation_id,
                workdir,
                orca_ctl_bin: orca_ctl_bin.as_deref(),
            },
            build_verified_flags,
        )?;

        spawn_detached_for_harness(&program, &args, workdir, Some(kind), &self.sandbox_config)
    }

    /// Launches a detached plain interactive shell terminal in `workdir` using this adapter's
    /// terminal binary overrides and `SandboxConfig`.
    pub(crate) fn open_directory_in_terminal(
        &self,
        workdir: Option<&Path>,
    ) -> Result<(), HarnessError> {
        let uwsm_bin = resolve_uwsm_app_bin(self.uwsm_app_bin_override.as_deref());
        let xte_bin = resolve_xdg_terminal_exec_bin(self.xdg_terminal_exec_bin_override.as_deref());
        let terminal_env = std::env::var("TERMINAL").ok();
        let (program, args) = build_plain_terminal_command(
            uwsm_bin.as_deref(),
            xte_bin.as_deref(),
            terminal_env.as_deref(),
            workdir,
        )?;
        spawn_detached_for_harness(&program, &args, workdir, None, &self.sandbox_config)
    }
}

/// Parameters for [`build_harness_terminal_launch_command`].
pub(crate) struct TerminalLaunchRequest<'a> {
    pub(crate) launcher: TerminalLauncherEnv<'a>,
    pub(crate) harness_kind: HarnessKind,
    pub(crate) harness_bin: &'a Path,
    pub(crate) conversation_id: &'a str,
    pub(crate) workdir: Option<&'a Path>,
    pub(crate) orca_ctl_bin: Option<&'a Path>,
}

/// Validates `conversation_id`, builds & verifies harness-specific resume flags via
/// `build_verified_flags`, and wraps the invocation inside `uwsm-app` / `xdg-terminal-exec` /
/// `$TERMINAL` (optionally via `orca-ctl exec-session --harness <kind> --`).
pub(crate) fn build_harness_terminal_launch_command<F>(
    req: TerminalLaunchRequest<'_>,
    build_verified_flags: F,
) -> Result<(PathBuf, Vec<String>), HarnessError>
where
    F: FnOnce(&str) -> Result<Vec<String>, HarnessError>,
{
    let valid_id = validate_conversation_id(req.conversation_id)?;
    let flags = build_verified_flags(valid_id)?;

    build_terminal_wrapper_command_with_ctl(
        req.launcher,
        req.harness_bin,
        &flags,
        req.workdir,
        req.orca_ctl_bin,
        Some(req.harness_kind),
    )
}

/// Uniform streaming parser interface implemented by `AgyStreamParser`, `ClaudeStreamParser`,
/// and `CodexStreamParser` so [`run_sandboxed_harness_job`] drives all three identically.
pub(crate) trait HarnessStreamParser {
    /// Parses one stdout NDJSON line and returns zero or more progress updates.
    fn feed_line_progress(&mut self, raw_line: &str) -> Vec<HarnessProgress>;

    /// Returns the currently observed or pinned conversation/session ID.
    fn conversation_id(&self) -> Option<&str>;

    /// Returns a fatal security invariant error detected in the stream (e.g. forbidden
    /// `permission_mode`), aborting the worker immediately WITHOUT committing staging to host.
    fn fatal_security_error(&self) -> Option<&str> {
        None
    }

    /// Returns `true` once a terminal result event has been observed.
    fn has_result(&self) -> bool;

    /// Returns `true` iff the terminal result event reported success.
    fn result_succeeded(&self) -> bool;

    /// Consumes any reported error message from the stream.
    fn take_error(&mut self) -> Option<String>;

    /// Consumes the parser and produces the bounded [`HarnessRunOutput`].
    fn into_output(self, duration_ms: i64) -> HarnessRunOutput;
}

/// Per-job spawn specification passed to [`run_sandboxed_harness_job`].
pub(crate) struct HarnessJobLaunch<'a> {
    pub(crate) kind: HarnessKind,
    pub(crate) bin: &'a Path,
    pub(crate) argv: &'a [String],
    pub(crate) req: &'a HarnessRunRequest,
}

fn prepare_session_staging(
    kind: HarnessKind,
    req: &HarnessRunRequest,
) -> Result<Option<SessionStaging>, HarnessError> {
    if req.worker_sandbox == WorkerSandboxMode::Off {
        return Ok(None);
    }

    let staging = match kind {
        HarnessKind::Claude => {
            let effective_cwd = if req.mode == JobMode::Execute {
                if let Some(ref wt) = req.worktree_path {
                    let canon_wd =
                        std::fs::canonicalize(&req.workdir).unwrap_or_else(|_| req.workdir.clone());
                    let canon_wt = std::fs::canonicalize(wt).unwrap_or_else(|_| wt.clone());
                    if canon_wd.starts_with(&canon_wt) {
                        req.workdir.as_path()
                    } else {
                        wt.as_path()
                    }
                } else {
                    req.workdir.as_path()
                }
            } else {
                req.workdir.as_path()
            };
            SessionStaging::prepare_for_workdir(
                HarnessKind::Claude,
                &req.job_id,
                req.resume_conversation_id.as_deref(),
                effective_cwd,
            )?
        }
        HarnessKind::Agy | HarnessKind::Codex => {
            SessionStaging::prepare(kind, &req.job_id, req.resume_conversation_id.as_deref())?
        }
    };
    Ok(Some(staging))
}

/// Executes a single sandboxed headless harness job end-to-end:
/// 1. Prepares per-job `SessionStaging` quarantine (when `worker_sandbox != Off`).
/// 2. Spawns the worker via [`spawn_sandboxed_child`] (`bwrap`, `PastaNetGuard`, cgroup scope).
/// 3. Drains stderr concurrently (bounded at `MAX_STDERR_BYTES`) and reads stdout NDJSON lines
///    strictly bounded at `MAX_HARNESS_LINE_BYTES` under total, idle, and post-result watchdogs.
/// 4. Sanitizes streamed conversation IDs via [`ObservedIdCache`] and terminates immediately
///    (without staging commit) on any `fatal_security_error`.
/// 5. Handles cancellation/timeout/stall teardown, reaps the process group, commits staged
///    session state with forged-ID verification, and returns [`HarnessRunOutput`].
pub(crate) async fn run_sandboxed_harness_job<P: HarnessStreamParser>(
    config: &HarnessRunnerConfig,
    launch: HarnessJobLaunch<'_>,
    mut parser: P,
    progress_tx: mpsc::Sender<HarnessProgress>,
    cancel: CancellationToken,
) -> Result<HarnessRunOutput, HarnessError> {
    let HarnessJobLaunch {
        kind,
        bin,
        argv,
        req,
    } = launch;
    let harness_name = kind.as_str();

    let mut session_staging = prepare_session_staging(kind, req)?;

    let sandbox_spec = SandboxSpec {
        mode: req.worker_sandbox,
        harness: kind,
        job_mode: req.mode,
        exec_workdir: req.workdir.clone(),
        worktree_path: req.worktree_path.clone(),
        worktree_git_admin_dir: req.worktree_git_admin_dir.clone(),
        bwrap_bin: None,
        pasta_bin: None,
        config: config.sandbox_config.clone(),
        session_staging_dir: session_staging
            .as_ref()
            .map(|s| s.session_dir().to_path_buf()),
        empty_history_file: session_staging
            .as_ref()
            .map(|s| s.empty_history_file().to_path_buf()),
        agy_conversations_staging_dir: if kind == HarnessKind::Agy {
            session_staging
                .as_ref()
                .and_then(|s| s.agy_conversations_dir().map(Path::to_path_buf))
        } else {
            None
        },
        agy_ephemeral_masks_dir: if kind == HarnessKind::Agy {
            session_staging
                .as_ref()
                .and_then(|s| s.agy_ephemeral_masks_dir().map(Path::to_path_buf))
        } else {
            None
        },
    };

    let started = Instant::now();
    let mut spawned = spawn_sandboxed_child(
        bin,
        argv,
        &sandbox_spec,
        Stdio::null(),
        Stdio::piped(),
        Stdio::piped(),
    )
    .await?;
    if !spawned.staging_mounted {
        session_staging = None;
    }
    let pid = spawned.child.id();

    let stdout = spawned.child.stdout.take().ok_or_else(|| {
        HarnessError::SpawnFailed(format!("failed to capture {harness_name} stdout"))
    })?;
    let stderr = spawned.child.stderr.take().ok_or_else(|| {
        HarnessError::SpawnFailed(format!("failed to capture {harness_name} stderr"))
    })?;

    // Drain stderr concurrently (bounded at MAX_STDERR_BYTES) so the child can never deadlock.
    let stderr_task = spawn_bounded_stderr_drain(stderr);

    let mut observed_id_cache = ObservedIdCache::default();
    let mut stdout_reader = BufReader::new(stdout);

    let total_timeout = if req.timeout.is_zero() {
        Duration::from_secs(900)
    } else {
        req.timeout
    };
    let idle_timeout = if config.idle_timeout.is_zero() {
        Duration::from_secs(DEFAULT_STDOUT_IDLE_TIMEOUT_SECS)
    } else {
        config.idle_timeout
    };
    let post_result_grace = if config.post_result_grace.is_zero() {
        Duration::from_millis(DEFAULT_POST_RESULT_GRACE_MS)
    } else {
        config.post_result_grace
    };

    let total_sleep = tokio::time::sleep(total_timeout);
    tokio::pin!(total_sleep);
    let idle_sleep = tokio::time::sleep(idle_timeout);
    tokio::pin!(idle_sleep);
    let mut post_result_grace_elapsed = false;

    loop {
        tokio::select! {
            biased;

            _ = cancel.cancelled() => {
                terminate_process_group(&mut spawned.child, pid, config.term_grace).await;
                stderr_task.abort();
                if let Some(ref staging) = session_staging {
                    staging.commit_or_warn(parser.conversation_id(), &req.job_id);
                }
                return Err(HarnessError::Cancelled);
            }

            _ = &mut total_sleep => {
                terminate_process_group(&mut spawned.child, pid, config.term_grace).await;
                stderr_task.abort();
                if let Some(ref staging) = session_staging {
                    staging.commit_or_warn(parser.conversation_id(), &req.job_id);
                }
                return Err(HarnessError::TimedOut {
                    secs: total_timeout.as_secs(),
                });
            }

            _ = &mut idle_sleep => {
                if parser.has_result() {
                    // A final `result` event already arrived, but a straggling child is still
                    // holding stdout open; reap cleanly without discarding the finished result.
                    post_result_grace_elapsed = true;
                    terminate_process_group(&mut spawned.child, pid, config.term_grace).await;
                    stderr_task.abort();
                    break;
                }
                terminate_process_group(&mut spawned.child, pid, config.term_grace).await;
                stderr_task.abort();
                if let Some(ref staging) = session_staging {
                    staging.commit_or_warn(parser.conversation_id(), &req.job_id);
                }
                return Err(HarnessError::Stalled {
                    secs: idle_timeout.as_secs(),
                });
            }

            line_res = read_bounded_line(&mut stdout_reader, MAX_HARNESS_LINE_BYTES) => {
                match line_res {
                    Ok(BoundedLine::Line(line)) => {
                        let had_result = parser.has_result();
                        for mut progress in parser.feed_line_progress(&line) {
                            if let Some(ref staging) = session_staging {
                                observed_id_cache.sanitize_progress(
                                    staging,
                                    &mut progress,
                                    &req.job_id,
                                );
                            }
                            let _ = progress_tx.send(progress).await;
                        }
                        if let Some(fatal) = parser.fatal_security_error().map(ToOwned::to_owned) {
                            terminate_process_group(&mut spawned.child, pid, config.term_grace).await;
                            stderr_task.abort();
                            return Err(HarnessError::ProcessFailed {
                                exit_code: None,
                                message: fatal,
                            });
                        }
                        if parser.has_result() {
                            if !had_result {
                                idle_sleep
                                    .as_mut()
                                    .reset(tokio::time::Instant::now() + post_result_grace);
                            }
                        } else {
                            idle_sleep
                                .as_mut()
                                .reset(tokio::time::Instant::now() + idle_timeout);
                        }
                    }
                    Ok(BoundedLine::Truncated { bytes_discarded }) => {
                        warn!(
                            harness = harness_name,
                            bytes = bytes_discarded,
                            limit = MAX_HARNESS_LINE_BYTES,
                            "discarded oversized harness stdout line"
                        );
                        if !parser.has_result() {
                            idle_sleep
                                .as_mut()
                                .reset(tokio::time::Instant::now() + idle_timeout);
                        }
                    }
                    Ok(BoundedLine::Eof) => break,
                    Err(e) => {
                        terminate_process_group(&mut spawned.child, pid, config.term_grace).await;
                        stderr_task.abort();
                        if let Some(ref staging) = session_staging {
                            staging.commit_or_warn(parser.conversation_id(), &req.job_id);
                        }
                        return Err(HarnessError::Io(e));
                    }
                }
            }
        }
    }

    // Wait for child exit (cancellable and bounded by remaining timeout / post-result grace).
    let (exit_status_opt, stderr_text) = if post_result_grace_elapsed {
        (None, String::new())
    } else {
        let status_opt = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                terminate_process_group(&mut spawned.child, pid, config.term_grace).await;
                stderr_task.abort();
                if let Some(ref staging) = session_staging {
                    staging.commit_or_warn(parser.conversation_id(), &req.job_id);
                }
                return Err(HarnessError::Cancelled);
            }
            _ = &mut total_sleep => {
                terminate_process_group(&mut spawned.child, pid, config.term_grace).await;
                stderr_task.abort();
                if let Some(ref staging) = session_staging {
                    staging.commit_or_warn(parser.conversation_id(), &req.job_id);
                }
                return Err(HarnessError::TimedOut {
                    secs: total_timeout.as_secs(),
                });
            }
            _ = tokio::time::sleep(post_result_grace), if parser.has_result() => {
                terminate_process_group(&mut spawned.child, pid, config.term_grace).await;
                None
            }
            status_res = spawned.child.wait() => {
                Some(status_res.map_err(HarnessError::Io)?)
            }
        };
        let stderr_text = collect_stderr_bounded(stderr_task, STDERR_DRAIN_TIMEOUT).await;
        (status_opt, stderr_text)
    };

    let keep_conv_id = if let Some(ref staging) = session_staging {
        staging.commit_and_check_output_id(parser.conversation_id(), &req.job_id)
    } else {
        true
    };

    let duration_ms = started.elapsed().as_millis() as i64;

    if let Some(err_msg) = parser.take_error() {
        return Err(HarnessError::ProcessFailed {
            exit_code: exit_status_opt.and_then(|s| s.code()),
            message: truncate_chars(&err_msg, 512),
        });
    }

    if parser.result_succeeded() {
        let mut output = parser.into_output(duration_ms);
        if !keep_conv_id {
            output.conversation_id = None;
        }
        return Ok(output);
    }

    if let Some(exit_status) = exit_status_opt {
        if !exit_status.success() {
            let detail = if !stderr_text.is_empty() {
                truncate_chars(&stderr_text, 512)
            } else {
                format!("{harness_name} exited with status {exit_status}")
            };
            return Err(HarnessError::ProcessFailed {
                exit_code: exit_status.code(),
                message: detail,
            });
        }
    }

    let mut output = parser.into_output(duration_ms);
    if !keep_conv_id {
        output.conversation_id = None;
    }
    Ok(output)
}
