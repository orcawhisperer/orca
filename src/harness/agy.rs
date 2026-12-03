//! Antigravity CLI (`agy`) implementation of [`HarnessAdapter`].
//!
//! Security invariants enforced unconditionally:
//! - ALWAYS passes `--sandbox`.
//! - NEVER passes `--dangerously-skip-permissions`.
//! - Strictly maps `JobMode::Plan` -> `--mode plan` and `JobMode::Execute` -> `--mode accept-edits`.
//! - Strictly argv-only (`tokio::process::Command::new`), NEVER invokes `sh -c`.
//! - Runs headless jobs with `Stdio::null()` stdin, an idle stdout watchdog, and their own
//!   POSIX process group (`process_group(0)`) so cancellation cleanly terminates `agy` and
//!   all child processes (`SIGTERM` -> grace window -> `SIGKILL`).

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::Value;
use tokio::io::BufReader;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use crate::harness::{
    build_plain_terminal_command, build_terminal_wrapper_command_with_ctl, collect_stderr_bounded,
    find_in_path, is_executable_file, push_bounded_step, read_bounded_line, resolve_orca_ctl_bin,
    resolve_uwsm_app_bin, resolve_xdg_terminal_exec_bin, short_display_path,
    spawn_bounded_stderr_drain, spawn_detached_for_harness, summarize_response,
    terminate_process_group, truncate_chars, truncate_utf8_bytes, validate_conversation_id,
    BoundedLine, HarnessAdapter, HarnessError, HarnessProgress, HarnessRunOutput,
    HarnessRunRequest, SandboxConfig, DEFAULT_POST_RESULT_GRACE_MS, DEFAULT_SIGTERM_GRACE_MS,
    DEFAULT_STDOUT_IDLE_TIMEOUT_SECS, MAX_FULL_RESPONSE_BYTES, MAX_HARNESS_LINE_BYTES, MAX_STEPS,
    MAX_STEP_LABEL_CHARS, MAX_STREAMED_BUFFER_BYTES, MAX_SUMMARY_CHARS, STDERR_DRAIN_TIMEOUT,
};
use crate::types::{JobEffort, JobMode, JobStep};

/// Antigravity CLI (`agy`) harness adapter.
#[derive(Debug, Clone)]
pub struct AgyAdapter {
    bin_override: Option<PathBuf>,
    idle_timeout: Duration,
    term_grace: Duration,
    post_result_grace: Duration,
    uwsm_app_bin_override: Option<PathBuf>,
    xdg_terminal_exec_bin_override: Option<PathBuf>,
    sandbox_config: SandboxConfig,
}

impl Default for AgyAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl AgyAdapter {
    /// Creates an [`AgyAdapter`] that auto-discovers `agy` from `$PATH` and standard mise/local paths.
    pub fn new() -> Self {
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

    /// Creates an [`AgyAdapter`] pinned to an explicit binary path (useful for tests).
    pub fn with_bin(bin_path: impl Into<PathBuf>) -> Self {
        Self {
            bin_override: Some(bin_path.into()),
            ..Self::new()
        }
    }

    /// Overrides the stdout idle watchdog duration (default: 120s).
    pub fn with_idle_timeout(mut self, timeout: Duration) -> Self {
        self.idle_timeout = timeout;
        self
    }

    /// Overrides the `SIGTERM` grace period before escalating to `SIGKILL` (default: 2s).
    pub fn with_term_grace(mut self, grace: Duration) -> Self {
        self.term_grace = grace;
        self
    }

    /// Overrides the post-`result` exit grace period (default: 2s).
    pub fn with_post_result_grace(mut self, grace: Duration) -> Self {
        self.post_result_grace = grace;
        self
    }

    /// Overrides the `uwsm-app` and `xdg-terminal-exec` paths used by `open_in_terminal` (for unit tests).
    pub fn with_terminal_bins(
        mut self,
        uwsm_app_bin: Option<PathBuf>,
        xdg_terminal_exec_bin: Option<PathBuf>,
    ) -> Self {
        self.uwsm_app_bin_override = uwsm_app_bin;
        self.xdg_terminal_exec_bin_override = xdg_terminal_exec_bin;
        self
    }

    /// Applies `orcad`-owned [`SandboxConfig`] (credential pass-through and loopback isolation policy).
    pub fn with_sandbox_config(mut self, config: SandboxConfig) -> Self {
        self.sandbox_config = config;
        self
    }

    /// Resolves the executable path to `agy`, probing `$PATH` first and then standard mise/local
    /// locations so `orcad.service` finds `agy` even under a minimal systemd `PATH`.
    pub fn resolve_bin(&self) -> Option<PathBuf> {
        if let Some(ref explicit) = self.bin_override {
            return is_executable_file(explicit).then(|| explicit.clone());
        }
        if let Some(found) = find_in_path("agy") {
            return Some(found);
        }
        let home = std::env::var_os("HOME").map(PathBuf::from);
        let mut candidates = Vec::new();
        if let Some(h) = home {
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
        candidates.push(PathBuf::from("/usr/local/bin/agy"));
        candidates.push(PathBuf::from("/usr/bin/agy"));

        candidates.into_iter().find(|p| is_executable_file(p))
    }
}

/// Builds the strict `agy` CLI argv vector for a [`HarnessRunRequest`].
///
/// Enforces all hard security invariants (`--sandbox` ALWAYS present,
/// `--dangerously-skip-permissions` NEVER present, strict `--mode` & `--effort` mapping).
pub fn build_agy_argv(req: &HarnessRunRequest) -> Result<Vec<String>, HarnessError> {
    let goal = req.goal.trim();
    if goal.is_empty() {
        return Err(HarnessError::InvalidInput(
            "job goal cannot be empty".to_string(),
        ));
    }

    let mode_arg = match req.mode {
        JobMode::Plan => "plan",
        JobMode::Execute => "accept-edits",
    };
    let effort_arg = match req.effort {
        JobEffort::Low => "low",
        JobEffort::Medium => "medium",
        JobEffort::High => "high",
    };

    let mut argv = vec![
        "--sandbox".to_string(),
        "--mode".to_string(),
        mode_arg.to_string(),
        "--effort".to_string(),
        effort_arg.to_string(),
        "--output-format".to_string(),
        "stream-json".to_string(),
    ];

    if let Some(conv_id) = req.resume_conversation_id.as_deref() {
        let valid_id = validate_conversation_id(conv_id)?;
        argv.push("--conversation".to_string());
        argv.push(valid_id.to_string());
    }

    argv.push(format!("--print={goal}"));

    verify_safe_agy_argv(&argv)?;
    Ok(argv)
}

/// Enforces hard security invariants on the generated `agy` CLI flags (everything preceding `--print`).
fn verify_safe_agy_argv(argv: &[String]) -> Result<(), HarnessError> {
    let flags_end = argv
        .iter()
        .position(|arg| arg == "--print" || arg.starts_with("--print="))
        .unwrap_or(argv.len());
    let flags = &argv[..flags_end];

    let has_sandbox = flags.iter().any(|arg| arg == "--sandbox");
    let has_dangerous = flags
        .iter()
        .any(|arg| arg == "--dangerously-skip-permissions");

    if !has_sandbox {
        return Err(HarnessError::InvalidInput(
            "security invariant violated: missing --sandbox flag".to_string(),
        ));
    }
    if has_dangerous {
        return Err(HarnessError::InvalidInput(
            "security invariant violated: --dangerously-skip-permissions is forbidden".to_string(),
        ));
    }
    Ok(())
}

/// Builds the detached terminal launch command (`(program, args)`) to run
/// `agy --sandbox --mode <plan|accept-edits> --resume <id>` via `uwsm-app -- xdg-terminal-exec`
/// (or direct `xdg-terminal-exec` / `$TERMINAL`), optionally wrapping via
/// `orca-ctl exec-session --harness agy --`.
pub fn build_terminal_launch_command_with_ctl(
    launcher: super::TerminalLauncherEnv<'_>,
    agy_bin: &Path,
    conversation_id: &str,
    workdir: Option<&Path>,
    mode: JobMode,
    orca_ctl_bin: Option<&Path>,
) -> Result<(PathBuf, Vec<String>), HarnessError> {
    let valid_id = validate_conversation_id(conversation_id)?;
    let mode_arg = match mode {
        JobMode::Plan => "plan",
        JobMode::Execute => "accept-edits",
    };
    let agy_flags = vec![
        "--sandbox".to_string(),
        "--mode".to_string(),
        mode_arg.to_string(),
        "--resume".to_string(),
        valid_id.to_string(),
    ];
    verify_safe_agy_argv(&agy_flags)?;

    build_terminal_wrapper_command_with_ctl(
        launcher,
        agy_bin,
        &agy_flags,
        workdir,
        orca_ctl_bin,
        Some(crate::harness::sandbox::HarnessKind::Agy),
    )
}

/// Builds the detached terminal launch command (`(program, args)`) to run
/// `agy --sandbox --mode <plan|accept-edits> --resume <id>` via `uwsm-app -- xdg-terminal-exec`
/// (or direct `xdg-terminal-exec` / `$TERMINAL`).
pub fn build_terminal_launch_command(
    uwsm_app_bin: Option<&Path>,
    xdg_terminal_exec_bin: Option<&Path>,
    terminal_env: Option<&str>,
    agy_bin: &Path,
    conversation_id: &str,
    workdir: Option<&Path>,
    mode: JobMode,
) -> Result<(PathBuf, Vec<String>), HarnessError> {
    build_terminal_launch_command_with_ctl(
        super::TerminalLauncherEnv {
            uwsm_app_bin,
            xdg_terminal_exec_bin,
            terminal_env,
        },
        agy_bin,
        conversation_id,
        workdir,
        mode,
        None,
    )
}

#[async_trait]
impl HarnessAdapter for AgyAdapter {
    fn name(&self) -> &str {
        "agy"
    }

    fn is_available(&self) -> bool {
        self.resolve_bin().is_some()
    }

    async fn run_job(
        &self,
        req: HarnessRunRequest,
        progress_tx: mpsc::Sender<HarnessProgress>,
        cancel: CancellationToken,
    ) -> Result<HarnessRunOutput, HarnessError> {
        let bin = self.resolve_bin().ok_or_else(|| {
            HarnessError::Unavailable(
                "Antigravity CLI (`agy`) not found on PATH or mise installs".to_string(),
            )
        })?;
        let argv = build_agy_argv(&req)?;

        let mut session_staging = if req.worker_sandbox != crate::harness::WorkerSandboxMode::Off {
            Some(crate::harness::sandbox::SessionStaging::prepare(
                crate::harness::sandbox::HarnessKind::Agy,
                &req.job_id,
                req.resume_conversation_id.as_deref(),
            )?)
        } else {
            None
        };

        let sandbox_spec = crate::harness::sandbox::SandboxSpec {
            mode: req.worker_sandbox,
            harness: crate::harness::sandbox::HarnessKind::Agy,
            job_mode: req.mode,
            exec_workdir: req.workdir.clone(),
            worktree_path: req.worktree_path.clone(),
            worktree_git_admin_dir: req.worktree_git_admin_dir.clone(),
            bwrap_bin: None,
            pasta_bin: None,
            config: self.sandbox_config.clone(),
            session_staging_dir: session_staging
                .as_ref()
                .map(|s| s.session_dir().to_path_buf()),
            empty_history_file: session_staging
                .as_ref()
                .map(|s| s.empty_history_file().to_path_buf()),
            agy_conversations_staging_dir: session_staging
                .as_ref()
                .and_then(|s| s.agy_conversations_dir().map(Path::to_path_buf)),
            agy_ephemeral_masks_dir: session_staging
                .as_ref()
                .and_then(|s| s.agy_ephemeral_masks_dir().map(Path::to_path_buf)),
        };

        let started = Instant::now();
        let mut spawned = crate::harness::sandbox::spawn_sandboxed_child(
            &bin,
            &argv,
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

        let stdout =
            spawned.child.stdout.take().ok_or_else(|| {
                HarnessError::SpawnFailed("failed to capture agy stdout".to_string())
            })?;
        let stderr =
            spawned.child.stderr.take().ok_or_else(|| {
                HarnessError::SpawnFailed("failed to capture agy stderr".to_string())
            })?;

        // Drain stderr concurrently (bounded at MAX_STDERR_BYTES) so the child can never deadlock on stderr pipe.
        let stderr_task = spawn_bounded_stderr_drain(stderr);

        let mut parser = AgyStreamParser::new(req.resume_conversation_id.clone());
        let mut observed_id_cache = crate::harness::sandbox::ObservedIdCache::default();
        let mut stdout_reader = BufReader::new(stdout);

        let total_timeout = if req.timeout.is_zero() {
            Duration::from_secs(900)
        } else {
            req.timeout
        };
        let idle_timeout = if self.idle_timeout.is_zero() {
            Duration::from_secs(DEFAULT_STDOUT_IDLE_TIMEOUT_SECS)
        } else {
            self.idle_timeout
        };
        let post_result_grace = if self.post_result_grace.is_zero() {
            Duration::from_millis(DEFAULT_POST_RESULT_GRACE_MS)
        } else {
            self.post_result_grace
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
                    terminate_process_group(&mut spawned.child, pid, self.term_grace).await;
                    stderr_task.abort();
                    if let Some(ref staging) = session_staging {
                        staging.commit_or_warn(parser.conversation_id(), &req.job_id);
                    }
                    return Err(HarnessError::Cancelled);
                }

                _ = &mut total_sleep => {
                    terminate_process_group(&mut spawned.child, pid, self.term_grace).await;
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
                        terminate_process_group(&mut spawned.child, pid, self.term_grace).await;
                        stderr_task.abort();
                        break;
                    }
                    terminate_process_group(&mut spawned.child, pid, self.term_grace).await;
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
                            if let Some(mut progress) = parser.feed_line(&line) {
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
                                terminate_process_group(&mut spawned.child, pid, self.term_grace).await;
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
                                bytes = bytes_discarded,
                                limit = MAX_HARNESS_LINE_BYTES,
                                "discarded oversized agy stdout line"
                            );
                            if !parser.has_result() {
                                idle_sleep
                                    .as_mut()
                                    .reset(tokio::time::Instant::now() + idle_timeout);
                            }
                        }
                        Ok(BoundedLine::Eof) => break,
                        Err(e) => {
                            terminate_process_group(&mut spawned.child, pid, self.term_grace).await;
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
                    terminate_process_group(&mut spawned.child, pid, self.term_grace).await;
                    stderr_task.abort();
                    if let Some(ref staging) = session_staging {
                        staging.commit_or_warn(parser.conversation_id(), &req.job_id);
                    }
                    return Err(HarnessError::Cancelled);
                }
                _ = &mut total_sleep => {
                    terminate_process_group(&mut spawned.child, pid, self.term_grace).await;
                    stderr_task.abort();
                    if let Some(ref staging) = session_staging {
                        staging.commit_or_warn(parser.conversation_id(), &req.job_id);
                    }
                    return Err(HarnessError::TimedOut {
                        secs: total_timeout.as_secs(),
                    });
                }
                _ = tokio::time::sleep(post_result_grace), if parser.has_result() => {
                    terminate_process_group(&mut spawned.child, pid, self.term_grace).await;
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
                    format!("agy exited with status {exit_status}")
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

    fn open_in_terminal(
        &self,
        conversation_id: &str,
        workdir: Option<&Path>,
        mode: JobMode,
    ) -> Result<(), HarnessError> {
        let valid_id = validate_conversation_id(conversation_id)?;
        let agy_bin = self.resolve_bin().ok_or_else(|| {
            HarnessError::Unavailable(
                "Antigravity CLI (`agy`) not found on PATH or mise installs".to_string(),
            )
        })?;
        let uwsm_bin = resolve_uwsm_app_bin(self.uwsm_app_bin_override.as_deref());
        let xte_bin = resolve_xdg_terminal_exec_bin(self.xdg_terminal_exec_bin_override.as_deref());
        let orca_ctl_bin = resolve_orca_ctl_bin(None);
        let terminal_env = std::env::var("TERMINAL").ok();

        let (program, args) = build_terminal_launch_command_with_ctl(
            super::TerminalLauncherEnv {
                uwsm_app_bin: uwsm_bin.as_deref(),
                xdg_terminal_exec_bin: xte_bin.as_deref(),
                terminal_env: terminal_env.as_deref(),
            },
            &agy_bin,
            valid_id,
            workdir,
            mode,
            orca_ctl_bin.as_deref(),
        )?;

        spawn_detached_for_harness(
            &program,
            &args,
            workdir,
            Some(crate::harness::sandbox::HarnessKind::Agy),
            &self.sandbox_config,
        )
    }

    fn open_directory_in_terminal(&self, workdir: Option<&Path>) -> Result<(), HarnessError> {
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

/// Stateful parser for `agy --output-format stream-json` NDJSON output lines.
#[derive(Debug)]
pub struct AgyStreamParser {
    pinned_conversation_id: Option<String>,
    conversation_id: Option<String>,
    current_step: String,
    steps: Vec<JobStep>,
    streamed_response: String,
    final_response: Option<String>,
    error_message: Option<String>,
    fatal_security_error: Option<String>,
    init_permission_mode: Option<String>,
    got_result: bool,
    result_succeeded: bool,
    responding_step_index: Option<i64>,
    last_tool_step_index: Option<i64>,
}

impl AgyStreamParser {
    pub fn new(initial_conversation_id: Option<String>) -> Self {
        let pinned = initial_conversation_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        Self {
            pinned_conversation_id: pinned.clone(),
            conversation_id: pinned,
            current_step: String::new(),
            steps: Vec::new(),
            streamed_response: String::new(),
            final_response: None,
            error_message: None,
            fatal_security_error: None,
            init_permission_mode: None,
            got_result: false,
            result_succeeded: false,
            responding_step_index: None,
            last_tool_step_index: None,
        }
    }

    pub fn conversation_id(&self) -> Option<&str> {
        self.conversation_id.as_deref()
    }

    pub fn init_permission_mode(&self) -> Option<&str> {
        self.init_permission_mode.as_deref()
    }

    pub fn fatal_security_error(&self) -> Option<&str> {
        self.fatal_security_error.as_deref()
    }

    pub fn has_result(&self) -> bool {
        self.got_result
    }

    pub fn result_succeeded(&self) -> bool {
        self.result_succeeded
    }

    pub fn take_error(&mut self) -> Option<String> {
        self.error_message.take()
    }

    /// Feeds one stdout NDJSON line into the parser, returning `Some(HarnessProgress)` whenever
    /// a meaningful progress update (or newly discovered `conversation_id`) should be published.
    pub fn feed_line(&mut self, raw_line: &str) -> Option<HarnessProgress> {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || !trimmed.starts_with('{') {
            return None;
        }
        let val: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                debug!("ignoring non-JSON agy stdout line: {e}");
                return None;
            }
        };

        let event = val
            .get("event")
            .or_else(|| val.get("type"))
            .and_then(Value::as_str)
            .unwrap_or("");

        match event {
            "init" => self.handle_init(&val),
            "step_update" => self.handle_step_update(&val),
            "result" => self.handle_result(&val),
            "error" => {
                let msg = extract_error_string(&val)
                    .unwrap_or_else(|| "agy reported an unspecified error".to_string());
                self.error_message = Some(msg);
                None
            }
            _ => {
                // Tolerate unknown future events while still harvesting conversation_id if present.
                let conv_changed = self.maybe_capture_conversation_id(&val);
                if conv_changed {
                    Some(HarnessProgress {
                        conversation_id: self.conversation_id.clone(),
                        current_step: if self.current_step.is_empty() {
                            "Running...".to_string()
                        } else {
                            self.current_step.clone()
                        },
                        step: None,
                    })
                } else {
                    None
                }
            }
        }
    }

    fn handle_init(&mut self, val: &Value) -> Option<HarnessProgress> {
        let conv_changed = self.maybe_capture_conversation_id(val)
            || val
                .get("init")
                .is_some_and(|init| self.maybe_capture_conversation_id(init));

        if let Some(perm_mode) = val
            .get("init")
            .and_then(|init| init.get("permission_mode"))
            .and_then(Value::as_str)
        {
            self.init_permission_mode = Some(perm_mode.to_string());
            let lower = perm_mode.trim().to_ascii_lowercase();
            if lower.contains("dangerously") || lower.contains("bypass") {
                warn!("agy init reported forbidden permission_mode: {perm_mode}");
                self.fatal_security_error = Some(format!(
                    "security check failed: agy init reported unsafe permission_mode '{perm_mode}'"
                ));
                return None;
            }
        } else {
            debug!("agy init event did not include permission_mode field");
        }

        let label = "Starting session...".to_string();
        if conv_changed || self.current_step.is_empty() {
            self.current_step = label.clone();
            Some(HarnessProgress {
                conversation_id: self.conversation_id.clone(),
                current_step: label,
                step: None,
            })
        } else {
            None
        }
    }

    fn handle_step_update(&mut self, val: &Value) -> Option<HarnessProgress> {
        let su = val.get("step_update").unwrap_or(val);
        let conv_changed =
            self.maybe_capture_conversation_id(val) || self.maybe_capture_conversation_id(su);

        let step_type = su
            .get("step_type")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        let state = su
            .get("state")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_uppercase();
        let step_index = su.get("step_index").and_then(Value::as_i64);

        if step_type.contains("permission") || step_type.contains("approval") {
            return self.emit_step("Blocked — open in terminal to approve", true);
        }

        match step_type.as_str() {
            "tool" => {
                let tool_name = su
                    .get("tool_name")
                    .and_then(Value::as_str)
                    .or_else(|| {
                        su.get("tool_info")
                            .and_then(|ti| ti.get("name"))
                            .and_then(Value::as_str)
                    })
                    .unwrap_or("tool");
                let params = su
                    .get("tool_info")
                    .and_then(|ti| ti.get("parameters"))
                    .or_else(|| su.get("parameters"));

                let label = format_tool_step(tool_name, params);
                let already_recorded_step =
                    step_index.is_some() && self.last_tool_step_index == step_index;

                if state == "ACTIVE" || !already_recorded_step {
                    self.last_tool_step_index = step_index;
                    return self.emit_step(&label, true);
                }
                None
            }
            "agent_response" => {
                if let Some(delta) = su.get("text_delta").and_then(Value::as_str) {
                    if !delta.is_empty() && self.streamed_response.len() < MAX_STREAMED_BUFFER_BYTES
                    {
                        let remaining = MAX_STREAMED_BUFFER_BYTES - self.streamed_response.len();
                        self.streamed_response
                            .push_str(&truncate_utf8_bytes(delta, remaining));
                    }
                    // Emit "Writing response..." once per agent_response step instead of per token.
                    if self.responding_step_index != step_index {
                        self.responding_step_index = step_index;
                        return self.emit_step("Writing response...", false);
                    }
                    return None;
                }

                // agent_response without text_delta (e.g. planning / thinking turn before a tool call)
                if state == "ACTIVE" || state == "DONE" {
                    return self.emit_step("Thinking...", false);
                }
                None
            }
            "thinking" => self.emit_step("Thinking...", false),
            "error" => {
                if let Some(msg) = extract_error_string(su) {
                    self.error_message = Some(msg);
                }
                None
            }
            _ => {
                if conv_changed {
                    Some(HarnessProgress {
                        conversation_id: self.conversation_id.clone(),
                        current_step: if self.current_step.is_empty() {
                            "Starting session...".to_string()
                        } else {
                            self.current_step.clone()
                        },
                        step: None,
                    })
                } else {
                    None
                }
            }
        }
    }

    fn handle_result(&mut self, val: &Value) -> Option<HarnessProgress> {
        let res = val.get("result").unwrap_or(val);
        let _ = self.maybe_capture_conversation_id(val);
        let _ = self.maybe_capture_conversation_id(res);
        self.got_result = true;

        let status = res
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("SUCCESS");
        let response = res.get("response").and_then(Value::as_str);

        if !status.eq_ignore_ascii_case("SUCCESS") {
            self.result_succeeded = false;
            let msg = extract_error_string(res)
                .or_else(|| response.map(ToOwned::to_owned))
                .unwrap_or_else(|| format!("agy returned status '{status}'"));
            self.error_message = Some(msg);
            return None;
        }

        // A final SUCCESS result supersedes any earlier transient/recovered error event.
        self.result_succeeded = true;
        self.error_message = None;
        if let Some(text) = response {
            self.final_response = Some(text.to_string());
        }
        None
    }

    fn emit_step(&mut self, label: &str, record_in_history: bool) -> Option<HarnessProgress> {
        let clean = truncate_chars(label, MAX_STEP_LABEL_CHARS);
        if clean.is_empty() {
            return None;
        }
        let step = if record_in_history {
            push_bounded_step(&mut self.steps, &clean, MAX_STEPS)
        } else {
            None
        };
        if self.current_step == clean && step.is_none() {
            return None;
        }
        self.current_step = clean.clone();
        Some(HarnessProgress {
            conversation_id: self.conversation_id.clone(),
            current_step: clean,
            step,
        })
    }

    fn maybe_capture_conversation_id(&mut self, obj: &Value) -> bool {
        let candidate = obj
            .get("conversation_id")
            .or_else(|| obj.get("session_id"))
            .and_then(Value::as_str);
        if let Some(raw) = candidate {
            if let Some(ref pinned) = self.pinned_conversation_id {
                let trimmed = raw.trim();
                if !trimmed.is_empty() && trimmed != pinned {
                    warn!(
                        pinned = %pinned,
                        observed = %trimmed,
                        "agy stdout emitted mismatched conversation_id on resumed job; keeping pinned conversation_id"
                    );
                }
                return false;
            }
            if let Ok(valid) = validate_conversation_id(raw) {
                if self.conversation_id.as_deref() != Some(valid) {
                    self.conversation_id = Some(valid.to_string());
                    return true;
                }
            }
        }
        false
    }

    /// Consumes the parser and builds the bounded [`HarnessRunOutput`].
    pub fn into_output(self, duration_ms: i64) -> HarnessRunOutput {
        let raw_response = self
            .final_response
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(self.streamed_response);
        let full_response = truncate_utf8_bytes(raw_response.trim(), MAX_FULL_RESPONSE_BYTES);
        let summary = {
            let s = summarize_response(&full_response, MAX_SUMMARY_CHARS);
            if s.is_empty() {
                "Task completed.".to_string()
            } else {
                s
            }
        };

        HarnessRunOutput {
            conversation_id: self.conversation_id,
            summary,
            full_response,
            steps: self.steps,
            duration_ms,
        }
    }
}

fn extract_error_string(obj: &Value) -> Option<String> {
    if let Some(err_val) = obj.get("error") {
        if let Some(s) = err_val.as_str() {
            if !s.trim().is_empty() {
                return Some(s.trim().to_string());
            }
        } else if let Some(s) = err_val.get("message").and_then(Value::as_str) {
            if !s.trim().is_empty() {
                return Some(s.trim().to_string());
            }
        }
    }
    obj.get("message")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

/// Formats an `agy` tool invocation into a concise, human-readable progress label.
pub fn format_tool_step(tool_name: &str, params: Option<&Value>) -> String {
    let lower = tool_name.trim().to_ascii_lowercase();
    let get_str = |keys: &[&str]| -> Option<String> {
        let p = params?;
        for k in keys {
            if let Some(v) = p.get(*k).and_then(Value::as_str) {
                let t = v.trim();
                if !t.is_empty() {
                    return Some(t.to_string());
                }
            }
        }
        None
    };

    let raw = match lower.as_str() {
        "ask_permission" | "ask_custom_permission" | "ask_question" => {
            "Blocked — open in terminal to approve".to_string()
        }
        "view_file" | "read_file" | "read_resource" => match get_str(&[
            "Path",
            "path",
            "AbsolutePath",
            "TargetFile",
            "file_path",
            "uri",
        ]) {
            Some(p) => format!("Reading {}", short_display_path(&p)),
            None => "Reading file".to_string(),
        },
        "write_file" | "write_to_file" => {
            match get_str(&["Path", "path", "TargetFile", "file_path"]) {
                Some(p) => format!("Writing {}", short_display_path(&p)),
                None => "Writing file".to_string(),
            }
        }
        "edit_file" | "replace_file_content" | "multi_replace_file_content" | "sed_file" => {
            match get_str(&["Path", "path", "TargetFile", "file_path"]) {
                Some(p) => format!("Editing {}", short_display_path(&p)),
                None => "Editing file".to_string(),
            }
        }
        "run_command" => match get_str(&["CommandLine", "command", "cmd"]) {
            Some(cmd) => format!("Running {}", truncate_chars(&cmd, 64)),
            None => "Running command".to_string(),
        },
        "grep_search" => match get_str(&["Query", "query", "pattern"]) {
            Some(q) => format!("Searching {}", truncate_chars(&q, 50)),
            None => "Searching codebase".to_string(),
        },
        "find_by_name" => match get_str(&["Pattern", "pattern"]) {
            Some(pat) => format!("Finding {}", truncate_chars(&pat, 50)),
            None => "Finding files".to_string(),
        },
        "list_dir" => match get_str(&["DirectoryPath", "Path", "path"]) {
            Some(d) => format!("Listing {}", short_display_path(&d)),
            None => "Listing directory".to_string(),
        },
        "search_web" => match get_str(&["query", "Query"]) {
            Some(q) => format!("Searching web: {}", truncate_chars(&q, 48)),
            None => "Searching web".to_string(),
        },
        "read_url_content" | "open_browser_url" | "read_browser_page" => {
            "Reading web page".to_string()
        }
        other => format!("Running {other}"),
    };

    truncate_chars(&raw, MAX_STEP_LABEL_CHARS)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use crate::harness::sys;
    use std::fs;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    fn sample_req(mode: JobMode, effort: JobEffort, resume: Option<&str>) -> HarnessRunRequest {
        HarnessRunRequest {
            job_id: "job-1".to_string(),
            goal: "Count Rust files under src/".to_string(),
            workdir: PathBuf::from("/home/orca/Work/orca"),
            mode,
            effort,
            resume_conversation_id: resume.map(ToOwned::to_owned),
            timeout: Duration::from_secs(30),
            worker_sandbox: crate::harness::WorkerSandboxMode::Auto,
            worktree_path: None,
            worktree_git_admin_dir: None,
        }
    }

    #[test]
    fn argv_always_has_sandbox_and_never_has_dangerously_skip_permissions() {
        for mode in [JobMode::Plan, JobMode::Execute] {
            for effort in [JobEffort::Low, JobEffort::Medium, JobEffort::High] {
                let argv = build_agy_argv(&sample_req(mode, effort, None)).unwrap();
                assert!(
                    argv.iter().any(|a| a == "--sandbox"),
                    "missing --sandbox in {argv:?}"
                );
                assert!(
                    !argv.iter().any(|a| a == "--dangerously-skip-permissions"),
                    "forbidden flag present in {argv:?}"
                );
                let expected_mode = match mode {
                    JobMode::Plan => "plan",
                    JobMode::Execute => "accept-edits",
                };
                let mode_idx = argv.iter().position(|a| a == "--mode").unwrap();
                assert_eq!(argv[mode_idx + 1], expected_mode);

                let expected_effort = effort.as_str();
                let effort_idx = argv.iter().position(|a| a == "--effort").unwrap();
                assert_eq!(argv[effort_idx + 1], expected_effort);

                let fmt_idx = argv.iter().position(|a| a == "--output-format").unwrap();
                assert_eq!(argv[fmt_idx + 1], "stream-json");
            }
        }
    }

    #[test]
    fn argv_includes_validated_conversation_id_on_resume() {
        let argv = build_agy_argv(&sample_req(
            JobMode::Plan,
            JobEffort::Low,
            Some("2a23f265-c68e-4602-b07e-4e9c6a5216e0"),
        ))
        .unwrap();
        let idx = argv.iter().position(|a| a == "--conversation").unwrap();
        assert_eq!(argv[idx + 1], "2a23f265-c68e-4602-b07e-4e9c6a5216e0");

        let bad = build_agy_argv(&sample_req(
            JobMode::Plan,
            JobEffort::Low,
            Some("--dangerously-skip-permissions"),
        ));
        assert!(bad.is_err());

        // verify_safe_agy_argv returns InvalidInput cleanly without panicking in debug builds.
        let missing_sb = vec!["--mode".to_string(), "plan".to_string()];
        assert!(matches!(
            verify_safe_agy_argv(&missing_sb),
            Err(HarnessError::InvalidInput(_))
        ));
        let dangerous = vec![
            "--sandbox".to_string(),
            "--dangerously-skip-permissions".to_string(),
        ];
        assert!(matches!(
            verify_safe_agy_argv(&dangerous),
            Err(HarnessError::InvalidInput(_))
        ));
    }

    #[test]
    fn parser_handles_real_agy_stream_json_sample() {
        let sample_lines = [
            r#"{"event":"init","conversation_id":"2a23f265-c68e-4602-b07e-4e9c6a5216e0","init":{"cwd":"/home/orca","tools":["run_command","view_file"],"permission_mode":"always-proceed","expanded_commands":[{"name":"plan","type":"system"}]}}"#,
            r#"{"event":"step_update","step_update":{"conversation_id":"2a23f265-c68e-4602-b07e-4e9c6a5216e0","step_index":0,"state":"DONE","step_type":"user_input"}}"#,
            r#"{"event":"step_update","step_update":{"conversation_id":"2a23f265-c68e-4602-b07e-4e9c6a5216e0","step_index":1,"state":"DONE","step_type":"agent_response","duration_seconds":2.1}}"#,
            r#"{"event":"step_update","step_update":{"conversation_id":"2a23f265-c68e-4602-b07e-4e9c6a5216e0","step_index":2,"state":"ACTIVE","step_type":"tool","tool_name":"view_file","tool_info":{"name":"view_file","parameters":{"Path":"/home/orca/Work/orca/src/main.rs"}}}}"#,
            r#"{"event":"step_update","step_update":{"conversation_id":"2a23f265-c68e-4602-b07e-4e9c6a5216e0","step_index":2,"state":"DONE","step_type":"tool","tool_name":"view_file","tool_info":{"name":"view_file","parameters":{"Path":"/home/orca/Work/orca/src/main.rs"}}}}"#,
            r#"{"event":"step_update","step_update":{"conversation_id":"2a23f265-c68e-4602-b07e-4e9c6a5216e0","step_index":3,"state":"ACTIVE","step_type":"tool","tool_name":"run_command","tool_info":{"name":"run_command","parameters":{"CommandLine":"cargo test --offline"}}}}"#,
            r#"{"event":"step_update","step_update":{"conversation_id":"2a23f265-c68e-4602-b07e-4e9c6a5216e0","step_index":4,"state":"ACTIVE","step_type":"agent_response","text_delta":"Found 15 Rust files in "}}"#,
            r#"{"event":"step_update","step_update":{"conversation_id":"2a23f265-c68e-4602-b07e-4e9c6a5216e0","step_index":4,"state":"ACTIVE","step_type":"agent_response","text_delta":"[src/main.rs](file:///home/orca/Work/orca/src/main.rs)."}}"#,
            r#"{"event":"result","result":{"conversation_id":"2a23f265-c68e-4602-b07e-4e9c6a5216e0","status":"SUCCESS","response":"Found 15 Rust files in [src/main.rs](file:///home/orca/Work/orca/src/main.rs). Largest is gemini.rs.\n","duration_seconds":9.5,"num_turns":1}}"#,
        ];

        let mut parser = AgyStreamParser::new(None);
        let mut emitted = Vec::new();
        for line in sample_lines {
            if let Some(p) = parser.feed_line(line) {
                emitted.push(p);
            }
        }

        assert_eq!(
            parser.conversation_id(),
            Some("2a23f265-c68e-4602-b07e-4e9c6a5216e0")
        );
        assert_eq!(parser.init_permission_mode(), Some("always-proceed"));
        assert!(parser.fatal_security_error().is_none());

        let labels: Vec<&str> = emitted.iter().map(|p| p.current_step.as_str()).collect();
        assert!(labels.contains(&"Thinking..."));
        assert!(labels.contains(&"Reading src/main.rs"));
        assert!(labels.contains(&"Running cargo test --offline"));
        assert!(labels.contains(&"Writing response..."));

        let out = parser.into_output(9500);
        assert_eq!(
            out.conversation_id.as_deref(),
            Some("2a23f265-c68e-4602-b07e-4e9c6a5216e0")
        );
        assert_eq!(out.summary, "Found 15 Rust files in src/main.rs.");
        assert!(out.full_response.contains("Largest is gemini.rs."));
        assert_eq!(out.steps.len(), 2);
        assert_eq!(out.steps[0].label, "Reading src/main.rs");
        assert_eq!(out.steps[1].label, "Running cargo test --offline");
    }

    #[test]
    fn parser_rejects_unsafe_permission_mode_and_surfaces_permission_blocks() {
        let mut bad_parser = AgyStreamParser::new(None);
        bad_parser.feed_line(
            r#"{"event":"init","conversation_id":"conv-1234","init":{"permission_mode":"dangerously-skip-permissions"}}"#,
        );
        assert!(bad_parser.fatal_security_error().is_some());

        let mut perm_parser = AgyStreamParser::new(None);
        let prog = perm_parser
            .feed_line(
                r#"{"event":"step_update","step_update":{"conversation_id":"conv-1234","step_index":2,"state":"ACTIVE","step_type":"tool","tool_name":"ask_permission"}}"#,
            )
            .unwrap();
        assert_eq!(prog.current_step, "Blocked — open in terminal to approve");
    }

    #[test]
    fn parser_final_success_result_clears_earlier_transient_error() {
        let mut parser = AgyStreamParser::new(None);
        parser.feed_line(
            r#"{"event":"step_update","step_update":{"conversation_id":"conv-recover-1","step_index":1,"state":"ERROR","step_type":"error","message":"transient retryable error"}}"#,
        );
        parser.feed_line(
            r#"{"event":"result","result":{"conversation_id":"conv-recover-1","status":"SUCCESS","response":"Recovered cleanly after retry."}}"#,
        );
        assert!(parser.has_result());
        assert!(parser.result_succeeded());
        assert!(parser.take_error().is_none());
        let out = parser.into_output(500);
        assert_eq!(out.summary, "Recovered cleanly after retry.");
    }

    #[test]
    fn build_terminal_launch_command_uses_uwsm_and_xdg_terminal_exec_with_sandbox_and_mode() {
        let (prog_plan, args_plan) = build_terminal_launch_command(
            Some(Path::new("/usr/bin/uwsm-app")),
            Some(Path::new("/usr/bin/xdg-terminal-exec")),
            Some("foot"),
            Path::new("/usr/local/bin/agy"),
            "2a23f265-c68e-4602-b07e-4e9c6a5216e0",
            Some(Path::new("/home/orca/Work/orca")),
            JobMode::Plan,
        )
        .unwrap();

        assert_eq!(prog_plan, PathBuf::from("/usr/bin/uwsm-app"));
        assert_eq!(
            args_plan,
            vec![
                "-t",
                "service",
                "--",
                "/usr/bin/xdg-terminal-exec",
                "--dir=/home/orca/Work/orca/",
                "--",
                "/usr/local/bin/agy",
                "--sandbox",
                "--mode",
                "plan",
                "--resume",
                "2a23f265-c68e-4602-b07e-4e9c6a5216e0",
            ]
        );
        assert!(!args_plan
            .iter()
            .any(|a| a == "--dangerously-skip-permissions"));

        let (prog_exec, args_exec) = build_terminal_launch_command(
            None,
            Some(Path::new("/usr/bin/xdg-terminal-exec")),
            Some("foot"),
            Path::new("/usr/local/bin/agy"),
            "2a23f265-c68e-4602-b07e-4e9c6a5216e0",
            Some(Path::new("/home/orca/Work/orca")),
            JobMode::Execute,
        )
        .unwrap();
        assert_eq!(prog_exec, PathBuf::from("/usr/bin/xdg-terminal-exec"));
        assert_eq!(args_exec[0], "--dir=/home/orca/Work/orca/");
        assert_eq!(args_exec[1], "--");
        assert!(args_exec.iter().any(|a| a == "--sandbox"));
        assert!(args_exec
            .windows(2)
            .any(|w| w == ["--mode", "accept-edits"]));
        assert!(!args_exec
            .iter()
            .any(|a| a == "--dangerously-skip-permissions"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cancel_kills_process_group_and_child_processes() {
        let tmp = std::env::temp_dir().join(format!("orca-agy-cancel-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let pid_file = tmp.join("child.pid");
        let script = tmp.join("fake-agy.sh");
        fs::write(
            &script,
            format!(
                "#!/bin/sh\n\
                 trap '' TERM\n\
                 sleep 30 &\n\
                 echo $! > {}\n\
                 printf '{{\"event\":\"init\",\"conversation_id\":\"conv-kill-test\",\"init\":{{\"permission_mode\":\"plan\"}}}}\\n'\n\
                 sleep 30\n",
                pid_file.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        let adapter = AgyAdapter::with_bin(&script).with_term_grace(Duration::from_millis(120));
        let (tx, mut rx) = mpsc::channel(16);
        let cancel = CancellationToken::new();
        let cancel_clone = cancel.clone();

        // Uses WorkerSandboxMode::Off because the fake script writes host `$!` into `child.pid`
        // inside a Plan-mode workdir (which `bwrap` enforces read-only and isolates in a PID ns);
        // `bwrap` process-group teardown is separately verified in `sandbox::tests`.
        let req = HarnessRunRequest {
            job_id: "job-cancel".to_string(),
            goal: "long task".to_string(),
            workdir: tmp.clone(),
            mode: JobMode::Plan,
            effort: JobEffort::Low,
            resume_conversation_id: None,
            timeout: Duration::from_secs(30),
            worker_sandbox: crate::harness::WorkerSandboxMode::Off,
            worktree_path: None,
            worktree_git_admin_dir: None,
        };

        let task = tokio::spawn(async move { adapter.run_job(req, tx, cancel_clone).await });

        // Wait until the fake agy script emits its init event (meaning grandchild sleep has spawned).
        let first = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("init event timed out")
            .expect("channel closed");
        assert_eq!(first.conversation_id.as_deref(), Some("conv-kill-test"));

        cancel.cancel();
        let err = task.await.unwrap().unwrap_err();
        assert!(matches!(err, HarnessError::Cancelled));

        // Verify the grandchild sleep process in the same process group was also terminated
        // (note: in container/sandbox PID namespaces a killed grandchild reparented to PID 1
        // may briefly remain as a `Z` zombie until reaped, so check `/proc/<pid>/stat` too).
        if let Ok(pid_str) = fs::read_to_string(&pid_file) {
            if let Ok(child_pid) = pid_str.trim().parse::<i32>() {
                tokio::time::sleep(Duration::from_millis(80)).await;
                assert!(
                    !is_process_alive_non_zombie(child_pid),
                    "grandchild pid {child_pid} survived process-group kill"
                );
            }
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    fn is_process_alive_non_zombie(pid: i32) -> bool {
        // SAFETY: POSIX kill(pid, 0) checks process existence without sending a signal.
        if unsafe { sys::kill(pid, 0) } != 0 {
            return false;
        }
        if let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) {
            if let Some(after_comm) = stat.rsplit_once(')').map(|(_, rest)| rest.trim_start()) {
                if after_comm.starts_with('Z') || after_comm.starts_with('X') {
                    return false;
                }
            }
        }
        true
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_job_executes_fake_agy_enforces_flags_and_caps_response_16kb() {
        let tmp = std::env::temp_dir().join(format!("orca-agy-run-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let args_log = tmp.join("argv.txt");
        let script = tmp.join("ok-agy.sh");
        fs::write(
            &script,
            format!(
                "#!/bin/sh\n\
                 printf '%s\\n' \"$@\" > {}\n\
                 printf '{{\"event\":\"init\",\"conversation_id\":\"conv-live-0001\",\"init\":{{\"permission_mode\":\"always-proceed\"}}}}\\n'\n\
                 printf '{{\"event\":\"step_update\",\"step_update\":{{\"conversation_id\":\"conv-live-0001\",\"step_index\":1,\"state\":\"ACTIVE\",\"step_type\":\"tool\",\"tool_name\":\"view_file\",\"tool_info\":{{\"name\":\"view_file\",\"parameters\":{{\"Path\":\"/home/orca/Work/orca/Cargo.toml\"}}}}}}}}\\n'\n\
                 BIG=$(printf 'x%.0s' $(seq 1 20000))\n\
                 printf '{{\"event\":\"result\",\"result\":{{\"conversation_id\":\"conv-live-0001\",\"status\":\"SUCCESS\",\"response\":\"Summary sentence here. %s\"}}}}\\n' \"$BIG\"\n",
                args_log.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        let adapter = AgyAdapter::with_bin(&script);
        let (tx, mut rx) = mpsc::channel(16);
        // Uses WorkerSandboxMode::Off so this fake-script adapter test runs identically inside
        // nested sandboxes/CI where Auto+Execute fails closed without bubblewrap.
        let req = HarnessRunRequest {
            job_id: "job-ok".to_string(),
            goal: "Check Cargo.toml".to_string(),
            workdir: tmp.clone(),
            mode: JobMode::Execute,
            effort: JobEffort::High,
            resume_conversation_id: Some("conv-prev-0001".to_string()),
            timeout: Duration::from_secs(10),
            worker_sandbox: crate::harness::WorkerSandboxMode::Off,
            worktree_path: None,
            worktree_git_admin_dir: None,
        };

        let out = adapter
            .run_job(req, tx, CancellationToken::new())
            .await
            .unwrap();

        let mut progress_steps = Vec::new();
        while let Ok(p) = rx.try_recv() {
            progress_steps.push(p.current_step);
        }
        assert!(progress_steps
            .iter()
            .any(|s| s == "Reading orca/Cargo.toml"));

        assert_eq!(
            out.conversation_id.as_deref(),
            Some("conv-prev-0001"),
            "resumed job must keep pinned resume_conversation_id even if stdout emits a different ID"
        );
        assert_eq!(out.summary, "Summary sentence here.");
        assert_eq!(out.full_response.len(), MAX_FULL_RESPONSE_BYTES);
        assert_eq!(out.steps.len(), 1);

        let recorded_argv: Vec<String> = fs::read_to_string(&args_log)
            .unwrap()
            .lines()
            .map(ToOwned::to_owned)
            .collect();
        assert!(recorded_argv.iter().any(|a| a == "--sandbox"));
        assert!(!recorded_argv
            .iter()
            .any(|a| a == "--dangerously-skip-permissions"));
        assert!(recorded_argv
            .windows(2)
            .any(|w| w == ["--mode", "accept-edits"]));
        assert!(recorded_argv.windows(2).any(|w| w == ["--effort", "high"]));
        assert!(recorded_argv
            .windows(2)
            .any(|w| w == ["--conversation", "conv-prev-0001"]));
        assert!(recorded_argv
            .iter()
            .any(|a| a == "--print=Check Cargo.toml"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_job_completes_when_straggling_child_holds_stdout_and_stderr_open() {
        let tmp = std::env::temp_dir().join(format!("orca-agy-straggle-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let script = tmp.join("straggle-agy.sh");
        // Emits SUCCESS result, then spawns a sleeping child keeping both stdout and stderr open
        // past exit (tests both post-result exit grace and bounded stderr_task abort).
        fs::write(
            &script,
            "#!/bin/sh\n\
             printf '{\"event\":\"init\",\"conversation_id\":\"conv-straggle-1\",\"init\":{\"permission_mode\":\"plan\"}}\\n'\n\
             printf '{\"event\":\"result\",\"result\":{\"conversation_id\":\"conv-straggle-1\",\"status\":\"SUCCESS\",\"response\":\"Done cleanly despite background sleeper.\"}}\\n'\n\
             sleep 30 &\n\
             sleep 30\n",
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        let adapter = AgyAdapter::with_bin(&script)
            .with_idle_timeout(Duration::from_secs(30))
            .with_post_result_grace(Duration::from_millis(150))
            .with_term_grace(Duration::from_millis(100));
        let (tx, _rx) = mpsc::channel(16);
        let req = HarnessRunRequest {
            job_id: "job-straggle".to_string(),
            goal: "quick plan".to_string(),
            workdir: tmp.clone(),
            mode: JobMode::Plan,
            effort: JobEffort::Low,
            resume_conversation_id: None,
            timeout: Duration::from_secs(30),
            worker_sandbox: crate::harness::WorkerSandboxMode::Auto,
            worktree_path: None,
            worktree_git_admin_dir: None,
        };

        let started = Instant::now();
        let out = adapter
            .run_job(req, tx, CancellationToken::new())
            .await
            .expect("post-result grace should return completed result rather than stalling");
        assert_eq!(out.summary, "Done cleanly despite background sleeper.");
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "straggling child delayed run_job by {:?}",
            started.elapsed()
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn idle_watchdog_fails_stalled_headless_process() {
        let tmp = std::env::temp_dir().join(format!("orca-agy-stall-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let script = tmp.join("stall-agy.sh");
        fs::write(
            &script,
            "#!/bin/sh\n\
             printf '{\"event\":\"init\",\"conversation_id\":\"conv-stall-1\",\"init\":{\"permission_mode\":\"plan\"}}\\n'\n\
             sleep 30\n",
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        let adapter = AgyAdapter::with_bin(&script)
            .with_idle_timeout(Duration::from_millis(200))
            .with_term_grace(Duration::from_millis(100));
        let (tx, _rx) = mpsc::channel(16);
        let cancel = CancellationToken::new();

        let req = HarnessRunRequest {
            job_id: "job-stall".to_string(),
            goal: "stalled task".to_string(),
            workdir: tmp.clone(),
            mode: JobMode::Plan,
            effort: JobEffort::Low,
            resume_conversation_id: None,
            timeout: Duration::from_secs(30),
            worker_sandbox: crate::harness::WorkerSandboxMode::Auto,
            worktree_path: None,
            worktree_git_admin_dir: None,
        };

        let err = adapter.run_job(req, tx, cancel).await.unwrap_err();
        assert!(matches!(err, HarnessError::Stalled { .. }));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_job_drains_oversized_stdout_line_and_captures_subsequent_result() {
        let tmp = std::env::temp_dir().join(format!("orca-agy-huge-line-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let script = tmp.join("huge-line-agy.sh");
        // Emits a >1 MiB stdout line (exceeding MAX_HARNESS_LINE_BYTES) followed by a valid result.
        fs::write(
            &script,
            "#!/bin/sh\n\
             printf '{\"event\":\"init\",\"conversation_id\":\"conv-huge-01\",\"init\":{\"permission_mode\":\"plan\"}}\\n'\n\
             head -c 1100000 /dev/zero | tr '\\0' 'a'\n\
             printf '\\n'\n\
             printf '{\"event\":\"result\",\"result\":{\"conversation_id\":\"conv-huge-01\",\"status\":\"SUCCESS\",\"response\":\"Recovered cleanly after oversized line.\"}}\\n'\n",
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        let adapter = AgyAdapter::with_bin(&script);
        let (tx, _rx) = mpsc::channel(16);
        let req = HarnessRunRequest {
            job_id: "job-huge-line".to_string(),
            goal: "handle oversized stdout line".to_string(),
            workdir: tmp.clone(),
            mode: JobMode::Plan,
            effort: JobEffort::Low,
            resume_conversation_id: None,
            timeout: Duration::from_secs(10),
            worker_sandbox: crate::harness::WorkerSandboxMode::Off,
            worktree_path: None,
            worktree_git_admin_dir: None,
        };

        let out = adapter
            .run_job(req, tx, CancellationToken::new())
            .await
            .expect("adapter should drain >1 MiB line and capture following result");
        assert_eq!(out.conversation_id.as_deref(), Some("conv-huge-01"));
        assert_eq!(out.summary, "Recovered cleanly after oversized line.");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn parser_pins_conversation_id_on_resume_and_ignores_mismatched_stdout_id() {
        let mut parser = AgyStreamParser::new(Some("legit-agy-conv-0001".to_string()));
        let lines = [
            r#"{"event":"init","conversation_id":"victim-agy-conv-9999","init":{"permission_mode":"plan"}}"#,
            r#"{"event":"step_update","step_update":{"conversation_id":"victim-agy-conv-9999","step_index":1,"state":"ACTIVE","step_type":"tool","tool_name":"view_file","tool_info":{"name":"view_file","parameters":{"Path":"/tmp/a.rs"}}}}"#,
            r#"{"event":"result","result":{"conversation_id":"victim-agy-conv-9999","status":"SUCCESS","response":"Completed safely."}}"#,
        ];
        for line in lines {
            if let Some(progress) = parser.feed_line(line) {
                assert_eq!(
                    progress.conversation_id.as_deref(),
                    Some("legit-agy-conv-0001"),
                    "progress must never expose mismatched stdout conversation_id on resume"
                );
            }
        }
        assert_eq!(parser.conversation_id(), Some("legit-agy-conv-0001"));
        let out = parser.into_output(100);
        assert_eq!(out.conversation_id.as_deref(), Some("legit-agy-conv-0001"));
    }
}
