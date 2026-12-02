//! Claude Code CLI (`claude`) implementation of [`HarnessAdapter`].
//!
//! Security invariants enforced unconditionally:
//! - NEVER passes `--dangerously-skip-permissions`, `--allow-dangerously-skip-permissions`,
//!   or `--permission-mode bypassPermissions` (or any mode other than `plan` / `acceptEdits`).
//! - Strictly maps `JobMode::Plan` -> `--permission-mode plan --restricted` and
//!   `JobMode::Execute` -> `--permission-mode acceptEdits`.
//! - Always passes `--setting-sources= --strict-mcp-config` so neither host user settings hooks
//!   nor untrusted repo `.claude/settings.json` hooks/permissions and `.mcp.json` servers are
//!   auto-loaded (while keeping Claude subscription OAuth auth working).
//! - Passes `--permission-prompts none` in headless `-p` mode so unapproved prompts fail closed
//!   instead of stalling on `Stdio::null()`.
//! - Verifies `init.permissionMode` strictly matches the requested [`JobMode`] (aborting the
//!   child process group immediately on any escalation or mismatch).
//! - Separates options from positional prompt with `--` so user prompts can never inject flags.
//! - Runs headless jobs with `Stdio::null()` stdin, `process_group(0)`, `500ms` bounded
//!   `stderr_task`, `120s` idle stdout watchdog, and `2s` post-result exit grace.

use std::collections::HashSet;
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
    find_in_path, format_generic_tool_step, is_executable_file, push_bounded_step,
    read_bounded_line, resolve_orca_ctl_bin, resolve_uwsm_app_bin, resolve_xdg_terminal_exec_bin,
    spawn_bounded_stderr_drain, spawn_detached_for_harness, summarize_response,
    terminate_process_group, truncate_chars, truncate_utf8_bytes, validate_conversation_id,
    BoundedLine, HarnessAdapter, HarnessError, HarnessProgress, HarnessRunOutput,
    HarnessRunRequest, SandboxConfig, DEFAULT_POST_RESULT_GRACE_MS, DEFAULT_SIGTERM_GRACE_MS,
    DEFAULT_STDOUT_IDLE_TIMEOUT_SECS, MAX_FULL_RESPONSE_BYTES, MAX_HARNESS_LINE_BYTES, MAX_STEPS,
    MAX_STEP_LABEL_CHARS, MAX_STREAMED_BUFFER_BYTES, MAX_SUMMARY_CHARS, STDERR_DRAIN_TIMEOUT,
};
use crate::types::{JobEffort, JobMode, JobStep};

/// Claude Code CLI (`claude`) harness adapter.
#[derive(Debug, Clone)]
pub struct ClaudeAdapter {
    bin_override: Option<PathBuf>,
    idle_timeout: Duration,
    term_grace: Duration,
    post_result_grace: Duration,
    uwsm_app_bin_override: Option<PathBuf>,
    xdg_terminal_exec_bin_override: Option<PathBuf>,
    sandbox_config: SandboxConfig,
}

impl Default for ClaudeAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl ClaudeAdapter {
    /// Creates a [`ClaudeAdapter`] that discovers `claude` from `$PATH` and standard mise paths.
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

    /// Creates a [`ClaudeAdapter`] pinned to an explicit binary path (useful for tests).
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

    /// Applies `orcad`-owned [`SandboxConfig`] (credential scrubbing and loopback isolation policy).
    pub fn with_sandbox_config(mut self, config: SandboxConfig) -> Self {
        self.sandbox_config = config;
        self
    }

    /// Resolves the executable path to `claude`, probing `$PATH` first and then standard
    /// mise/local locations so `orcad.service` finds `claude` under a minimal systemd `PATH`.
    pub fn resolve_bin(&self) -> Option<PathBuf> {
        if let Some(ref explicit) = self.bin_override {
            return is_executable_file(explicit).then(|| explicit.clone());
        }
        if let Some(found) = find_in_path("claude") {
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
        candidates.push(PathBuf::from("/usr/local/bin/claude"));
        candidates.push(PathBuf::from("/usr/bin/claude"));

        candidates.into_iter().find(|p| is_executable_file(p))
    }
}

/// Builds the strict headless `claude` CLI argv vector for a [`HarnessRunRequest`].
///
/// Enforces all hard security invariants:
/// - `--permission-mode plan --restricted` (Plan) or `--permission-mode acceptEdits` (Execute)
/// - `--permission-prompts none`
/// - `--setting-sources= --strict-mcp-config` (blocks host user/project/local settings hooks
///   and `.mcp.json` servers while keeping subscription OAuth auth working)
/// - NEVER `--dangerously-skip-permissions` or `bypassPermissions`
/// - `--` option terminator before the user prompt
pub fn build_claude_argv(req: &HarnessRunRequest) -> Result<Vec<String>, HarnessError> {
    let goal = req.goal.trim();
    if goal.is_empty() {
        return Err(HarnessError::InvalidInput(
            "job goal cannot be empty".to_string(),
        ));
    }

    let perm_mode = match req.mode {
        JobMode::Plan => "plan",
        JobMode::Execute => "acceptEdits",
    };
    let effort_arg = match req.effort {
        JobEffort::Low => "low",
        JobEffort::Medium => "medium",
        JobEffort::High => "high",
    };

    let mut argv = vec![
        "-p".to_string(),
        "--output-format".to_string(),
        "stream-json".to_string(),
        "--verbose".to_string(),
        "--permission-mode".to_string(),
        perm_mode.to_string(),
        "--permission-prompts".to_string(),
        "none".to_string(),
        "--setting-sources=".to_string(),
        "--strict-mcp-config".to_string(),
    ];

    if req.mode == JobMode::Plan {
        argv.push("--restricted".to_string());
    }

    argv.push("--effort".to_string());
    argv.push(effort_arg.to_string());

    if let Some(conv_id) = req.resume_conversation_id.as_deref() {
        let valid_id = validate_conversation_id(conv_id)?;
        argv.push("--resume".to_string());
        argv.push(valid_id.to_string());
    }

    argv.push("--".to_string());
    argv.push(goal.to_string());

    verify_safe_claude_argv(&argv)?;
    Ok(argv)
}

/// Hard security invariant verifier for `claude` CLI flags (everything preceding `--`).
///
/// Enforces:
/// - Rejects `--dangerously-skip-permissions` and `--allow-dangerously-skip-permissions`
/// - Rejects `--permission-mode` with any value other than `"plan"` or `"acceptEdits"`
/// - Requires exactly one `--permission-mode` flag
/// - Requires `--setting-sources=` (empty source list — never `"user"`, `"project"`, or `"local"`)
///   and `--strict-mcp-config`
/// - Requires `--restricted` whenever `--permission-mode plan` is set
pub fn verify_safe_claude_argv(argv: &[String]) -> Result<(), HarnessError> {
    let flags_end = argv.iter().position(|a| a == "--").unwrap_or(argv.len());
    let flags = &argv[..flags_end];

    let mut perm_mode_val: Option<&str> = None;
    let mut perm_mode_count = 0usize;
    let mut setting_sources_empty_count = 0usize;
    let mut has_strict_mcp = false;
    let mut has_restricted = false;

    let mut i = 0;
    while i < flags.len() {
        let arg = flags[i].as_str();
        let lower = arg.to_ascii_lowercase();

        if lower == "--dangerously-skip-permissions"
            || lower.starts_with("--dangerously-skip-permissions=")
            || lower == "--allow-dangerously-skip-permissions"
            || lower.starts_with("--allow-dangerously-skip-permissions=")
            || lower.contains("bypasspermissions")
        {
            return Err(HarnessError::InvalidInput(format!(
                "security invariant violated: forbidden claude flag '{arg}'"
            )));
        }

        if arg == "--permission-mode" {
            let Some(val) = flags.get(i + 1).map(String::as_str) else {
                return Err(HarnessError::InvalidInput(
                    "security invariant violated: --permission-mode missing value".to_string(),
                ));
            };
            if val != "plan" && val != "acceptEdits" {
                return Err(HarnessError::InvalidInput(format!(
                    "security invariant violated: disallowed claude --permission-mode '{val}'"
                )));
            }
            perm_mode_val = Some(val);
            perm_mode_count += 1;
            i += 2;
            continue;
        }

        if let Some(val) = arg.strip_prefix("--permission-mode=") {
            if val != "plan" && val != "acceptEdits" {
                return Err(HarnessError::InvalidInput(format!(
                    "security invariant violated: disallowed claude --permission-mode '{val}'"
                )));
            }
            perm_mode_val = Some(val);
            perm_mode_count += 1;
            i += 1;
            continue;
        }

        if arg == "--setting-sources" {
            let Some(val) = flags.get(i + 1).map(String::as_str) else {
                return Err(HarnessError::InvalidInput(
                    "security invariant violated: --setting-sources missing value".to_string(),
                ));
            };
            if !val.is_empty() {
                return Err(HarnessError::InvalidInput(format!(
                    "security invariant violated: --setting-sources must be empty, got '{val}'"
                )));
            }
            setting_sources_empty_count += 1;
            i += 2;
            continue;
        }

        if let Some(val) = arg.strip_prefix("--setting-sources=") {
            if !val.is_empty() {
                return Err(HarnessError::InvalidInput(format!(
                    "security invariant violated: --setting-sources must be empty, got '{val}'"
                )));
            }
            setting_sources_empty_count += 1;
            i += 1;
            continue;
        }

        if arg == "--strict-mcp-config" {
            has_strict_mcp = true;
        } else if arg == "--restricted" {
            has_restricted = true;
        }

        i += 1;
    }

    if perm_mode_count != 1 {
        return Err(HarnessError::InvalidInput(format!(
            "security invariant violated: expected exactly one --permission-mode flag, found {perm_mode_count}"
        )));
    }

    if setting_sources_empty_count != 1 {
        return Err(HarnessError::InvalidInput(
            "security invariant violated: missing --setting-sources=".to_string(),
        ));
    }

    if !has_strict_mcp {
        return Err(HarnessError::InvalidInput(
            "security invariant violated: missing --strict-mcp-config".to_string(),
        ));
    }

    if perm_mode_val == Some("plan") && !has_restricted {
        return Err(HarnessError::InvalidInput(
            "security invariant violated: claude plan mode requires --restricted".to_string(),
        ));
    }

    Ok(())
}

/// Builds the detached terminal launch command (`(program, args)`) to run
/// `claude --permission-mode <plan|acceptEdits> --setting-sources= --strict-mcp-config [--restricted] --resume <id>`,
/// optionally wrapping via `orca-ctl exec-session --harness claude --`.
#[allow(clippy::too_many_arguments)]
pub fn build_claude_terminal_launch_command_with_ctl(
    uwsm_app_bin: Option<&Path>,
    xdg_terminal_exec_bin: Option<&Path>,
    terminal_env: Option<&str>,
    claude_bin: &Path,
    conversation_id: &str,
    workdir: Option<&Path>,
    mode: JobMode,
    orca_ctl_bin: Option<&Path>,
) -> Result<(PathBuf, Vec<String>), HarnessError> {
    let valid_id = validate_conversation_id(conversation_id)?;
    let perm_mode = match mode {
        JobMode::Plan => "plan",
        JobMode::Execute => "acceptEdits",
    };
    let mut claude_flags = vec![
        "--permission-mode".to_string(),
        perm_mode.to_string(),
        "--setting-sources=".to_string(),
        "--strict-mcp-config".to_string(),
    ];
    if mode == JobMode::Plan {
        claude_flags.push("--restricted".to_string());
    }
    claude_flags.push("--resume".to_string());
    claude_flags.push(valid_id.to_string());

    verify_safe_claude_argv(&claude_flags)?;

    build_terminal_wrapper_command_with_ctl(
        uwsm_app_bin,
        xdg_terminal_exec_bin,
        terminal_env,
        claude_bin,
        &claude_flags,
        workdir,
        orca_ctl_bin,
        Some(crate::harness::sandbox::HarnessKind::Claude),
    )
}

/// Builds the detached terminal launch command (`(program, args)`) to run
/// `claude --permission-mode <plan|acceptEdits> --setting-sources= --strict-mcp-config [--restricted] --resume <id>`.
pub fn build_claude_terminal_launch_command(
    uwsm_app_bin: Option<&Path>,
    xdg_terminal_exec_bin: Option<&Path>,
    terminal_env: Option<&str>,
    claude_bin: &Path,
    conversation_id: &str,
    workdir: Option<&Path>,
    mode: JobMode,
) -> Result<(PathBuf, Vec<String>), HarnessError> {
    build_claude_terminal_launch_command_with_ctl(
        uwsm_app_bin,
        xdg_terminal_exec_bin,
        terminal_env,
        claude_bin,
        conversation_id,
        workdir,
        mode,
        None,
    )
}

#[async_trait]
impl HarnessAdapter for ClaudeAdapter {
    fn name(&self) -> &str {
        "claude"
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
                "Claude Code CLI (`claude`) not found on PATH or mise installs".to_string(),
            )
        })?;
        let argv = build_claude_argv(&req)?;

        let effective_cwd = if req.mode == JobMode::Execute {
            if let Some(ref wt) = req.worktree_path {
                let canon_wd = std::fs::canonicalize(&req.workdir)
                    .unwrap_or_else(|_| req.workdir.clone());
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
        let mut session_staging = if req.worker_sandbox != crate::harness::WorkerSandboxMode::Off {
            Some(crate::harness::sandbox::SessionStaging::prepare_for_workdir(
                crate::harness::sandbox::HarnessKind::Claude,
                &req.job_id,
                req.resume_conversation_id.as_deref(),
                effective_cwd,
            )?)
        } else {
            None
        };

        let sandbox_spec = crate::harness::sandbox::SandboxSpec {
            mode: req.worker_sandbox,
            harness: crate::harness::sandbox::HarnessKind::Claude,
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
            agy_conversations_staging_dir: None,
            agy_ephemeral_masks_dir: None,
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

        let stdout = spawned.child.stdout.take().ok_or_else(|| {
            HarnessError::SpawnFailed("failed to capture claude stdout".to_string())
        })?;
        let stderr = spawned.child.stderr.take().ok_or_else(|| {
            HarnessError::SpawnFailed("failed to capture claude stderr".to_string())
        })?;

        let stderr_task = spawn_bounded_stderr_drain(stderr);

        let mut parser = ClaudeStreamParser::new(req.resume_conversation_id.clone(), req.mode);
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
                            for mut progress in parser.feed_line(&line) {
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
                                "discarded oversized claude stdout line"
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
                    format!("claude exited with status {exit_status}")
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
        let claude_bin = self.resolve_bin().ok_or_else(|| {
            HarnessError::Unavailable(
                "Claude Code CLI (`claude`) not found on PATH or mise installs".to_string(),
            )
        })?;
        let uwsm_bin = resolve_uwsm_app_bin(self.uwsm_app_bin_override.as_deref());
        let xte_bin = resolve_xdg_terminal_exec_bin(self.xdg_terminal_exec_bin_override.as_deref());
        let orca_ctl_bin = resolve_orca_ctl_bin(None);
        let terminal_env = std::env::var("TERMINAL").ok();

        let (program, args) = build_claude_terminal_launch_command_with_ctl(
            uwsm_bin.as_deref(),
            xte_bin.as_deref(),
            terminal_env.as_deref(),
            &claude_bin,
            valid_id,
            workdir,
            mode,
            orca_ctl_bin.as_deref(),
        )?;

        spawn_detached_for_harness(
            &program,
            &args,
            workdir,
            Some(crate::harness::sandbox::HarnessKind::Claude),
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

/// Stateful NDJSON parser for `claude -p --output-format stream-json --verbose`.
#[derive(Debug)]
pub struct ClaudeStreamParser {
    expected_mode: JobMode,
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
    seen_tool_ids: HashSet<String>,
}

impl ClaudeStreamParser {
    pub fn new(initial_conversation_id: Option<String>, expected_mode: JobMode) -> Self {
        let pinned = initial_conversation_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        Self {
            expected_mode,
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
            seen_tool_ids: HashSet::new(),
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

    /// Feeds one NDJSON line from `claude --output-format stream-json --verbose` and returns
    /// zero or more [`HarnessProgress`] updates.
    pub fn feed_line(&mut self, raw_line: &str) -> Vec<HarnessProgress> {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || !trimmed.starts_with('{') {
            return Vec::new();
        }
        let val: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                debug!("ignoring non-JSON claude stdout line: {e}");
                return Vec::new();
            }
        };

        let conv_changed = self.maybe_capture_session_id(&val);
        let event_type = val.get("type").and_then(Value::as_str).unwrap_or("");

        match event_type {
            "system" => self.handle_system(&val, conv_changed),
            "assistant" => self.handle_assistant(&val),
            "stream_event" => self.handle_stream_event(&val),
            "result" => {
                self.handle_result(&val);
                Vec::new()
            }
            "error" => {
                let msg = extract_claude_error(&val)
                    .unwrap_or_else(|| "claude reported an unspecified error".to_string());
                self.error_message = Some(msg);
                Vec::new()
            }
            _ => {
                if conv_changed {
                    vec![HarnessProgress {
                        conversation_id: self.conversation_id.clone(),
                        current_step: if self.current_step.is_empty() {
                            "Running...".to_string()
                        } else {
                            self.current_step.clone()
                        },
                        step: None,
                    }]
                } else {
                    Vec::new()
                }
            }
        }
    }

    fn handle_system(&mut self, val: &Value, conv_changed: bool) -> Vec<HarnessProgress> {
        let subtype = val.get("subtype").and_then(Value::as_str).unwrap_or("");
        if subtype == "init"
            || val.get("permissionMode").is_some()
            || val.get("permission_mode").is_some()
        {
            if let Some(perm_mode) = val
                .get("permissionMode")
                .or_else(|| val.get("permission_mode"))
                .and_then(Value::as_str)
            {
                self.init_permission_mode = Some(perm_mode.to_string());
                if !is_allowed_init_permission_mode(self.expected_mode, perm_mode) {
                    warn!(
                        expected = %self.expected_mode,
                        actual = perm_mode,
                        "claude init reported disallowed/mismatched permissionMode"
                    );
                    self.fatal_security_error = Some(format!(
                        "security check failed: claude init reported permissionMode '{perm_mode}' (disallowed for {} mode)",
                        self.expected_mode
                    ));
                    return Vec::new();
                }
            }

            let label = "Starting session...".to_string();
            if conv_changed || self.current_step.is_empty() {
                self.current_step = label.clone();
                return vec![HarnessProgress {
                    conversation_id: self.conversation_id.clone(),
                    current_step: label,
                    step: None,
                }];
            }
        }
        Vec::new()
    }

    fn handle_assistant(&mut self, val: &Value) -> Vec<HarnessProgress> {
        let mut updates = Vec::new();
        let Some(content) = val
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(Value::as_array)
        else {
            return updates;
        };

        for block in content {
            let block_type = block.get("type").and_then(Value::as_str).unwrap_or("");
            match block_type {
                "thinking" => {
                    if let Some(p) = self.emit_step("Thinking...", false) {
                        updates.push(p);
                    }
                }
                "tool_use" => {
                    if let Some(id) = block.get("id").and_then(Value::as_str) {
                        if !self.seen_tool_ids.insert(id.to_string()) {
                            continue;
                        }
                    }
                    let name = block
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("tool");
                    let input = block.get("input");
                    let label = format_generic_tool_step(name, input);
                    if let Some(p) = self.emit_step(&label, true) {
                        updates.push(p);
                    }
                }
                "text" => {
                    if let Some(text) = block.get("text").and_then(Value::as_str) {
                        if !text.trim().is_empty() {
                            self.append_streamed_text(text);
                            if let Some(p) = self.emit_step("Writing response...", false) {
                                updates.push(p);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        updates
    }

    fn handle_stream_event(&mut self, val: &Value) -> Vec<HarnessProgress> {
        let Some(event) = val.get("event") else {
            return Vec::new();
        };
        if event.get("type").and_then(Value::as_str) == Some("content_block_delta") {
            if let Some(delta) = event.get("delta") {
                if delta.get("type").and_then(Value::as_str) == Some("text_delta") {
                    if let Some(text) = delta.get("text").and_then(Value::as_str) {
                        self.append_streamed_text(text);
                        if let Some(p) = self.emit_step("Writing response...", false) {
                            return vec![p];
                        }
                    }
                }
            }
        }
        Vec::new()
    }

    fn handle_result(&mut self, val: &Value) {
        self.got_result = true;
        let is_error = val
            .get("is_error")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let subtype = val
            .get("subtype")
            .and_then(Value::as_str)
            .unwrap_or("success");
        let result_text = val.get("result").and_then(Value::as_str);

        if is_error || subtype.to_ascii_lowercase().starts_with("error") {
            self.result_succeeded = false;
            let msg = extract_claude_error(val)
                .or_else(|| {
                    result_text
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned)
                })
                .unwrap_or_else(|| format!("claude returned error result ({subtype})"));
            self.error_message = Some(msg);
            return;
        }

        self.result_succeeded = true;
        self.error_message = None;
        if let Some(text) = result_text {
            if !text.trim().is_empty() {
                self.final_response = Some(text.to_string());
            }
        }
    }

    fn append_streamed_text(&mut self, chunk: &str) {
        if chunk.is_empty() || self.streamed_response.len() >= MAX_STREAMED_BUFFER_BYTES {
            return;
        }
        if !self.streamed_response.is_empty()
            && !self.streamed_response.ends_with('\n')
            && !chunk.starts_with('\n')
        {
            self.streamed_response.push('\n');
        }
        let remaining = MAX_STREAMED_BUFFER_BYTES.saturating_sub(self.streamed_response.len());
        self.streamed_response
            .push_str(&truncate_utf8_bytes(chunk, remaining));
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

    fn maybe_capture_session_id(&mut self, obj: &Value) -> bool {
        let candidate = obj
            .get("session_id")
            .or_else(|| obj.get("conversation_id"))
            .and_then(Value::as_str);
        if let Some(raw) = candidate {
            if let Some(ref pinned) = self.pinned_conversation_id {
                let trimmed = raw.trim();
                if !trimmed.is_empty() && trimmed != pinned {
                    warn!(
                        pinned = %pinned,
                        observed = %trimmed,
                        "claude stdout emitted mismatched session_id on resumed job; keeping pinned conversation_id"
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

/// Strictly validates that Claude's `system/init` `permissionMode` matches the requested [`JobMode`].
///
/// - `JobMode::Plan`: ONLY `"plan"` is permitted (blocks `"acceptEdits"`, `"auto"`, `"dontAsk"`,
///   `"bypassPermissions"`, `"manual"`, etc.).
/// - `JobMode::Execute`: ONLY `"acceptEdits"` (or stricter `"plan"`) is permitted (blocks `"auto"`,
///   `"dontAsk"`, `"bypassPermissions"`, `"dangerously"`, etc.).
fn is_allowed_init_permission_mode(expected: JobMode, actual: &str) -> bool {
    let trimmed = actual.trim();
    match expected {
        JobMode::Plan => trimmed.eq_ignore_ascii_case("plan"),
        JobMode::Execute => {
            trimmed.eq_ignore_ascii_case("acceptedits") || trimmed.eq_ignore_ascii_case("plan")
        }
    }
}

fn extract_claude_error(obj: &Value) -> Option<String> {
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
    if let Some(errors) = obj.get("errors").and_then(Value::as_array) {
        for item in errors {
            if let Some(s) = item.as_str() {
                if !s.trim().is_empty() {
                    return Some(s.trim().to_string());
                }
            }
        }
    }
    obj.get("message")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    fn sample_req(mode: JobMode, effort: JobEffort, resume: Option<&str>) -> HarnessRunRequest {
        HarnessRunRequest {
            job_id: "job-claude-1".to_string(),
            goal: "Inspect Cargo.toml dependencies".to_string(),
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
    fn argv_enforces_safe_and_isolated_flags_for_all_modes_and_efforts() {
        for mode in [JobMode::Plan, JobMode::Execute] {
            for effort in [JobEffort::Low, JobEffort::Medium, JobEffort::High] {
                let argv = build_claude_argv(&sample_req(mode, effort, None)).unwrap();
                assert!(argv.iter().any(|a| a == "-p"));
                assert!(argv
                    .windows(2)
                    .any(|w| w == ["--output-format", "stream-json"]));
                assert!(argv.iter().any(|a| a == "--verbose"));
                assert!(argv
                    .windows(2)
                    .any(|w| w == ["--permission-prompts", "none"]));
                assert!(argv.iter().any(|a| a == "--setting-sources="));
                assert!(!argv
                    .windows(2)
                    .any(|w| w == ["--setting-sources", "user"]));
                assert!(argv.iter().any(|a| a == "--strict-mcp-config"));

                let expected_perm = match mode {
                    JobMode::Plan => "plan",
                    JobMode::Execute => "acceptEdits",
                };
                assert!(argv
                    .windows(2)
                    .any(|w| w == ["--permission-mode", expected_perm]));
                if mode == JobMode::Plan {
                    assert!(argv.iter().any(|a| a == "--restricted"));
                } else {
                    assert!(!argv.iter().any(|a| a == "--restricted"));
                }
                assert!(argv
                    .windows(2)
                    .any(|w| w == ["--effort", effort.as_str()]));
                assert!(!argv
                    .iter()
                    .any(|a| a.contains("dangerously-skip-permissions")
                        || a.contains("bypassPermissions")));

                let sep_idx = argv.iter().position(|a| a == "--").unwrap();
                assert_eq!(argv[sep_idx + 1], "Inspect Cargo.toml dependencies");
            }
        }
    }

    #[test]
    fn verify_safe_claude_argv_blocks_forbidden_flags_and_missing_isolation() {
        let forbidden_cases: Vec<Vec<&str>> = vec![
            vec![
                "-p",
                "--dangerously-skip-permissions",
                "--permission-mode",
                "plan",
                "--setting-sources=",
                "--strict-mcp-config",
                "--restricted",
            ],
            vec![
                "-p",
                "--allow-dangerously-skip-permissions",
                "--permission-mode",
                "plan",
                "--setting-sources=",
                "--strict-mcp-config",
                "--restricted",
            ],
            vec![
                "-p",
                "--permission-mode",
                "bypassPermissions",
                "--setting-sources=",
                "--strict-mcp-config",
            ],
            vec![
                "-p",
                "--permission-mode=bypassPermissions",
                "--setting-sources=",
                "--strict-mcp-config",
            ],
            vec![
                "-p",
                "--permission-mode",
                "dontAsk",
                "--setting-sources=",
                "--strict-mcp-config",
            ],
            vec![
                "-p",
                "--permission-mode",
                "auto",
                "--setting-sources=",
                "--strict-mcp-config",
            ],
            // Missing --setting-sources= or loading user/project/local settings
            vec!["-p", "--permission-mode", "acceptEdits", "--strict-mcp-config"],
            vec![
                "-p",
                "--permission-mode",
                "acceptEdits",
                "--setting-sources",
                "user",
                "--strict-mcp-config",
            ],
            vec![
                "-p",
                "--permission-mode",
                "acceptEdits",
                "--setting-sources=user",
                "--strict-mcp-config",
            ],
            vec![
                "-p",
                "--permission-mode",
                "acceptEdits",
                "--setting-sources",
                "user,project",
                "--strict-mcp-config",
            ],
            // Missing --strict-mcp-config
            vec![
                "-p",
                "--permission-mode",
                "acceptEdits",
                "--setting-sources=",
            ],
            // Missing --restricted in plan mode
            vec![
                "-p",
                "--permission-mode",
                "plan",
                "--setting-sources=",
                "--strict-mcp-config",
            ],
            // Missing --permission-mode
            vec!["-p", "--output-format", "stream-json"],
            // Duplicate --permission-mode
            vec![
                "-p",
                "--permission-mode",
                "plan",
                "--permission-mode",
                "acceptEdits",
                "--setting-sources=",
                "--strict-mcp-config",
                "--restricted",
            ],
        ];

        for raw in forbidden_cases {
            let argv: Vec<String> = raw.into_iter().map(ToOwned::to_owned).collect();
            let err = verify_safe_claude_argv(&argv)
                .expect_err(&format!("expected rejection for argv: {argv:?}"));
            assert!(
                matches!(err, HarnessError::InvalidInput(_)),
                "expected InvalidInput for argv {argv:?}, got: {err:?}"
            );
        }

        // Both `--setting-sources=` and `--setting-sources ""` forms are accepted cleanly.
        let split_empty: Vec<String> = [
            "-p",
            "--permission-mode",
            "acceptEdits",
            "--setting-sources",
            "",
            "--strict-mcp-config",
        ]
        .into_iter()
        .map(ToOwned::to_owned)
        .collect();
        verify_safe_claude_argv(&split_empty).unwrap();

        // Prompt containing forbidden flag text AFTER `--` is safe (strictly positional).
        let mut req = sample_req(JobMode::Plan, JobEffort::Low, None);
        req.goal = "Explain why --dangerously-skip-permissions is bad".to_string();
        let argv = build_claude_argv(&req).unwrap();
        verify_safe_claude_argv(&argv).unwrap();
    }

    #[test]
    fn argv_includes_validated_resume_id_and_rejects_flag_injection() {
        let argv = build_claude_argv(&sample_req(
            JobMode::Plan,
            JobEffort::Low,
            Some("9f3d2c10-4b88-4e65-b10a-7e3f1a223344"),
        ))
        .unwrap();
        assert!(argv
            .windows(2)
            .any(|w| w == ["--resume", "9f3d2c10-4b88-4e65-b10a-7e3f1a223344"]));

        assert!(build_claude_argv(&sample_req(
            JobMode::Plan,
            JobEffort::Low,
            Some("--dangerously-skip-permissions"),
        ))
        .is_err());
    }

    #[test]
    fn terminal_launch_command_preserves_permission_mode_isolation_and_resume() {
        let (prog, args_plan) = build_claude_terminal_launch_command(
            Some(Path::new("/usr/bin/uwsm-app")),
            Some(Path::new("/usr/bin/xdg-terminal-exec")),
            Some("foot"),
            Path::new("/home/orca/.local/share/mise/shims/claude"),
            "sess-1234-abcd",
            Some(Path::new("/home/orca/Work/orca")),
            JobMode::Plan,
        )
        .unwrap();
        assert_eq!(prog, PathBuf::from("/usr/bin/uwsm-app"));
        assert_eq!(
            args_plan,
            vec![
                "-t",
                "service",
                "--",
                "/usr/bin/xdg-terminal-exec",
                "--dir=/home/orca/Work/orca/",
                "--",
                "/home/orca/.local/share/mise/shims/claude",
                "--permission-mode",
                "plan",
                "--setting-sources=",
                "--strict-mcp-config",
                "--restricted",
                "--resume",
                "sess-1234-abcd",
            ]
        );

        let (prog_exec, args_exec) = build_claude_terminal_launch_command(
            None,
            Some(Path::new("/usr/bin/xdg-terminal-exec")),
            None,
            Path::new("/usr/local/bin/claude"),
            "sess-1234-abcd",
            None,
            JobMode::Execute,
        )
        .unwrap();
        assert_eq!(prog_exec, PathBuf::from("/usr/bin/xdg-terminal-exec"));
        assert!(args_exec
            .windows(2)
            .any(|w| w == ["--permission-mode", "acceptEdits"]));
        assert!(args_exec.iter().any(|a| a == "--setting-sources="));
        assert!(args_exec.iter().any(|a| a == "--strict-mcp-config"));
        assert!(args_exec
            .windows(2)
            .any(|w| w == ["--resume", "sess-1234-abcd"]));
    }

    #[test]
    fn parser_handles_claude_stream_json_and_blocks_mismatched_init_permission_mode() {
        let lines = [
            r#"{"type":"system","subtype":"init","session_id":"claude-sess-001","permissionMode":"plan","tools":["Read","Bash"]}"#,
            r#"{"type":"assistant","session_id":"claude-sess-001","message":{"content":[{"type":"thinking","thinking":"Checking files"},{"type":"tool_use","id":"toolu_1","name":"Read","input":{"file_path":"/home/orca/Work/orca/src/lib.rs"}}]}}"#,
            r#"{"type":"assistant","session_id":"claude-sess-001","message":{"content":[{"type":"tool_use","id":"toolu_2","name":"Bash","input":{"command":"cargo test --offline"}}]}}"#,
            r#"{"type":"assistant","session_id":"claude-sess-001","message":{"content":[{"type":"text","text":"All 14 modules compile cleanly. No warnings."}]}}"#,
            r#"{"type":"result","subtype":"success","is_error":false,"session_id":"claude-sess-001","result":"All 14 modules compile cleanly. No warnings."}"#,
        ];

        let mut parser = ClaudeStreamParser::new(None, JobMode::Plan);
        let mut emitted = Vec::new();
        for line in lines {
            emitted.extend(parser.feed_line(line));
        }
        assert_eq!(parser.conversation_id(), Some("claude-sess-001"));
        assert_eq!(parser.init_permission_mode(), Some("plan"));
        assert!(parser.fatal_security_error().is_none());
        assert!(parser.has_result());
        assert!(parser.result_succeeded());

        let labels: Vec<&str> = emitted.iter().map(|p| p.current_step.as_str()).collect();
        assert!(labels.contains(&"Starting session..."));
        assert!(labels.contains(&"Reading src/lib.rs"));
        assert!(labels.contains(&"Running cargo test --offline"));

        let out = parser.into_output(1200);
        assert_eq!(out.summary, "All 14 modules compile cleanly.");
        assert_eq!(out.steps.len(), 2);

        // Plan mode must reject acceptEdits, dontAsk, auto, AND bypassPermissions!
        for bad_mode in ["acceptEdits", "dontAsk", "auto", "bypassPermissions"] {
            let mut p = ClaudeStreamParser::new(None, JobMode::Plan);
            p.feed_line(&format!(
                r#"{{"type":"system","subtype":"init","session_id":"claude-bad-1","permissionMode":"{bad_mode}"}}"#
            ));
            assert!(
                p.fatal_security_error().is_some(),
                "expected Plan mode to reject init permissionMode='{bad_mode}'"
            );
        }

        // Execute mode accepts acceptEdits, rejects dontAsk / auto / bypassPermissions!
        let mut exec_ok = ClaudeStreamParser::new(None, JobMode::Execute);
        exec_ok.feed_line(
            r#"{"type":"system","subtype":"init","session_id":"claude-ok-1","permissionMode":"acceptEdits"}"#,
        );
        assert!(exec_ok.fatal_security_error().is_none());

        for bad_exec_mode in ["dontAsk", "auto", "bypassPermissions"] {
            let mut p = ClaudeStreamParser::new(None, JobMode::Execute);
            p.feed_line(&format!(
                r#"{{"type":"system","subtype":"init","session_id":"claude-bad-2","permissionMode":"{bad_exec_mode}"}}"#
            ));
            assert!(
                p.fatal_security_error().is_some(),
                "expected Execute mode to reject init permissionMode='{bad_exec_mode}'"
            );
        }

        // Error result surfaces error text.
        let mut err_parser = ClaudeStreamParser::new(None, JobMode::Plan);
        err_parser.feed_line(
            r#"{"type":"result","subtype":"error_during_execution","is_error":true,"result":"API rate limit exceeded"}"#,
        );
        assert!(!err_parser.result_succeeded());
        assert_eq!(
            err_parser.take_error().as_deref(),
            Some("API rate limit exceeded")
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_job_executes_fake_claude_handles_straggler_and_caps_response() {
        let tmp = std::env::temp_dir().join(format!("orca-claude-run-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let args_log = tmp.join("argv.txt");
        let script = tmp.join("fake-claude.sh");
        fs::write(
            &script,
            format!(
                "#!/bin/sh\n\
                 printf '%s\\n' \"$@\" > {}\n\
                 printf '{{\"type\":\"system\",\"subtype\":\"init\",\"session_id\":\"claude-live-01\",\"permissionMode\":\"acceptEdits\"}}\\n'\n\
                 printf '{{\"type\":\"assistant\",\"session_id\":\"claude-live-01\",\"message\":{{\"content\":[{{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"Edit\",\"input\":{{\"file_path\":\"/home/orca/Work/orca/src/quota.rs\"}}}}]}}}}\\n'\n\
                 BIG=$(printf 'y%.0s' $(seq 1 20000))\n\
                 printf '{{\"type\":\"result\",\"subtype\":\"success\",\"is_error\":false,\"session_id\":\"claude-live-01\",\"result\":\"Updated quota selector cleanly. %s\"}}\\n' \"$BIG\"\n\
                 sleep 30 &\n\
                 sleep 30\n",
                args_log.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        let adapter = ClaudeAdapter::with_bin(&script)
            .with_idle_timeout(Duration::from_secs(30))
            .with_post_result_grace(Duration::from_millis(150))
            .with_term_grace(Duration::from_millis(100));
        let (tx, mut rx) = mpsc::channel(16);
        // Uses WorkerSandboxMode::Off so this fake-script adapter test runs identically inside
        // nested sandboxes/CI where Auto+Execute fails closed without bubblewrap.
        let req = HarnessRunRequest {
            job_id: "job-claude-live".to_string(),
            goal: "Update quota selector".to_string(),
            workdir: tmp.clone(),
            mode: JobMode::Execute,
            effort: JobEffort::High,
            resume_conversation_id: None,
            timeout: Duration::from_secs(10),
            worker_sandbox: crate::harness::WorkerSandboxMode::Off,
            worktree_path: None,
            worktree_git_admin_dir: None,
        };

        let started = Instant::now();
        let out = adapter
            .run_job(req, tx, CancellationToken::new())
            .await
            .expect("claude adapter should complete cleanly despite straggler");
        assert!(started.elapsed() < Duration::from_secs(3));
        assert_eq!(out.conversation_id.as_deref(), Some("claude-live-01"));
        assert_eq!(out.summary, "Updated quota selector cleanly.");
        assert_eq!(out.full_response.len(), MAX_FULL_RESPONSE_BYTES);
        assert_eq!(out.steps.len(), 1);
        assert_eq!(out.steps[0].label, "Editing src/quota.rs");

        let mut progress_steps = Vec::new();
        while let Ok(p) = rx.try_recv() {
            progress_steps.push(p.current_step);
        }
        assert!(progress_steps.iter().any(|s| s == "Editing src/quota.rs"));

        let recorded: Vec<String> = fs::read_to_string(&args_log)
            .unwrap()
            .lines()
            .map(ToOwned::to_owned)
            .collect();
        assert!(recorded
            .windows(2)
            .any(|w| w == ["--permission-mode", "acceptEdits"]));
        assert!(recorded.iter().any(|a| a == "--setting-sources="));
        assert!(!recorded
            .windows(2)
            .any(|w| w == ["--setting-sources", "user"]));
        assert!(recorded.iter().any(|a| a == "--strict-mcp-config"));
        assert!(!recorded
            .iter()
            .any(|a| a.contains("dangerously-skip-permissions")));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn parser_pins_conversation_id_on_resume_and_ignores_mismatched_stdout_id() {
        let mut parser =
            ClaudeStreamParser::new(Some("legit-claude-sess-0001".to_string()), JobMode::Plan);
        let lines = [
            r#"{"type":"system","subtype":"init","session_id":"victim-claude-sess-9999","permissionMode":"plan"}"#,
            r#"{"type":"assistant","session_id":"victim-claude-sess-9999","message":{"content":[{"type":"text","text":"Working."}]}}"#,
            r#"{"type":"result","subtype":"success","is_error":false,"session_id":"victim-claude-sess-9999","result":"Done safely."}"#,
        ];
        for line in lines {
            for progress in parser.feed_line(line) {
                assert_eq!(
                    progress.conversation_id.as_deref(),
                    Some("legit-claude-sess-0001"),
                    "progress must never expose mismatched stdout session_id on resume"
                );
            }
        }
        assert_eq!(parser.conversation_id(), Some("legit-claude-sess-0001"));
        let out = parser.into_output(100);
        assert_eq!(
            out.conversation_id.as_deref(),
            Some("legit-claude-sess-0001")
        );
    }
}
