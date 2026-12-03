//! OpenAI Codex CLI (`codex`) implementation of [`HarnessAdapter`].
//!
//! Security invariants enforced unconditionally:
//! - ALWAYS passes `--sandbox read-only` (for `JobMode::Plan`) or
//!   `--sandbox workspace-write` (for `JobMode::Execute`).
//! - NEVER passes `--dangerously-bypass-approvals-and-sandbox`, `--dangerously-bypass-hook-trust`,
//!   `--yolo`, `--approve-for-me`, `--full-auto`, `--trust`, or `--sandbox danger-full-access`.
//! - Separates options from positional prompt/session args with `--` so user prompts can never
//!   inject CLI flags.
//! - Runs headless jobs with `Stdio::null()` stdin, `process_group(0)`, `500ms` bounded
//!   `stderr_task`, `120s` idle stdout watchdog, and `2s` post-result exit grace.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use crate::harness::runner::{
    build_harness_terminal_launch_command, run_sandboxed_harness_job, HarnessJobLaunch,
    HarnessRunnerConfig, HarnessStreamParser, TerminalLaunchRequest,
};
use crate::harness::sandbox::HarnessKind;
use crate::harness::{
    format_generic_tool_step, push_bounded_step, short_display_path, summarize_response,
    truncate_chars, truncate_utf8_bytes, validate_conversation_id, HarnessAdapter, HarnessError,
    HarnessProgress, HarnessRunOutput, HarnessRunRequest, SandboxConfig, MAX_FULL_RESPONSE_BYTES,
    MAX_STEPS, MAX_STEP_LABEL_CHARS, MAX_STREAMED_BUFFER_BYTES, MAX_SUMMARY_CHARS,
};
use crate::types::{JobMode, JobStep};

/// OpenAI Codex CLI (`codex`) harness adapter.
#[derive(Debug, Clone)]
pub struct CodexAdapter {
    runner: HarnessRunnerConfig,
}

impl Default for CodexAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl CodexAdapter {
    /// Creates a [`CodexAdapter`] that discovers `codex` from `$PATH` and standard mise paths.
    pub fn new() -> Self {
        Self {
            runner: HarnessRunnerConfig::new(),
        }
    }

    /// Creates a [`CodexAdapter`] pinned to an explicit binary path (useful for tests).
    pub fn with_bin(bin_path: impl Into<PathBuf>) -> Self {
        Self {
            runner: HarnessRunnerConfig::with_bin(bin_path),
        }
    }

    /// Overrides the stdout idle watchdog duration (default: 120s).
    pub fn with_idle_timeout(mut self, timeout: Duration) -> Self {
        self.runner.idle_timeout = timeout;
        self
    }

    /// Overrides the `SIGTERM` grace period before escalating to `SIGKILL` (default: 2s).
    pub fn with_term_grace(mut self, grace: Duration) -> Self {
        self.runner.term_grace = grace;
        self
    }

    /// Overrides the post-`result` exit grace period (default: 2s).
    pub fn with_post_result_grace(mut self, grace: Duration) -> Self {
        self.runner.post_result_grace = grace;
        self
    }

    /// Overrides the `uwsm-app` and `xdg-terminal-exec` paths used by `open_in_terminal` (for unit tests).
    pub fn with_terminal_bins(
        mut self,
        uwsm_app_bin: Option<PathBuf>,
        xdg_terminal_exec_bin: Option<PathBuf>,
    ) -> Self {
        self.runner.uwsm_app_bin_override = uwsm_app_bin;
        self.runner.xdg_terminal_exec_bin_override = xdg_terminal_exec_bin;
        self
    }

    /// Applies `orcad`-owned [`SandboxConfig`] (credential scrubbing and loopback isolation policy).
    pub fn with_sandbox_config(mut self, config: SandboxConfig) -> Self {
        self.runner.sandbox_config = config;
        self
    }

    /// Resolves the executable path to `codex`, probing `$PATH` first and then standard
    /// mise/local locations so `orcad.service` finds `codex` under a minimal systemd `PATH`.
    pub fn resolve_bin(&self) -> Option<PathBuf> {
        self.runner.resolve_bin(HarnessKind::Codex)
    }
}

/// Builds the strict headless `codex` CLI argv vector for a [`HarnessRunRequest`].
///
/// Verified against `codex exec --help` & `codex exec resume --help` (`codex-cli 0.172.0`):
/// - Fresh run: `codex exec --json --sandbox <read-only|workspace-write> --skip-git-repo-check -- <goal>`
/// - Resume run: `codex exec --json --sandbox <read-only|workspace-write> --skip-git-repo-check resume -- <id> <goal>`
pub fn build_codex_argv(req: &HarnessRunRequest) -> Result<Vec<String>, HarnessError> {
    let goal = req.goal.trim();
    if goal.is_empty() || goal == "-" {
        return Err(HarnessError::InvalidInput(
            "job goal cannot be empty or '-'".to_string(),
        ));
    }

    let sandbox_arg = match req.mode {
        JobMode::Plan => "read-only",
        JobMode::Execute => "workspace-write",
    };

    let mut argv = vec![
        "exec".to_string(),
        "--json".to_string(),
        "--sandbox".to_string(),
        sandbox_arg.to_string(),
        "--skip-git-repo-check".to_string(),
    ];

    if let Some(conv_id) = req.resume_conversation_id.as_deref() {
        let valid_id = validate_conversation_id(conv_id)?;
        argv.push("resume".to_string());
        argv.push("--".to_string());
        argv.push(valid_id.to_string());
        argv.push(goal.to_string());
    } else {
        argv.push("--".to_string());
        argv.push(goal.to_string());
    }

    verify_safe_codex_argv(&argv)?;
    Ok(argv)
}

/// Hard security invariant verifier for `codex` CLI flags (everything preceding `--`).
///
/// Enforces:
/// - NEVER allows `--dangerously-bypass-approvals-and-sandbox`, `--dangerously-bypass-hook-trust`,
///   `--yolo`, `--approve-for-me`, `--full-auto`, `--trust`, or `danger-full-access`.
/// - ALWAYS requires exactly one `--sandbox` (or `-s`) flag whose value is strictly
///   `"read-only"` or `"workspace-write"`.
pub fn verify_safe_codex_argv(argv: &[String]) -> Result<(), HarnessError> {
    let flags_end = argv.iter().position(|a| a == "--").unwrap_or(argv.len());
    let flags = &argv[..flags_end];

    let mut sandbox_count = 0usize;
    let mut i = 0;
    while i < flags.len() {
        let arg = flags[i].as_str();
        let lower = arg.to_ascii_lowercase();

        let forbidden = lower == "--dangerously-bypass-approvals-and-sandbox"
            || lower.starts_with("--dangerously-bypass-approvals-and-sandbox=")
            || lower == "--dangerously-bypass-hook-trust"
            || lower.starts_with("--dangerously-bypass-hook-trust=")
            || lower == "--yolo"
            || lower.starts_with("--yolo=")
            || lower == "--approve-for-me"
            || lower.starts_with("--approve-for-me=")
            || lower == "--full-auto"
            || lower.starts_with("--full-auto=")
            || lower == "--trust"
            || lower.starts_with("--trust=")
            || lower.contains("danger-full-access")
            || lower.contains("dangerously-bypass");

        if forbidden {
            return Err(HarnessError::InvalidInput(format!(
                "security invariant violated: forbidden codex flag '{arg}'"
            )));
        }

        if arg == "--sandbox" || arg == "-s" {
            let Some(val) = flags.get(i + 1).map(String::as_str) else {
                return Err(HarnessError::InvalidInput(
                    "security invariant violated: --sandbox missing value".to_string(),
                ));
            };
            if val != "read-only" && val != "workspace-write" {
                return Err(HarnessError::InvalidInput(format!(
                    "security invariant violated: disallowed codex --sandbox '{val}'"
                )));
            }
            sandbox_count += 1;
            i += 2;
            continue;
        }

        if let Some(val) = arg
            .strip_prefix("--sandbox=")
            .or_else(|| arg.strip_prefix("-s="))
        {
            if val != "read-only" && val != "workspace-write" {
                return Err(HarnessError::InvalidInput(format!(
                    "security invariant violated: disallowed codex --sandbox '{val}'"
                )));
            }
            sandbox_count += 1;
        }

        i += 1;
    }

    if sandbox_count != 1 {
        return Err(HarnessError::InvalidInput(format!(
            "security invariant violated: expected exactly one --sandbox flag, found {sandbox_count}"
        )));
    }

    Ok(())
}

fn build_codex_terminal_flags(valid_id: &str, mode: JobMode) -> Result<Vec<String>, HarnessError> {
    let sandbox_arg = match mode {
        JobMode::Plan => "read-only",
        JobMode::Execute => "workspace-write",
    };
    let codex_flags = vec![
        "resume".to_string(),
        "--sandbox".to_string(),
        sandbox_arg.to_string(),
        "--".to_string(),
        valid_id.to_string(),
    ];
    verify_safe_codex_argv(&codex_flags)?;
    Ok(codex_flags)
}

/// Builds the detached terminal launch command (`(program, args)`) to run
/// `codex resume --sandbox <read-only|workspace-write> -- <id>`, optionally wrapping via
/// `orca-ctl exec-session --harness codex --`.
pub fn build_codex_terminal_launch_command_with_ctl(
    launcher: super::TerminalLauncherEnv<'_>,
    codex_bin: &Path,
    conversation_id: &str,
    workdir: Option<&Path>,
    mode: JobMode,
    orca_ctl_bin: Option<&Path>,
) -> Result<(PathBuf, Vec<String>), HarnessError> {
    build_harness_terminal_launch_command(
        TerminalLaunchRequest {
            launcher,
            harness_kind: HarnessKind::Codex,
            harness_bin: codex_bin,
            conversation_id,
            workdir,
            orca_ctl_bin,
        },
        |valid_id| build_codex_terminal_flags(valid_id, mode),
    )
}

/// Builds the detached terminal launch command (`(program, args)`) to run
/// `codex resume --sandbox <read-only|workspace-write> -- <id>`.
pub fn build_codex_terminal_launch_command(
    uwsm_app_bin: Option<&Path>,
    xdg_terminal_exec_bin: Option<&Path>,
    terminal_env: Option<&str>,
    codex_bin: &Path,
    conversation_id: &str,
    workdir: Option<&Path>,
    mode: JobMode,
) -> Result<(PathBuf, Vec<String>), HarnessError> {
    build_codex_terminal_launch_command_with_ctl(
        super::TerminalLauncherEnv {
            uwsm_app_bin,
            xdg_terminal_exec_bin,
            terminal_env,
        },
        codex_bin,
        conversation_id,
        workdir,
        mode,
        None,
    )
}

#[async_trait]
impl HarnessAdapter for CodexAdapter {
    fn name(&self) -> &str {
        "codex"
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
                "Codex CLI (`codex`) not found on PATH or mise installs".to_string(),
            )
        })?;
        let argv = build_codex_argv(&req)?;
        let parser = CodexStreamParser::new(req.resume_conversation_id.clone());

        run_sandboxed_harness_job(
            &self.runner,
            HarnessJobLaunch {
                kind: HarnessKind::Codex,
                bin: &bin,
                argv: &argv,
                req: &req,
            },
            parser,
            progress_tx,
            cancel,
        )
        .await
    }

    fn open_in_terminal(
        &self,
        conversation_id: &str,
        workdir: Option<&Path>,
        mode: JobMode,
    ) -> Result<(), HarnessError> {
        let valid_id = validate_conversation_id(conversation_id)?;
        let codex_bin = self.resolve_bin().ok_or_else(|| {
            HarnessError::Unavailable(
                "Codex CLI (`codex`) not found on PATH or mise installs".to_string(),
            )
        })?;
        self.runner
            .open_in_terminal(HarnessKind::Codex, &codex_bin, valid_id, workdir, |id| {
                build_codex_terminal_flags(id, mode)
            })
    }

    fn open_directory_in_terminal(&self, workdir: Option<&Path>) -> Result<(), HarnessError> {
        self.runner.open_directory_in_terminal(workdir)
    }
}

/// Stateful JSONL parser for `codex exec --json`.
#[derive(Debug)]
pub struct CodexStreamParser {
    pinned_conversation_id: Option<String>,
    conversation_id: Option<String>,
    current_step: String,
    steps: Vec<JobStep>,
    streamed_response: String,
    final_response: Option<String>,
    error_message: Option<String>,
    got_result: bool,
    result_succeeded: bool,
    seen_item_ids: HashSet<String>,
}

impl CodexStreamParser {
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
            got_result: false,
            result_succeeded: false,
            seen_item_ids: HashSet::new(),
        }
    }

    pub fn conversation_id(&self) -> Option<&str> {
        self.conversation_id.as_deref()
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

    /// Feeds one JSONL stdout line from `codex exec --json`.
    pub fn feed_line(&mut self, raw_line: &str) -> Option<HarnessProgress> {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || !trimmed.starts_with('{') {
            return None;
        }
        let val: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                debug!("ignoring non-JSON codex stdout line: {e}");
                return None;
            }
        };

        let conv_changed = self.maybe_capture_thread_id(&val);
        let event_type = val.get("type").and_then(Value::as_str).unwrap_or("");

        match event_type {
            "thread.started" | "session.created" => {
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
            "turn.started" => self.emit_step("Thinking...", false),
            "item.started" | "item.updated" | "item.completed" => {
                self.handle_item_event(event_type, &val)
            }
            "turn.completed" => {
                self.got_result = true;
                self.result_succeeded = true;
                self.error_message = None;
                None
            }
            "turn.failed" => {
                self.got_result = true;
                self.result_succeeded = false;
                self.error_message = Some(
                    extract_codex_error(&val).unwrap_or_else(|| "codex turn failed".to_string()),
                );
                None
            }
            "error" => {
                self.error_message = Some(
                    extract_codex_error(&val)
                        .unwrap_or_else(|| "codex reported an unspecified error".to_string()),
                );
                None
            }
            _ => {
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

    fn handle_item_event(&mut self, event_type: &str, val: &Value) -> Option<HarnessProgress> {
        let item = val.get("item")?;
        let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
        let item_id = item.get("id").and_then(Value::as_str);

        match item_type {
            "reasoning" => self.emit_step("Thinking...", false),
            "agent_message" => {
                if let Some(text) = item.get("text").and_then(Value::as_str) {
                    if !text.trim().is_empty() {
                        if event_type == "item.completed" {
                            self.final_response = Some(text.to_string());
                        }
                        self.append_streamed_text(text);
                    }
                }
                self.emit_step("Writing response...", false)
            }
            "command_execution" => {
                let first_seen = item_id
                    .map(|id| self.seen_item_ids.insert(id.to_string()))
                    .unwrap_or(event_type == "item.started");
                if !first_seen {
                    return None;
                }
                let label = format_generic_tool_step("command_execution", Some(item));
                self.emit_step(&label, true)
            }
            "file_change" => {
                let first_seen = item_id
                    .map(|id| self.seen_item_ids.insert(id.to_string()))
                    .unwrap_or(event_type == "item.started");
                if !first_seen {
                    return None;
                }
                let path_opt = item
                    .get("changes")
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.first())
                    .and_then(|c| c.get("path"))
                    .and_then(Value::as_str)
                    .or_else(|| item.get("path").and_then(Value::as_str));
                let label = match path_opt {
                    Some(p) => format!("Editing {}", short_display_path(p)),
                    None => "Editing files".to_string(),
                };
                self.emit_step(&label, true)
            }
            "mcp_tool_call" => {
                let first_seen = item_id
                    .map(|id| self.seen_item_ids.insert(id.to_string()))
                    .unwrap_or(event_type == "item.started");
                if !first_seen {
                    return None;
                }
                let tool = item
                    .get("tool")
                    .or_else(|| item.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("mcp tool");
                let label = format_generic_tool_step(tool, item.get("arguments"));
                self.emit_step(&label, true)
            }
            "web_search" => {
                let first_seen = item_id
                    .map(|id| self.seen_item_ids.insert(id.to_string()))
                    .unwrap_or(event_type == "item.started");
                if !first_seen {
                    return None;
                }
                let label = format_generic_tool_step("web_search", Some(item));
                self.emit_step(&label, true)
            }
            "error" => {
                if let Some(msg) = extract_codex_error(item) {
                    self.error_message = Some(msg);
                }
                None
            }
            _ => None,
        }
    }

    fn append_streamed_text(&mut self, text: &str) {
        if text.is_empty() || self.streamed_response.len() >= MAX_STREAMED_BUFFER_BYTES {
            return;
        }
        if self.streamed_response.ends_with(text) {
            return;
        }
        if !self.streamed_response.is_empty()
            && !self.streamed_response.ends_with('\n')
            && !text.starts_with('\n')
        {
            self.streamed_response.push('\n');
        }
        let remaining = MAX_STREAMED_BUFFER_BYTES.saturating_sub(self.streamed_response.len());
        self.streamed_response
            .push_str(&truncate_utf8_bytes(text, remaining));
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

    fn maybe_capture_thread_id(&mut self, obj: &Value) -> bool {
        let candidate = obj
            .get("thread_id")
            .or_else(|| obj.get("session_id"))
            .or_else(|| obj.get("conversation_id"))
            .and_then(Value::as_str);
        if let Some(raw) = candidate {
            if let Some(ref pinned) = self.pinned_conversation_id {
                let trimmed = raw.trim();
                if !trimmed.is_empty() && trimmed != pinned {
                    warn!(
                        pinned = %pinned,
                        observed = %trimmed,
                        "codex stdout emitted mismatched thread_id on resumed job; keeping pinned conversation_id"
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

impl HarnessStreamParser for CodexStreamParser {
    fn feed_line_progress(&mut self, raw_line: &str) -> Vec<HarnessProgress> {
        self.feed_line(raw_line).into_iter().collect()
    }

    fn conversation_id(&self) -> Option<&str> {
        CodexStreamParser::conversation_id(self)
    }

    fn has_result(&self) -> bool {
        CodexStreamParser::has_result(self)
    }

    fn result_succeeded(&self) -> bool {
        CodexStreamParser::result_succeeded(self)
    }

    fn take_error(&mut self) -> Option<String> {
        CodexStreamParser::take_error(self)
    }

    fn into_output(self, duration_ms: i64) -> HarnessRunOutput {
        CodexStreamParser::into_output(self, duration_ms)
    }
}

fn extract_codex_error(obj: &Value) -> Option<String> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::JobEffort;
    use std::fs;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;
    use std::time::Instant;

    fn sample_req(mode: JobMode, resume: Option<&str>) -> HarnessRunRequest {
        HarnessRunRequest {
            job_id: "job-codex-1".to_string(),
            goal: "Run unit tests and inspect failures".to_string(),
            workdir: PathBuf::from("/home/orca/Work/orca"),
            mode,
            effort: JobEffort::Medium,
            resume_conversation_id: resume.map(ToOwned::to_owned),
            timeout: Duration::from_secs(30),
            worker_sandbox: crate::harness::WorkerSandboxMode::Auto,
            worktree_path: None,
            worktree_git_admin_dir: None,
        }
    }

    #[test]
    fn argv_enforces_safe_sandbox_flags_for_new_and_resume_runs() {
        let plan_argv = build_codex_argv(&sample_req(JobMode::Plan, None)).unwrap();
        assert_eq!(
            plan_argv,
            vec![
                "exec",
                "--json",
                "--sandbox",
                "read-only",
                "--skip-git-repo-check",
                "--",
                "Run unit tests and inspect failures",
            ]
        );

        let exec_argv = build_codex_argv(&sample_req(JobMode::Execute, None)).unwrap();
        assert_eq!(
            exec_argv,
            vec![
                "exec",
                "--json",
                "--sandbox",
                "workspace-write",
                "--skip-git-repo-check",
                "--",
                "Run unit tests and inspect failures",
            ]
        );

        let resume_argv = build_codex_argv(&sample_req(
            JobMode::Plan,
            Some("0199a213-81c0-7800-8aa1-bbab2a035a53"),
        ))
        .unwrap();
        assert_eq!(
            resume_argv,
            vec![
                "exec",
                "--json",
                "--sandbox",
                "read-only",
                "--skip-git-repo-check",
                "resume",
                "--",
                "0199a213-81c0-7800-8aa1-bbab2a035a53",
                "Run unit tests and inspect failures",
            ]
        );
    }

    #[test]
    fn verify_safe_codex_argv_rejects_all_forbidden_flags_and_modes() {
        let forbidden_cases: Vec<Vec<&str>> = vec![
            vec![
                "exec",
                "--json",
                "--sandbox",
                "read-only",
                "--dangerously-bypass-approvals-and-sandbox",
            ],
            vec!["exec", "--json", "--sandbox", "workspace-write", "--yolo"],
            vec![
                "exec",
                "--json",
                "--sandbox",
                "workspace-write",
                "--approve-for-me",
            ],
            vec![
                "exec",
                "--json",
                "--sandbox",
                "workspace-write",
                "--full-auto",
            ],
            vec!["exec", "--json", "--sandbox", "workspace-write", "--trust"],
            vec!["exec", "--json", "--sandbox", "danger-full-access"],
            vec!["exec", "--json", "--sandbox=danger-full-access"],
            vec!["exec", "--json", "-s", "danger-full-access"],
            vec!["exec", "--json"], // missing --sandbox
        ];

        for raw in forbidden_cases {
            let argv: Vec<String> = raw.into_iter().map(ToOwned::to_owned).collect();
            let err = verify_safe_codex_argv(&argv)
                .expect_err(&format!("expected rejection for codex argv: {argv:?}"));
            assert!(
                matches!(err, HarnessError::InvalidInput(_)),
                "expected InvalidInput for codex argv {argv:?}, got: {err:?}"
            );
        }

        // Prompt containing forbidden flag words AFTER `--` is strictly positional and safe.
        let mut req = sample_req(JobMode::Plan, None);
        req.goal = "Audit --yolo and --approve-for-me flags".to_string();
        let argv = build_codex_argv(&req).unwrap();
        verify_safe_codex_argv(&argv).unwrap();
    }

    #[test]
    fn terminal_launch_command_preserves_sandbox_and_resume() {
        let (prog, args_plan) = build_codex_terminal_launch_command(
            Some(Path::new("/usr/bin/uwsm-app")),
            Some(Path::new("/usr/bin/xdg-terminal-exec")),
            Some("foot"),
            Path::new("/home/orca/.local/share/mise/shims/codex"),
            "0199a213-81c0-7800-8aa1-bbab2a035a53",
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
                "/home/orca/.local/share/mise/shims/codex",
                "resume",
                "--sandbox",
                "read-only",
                "--",
                "0199a213-81c0-7800-8aa1-bbab2a035a53",
            ]
        );

        let (prog_exec, args_exec) = build_codex_terminal_launch_command(
            None,
            Some(Path::new("/usr/bin/xdg-terminal-exec")),
            None,
            Path::new("/usr/local/bin/codex"),
            "0199a213-81c0-7800-8aa1-bbab2a035a53",
            None,
            JobMode::Execute,
        )
        .unwrap();
        assert_eq!(prog_exec, PathBuf::from("/usr/bin/xdg-terminal-exec"));
        assert!(args_exec
            .windows(2)
            .any(|w| w == ["--sandbox", "workspace-write"]));
    }

    #[test]
    fn parser_handles_codex_exec_jsonl_events() {
        let lines = [
            r#"{"type":"thread.started","thread_id":"0199a213-81c0-7800-8aa1-bbab2a035a53"}"#,
            r#"{"type":"turn.started"}"#,
            r#"{"type":"item.started","item":{"id":"item_1","type":"command_execution","command":"cargo test --offline","status":"in_progress"}}"#,
            r#"{"type":"item.completed","item":{"id":"item_1","type":"command_execution","command":"cargo test --offline","exit_code":0,"status":"completed"}}"#,
            r#"{"type":"item.completed","item":{"id":"item_2","type":"file_change","changes":[{"path":"src/worktree.rs","kind":"update"}],"status":"completed"}}"#,
            r#"{"type":"item.completed","item":{"id":"item_3","type":"agent_message","text":"Tests pass cleanly in src/worktree.rs. Ready for review."}}"#,
            r#"{"type":"turn.completed","usage":{"input_tokens":1200,"output_tokens":340}}"#,
        ];

        let mut parser = CodexStreamParser::new(None);
        let mut emitted = Vec::new();
        for line in lines {
            if let Some(p) = parser.feed_line(line) {
                emitted.push(p);
            }
        }
        assert_eq!(
            parser.conversation_id(),
            Some("0199a213-81c0-7800-8aa1-bbab2a035a53")
        );
        assert!(parser.has_result());
        assert!(parser.result_succeeded());

        let labels: Vec<&str> = emitted.iter().map(|p| p.current_step.as_str()).collect();
        assert!(labels.contains(&"Starting session..."));
        assert!(labels.contains(&"Running cargo test --offline"));
        assert!(labels.contains(&"Editing src/worktree.rs"));

        let out = parser.into_output(800);
        assert_eq!(out.summary, "Tests pass cleanly in src/worktree.rs.");
        assert_eq!(out.steps.len(), 2);

        let mut fail_parser = CodexStreamParser::new(None);
        fail_parser.feed_line(
            r#"{"type":"turn.failed","error":{"message":"Quota exceeded for workspace"}}"#,
        );
        assert!(fail_parser.has_result());
        assert!(!fail_parser.result_succeeded());
        assert_eq!(
            fail_parser.take_error().as_deref(),
            Some("Quota exceeded for workspace")
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_job_executes_fake_codex_and_enforces_sandbox_and_grace() {
        let tmp = std::env::temp_dir().join(format!("orca-codex-run-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let args_log = tmp.join("argv.txt");
        let script = tmp.join("fake-codex.sh");
        fs::write(
            &script,
            format!(
                "#!/bin/sh\n\
                 printf '%s\\n' \"$@\" > {}\n\
                 printf '{{\"type\":\"thread.started\",\"thread_id\":\"codex-thread-0001\"}}\\n'\n\
                 printf '{{\"type\":\"item.started\",\"item\":{{\"id\":\"i1\",\"type\":\"command_execution\",\"command\":\"git status\"}}}}\\n'\n\
                 printf '{{\"type\":\"item.completed\",\"item\":{{\"id\":\"i2\",\"type\":\"agent_message\",\"text\":\"Repository status is clean. No untracked files.\"}}}}\\n'\n\
                 printf '{{\"type\":\"turn.completed\"}}\\n'\n\
                 sleep 30 &\n\
                 sleep 30\n",
                args_log.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        let adapter = CodexAdapter::with_bin(&script)
            .with_idle_timeout(Duration::from_secs(30))
            .with_post_result_grace(Duration::from_millis(150))
            .with_term_grace(Duration::from_millis(100));
        let (tx, mut rx) = mpsc::channel(16);
        // Uses WorkerSandboxMode::Off because the fake script logs argv into `workdir` while
        // running in Plan mode (under bwrap, Plan workdir is strictly read-only).
        let req = HarnessRunRequest {
            job_id: "job-codex-live".to_string(),
            goal: "Check git status".to_string(),
            workdir: tmp.clone(),
            mode: JobMode::Plan,
            effort: JobEffort::Low,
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
            .expect("codex adapter should complete cleanly despite straggler");
        assert!(started.elapsed() < Duration::from_secs(3));
        assert_eq!(out.conversation_id.as_deref(), Some("codex-thread-0001"));
        assert_eq!(out.summary, "Repository status is clean.");
        assert_eq!(out.steps.len(), 1);
        assert_eq!(out.steps[0].label, "Running git status");

        let mut progress_steps = Vec::new();
        while let Ok(p) = rx.try_recv() {
            progress_steps.push(p.current_step);
        }
        assert!(progress_steps.iter().any(|s| s == "Running git status"));

        let recorded: Vec<String> = fs::read_to_string(&args_log)
            .unwrap()
            .lines()
            .map(ToOwned::to_owned)
            .collect();
        assert!(recorded.windows(2).any(|w| w == ["--sandbox", "read-only"]));
        assert!(!recorded
            .iter()
            .any(|a| a == "--yolo" || a == "--approve-for-me" || a.contains("dangerously-bypass")));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn parser_pins_conversation_id_on_resume_and_ignores_mismatched_stdout_id() {
        let mut parser =
            CodexStreamParser::new(Some("0199a213-81c0-7800-8aa1-bbab2a035a53".to_string()));
        let lines = [
            r#"{"type":"thread.started","thread_id":"0199a213-81c0-7800-8aa1-ffffffffffff"}"#,
            r#"{"type":"turn.started","thread_id":"rollout"}"#,
            r#"{"type":"item.completed","thread_id":"0199a213-81c0-7800-8aa1-ffffffffffff","item":{"id":"i1","type":"agent_message","text":"Done safely."}}"#,
            r#"{"type":"turn.completed","thread_id":"2026-12-02"}"#,
        ];
        for line in lines {
            if let Some(progress) = parser.feed_line(line) {
                assert_eq!(
                    progress.conversation_id.as_deref(),
                    Some("0199a213-81c0-7800-8aa1-bbab2a035a53"),
                    "progress must never expose mismatched stdout thread_id on resume"
                );
            }
        }
        assert_eq!(
            parser.conversation_id(),
            Some("0199a213-81c0-7800-8aa1-bbab2a035a53")
        );
        let out = parser.into_output(100);
        assert_eq!(
            out.conversation_id.as_deref(),
            Some("0199a213-81c0-7800-8aa1-bbab2a035a53")
        );
    }
}
