//! Pluggable agency harness abstraction for Orca async background jobs.
//!
//! Supports Antigravity CLI (`agy`), Claude Code (`claude`), and OpenAI Codex CLI (`codex`)
//! behind the uniform [`HarnessAdapter`] trait with strict sandbox and flag invariants.

pub mod agy;
pub mod claude;
pub mod codex;
pub mod sandbox;

pub use agy::AgyAdapter;
pub use claude::ClaudeAdapter;
pub use codex::CodexAdapter;
pub use sandbox::{SandboxConfig, WorkerSandboxMode};

use std::path::{Path, PathBuf};
use std::time::Duration;

use async_trait::async_trait;
use chrono::Utc;
use thiserror::Error;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use crate::types::{JobEffort, JobMode, JobStep};

/// Maximum number of concise progress step entries persisted per job.
pub const MAX_STEPS: usize = 25;

/// Maximum UTF-8 byte length persisted for a job's `full_response` (16 KiB).
pub const MAX_FULL_RESPONSE_BYTES: usize = 16 * 1024;

/// Maximum Unicode scalar characters kept for a job's 1-sentence spoken/drawer `summary`.
pub const MAX_SUMMARY_CHARS: usize = 240;

/// Maximum Unicode scalar characters kept for a single step label (`current_step` / `steps[]`).
pub const MAX_STEP_LABEL_CHARS: usize = 120;

/// Default stdout idle watchdog timeout before declaring a headless harness job stalled.
pub const DEFAULT_STDOUT_IDLE_TIMEOUT_SECS: u64 = 120;

/// Default grace period after `SIGTERM` before escalating to `SIGKILL` for the job process group.
pub const DEFAULT_SIGTERM_GRACE_MS: u64 = 2_000;

/// Default grace period after a final `result` event to let the harness exit cleanly before
/// reaping straggling children holding stdout open.
pub const DEFAULT_POST_RESULT_GRACE_MS: u64 = 2_000;

/// Error type returned by pluggable [`HarnessAdapter`] implementations.
#[derive(Debug, Error)]
pub enum HarnessError {
    #[error("harness unavailable: {0}")]
    Unavailable(String),
    #[error("invalid harness input: {0}")]
    InvalidInput(String),
    #[error("failed to spawn harness: {0}")]
    SpawnFailed(String),
    #[error("harness job cancelled")]
    Cancelled,
    #[error("harness job timed out after {secs}s")]
    TimedOut { secs: u64 },
    #[error("harness job stalled with no output for {secs}s — open in terminal to inspect")]
    Stalled { secs: u64 },
    #[error("harness failed (exit {exit_code:?}): {message}")]
    ProcessFailed {
        exit_code: Option<i32>,
        message: String,
    },
    #[error("harness I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Validated execution request passed from [`crate::jobs::JobManager`] to a [`HarnessAdapter`].
#[derive(Debug, Clone)]
pub struct HarnessRunRequest {
    pub job_id: String,
    pub goal: String,
    /// Canonicalized, jail-validated working directory for the harness process.
    pub workdir: PathBuf,
    pub mode: JobMode,
    pub effort: JobEffort,
    /// Optional prior harness conversation/session ID for follow-up turns.
    pub resume_conversation_id: Option<String>,
    /// Maximum wall-clock execution duration for this run.
    pub timeout: Duration,
    /// Kernel-enforced worker sandbox mode (`auto`, `bwrap`, or `off`).
    pub worker_sandbox: WorkerSandboxMode,
    /// Confined isolated git worktree root (for isolated `execute` runs).
    pub worktree_path: Option<PathBuf>,
    /// Authoritatively validated `<repo_common_dir>/worktrees/<name>` admin directory for
    /// isolated `execute` runs (never the whole `.git` directory).
    pub worktree_git_admin_dir: Option<PathBuf>,
}

/// Incremental progress update streamed from a running harness back to `JobManager`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HarnessProgress {
    pub conversation_id: Option<String>,
    pub current_step: String,
    pub step: Option<JobStep>,
}

/// Completed execution output returned by a [`HarnessAdapter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HarnessRunOutput {
    pub conversation_id: Option<String>,
    pub summary: String,
    pub full_response: String,
    pub steps: Vec<JobStep>,
    pub duration_ms: i64,
}

/// Pluggable execution adapter for delegating multi-step async jobs to an external agent harness.
#[async_trait]
pub trait HarnessAdapter: Send + Sync {
    /// Stable adapter identifier (e.g. `"agy"`, `"claude"`, `"codex"`).
    fn name(&self) -> &str;

    /// Returns `true` when the underlying harness binary/runtime is installed and callable.
    fn is_available(&self) -> bool;

    /// Executes a single delegated job (or follow-up turn) asynchronously while streaming
    /// structured progress updates over `progress_tx` and honoring `cancel`.
    async fn run_job(
        &self,
        req: HarnessRunRequest,
        progress_tx: mpsc::Sender<HarnessProgress>,
        cancel: CancellationToken,
    ) -> Result<HarnessRunOutput, HarnessError>;

    /// Launches a detached interactive terminal resumed on `conversation_id` in `workdir`,
    /// preserving `--sandbox` and the job's execution `mode` (`plan` vs `execute`).
    fn open_in_terminal(
        &self,
        conversation_id: &str,
        workdir: Option<&Path>,
        mode: JobMode,
    ) -> Result<(), HarnessError>;

    /// Launches a detached interactive shell terminal in `workdir` (graceful fallback when a
    /// job has no `conversation_id` yet or its harness session cannot be resumed).
    fn open_directory_in_terminal(&self, workdir: Option<&Path>) -> Result<(), HarnessError> {
        open_plain_terminal(workdir)
    }
}

/// Strictly validates a harness `conversation_id` (`[A-Za-z0-9_-]{4,128}`, never leading `-`).
pub fn validate_conversation_id(raw: &str) -> Result<&str, HarnessError> {
    let id = raw.trim();
    if id.len() < 4 || id.len() > 128 {
        return Err(HarnessError::InvalidInput(format!(
            "invalid conversation_id length (expected 4..=128 chars, got {})",
            id.len()
        )));
    }
    if id.starts_with('-') {
        return Err(HarnessError::InvalidInput(
            "conversation_id cannot start with '-'".to_string(),
        ));
    }
    if !id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(HarnessError::InvalidInput(
            "conversation_id contains disallowed characters (expected [A-Za-z0-9_-])".to_string(),
        ));
    }
    Ok(id)
}

/// Truncates `input` safely on a UTF-8 character boundary so its byte length is `<= max_bytes`.
pub fn truncate_utf8_bytes(input: &str, max_bytes: usize) -> String {
    if input.len() <= max_bytes {
        return input.to_string();
    }
    if max_bytes == 0 {
        return String::new();
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    input[..end].to_string()
}

/// Collapses control characters / runs of whitespace into single spaces and caps at `max_chars`.
pub fn truncate_chars(input: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut normalized = String::with_capacity(input.len().min(max_chars.saturating_mul(2)));
    let mut prev_space = true;
    for ch in input.chars() {
        let is_ws = ch.is_whitespace() || ch.is_control();
        if is_ws {
            if !prev_space {
                normalized.push(' ');
                prev_space = true;
            }
        } else {
            normalized.push(ch);
            prev_space = false;
        }
    }
    let trimmed = normalized.trim();
    let count = trimmed.chars().count();
    if count <= max_chars {
        return trimmed.to_string();
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let mut out: String = trimmed.chars().take(max_chars - 1).collect();
    while out.ends_with(' ') {
        out.pop();
    }
    out.push('…');
    out
}

/// Appends a sanitized step label to `steps`, deduplicating consecutive identical labels and
/// keeping at most `max_steps` entries.
pub fn push_bounded_step(steps: &mut Vec<JobStep>, label: &str, max_steps: usize) -> Option<JobStep> {
    if max_steps == 0 {
        return None;
    }
    let clean = truncate_chars(label, MAX_STEP_LABEL_CHARS);
    if clean.is_empty() {
        return None;
    }
    if steps.last().is_some_and(|prev| prev.label == clean) {
        return None;
    }
    let step = JobStep {
        ts_utc: Utc::now().to_rfc3339(),
        label: clean,
    };
    if steps.len() >= max_steps {
        let excess = steps.len() + 1 - max_steps;
        steps.drain(0..excess);
    }
    steps.push(step.clone());
    Some(step)
}

/// Extracts a concise, plain-text 1-sentence summary capped at `max_chars` (default 240).
/// Strips fenced code blocks, markdown link URLs (`[label](url)` -> `label`), and markdown noise.
pub fn summarize_response(raw: &str, max_chars: usize) -> String {
    let cleaned = strip_markdown_for_summary(raw);
    if cleaned.is_empty() {
        return String::new();
    }
    let sentence = extract_first_sentence(&cleaned);
    truncate_chars(sentence, max_chars)
}

fn strip_markdown_for_summary(raw: &str) -> String {
    let mut out = String::new();
    let mut in_fence = false;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence || trimmed.is_empty() {
            continue;
        }
        let line_clean = trimmed
            .trim_start_matches('#')
            .trim_start_matches(['-', '*', '>', ' '])
            .trim();
        if line_clean.is_empty() {
            continue;
        }
        let no_links = strip_markdown_links(line_clean);
        let no_ticks = no_links.replace(['`', '*'], "");
        let no_ticks = no_ticks.trim();
        if no_ticks.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(no_ticks);
        // Stop collecting early once we have plenty of text for a single sentence.
        if out.len() > 1024 {
            break;
        }
    }
    truncate_chars(&out, 1024)
}

fn strip_markdown_links(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            if let Some(close_bracket_rel) = input[i + 1..].find(']') {
                let close_bracket = i + 1 + close_bracket_rel;
                if close_bracket + 1 < bytes.len() && bytes[close_bracket + 1] == b'(' {
                    if let Some(close_paren_rel) = input[close_bracket + 2..].find(')') {
                        let label = &input[i + 1..close_bracket];
                        out.push_str(label);
                        i = close_bracket + 2 + close_paren_rel + 1;
                        continue;
                    }
                }
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn extract_first_sentence(text: &str) -> &str {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'.' || b == b'!' || b == b'?' {
            let next_idx = i + 1;
            let at_end = next_idx >= bytes.len();
            let followed_by_space = !at_end && bytes[next_idx].is_ascii_whitespace();
            if at_end || followed_by_space {
                return &text[..=i];
            }
        }
        i += 1;
    }
    text
}

/// Maximum stderr bytes retained from a harness subprocess for error diagnostics.
pub(crate) const MAX_STDERR_BYTES: usize = 4 * 1024;

/// Maximum time to wait for stderr pipe EOF after the child exits before aborting the drain task.
pub(crate) const STDERR_DRAIN_TIMEOUT: Duration = Duration::from_millis(500);

/// Maximum streamed response bytes buffered in memory before truncating to `MAX_FULL_RESPONSE_BYTES`.
pub(crate) const MAX_STREAMED_BUFFER_BYTES: usize = MAX_FULL_RESPONSE_BYTES * 2;

pub(crate) fn find_in_path(binary: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

pub(crate) fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Resolves `uwsm-app` for launching detached Wayland terminals as transient user systemd
/// services (`uwsm-app -t service`) so opened terminals outlive `orcad.service` restarts and do
/// NOT inherit `orcad.service`'s `NoNewPrivileges=true` (allowing interactive `sudo` in shells).
pub(crate) fn resolve_uwsm_app_bin(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return is_executable_file(p).then(|| p.to_path_buf());
    }
    // `uwsm-app` talks to `$XDG_RUNTIME_DIR/uwsm-app-daemon-{in,out}`; skip it when no
    // graphical user runtime dir is present so we fall back directly to `xdg-terminal-exec`.
    let _ = std::env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty())?;
    if let Some(found) = find_in_path("uwsm-app") {
        return Some(found);
    }
    let standard = PathBuf::from("/usr/bin/uwsm-app");
    is_executable_file(&standard).then_some(standard)
}

/// Resolves `xdg-terminal-exec` directly (bypassing `omarchy-launch-terminal`, which injects
/// `--dir="$(omarchy-cmd-terminal-cwd)"` from the active window before caller arguments).
pub(crate) fn resolve_xdg_terminal_exec_bin(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return is_executable_file(p).then(|| p.to_path_buf());
    }
    if let Some(found) = find_in_path("xdg-terminal-exec") {
        return Some(found);
    }
    for candidate in ["/usr/bin/xdg-terminal-exec", "/usr/local/bin/xdg-terminal-exec"] {
        let p = PathBuf::from(candidate);
        if is_executable_file(&p) {
            return Some(p);
        }
    }
    None
}

/// Formats `--dir=<path>/` for `xdg-terminal-exec`.
///
/// `xdg-terminal-exec` parses `--dir=*` via POSIX `sh` `IFS='=' read -r _opt XTE__DIRVAL`,
/// which strips trailing `=` characters from the directory value. Ensuring a single trailing `/`
/// for non-root directories guarantees `=` is never the final character while keeping the path
/// semantically identical (leaving `"/"` as `"--dir=/"`).
pub(crate) fn format_xdg_terminal_dir_arg(dir: &Path) -> Option<String> {
    let raw = dir.to_string_lossy();
    if raw.is_empty() {
        return None;
    }
    if raw.ends_with('/') {
        Some(format!("--dir={raw}"))
    } else {
        Some(format!("--dir={raw}/"))
    }
}

fn build_terminal_command(
    uwsm_app_bin: Option<&Path>,
    xdg_terminal_exec_bin: Option<&Path>,
    terminal_env: Option<&str>,
    command: Option<(&Path, &[String])>,
    workdir: Option<&Path>,
) -> Result<(PathBuf, Vec<String>), HarnessError> {
    if let Some(xte) = xdg_terminal_exec_bin {
        let mut xte_args = Vec::new();
        if let Some(dir) = workdir.and_then(format_xdg_terminal_dir_arg) {
            xte_args.push(dir);
        }
        if let Some((harness_bin, harness_args)) = command {
            // Explicit `--` stops `xdg-terminal-exec` from scanning harness args for `-h`/`--help`
            // or other terminal options.
            xte_args.push("--".to_string());
            xte_args.push(harness_bin.to_string_lossy().to_string());
            xte_args.extend(harness_args.iter().cloned());
        }
        if let Some(uwsm) = uwsm_app_bin {
            // `-t service` spawns the terminal as a transient systemd user service instead of a
            // scope forked under `orcad.service`, avoiding inherited `NoNewPrivileges=true`.
            let mut args = vec![
                "-t".to_string(),
                "service".to_string(),
                "--".to_string(),
                xte.to_string_lossy().to_string(),
            ];
            args.extend(xte_args);
            return Ok((uwsm.to_path_buf(), args));
        }
        return Ok((xte.to_path_buf(), xte_args));
    }

    let term = terminal_env
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            HarnessError::Unavailable(
                "neither `xdg-terminal-exec` nor `$TERMINAL` is available to open a terminal"
                    .to_string(),
            )
        })?;
    let term_path = PathBuf::from(term);
    let resolved_term = if term_path.components().count() > 1 {
        if !is_executable_file(&term_path) {
            return Err(HarnessError::Unavailable(format!(
                "$TERMINAL '{}' is not executable",
                term
            )));
        }
        term_path
    } else {
        find_in_path(term).ok_or_else(|| {
            HarnessError::Unavailable(format!("$TERMINAL '{}' not found on PATH", term))
        })?
    };

    if resolved_term
        .file_name()
        .is_some_and(|name| name == "xdg-terminal-exec")
    {
        let mut xte_args = Vec::new();
        if let Some(dir) = workdir.and_then(format_xdg_terminal_dir_arg) {
            xte_args.push(dir);
        }
        if let Some((harness_bin, harness_args)) = command {
            xte_args.push("--".to_string());
            xte_args.push(harness_bin.to_string_lossy().to_string());
            xte_args.extend(harness_args.iter().cloned());
        }
        if let Some(uwsm) = uwsm_app_bin {
            let mut args = vec![
                "-t".to_string(),
                "service".to_string(),
                "--".to_string(),
                resolved_term.to_string_lossy().to_string(),
            ];
            args.extend(xte_args);
            return Ok((uwsm.to_path_buf(), args));
        }
        return Ok((resolved_term, xte_args));
    }

    let mut args = Vec::new();
    if let Some((harness_bin, harness_args)) = command {
        args.push("-e".to_string());
        args.push(harness_bin.to_string_lossy().to_string());
        args.extend(harness_args.iter().cloned());
    }
    Ok((resolved_term, args))
}

/// Wraps a harness executable + validated args inside `uwsm-app -t service -- xdg-terminal-exec`
/// (preferred), direct `xdg-terminal-exec` when `uwsm-app` is unavailable, or `$TERMINAL -e`.
///
/// Strictly argv-only (never `sh -c`) and never invokes `omarchy-launch-terminal`.
pub(crate) fn build_terminal_wrapper_command(
    uwsm_app_bin: Option<&Path>,
    xdg_terminal_exec_bin: Option<&Path>,
    terminal_env: Option<&str>,
    harness_bin: &Path,
    harness_args: &[String],
    workdir: Option<&Path>,
) -> Result<(PathBuf, Vec<String>), HarnessError> {
    build_terminal_command(
        uwsm_app_bin,
        xdg_terminal_exec_bin,
        terminal_env,
        Some((harness_bin, harness_args)),
        workdir,
    )
}

/// Builds a detached interactive shell terminal command in `workdir` using
/// `uwsm-app -t service -- xdg-terminal-exec --dir=<workdir>/` (or `xdg-terminal-exec` / `$TERMINAL`).
pub fn build_plain_terminal_command(
    uwsm_app_bin: Option<&Path>,
    xdg_terminal_exec_bin: Option<&Path>,
    terminal_env: Option<&str>,
    workdir: Option<&Path>,
) -> Result<(PathBuf, Vec<String>), HarnessError> {
    build_terminal_command(
        uwsm_app_bin,
        xdg_terminal_exec_bin,
        terminal_env,
        None,
        workdir,
    )
}

/// Launches a detached interactive shell terminal in `workdir` using the default [`SandboxConfig`]
/// (used as a fallback when a job has no `conversation_id` yet or its harness session cannot be
/// resumed).
pub fn open_plain_terminal(workdir: Option<&Path>) -> Result<(), HarnessError> {
    open_plain_terminal_with_config(workdir, &SandboxConfig::default())
}

/// Launches a detached interactive shell terminal in `workdir`, scrubbing secrets according to
/// `orcad`-owned `sandbox_config` (including any custom `[jobs].agy_gemini_api_key_env`).
pub fn open_plain_terminal_with_config(
    workdir: Option<&Path>,
    sandbox_config: &SandboxConfig,
) -> Result<(), HarnessError> {
    let uwsm_bin = resolve_uwsm_app_bin(None);
    let xte_bin = resolve_xdg_terminal_exec_bin(None);
    let terminal_env = std::env::var("TERMINAL").ok();
    let (program, args) = build_plain_terminal_command(
        uwsm_bin.as_deref(),
        xte_bin.as_deref(),
        terminal_env.as_deref(),
        workdir,
    )?;
    spawn_detached_for_harness(&program, &args, workdir, None, sandbox_config)
}

/// Spawns a detached terminal process in its own process group with null stdio and
/// `kill_on_drop(false)` so the terminal outlives `orcad`, enforcing the exact `orcad`-owned
/// [`SandboxConfig`] credential policy while unconditionally scrubbing `GOOGLE_API_KEY`,
/// `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`, `ORCA_*`, any dedicated `agy_gemini_api_key_env`
/// variable, and any configured `extra_scrub_env_vars`.
pub(crate) fn spawn_detached_for_harness(
    program: &Path,
    args: &[String],
    workdir: Option<&Path>,
    harness: Option<sandbox::HarnessKind>,
    sandbox_config: &SandboxConfig,
) -> Result<(), HarnessError> {
    use std::process::Stdio;

    sandbox_config.validate()?;

    debug!(
        program = %program.display(),
        workdir = ?workdir.map(Path::display),
        argc = args.len(),
        "spawning detached interactive terminal"
    );

    if tokio::runtime::Handle::try_current().is_ok() {
        let mut cmd = tokio::process::Command::new(program);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(false);
        sandbox::scrub_child_env_for_harness(&mut cmd, harness, sandbox_config);
        if let Some(dir) = workdir {
            cmd.current_dir(dir);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.as_std_mut().process_group(0);
        }
        let _child = cmd.spawn().map_err(|e| {
            warn!(
                program = %program.display(),
                workdir = ?workdir.map(Path::display),
                error = %e,
                "failed to spawn detached terminal"
            );
            HarnessError::SpawnFailed(format!(
                "failed to launch terminal '{}': {e}",
                program.display()
            ))
        })?;
        Ok(())
    } else {
        let mut cmd = std::process::Command::new(program);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        sandbox::scrub_std_child_env_for_harness(&mut cmd, harness, sandbox_config);
        if let Some(dir) = workdir {
            cmd.current_dir(dir);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        let _child = cmd.spawn().map_err(|e| {
            warn!(
                program = %program.display(),
                workdir = ?workdir.map(Path::display),
                error = %e,
                "failed to spawn detached terminal"
            );
            HarnessError::SpawnFailed(format!(
                "failed to launch terminal '{}': {e}",
                program.display()
            ))
        })?;
        Ok(())
    }
}

/// Awaits `stderr_task` up to `wait`, aborting it if a detached grandchild keeps stderr open.
pub(crate) async fn collect_stderr_bounded(
    mut stderr_task: tokio::task::JoinHandle<String>,
    wait: Duration,
) -> String {
    match tokio::time::timeout(wait, &mut stderr_task).await {
        Ok(Ok(s)) => s,
        Ok(Err(_)) => String::new(),
        Err(_) => {
            stderr_task.abort();
            String::new()
        }
    }
}

#[cfg(unix)]
pub(crate) mod sys {
    pub const SIGTERM: i32 = 15;
    pub const SIGKILL: i32 = 9;

    extern "C" {
        pub fn kill(pid: i32, sig: i32) -> i32;
    }
}

/// Terminates the entire POSIX process group (`-pgid`) created by `process_group(0)`:
/// sends `SIGTERM`, waits up to `grace` for graceful exit, then escalates to `SIGKILL` and reaps.
pub(crate) async fn terminate_process_group(
    child: &mut tokio::process::Child,
    pid: Option<u32>,
    grace: Duration,
) {
    #[cfg(unix)]
    if let Some(raw_pid) = pid {
        if let Ok(pgid) = i32::try_from(raw_pid) {
            if pgid > 0 {
                // SAFETY: `pgid` is the positive process group ID we spawned with `process_group(0)`.
                unsafe {
                    sys::kill(-pgid, sys::SIGTERM);
                }
            }
        }
    }

    if tokio::time::timeout(grace, child.wait()).await.is_ok() {
        return;
    }

    #[cfg(unix)]
    if let Some(raw_pid) = pid {
        if let Ok(pgid) = i32::try_from(raw_pid) {
            if pgid > 0 {
                // SAFETY: `pgid` is the positive process group ID we spawned with `process_group(0)`.
                unsafe {
                    sys::kill(-pgid, sys::SIGKILL);
                }
            }
        }
    }

    let _ = child.start_kill();
    let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
}

/// Returns the last 2 path components (e.g. `src/main.rs`) for crisp drawer progress lines.
pub(crate) fn short_display_path(raw: &str) -> String {
    let parts: Vec<&str> = raw.split('/').filter(|seg| !seg.is_empty()).collect();
    match parts.len() {
        0 => raw.to_string(),
        1 => parts[0].to_string(),
        n => format!("{}/{}", parts[n - 2], parts[n - 1]),
    }
}

/// Formats a tool invocation from Claude/Codex into a concise, human-readable progress label.
pub(crate) fn format_generic_tool_step(
    tool_name: &str,
    params: Option<&serde_json::Value>,
) -> String {
    use serde_json::Value;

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
        "read" | "view_file" | "read_file" => {
            match get_str(&["file_path", "path", "Path", "TargetFile"]) {
                Some(p) => format!("Reading {}", short_display_path(&p)),
                None => "Reading file".to_string(),
            }
        }
        "write" | "write_file" => match get_str(&["file_path", "path", "Path", "TargetFile"]) {
            Some(p) => format!("Writing {}", short_display_path(&p)),
            None => "Writing file".to_string(),
        },
        "edit" | "multiedit" | "edit_file" | "notebookedit" | "file_change" => {
            match get_str(&["file_path", "path", "Path", "notebook_path"]) {
                Some(p) => format!("Editing {}", short_display_path(&p)),
                None => "Editing file".to_string(),
            }
        }
        "bash" | "run_command" | "command_execution" | "shell" => {
            match get_str(&["command", "CommandLine", "cmd"]) {
                Some(cmd) => format!("Running {}", truncate_chars(&cmd, 64)),
                None => "Running command".to_string(),
            }
        }
        "grep" | "grep_search" => match get_str(&["pattern", "query", "Query"]) {
            Some(q) => format!("Searching {}", truncate_chars(&q, 50)),
            None => "Searching codebase".to_string(),
        },
        "glob" | "find_by_name" => match get_str(&["pattern", "Pattern"]) {
            Some(pat) => format!("Finding {}", truncate_chars(&pat, 50)),
            None => "Finding files".to_string(),
        },
        "ls" | "list_dir" => match get_str(&["path", "DirectoryPath", "Path"]) {
            Some(d) => format!("Listing {}", short_display_path(&d)),
            None => "Listing directory".to_string(),
        },
        "websearch" | "web_search" | "search_web" => match get_str(&["query", "Query"]) {
            Some(q) => format!("Searching web: {}", truncate_chars(&q, 48)),
            None => "Searching web".to_string(),
        },
        "webfetch" | "web_fetch" => "Reading web page".to_string(),
        "askuserquestion" | "ask_permission" | "ask_question" => {
            "Blocked — open in terminal to approve".to_string()
        }
        other => format!("Running {other}"),
    };

    truncate_chars(&raw, MAX_STEP_LABEL_CHARS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversation_id_validation_accepts_uuids_and_rejects_injection() {
        assert_eq!(
            validate_conversation_id("2a23f265-c68e-4602-b07e-4e9c6a5216e0").unwrap(),
            "2a23f265-c68e-4602-b07e-4e9c6a5216e0"
        );
        assert_eq!(validate_conversation_id("conv_1234").unwrap(), "conv_1234");
        assert!(validate_conversation_id("abc").is_err());
        assert!(validate_conversation_id(&"a".repeat(129)).is_err());
        assert!(validate_conversation_id("-flag").is_err());
        assert!(validate_conversation_id("--resume").is_err());
        assert!(validate_conversation_id("abc; rm -rf /").is_err());
        assert!(validate_conversation_id("abc/def").is_err());
        assert!(validate_conversation_id("abc def").is_err());
        assert!(validate_conversation_id("abc\ndef").is_err());
    }

    #[test]
    fn summarize_response_strips_markdown_links_and_keeps_one_sentence() {
        let raw = "Found 12 `.rs` files in [src/main.rs](file:///home/orca/Work/orca/src/main.rs) and [Cargo.toml](file:///home/orca/Work/orca/Cargo.toml). Second sentence should be omitted.";
        let summary = summarize_response(raw, MAX_SUMMARY_CHARS);
        assert_eq!(
            summary,
            "Found 12 .rs files in src/main.rs and Cargo.toml."
        );
    }

    #[test]
    fn truncate_utf8_bytes_respects_multibyte_boundaries() {
        let s = "hello — world 🚀";
        let cut = truncate_utf8_bytes(s, 10);
        assert!(cut.len() <= 10);
        assert!(std::str::from_utf8(cut.as_bytes()).is_ok());
    }

    #[test]
    fn push_bounded_step_deduplicates_and_caps_at_max() {
        let mut steps = Vec::new();
        assert!(push_bounded_step(&mut steps, "Thinking...", 3).is_some());
        assert!(push_bounded_step(&mut steps, "Thinking...", 3).is_none());
        assert!(push_bounded_step(&mut steps, "Reading a.rs", 3).is_some());
        assert!(push_bounded_step(&mut steps, "Reading b.rs", 3).is_some());
        assert!(push_bounded_step(&mut steps, "Running cargo test", 3).is_some());
        assert_eq!(steps.len(), 3);
        assert_eq!(steps[0].label, "Reading a.rs");
        assert_eq!(steps[2].label, "Running cargo test");
    }

    #[test]
    fn terminal_wrapper_prefers_uwsm_and_xdg_terminal_exec_and_falls_back_cleanly() {
        let flags = vec![
            "--sandbox".to_string(),
            "--mode".to_string(),
            "plan".to_string(),
            "--resume".to_string(),
            "conv-1234".to_string(),
        ];

        // 1. uwsm-app -t service + xdg-terminal-exec (preferred on Omarchy Wayland)
        let (prog, args) = build_terminal_wrapper_command(
            Some(Path::new("/usr/bin/uwsm-app")),
            Some(Path::new("/usr/bin/xdg-terminal-exec")),
            Some("foot"),
            Path::new("/usr/local/bin/agy"),
            &flags,
            Some(Path::new("/home/orca/Work/orca")),
        )
        .unwrap();
        assert_eq!(prog, PathBuf::from("/usr/bin/uwsm-app"));
        assert_eq!(
            args,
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
                "conv-1234",
            ]
        );

        // 2. Direct xdg-terminal-exec when uwsm-app is absent
        let (prog2, args2) = build_terminal_wrapper_command(
            None,
            Some(Path::new("/usr/bin/xdg-terminal-exec")),
            Some("foot"),
            Path::new("/usr/local/bin/agy"),
            &flags,
            Some(Path::new("/home/orca/Work/orca")),
        )
        .unwrap();
        assert_eq!(prog2, PathBuf::from("/usr/bin/xdg-terminal-exec"));
        assert_eq!(
            args2,
            vec![
                "--dir=/home/orca/Work/orca/",
                "--",
                "/usr/local/bin/agy",
                "--sandbox",
                "--mode",
                "plan",
                "--resume",
                "conv-1234",
            ]
        );

        // 3. Plain interactive terminal fallback in workdir (no harness command)
        let (plain_prog, plain_args) = build_plain_terminal_command(
            Some(Path::new("/usr/bin/uwsm-app")),
            Some(Path::new("/usr/bin/xdg-terminal-exec")),
            None,
            Some(Path::new("/home/orca/Work/orca")),
        )
        .unwrap();
        assert_eq!(plain_prog, PathBuf::from("/usr/bin/uwsm-app"));
        assert_eq!(
            plain_args,
            vec![
                "-t",
                "service",
                "--",
                "/usr/bin/xdg-terminal-exec",
                "--dir=/home/orca/Work/orca/",
            ]
        );

        // 4. Generic $TERMINAL fallback when xdg-terminal-exec is unavailable
        let (term_prog, term_args) = build_terminal_wrapper_command(
            None,
            None,
            Some("/usr/bin/true"),
            Path::new("/usr/local/bin/agy"),
            &flags,
            Some(Path::new("/home/orca/Work/orca")),
        )
        .unwrap();
        assert_eq!(term_prog, PathBuf::from("/usr/bin/true"));
        assert_eq!(
            term_args,
            vec![
                "-e",
                "/usr/local/bin/agy",
                "--sandbox",
                "--mode",
                "plan",
                "--resume",
                "conv-1234",
            ]
        );

        let (plain_term_prog, plain_term_args) = build_plain_terminal_command(
            None,
            None,
            Some("/usr/bin/true"),
            Some(Path::new("/home/orca/Work/orca")),
        )
        .unwrap();
        assert_eq!(plain_term_prog, PathBuf::from("/usr/bin/true"));
        assert!(plain_term_args.is_empty());

        // 5. Missing both xdg-terminal-exec and $TERMINAL returns Unavailable
        let err = build_plain_terminal_command(None, None, None, None).unwrap_err();
        assert!(matches!(err, HarnessError::Unavailable(_)));
    }

    /// K24 & K27 regression: `uwsm-app` always receives `-t service` (escaping `orcad.service`'s
    /// `NoNewPrivileges=true` so interactive `sudo` works) and `--dir=<path>/` always appends a
    /// trailing `/` so `xdg-terminal-exec`'s `IFS='=' read` never strips trailing `=` characters.
    #[test]
    fn terminal_launch_uses_uwsm_service_type_and_preserves_trailing_equals_in_dir() {
        assert_eq!(
            format_xdg_terminal_dir_arg(Path::new("/tmp/project=")),
            Some("--dir=/tmp/project=/".to_string())
        );
        assert_eq!(
            format_xdg_terminal_dir_arg(Path::new("/tmp/project==")),
            Some("--dir=/tmp/project==/".to_string())
        );
        assert_eq!(
            format_xdg_terminal_dir_arg(Path::new("/tmp/already/")),
            Some("--dir=/tmp/already/".to_string())
        );
        assert_eq!(
            format_xdg_terminal_dir_arg(Path::new("/")),
            Some("--dir=/".to_string())
        );
        assert_eq!(format_xdg_terminal_dir_arg(Path::new("")), None);

        let (plain_prog, plain_args) = build_plain_terminal_command(
            Some(Path::new("/usr/bin/uwsm-app")),
            Some(Path::new("/usr/bin/xdg-terminal-exec")),
            None,
            Some(Path::new("/tmp/project=")),
        )
        .unwrap();
        assert_eq!(plain_prog, PathBuf::from("/usr/bin/uwsm-app"));
        assert_eq!(
            plain_args,
            vec![
                "-t",
                "service",
                "--",
                "/usr/bin/xdg-terminal-exec",
                "--dir=/tmp/project=/",
            ]
        );

        let (wrap_prog, wrap_args) = build_terminal_wrapper_command(
            Some(Path::new("/usr/bin/uwsm-app")),
            Some(Path::new("/usr/bin/xdg-terminal-exec")),
            None,
            Path::new("/usr/local/bin/agy"),
            &["--sandbox".to_string()],
            Some(Path::new("/tmp/project=")),
        )
        .unwrap();
        assert_eq!(wrap_prog, PathBuf::from("/usr/bin/uwsm-app"));
        assert_eq!(
            wrap_args,
            vec![
                "-t",
                "service",
                "--",
                "/usr/bin/xdg-terminal-exec",
                "--dir=/tmp/project=/",
                "--",
                "/usr/local/bin/agy",
                "--sandbox",
            ]
        );
    }

    #[cfg(unix)]
    #[test]
    fn detached_plain_terminal_scrubs_custom_agy_gemini_api_key_env() {
        use std::os::unix::fs::PermissionsExt;

        struct ScopedEnv(&'static str, Option<std::ffi::OsString>);
        impl ScopedEnv {
            fn set(key: &'static str, val: &str) -> Self {
                let prev = std::env::var_os(key);
                std::env::set_var(key, val);
                Self(key, prev)
            }
        }
        impl Drop for ScopedEnv {
            fn drop(&mut self) {
                match self.1.take() {
                    Some(v) => std::env::set_var(self.0, v),
                    None => std::env::remove_var(self.0),
                }
            }
        }

        let tmp =
            std::env::temp_dir().join(format!("orca-plain-term-scrub-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let env_dump = tmp.join("env.txt");
        let done_flag = tmp.join("done");
        let script = tmp.join("fake-term.sh");
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\n/usr/bin/env > \"{}\" && : > \"{}\"\n",
                env_dump.display(),
                done_flag.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

        let cfg = SandboxConfig {
            agy_pass_gemini_api_key: true,
            agy_gemini_api_key_env: Some("CUSTOM_PLAIN_TERM_AGY_KEY".to_string()),
            claude_pass_anthropic_api_key: true,
            codex_pass_openai_api_key: true,
            extra_scrub_env_vars: vec!["CUSTOM_PLAIN_TERM_BRAIN_KEY".to_string()],
            isolate_worker_loopback: true,
        };

        let spawn_res = {
            let _env_lock = sandbox::ENV_TEST_LOCK.lock().unwrap();
            let _orca = ScopedEnv::set("ORCA_PLAIN_TERM_SECRET", "plain-term-orca-secret");
            let _custom = ScopedEnv::set("CUSTOM_PLAIN_TERM_AGY_KEY", "plain-term-custom-secret");
            let _anthropic = ScopedEnv::set("ANTHROPIC_API_KEY", "plain-term-anthropic-secret");
            let _openai = ScopedEnv::set("OPENAI_API_KEY", "plain-term-openai-secret");
            let _openrouter = ScopedEnv::set("OPENROUTER_API_KEY", "plain-term-openrouter-secret");
            let _ollama = ScopedEnv::set("OLLAMA_API_KEY", "plain-term-ollama-secret");
            let _extra = ScopedEnv::set("CUSTOM_PLAIN_TERM_BRAIN_KEY", "plain-term-brain-secret");
            spawn_detached_for_harness(&script, &[], Some(&tmp), None, &cfg)
        };

        spawn_res.unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !done_flag.exists() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(done_flag.exists(), "fake terminal script did not complete");
        let dumped = std::fs::read_to_string(&env_dump).unwrap();
        assert!(!dumped.contains("GEMINI_API_KEY="));
        assert!(!dumped.contains("GOOGLE_API_KEY="));
        assert!(!dumped.contains("ANTHROPIC_API_KEY="));
        assert!(!dumped.contains("OPENAI_API_KEY="));
        assert!(!dumped.contains("OPENROUTER_API_KEY="));
        assert!(!dumped.contains("OLLAMA_API_KEY="));
        assert!(!dumped.contains("ORCA_PLAIN_TERM_SECRET="));
        assert!(!dumped.contains("CUSTOM_PLAIN_TERM_AGY_KEY="));
        assert!(!dumped.contains("CUSTOM_PLAIN_TERM_BRAIN_KEY="));
        assert!(!dumped.contains("plain-term-custom-secret"));
        assert!(!dumped.contains("plain-term-anthropic-secret"));
        assert!(!dumped.contains("plain-term-openai-secret"));
        assert!(!dumped.contains("plain-term-openrouter-secret"));
        assert!(!dumped.contains("plain-term-ollama-secret"));
        assert!(!dumped.contains("plain-term-brain-secret"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
