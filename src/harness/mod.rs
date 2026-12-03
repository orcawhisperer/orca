//! Pluggable agency harness abstraction for Orca async background jobs.
//!
//! Supports Antigravity CLI (`agy`), Claude Code (`claude`), and OpenAI Codex CLI (`codex`)
//! behind the uniform [`HarnessAdapter`] trait with strict sandbox and flag invariants.

pub mod agy;
pub mod claude;
pub mod codex;
pub(crate) mod runner;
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
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt};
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

/// Maximum byte length buffered for a single stdout line from a harness subprocess (1 MiB).
pub const MAX_HARNESS_LINE_BYTES: usize = 1024 * 1024;

/// Error type returned by pluggable [`HarnessAdapter`] implementations.
#[derive(Debug, Error)]
pub enum HarnessError {
    #[error("harness unavailable: {0}")]
    Unavailable(String),
    #[error("worker sandbox unavailable: {0}")]
    SandboxUnavailable(String),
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
pub fn push_bounded_step(
    steps: &mut Vec<JobStep>,
    label: &str,
    max_steps: usize,
) -> Option<JobStep> {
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

pub(crate) use crate::fs_safe::{find_in_path, is_executable_file};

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
    for candidate in [
        "/usr/bin/xdg-terminal-exec",
        "/usr/local/bin/xdg-terminal-exec",
    ] {
        let p = PathBuf::from(candidate);
        if is_executable_file(&p) {
            return Some(p);
        }
    }
    None
}

/// Resolves all executable candidate binary paths for `harness` across absolute `$PATH` entries
/// and standard mise/local/system install locations (matching the adapter `resolve_bin` lookup
/// rules, deduplicated in lookup order).
pub fn resolve_allowed_harness_binaries(harness: sandbox::HarnessKind) -> Vec<PathBuf> {
    let path_var = std::env::var_os("PATH");
    let home_dir = std::env::var_os("HOME").map(PathBuf::from);
    resolve_allowed_harness_binaries_with_env(harness, path_var.as_deref(), home_dir.as_deref())
}

/// Deterministic helper for [`resolve_allowed_harness_binaries`] taking explicit `PATH` and `HOME`
/// values (used by unit tests without mutating global environment state).
pub fn resolve_allowed_harness_binaries_with_env(
    harness: sandbox::HarnessKind,
    path_var: Option<&std::ffi::OsStr>,
    home_dir: Option<&Path>,
) -> Vec<PathBuf> {
    let bin_name = harness.as_str();
    let mut candidates: Vec<PathBuf> = Vec::new();
    let mut push_if_exec_unique = |candidate: PathBuf| {
        if candidate.is_absolute()
            && is_executable_file(&candidate)
            && !candidates.contains(&candidate)
        {
            candidates.push(candidate);
        }
    };

    if let Some(raw_path) = path_var {
        for dir in std::env::split_paths(raw_path) {
            if dir.is_absolute() {
                push_if_exec_unique(dir.join(bin_name));
            }
        }
    }

    if let Some(h) = home_dir.filter(|p| p.is_absolute()) {
        match harness {
            sandbox::HarnessKind::Agy => {
                push_if_exec_unique(
                    h.join(".local")
                        .join("share")
                        .join("mise")
                        .join("installs")
                        .join("antigravity-cli")
                        .join("latest")
                        .join("agy"),
                );
                push_if_exec_unique(
                    h.join(".local")
                        .join("share")
                        .join("mise")
                        .join("shims")
                        .join("agy"),
                );
                push_if_exec_unique(h.join(".local").join("bin").join("agy"));
            }
            sandbox::HarnessKind::Claude => {
                push_if_exec_unique(
                    h.join(".local")
                        .join("share")
                        .join("mise")
                        .join("installs")
                        .join("claude")
                        .join("latest")
                        .join("claude"),
                );
                push_if_exec_unique(
                    h.join(".local")
                        .join("share")
                        .join("mise")
                        .join("shims")
                        .join("claude"),
                );
                push_if_exec_unique(
                    h.join(".local")
                        .join("share")
                        .join("mise")
                        .join("command-wrappers")
                        .join("bin")
                        .join("claude"),
                );
                push_if_exec_unique(h.join(".local").join("bin").join("claude"));
            }
            sandbox::HarnessKind::Codex => {
                push_if_exec_unique(
                    h.join(".local")
                        .join("share")
                        .join("mise")
                        .join("installs")
                        .join("codex")
                        .join("latest")
                        .join("bin")
                        .join("codex"),
                );
                push_if_exec_unique(
                    h.join(".local")
                        .join("share")
                        .join("mise")
                        .join("installs")
                        .join("codex")
                        .join("latest")
                        .join("codex"),
                );
                push_if_exec_unique(
                    h.join(".local")
                        .join("share")
                        .join("mise")
                        .join("shims")
                        .join("codex"),
                );
                push_if_exec_unique(
                    h.join(".local")
                        .join("share")
                        .join("mise")
                        .join("command-wrappers")
                        .join("bin")
                        .join("codex"),
                );
                push_if_exec_unique(h.join(".local").join("bin").join("codex"));
            }
        }
    }

    push_if_exec_unique(PathBuf::from("/usr/local/bin").join(bin_name));
    push_if_exec_unique(PathBuf::from("/usr/bin").join(bin_name));

    candidates
}

/// Resolves the `orca-ctl` binary used to wrap interactive harness terminal launches via
/// `orca-ctl exec-session --harness <kind> -- <harness_bin> <args...>`.
///
/// Lookup order:
/// 1. Explicit override (when provided)
/// 2. Sibling binary next to the current executable (`current_exe().parent()/orca-ctl`)
/// 3. `~/.local/bin/orca-ctl`
/// 4. `orca-ctl` on `$PATH`
pub fn resolve_orca_ctl_bin(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return is_executable_file(p).then(|| p.to_path_buf());
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            let sibling = parent.join("orca-ctl");
            if is_executable_file(&sibling) {
                return Some(sibling);
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        let local_bin = home.join(".local").join("bin").join("orca-ctl");
        if is_executable_file(&local_bin) {
            return Some(local_bin);
        }
    }
    find_in_path("orca-ctl")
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

/// Resolved desktop terminal launcher binaries and `$TERMINAL` override.
#[derive(Debug, Clone, Copy, Default)]
pub struct TerminalLauncherEnv<'a> {
    pub uwsm_app_bin: Option<&'a Path>,
    pub xdg_terminal_exec_bin: Option<&'a Path>,
    pub terminal_env: Option<&'a str>,
}

/// Wraps a harness executable + validated args inside `uwsm-app -t service -- xdg-terminal-exec`
/// (preferred), direct `xdg-terminal-exec` when `uwsm-app` is unavailable, or `$TERMINAL -e`.
///
/// When both `orca_ctl_bin` and `harness_kind` are `Some(...)`, wraps the harness invocation via
/// `<orca_ctl_bin> exec-session --harness <kind> -- <harness_bin> <harness_args...>` so transient
/// `systemd --user` terminal services can load opted-in harness credentials strictly in memory
/// (never on argv) and keep the terminal open on non-zero exit so errors remain readable.
///
/// Strictly argv-only (never `sh -c`) and never invokes `omarchy-launch-terminal`.
pub fn build_terminal_wrapper_command_with_ctl(
    launcher: TerminalLauncherEnv<'_>,
    harness_bin: &Path,
    harness_args: &[String],
    workdir: Option<&Path>,
    orca_ctl_bin: Option<&Path>,
    harness_kind: Option<sandbox::HarnessKind>,
) -> Result<(PathBuf, Vec<String>), HarnessError> {
    if let (Some(ctl_bin), Some(kind)) = (orca_ctl_bin, harness_kind) {
        let mut wrapped_args = Vec::with_capacity(5 + harness_args.len());
        wrapped_args.push("exec-session".to_string());
        wrapped_args.push("--harness".to_string());
        wrapped_args.push(kind.as_str().to_string());
        wrapped_args.push("--".to_string());
        wrapped_args.push(harness_bin.to_string_lossy().to_string());
        wrapped_args.extend(harness_args.iter().cloned());
        return build_terminal_command(
            launcher.uwsm_app_bin,
            launcher.xdg_terminal_exec_bin,
            launcher.terminal_env,
            Some((ctl_bin, &wrapped_args)),
            workdir,
        );
    }

    build_terminal_command(
        launcher.uwsm_app_bin,
        launcher.xdg_terminal_exec_bin,
        launcher.terminal_env,
        Some((harness_bin, harness_args)),
        workdir,
    )
}

/// Wraps a harness executable + validated args inside `uwsm-app -t service -- xdg-terminal-exec`
/// (preferred), direct `xdg-terminal-exec` when `uwsm-app` is unavailable, or `$TERMINAL -e`.
///
/// Strictly argv-only (never `sh -c`) and never invokes `omarchy-launch-terminal`.
pub fn build_terminal_wrapper_command(
    uwsm_app_bin: Option<&Path>,
    xdg_terminal_exec_bin: Option<&Path>,
    terminal_env: Option<&str>,
    harness_bin: &Path,
    harness_args: &[String],
    workdir: Option<&Path>,
) -> Result<(PathBuf, Vec<String>), HarnessError> {
    build_terminal_wrapper_command_with_ctl(
        TerminalLauncherEnv {
            uwsm_app_bin,
            xdg_terminal_exec_bin,
            terminal_env,
        },
        harness_bin,
        harness_args,
        workdir,
        None,
        None,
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

fn non_empty_ambient_env(name: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(name)
        .filter(|v| !v.is_empty() && v.to_str().is_none_or(|s| !s.trim().is_empty()))
}

fn opted_in_interactive_harness_env(
    harness: Option<sandbox::HarnessKind>,
    sandbox_config: &SandboxConfig,
) -> Option<(&'static str, std::ffi::OsString)> {
    match harness? {
        sandbox::HarnessKind::Agy => {
            if let Some(dedicated) = sandbox_config.validated_agy_gemini_api_key_env() {
                non_empty_ambient_env(dedicated).map(|v| ("GEMINI_API_KEY", v))
            } else if sandbox_config.agy_pass_gemini_api_key {
                non_empty_ambient_env("GEMINI_API_KEY").map(|v| ("GEMINI_API_KEY", v))
            } else {
                None
            }
        }
        sandbox::HarnessKind::Claude if sandbox_config.claude_pass_anthropic_api_key => {
            non_empty_ambient_env("ANTHROPIC_API_KEY").map(|v| ("ANTHROPIC_API_KEY", v))
        }
        sandbox::HarnessKind::Codex if sandbox_config.codex_pass_openai_api_key => {
            non_empty_ambient_env("OPENAI_API_KEY").map(|v| ("OPENAI_API_KEY", v))
        }
        _ => None,
    }
}

/// Spawns a detached interactive terminal process in its own process group with null stdio and
/// `kill_on_drop(false)` so the terminal outlives `orcad`.
///
/// Always constructs the child via [`crate::proc::tokio_command`] / [`crate::proc::std_command`]
/// and scrubs Orca provider API keys, `ORCA_*`, any dedicated `agy_gemini_api_key_env` variable,
/// any configured `extra_scrub_env_vars`, and daemon-registered extra scrubbed env vars while
/// preserving interactive user session variables (`SSH_AUTH_SOCK`, `GH_TOKEN`, `GITHUB_TOKEN`,
/// `WAYLAND_DISPLAY`, `XDG_*`). When `harness` is `Some(...)`, re-injects ONLY that harness's
/// explicitly opted-in API key from the ambient process environment.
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

    let opted_in_passthrough = opted_in_interactive_harness_env(harness, sandbox_config);

    if tokio::runtime::Handle::try_current().is_ok() {
        let mut cmd = crate::proc::tokio_command(program);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(false);
        sandbox::scrub_child_env_for_harness(&mut cmd, None, sandbox_config);
        if let Some((key, val)) = opted_in_passthrough {
            cmd.env(key, val);
        }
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
        let mut cmd = crate::proc::std_command(program);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        sandbox::scrub_std_child_env_for_harness(&mut cmd, None, sandbox_config);
        if let Some((key, val)) = opted_in_passthrough {
            cmd.env(key, val);
        }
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

/// Outcome of reading a single newline-delimited stdout line with a strict memory cap.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum BoundedLine {
    /// Complete line (trailing `\n` and optional `\r` stripped) within `max_bytes`.
    Line(String),
    /// Line exceeded `max_bytes` and was drained to the next `\n` (or EOF) without OOM.
    Truncated { bytes_discarded: usize },
    /// Reached EOF with no remaining bytes.
    Eof,
}

/// Reads a single newline-delimited line from `reader` capped strictly at `max_bytes`.
///
/// Strips trailing `\n` and optional preceding `\r`. When a line exceeds `max_bytes`, drops the
/// partial buffer immediately and drains the rest of the line through the next `\n` (or EOF)
/// without allocating, returning [`BoundedLine::Truncated`] so callers avoid both OOM and stdout
/// pipe deadlocks while continuing cleanly to subsequent lines.
pub(crate) async fn read_bounded_line<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> std::io::Result<BoundedLine> {
    let mut buf: Vec<u8> = Vec::new();
    let mut discarding = false;
    let mut discarded_bytes: usize = 0;

    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            if discarding {
                return Ok(BoundedLine::Truncated {
                    bytes_discarded: discarded_bytes,
                });
            }
            if buf.is_empty() {
                return Ok(BoundedLine::Eof);
            }
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
            let line = match String::from_utf8(buf) {
                Ok(s) => s,
                Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
            };
            return Ok(BoundedLine::Line(line));
        }

        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            if discarding {
                discarded_bytes = discarded_bytes.saturating_add(nl_pos + 1);
                reader.consume(nl_pos + 1);
                return Ok(BoundedLine::Truncated {
                    bytes_discarded: discarded_bytes,
                });
            }

            let content = &available[..nl_pos];
            let content_len = if content.last() == Some(&b'\r') {
                content.len() - 1
            } else {
                content.len()
            };
            let strip_buf_cr = content.is_empty() && buf.last() == Some(&b'\r');
            let effective_total = if strip_buf_cr {
                buf.len() - 1
            } else {
                buf.len().saturating_add(content_len)
            };

            if effective_total > max_bytes {
                let total = buf.len().saturating_add(nl_pos + 1);
                reader.consume(nl_pos + 1);
                return Ok(BoundedLine::Truncated {
                    bytes_discarded: total,
                });
            }

            if strip_buf_cr {
                buf.pop();
            } else {
                buf.extend_from_slice(&content[..content_len]);
            }
            reader.consume(nl_pos + 1);

            let line = match String::from_utf8(buf) {
                Ok(s) => s,
                Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
            };
            return Ok(BoundedLine::Line(line));
        }

        let chunk_len = available.len();
        if discarding {
            discarded_bytes = discarded_bytes.saturating_add(chunk_len);
            reader.consume(chunk_len);
            continue;
        }

        if buf.len().saturating_add(chunk_len) > max_bytes {
            discarding = true;
            discarded_bytes = buf.len().saturating_add(chunk_len);
            buf = Vec::new();
            reader.consume(chunk_len);
        } else {
            buf.extend_from_slice(available);
            reader.consume(chunk_len);
        }
    }
}

/// Drains a harness subprocess's stderr pipe concurrently (retaining at most `MAX_STDERR_BYTES`)
/// so the child can never deadlock on a full stderr pipe buffer.
pub(crate) fn spawn_bounded_stderr_drain(
    stderr: tokio::process::ChildStderr,
) -> tokio::task::JoinHandle<String> {
    tokio::spawn(async move {
        let mut reader = stderr;
        let mut buf = Vec::with_capacity(1024);
        let mut chunk = [0u8; 1024];
        loop {
            match reader.read(&mut chunk).await {
                Ok(0) => break,
                Ok(n) => {
                    if buf.len() < MAX_STDERR_BYTES {
                        let take = (MAX_STDERR_BYTES - buf.len()).min(n);
                        buf.extend_from_slice(&chunk[..take]);
                    }
                }
                Err(_) => break,
            }
        }
        String::from_utf8_lossy(&buf).trim().to_string()
    })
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
    pub const SIGKILL: i32 = crate::fs_safe::SIGKILL;

    /// Raw POSIX `kill(2)` wrapper backed by [`crate::fs_safe::kill_raw`].
    ///
    /// # Safety
    /// Caller must ensure `pid` / process group `-pgid` targets an owned subprocess rather than
    /// unrelated processes or PID `0` / `-1`.
    pub unsafe fn kill(pid: i32, sig: i32) -> i32 {
        crate::fs_safe::kill_raw(pid, sig)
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
                let _ = crate::fs_safe::signal_process_group(pgid, crate::fs_safe::SIGTERM);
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
                let _ = crate::fs_safe::signal_process_group(pgid, crate::fs_safe::SIGKILL);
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
        assert_eq!(summary, "Found 12 .rs files in src/main.rs and Cargo.toml.");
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
            crate::proc::register_extra_scrubbed_env_var("CUSTOM_PLAIN_TERM_PROC_REG_KEY");
            let _orca = ScopedEnv::set("ORCA_PLAIN_TERM_SECRET", "plain-term-orca-secret");
            let _custom = ScopedEnv::set("CUSTOM_PLAIN_TERM_AGY_KEY", "plain-term-custom-secret");
            let _anthropic = ScopedEnv::set("ANTHROPIC_API_KEY", "plain-term-anthropic-secret");
            let _openai = ScopedEnv::set("OPENAI_API_KEY", "plain-term-openai-secret");
            let _openrouter = ScopedEnv::set("OPENROUTER_API_KEY", "plain-term-openrouter-secret");
            let _ollama = ScopedEnv::set("OLLAMA_API_KEY", "plain-term-ollama-secret");
            let _extra = ScopedEnv::set("CUSTOM_PLAIN_TERM_BRAIN_KEY", "plain-term-brain-secret");
            let _proc_reg = ScopedEnv::set(
                "CUSTOM_PLAIN_TERM_PROC_REG_KEY",
                "plain-term-proc-registered-secret",
            );
            let _ssh = ScopedEnv::set("SSH_AUTH_SOCK", "/tmp/plain-term-ssh.sock");
            let _gh = ScopedEnv::set("GH_TOKEN", "plain-term-interactive-gh-token");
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
        assert!(!dumped.contains("CUSTOM_PLAIN_TERM_PROC_REG_KEY="));
        assert!(!dumped.contains("plain-term-custom-secret"));
        assert!(!dumped.contains("plain-term-anthropic-secret"));
        assert!(!dumped.contains("plain-term-openai-secret"));
        assert!(!dumped.contains("plain-term-openrouter-secret"));
        assert!(!dumped.contains("plain-term-ollama-secret"));
        assert!(!dumped.contains("plain-term-brain-secret"));
        assert!(!dumped.contains("plain-term-proc-registered-secret"));
        assert!(dumped.contains("SSH_AUTH_SOCK=/tmp/plain-term-ssh.sock"));
        assert!(dumped.contains("GH_TOKEN=plain-term-interactive-gh-token"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[test]
    fn resolve_allowed_harness_binaries_ignores_relative_path_entries_and_finds_standard_bins() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = std::env::temp_dir().join(format!(
            "orca-allowed-harness-bins-{}",
            uuid::Uuid::new_v4()
        ));
        let path_bin_dir = tmp.join("path-bin");
        let fake_home = tmp.join("home");
        let mise_agy_dir = fake_home
            .join(".local")
            .join("share")
            .join("mise")
            .join("installs")
            .join("antigravity-cli")
            .join("latest");
        let local_bin_dir = fake_home.join(".local").join("bin");
        std::fs::create_dir_all(&path_bin_dir).unwrap();
        std::fs::create_dir_all(&mise_agy_dir).unwrap();
        std::fs::create_dir_all(&local_bin_dir).unwrap();

        let path_agy = path_bin_dir.join("agy");
        let mise_agy = mise_agy_dir.join("agy");
        let local_claude = local_bin_dir.join("claude");
        for bin in [&path_agy, &mise_agy, &local_claude] {
            std::fs::write(bin, "#!/bin/sh\nexit 0\n").unwrap();
            std::fs::set_permissions(bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        }

        let joined_path = std::env::join_paths([Path::new("."), path_bin_dir.as_path()]).unwrap();
        let agy_bins = resolve_allowed_harness_binaries_with_env(
            sandbox::HarnessKind::Agy,
            Some(joined_path.as_os_str()),
            Some(&fake_home),
        );
        assert!(agy_bins.contains(&path_agy));
        assert!(agy_bins.contains(&mise_agy));
        assert!(agy_bins.iter().all(|p| p.is_absolute()));

        let claude_bins = resolve_allowed_harness_binaries_with_env(
            sandbox::HarnessKind::Claude,
            Some(joined_path.as_os_str()),
            Some(&fake_home),
        );
        assert!(claude_bins.contains(&local_claude));
        assert!(!claude_bins.contains(&path_agy));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn read_bounded_line_caps_memory_drains_oversized_and_reads_next_line() {
        // Use a small BufReader capacity (16 bytes) to exercise multi-chunk buffering, split CRLF,
        // exact boundary reads, oversized line draining, lossy UTF-8, and EOF handling.
        let mut data = Vec::new();
        data.extend_from_slice(b"first line\n");
        data.extend_from_slice(b"second crlf line\r\n");
        data.extend_from_slice(b"1234567890123456\n"); // exact 16-byte limit
        data.extend_from_slice(&[b'x'; 200]); // oversized (200 bytes > 16)
        data.extend_from_slice(b"\n");
        data.extend_from_slice(b"after oversized\n");
        data.extend_from_slice(b"bad\xffutf8\n");
        data.extend_from_slice(b"tail without nl");

        let mut reader = tokio::io::BufReader::with_capacity(16, std::io::Cursor::new(data));
        assert_eq!(
            read_bounded_line(&mut reader, 16).await.unwrap(),
            BoundedLine::Line("first line".to_string())
        );
        assert_eq!(
            read_bounded_line(&mut reader, 16).await.unwrap(),
            BoundedLine::Line("second crlf line".to_string())
        );
        assert_eq!(
            read_bounded_line(&mut reader, 16).await.unwrap(),
            BoundedLine::Line("1234567890123456".to_string())
        );
        assert_eq!(
            read_bounded_line(&mut reader, 16).await.unwrap(),
            BoundedLine::Truncated {
                bytes_discarded: 201
            }
        );
        assert_eq!(
            read_bounded_line(&mut reader, 16).await.unwrap(),
            BoundedLine::Line("after oversized".to_string())
        );
        assert_eq!(
            read_bounded_line(&mut reader, 16).await.unwrap(),
            BoundedLine::Line("bad\u{fffd}utf8".to_string())
        );
        assert_eq!(
            read_bounded_line(&mut reader, 16).await.unwrap(),
            BoundedLine::Line("tail without nl".to_string())
        );
        assert_eq!(
            read_bounded_line(&mut reader, 16).await.unwrap(),
            BoundedLine::Eof
        );

        // Oversized line exceeding MAX_HARNESS_LINE_BYTES (1 MiB) followed by valid JSON line.
        let mut huge = vec![b'a'; MAX_HARNESS_LINE_BYTES + 4096];
        huge.push(b'\n');
        huge.extend_from_slice(b"{\"type\":\"result\"}\n");
        let mut huge_reader = tokio::io::BufReader::with_capacity(8192, std::io::Cursor::new(huge));
        assert_eq!(
            read_bounded_line(&mut huge_reader, MAX_HARNESS_LINE_BYTES)
                .await
                .unwrap(),
            BoundedLine::Truncated {
                bytes_discarded: MAX_HARNESS_LINE_BYTES + 4097
            }
        );
        assert_eq!(
            read_bounded_line(&mut huge_reader, MAX_HARNESS_LINE_BYTES)
                .await
                .unwrap(),
            BoundedLine::Line("{\"type\":\"result\"}".to_string())
        );
        assert_eq!(
            read_bounded_line(&mut huge_reader, MAX_HARNESS_LINE_BYTES)
                .await
                .unwrap(),
            BoundedLine::Eof
        );

        // Oversized line at EOF without a trailing newline.
        let eof_huge = vec![b'z'; 64];
        let mut eof_reader = tokio::io::BufReader::with_capacity(8, std::io::Cursor::new(eof_huge));
        assert_eq!(
            read_bounded_line(&mut eof_reader, 16).await.unwrap(),
            BoundedLine::Truncated {
                bytes_discarded: 64
            }
        );
        assert_eq!(
            read_bounded_line(&mut eof_reader, 16).await.unwrap(),
            BoundedLine::Eof
        );
    }

    #[test]
    fn terminal_wrapper_with_orca_ctl_uses_exec_session_without_secrets_on_argv() {
        let flags = vec![
            "--sandbox".to_string(),
            "--mode".to_string(),
            "plan".to_string(),
            "--resume".to_string(),
            "conv-1234".to_string(),
        ];

        // 1. uwsm-app -t service + xdg-terminal-exec + orca-ctl exec-session for agy.
        let (prog, args) = build_terminal_wrapper_command_with_ctl(
            TerminalLauncherEnv {
                uwsm_app_bin: Some(Path::new("/usr/bin/uwsm-app")),
                xdg_terminal_exec_bin: Some(Path::new("/usr/bin/xdg-terminal-exec")),
                terminal_env: Some("foot"),
            },
            Path::new("/usr/local/bin/agy"),
            &flags,
            Some(Path::new("/home/orca/Work/orca")),
            Some(Path::new("/home/orca/.local/bin/orca-ctl")),
            Some(sandbox::HarnessKind::Agy),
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
                "/home/orca/.local/bin/orca-ctl",
                "exec-session",
                "--harness",
                "agy",
                "--",
                "/usr/local/bin/agy",
                "--sandbox",
                "--mode",
                "plan",
                "--resume",
                "conv-1234",
            ]
        );
        // Zero `sh -c` and zero secret names or values on argv!
        assert!(!args
            .iter()
            .any(|a| a == "sh" || a == "-c" || a.contains("API_KEY")));

        // 2. Direct xdg-terminal-exec + orca-ctl exec-session for claude.
        let (prog_c, args_c) = build_terminal_wrapper_command_with_ctl(
            TerminalLauncherEnv {
                uwsm_app_bin: None,
                xdg_terminal_exec_bin: Some(Path::new("/usr/bin/xdg-terminal-exec")),
                terminal_env: None,
            },
            Path::new("/usr/local/bin/claude"),
            &["--resume".to_string(), "sess-5678".to_string()],
            Some(Path::new("/tmp/ws")),
            Some(Path::new("/home/orca/.local/bin/orca-ctl")),
            Some(sandbox::HarnessKind::Claude),
        )
        .unwrap();
        assert_eq!(prog_c, PathBuf::from("/usr/bin/xdg-terminal-exec"));
        assert_eq!(
            args_c,
            vec![
                "--dir=/tmp/ws/",
                "--",
                "/home/orca/.local/bin/orca-ctl",
                "exec-session",
                "--harness",
                "claude",
                "--",
                "/usr/local/bin/claude",
                "--resume",
                "sess-5678",
            ]
        );

        // 3. $TERMINAL fallback + orca-ctl exec-session for codex.
        let (prog_x, args_x) = build_terminal_wrapper_command_with_ctl(
            TerminalLauncherEnv {
                uwsm_app_bin: None,
                xdg_terminal_exec_bin: None,
                terminal_env: Some("/usr/bin/true"),
            },
            Path::new("/usr/local/bin/codex"),
            &[
                "resume".to_string(),
                "--".to_string(),
                "thread-9999".to_string(),
            ],
            None,
            Some(Path::new("/home/orca/.local/bin/orca-ctl")),
            Some(sandbox::HarnessKind::Codex),
        )
        .unwrap();
        assert_eq!(prog_x, PathBuf::from("/usr/bin/true"));
        assert_eq!(
            args_x,
            vec![
                "-e",
                "/home/orca/.local/bin/orca-ctl",
                "exec-session",
                "--harness",
                "codex",
                "--",
                "/usr/local/bin/codex",
                "resume",
                "--",
                "thread-9999",
            ]
        );

        // 4. When orca_ctl_bin is None, gracefully invokes the harness binary directly.
        let (prog_direct, args_direct) = build_terminal_wrapper_command_with_ctl(
            TerminalLauncherEnv {
                uwsm_app_bin: Some(Path::new("/usr/bin/uwsm-app")),
                xdg_terminal_exec_bin: Some(Path::new("/usr/bin/xdg-terminal-exec")),
                terminal_env: None,
            },
            Path::new("/usr/local/bin/agy"),
            &flags,
            Some(Path::new("/home/orca/Work/orca")),
            None,
            Some(sandbox::HarnessKind::Agy),
        )
        .unwrap();
        assert_eq!(prog_direct, PathBuf::from("/usr/bin/uwsm-app"));
        assert!(!args_direct.iter().any(|a| a == "exec-session"));
        assert!(args_direct.iter().any(|a| a == "/usr/local/bin/agy"));

        // 5. Explicit `resolve_orca_ctl_bin` validates executability.
        assert_eq!(
            resolve_orca_ctl_bin(Some(Path::new("/usr/bin/true"))),
            Some(PathBuf::from("/usr/bin/true"))
        );
        assert_eq!(
            resolve_orca_ctl_bin(Some(Path::new("/nonexistent/orca-ctl"))),
            None
        );
    }
}
