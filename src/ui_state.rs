//! Atomic UI-state publisher (`~/.local/state/orca/ui_state.json`, `0o600`) and
//! RAM-backed audio level RMS meter (`$XDG_RUNTIME_DIR/orca/level`) for Orca's
//! native `omarchy-shell` presence plugin (`orca.presence`).

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::Utc;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;
use tracing::debug;

use crate::a2ui::{A2UiSurface, A2UI_MAX_DRAWER_SURFACES};
use crate::ledger::Ledger;
use crate::metrics::UiUsageSummary;
use crate::types::{
    GlowMode, JobEffort, JobMode, JobStatus, JobSummary, LedgerStats, RouteKind, TriggerMode,
    TurnRecord,
};

/// Schema version for `~/.local/state/orca/ui_state.json`.
pub const UI_STATE_VERSION: u32 = 1;

/// Maximum Unicode scalar characters kept for transcripts in `ui_state.json`.
pub const MAX_TRANSCRIPT_CHARS: usize = 400;

/// Maximum Unicode scalar characters kept for the non-truncated Ask Again replay transcript
/// (`UiRecentTurn::full_transcript`) when a user prompt exceeds [`MAX_TRANSCRIPT_CHARS`].
pub const MAX_FULL_TRANSCRIPT_CHARS: usize = 4096;

/// Maximum Unicode scalar characters kept for assistant replies in `ui_state.json`.
pub const MAX_REPLY_CHARS: usize = 600;

/// Maximum Unicode scalar characters kept for error messages in `ui_state.json`.
pub const MAX_ERROR_CHARS: usize = 240;

/// Maximum Unicode scalar characters kept for short labels (`model_id`, `tool_name`, `tts_engine`).
pub const MAX_LABEL_CHARS: usize = 128;

/// Maximum number of recent completed turns included in `ui_state.json` (newest first).
pub const MAX_RECENT_TURNS: usize = 8;

/// Maximum number of active background jobs included in `ui_state.json`.
pub const MAX_ACTIVE_JOBS: usize = 10;

/// Maximum number of recent finished background jobs included in `ui_state.json` (newest first).
pub const MAX_RECENT_JOBS: usize = 6;

/// Maximum Unicode scalar characters kept for job titles in `ui_state.json`.
pub const MAX_JOB_TITLE_CHARS: usize = 96;

/// Maximum Unicode scalar characters kept for live job step labels in `ui_state.json`.
pub const MAX_JOB_STEP_CHARS: usize = 160;

/// Maximum Unicode scalar characters kept for job summaries/errors in `ui_state.json`.
pub const MAX_JOB_SUMMARY_CHARS: usize = 240;

/// Placeholder reply shown in `ui_state.json` when `ledger.privacy_mode = true` and a turn
/// invoked sensitive grounding (`read_clipboard`).
pub const PRIVACY_REDACTED_REPLY: &str = "[redacted in privacy mode]";

/// Default hold duration before `Done` transitions back to `Idle`.
pub const DONE_HOLD_DURATION: Duration = Duration::from_millis(2500);

/// Default hold duration before `JobDone` announcement transitions back to `Idle`.
pub const JOB_ANNOUNCEMENT_HOLD_DURATION: Duration = Duration::from_millis(3500);

/// Default hold duration before `Cancelled` transitions back to `Idle`.
pub const CANCELLED_HOLD_DURATION: Duration = Duration::from_millis(1500);

/// Default hold duration before `Error` transitions back to `Idle`.
pub const ERROR_HOLD_DURATION: Duration = Duration::from_millis(3000);

/// Minimum write interval (~15 Hz) for `$XDG_RUNTIME_DIR/orca/level`.
pub const LEVEL_THROTTLE_INTERVAL: Duration = Duration::from_millis(65);

/// Monotonic counter for unique temporary file names during atomic rewrites.
static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Live presence state rendered by `orca.presence` in `omarchy-shell`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiPresenceState {
    Idle,
    Listening,
    Transcribing,
    Thinking,
    ToolRunning,
    Speaking,
    Done,
    JobDone,
    Cancelled,
    Error,
}

/// How the active or recent turn was triggered (UI-facing wire values).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiTriggerMode {
    Ptt,
    Toggle,
    Wake,
    Cli,
}

impl From<TriggerMode> for UiTriggerMode {
    fn from(mode: TriggerMode) -> Self {
        match mode {
            TriggerMode::Ptt => Self::Ptt,
            TriggerMode::WakeWord => Self::Wake,
            TriggerMode::CliText => Self::Cli,
        }
    }
}

/// Top-level route indicator for the active or just-completed turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiRoute {
    T0Fixed,
    GeminiFlash,
}

impl UiRoute {
    pub fn from_route_kind(kind: &RouteKind) -> Option<Self> {
        match kind {
            RouteKind::T0Fixed => Some(Self::T0Fixed),
            RouteKind::T05Decision(_) | RouteKind::GeminiFlash => Some(Self::GeminiFlash),
            RouteKind::Cancelled | RouteKind::Error => None,
        }
    }

    pub fn locality(self) -> UiLocality {
        match self {
            Self::T0Fixed => UiLocality::Local,
            Self::GeminiFlash => UiLocality::Cloud,
        }
    }
}

/// Locality badge distinguishing 100% on-device T0 handling from Gemini cloud calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiLocality {
    Local,
    Cloud,
}

/// Compact, sanitized recent turn summary included in `ui_state.json` (`recent_turns`, newest first).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiRecentTurn {
    pub id: String,
    pub ts_utc: String,
    pub trigger_mode: UiTriggerMode,
    pub route: RouteKind,
    pub locality: Option<UiLocality>,
    pub transcript: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_transcript: Option<String>,
    pub reply: Option<String>,
    pub tool_names: Vec<String>,
    pub ttfa_ms: Option<i64>,
    pub total_ms: Option<i64>,
    pub ok: bool,
    pub user_feedback: Option<String>,
}

/// Compact, sanitized background job card included in `ui_state.json` (`active_jobs` / `recent_jobs`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiJobItem {
    pub id: String,
    pub harness: String,
    pub conversation_id: Option<String>,
    pub title: String,
    pub mode: JobMode,
    pub effort: JobEffort,
    pub status: JobStatus,
    pub current_step: Option<String>,
    pub summary: Option<String>,
    pub error_text: Option<String>,
    pub created_at_utc: String,
    pub started_at_utc: Option<String>,
    pub finished_at_utc: Option<String>,
    pub duration_ms: Option<i64>,
    #[serde(default)]
    pub worktree_state: Option<String>,
    #[serde(default)]
    pub diff_stat: Option<String>,
}

/// Transient announcement metadata shown in the floating pill when a background job finishes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiJobAnnouncement {
    pub job_id: String,
    pub title: String,
    pub status: JobStatus,
    pub message: String,
}

/// Compact local file index status summary exposed in `ui_state.json` (`file_index_summary`)
/// for the Orca Drawer status chip.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiFileIndexSummary {
    pub state: String,
    pub roots_done: usize,
    pub roots_total: usize,
    pub total_files: usize,
    pub total_folders: usize,
    pub total_snippets: usize,
    pub watched_dirs: usize,
    pub degraded_dirs: usize,
    pub last_scan_label: String,
}

/// Full JSON snapshot written atomically to `~/.local/state/orca/ui_state.json` (`0o600`).
///
/// Every field is always serialized (using `null` when absent) so QML consumers can bind
/// deterministically without `undefined` guards.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiStateSnapshot {
    pub version: u32,
    pub state: UiPresenceState,
    pub trigger_mode: Option<UiTriggerMode>,
    pub transcript: Option<String>,
    pub reply: Option<String>,
    pub route: Option<UiRoute>,
    pub locality: Option<UiLocality>,
    pub model_id: Option<String>,
    pub tool_name: Option<String>,
    pub error_message: Option<String>,
    pub ttfa_ms: Option<i64>,
    pub total_ms: Option<i64>,
    pub tts_engine: String,
    pub wake_enabled: bool,
    pub wake_available: bool,
    pub stats_turns_total: u64,
    pub stats_t0_hit_rate_pct: f64,
    pub stats_p50_ttfa_ms: Option<i64>,
    pub updated_at_ms: i64,
    #[serde(default)]
    pub seq: u64,
    pub recent_turns: Vec<UiRecentTurn>,
    #[serde(default)]
    pub active_jobs: Vec<UiJobItem>,
    #[serde(default)]
    pub recent_jobs: Vec<UiJobItem>,
    #[serde(default)]
    pub job_announcement: Option<UiJobAnnouncement>,
    #[serde(default)]
    pub active_overlay: Option<A2UiSurface>,
    #[serde(default)]
    pub drawer_surfaces: Vec<A2UiSurface>,
    #[serde(default)]
    pub active_glance: Option<A2UiSurface>,
    #[serde(default)]
    pub usage_summary: Option<UiUsageSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_index_summary: Option<UiFileIndexSummary>,
    #[serde(default)]
    pub active_thread_turns: usize,
    #[serde(default)]
    pub discourse_mode: Option<String>,
    #[serde(default)]
    pub browser_connected: bool,
    #[serde(default)]
    pub browser_activity: Option<String>,
    #[serde(default)]
    pub conversation_mode: bool,
    #[serde(default)]
    pub duplex_barge_in_armed: bool,
    #[serde(default)]
    pub awaiting_followup: bool,
    #[serde(default)]
    pub glow_mode: GlowMode,
}

/// Strips control & bidi override characters, normalizes whitespace to single spaces,
/// trims ends, and caps the output strictly to `<= max_chars` Unicode scalar values.
///
/// Literal punctuation including `<` and `>` is preserved so downstream `Text.PlainText`
/// renderers display user/model text verbatim without rich-text interpretation.
pub fn sanitize_bounded(input: &str, max_chars: usize) -> String {
    if max_chars == 0 || input.is_empty() {
        return String::new();
    }

    let mut cleaned = String::with_capacity(input.len().min(max_chars * 4));
    let mut prev_space = true; // trims leading spaces naturally

    for ch in input.chars() {
        let mapped = match ch {
            '\n' | '\r' | '\t' => Some(' '),
            c if c.is_control() => None,
            // Strip Unicode bidirectional override / isolate / directional mark controls.
            '\u{061C}'
            | '\u{200E}'
            | '\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}' => None,
            c => Some(c),
        };

        let Some(c) = mapped else {
            continue;
        };

        if c == ' ' {
            if !prev_space {
                cleaned.push(' ');
                prev_space = true;
            }
        } else {
            cleaned.push(c);
            prev_space = false;
        }
    }

    while cleaned.ends_with(' ') {
        cleaned.pop();
    }

    let char_count = cleaned.chars().count();
    if char_count <= max_chars {
        return cleaned;
    }

    if max_chars == 1 {
        return cleaned.chars().take(1).collect();
    }

    let mut truncated: String = cleaned.chars().take(max_chars - 1).collect();
    while truncated.ends_with(' ') {
        truncated.pop();
    }
    truncated.push('…');
    truncated
}

/// Sanitizes an optional string, returning `None` if the sanitized result is empty.
pub fn sanitize_optional(input: Option<&str>, max_chars: usize) -> Option<String> {
    input
        .map(|s| sanitize_bounded(s, max_chars))
        .filter(|s| !s.is_empty())
}

/// Returns `true` if a turn executed privacy-sensitive grounding or tools (clipboard, screen,
/// web search, system inspect, job details, memory, local files, Bluetooth, or browser tools)
/// whose reply should be redacted in `ui_state.json` when `privacy_mode` is enabled.
///
/// Delegates to the unified single source of truth in [`crate::actions::is_privacy_sensitive_tool_name`].
pub fn turn_uses_sensitive_grounding(turn: &TurnRecord) -> bool {
    turn.tool_calls
        .iter()
        .any(|tc| crate::actions::is_privacy_sensitive_tool_name(&tc.name))
}

/// Converts a `TurnRecord` into a bounded, privacy-aware `UiRecentTurn` containing zero
/// secrets or raw tool payloads.
pub fn recent_turn_from_record(turn: &TurnRecord, privacy_mode: bool) -> UiRecentTurn {
    let locality = UiRoute::from_route_kind(&turn.route).map(UiRoute::locality);
    let sensitive = turn_uses_sensitive_grounding(turn);
    let reply = if privacy_mode && sensitive {
        Some(PRIVACY_REDACTED_REPLY.to_string())
    } else {
        sanitize_optional(turn.reply_text.as_deref(), MAX_REPLY_CHARS)
    };
    let sanitized_full = sanitize_bounded(&turn.transcript_raw, MAX_FULL_TRANSCRIPT_CHARS);
    let transcript = sanitize_bounded(&turn.transcript_raw, MAX_TRANSCRIPT_CHARS);
    let full_transcript =
        if privacy_mode || sanitized_full.chars().count() <= MAX_TRANSCRIPT_CHARS {
            None
        } else {
            Some(sanitized_full)
        };
    let tool_names = turn
        .tool_calls
        .iter()
        .map(|t| sanitize_bounded(&t.name, MAX_LABEL_CHARS))
        .filter(|s| !s.is_empty())
        .collect();
    let ok = turn.route != RouteKind::Error
        && turn.error_text.is_none()
        && turn.tool_calls.iter().all(|t| t.ok);

    UiRecentTurn {
        id: sanitize_bounded(&turn.id, 64),
        ts_utc: sanitize_bounded(&turn.ts_utc, 64),
        trigger_mode: UiTriggerMode::from(turn.trigger_mode),
        route: turn.route.clone(),
        locality,
        transcript,
        full_transcript,
        reply,
        tool_names,
        ttfa_ms: turn.latency_ttfa_ms,
        total_ms: turn.latency_total_ms,
        ok,
        user_feedback: sanitize_optional(turn.user_feedback.as_deref(), 32),
    }
}

/// Builds up to `MAX_RECENT_TURNS` (8) newest-first summaries from chronological `Ledger::tail` rows.
pub fn build_recent_turns(turns: &[TurnRecord], privacy_mode: bool) -> Vec<UiRecentTurn> {
    turns
        .iter()
        .rev()
        .take(MAX_RECENT_TURNS)
        .map(|t| recent_turn_from_record(t, privacy_mode))
        .collect()
}

/// Validates and bounds an opaque identifier (`[A-Za-z0-9_-]{4,max_chars}`) for UI feeds.
fn sanitize_safe_identifier(input: Option<&str>, max_chars: usize) -> Option<String> {
    let raw = input?.trim();
    if raw.len() < 4 || raw.len() > max_chars {
        return None;
    }
    if raw
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        Some(raw.to_string())
    } else {
        None
    }
}

fn sanitize_worktree_state(input: Option<&str>) -> Option<String> {
    let raw = input?.trim();
    match raw {
        "none" | "pending_review" | "applied" | "discarded" => Some(raw.to_string()),
        _ => None,
    }
}

/// Converts a [`JobSummary`] into a compact, sanitized [`UiJobItem`] safe for `ui_state.json`.
///
/// Omits raw prompts (`goal`), full responses, and local filesystem paths (`workdir`) while
/// bounding and sanitizing every user-visible string.
pub fn ui_job_item_from_summary(job: &JobSummary) -> UiJobItem {
    let title = sanitize_bounded(&job.title, MAX_JOB_TITLE_CHARS);
    let harness = sanitize_bounded(&job.harness, 32);
    UiJobItem {
        id: sanitize_bounded(&job.id, 64),
        harness: if harness.is_empty() {
            "agy".to_string()
        } else {
            harness
        },
        conversation_id: sanitize_safe_identifier(job.conversation_id.as_deref(), 128),
        title: if title.is_empty() {
            "Background task".to_string()
        } else {
            title
        },
        mode: job.mode,
        effort: job.effort,
        status: job.status,
        current_step: sanitize_optional(job.current_step.as_deref(), MAX_JOB_STEP_CHARS),
        summary: sanitize_optional(job.summary.as_deref(), MAX_JOB_SUMMARY_CHARS),
        error_text: sanitize_optional(job.error_text.as_deref(), MAX_JOB_SUMMARY_CHARS),
        created_at_utc: sanitize_bounded(&job.created_at_utc, 40),
        started_at_utc: sanitize_optional(job.started_at_utc.as_deref(), 40),
        finished_at_utc: sanitize_optional(job.finished_at_utc.as_deref(), 40),
        duration_ms: job.duration_ms.map(|ms| ms.max(0)),
        worktree_state: sanitize_worktree_state(job.worktree_state.as_deref()),
        diff_stat: sanitize_optional(job.diff_stat.as_deref(), MAX_JOB_STEP_CHARS),
    }
}

/// Splits newest-first [`JobSummary`] slices into bounded `(active_jobs, recent_jobs)` vectors
/// ready for `ui_state.json` (`active_jobs` capped at 10, `recent_jobs` capped at 6).
pub fn build_ui_jobs(jobs: &[JobSummary]) -> (Vec<UiJobItem>, Vec<UiJobItem>) {
    let mut active = Vec::new();
    let mut recent = Vec::new();
    for job in jobs {
        if job.status.is_active() {
            if active.len() < MAX_ACTIVE_JOBS {
                active.push(ui_job_item_from_summary(job));
            }
        } else if recent.len() < MAX_RECENT_JOBS {
            recent.push(ui_job_item_from_summary(job));
        }
    }
    (active, recent)
}

/// Converts `LedgerStats.t0_hit_rate` (`0.0..=1.0`) to a percentage rounded to 1 decimal place.
pub fn hit_rate_pct(stats: &LedgerStats) -> f64 {
    let pct = stats.t0_hit_rate.clamp(0.0, 1.0) * 100.0;
    (pct * 10.0).round() / 10.0
}

/// Atomically writes `bytes` to `path` with owner-only `0o600` permissions using a same-directory
/// temp file and `rename`, ensuring watchers (`FileView { watchChanges: true }`) never observe
/// partial reads.
pub fn write_atomic_0600(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(dir) = parent {
        let existed = dir.exists();
        fs::create_dir_all(dir)?;
        #[cfg(unix)]
        if !existed || dir.file_name().and_then(|n| n.to_str()) == Some("orca") {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
        }
    }

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("ui_state");
    let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{file_name}.tmp.{}.{seq}", std::process::id());
    let tmp_path = match parent {
        Some(dir) => dir.join(tmp_name),
        None => PathBuf::from(tmp_name),
    };

    let write_res = (|| -> std::io::Result<()> {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&tmp_path)?;
        file.write_all(bytes)?;
        file.flush()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(fs::Permissions::from_mode(0o600))?;
        }
        drop(file);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

/// Computes a perceptual, noise-floor-gated normalized RMS level (`0.0..=1.0`) from mono S16_LE PCM.
///
/// - Silence and room noise below `-38 dBFS` (`RMS <= 0.0126`) gate cleanly to `0.0`.
/// - Audible speech (`-38 dBFS` to `-8 dBFS`) maps smoothly across `0.0..=1.0`.
pub fn pcm_rms_level(samples: &[i16]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let v = f64::from(s) / 32768.0;
            v * v
        })
        .sum();
    let rms = (sum_sq / samples.len() as f64).sqrt();
    if !rms.is_finite() || rms <= 0.0 {
        return 0.0;
    }

    const NOISE_FLOOR_DB: f64 = -38.0;
    const CEILING_DB: f64 = -8.0;
    let db = 20.0 * rms.log10();
    if db <= NOISE_FLOOR_DB {
        return 0.0;
    }
    ((db - NOISE_FLOOR_DB) / (CEILING_DB - NOISE_FLOOR_DB)).clamp(0.0, 1.0) as f32
}

/// Exponentially smooths an audio level with fast attack (responsive onset) and gentler decay.
pub fn smooth_audio_level(prev: f32, target: f32) -> f32 {
    let target = target.clamp(0.0, 1.0);
    let prev = prev.clamp(0.0, 1.0);
    let alpha = if target >= prev { 0.55 } else { 0.28 };
    let next = prev + alpha * (target - prev);
    if next < 0.01 && target == 0.0 {
        0.0
    } else {
        next.clamp(0.0, 1.0)
    }
}

/// Immediately writes `"0.00\n"` (`0o600`, atomic rename) to `$XDG_RUNTIME_DIR/orca/level`.
pub fn write_zero_audio_level(path: &Path) {
    if let Err(err) = write_atomic_0600(path, b"0.00\n") {
        debug!(path = %path.display(), error = %err, "failed to reset audio level file");
    }
}

/// Throttled (~15 Hz) RAM-tmpfs writer for `$XDG_RUNTIME_DIR/orca/level`.
///
/// Writes plain ASCII `"0.00\n"`..`"1.00\n"` ONLY while active frames are pushed, and resets
/// immediately to `"0.00\n"` via [`Self::reset`] when capture or playback ends.
pub struct AudioLevelWriter {
    path: PathBuf,
    min_interval: Duration,
    smoothed: f32,
    last_write: Option<Instant>,
    last_written: Option<String>,
}

impl AudioLevelWriter {
    pub fn new(path: PathBuf) -> Self {
        Self::with_interval(path, LEVEL_THROTTLE_INTERVAL)
    }

    pub fn with_interval(path: PathBuf, min_interval: Duration) -> Self {
        Self {
            path,
            min_interval,
            smoothed: 0.0,
            last_write: None,
            last_written: None,
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn current_level(&self) -> f32 {
        self.smoothed
    }

    /// Processes a PCM frame, updates the smoothed RMS level, and writes to tmpfs if the
    /// ~15 Hz throttle window has elapsed (and the 2-decimal formatted level changed or is first).
    /// Returns `(smoothed_level, wrote_file)`.
    pub fn push_samples(&mut self, samples: &[i16]) -> (f32, bool) {
        self.push_samples_at(samples, Instant::now())
    }

    /// Deterministic timestamp variant of [`Self::push_samples`] for unit tests.
    pub fn push_samples_at(&mut self, samples: &[i16], now: Instant) -> (f32, bool) {
        let target = pcm_rms_level(samples);
        self.smoothed = smooth_audio_level(self.smoothed, target);

        let due = self
            .last_write
            .map(|prev| now.saturating_duration_since(prev) >= self.min_interval)
            .unwrap_or(true);
        if !due {
            return (self.smoothed, false);
        }

        let formatted = format!("{:.2}\n", self.smoothed.clamp(0.0, 1.0));
        self.last_write = Some(now);
        if self.last_written.as_deref() == Some(formatted.as_str()) {
            return (self.smoothed, false);
        }

        if let Err(err) = write_atomic_0600(&self.path, formatted.as_bytes()) {
            debug!(path = %self.path.display(), error = %err, "failed to write audio level");
            return (self.smoothed, false);
        }
        self.last_written = Some(formatted);
        (self.smoothed, true)
    }

    /// Resets smoothed level to `0.0` and writes `"0.00\n"` immediately.
    pub fn reset(&mut self) {
        self.smoothed = 0.0;
        self.last_write = None;
        if self.last_written.as_deref() != Some("0.00\n") {
            write_zero_audio_level(&self.path);
            self.last_written = Some("0.00\n".to_string());
        }
    }
}

struct UiStateInner {
    generation: u64,
    snapshot: UiStateSnapshot,
    idle_timer_cancel: Option<CancellationToken>,
}

/// Thread-safe publisher owning `~/.local/state/orca/ui_state.json`.
///
/// Uses a monotonic generation counter so stale callbacks (e.g. a barge-in interrupted turn
/// unwinding or an expired `Done -> Idle` timer) can never overwrite a newer live session.
pub struct UiStatePublisher {
    path: PathBuf,
    default_model_id: Option<String>,
    privacy_mode: bool,
    inner: Mutex<UiStateInner>,
}

impl UiStatePublisher {
    /// Creates a new publisher initialized to `Idle` with `GlowMode::Pill` and immediately
    /// persists `ui_state.json`.
    pub fn new(
        path: PathBuf,
        default_model_id: Option<&str>,
        tts_engine: &str,
        wake_enabled: bool,
        wake_available: bool,
        privacy_mode: bool,
        ledger: Option<&Ledger>,
    ) -> Arc<Self> {
        Self::new_with_glow_mode(
            path,
            default_model_id,
            tts_engine,
            wake_enabled,
            wake_available,
            privacy_mode,
            ledger,
            GlowMode::Pill,
        )
    }

    /// Creates a new publisher initialized to `Idle` with the configured [`GlowMode`] and
    /// immediately persists `ui_state.json`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_glow_mode(
        path: PathBuf,
        default_model_id: Option<&str>,
        tts_engine: &str,
        wake_enabled: bool,
        wake_available: bool,
        privacy_mode: bool,
        ledger: Option<&Ledger>,
        glow_mode: GlowMode,
    ) -> Arc<Self> {
        let clean_model = sanitize_optional(default_model_id, MAX_LABEL_CHARS);
        let clean_tts = sanitize_bounded(tts_engine, MAX_LABEL_CHARS);
        let (stats, recent_turns) = match ledger {
            Some(l) => read_ledger_summary(l, privacy_mode),
            None => (LedgerStats::default(), Vec::new()),
        };

        let snapshot = UiStateSnapshot {
            version: UI_STATE_VERSION,
            state: UiPresenceState::Idle,
            trigger_mode: None,
            transcript: None,
            reply: None,
            route: None,
            locality: None,
            model_id: clean_model.clone(),
            tool_name: None,
            error_message: None,
            ttfa_ms: None,
            total_ms: None,
            tts_engine: if clean_tts.is_empty() {
                "noop".to_string()
            } else {
                clean_tts
            },
            wake_enabled,
            wake_available,
            stats_turns_total: stats.total_turns,
            stats_t0_hit_rate_pct: hit_rate_pct(&stats),
            stats_p50_ttfa_ms: stats.p50_ttfa_ms,
            updated_at_ms: Utc::now().timestamp_millis(),
            seq: 0,
            recent_turns,
            active_jobs: Vec::new(),
            recent_jobs: Vec::new(),
            job_announcement: None,
            active_overlay: None,
            drawer_surfaces: Vec::new(),
            active_glance: None,
            usage_summary: None,
            file_index_summary: None,
            active_thread_turns: 0,
            discourse_mode: None,
            browser_connected: false,
            browser_activity: None,
            conversation_mode: false,
            duplex_barge_in_armed: false,
            awaiting_followup: false,
            glow_mode,
        };

        let publisher = Arc::new(Self {
            path,
            default_model_id: clean_model,
            privacy_mode,
            inner: Mutex::new(UiStateInner {
                generation: 1,
                snapshot,
                idle_timer_cancel: None,
            }),
        });
        publisher.flush_current();
        publisher
    }

    /// Updates `glow_mode` in `ui_state.json` without disturbing the live presence state,
    /// skipping redundant disk writes when unchanged.
    pub fn set_glow_mode(&self, glow_mode: GlowMode) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.snapshot.glow_mode == glow_mode {
            return;
        }
        inner.snapshot.glow_mode = glow_mode;
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        self.persist_locked(&mut inner.snapshot);
    }

    /// Builder-style helper applying `glow_mode` onto an existing publisher handle.
    pub fn with_glow_mode(self: Arc<Self>, glow_mode: GlowMode) -> Arc<Self> {
        self.set_glow_mode(glow_mode);
        self
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn snapshot(&self) -> UiStateSnapshot {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshot
            .clone()
    }

    pub fn current_state(&self) -> UiPresenceState {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshot
            .state
    }

    pub fn current_generation(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .generation
    }

    /// Transitions to `Listening` and claims a new generation.
    pub fn set_listening(&self, trigger_mode: UiTriggerMode) -> u64 {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        cancel_idle_timer(&mut inner);
        inner.generation += 1;
        clear_transient_fields(&mut inner.snapshot, self.default_model_id.as_deref());
        inner.snapshot.state = UiPresenceState::Listening;
        inner.snapshot.trigger_mode = Some(trigger_mode);
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        let gen = inner.generation;
        self.persist_locked(&mut inner.snapshot);
        gen
    }

    /// Transitions atomically to `Listening` with `awaiting_followup = true` for hands-free
    /// follow-up listening and claims a new generation.
    pub fn set_followup_listening(&self, trigger_mode: UiTriggerMode) -> u64 {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        cancel_idle_timer(&mut inner);
        inner.generation += 1;
        clear_transient_fields(&mut inner.snapshot, self.default_model_id.as_deref());
        inner.snapshot.state = UiPresenceState::Listening;
        inner.snapshot.trigger_mode = Some(trigger_mode);
        inner.snapshot.awaiting_followup = true;
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        let gen = inner.generation;
        self.persist_locked(&mut inner.snapshot);
        gen
    }

    /// Transitions to `Transcribing` and claims a new generation.
    pub fn set_transcribing(&self, trigger_mode: UiTriggerMode) -> u64 {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        cancel_idle_timer(&mut inner);
        inner.generation += 1;
        clear_transient_fields(&mut inner.snapshot, self.default_model_id.as_deref());
        inner.snapshot.state = UiPresenceState::Transcribing;
        inner.snapshot.trigger_mode = Some(trigger_mode);
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        let gen = inner.generation;
        self.persist_locked(&mut inner.snapshot);
        gen
    }

    /// Claims ownership of a new utterance turn (returning its generation token) and stores
    /// the sanitized transcript immediately.
    pub fn begin_turn(&self, trigger_mode: UiTriggerMode, transcript: &str) -> u64 {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        cancel_idle_timer(&mut inner);
        inner.generation += 1;
        clear_transient_fields(&mut inner.snapshot, self.default_model_id.as_deref());
        inner.snapshot.trigger_mode = Some(trigger_mode);
        inner.snapshot.transcript = sanitize_optional(Some(transcript), MAX_TRANSCRIPT_CHARS);
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        inner.generation
    }

    /// Transitions to `Thinking` if `turn_gen` still owns the live UI state.
    pub fn set_thinking(
        &self,
        turn_gen: u64,
        route: Option<UiRoute>,
        model_id: Option<&str>,
    ) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.generation != turn_gen {
            return;
        }
        cancel_idle_timer(&mut inner);
        inner.snapshot.state = UiPresenceState::Thinking;
        inner.snapshot.route = route;
        inner.snapshot.locality = route.map(UiRoute::locality);
        inner.snapshot.tool_name = None;
        inner.snapshot.error_message = None;
        if let Some(m) = sanitize_optional(model_id, MAX_LABEL_CHARS) {
            inner.snapshot.model_id = Some(m);
        }
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        self.persist_locked(&mut inner.snapshot);
    }

    /// Transitions to `ToolRunning` with `tool_name` if `turn_gen` still owns the live UI state.
    pub fn set_tool_running(
        &self,
        turn_gen: u64,
        tool_name: &str,
        route: Option<UiRoute>,
        model_id: Option<&str>,
    ) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.generation != turn_gen {
            return;
        }
        cancel_idle_timer(&mut inner);
        inner.snapshot.state = UiPresenceState::ToolRunning;
        inner.snapshot.tool_name = sanitize_optional(Some(tool_name), MAX_LABEL_CHARS);
        if route.is_some() {
            inner.snapshot.route = route;
            inner.snapshot.locality = route.map(UiRoute::locality);
        }
        if let Some(m) = sanitize_optional(model_id, MAX_LABEL_CHARS) {
            inner.snapshot.model_id = Some(m);
        }
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        self.persist_locked(&mut inner.snapshot);
    }

    /// Transitions to (or updates) `Speaking` if `turn_gen` still owns the live UI state.
    #[allow(clippy::too_many_arguments)]
    pub fn set_speaking(
        &self,
        turn_gen: u64,
        reply: Option<&str>,
        route: Option<UiRoute>,
        model_id: Option<&str>,
        tool_name: Option<&str>,
        ttfa_ms: Option<i64>,
        redact_reply: bool,
    ) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.generation != turn_gen {
            return;
        }
        cancel_idle_timer(&mut inner);
        inner.snapshot.state = UiPresenceState::Speaking;
        if redact_reply && self.privacy_mode {
            inner.snapshot.reply = Some(PRIVACY_REDACTED_REPLY.to_string());
        } else if let Some(clean) = sanitize_optional(reply, MAX_REPLY_CHARS) {
            inner.snapshot.reply = Some(clean);
        }
        if route.is_some() {
            inner.snapshot.route = route;
            inner.snapshot.locality = route.map(UiRoute::locality);
        }
        if let Some(m) = sanitize_optional(model_id, MAX_LABEL_CHARS) {
            inner.snapshot.model_id = Some(m);
        }
        if let Some(t) = sanitize_optional(tool_name, MAX_LABEL_CHARS) {
            inner.snapshot.tool_name = Some(t);
        }
        if ttfa_ms.is_some() {
            inner.snapshot.ttfa_ms = ttfa_ms;
        }
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        self.persist_locked(&mut inner.snapshot);
    }

    /// Updates `ttfa_ms` while `turn_gen` is actively speaking (called on first audio playback).
    pub fn record_first_audio(&self, turn_gen: u64, ttfa_ms: i64, fallback_reply: Option<&str>) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.generation != turn_gen {
            return;
        }
        if inner.snapshot.ttfa_ms.is_none() {
            inner.snapshot.ttfa_ms = Some(ttfa_ms.max(0));
        }
        inner.snapshot.state = UiPresenceState::Speaking;
        if inner.snapshot.reply.is_none() {
            if let Some(r) = sanitize_optional(fallback_reply, MAX_REPLY_CHARS) {
                inner.snapshot.reply = Some(r);
            }
        }
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        self.persist_locked(&mut inner.snapshot);
    }

    /// Completes a turn (`Done`, `Cancelled`, or `Error`) after persisting to `Ledger`,
    /// refreshing `stats_*` and `recent_turns`, and scheduling automatic return to `Idle`.
    ///
    /// If a newer session (e.g. barge-in `Listening` or explicit `Cancel`) has already taken
    /// ownership (`inner.generation != turn_gen`), only refreshes `stats_*` and `recent_turns`
    /// without clobbering the newer live presence state.
    pub fn finish_turn(
        self: &Arc<Self>,
        turn_gen: u64,
        record: &TurnRecord,
        ledger: &Ledger,
        wake_enabled: bool,
        wake_available: bool,
    ) {
        let (stats, recent_turns) = read_ledger_summary(ledger, self.privacy_mode);
        let redact = self.privacy_mode && turn_uses_sensitive_grounding(record);

        let schedule_idle: Option<(u64, Duration, CancellationToken)> = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            apply_metadata_locked(
                &mut inner.snapshot,
                &stats,
                recent_turns,
                wake_enabled,
                wake_available,
            );

            if inner.generation != turn_gen {
                // Another session already owns the pill; refresh ledger stats/feed only.
                inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
                self.persist_locked(&mut inner.snapshot);
                None
            } else {
                cancel_idle_timer(&mut inner);
                let final_state = match record.route {
                    RouteKind::Cancelled => UiPresenceState::Cancelled,
                    RouteKind::Error => UiPresenceState::Error,
                    RouteKind::T0Fixed | RouteKind::T05Decision(_) | RouteKind::GeminiFlash => {
                        if record.error_text.is_some() {
                            UiPresenceState::Error
                        } else {
                            UiPresenceState::Done
                        }
                    }
                };

                inner.snapshot.state = final_state;
                inner.snapshot.transcript =
                    sanitize_optional(Some(&record.transcript_raw), MAX_TRANSCRIPT_CHARS);
                inner.snapshot.reply = if redact {
                    Some(PRIVACY_REDACTED_REPLY.to_string())
                } else {
                    sanitize_optional(record.reply_text.as_deref(), MAX_REPLY_CHARS)
                };
                let ui_route = UiRoute::from_route_kind(&record.route);
                inner.snapshot.route = ui_route;
                inner.snapshot.locality = ui_route.map(UiRoute::locality);
                inner.snapshot.model_id = sanitize_optional(
                    record.model_id.as_deref().or(self.default_model_id.as_deref()),
                    MAX_LABEL_CHARS,
                );
                inner.snapshot.tool_name = record
                    .tool_calls
                    .last()
                    .and_then(|t| sanitize_optional(Some(&t.name), MAX_LABEL_CHARS));
                inner.snapshot.error_message = if final_state == UiPresenceState::Error {
                    sanitize_optional(record.error_text.as_deref(), MAX_ERROR_CHARS)
                } else {
                    None
                };
                inner.snapshot.ttfa_ms = record.latency_ttfa_ms;
                inner.snapshot.total_ms = record.latency_total_ms;
                inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
                self.persist_locked(&mut inner.snapshot);

                let hold = match final_state {
                    UiPresenceState::Done => DONE_HOLD_DURATION,
                    UiPresenceState::Cancelled => CANCELLED_HOLD_DURATION,
                    UiPresenceState::Error => ERROR_HOLD_DURATION,
                    _ => DONE_HOLD_DURATION,
                };
                let token = CancellationToken::new();
                inner.idle_timer_cancel = Some(token.clone());
                Some((inner.generation, hold, token))
            }
        };

        if let Some((expected_gen, delay, token)) = schedule_idle {
            self.spawn_idle_timer(expected_gen, delay, token);
        }
    }

    /// Publishes a standalone `Cancelled` confirmation (e.g. Escape / `orca-ctl cancel`)
    /// and schedules return to `Idle`.
    pub fn set_cancelled(self: &Arc<Self>, message: Option<&str>) -> u64 {
        let (gen, token) = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            cancel_idle_timer(&mut inner);
            inner.generation += 1;
            clear_transient_fields(&mut inner.snapshot, self.default_model_id.as_deref());
            inner.snapshot.state = UiPresenceState::Cancelled;
            inner.snapshot.reply = sanitize_optional(message, MAX_REPLY_CHARS);
            inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
            let token = CancellationToken::new();
            inner.idle_timer_cancel = Some(token.clone());
            self.persist_locked(&mut inner.snapshot);
            (inner.generation, token)
        };
        self.spawn_idle_timer(gen, CANCELLED_HOLD_DURATION, token);
        gen
    }

    /// Publishes a standalone `Error` notification (e.g. ASR failure) and schedules return to `Idle`.
    pub fn set_error(self: &Arc<Self>, message: &str) -> u64 {
        let (gen, token) = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            cancel_idle_timer(&mut inner);
            inner.generation += 1;
            clear_transient_fields(&mut inner.snapshot, self.default_model_id.as_deref());
            inner.snapshot.state = UiPresenceState::Error;
            inner.snapshot.error_message = sanitize_optional(Some(message), MAX_ERROR_CHARS);
            inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
            let token = CancellationToken::new();
            inner.idle_timer_cancel = Some(token.clone());
            self.persist_locked(&mut inner.snapshot);
            (inner.generation, token)
        };
        self.spawn_idle_timer(gen, ERROR_HOLD_DURATION, token);
        gen
    }

    /// Immediately resets live presence state to `Idle`, cancelling any pending idle timer.
    pub fn set_idle(&self) -> u64 {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        cancel_idle_timer(&mut inner);
        inner.generation += 1;
        clear_transient_fields(&mut inner.snapshot, self.default_model_id.as_deref());
        inner.snapshot.state = UiPresenceState::Idle;
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        let gen = inner.generation;
        self.persist_locked(&mut inner.snapshot);
        gen
    }

    /// Resets to `Idle` ONLY if currently in `Listening` or `Transcribing` (used for short taps
    /// or empty ASR results so an already-idle pill avoids unnecessary disk writes).
    pub fn set_idle_if_active(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.snapshot.state == UiPresenceState::Idle {
            return;
        }
        cancel_idle_timer(&mut inner);
        inner.generation += 1;
        clear_transient_fields(&mut inner.snapshot, self.default_model_id.as_deref());
        inner.snapshot.state = UiPresenceState::Idle;
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        self.persist_locked(&mut inner.snapshot);
    }

    /// Refreshes `stats_*`, `recent_turns`, and wake flags without disturbing the live pill state.
    pub fn refresh_from_ledger(&self, ledger: &Ledger, wake_enabled: bool, wake_available: bool) {
        let (stats, recent_turns) = read_ledger_summary(ledger, self.privacy_mode);
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        apply_metadata_locked(
            &mut inner.snapshot,
            &stats,
            recent_turns,
            wake_enabled,
            wake_available,
        );
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        self.persist_locked(&mut inner.snapshot);
    }

    /// Updates `active_jobs` and `recent_jobs` in `ui_state.json` without disturbing the live pill state.
    pub fn update_jobs(&self, active: &[JobSummary], recent: &[JobSummary]) {
        let active_items: Vec<UiJobItem> = active
            .iter()
            .filter(|j| j.status.is_active())
            .take(MAX_ACTIVE_JOBS)
            .map(ui_job_item_from_summary)
            .collect();
        let recent_items: Vec<UiJobItem> = recent
            .iter()
            .filter(|j| j.status.is_terminal())
            .take(MAX_RECENT_JOBS)
            .map(ui_job_item_from_summary)
            .collect();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.snapshot.active_jobs = active_items;
        inner.snapshot.recent_jobs = recent_items;
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        self.persist_locked(&mut inner.snapshot);
    }

    /// Atomically updates `active_overlay` and `drawer_surfaces` (capped to 6, newest-first)
    /// in `ui_state.json` without disturbing the live pill presence state.
    pub fn update_surfaces(
        &self,
        active_overlay: Option<A2UiSurface>,
        mut drawer_surfaces: Vec<A2UiSurface>,
    ) {
        drawer_surfaces.truncate(A2UI_MAX_DRAWER_SURFACES);
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.snapshot.active_overlay = active_overlay;
        inner.snapshot.drawer_surfaces = drawer_surfaces;
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        self.persist_locked(&mut inner.snapshot);
    }

    /// Atomically updates `active_overlay`, `drawer_surfaces` (capped to 6, newest-first),
    /// and `active_glance` in `ui_state.json` without disturbing the live pill presence state.
    pub fn set_surfaces_with_glance(
        &self,
        active_overlay: Option<A2UiSurface>,
        mut drawer_surfaces: Vec<A2UiSurface>,
        active_glance: Option<A2UiSurface>,
    ) {
        drawer_surfaces.truncate(A2UI_MAX_DRAWER_SURFACES);
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.snapshot.active_overlay = active_overlay;
        inner.snapshot.drawer_surfaces = drawer_surfaces;
        inner.snapshot.active_glance = active_glance;
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        self.persist_locked(&mut inner.snapshot);
    }

    /// Atomically updates `usage_summary` in `ui_state.json` without disturbing the live pill.
    pub fn set_usage_summary(&self, summary: UiUsageSummary) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.snapshot.usage_summary = Some(summary);
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        self.persist_locked(&mut inner.snapshot);
    }

    /// Atomically updates `file_index_summary` in `ui_state.json` without disturbing the live
    /// pill presence state, skipping redundant disk writes when unchanged.
    pub fn set_file_index_summary(&self, summary: Option<UiFileIndexSummary>) {
        let clean = summary.map(|mut s| {
            s.state = match s.state.trim().to_ascii_lowercase().as_str() {
                "scanning" => "scanning".to_string(),
                "ready" => "ready".to_string(),
                _ => "idle".to_string(),
            };
            s.last_scan_label = sanitize_bounded(&s.last_scan_label, 48);
            s
        });
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.snapshot.file_index_summary == clean {
            return;
        }
        inner.snapshot.file_index_summary = clean;
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        self.persist_locked(&mut inner.snapshot);
    }

    /// Atomically updates `active_thread_turns` and `discourse_mode` in `ui_state.json`
    /// without disturbing the live pill presence state.
    pub fn update_thread_state(&self, active_thread_turns: usize, discourse_mode: Option<&str>) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.snapshot.active_thread_turns = active_thread_turns;
        inner.snapshot.discourse_mode = sanitize_optional(discourse_mode, 32);
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        self.persist_locked(&mut inner.snapshot);
    }

    /// Atomically updates `browser_connected` in `ui_state.json` without disturbing the live pill.
    pub fn update_browser_connected(&self, connected: bool) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let cleared_activity = !connected && inner.snapshot.browser_activity.is_some();
        if inner.snapshot.browser_connected == connected && !cleared_activity {
            return;
        }
        inner.snapshot.browser_connected = connected;
        if !connected {
            inner.snapshot.browser_activity = None;
        }
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        self.persist_locked(&mut inner.snapshot);
    }

    /// Atomically updates `browser_activity` (e.g. `Some("Clicking 'Copy'…")` or `None`) in
    /// `ui_state.json` without disturbing the live pill presence state.
    pub fn update_browser_activity(&self, activity: Option<&str>) {
        let clean = sanitize_optional(activity, MAX_LABEL_CHARS);
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.snapshot.browser_activity == clean {
            return;
        }
        inner.snapshot.browser_activity = clean;
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        self.persist_locked(&mut inner.snapshot);
    }

    /// Atomically updates persistent full-duplex flags (`conversation_mode` and
    /// `duplex_barge_in_armed`) in `ui_state.json` without disturbing the live pill state.
    pub fn update_duplex_state(&self, conversation_mode: bool, duplex_barge_in_armed: bool) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.snapshot.conversation_mode == conversation_mode
            && inner.snapshot.duplex_barge_in_armed == duplex_barge_in_armed
        {
            return;
        }
        inner.snapshot.conversation_mode = conversation_mode;
        inner.snapshot.duplex_barge_in_armed = duplex_barge_in_armed;
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        self.persist_locked(&mut inner.snapshot);
    }

    /// Clears `awaiting_followup` in `ui_state.json` if set, without clobbering a newer live state.
    pub fn clear_awaiting_followup_if_set(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !inner.snapshot.awaiting_followup {
            return;
        }
        inner.snapshot.awaiting_followup = false;
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        self.persist_locked(&mut inner.snapshot);
    }

    /// Transitions the floating pill to `JobDone` for a completed/failed background job announcement.
    ///
    /// Call [`Self::finish_job_announcement`] once TTS completes (or use [`Self::announce_job`]
    /// when not speaking) so the pill holds briefly and fades cleanly to `Idle`.
    pub fn begin_job_announcement(
        &self,
        job_id: &str,
        title: &str,
        status: JobStatus,
        message: &str,
    ) -> u64 {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        cancel_idle_timer(&mut inner);
        inner.generation += 1;
        clear_transient_fields(&mut inner.snapshot, self.default_model_id.as_deref());
        inner.snapshot.state = UiPresenceState::JobDone;
        let clean_msg = sanitize_bounded(message, MAX_REPLY_CHARS);
        let clean_title = sanitize_bounded(title, MAX_JOB_TITLE_CHARS);
        inner.snapshot.reply = (!clean_msg.is_empty()).then(|| clean_msg.clone());
        inner.snapshot.job_announcement = Some(UiJobAnnouncement {
            job_id: sanitize_bounded(job_id, 64),
            title: if clean_title.is_empty() {
                "Background task".to_string()
            } else {
                clean_title
            },
            status,
            message: clean_msg,
        });
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        let gen = inner.generation;
        self.persist_locked(&mut inner.snapshot);
        gen
    }

    /// Schedules return to `Idle` after [`JOB_ANNOUNCEMENT_HOLD_DURATION`] if `expected_gen`
    /// still owns the live pill state (no newer user turn interrupted it).
    pub fn finish_job_announcement(self: &Arc<Self>, expected_gen: u64) {
        let schedule = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if inner.generation != expected_gen {
                None
            } else {
                cancel_idle_timer(&mut inner);
                let token = CancellationToken::new();
                inner.idle_timer_cancel = Some(token.clone());
                Some((inner.generation, JOB_ANNOUNCEMENT_HOLD_DURATION, token))
            }
        };
        if let Some((gen, delay, token)) = schedule {
            self.spawn_idle_timer(gen, delay, token);
        }
    }

    /// Convenience helper combining [`Self::begin_job_announcement`] and [`Self::finish_job_announcement`].
    pub fn announce_job(
        self: &Arc<Self>,
        job_id: &str,
        title: &str,
        status: JobStatus,
        message: &str,
    ) -> u64 {
        let gen = self.begin_job_announcement(job_id, title, status, message);
        self.finish_job_announcement(gen);
        gen
    }

    /// Transitions to `Idle` only if `generation` still equals `expected_gen`.
    pub fn transition_to_idle_if_gen(&self, expected_gen: u64) -> bool {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.generation != expected_gen {
            return false;
        }
        inner.idle_timer_cancel = None;
        clear_transient_fields(&mut inner.snapshot, self.default_model_id.as_deref());
        inner.snapshot.state = UiPresenceState::Idle;
        inner.snapshot.updated_at_ms = Utc::now().timestamp_millis();
        self.persist_locked(&mut inner.snapshot);
        true
    }

    fn spawn_idle_timer(
        self: &Arc<Self>,
        expected_gen: u64,
        delay: Duration,
        cancel: CancellationToken,
    ) {
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let publisher = Arc::clone(self);
        handle.spawn(async move {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => {}
                _ = tokio::time::sleep(delay) => {
                    if !cancel.is_cancelled() {
                        publisher.transition_to_idle_if_gen(expected_gen);
                    }
                }
            }
        });
    }

    fn flush_current(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        self.persist_locked(&mut inner.snapshot);
    }

    fn persist_locked(&self, snapshot: &mut UiStateSnapshot) {
        snapshot.seq = snapshot.seq.saturating_add(1);
        match serde_json::to_vec(snapshot) {
            Ok(bytes) => {
                if let Err(err) = write_atomic_0600(&self.path, &bytes) {
                    debug!(path = %self.path.display(), error = %err, "failed to write ui_state.json");
                }
            }
            Err(err) => {
                debug!(error = %err, "failed to serialize ui_state.json");
            }
        }
    }
}

fn cancel_idle_timer(inner: &mut UiStateInner) {
    if let Some(tok) = inner.idle_timer_cancel.take() {
        tok.cancel();
    }
}

fn clear_transient_fields(snapshot: &mut UiStateSnapshot, default_model_id: Option<&str>) {
    snapshot.trigger_mode = None;
    snapshot.transcript = None;
    snapshot.reply = None;
    snapshot.route = None;
    snapshot.locality = None;
    snapshot.model_id = default_model_id.map(ToOwned::to_owned);
    snapshot.tool_name = None;
    snapshot.error_message = None;
    snapshot.ttfa_ms = None;
    snapshot.total_ms = None;
    snapshot.job_announcement = None;
    snapshot.awaiting_followup = false;
}

fn apply_metadata_locked(
    snapshot: &mut UiStateSnapshot,
    stats: &LedgerStats,
    recent_turns: Vec<UiRecentTurn>,
    wake_enabled: bool,
    wake_available: bool,
) {
    snapshot.wake_enabled = wake_enabled;
    snapshot.wake_available = wake_available;
    snapshot.stats_turns_total = stats.total_turns;
    snapshot.stats_t0_hit_rate_pct = hit_rate_pct(stats);
    snapshot.stats_p50_ttfa_ms = stats.p50_ttfa_ms;
    snapshot.recent_turns = recent_turns;
}

fn read_ledger_summary(ledger: &Ledger, privacy_mode: bool) -> (LedgerStats, Vec<UiRecentTurn>) {
    let stats = ledger.stats().unwrap_or_default();
    let recent_turns = ledger
        .tail(MAX_RECENT_TURNS)
        .map(|rows| build_recent_turns(&rows, privacy_mode))
        .unwrap_or_default();
    (stats, recent_turns)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{RiskClass, ToolResult};
    use serde_json::json;

    fn sample_turn(
        id: &str,
        ts_utc: &str,
        route: RouteKind,
        transcript: &str,
        reply: &str,
        tools: Vec<ToolResult>,
    ) -> TurnRecord {
        TurnRecord {
            id: id.to_string(),
            ts_utc: ts_utc.to_string(),
            session_id: "sess-ui".to_string(),
            trigger_mode: TriggerMode::Ptt,
            wake_score: None,
            transcript_raw: transcript.to_string(),
            audio_duration_ms: Some(900),
            active_window_class: Some("foot".to_string()),
            active_window_title: Some("SECRET WINDOW TITLE".to_string()),
            active_workspace: Some(1),
            open_apps: vec!["foot".to_string()],
            route: route.clone(),
            matched_rule: Some("rule".to_string()),
            model_id: if route == RouteKind::GeminiFlash {
                Some("gemini-3.5-flash-lite".to_string())
            } else {
                None
            },
            thinking_level: Some("MINIMAL".to_string()),
            prompt_tokens: Some(120),
            completion_tokens: Some(30),
            tool_calls: tools,
            reply_text: Some(reply.to_string()),
            error_text: None,
            latency_asr_ms: Some(180),
            latency_route_ms: Some(2),
            latency_exec_ms: Some(10),
            latency_ttfa_ms: Some(285),
            latency_total_ms: Some(950),
            barge_in_interrupted: false,
            user_feedback: None,
            correction_note: None,
            thread_id: None,
            discourse_mode: None,
            decision_json: None,
            decision_ms: None,
        }
    }

    #[cfg(unix)]
    #[test]
    fn atomic_write_creates_0600_file_and_0700_orca_dir_without_leftover_tmps() {
        use std::os::unix::fs::PermissionsExt;

        let root = std::env::temp_dir().join(format!("orca-ui-atomic-{}", uuid::Uuid::new_v4()));
        let orca_dir = root.join("orca");
        let path = orca_dir.join("ui_state.json");

        write_atomic_0600(&path, br#"{"version":1,"state":"idle"}"#).unwrap();
        let dir_mode = fs::metadata(&orca_dir).unwrap().permissions().mode() & 0o777;
        let file_mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700);
        assert_eq!(file_mode, 0o600);
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            r#"{"version":1,"state":"idle"}"#
        );

        // Overwrite atomically and verify no leftover `.tmp.*` files remain.
        write_atomic_0600(&path, br#"{"version":1,"state":"listening"}"#).unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            r#"{"version":1,"state":"listening"}"#
        );
        let entries: Vec<String> = fs::read_dir(&orca_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["ui_state.json"]);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn sanitize_bounded_strips_control_chars_preserves_literal_markup_and_caps_lengths() {
        // Control chars, newlines, tabs, and bidi overrides are removed/normalized cleanly.
        let dirty = "  \x00hello\t\r\n  \u{202E}world\x07\x1b[31m!  ";
        assert_eq!(sanitize_bounded(dirty, 100), "hello world[31m!");

        // Markup-shaped strings stay literal text (never interpreted, ready for Text.PlainText).
        let markup = r#"<img src="https://example.invalid/x"><b>bold</b>"#;
        assert_eq!(sanitize_bounded(markup, MAX_TRANSCRIPT_CHARS), markup);

        // Strict length cap on multi-byte Unicode (never splits UTF-8 codepoints).
        let long_transcript = "é".repeat(MAX_TRANSCRIPT_CHARS + 50);
        let capped = sanitize_bounded(&long_transcript, MAX_TRANSCRIPT_CHARS);
        assert_eq!(capped.chars().count(), MAX_TRANSCRIPT_CHARS);
        assert!(capped.ends_with('…'));

        let long_reply = "a".repeat(MAX_REPLY_CHARS + 100);
        assert_eq!(
            sanitize_bounded(&long_reply, MAX_REPLY_CHARS).chars().count(),
            MAX_REPLY_CHARS
        );

        let long_err = "e".repeat(MAX_ERROR_CHARS + 25);
        assert_eq!(
            sanitize_bounded(&long_err, MAX_ERROR_CHARS).chars().count(),
            MAX_ERROR_CHARS
        );
    }

    #[test]
    fn privacy_mode_redacts_clipboard_replies_and_excludes_secrets_and_tool_args() {
        let clipboard_tool = ToolResult {
            name: "read_clipboard".to_string(),
            args: json!({"secret_arg": "AIzaSySUPERSECRET"}),
            risk: RiskClass::ReadOnly,
            ok: true,
            exec_ms: 5,
            summary: "Clipboard contains password123".to_string(),
            data: Some(json!({"text": "password123"})),
        };
        let turn = sample_turn(
            "t-priv-1",
            "2026-11-28T18:00:00Z",
            RouteKind::GeminiFlash,
            "summarize my clipboard",
            "Your clipboard says password123.",
            vec![clipboard_tool],
        );

        let redacted = recent_turn_from_record(&turn, true);
        assert_eq!(redacted.reply.as_deref(), Some(PRIVACY_REDACTED_REPLY));
        assert_eq!(redacted.tool_names, vec!["read_clipboard"]);
        assert_eq!(redacted.locality, Some(UiLocality::Cloud));

        let serialized = serde_json::to_string(&redacted).unwrap();
        assert!(!serialized.contains("password123"));
        assert!(!serialized.contains("AIzaSySUPERSECRET"));
        assert!(!serialized.contains("SECRET WINDOW TITLE"));

        // When privacy_mode is false, reply is preserved (still without tool args/data/window title).
        let visible = recent_turn_from_record(&turn, false);
        assert_eq!(
            visible.reply.as_deref(),
            Some("Your clipboard says password123.")
        );
        let visible_json = serde_json::to_string(&visible).unwrap();
        assert!(!visible_json.contains("AIzaSySUPERSECRET"));
        assert!(!visible_json.contains("SECRET WINDOW TITLE"));
    }

    #[test]
    fn rms_audio_level_noise_gate_smoothing_and_throttled_writer() {
        // Silence and very low background noise gate strictly to 0.0.
        assert_eq!(pcm_rms_level(&[]), 0.0);
        assert_eq!(pcm_rms_level(&vec![0i16; 512]), 0.0);
        assert_eq!(pcm_rms_level(&vec![150i16; 512]), 0.0); // ~0.0046 RMS (-46.8 dBFS)

        // Moderate speech sits cleanly mid-scale; loud speech approaches 1.0.
        let moderate: Vec<i16> = (0..512)
            .map(|i| ((i as f32 * 0.25).sin() * 3500.0) as i16)
            .collect();
        let mod_lvl = pcm_rms_level(&moderate);
        assert!(
            (0.25..=0.70).contains(&mod_lvl),
            "moderate speech level={mod_lvl}"
        );

        let loud: Vec<i16> = (0..512)
            .map(|i| ((i as f32 * 0.25).sin() * 22_000.0) as i16)
            .collect();
        let loud_lvl = pcm_rms_level(&loud);
        assert!(loud_lvl > 0.90 && loud_lvl <= 1.0, "loud level={loud_lvl}");

        // Attack is faster than release smoothing.
        let risen = smooth_audio_level(0.0, 1.0);
        let decayed = smooth_audio_level(1.0, 0.0);
        assert!(risen > 0.5 && (1.0 - decayed) < risen);

        // Throttled tmpfs writer writes on first frame, skips within 65ms, writes after 65ms,
        // and resets cleanly to "0.00\n".
        let root = std::env::temp_dir().join(format!("orca-lvl-{}", uuid::Uuid::new_v4()));
        let level_path = root.join("orca").join("level");
        let mut writer = AudioLevelWriter::with_interval(level_path.clone(), Duration::from_millis(65));
        let t0 = Instant::now();

        let (lvl1, wrote1) = writer.push_samples_at(&loud, t0);
        assert!(wrote1 && lvl1 > 0.4);
        let content1 = fs::read_to_string(&level_path).unwrap();
        assert!(content1.ends_with('\n'));
        let parsed1: f32 = content1.trim().parse().unwrap();
        assert!(parsed1 > 0.4 && parsed1 <= 1.0);

        // 20ms later: throttled (no file write).
        let (_, wrote2) = writer.push_samples_at(&moderate, t0 + Duration::from_millis(20));
        assert!(!wrote2);

        // 70ms later: writes updated level.
        let (_, wrote3) = writer.push_samples_at(&loud, t0 + Duration::from_millis(70));
        assert!(wrote3);

        // Reset writes "0.00\n" immediately.
        writer.reset();
        assert_eq!(fs::read_to_string(&level_path).unwrap(), "0.00\n");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&level_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn publisher_schema_recent_turns_order_generation_guard_and_auto_idle() {
        let root = std::env::temp_dir().join(format!("orca-pub-{}", uuid::Uuid::new_v4()));
        let ui_path = root.join("orca").join("ui_state.json");
        let ledger = Ledger::open_in_memory().unwrap();

        // Insert 10 turns so we verify capping to 8 newest-first.
        for i in 0..10 {
            let route = if i % 2 == 0 {
                RouteKind::T0Fixed
            } else {
                RouteKind::GeminiFlash
            };
            let t = sample_turn(
                &format!("turn-{i:02}"),
                &format!("2026-11-28T18:00:{i:02}Z"),
                route,
                &format!("utterance {i}"),
                &format!("reply {i}"),
                vec![],
            );
            ledger.insert_turn(&t).unwrap();
        }

        let pub_arc = UiStatePublisher::new(
            ui_path.clone(),
            Some("gemini-3.5-flash-lite"),
            "kokoro",
            false,
            false,
            false,
            Some(&ledger),
        );

        // Validate exact JSON schema keys and values on disk.
        let raw: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&ui_path).unwrap()).unwrap();
        assert_eq!(raw["version"], 1);
        assert_eq!(raw["state"], "idle");
        assert!(raw["trigger_mode"].is_null());
        assert_eq!(raw["model_id"], "gemini-3.5-flash-lite");
        assert_eq!(raw["tts_engine"], "kokoro");
        assert_eq!(raw["stats_turns_total"], 10);
        assert_eq!(raw["stats_t0_hit_rate_pct"], 50.0);
        assert_eq!(raw["stats_p50_ttfa_ms"], 285);
        let recent = raw["recent_turns"].as_array().unwrap();
        assert_eq!(recent.len(), MAX_RECENT_TURNS);
        assert_eq!(recent[0]["id"], "turn-09"); // newest first
        assert_eq!(recent[0]["locality"], "cloud");
        assert_eq!(recent[1]["id"], "turn-08");
        assert_eq!(recent[1]["locality"], "local");

        // Turn lifecycle + barge-in generation protection.
        let turn_gen = pub_arc.begin_turn(UiTriggerMode::Cli, "what time is it");
        pub_arc.set_thinking(
            turn_gen,
            Some(UiRoute::GeminiFlash),
            Some("gemini-3.5-flash-lite"),
        );
        assert_eq!(pub_arc.current_state(), UiPresenceState::Thinking);

        pub_arc.set_tool_running(turn_gen, "get_desktop_status", None, None);
        assert_eq!(pub_arc.snapshot().tool_name.as_deref(), Some("get_desktop_status"));

        pub_arc.set_speaking(
            turn_gen,
            Some("It's 11:50 PM."),
            Some(UiRoute::T0Fixed),
            None,
            None,
            None,
            false,
        );
        pub_arc.record_first_audio(turn_gen, 240, None);
        assert_eq!(pub_arc.snapshot().ttfa_ms, Some(240));
        assert_eq!(pub_arc.snapshot().locality, Some(UiLocality::Local));

        // Barge-in starts a new Listening session -> stale finish_turn MUST NOT overwrite Listening!
        let _listen_gen = pub_arc.set_listening(UiTriggerMode::Toggle);
        assert_eq!(pub_arc.current_state(), UiPresenceState::Listening);

        let completed = sample_turn(
            "turn-10",
            "2026-11-28T18:01:00Z",
            RouteKind::Cancelled,
            "what time is it",
            "Cancelled.",
            vec![],
        );
        ledger.insert_turn(&completed).unwrap();
        pub_arc.finish_turn(turn_gen, &completed, &ledger, false, false);

        // State stayed Listening, while ledger stats & recent_turns refreshed!
        let after = pub_arc.snapshot();
        assert_eq!(after.state, UiPresenceState::Listening);
        assert_eq!(after.stats_turns_total, 11);
        assert_eq!(after.recent_turns[0].id, "turn-10");

        // transition_to_idle_if_gen ignores stale generation and resets matching generation.
        assert!(!pub_arc.transition_to_idle_if_gen(turn_gen));
        assert_eq!(pub_arc.current_state(), UiPresenceState::Listening);
        let cur = pub_arc.current_generation();
        assert!(pub_arc.transition_to_idle_if_gen(cur));
        assert_eq!(pub_arc.current_state(), UiPresenceState::Idle);
        assert!(pub_arc.snapshot().trigger_mode.is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn publisher_sanitizes_active_and_recent_jobs_and_handles_job_announcement_barge_in() {
        let root = std::env::temp_dir().join(format!("orca-ui-jobs-{}", uuid::Uuid::new_v4()));
        let ui_path = root.join("orca").join("ui_state.json");

        let pub_arc = UiStatePublisher::new(
            ui_path.clone(),
            Some("gemini-3.5-flash-lite"),
            "kokoro",
            false,
            false,
            false,
            None,
        );

        let initial_seq = pub_arc.snapshot().seq;
        assert!(initial_seq >= 1);

        let running_job = JobSummary {
            id: "job-active-01".to_string(),
            harness: "agy".to_string(),
            conversation_id: Some("conv_valid-1234".to_string()),
            title: "  Fix\t\x07tests\u{202E}in demo-app  ".to_string(),
            goal: "SECRET_RAW_GOAL_PROMPT_SHOULD_NOT_APPEAR".to_string(),
            workdir: "/home/orca/Work/secret_path".to_string(),
            mode: JobMode::Execute,
            effort: JobEffort::High,
            status: JobStatus::Running,
            current_step: Some("Running\ncargo test".to_string()),
            summary: None,
            error_text: None,
            created_at_utc: "2026-11-28T18:00:00Z".to_string(),
            started_at_utc: Some("2026-11-28T18:00:01Z".to_string()),
            finished_at_utc: None,
            duration_ms: None,
            worktree_state: None,
            diff_stat: None,
        };

        let mut recent_jobs = Vec::new();
        for i in 0..8 {
            recent_jobs.push(JobSummary {
                id: format!("job-done-{i:02}"),
                harness: "agy".to_string(),
                conversation_id: if i == 0 {
                    Some("bad conv; rm -rf".to_string()) // invalid id -> stripped to null!
                } else {
                    Some(format!("conv-done-{i:02}"))
                },
                title: format!("Completed task {i}"),
                goal: "SECRET_GOAL".to_string(),
                workdir: "/home/orca/Work/orca".to_string(),
                mode: JobMode::Plan,
                effort: JobEffort::Low,
                status: JobStatus::Completed,
                current_step: None,
                summary: Some(format!("Summary for task {i}")),
                error_text: None,
                created_at_utc: format!("2026-11-28T18:00:{i:02}Z"),
                started_at_utc: None,
                finished_at_utc: Some(format!("2026-11-28T18:01:{i:02}Z")),
                duration_ms: Some(4200),
                worktree_state: if i == 1 {
                    Some("pending_review".to_string())
                } else {
                    None
                },
                diff_stat: if i == 1 {
                    Some("2 files changed, 10 insertions(+)".to_string())
                } else {
                    None
                },
            });
        }

        pub_arc.update_jobs(&[running_job], &recent_jobs);

        let raw_text = fs::read_to_string(&ui_path).unwrap();
        assert!(!raw_text.contains("SECRET_RAW_GOAL_PROMPT_SHOULD_NOT_APPEAR"));
        assert!(!raw_text.contains("/home/orca/Work/secret_path"));
        assert!(!raw_text.contains("bad conv; rm -rf"));

        let raw: serde_json::Value = serde_json::from_str(&raw_text).unwrap();
        assert!(raw["seq"].as_u64().unwrap() > initial_seq);
        assert_eq!(raw["active_jobs"].as_array().unwrap().len(), 1);
        assert_eq!(raw["active_jobs"][0]["title"], "Fix testsin demo-app");
        assert_eq!(raw["active_jobs"][0]["current_step"], "Running cargo test");
        assert_eq!(raw["active_jobs"][0]["conversation_id"], "conv_valid-1234");
        assert_eq!(raw["recent_jobs"].as_array().unwrap().len(), MAX_RECENT_JOBS);
        assert!(raw["recent_jobs"][0]["conversation_id"].is_null());
        assert_eq!(raw["recent_jobs"][1]["conversation_id"], "conv-done-01");

        // Job announcement transitions pill to `job_done` with structured metadata.
        let ann_gen = pub_arc.begin_job_announcement(
            "job-done-01",
            "Completed task 1",
            JobStatus::Completed,
            "Your task Completed task 1 is done — results are ready.",
        );
        let snap = pub_arc.snapshot();
        assert_eq!(snap.state, UiPresenceState::JobDone);
        assert_eq!(
            snap.job_announcement.as_ref().unwrap().job_id,
            "job-done-01"
        );
        assert_eq!(
            snap.job_announcement.as_ref().unwrap().status,
            JobStatus::Completed
        );

        // User barge-in clears job_announcement and prevents stale finish_job_announcement from clobbering Listening.
        let _listen_gen = pub_arc.set_listening(UiTriggerMode::Ptt);
        pub_arc.finish_job_announcement(ann_gen);
        let after = pub_arc.snapshot();
        assert_eq!(after.state, UiPresenceState::Listening);
        assert!(after.job_announcement.is_none());
        // Persistent job feeds MUST survive transient state transitions!
        assert_eq!(after.active_jobs.len(), 1);
        assert_eq!(after.recent_jobs.len(), MAX_RECENT_JOBS);
        assert_eq!(
            after.recent_jobs[1].worktree_state.as_deref(),
            Some("pending_review")
        );
        assert_eq!(
            after.recent_jobs[1].diff_stat.as_deref(),
            Some("2 files changed, 10 insertions(+)")
        );

        // A2UI active_overlay and drawer_surfaces serialize cleanly and survive transient pill transitions.
        let overlay = crate::a2ui::build_execute_approval_surface(
            "Edit README",
            "~/Work/orca",
            "agy",
            JobEffort::Low,
            crate::a2ui::ApprovalIsolation::GitWorktree,
            1_700_000_000_000,
        );
        let crash_card = crate::a2ui::build_crash_triage_surface(
            9999,
            "demo-app",
            "/usr/bin/demo-app",
            "SIGSEGV",
            1_700_000_000_100,
        );
        pub_arc.update_surfaces(Some(overlay.clone()), vec![crash_card.clone()]);
        pub_arc.update_thread_state(2, Some("continue_thread"));
        pub_arc.set_idle();

        let disk_raw: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&ui_path).unwrap()).unwrap();
        assert_eq!(disk_raw["active_overlay"]["surface_id"], overlay.surface_id);
        assert_eq!(disk_raw["drawer_surfaces"][0]["surface_id"], crash_card.surface_id);
        assert_eq!(disk_raw["active_thread_turns"], 2);
        assert_eq!(disk_raw["discourse_mode"], "continue_thread");

        pub_arc.update_thread_state(0, None);
        let after_reset: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&ui_path).unwrap()).unwrap();
        assert_eq!(after_reset["active_thread_turns"], 0);
        assert!(after_reset["discourse_mode"].is_null());

        // Live `browser_activity` serializes cleanly and clears when browser disconnects.
        pub_arc.update_browser_connected(true);
        pub_arc.update_browser_activity(Some("Clicking 'Copy'…"));
        let with_act: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&ui_path).unwrap()).unwrap();
        assert_eq!(with_act["browser_connected"], true);
        assert_eq!(with_act["browser_activity"], "Clicking 'Copy'…");

        pub_arc.update_browser_connected(false);
        let after_disc: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&ui_path).unwrap()).unwrap();
        assert_eq!(after_disc["browser_connected"], false);
        assert!(after_disc["browser_activity"].is_null());

        // Full-duplex flags serialize cleanly; `awaiting_followup` clears on idle while
        // `conversation_mode` and `duplex_barge_in_armed` persist across turns.
        pub_arc.update_duplex_state(true, true);
        let _ = pub_arc.set_followup_listening(UiTriggerMode::Ptt);
        let with_duplex: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&ui_path).unwrap()).unwrap();
        assert_eq!(with_duplex["state"], "listening");
        assert_eq!(with_duplex["conversation_mode"], true);
        assert_eq!(with_duplex["duplex_barge_in_armed"], true);
        assert_eq!(with_duplex["awaiting_followup"], true);

        pub_arc.set_idle();
        let after_idle: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&ui_path).unwrap()).unwrap();
        assert_eq!(after_idle["state"], "idle");
        assert_eq!(after_idle["conversation_mode"], true);
        assert_eq!(after_idle["duplex_barge_in_armed"], true);
        assert_eq!(after_idle["awaiting_followup"], false);

        // M5: `active_glance` and `usage_summary` serialize cleanly under exact wire keys.
        let glance_card = crate::a2ui::build_grounded_answer_surface(
            "Rust 1.87",
            "web search",
            "Rust 1.87 is the latest stable release.",
            &["rust-lang.org".to_string()],
            "Rust 1.87 is the latest stable release.",
        )
        .unwrap();
        pub_arc.set_surfaces_with_glance(None, vec![glance_card.clone()], Some(glance_card.clone()));
        pub_arc.set_usage_summary(UiUsageSummary {
            today_turns: 14,
            today_local_pct: 71,
            today_est_cost_usd: 0.0012,
            today_tokens: 4200,
            active_timers: 2,
        });
        let with_m5: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&ui_path).unwrap()).unwrap();
        assert_eq!(with_m5["active_glance"]["surface_id"], glance_card.surface_id);
        assert_eq!(with_m5["drawer_surfaces"][0]["surface_id"], glance_card.surface_id);
        assert_eq!(with_m5["usage_summary"]["today_turns"], 14);
        assert_eq!(with_m5["usage_summary"]["today_local_pct"], 71);
        assert_eq!(with_m5["usage_summary"]["today_tokens"], 4200);
        assert_eq!(with_m5["usage_summary"]["active_timers"], 2);

        let _ = fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn publisher_file_index_summary_publishes_atomically_and_skips_redundant_writes() {
        let root = std::env::temp_dir().join(format!("orca-ui-fileidx-{}", uuid::Uuid::new_v4()));
        let ui_path = root.join("orca").join("ui_state.json");

        let pub_arc = UiStatePublisher::new(
            ui_path.clone(),
            Some("gemini-3.5-flash-lite"),
            "kokoro",
            false,
            false,
            false,
            None,
        );

        // Default snapshot omits `file_index_summary` cleanly (skip_serializing_if = None).
        let raw_initial: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&ui_path).unwrap()).unwrap();
        assert!(raw_initial.get("file_index_summary").is_none());
        let seq0 = pub_arc.snapshot().seq;

        // Setting None when already None skips redundant disk write.
        pub_arc.set_file_index_summary(None);
        assert_eq!(pub_arc.snapshot().seq, seq0);

        // Publish scanning summary (with dirty chars in last_scan_label to verify sanitization).
        let scanning = UiFileIndexSummary {
            state: "scanning".to_string(),
            roots_done: 3,
            roots_total: 6,
            total_files: 64,
            total_folders: 12,
            total_snippets: 18,
            watched_dirs: 3,
            degraded_dirs: 1,
            last_scan_label: "  scanning...\n\u{202E}  ".to_string(),
        };
        pub_arc.set_file_index_summary(Some(scanning.clone()));
        let seq1 = pub_arc.snapshot().seq;
        assert_eq!(seq1, seq0 + 1);
        let raw_scan: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&ui_path).unwrap()).unwrap();
        assert_eq!(raw_scan["file_index_summary"]["state"], "scanning");
        assert_eq!(raw_scan["file_index_summary"]["roots_done"], 3);
        assert_eq!(raw_scan["file_index_summary"]["roots_total"], 6);
        assert_eq!(raw_scan["file_index_summary"]["total_files"], 64);
        assert_eq!(raw_scan["file_index_summary"]["total_folders"], 12);
        assert_eq!(raw_scan["file_index_summary"]["total_snippets"], 18);
        assert_eq!(raw_scan["file_index_summary"]["watched_dirs"], 3);
        assert_eq!(raw_scan["file_index_summary"]["degraded_dirs"], 1);
        assert_eq!(raw_scan["file_index_summary"]["last_scan_label"], "scanning...");

        // Re-publishing identical summary skips redundant disk write (seq unchanged).
        pub_arc.set_file_index_summary(Some(scanning));
        assert_eq!(pub_arc.snapshot().seq, seq1);

        // Updating to ready persists and survives transient set_idle().
        let ready = UiFileIndexSummary {
            state: "ready".to_string(),
            roots_done: 6,
            roots_total: 6,
            total_files: 120,
            total_folders: 30,
            total_snippets: 42,
            watched_dirs: 6,
            degraded_dirs: 0,
            last_scan_label: "just now".to_string(),
        };
        pub_arc.set_file_index_summary(Some(ready.clone()));
        let seq2 = pub_arc.snapshot().seq;
        assert_eq!(seq2, seq1 + 1);
        pub_arc.set_idle();
        assert_eq!(pub_arc.snapshot().file_index_summary, Some(ready));

        // Unknown state normalizes safely to "idle".
        pub_arc.set_file_index_summary(Some(UiFileIndexSummary {
            state: "bogus".to_string(),
            roots_done: 0,
            roots_total: 6,
            total_files: 0,
            total_folders: 0,
            total_snippets: 0,
            watched_dirs: 0,
            degraded_dirs: 0,
            last_scan_label: "".to_string(),
        }));
        assert_eq!(
            pub_arc.snapshot().file_index_summary.as_ref().unwrap().state,
            "idle"
        );

        // Clearing back to None removes the JSON key and skips redundant None writes.
        pub_arc.set_file_index_summary(None);
        let seq_cleared = pub_arc.snapshot().seq;
        let raw_cleared: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&ui_path).unwrap()).unwrap();
        assert!(raw_cleared.get("file_index_summary").is_none());
        pub_arc.set_file_index_summary(None);
        assert_eq!(pub_arc.snapshot().seq, seq_cleared);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn m4_k36_turn_uses_sensitive_grounding_covers_files_recall_and_bluetooth() {
        for sensitive_tool in [
            "read_clipboard",
            "write_clipboard",
            "screen_inspect",
            "system_inspect",
            "get_job_details",
            "web_search",
            "bluetooth_control",
            "file_find",
            "file_open",
            "file_preview",
            "memory_list",
            "memory_save",
            "memory_forget",
            "memory_recall",
            "browser_read_page",
            "browser_list_tabs",
            "browser_navigate",
            "browser_act",
            "browser_badges",
            "browser_copy_page",
            "browser_switch_tab",
            "browser_media",
            "browser_tab_control",
        ] {
            let turn = sample_turn(
                "t-sens",
                "2026-12-01T10:00:00Z",
                RouteKind::GeminiFlash,
                "check something",
                "SECRET_REPLY",
                vec![ToolResult {
                    name: sensitive_tool.into(),
                    args: json!({}),
                    risk: RiskClass::ReadOnly,
                    ok: true,
                    exec_ms: 2,
                    summary: "ok".into(),
                    data: None,
                }],
            );
            assert!(
                turn_uses_sensitive_grounding(&turn),
                "K36: turn_uses_sensitive_grounding MUST return true for '{sensitive_tool}'"
            );
            let redacted = recent_turn_from_record(&turn, true);
            assert_eq!(redacted.reply.as_deref(), Some(PRIVACY_REDACTED_REPLY));
        }

        for benign in ["volume_adjust", "workspace_switch", "file_index_status", "timer_list"] {
            let turn = sample_turn(
                "t-safe",
                "2026-12-01T10:00:00Z",
                RouteKind::T0Fixed,
                "raise volume",
                "Turned volume up.",
                vec![ToolResult {
                    name: benign.into(),
                    args: json!({}),
                    risk: RiskClass::Safe,
                    ok: true,
                    exec_ms: 1,
                    summary: "ok".into(),
                    data: None,
                }],
            );
            assert!(
                !turn_uses_sensitive_grounding(&turn),
                "'{benign}' should NOT be marked sensitive"
            );
        }
    }

    #[test]
    fn m4_k26_full_transcript_ask_again_replay_and_privacy_suppression() {
        // 1. Short transcript (<= 400 chars): `full_transcript` is None and omitted from JSON!
        let short_turn = sample_turn(
            "t-short",
            "2026-12-01T10:00:00Z",
            RouteKind::GeminiFlash,
            "What is the weather in Tokyo?",
            "It is 20C.",
            vec![],
        );
        let short_ui = recent_turn_from_record(&short_turn, false);
        assert!(short_ui.full_transcript.is_none());
        let short_json = serde_json::to_string(&short_ui).unwrap();
        assert!(!short_json.contains("full_transcript"));

        // 2. Long transcript (500 chars, privacy_mode=false): `transcript` truncated to 400 chars,
        //    `full_transcript` preserves all 500 sanitized chars!
        let long_prompt = format!("Please inspect this long prompt: {}", "a".repeat(467));
        assert_eq!(long_prompt.chars().count(), 500);
        let long_turn = sample_turn(
            "t-long",
            "2026-12-01T10:01:00Z",
            RouteKind::GeminiFlash,
            &long_prompt,
            "Done.",
            vec![],
        );
        let long_ui = recent_turn_from_record(&long_turn, false);
        assert_eq!(long_ui.transcript.chars().count(), MAX_TRANSCRIPT_CHARS);
        assert!(long_ui.transcript.ends_with('…'));
        assert_eq!(long_ui.full_transcript.as_deref(), Some(long_prompt.as_str()));
        let long_json = serde_json::to_string(&long_ui).unwrap();
        assert!(long_json.contains("\"full_transcript\""));

        // 3. Very long transcript (> 4096 chars with bidi/control chars, privacy_mode=false):
        //    `full_transcript` strips bidi/control chars and caps cleanly at 4096 Unicode scalars.
        let huge_prompt = format!("start\u{202E}\n\t{}", "é".repeat(5000));
        let huge_turn = sample_turn(
            "t-huge",
            "2026-12-01T10:02:00Z",
            RouteKind::GeminiFlash,
            &huge_prompt,
            "Done.",
            vec![],
        );
        let huge_ui = recent_turn_from_record(&huge_turn, false);
        let full = huge_ui.full_transcript.as_deref().expect("full_transcript populated");
        assert_eq!(full.chars().count(), MAX_FULL_TRANSCRIPT_CHARS);
        assert!(full.ends_with('…'));
        assert!(!full.contains('\u{202E}'));
        assert!(!full.contains('\n'));

        // 4. Privacy mode suppresses `full_transcript` (for BOTH normal and sensitive turns!).
        let priv_ui = recent_turn_from_record(&long_turn, true);
        assert!(priv_ui.full_transcript.is_none());
        let priv_json = serde_json::to_string(&priv_ui).unwrap();
        assert!(!priv_json.contains("full_transcript"));

        let sens_long_turn = sample_turn(
            "t-sens-long",
            "2026-12-01T10:03:00Z",
            RouteKind::GeminiFlash,
            &long_prompt,
            "SECRET_REPLY",
            vec![ToolResult {
                name: "file_find".into(),
                args: json!({ "query": "tax" }),
                risk: RiskClass::ReadOnly,
                ok: true,
                exec_ms: 2,
                summary: "ok".into(),
                data: None,
            }],
        );
        let sens_priv_ui = recent_turn_from_record(&sens_long_turn, true);
        assert!(sens_priv_ui.full_transcript.is_none());
        assert_eq!(sens_priv_ui.reply.as_deref(), Some(PRIVACY_REDACTED_REPLY));
    }

    #[test]
    fn glow_mode_serializes_survives_transitions_and_defaults_on_legacy_json() {
        let root = std::env::temp_dir().join(format!("orca-ui-glow-{}", uuid::Uuid::new_v4()));
        let path = root.join("orca").join("ui_state.json");

        // Default publisher uses `GlowMode::Pill`.
        let pub_default = UiStatePublisher::new(
            path.clone(),
            Some("gemini-3.5-flash-lite"),
            "noop",
            false,
            false,
            false,
            None,
        );
        assert_eq!(pub_default.snapshot().glow_mode, GlowMode::Pill);
        let raw_default: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(raw_default["glow_mode"], "pill");

        // Updating to `Edge` persists and survives transient pill transitions.
        pub_default.set_glow_mode(GlowMode::Edge);
        pub_default.set_listening(UiTriggerMode::Ptt);
        pub_default.set_idle();
        assert_eq!(pub_default.snapshot().glow_mode, GlowMode::Edge);
        let raw_edge: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(raw_edge["glow_mode"], "edge");

        // `new_with_glow_mode` persists `Off` immediately on creation.
        let path_off = root.join("orca").join("ui_state_off.json");
        let pub_off = UiStatePublisher::new_with_glow_mode(
            path_off.clone(),
            Some("gemini-3.5-flash-lite"),
            "noop",
            false,
            false,
            false,
            None,
            GlowMode::Off,
        );
        assert_eq!(pub_off.snapshot().glow_mode, GlowMode::Off);
        let raw_off: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&path_off).unwrap()).unwrap();
        assert_eq!(raw_off["glow_mode"], "off");

        // Legacy JSON missing `glow_mode` deserializes cleanly to `GlowMode::Pill`.
        let mut legacy = raw_off;
        legacy.as_object_mut().unwrap().remove("glow_mode");
        let parsed: UiStateSnapshot = serde_json::from_value(legacy).unwrap();
        assert_eq!(parsed.glow_mode, GlowMode::Pill);

        let _ = fs::remove_dir_all(&root);
    }
}
