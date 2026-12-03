//! Superwhisper ASR integration (`superwhisper transcribe <wav_path>`, strictly without `--insert`).
//!
//! Verified against `/opt/superwhisper/bin/superwhisper`:
//! - `superwhisper transcribe <wav>` enqueues transcription asynchronously and prints JSON such as
//!   `{"ok": true, "session_id": <n>}` (or `{"state": "queued", "session_id": <n>}` /
//!   `{"state": "skipped", "reason": "worker queue busy"}`), while direct-text responses are also
//!   supported.
//! - For queued jobs, `AsrEngine` captures a pre-submit baseline from `superwhisper status`, polls
//!   `superwhisper status` until a strictly fresh `last` dictation appears (fetching the full text
//!   via `superwhisper read` if `status` reports `truncated: true`), and NEVER returns a stale
//!   previous dictation if the job produces silence or fails.

use std::ffi::OsString;
use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use thiserror::Error;
use tracing::{debug, warn};

use crate::audio::read_wav_duration_ms;
use crate::types::{AsrConfig, AsrResult};

/// Default polling interval while waiting for an asynchronous Superwhisper transcription job.
const DEFAULT_POLL_INTERVAL: Duration = Duration::from_millis(50);
/// Grace window after Superwhisper returns to an idle phase without updating `last` before
/// concluding that the job produced no speech (prevents returning stale dictations or timing out).
const DEFAULT_IDLE_GRACE: Duration = Duration::from_millis(300);
/// Maximum time allowed for a single `superwhisper status` or `superwhisper read` probe.
const STATUS_PROBE_MAX_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, Error)]
pub enum AsrError {
    #[error("audio file does not exist: {0}")]
    MissingAudioFile(String),
    #[error("failed to invoke superwhisper ({bin}): {source}")]
    SpawnFailed {
        bin: String,
        #[source]
        source: std::io::Error,
    },
    #[error("superwhisper transcribe timed out after {0}s")]
    Timeout(u64),
    #[error("superwhisper transcribe failed (status {code:?}): {stderr}")]
    CommandFailed { code: Option<i32>, stderr: String },
    #[error("superwhisper returned error: {0}")]
    RemoteError(String),
    #[error("superwhisper produced an empty transcript")]
    EmptyTranscript,
}

impl AsrError {
    /// Returns `true` when transcription produced no speech/silence rather than a real
    /// Superwhisper failure (missing binary, daemon crash, timeout, or busy queue).
    pub fn is_no_speech(&self) -> bool {
        match self {
            Self::EmptyTranscript => true,
            Self::RemoteError(msg) => {
                let lower = msg.to_ascii_lowercase();
                lower.contains("no speech")
                    || lower.contains("empty transcript")
                    || lower.contains("silence")
                    || lower.contains("too short")
            }
            _ => false,
        }
    }
}

/// Parsed transcript fields extracted from `superwhisper transcribe` / `status` / `read`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedTranscript {
    pub text: String,
    pub audio_duration_ms: Option<i64>,
}

/// Classification of the immediate stdout reply from `superwhisper transcribe <wav>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TranscribeReply {
    /// Transcript returned synchronously on stdout.
    Direct(ParsedTranscript),
    /// Transcription job accepted/queued asynchronously by the Superwhisper daemon.
    Queued { session_id: Option<String> },
}

/// Identifying fields of Superwhisper's `last` dictation snapshot used to guarantee that a stale
/// dictation from an earlier session is never returned as the result of a new `transcribe` call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LastDictationFingerprint {
    /// Timestamp in integer milliseconds (normalized from Unix seconds float/int).
    pub created_at_ms: Option<i64>,
    pub session_id: Option<String>,
    pub raw_text: Option<String>,
    pub audio_duration_ms: Option<i64>,
    pub release_to_text_ms: Option<i64>,
}

/// Parsed `last` dictation entry from `superwhisper status` or `superwhisper read`.
#[derive(Debug, Clone, PartialEq)]
pub struct LastDictationSnapshot {
    pub fingerprint: LastDictationFingerprint,
    pub created_at_secs: Option<f64>,
    pub text: Option<String>,
    pub error: Option<String>,
    pub audio_duration_ms: Option<i64>,
    pub truncated: bool,
}

/// Parsed output of `superwhisper status`.
#[derive(Debug, Clone, PartialEq)]
pub struct StatusSnapshot {
    pub ready: Option<bool>,
    pub phase: Option<String>,
    pub session_id: Option<String>,
    pub last: Option<LastDictationSnapshot>,
}

/// Builds the exact argument vector passed to `superwhisper` for transcription.
///
/// SECURITY / UX INVARIANT: `--insert` is NEVER included so Superwhisper never
/// auto-pastes spoken commands into the user's active desktop window.
pub fn build_transcribe_args(wav_path: &Path) -> Vec<OsString> {
    vec![
        OsString::from("transcribe"),
        wav_path.as_os_str().to_owned(),
    ]
}

/// Builds the argument vector passed to `superwhisper status`.
pub fn build_status_args() -> Vec<OsString> {
    vec![OsString::from("status")]
}

/// Builds the argument vector passed to `superwhisper read`.
pub fn build_read_args() -> Vec<OsString> {
    vec![OsString::from("read")]
}

/// Superwhisper CLI ASR engine wrapper.
#[derive(Debug, Clone)]
pub struct AsrEngine {
    config: AsrConfig,
    poll_interval: Duration,
    idle_grace: Duration,
}

impl AsrEngine {
    pub fn new(config: AsrConfig) -> Self {
        Self {
            config,
            poll_interval: DEFAULT_POLL_INTERVAL,
            idle_grace: DEFAULT_IDLE_GRACE,
        }
    }

    #[cfg(test)]
    fn with_poll_timings(config: AsrConfig, poll_interval: Duration, idle_grace: Duration) -> Self {
        Self {
            config,
            poll_interval,
            idle_grace,
        }
    }

    pub fn config(&self) -> &AsrConfig {
        &self.config
    }

    /// Transcribes `wav_path` via `superwhisper transcribe <wav_path>` (never `--insert`).
    /// Supports both direct synchronous transcript responses and Superwhisper's real async
    /// queued-job protocol (`{"ok": true, "session_id": N}` + `status`/`read` polling without ever
    /// returning a stale previous dictation).
    pub async fn transcribe(&self, wav_path: &Path) -> Result<AsrResult, AsrError> {
        if !wav_path.is_file() {
            return Err(AsrError::MissingAudioFile(wav_path.display().to_string()));
        }

        let header_duration_ms = read_wav_duration_ms(wav_path);
        let args = build_transcribe_args(wav_path);
        debug_assert!(
            !args.iter().any(|a| a == "--insert"),
            "superwhisper transcribe must never pass --insert"
        );

        let timeout_secs = self.config.timeout_secs.max(1);
        let started = Instant::now();
        let deadline = started + Duration::from_secs(timeout_secs);

        // Capture a best-effort pre-submit baseline snapshot so queued jobs can strictly reject
        // any pre-existing dictation in Superwhisper's `last.json`.
        let baseline_status = self.probe_status(deadline).await;
        let baseline_known = baseline_status.is_some();
        let baseline_last = baseline_status
            .as_ref()
            .and_then(|s| s.last.as_ref())
            .map(|l| l.fingerprint.clone());
        let submit_epoch_secs = current_unix_secs();

        let output = self
            .run_superwhisper(&args, deadline, timeout_secs, wav_path)
            .await?;

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);

        if !output.status.success() {
            // Superwhisper sometimes emits structured JSON errors on stdout even with non-zero exit.
            if let Err(AsrError::RemoteError(msg)) = parse_transcribe_reply(&stdout) {
                return Err(AsrError::RemoteError(msg));
            }
            let detail = if !stderr.trim().is_empty() {
                stderr.trim().to_string()
            } else {
                stdout.trim().to_string()
            };
            return Err(AsrError::CommandFailed {
                code: output.status.code(),
                stderr: detail,
            });
        }

        let parsed = match parse_transcribe_reply(&stdout)? {
            TranscribeReply::Direct(parsed) => parsed,
            TranscribeReply::Queued { session_id } => {
                debug!(
                    session_id = ?session_id,
                    baseline_known,
                    "superwhisper queued transcription job; polling status for fresh result"
                );
                self.poll_queued_transcription(
                    baseline_known,
                    baseline_last.as_ref(),
                    submit_epoch_secs,
                    session_id.as_deref(),
                    deadline,
                    timeout_secs,
                )
                .await?
            }
        };

        let latency_asr_ms = started.elapsed().as_millis() as i64;
        let audio_duration_ms = header_duration_ms.or(parsed.audio_duration_ms);

        debug!(
            latency_asr_ms,
            audio_duration_ms,
            chars = parsed.text.len(),
            "superwhisper transcription complete"
        );

        Ok(AsrResult {
            transcript_raw: parsed.text,
            latency_asr_ms,
            audio_duration_ms,
        })
    }

    async fn run_superwhisper(
        &self,
        args: &[OsString],
        deadline: Instant,
        timeout_secs: u64,
        wav_path: &Path,
    ) -> Result<std::process::Output, AsrError> {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return Err(AsrError::Timeout(timeout_secs));
        };

        let mut cmd = crate::proc::tokio_command(&self.config.superwhisper_bin);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        match tokio::time::timeout(remaining, cmd.output()).await {
            Ok(Ok(out)) => Ok(out),
            Ok(Err(source)) => Err(AsrError::SpawnFailed {
                bin: self.config.superwhisper_bin.clone(),
                source,
            }),
            Err(_) => {
                warn!(
                    timeout_secs,
                    wav = %wav_path.display(),
                    "superwhisper transcribe timed out"
                );
                Err(AsrError::Timeout(timeout_secs))
            }
        }
    }

    async fn probe_status(&self, deadline: Instant) -> Option<StatusSnapshot> {
        let remaining = deadline.checked_duration_since(Instant::now())?;
        let probe_timeout = remaining.min(STATUS_PROBE_MAX_TIMEOUT);
        if probe_timeout.is_zero() {
            return None;
        }
        let args = build_status_args();
        let mut cmd = crate::proc::tokio_command(&self.config.superwhisper_bin);
        cmd.args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        let out = tokio::time::timeout(probe_timeout, cmd.output())
            .await
            .ok()?
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        parse_status_snapshot(&stdout)
    }

    async fn probe_read(&self, deadline: Instant) -> Option<LastDictationSnapshot> {
        let remaining = deadline.checked_duration_since(Instant::now())?;
        let probe_timeout = remaining.min(STATUS_PROBE_MAX_TIMEOUT);
        if probe_timeout.is_zero() {
            return None;
        }
        let args = build_read_args();
        let mut cmd = crate::proc::tokio_command(&self.config.superwhisper_bin);
        cmd.args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        let out = tokio::time::timeout(probe_timeout, cmd.output())
            .await
            .ok()?
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        parse_read_snapshot(&stdout)
    }

    async fn poll_queued_transcription(
        &self,
        baseline_known: bool,
        baseline_last: Option<&LastDictationFingerprint>,
        submit_epoch_secs: f64,
        queued_session_id: Option<&str>,
        deadline: Instant,
        timeout_secs: u64,
    ) -> Result<ParsedTranscript, AsrError> {
        let mut saw_active_phase = false;
        let mut idle_unchanged_since: Option<Instant> = None;

        loop {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                warn!(
                    timeout_secs,
                    session_id = ?queued_session_id,
                    "timed out waiting for queued superwhisper transcription"
                );
                return Err(AsrError::Timeout(timeout_secs));
            };

            if let Some(status) = self.probe_status(deadline).await {
                let active = is_active_phase(status.phase.as_deref());
                if active {
                    saw_active_phase = true;
                    idle_unchanged_since = None;
                }

                if let Some(candidate) = status.last.as_ref() {
                    if is_fresh_dictation(
                        baseline_known,
                        baseline_last,
                        submit_epoch_secs,
                        queued_session_id,
                        candidate,
                    ) {
                        if let Some(err) = candidate.error.as_ref() {
                            return Err(AsrError::RemoteError(err.clone()));
                        }

                        // `superwhisper status` truncates previews at 2,000 chars (`truncated: true`).
                        // Fetch the full untruncated record from `superwhisper read` only after
                        // confirming freshness, and re-verify freshness on the read snapshot too.
                        let resolved = if candidate.truncated || candidate.text.is_none() {
                            match self.probe_read(deadline).await {
                                Some(full)
                                    if is_fresh_dictation(
                                        baseline_known,
                                        baseline_last,
                                        submit_epoch_secs,
                                        queued_session_id,
                                        &full,
                                    ) =>
                                {
                                    full
                                }
                                _ => candidate.clone(),
                            }
                        } else {
                            candidate.clone()
                        };

                        if let Some(err) = resolved.error {
                            return Err(AsrError::RemoteError(err));
                        }

                        let cleaned = resolved
                            .text
                            .as_deref()
                            .map(clean_transcript)
                            .unwrap_or_default();
                        if cleaned.is_empty() {
                            if active {
                                // Still finishing pipeline; keep polling until idle.
                            } else {
                                return Err(AsrError::EmptyTranscript);
                            }
                        } else {
                            return Ok(ParsedTranscript {
                                text: cleaned,
                                audio_duration_ms: resolved
                                    .audio_duration_ms
                                    .or(candidate.audio_duration_ms),
                            });
                        }
                    }
                }

                if !active {
                    let session_reached = match (queued_session_id, status.session_id.as_deref()) {
                        (Some(q), Some(cur)) => session_id_reached(cur, q),
                        _ => false,
                    };
                    if saw_active_phase || session_reached {
                        let idle_since = *idle_unchanged_since.get_or_insert_with(Instant::now);
                        if idle_since.elapsed() >= self.idle_grace {
                            debug!(
                                session_id = ?queued_session_id,
                                saw_active_phase,
                                "superwhisper returned to idle without updating last.json; treating as empty speech"
                            );
                            return Err(AsrError::EmptyTranscript);
                        }
                    }
                }
            }

            let sleep_for = self.poll_interval.min(remaining);
            if sleep_for.is_zero() {
                return Err(AsrError::Timeout(timeout_secs));
            }
            tokio::time::sleep(sleep_for).await;
        }
    }
}

fn current_unix_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Returns `true` if `cur` matches or numerically exceeds `queued`.
fn session_id_reached(cur: &str, queued: &str) -> bool {
    if cur == queued {
        return true;
    }
    match (cur.parse::<u64>(), queued.parse::<u64>()) {
        (Ok(c), Ok(q)) => c >= q,
        _ => false,
    }
}

/// Returns `true` when Superwhisper's `phase` indicates an active dictation/transcription pipeline.
pub fn is_active_phase(phase: Option<&str>) -> bool {
    let Some(p) = phase.map(|s| s.trim().to_ascii_lowercase()) else {
        return false;
    };
    matches!(
        p.as_str(),
        "recording"
            | "stopping"
            | "transcribing"
            | "vocabulary"
            | "cleaning"
            | "delivering"
            | "warming"
            | "preparing"
            | "queued"
            | "processing"
    )
}

/// Strictly determines whether a `last` dictation snapshot is a fresh result produced after our
/// `transcribe` submission — preventing stale previous dictations from ever being returned.
pub fn is_fresh_dictation(
    baseline_known: bool,
    baseline_last: Option<&LastDictationFingerprint>,
    submit_epoch_secs: f64,
    queued_session_id: Option<&str>,
    candidate: &LastDictationSnapshot,
) -> bool {
    // If both the queued ack and the candidate carry a session_id, they must match.
    if let (Some(qid), Some(cid)) = (
        queued_session_id,
        candidate.fingerprint.session_id.as_deref(),
    ) {
        if cid != qid {
            return false;
        }
    }

    if baseline_known {
        match baseline_last {
            None => true,
            Some(base) => match (candidate.fingerprint.created_at_ms, base.created_at_ms) {
                (Some(cand_ts), Some(base_ts)) => {
                    if cand_ts > base_ts {
                        true
                    } else if cand_ts < base_ts {
                        false
                    } else {
                        // Same timestamp granularity (e.g. integer Unix seconds): fresh only if
                        // another identifying field changed.
                        candidate.fingerprint != *base
                    }
                }
                _ => candidate.fingerprint != *base,
            },
        }
    } else {
        // Pre-submit `status` was unavailable: never accept an old or untimestamped dictation.
        if let (Some(qid), Some(cid)) = (
            queued_session_id,
            candidate.fingerprint.session_id.as_deref(),
        ) {
            if cid == qid {
                return true;
            }
        }
        if let Some(ts) = candidate.created_at_secs {
            // Allow 2.0s slack for integer-second rounding and minor clock jitter.
            return ts >= submit_epoch_secs - 2.0;
        }
        false
    }
}

/// Parses stdout from `superwhisper transcribe <wav>`, distinguishing synchronous direct
/// transcripts from asynchronous queued-job acknowledgements (`{"ok": true, "session_id": N}` or
/// `{"state": "queued", ...}`) and explicit error/skipped responses.
pub fn parse_transcribe_reply(stdout: &str) -> Result<TranscribeReply, AsrError> {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return Err(AsrError::EmptyTranscript);
    }

    // 1. Try parsing the whole trimmed stdout as JSON.
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        return classify_json_reply(&val);
    }

    // 2. Scan lines from bottom up for an embedded JSON payload (in case log lines preceded it).
    for line in trimmed.lines().rev() {
        let candidate = line.trim();
        if (candidate.starts_with('{') && candidate.ends_with('}'))
            || (candidate.starts_with('"') && candidate.ends_with('"'))
        {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(candidate) {
                return classify_json_reply(&val);
            }
        }
    }

    // 3. Plain-text fallback.
    let cleaned = clean_transcript(trimmed);
    if cleaned.is_empty() {
        return Err(AsrError::EmptyTranscript);
    }
    Ok(TranscribeReply::Direct(ParsedTranscript {
        text: cleaned,
        audio_duration_ms: None,
    }))
}

/// Parses direct JSON or plain-text transcript output from `superwhisper`.
///
/// For `superwhisper transcribe` calls that may queue asynchronously, use [`parse_transcribe_reply`].
pub fn parse_superwhisper_output(stdout: &str) -> Result<ParsedTranscript, AsrError> {
    match parse_transcribe_reply(stdout)? {
        TranscribeReply::Direct(parsed) => Ok(parsed),
        TranscribeReply::Queued { .. } => Err(AsrError::EmptyTranscript),
    }
}

/// Parses JSON output from `superwhisper status`.
pub fn parse_status_snapshot(stdout: &str) -> Option<StatusSnapshot> {
    let val = parse_json_payload(stdout)?;
    let map = val.as_object()?;

    let ready = map.get("ready").and_then(|v| v.as_bool());
    let phase = map
        .get("phase")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let session_id = extract_session_id(map);
    let last = map
        .get("last")
        .filter(|v| v.is_object())
        .and_then(parse_last_dictation_value);

    Some(StatusSnapshot {
        ready,
        phase,
        session_id,
        last,
    })
}

/// Parses JSON or plain-text output from `superwhisper read`.
pub fn parse_read_snapshot(stdout: &str) -> Option<LastDictationSnapshot> {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(val) = parse_json_payload(trimmed) {
        if let Some(obj) = val.as_object() {
            if let Some(inner) = obj.get("last").filter(|v| v.is_object()) {
                return parse_last_dictation_value(inner);
            }
            return parse_last_dictation_value(&val);
        }
        if let Some(s) = val.as_str() {
            return Some(LastDictationSnapshot {
                fingerprint: LastDictationFingerprint {
                    created_at_ms: None,
                    session_id: None,
                    raw_text: Some(s.to_string()),
                    audio_duration_ms: None,
                    release_to_text_ms: None,
                },
                created_at_secs: None,
                text: Some(s.to_string()),
                error: None,
                audio_duration_ms: None,
                truncated: false,
            });
        }
        return None;
    }

    Some(LastDictationSnapshot {
        fingerprint: LastDictationFingerprint {
            created_at_ms: None,
            session_id: None,
            raw_text: Some(trimmed.to_string()),
            audio_duration_ms: None,
            release_to_text_ms: None,
        },
        created_at_secs: None,
        text: Some(trimmed.to_string()),
        error: None,
        audio_duration_ms: None,
        truncated: false,
    })
}

fn parse_json_payload(stdout: &str) -> Option<serde_json::Value> {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        return Some(val);
    }
    for line in trimmed.lines().rev() {
        let candidate = line.trim();
        if (candidate.starts_with('{') && candidate.ends_with('}'))
            || (candidate.starts_with('"') && candidate.ends_with('"'))
        {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(candidate) {
                return Some(val);
            }
        }
    }
    None
}

fn parse_last_dictation_value(val: &serde_json::Value) -> Option<LastDictationSnapshot> {
    let map = val.as_object()?;
    let (created_at_secs, created_at_ms) = extract_created_at(map);
    let session_id = extract_session_id(map);
    let audio_duration_ms = extract_audio_duration_ms(map);
    let release_to_text_ms = map
        .get("release_to_text_ms")
        .or_else(|| map.get("releaseToTextMs"))
        .and_then(|v| v.as_i64());
    let truncated = map
        .get("truncated")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let error = extract_error_message(map).or_else(|| {
        map.get("linux")
            .and_then(|v| v.as_object())
            .and_then(extract_error_message)
    });
    let raw_text = extract_raw_text_field(map).map(|s| s.to_string());

    Some(LastDictationSnapshot {
        fingerprint: LastDictationFingerprint {
            created_at_ms,
            session_id,
            raw_text: raw_text.clone(),
            audio_duration_ms,
            release_to_text_ms,
        },
        created_at_secs,
        text: raw_text,
        error,
        audio_duration_ms,
        truncated,
    })
}

const TRANSCRIPT_TEXT_KEYS: &[&str] = &[
    "text",
    "result",
    "transcript",
    "transcription",
    "combined_text",
    "llmResult",
    "rawResult",
    "raw",
];

fn extract_raw_text_field(map: &serde_json::Map<String, serde_json::Value>) -> Option<&str> {
    for key in TRANSCRIPT_TEXT_KEYS {
        if let Some(s) = map.get(*key).and_then(|v| v.as_str()) {
            if !s.trim().is_empty() {
                return Some(s);
            }
        }
    }
    // Check if a transcript key is explicitly present as empty string.
    for key in TRANSCRIPT_TEXT_KEYS {
        if let Some(s) = map.get(*key).and_then(|v| v.as_str()) {
            return Some(s);
        }
    }
    None
}

fn extract_error_message(map: &serde_json::Map<String, serde_json::Value>) -> Option<String> {
    if let Some(err_val) = map.get("error").filter(|v| !v.is_null()) {
        let err_msg = match err_val {
            serde_json::Value::String(s) if !s.trim().is_empty() => s.trim().to_string(),
            other if !other.is_boolean() => other.to_string(),
            _ => String::new(),
        };
        if !err_msg.is_empty() {
            return Some(err_msg);
        }
    }
    None
}

fn extract_session_id(map: &serde_json::Map<String, serde_json::Value>) -> Option<String> {
    for key in ["session_id", "sessionId", "job_id", "jobId", "id"] {
        if let Some(v) = map.get(key) {
            match v {
                serde_json::Value::String(s) if !s.trim().is_empty() => {
                    return Some(s.trim().to_string());
                }
                serde_json::Value::Number(n) => return Some(n.to_string()),
                _ => {}
            }
        }
    }
    None
}

fn extract_created_at(
    map: &serde_json::Map<String, serde_json::Value>,
) -> (Option<f64>, Option<i64>) {
    let raw = map
        .get("createdAt")
        .or_else(|| map.get("created_at"))
        .or_else(|| map.get("timestamp"))
        .or_else(|| {
            map.get("linux")
                .and_then(|v| v.as_object())
                .and_then(|l| l.get("createdAt").or_else(|| l.get("created_at")))
        });

    let Some(val) = raw else {
        return (None, None);
    };
    if let Some(n) = val.as_f64() {
        if n.is_finite() && n > 0.0 {
            // Normalize millisecond timestamps vs Unix seconds timestamps.
            if n > 1e11 {
                return (Some(n / 1000.0), Some(n.round() as i64));
            }
            return (Some(n), Some((n * 1000.0).round() as i64));
        }
    }
    if let Some(s) = val.as_str() {
        if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(s.trim()) {
            let ms = dt.timestamp_millis();
            return (Some(ms as f64 / 1000.0), Some(ms));
        }
    }
    (None, None)
}

fn classify_json_reply(val: &serde_json::Value) -> Result<TranscribeReply, AsrError> {
    match val {
        serde_json::Value::String(s) => {
            let cleaned = clean_transcript(s);
            if cleaned.is_empty() {
                Err(AsrError::EmptyTranscript)
            } else {
                Ok(TranscribeReply::Direct(ParsedTranscript {
                    text: cleaned,
                    audio_duration_ms: None,
                }))
            }
        }
        serde_json::Value::Object(map) => {
            // 1. Surface explicit errors before inspecting any other fields.
            if let Some(err_msg) = extract_error_message(map) {
                return Err(AsrError::RemoteError(err_msg));
            }
            if map.get("ok").and_then(|v| v.as_bool()) == Some(false) {
                let msg = map
                    .get("reason")
                    .or_else(|| map.get("message"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("superwhisper reported ok=false");
                return Err(AsrError::RemoteError(msg.to_string()));
            }

            let state_str = map
                .get("state")
                .or_else(|| map.get("status"))
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_ascii_lowercase());

            if let Some(ref st) = state_str {
                if matches!(
                    st.as_str(),
                    "skipped" | "failed" | "error" | "rejected" | "cancelled" | "canceled"
                ) {
                    let detail = map
                        .get("reason")
                        .or_else(|| map.get("message"))
                        .and_then(|v| v.as_str())
                        .map(|r| format!("{st}: {r}"))
                        .unwrap_or_else(|| format!("superwhisper transcription {st}"));
                    return Err(AsrError::RemoteError(detail));
                }
            }

            let audio_duration_ms = extract_audio_duration_ms(map);

            // 2. Direct transcript keys in priority order.
            let mut saw_explicit_text_key = false;
            for key in TRANSCRIPT_TEXT_KEYS {
                if let Some(text) = map.get(*key).and_then(|v| v.as_str()) {
                    saw_explicit_text_key = true;
                    let cleaned = clean_transcript(text);
                    if !cleaned.is_empty() {
                        return Ok(TranscribeReply::Direct(ParsedTranscript {
                            text: cleaned,
                            audio_duration_ms,
                        }));
                    }
                }
            }

            // 3. Nested `data` or `result` object.
            for container in ["data", "result"] {
                if let Some(inner) = map.get(container).filter(|v| v.is_object()) {
                    let mut reply = classify_json_reply(inner)?;
                    if let TranscribeReply::Direct(ref mut parsed) = reply {
                        if parsed.audio_duration_ms.is_none() {
                            parsed.audio_duration_ms = audio_duration_ms;
                        }
                    }
                    return Ok(reply);
                }
            }

            // 4. Asynchronous queued-job acknowledgement (Superwhisper's real `transcribe` contract:
            //    `{"ok": true, "session_id": N}` or `{"state": "queued", "session_id": N}`).
            let session_id = extract_session_id(map);
            let state_is_queued = state_str.as_deref().is_some_and(|st| {
                matches!(
                    st,
                    "queued"
                        | "accepted"
                        | "pending"
                        | "processing"
                        | "transcribing"
                        | "started"
                        | "running"
                        | "submitted"
                )
            });
            let explicit_queued_bool = map.get("queued").and_then(|v| v.as_bool()) == Some(true);
            let ok_true = map.get("ok").and_then(|v| v.as_bool()) == Some(true);

            if !saw_explicit_text_key
                && (state_is_queued || explicit_queued_bool || ok_true || session_id.is_some())
            {
                return Ok(TranscribeReply::Queued { session_id });
            }

            Err(AsrError::EmptyTranscript)
        }
        _ => Err(AsrError::EmptyTranscript),
    }
}

fn extract_audio_duration_ms(map: &serde_json::Map<String, serde_json::Value>) -> Option<i64> {
    if let Some(ms) = map.get("audio_duration_ms").and_then(|v| v.as_i64()) {
        return Some(ms);
    }
    if let Some(ms) = map.get("duration_ms").and_then(|v| v.as_i64()) {
        return Some(ms);
    }
    if let Some(secs) = map
        .get("audio_seconds")
        .or_else(|| map.get("duration"))
        .and_then(|v| v.as_f64())
    {
        if secs.is_finite() && secs >= 0.0 {
            return Some((secs * 1000.0).round() as i64);
        }
    }
    None
}

/// Normalizes ASR transcript whitespace and filters known non-speech Whisper/Parakeet artifacts.
pub fn clean_transcript(raw: &str) -> String {
    // Strip zero-width characters and normalize internal whitespace.
    let collapsed: String = raw
        .replace(['\u{200b}', '\u{feff}'], "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");

    let trimmed = collapsed.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    let lower = trimmed.to_ascii_lowercase();
    const ARTIFACTS: &[&str] = &[
        "[blank_audio]",
        "[silence]",
        "(silence)",
        "[no_speech]",
        "(blank audio)",
        "[music]",
        "(music)",
        "...",
    ];
    if ARTIFACTS.contains(&lower.as_str()) {
        return String::new();
    }

    trimmed.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::write_wav_i16;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;

    fn make_temp_dir(prefix: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_mock_script(dir: &Path, body: &str) -> PathBuf {
        use std::io::Write;

        let script_path = dir.join("mock-superwhisper");
        let tmp_path = dir.join(format!(".mock-superwhisper-{}.tmp", uuid::Uuid::new_v4()));
        {
            let mut file = std::fs::File::create(&tmp_path).unwrap();
            file.write_all(body.as_bytes()).unwrap();
            file.sync_all().unwrap();
        }
        let mut perms = std::fs::metadata(&tmp_path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&tmp_path, perms).unwrap();
        std::fs::rename(&tmp_path, &script_path).unwrap();
        script_path
    }

    fn write_dummy_wav(dir: &Path) -> PathBuf {
        let wav_path = dir.join("test.wav");
        write_wav_i16(&wav_path, &vec![0i16; 1600], 16_000).unwrap();
        wav_path
    }

    #[test]
    fn transcribe_args_never_include_insert() {
        let wav = PathBuf::from("/run/user/1000/orca/ptt.wav");
        let args = build_transcribe_args(&wav);
        assert_eq!(args.len(), 2);
        assert_eq!(args[0], OsString::from("transcribe"));
        assert_eq!(args[1], OsString::from("/run/user/1000/orca/ptt.wav"));
        assert!(!args.iter().any(|a| a.to_string_lossy().contains("insert")));
    }

    #[test]
    fn parses_json_object_variants() {
        let p = parse_superwhisper_output(r#"{"text": "  switch to workspace 2 \n"}"#).unwrap();
        assert_eq!(p.text, "switch to workspace 2");
        assert_eq!(p.audio_duration_ms, None);

        let p2 =
            parse_superwhisper_output(r#"{"result": "turn the volume up", "audio_seconds": 1.42}"#)
                .unwrap();
        assert_eq!(p2.text, "turn the volume up");
        assert_eq!(p2.audio_duration_ms, Some(1420));

        let p3 = parse_superwhisper_output(
            r#"{"rawResult": "what time is it", "audio_duration_ms": 980}"#,
        )
        .unwrap();
        assert_eq!(p3.text, "what time is it");
        assert_eq!(p3.audio_duration_ms, Some(980));

        let p4 = parse_superwhisper_output(
            r#"{"data": {"transcript": "hey orca mute"}, "duration": 0.85}"#,
        )
        .unwrap();
        assert_eq!(p4.text, "hey orca mute");
        assert_eq!(p4.audio_duration_ms, Some(850));
    }

    #[test]
    fn parses_queued_and_skipped_replies() {
        // Real `/opt/superwhisper/bin/superwhisper` queued ack format:
        assert_eq!(
            parse_transcribe_reply(r#"{"ok": true, "session_id": 42}"#).unwrap(),
            TranscribeReply::Queued {
                session_id: Some("42".to_string())
            }
        );

        assert_eq!(
            parse_transcribe_reply(r#"{"state": "queued", "session_id": 7}"#).unwrap(),
            TranscribeReply::Queued {
                session_id: Some("7".to_string())
            }
        );

        let busy = parse_transcribe_reply(
            r#"{"state": "skipped", "session_id": 7, "reason": "worker queue busy"}"#,
        )
        .unwrap_err();
        assert!(matches!(busy, AsrError::RemoteError(msg) if msg.contains("worker queue busy")));
    }

    #[test]
    fn parses_multiline_with_trailing_json_and_plain_text() {
        let multi = "warming worker...\n{\"text\": \"open terminal\"}\n";
        let p = parse_superwhisper_output(multi).unwrap();
        assert_eq!(p.text, "open terminal");

        let plain = "  take a screenshot  \n";
        let p2 = parse_superwhisper_output(plain).unwrap();
        assert_eq!(p2.text, "take a screenshot");
    }

    #[test]
    fn rejects_errors_and_blank_artifacts() {
        let err =
            parse_superwhisper_output(r#"{"ok": false, "error": "model not ready"}"#).unwrap_err();
        assert!(matches!(err, AsrError::RemoteError(msg) if msg.contains("model not ready")));

        assert!(matches!(
            parse_superwhisper_output(r#"{"text": "[BLANK_AUDIO]"}"#),
            Err(AsrError::EmptyTranscript)
        ));
        assert!(matches!(
            parse_superwhisper_output("   \n\t "),
            Err(AsrError::EmptyTranscript)
        ));
    }

    #[test]
    fn freshness_guard_rejects_stale_dictations() {
        let base_snap = parse_status_snapshot(
            r#"{"ready":true,"phase":"idle","session_id":10,"last":{"text":"old secret dictation","createdAt":1700000100,"audio_seconds":2.0}}"#,
        )
        .unwrap();
        let base_fp = base_snap.last.as_ref().unwrap().fingerprint.clone();

        // Identical snapshot must be rejected as stale.
        assert!(!is_fresh_dictation(
            true,
            Some(&base_fp),
            1700000200.0,
            Some("11"),
            base_snap.last.as_ref().unwrap(),
        ));

        // Older createdAt must be rejected as stale.
        let older = parse_status_snapshot(
            r#"{"ready":true,"phase":"idle","last":{"text":"even older","createdAt":1700000050}}"#,
        )
        .unwrap();
        assert!(!is_fresh_dictation(
            true,
            Some(&base_fp),
            1700000200.0,
            Some("11"),
            older.last.as_ref().unwrap(),
        ));

        // Newer createdAt is accepted as fresh.
        let newer = parse_status_snapshot(
            r#"{"ready":true,"phase":"idle","last":{"text":"switch to workspace 2","createdAt":1700000105,"audio_seconds":1.1}}"#,
        )
        .unwrap();
        assert!(is_fresh_dictation(
            true,
            Some(&base_fp),
            1700000200.0,
            Some("11"),
            newer.last.as_ref().unwrap(),
        ));

        // Without baseline, an old createdAt before submit time is rejected as stale.
        assert!(!is_fresh_dictation(
            false,
            None,
            1700000200.0,
            Some("11"),
            base_snap.last.as_ref().unwrap(),
        ));

        // Mismatched explicit session_id is rejected even if createdAt advanced.
        let wrong_session = parse_status_snapshot(
            r#"{"ready":true,"phase":"idle","last":{"text":"someone else","createdAt":1700000205,"session_id":10}}"#,
        )
        .unwrap();
        assert!(!is_fresh_dictation(
            true,
            Some(&base_fp),
            1700000200.0,
            Some("11"),
            wrong_session.last.as_ref().unwrap(),
        ));
    }

    #[tokio::test]
    async fn transcribe_direct_response_succeeds_without_insert() {
        let tmp = make_temp_dir("orca-asr-direct");
        let wav = write_dummy_wav(&tmp);
        let args_log = tmp.join("args.log");
        let script = write_mock_script(
            &tmp,
            &format!(
                "#!/bin/sh\necho \"$@\" >> \"{}\"\nif [ \"$1\" = \"status\" ]; then\n  exit 1\nfi\nif [ \"$1\" = \"transcribe\" ]; then\n  echo '{{\"text\": \"open terminal\", \"audio_seconds\": 0.9}}'\n  exit 0\nfi\nexit 1\n",
                args_log.display()
            ),
        );

        let engine = AsrEngine::with_poll_timings(
            AsrConfig {
                superwhisper_bin: script.to_string_lossy().into_owned(),
                timeout_secs: 5,
            },
            Duration::from_millis(10),
            Duration::from_millis(400),
        );

        let res = engine.transcribe(&wav).await.unwrap();
        assert_eq!(res.transcript_raw, "open terminal");
        assert_eq!(res.audio_duration_ms, Some(100)); // WAV header duration (1600 samples @ 16kHz)

        let logged = std::fs::read_to_string(&args_log).unwrap();
        assert!(!logged.contains("--insert"));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn transcribe_queued_response_polls_status_and_ignores_stale_dictation() {
        let tmp = make_temp_dir("orca-asr-queued");
        let wav = write_dummy_wav(&tmp);
        let counter = tmp.join("status_count");
        let args_log = tmp.join("args.log");
        let script = write_mock_script(
            &tmp,
            &format!(
                r#"#!/bin/sh
echo "$@" >> "{args}"
case "$1" in
  status)
    c=0
    if [ -f "{cnt}" ]; then c=$(cat "{cnt}"); fi
    c=$((c + 1))
    echo "$c" > "{cnt}"
    if [ "$c" -eq 1 ]; then
      # Pre-submit baseline: previous private dictation
      echo '{{"ready":true,"phase":"idle","session_id":10,"last":{{"text":"private previous dictation","createdAt":1700000100,"audio_seconds":3.0}}}}'
    elif [ "$c" -eq 2 ]; then
      # Still transcribing, last.json still holds stale dictation
      echo '{{"ready":true,"phase":"transcribing","session_id":11,"last":{{"text":"private previous dictation","createdAt":1700000100,"audio_seconds":3.0}}}}'
    else
      # Completed with fresh dictation
      echo '{{"ready":true,"phase":"idle","session_id":11,"last":{{"text":"turn the volume up","createdAt":1700000104,"audio_seconds":1.2}}}}'
    fi
    ;;
  transcribe)
    echo '{{"ok":true,"session_id":11}}'
    ;;
  *)
    exit 1
    ;;
esac
"#,
                args = args_log.display(),
                cnt = counter.display()
            ),
        );

        let engine = AsrEngine::with_poll_timings(
            AsrConfig {
                superwhisper_bin: script.to_string_lossy().into_owned(),
                timeout_secs: 5,
            },
            Duration::from_millis(10),
            Duration::from_millis(400),
        );

        let res = engine.transcribe(&wav).await.unwrap();
        assert_eq!(res.transcript_raw, "turn the volume up");

        let logged = std::fs::read_to_string(&args_log).unwrap();
        assert!(!logged.contains("--insert"));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn transcribe_queued_silence_never_returns_stale_dictation() {
        let tmp = make_temp_dir("orca-asr-stale");
        let wav = write_dummy_wav(&tmp);
        let counter = tmp.join("status_count");
        let script = write_mock_script(
            &tmp,
            &format!(
                r#"#!/bin/sh
case "$1" in
  status)
    c=0
    if [ -f "{cnt}" ]; then c=$(cat "{cnt}"); fi
    c=$((c + 1))
    echo "$c" > "{cnt}"
    if [ "$c" -eq 1 ]; then
      echo '{{"ready":true,"phase":"idle","session_id":20,"last":{{"text":"stale private dictation","createdAt":1700000500}}}}'
    elif [ "$c" -eq 2 ]; then
      echo '{{"ready":true,"phase":"transcribing","session_id":21,"last":{{"text":"stale private dictation","createdAt":1700000500}}}}'
    else
      # Returned to idle after silence without overwriting last.json
      echo '{{"ready":true,"phase":"idle","session_id":21,"last":{{"text":"stale private dictation","createdAt":1700000500}}}}'
    fi
    ;;
  transcribe)
    echo '{{"ok":true,"session_id":21}}'
    ;;
  *)
    exit 1
    ;;
esac
"#,
                cnt = counter.display()
            ),
        );

        let engine = AsrEngine::with_poll_timings(
            AsrConfig {
                superwhisper_bin: script.to_string_lossy().into_owned(),
                timeout_secs: 5,
            },
            Duration::from_millis(10),
            Duration::from_millis(400),
        );

        let started = Instant::now();
        let err = engine.transcribe(&wav).await.unwrap_err();
        assert!(matches!(err, AsrError::EmptyTranscript));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "should return EmptyTranscript promptly instead of timing out"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn transcribe_queued_truncated_fetches_full_text_via_read() {
        let tmp = make_temp_dir("orca-asr-trunc");
        let wav = write_dummy_wav(&tmp);
        let counter = tmp.join("status_count");
        let script = write_mock_script(
            &tmp,
            &format!(
                r#"#!/bin/sh
case "$1" in
  status)
    c=0
    if [ -f "{cnt}" ]; then c=$(cat "{cnt}"); fi
    c=$((c + 1))
    echo "$c" > "{cnt}"
    if [ "$c" -eq 1 ]; then
      echo '{{"ready":true,"phase":"idle","session_id":30,"last":null}}'
    else
      echo '{{"ready":true,"phase":"idle","session_id":31,"last":{{"text":"preview...","createdAt":1700000900,"truncated":true}}}}'
    fi
    ;;
  transcribe)
    echo '{{"ok":true,"session_id":31}}'
    ;;
  read)
    echo '{{"text":"full untruncated command from superwhisper read","createdAt":1700000900}}'
    ;;
  *)
    exit 1
    ;;
esac
"#,
                cnt = counter.display()
            ),
        );

        let engine = AsrEngine::with_poll_timings(
            AsrConfig {
                superwhisper_bin: script.to_string_lossy().into_owned(),
                timeout_secs: 5,
            },
            Duration::from_millis(10),
            Duration::from_millis(400),
        );

        let res = engine.transcribe(&wav).await.unwrap();
        assert_eq!(
            res.transcript_raw,
            "full untruncated command from superwhisper read"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn transcribe_skipped_busy_fails_immediately() {
        let tmp = make_temp_dir("orca-asr-busy");
        let wav = write_dummy_wav(&tmp);
        let script = write_mock_script(
            &tmp,
            "#!/bin/sh\nif [ \"$1\" = \"status\" ]; then echo '{\"ready\":true,\"phase\":\"transcribing\"}'; exit 0; fi\necho '{\"state\":\"skipped\",\"session_id\":9,\"reason\":\"worker queue busy\"}'\n",
        );

        let engine = AsrEngine::with_poll_timings(
            AsrConfig {
                superwhisper_bin: script.to_string_lossy().into_owned(),
                timeout_secs: 5,
            },
            Duration::from_millis(10),
            Duration::from_millis(400),
        );

        let err = engine.transcribe(&wav).await.unwrap_err();
        assert!(matches!(err, AsrError::RemoteError(ref msg) if msg.contains("worker queue busy")));
        assert!(!err.is_no_speech());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn is_no_speech_distinguishes_silence_from_real_asr_errors() {
        assert!(AsrError::EmptyTranscript.is_no_speech());
        assert!(AsrError::RemoteError("No speech detected in clip".into()).is_no_speech());
        assert!(AsrError::RemoteError("empty transcript returned".into()).is_no_speech());
        assert!(AsrError::RemoteError("Audio contains only silence".into()).is_no_speech());
        assert!(AsrError::RemoteError("Recording too short".into()).is_no_speech());

        assert!(!AsrError::RemoteError("worker queue busy".into()).is_no_speech());
        assert!(!AsrError::RemoteError("model failed to load".into()).is_no_speech());
        assert!(!AsrError::Timeout(15).is_no_speech());
        assert!(!AsrError::MissingAudioFile("/tmp/missing.wav".into()).is_no_speech());
        assert!(!AsrError::CommandFailed {
            code: Some(1),
            stderr: "daemon crashed".into(),
        }
        .is_no_speech());
    }
}
