//! Local ASR integration combining a warm resident Moonshine ONNX STT engine
//! (`onnx-community/moonshine-base-ONNX`) with seamless fallback to the external
//! `superwhisper` CLI (`superwhisper transcribe <wav_path>`, strictly without `--insert`).
//!
//! Routing modes (`[asr].backend`):
//! - `auto` (default): uses local ONNX Moonshine when all 3 model artifacts are installed;
//!   falls back seamlessly to `superwhisper` CLI on missing models or ONNX runtime errors
//!   (never re-running Superwhisper on pure silence / `EmptyTranscript`).
//! - `onnx`: strictly uses local ONNX Moonshine (returns an actionable `orca-ctl download-models --asr`
//!   error if model files are not installed).
//! - `superwhisper`: strictly uses the external `superwhisper` CLI even when local ONNX models exist.

pub mod onnx;
pub mod tokenizer;

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use thiserror::Error;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use crate::audio::read_wav_duration_ms;
use crate::types::{AsrBackendKind, AsrConfig, AsrResult};

pub use onnx::{
    asr_model_specs, download_asr_models, OnnxAsrEngine, MOONSHINE_DECODER_FILENAME,
    MOONSHINE_ENCODER_FILENAME, MOONSHINE_TOKENIZER_FILENAME,
};
pub use tokenizer::HfTokenizer;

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
    #[error("ASR transcribe timed out after {0}s")]
    Timeout(u64),
    #[error("superwhisper transcribe failed (status {code:?}): {stderr}")]
    CommandFailed { code: Option<i32>, stderr: String },
    #[error("superwhisper returned error: {0}")]
    RemoteError(String),
    #[error("ASR produced an empty transcript")]
    EmptyTranscript,
    #[error("I stopped without acting. Please keep local voice requests under 30 seconds.")]
    RecordingTooLong,
    #[error("I couldn't recognize the whole request. Please repeat it in a shorter phrase.")]
    IncompleteTranscript,
    #[error("local ONNX ASR model unavailable: {0}")]
    MissingModel(String),
    #[error("symlink rejected: {0}")]
    SymlinkRejected(String),
    #[error("invalid ASR tokenizer: {0}")]
    InvalidTokenizer(String),
    #[error("ONNX Runtime initialization failed: {0}")]
    OrtInit(String),
    #[error("local ONNX ASR inference failed: {0}")]
    Inference(String),
    #[error("invalid audio WAV: {0}")]
    InvalidAudio(String),
    #[error("ASR I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("ASR model download error: {0}")]
    Http(String),
}

impl AsrError {
    /// Returns `true` when transcription produced no speech/silence rather than a real
    /// ASR failure (missing binary/model, daemon crash, timeout, or busy queue).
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

/// Snapshot of the active ASR backend and resident local ONNX engine readiness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsrBackendStatus {
    /// Effective active backend (`"onnx"` or `"superwhisper"`).
    pub active_backend: &'static str,
    /// Whether all 3 Moonshine ONNX artifacts are installed on disk.
    pub onnx_installed: bool,
    /// Whether Moonshine ONNX encoder/decoder sessions are currently resident in RAM.
    pub onnx_loaded: bool,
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

/// A wake command has no filesystem representation unless the configured
/// external recognizer actually needs one. Keep both inputs on the same
/// routing, error and cancellation paths.
#[derive(Clone)]
enum CommandAudio {
    Wav(PathBuf),
    Memory { samples: Arc<[i16]>, base: PathBuf },
}

/// Unified ASR engine routing between warm resident local Moonshine ONNX STT and the
/// external `superwhisper` CLI (never `--insert`).
#[derive(Debug, Clone)]
pub struct AsrEngine {
    config: AsrConfig,
    onnx: Arc<OnnxAsrEngine>,
    poll_interval: Duration,
    idle_grace: Duration,
}

impl AsrEngine {
    pub fn new(config: AsrConfig) -> Self {
        let onnx = Arc::new(OnnxAsrEngine::new(
            config.models_dir.clone(),
            config.ort_dylib_path.clone(),
            config.effective_idle_unload_secs(),
            config.effective_intra_threads(),
        ));
        Self {
            config,
            onnx,
            poll_interval: DEFAULT_POLL_INTERVAL,
            idle_grace: DEFAULT_IDLE_GRACE,
        }
    }

    #[cfg(test)]
    fn with_poll_timings(config: AsrConfig, poll_interval: Duration, idle_grace: Duration) -> Self {
        let onnx = Arc::new(OnnxAsrEngine::new(
            config.models_dir.clone(),
            config.ort_dylib_path.clone(),
            config.effective_idle_unload_secs(),
            config.effective_intra_threads(),
        ));
        Self {
            config,
            onnx,
            poll_interval,
            idle_grace,
        }
    }

    pub fn config(&self) -> &AsrConfig {
        &self.config
    }

    /// Wake phrase checks never fall through to an external recognizer.
    pub(crate) fn local_recognizer(&self) -> Arc<OnnxAsrEngine> {
        Arc::clone(&self.onnx)
    }

    /// Load local model weights while the user speaks. This cannot launch an
    /// external recognizer, upload audio, or change the backend selection.
    pub fn spawn_prewarm(&self) {
        if self.config.backend == AsrBackendKind::Superwhisper {
            return;
        }
        let onnx = Arc::clone(&self.onnx);
        tokio::task::spawn_blocking(move || {
            // Initialization failures are logged and use the normal cooldown.
            let _ = onnx.prewarm();
        });
    }

    /// Tentative recognition for local speech preparation only. Unlike a
    /// final turn, never create a file or fall back to another recognizer.
    pub async fn local_preview(&self, samples: Arc<[i16]>) -> Option<String> {
        if self.config.backend == AsrBackendKind::Superwhisper || !self.onnx.is_installed() {
            return None;
        }
        self.transcribe_onnx(&CommandAudio::Memory {
            samples,
            base: PathBuf::new(),
        })
        .await
        .ok()
        .map(|result| result.transcript_raw)
    }

    /// Returns a live snapshot of active ASR backend routing and local ONNX session state.
    pub fn backend_status(&self) -> AsrBackendStatus {
        let onnx_installed = self.onnx.is_installed();
        let onnx_loaded = self.onnx.is_loaded();
        let active_backend = match self.config.backend {
            AsrBackendKind::Onnx => "onnx",
            AsrBackendKind::Superwhisper => "superwhisper",
            AsrBackendKind::Auto => {
                if onnx_installed {
                    "onnx"
                } else {
                    "superwhisper"
                }
            }
        };
        AsrBackendStatus {
            active_backend,
            onnx_installed,
            onnx_loaded,
        }
    }

    /// Spawns a background idle reaper polling every 30 seconds to unload idle ONNX ASR sessions
    /// and trim glibc heap pages back to the OS until `shutdown` is cancelled.
    pub fn spawn_idle_reaper(&self, shutdown: CancellationToken) -> tokio::task::JoinHandle<()> {
        self.onnx.spawn_idle_reaper(shutdown)
    }

    /// Unloads idle local ONNX ASR sessions immediately if the configured idle timeout has
    /// elapsed. Safe, non-blocking (`try_lock`), and idempotent.
    pub fn unload_if_idle(&self) -> bool {
        self.onnx.unload_if_idle()
    }

    /// Transcribes `wav_path` according to `[asr].backend`:
    /// - `Auto`: uses local Moonshine ONNX when installed; returns `EmptyTranscript` directly on
    ///   silence without wasting time on Superwhisper, and falls back seamlessly to `superwhisper`
    ///   CLI on runtime/load errors or when local ONNX models are not installed.
    /// - `Onnx`: strictly uses local Moonshine ONNX (returns an actionable download hint if
    ///   model artifacts are missing).
    /// - `Superwhisper`: strictly uses `superwhisper transcribe <wav_path>` (never `--insert`).
    pub async fn transcribe(&self, wav_path: &Path) -> Result<AsrResult, AsrError> {
        if !wav_path.is_file() {
            return Err(AsrError::MissingAudioFile(wav_path.display().to_string()));
        }

        self.transcribe_command(CommandAudio::Wav(wav_path.to_path_buf()))
            .await
    }

    /// Strict on-device recognition. Never start an external recognizer or
    /// consult the general ASR fallback policy for a restricted wake turn.
    pub async fn local_command(&self, samples: Arc<[i16]>) -> Result<AsrResult, AsrError> {
        if samples.len() < onnx::MIN_AUDIO_SAMPLES || samples.iter().all(|&s| s == 0) {
            return Err(AsrError::EmptyTranscript);
        }
        self.transcribe_onnx(&CommandAudio::Memory {
            samples,
            base: PathBuf::new(),
        })
        .await
    }

    /// Transcribe a follow-up without allowing any external fallback.
    pub async fn local_command_file(&self, wav: &Path) -> Result<AsrResult, AsrError> {
        self.transcribe_onnx(&CommandAudio::Wav(wav.to_owned()))
            .await
    }

    /// Transcribe an entire 16 kHz mono command. `base` is only used to
    /// generate a private temporary filename for the external CLI.
    pub async fn transcribe_pcm(
        &self,
        samples: Arc<[i16]>,
        base: PathBuf,
    ) -> Result<AsrResult, AsrError> {
        if samples.len() < onnx::MIN_AUDIO_SAMPLES || samples.iter().all(|&s| s == 0) {
            return Err(AsrError::EmptyTranscript);
        }
        self.transcribe_command(CommandAudio::Memory { samples, base })
            .await
    }

    async fn transcribe_command(&self, audio: CommandAudio) -> Result<AsrResult, AsrError> {
        match self.config.backend {
            AsrBackendKind::Superwhisper => self.external_command(audio).await,
            AsrBackendKind::Onnx => {
                if !self.onnx.is_installed() {
                    return Err(AsrError::MissingModel(format!(
                        "Moonshine ONNX ASR models not found in '{}' (run: orca-ctl download-models --asr)",
                        self.config.models_dir.display()
                    )));
                }
                self.transcribe_onnx(&audio).await
            }
            AsrBackendKind::Auto => {
                if self.onnx.is_installed() {
                    match self.transcribe_onnx(&audio).await {
                        Ok(res) => Ok(res),
                        // A partial transcription may omit the user's correction.
                        // Never send the recording to another recognizer on this path.
                        Err(
                            err @ (AsrError::EmptyTranscript
                            | AsrError::IncompleteTranscript
                            | AsrError::RecordingTooLong
                            | AsrError::InvalidAudio(_)),
                        ) => Err(err),
                        Err(AsrError::SymlinkRejected(msg)) => Err(AsrError::SymlinkRejected(msg)),
                        Err(err) => {
                            warn!(
                                error = %err,
                                "local ONNX ASR failed; falling back to superwhisper CLI"
                            );
                            self.external_command(audio).await
                        }
                    }
                } else {
                    self.external_command(audio).await
                }
            }
        }
    }

    async fn external_command(&self, audio: CommandAudio) -> Result<AsrResult, AsrError> {
        match audio {
            CommandAudio::Wav(path) => self.transcribe_superwhisper(&path).await,
            CommandAudio::Memory { samples, base } => {
                let recording = tokio::task::spawn_blocking(move || {
                    crate::audio::PttRecording::write(&base, &samples, onnx::TARGET_SAMPLE_RATE_HZ)
                })
                .await
                .map_err(|_| {
                    AsrError::Inference("External recognizer input worker stopped".into())
                })?
                .map_err(|_| {
                    AsrError::InvalidAudio("Could not create a private voice file".into())
                })?;
                self.transcribe_superwhisper(recording.wav_path()).await
            }
        }
    }

    async fn transcribe_onnx(&self, audio: &CommandAudio) -> Result<AsrResult, AsrError> {
        let onnx = Arc::clone(&self.onnx);
        let input = audio.clone();
        let timeout_secs = self.config.timeout_secs.max(1);
        let deadline = Instant::now() + Duration::from_secs(timeout_secs);

        let (run, _cancel_on_drop) = crate::ort_runtime::InferenceRun::owned();
        let handle = tokio::task::spawn_blocking(move || match input {
            CommandAudio::Wav(path) => {
                onnx.transcribe_blocking_inner(&path, Some((deadline, timeout_secs)), &run)
            }
            CommandAudio::Memory { samples, .. } => {
                onnx.transcribe_command_samples(&samples, (deadline, timeout_secs), &run)
            }
        });
        match tokio::time::timeout(Duration::from_secs(timeout_secs), handle).await {
            Ok(Ok(res)) => res,
            Ok(Err(join_err)) => Err(AsrError::Inference(format!(
                "local ONNX ASR worker task panicked: {join_err}"
            ))),
            Err(_) => {
                warn!(timeout_secs, "local ONNX ASR timed out");
                Err(AsrError::Timeout(timeout_secs))
            }
        }
    }

    /// Transcribes `wav_path` via `superwhisper transcribe <wav_path>` (never `--insert`).
    /// Supports both direct synchronous transcript responses and Superwhisper's real async
    /// queued-job protocol (`{"ok": true, "session_id": N}` + `status`/`read` polling without ever
    /// returning a stale previous dictation).
    async fn transcribe_superwhisper(&self, wav_path: &Path) -> Result<AsrResult, AsrError> {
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

        let mut cmd = crate::proc::audio_command(&self.config.superwhisper_bin);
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
        let mut cmd = crate::proc::audio_command(&self.config.superwhisper_bin);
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
        let mut cmd = crate::proc::audio_command(&self.config.superwhisper_bin);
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

/// Normalizes ASR transcript whitespace and filters known non-speech Whisper/Parakeet/Moonshine
/// artifacts.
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
        write_wav_i16(&wav_path, &[0i16; 1600], 16_000).unwrap();
        wav_path
    }

    fn install_dummy_onnx_files(models_dir: &Path) {
        std::fs::create_dir_all(models_dir).unwrap();
        std::fs::write(
            models_dir.join(MOONSHINE_ENCODER_FILENAME),
            b"not-a-real-onnx",
        )
        .unwrap();
        std::fs::write(
            models_dir.join(MOONSHINE_DECODER_FILENAME),
            b"not-a-real-onnx",
        )
        .unwrap();
        std::fs::write(
            models_dir.join(MOONSHINE_TOKENIZER_FILENAME),
            b"invalid-json",
        )
        .unwrap();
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
                models_dir: tmp.join("empty-models"),
                superwhisper_bin: script.to_string_lossy().into_owned(),
                timeout_secs: 5,
                ..AsrConfig::default()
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
    async fn memory_command_only_creates_a_private_file_for_external_asr() {
        let tmp = make_temp_dir("orca-asr-private");
        let base = tmp.join("ptt.wav");
        std::fs::write(&base, b"untouched").unwrap();
        let script = write_mock_script(
            &tmp,
            r#"#!/bin/sh
[ "$1" = "transcribe" ] || exit 1
[ "$(stat -c %a "$2")" = 600 ] || exit 1
echo '{"text":"local test"}'
"#,
        );
        let mut cfg = AsrConfig {
            models_dir: tmp.join("empty-models"),
            backend: AsrBackendKind::Onnx,
            superwhisper_bin: script.to_string_lossy().into_owned(),
            ..AsrConfig::default()
        };
        let original = std::fs::read_dir(&tmp).unwrap().count();
        let pcm: Arc<[i16]> = vec![42; 1600].into();
        let onnx = AsrEngine::new(cfg.clone());
        assert!(matches!(
            onnx.transcribe_pcm(Arc::clone(&pcm), base.clone()).await,
            Err(AsrError::MissingModel(_))
        ));
        for backend in [AsrBackendKind::Auto, AsrBackendKind::Superwhisper] {
            cfg.backend = backend;
            let engine = AsrEngine::new(cfg.clone());
            let result = engine
                .transcribe_pcm(Arc::clone(&pcm), base.clone())
                .await
                .unwrap();
            assert_eq!(result.transcript_raw, "local test");
            assert_eq!(result.audio_duration_ms, Some(100));
            assert_eq!(std::fs::read_dir(&tmp).unwrap().count(), original);
            assert!(matches!(
                engine
                    .transcribe_pcm(vec![0; 1600].into(), base.clone())
                    .await,
                Err(AsrError::EmptyTranscript)
            ));
        }
        assert_eq!(std::fs::read(base).unwrap(), b"untouched");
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
                models_dir: tmp.join("empty-models"),
                superwhisper_bin: script.to_string_lossy().into_owned(),
                timeout_secs: 5,
                ..AsrConfig::default()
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
                models_dir: tmp.join("empty-models"),
                superwhisper_bin: script.to_string_lossy().into_owned(),
                timeout_secs: 5,
                ..AsrConfig::default()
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
                models_dir: tmp.join("empty-models"),
                superwhisper_bin: script.to_string_lossy().into_owned(),
                timeout_secs: 5,
                ..AsrConfig::default()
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
                models_dir: tmp.join("empty-models"),
                superwhisper_bin: script.to_string_lossy().into_owned(),
                timeout_secs: 5,
                ..AsrConfig::default()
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
        assert!(!AsrError::MissingModel("not found".into()).is_no_speech());
        assert!(!AsrError::OrtInit("dylib missing".into()).is_no_speech());
        assert!(!AsrError::CommandFailed {
            code: Some(1),
            stderr: "daemon crashed".into(),
        }
        .is_no_speech());
    }

    #[tokio::test]
    async fn routing_auto_onnx_and_superwhisper_backends_behave_accurately() {
        let tmp = make_temp_dir("orca-asr-routing");
        let wav = write_dummy_wav(&tmp);
        let short_wav = tmp.join("short.wav");
        write_wav_i16(&short_wav, &[0i16; 80], 16_000).unwrap();

        let sw_calls = tmp.join("sw_calls.log");
        let script = write_mock_script(
            &tmp,
            &format!(
                "#!/bin/sh\necho \"$@\" >> \"{}\"\nif [ \"$1\" = \"status\" ]; then exit 1; fi\necho '{{\"text\":\"from superwhisper fallback\"}}'\n",
                sw_calls.display()
            ),
        );

        let empty_models = tmp.join("no-models");
        let populated_models = tmp.join("with-models");
        install_dummy_onnx_files(&populated_models);

        // 1. Auto without models -> goes directly to Superwhisper CLI.
        let auto_no_models = AsrEngine::with_poll_timings(
            AsrConfig {
                backend: AsrBackendKind::Auto,
                models_dir: empty_models.clone(),
                superwhisper_bin: script.to_string_lossy().into_owned(),
                timeout_secs: 5,
                ..AsrConfig::default()
            },
            Duration::from_millis(10),
            Duration::from_millis(100),
        );
        assert_eq!(
            auto_no_models.backend_status(),
            AsrBackendStatus {
                active_backend: "superwhisper",
                onnx_installed: false,
                onnx_loaded: false,
            }
        );
        let res = auto_no_models.transcribe(&wav).await.unwrap();
        assert_eq!(res.transcript_raw, "from superwhisper fallback");

        // 2. Onnx without models -> actionable `orca-ctl download-models --asr` error.
        let onnx_missing = AsrEngine::new(AsrConfig {
            backend: AsrBackendKind::Onnx,
            models_dir: empty_models,
            superwhisper_bin: script.to_string_lossy().into_owned(),
            timeout_secs: 5,
            ..AsrConfig::default()
        });
        assert_eq!(
            onnx_missing.backend_status(),
            AsrBackendStatus {
                active_backend: "onnx",
                onnx_installed: false,
                onnx_loaded: false,
            }
        );
        let err = onnx_missing.transcribe(&wav).await.unwrap_err();
        assert!(
            matches!(err, AsrError::MissingModel(ref msg) if msg.contains("orca-ctl download-models --asr")),
            "expected actionable MissingModel hint, got {err:?}"
        );

        // 3. Superwhisper forces CLI even when local ONNX model files exist.
        let sw_forced = AsrEngine::with_poll_timings(
            AsrConfig {
                backend: AsrBackendKind::Superwhisper,
                models_dir: populated_models.clone(),
                superwhisper_bin: script.to_string_lossy().into_owned(),
                timeout_secs: 5,
                ..AsrConfig::default()
            },
            Duration::from_millis(10),
            Duration::from_millis(100),
        );
        assert_eq!(
            sw_forced.backend_status(),
            AsrBackendStatus {
                active_backend: "superwhisper",
                onnx_installed: true,
                onnx_loaded: false,
            }
        );
        let res_forced = sw_forced.transcribe(&wav).await.unwrap();
        assert_eq!(res_forced.transcript_raw, "from superwhisper fallback");

        // 4. Auto with models present:
        //    a) pure short silence (<10ms) returns EmptyTranscript WITHOUT calling Superwhisper!
        let _ = std::fs::remove_file(&sw_calls);
        let auto_with_models = AsrEngine::with_poll_timings(
            AsrConfig {
                backend: AsrBackendKind::Auto,
                models_dir: populated_models,
                superwhisper_bin: script.to_string_lossy().into_owned(),
                timeout_secs: 5,
                ..AsrConfig::default()
            },
            Duration::from_millis(10),
            Duration::from_millis(100),
        );
        assert_eq!(
            auto_with_models.backend_status(),
            AsrBackendStatus {
                active_backend: "onnx",
                onnx_installed: true,
                onnx_loaded: false,
            }
        );
        let err_short = auto_with_models.transcribe(&short_wav).await.unwrap_err();
        assert!(matches!(err_short, AsrError::EmptyTranscript));
        assert!(
            !sw_calls.exists(),
            "Auto mode must not fall back to superwhisper on EmptyTranscript"
        );

        //    b) ONNX load/runtime failure falls back seamlessly to Superwhisper CLI.
        let res_fallback = auto_with_models.transcribe(&wav).await.unwrap();
        assert_eq!(res_fallback.transcript_raw, "from superwhisper fallback");
        assert!(sw_calls.exists());

        // 5. AsrEngine::unload_if_idle delegates cleanly to OnnxAsrEngine.
        assert!(!auto_with_models.unload_if_idle());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn asr_config_defaults_and_bounds_clamping() {
        let default_cfg = AsrConfig::default();
        assert_eq!(default_cfg.backend, AsrBackendKind::Auto);
        assert_eq!(default_cfg.idle_unload_secs, 300);
        assert_eq!(default_cfg.effective_idle_unload_secs(), 300);
        assert_eq!(default_cfg.intra_threads, 4);
        assert_eq!(default_cfg.effective_intra_threads(), 4);
        assert_eq!(default_cfg.superwhisper_bin, "superwhisper");
        assert_eq!(default_cfg.timeout_secs, 15);
        assert!(default_cfg.ort_dylib_path.as_os_str().is_empty());
        assert!(default_cfg
            .models_dir
            .ends_with(Path::new("orca").join("models").join("asr")));

        let mut cfg = default_cfg;
        cfg.idle_unload_secs = 0;
        assert_eq!(cfg.effective_idle_unload_secs(), 0);
        cfg.idle_unload_secs = 5;
        assert_eq!(cfg.effective_idle_unload_secs(), 30);
        cfg.idle_unload_secs = 99_999;
        assert_eq!(cfg.effective_idle_unload_secs(), 3600);
        cfg.intra_threads = 0;
        assert_eq!(cfg.effective_intra_threads(), 1);
        cfg.intra_threads = 99;
        assert_eq!(cfg.effective_intra_threads(), 16);
    }
}
