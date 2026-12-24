//! Local always-on trigger-word listener ("Hey Orca") powered by ONNX Runtime (`ort`):
//! - Stage 0: Silero VAD (512-sample / 32 ms frames at 16 kHz) maintains a rolling look-back
//!   speech window (~560 ms) that gates ONLY the wake trigger decision (never feature extraction)
//!   and detects end-of-speech (~550 ms trailing silence) after trigger.
//! - Stage 1–3: openWakeWord (`melspectrogram.onnx` -> `embedding_model.onnx` -> `hey_orca.onnx`
//!   or an explicitly configured `fallback_wake_model` on continuous 1280-sample / 80 ms steps
//!   with 480-sample STFT overlap, raw int16-as-f32 input scaling, `x / 10.0 + 2.0` mel scaling,
//!   and pre-seeded initial silence rolling buffers matching official `openWakeWord`
//!   `AudioFeatures` and `Model.predict`).
//!
//! Gracefully disables itself with exact download instructions if ONNX models are not yet
//! present in `~/.local/share/orca/models/`, so Push-to-Talk works out of the box.

mod phrase;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use thiserror::Error;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, BufReader, Lines};
use tokio::sync::{mpsc, Notify};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use crate::audio::{
    pcm_duration_ms, AudioRingBuffer, CaptureStream, CAPTURE_SAMPLE_RATE_HZ, OWW_FRAME_SAMPLES,
    VAD_FRAME_SAMPLES,
};
use crate::endpointing::AdaptiveSilenceBudget;
use crate::fs_safe;
#[cfg(test)]
use crate::ort_runtime::resolve_ort_candidates_with_env;
pub use crate::ort_runtime::{
    ensure_ort_initialized, ort_init_error, resolve_ort_candidates, ModelDownloadSpec,
    DEFAULT_ORT_DYLIB_PATH, SYSTEM_ORT_DYLIB_PATH,
};
use crate::types::{AudioConfig, WakeAction, WakeConfig};

/// Silero VAD v5 prepends 64 context samples to each 512-sample (32 ms) chunk.
pub const SILERO_CONTEXT_SAMPLES: usize = 64;
/// Total Silero VAD v5 input tensor length (64 context + 512 new samples).
pub const SILERO_V5_INPUT_SAMPLES: usize = SILERO_CONTEXT_SAMPLES + VAD_FRAME_SAMPLES;
/// Silero LSTM hidden state flat size (`[2, 1, 128]`).
pub const SILERO_STATE_LEN: usize = 2 * 128;

/// openWakeWord mel frequency bins per frame.
pub const OWW_MEL_BINS: usize = 32;
/// openWakeWord embedding window length in mel frames (`[1, 76, 32, 1]`).
pub const OWW_MEL_WINDOW_FRAMES: usize = 76;
/// openWakeWord mel frame stride per 1280-sample (80 ms) audio step.
pub const OWW_MEL_STEP_FRAMES: usize = 8;
/// openWakeWord STFT lookback overlap prepended to each 1280-sample chunk (`160 * 3 = 480`, 30 ms),
/// matching `openwakeword.utils.AudioFeatures._streaming_melspectrogram` (`[-n_samples - 160*3:]`).
pub const OWW_MEL_OVERLAP_SAMPLES: usize = 160 * 3;
/// Total samples fed to `melspectrogram.onnx` per 80 ms step (`480 + 1280 = 1760`), yielding
/// exactly 8 mel frames at 160-sample (10 ms) hop with zero STFT boundary distortion.
pub const OWW_MEL_CHUNK_INPUT_SAMPLES: usize = OWW_MEL_OVERLAP_SAMPLES + OWW_FRAME_SAMPLES;
/// Default pre-seeded mel-spectrogram baseline value matching `openWakeWord`'s `np.ones((76, 32))`.
pub const OWW_DEFAULT_MEL_BASELINE: f32 = 1.0;
/// openWakeWord embedding dimension (`[1, 1, 1, 96]`).
pub const OWW_EMBEDDING_DIM: usize = 96;
/// openWakeWord wake-classifier temporal history length (`[1, 16, 96]`).
pub const OWW_EMBEDDING_WINDOW: usize = 16;
/// Number of trailing 80 ms openWakeWord steps retained in the Silero VAD look-back window
/// (`7 * 80 ms = 560 ms`), matching reference openWakeWord look-back to absorb Silero onset
/// lag and trailing end-of-phrase drop-off while feeding features continuously.
pub const OWW_VAD_LOOKBACK_FRAMES: usize = 7;
/// Post-trigger cooldown duration in 80 ms openWakeWord steps (`15 * 80 ms = 1200 ms`) so a
/// single wake utterance never double-triggers.
pub const OWW_TRIGGER_COOLDOWN_STEPS: usize = 15;

/// Minimum normalized frame RMS (`~-55 dBFS`) required to wake Silero VAD during dead room
/// silence. Calibrated well below whispered speech on laptop microphones so soft utterances wake
/// cleanly while quiet room silence executes zero ONNX calls.
pub const SILENCE_RMS_GATE: f32 = 0.0018;
/// Fast-onset normalized RMS safety net (`~-38 dBFS`) that immediately enters the active speech
/// window even if Silero VAD lags 1–2 frames on sudden plosive speech onset.
pub const FAST_ONSET_RMS_THRESHOLD: f32 = 0.012;
/// Silero VAD probability threshold required to enter or extend the active listening speech window.
pub const SILENCE_GATE_VAD_THRESHOLD: f32 = 0.15;
/// Trailing active window duration in 32 ms frames (`48 * 32 ms = 1,536 ms` ≈ 1.5 s) before
/// putting openWakeWord back to sleep during silence.
pub const SILENCE_GATE_ACTIVE_TAIL_FRAMES: usize = 48;
/// Rolling raw PCM ring buffer capacity retained during wake listening (`2.5 s` at 16 kHz =
/// `40,000` samples) for lossless openWakeWord backfill on speech onset.
pub const SILENCE_GATE_PCM_RING_SAMPLES: usize = 40_000;
/// Exact backfill window replayed through openWakeWord upon waking from silence
/// (`18 * 1,280 = 23,040` samples = `1.44 s`), re-priming all 16 embedding frames cleanly.
pub const OWW_BACKFILL_SAMPLES: usize = 18 * OWW_FRAME_SAMPLES;

/// Debounce window coalescing rapid PipeWire `pactl subscribe` source/server bursts into a single
/// `wpctl` mute query.
const MIC_MUTE_DEBOUNCE: Duration = Duration::from_millis(150);
/// Hard upper bound on trailing-edge coalescing so continuous volume slider drags never starve
/// mic mute detection.
const MIC_MUTE_MAX_DEBOUNCE: Duration = Duration::from_millis(400);
/// Slow fallback mute-polling interval used ONLY if `pactl subscribe` is unavailable or exits.
const MIC_MUTE_FALLBACK_POLL: Duration = Duration::from_secs(30);
/// Backoff before retrying a failed lazy `silero_vad.onnx` load so a corrupt model never hammers
/// disk on every 32 ms frame.
const SILERO_LAZY_LOAD_RETRY_BACKOFF: Duration = Duration::from_secs(30);

#[derive(Debug, Error)]
pub enum WakeError {
    #[error("ONNX Runtime initialization failed: {0}")]
    OrtInit(String),
    #[error("ONNX inference error: {0}")]
    OrtRuntime(String),
    #[error("wake-word models missing: {0}")]
    MissingModels(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("HTTP download error: {0}")]
    Http(String),
}

/// Hard upper bound on downloaded `silero_vad.onnx` bytes (10 MiB; upstream model is ~2 MiB).
pub const SILERO_VAD_MAX_BYTES: u64 = 10 * 1024 * 1024;

/// Pinned Silero VAD v6.3 model with the stateful v5 input layout.
pub fn silero_vad_model_spec() -> ModelDownloadSpec {
    ModelDownloadSpec {
        filename: "silero_vad.onnx",
            bytes: 2_204_103,
            sha256: "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
            url: "https://raw.githubusercontent.com/snakers4/silero-vad/57053ec6ef95ab4704d380e3ff5b98c2f093586c/src/silero_vad/data/silero_vad.onnx",
        description: "Silero VAD v6.3 voice activity detector (~2 MB)",
    }
}

/// Builds the hardened HTTPS-only `reqwest::Client` used for downloading Silero VAD.
pub fn build_vad_download_client() -> Result<reqwest::Client, WakeError> {
    reqwest::Client::builder()
        .https_only(true)
        .timeout(Duration::from_secs(120))
        .build()
        .map_err(|e| WakeError::Http(e.to_string()))
}

struct TempFileGuard(PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Downloads `silero_vad.onnx` from the pinned upstream HTTPS URL into `models_dir` atomically with
/// `0o600` owner-only permissions (enforcing HTTPS-only redirects, a hard 10 MiB size cap, symlink
/// refusal, and RAII temp-file cleanup on every error path) and verifies that
/// [`SileroVadSession::load`] + smoke inference succeed before moving the model into place.
pub async fn download_silero_vad(
    models_dir: &Path,
    ort_dylib_path: &Path,
) -> Result<PathBuf, WakeError> {
    let spec = silero_vad_model_spec();
    let ort_path = ort_dylib_path.to_path_buf();
    let existing = models_dir.join(spec.filename);
    if spec.check_cached(&existing).await? {
        let path = existing.clone();
        tokio::task::spawn_blocking(move || verify_vad(&path, &ort_path))
            .await
            .map_err(|_| WakeError::OrtRuntime("VAD model check failed".into()))??;
        return Ok(existing);
    }
    download_silero_vad_from_url_with_verifier(
        spec.url,
        spec.filename,
        models_dir,
        SILERO_VAD_MAX_BYTES,
        move |verify_tmp| {
            spec.verify_file(&verify_tmp)?;
            verify_vad(&verify_tmp, &ort_path)
        },
    )
    .await
}

fn verify_vad(path: &Path, ort: &Path) -> Result<(), WakeError> {
    ensure_ort_initialized(ort).map_err(WakeError::OrtInit)?;
    let mut session = SileroVadSession::load(path)?;
    let _ = session.infer(&[0i16; VAD_FRAME_SAMPLES])?;
    Ok(())
}

async fn download_silero_vad_from_url_with_verifier<V>(
    url: &str,
    filename: &str,
    models_dir: &Path,
    max_bytes: u64,
    verifier: V,
) -> Result<PathBuf, WakeError>
where
    V: FnOnce(PathBuf) -> Result<(), WakeError> + Send + 'static,
{
    let dest = models_dir.join(filename);
    reject_symlink_ancestors_and_leaf(models_dir, &dest)?;

    tokio::fs::create_dir_all(models_dir).await?;
    reject_symlink_ancestors_and_leaf(models_dir, &dest)?;

    let client = build_vad_download_client()?;
    info!(file = filename, url, "downloading Silero VAD ONNX model");
    let mut resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| WakeError::Http(format!("{filename}: {e}")))?
        .error_for_status()
        .map_err(|e| WakeError::Http(format!("{filename}: {e}")))?;

    if let Some(len) = resp.content_length() {
        if len > max_bytes {
            return Err(WakeError::Http(format!(
                "{filename}: Content-Length {len} exceeds hard cap of {max_bytes} bytes"
            )));
        }
    }

    let mut bytes = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| WakeError::Http(format!("{filename}: {e}")))?
    {
        if (bytes.len() as u64).saturating_add(chunk.len() as u64) > max_bytes {
            return Err(WakeError::Http(format!(
                "{filename}: download exceeded hard cap of {max_bytes} bytes"
            )));
        }
        bytes.extend_from_slice(&chunk);
    }

    write_and_verify_vad_bytes(&bytes, models_dir, &dest, max_bytes, verifier).await
}

async fn write_and_verify_vad_bytes<V>(
    bytes: &[u8],
    models_dir: &Path,
    dest: &Path,
    max_bytes: u64,
    verifier: V,
) -> Result<PathBuf, WakeError>
where
    V: FnOnce(PathBuf) -> Result<(), WakeError> + Send + 'static,
{
    if bytes.is_empty() {
        return Err(WakeError::Http(
            "downloaded silero_vad.onnx was empty".to_string(),
        ));
    }
    if bytes.len() as u64 > max_bytes {
        return Err(WakeError::Http(format!(
            "silero_vad.onnx payload ({} bytes) exceeds hard cap of {max_bytes} bytes",
            bytes.len()
        )));
    }

    reject_symlink_ancestors_and_leaf(models_dir, dest)?;
    tokio::fs::create_dir_all(models_dir).await?;
    reject_symlink_ancestors_and_leaf(models_dir, dest)?;

    let tmp_name = format!(
        ".silero_vad.tmp.{}.{}.onnx",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    );
    let tmp_path = models_dir.join(tmp_name);
    let _tmp_guard;

    {
        use std::io::Write;
        let mut file = fs_safe::create_new_file_0600_nofollow(&tmp_path)?;
        _tmp_guard = TempFileGuard(tmp_path.clone());
        file.write_all(bytes)?;
        file.flush()?;
        file.sync_all()?;
    }

    // Verify ONNX Runtime loads the downloaded model cleanly BEFORE atomic rename.
    // `tmp_guard` guarantees cleanup on ANY early error, join error, or symlink rejection!
    let verify_tmp = tmp_path.clone();
    tokio::task::spawn_blocking(move || verifier(verify_tmp))
        .await
        .map_err(|e| WakeError::OrtRuntime(format!("silero_vad verify task failed: {e}")))??;

    reject_symlink_ancestors_and_leaf(models_dir, dest)?;
    crate::ort_runtime::download::publish(&tmp_path, dest)?;

    Ok(dest.to_path_buf())
}

/// Returns the canonical open-source ONNX models required for local wake-word listening.
///
/// Includes the shared Silero VAD + openWakeWord feature extractors (`melspectrogram.onnx`,
/// `embedding_model.onnx`) plus the optional pre-trained `hey_jarvis_v0.1.onnx` model (which is
/// only loaded when explicitly enabled via `wake.fallback_wake_model` in config).
pub fn wake_model_specs() -> Vec<ModelDownloadSpec> {
    vec![
        silero_vad_model_spec(),
        ModelDownloadSpec {
            filename: "melspectrogram.onnx",
            bytes: 1_087_958,
            sha256: "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f",
            url: "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/melspectrogram.onnx",
            description: "openWakeWord mel-spectrogram frontend (~1 MB)",
        },
        ModelDownloadSpec {
            filename: "embedding_model.onnx",
            bytes: 1_326_578,
            sha256: "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f",
            url: "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/embedding_model.onnx",
            description: "openWakeWord Google speech embedding backbone (~1.3 MB)",
        },
        ModelDownloadSpec {
            filename: "hey_jarvis_v0.1.onnx",
            bytes: 1_271_370,
            sha256: "94a13cfe60075b132f6a472e7e462e8123ee70861bc3fb58434a73712ee0d2cb",
            url: "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/hey_jarvis_v0.1.onnx",
            description: "Optional pre-trained wake model (opt-in via wake.fallback_wake_model) (~1.3 MB)",
        },
    ]
}

/// Non-fatally configures a lazy full-duplex `silero_vad.onnx` session (if the model file and
/// ONNX Runtime library are present on disk).
///
/// The heavy ONNX Runtime session (`~2.2 MiB` model + ORT arena/graph state) is NOT eagerly loaded
/// at daemon startup so `orcad` avoids holding a duplicate permanently resident `silero_vad.onnx`
/// session when `conversation_mode = false`; it loads transparently on the first full-duplex
/// [`SileroVadSession::infer`] call and can be released again via [`SileroVadSession::unload`] or
/// [`SileroVadSession::unload_if_idle`].
pub fn try_load_silero_vad(models_dir: &Path, ort_dylib_path: &Path) -> Option<SileroVadSession> {
    let path = models_dir.join(silero_vad_model_spec().filename);
    match std::fs::metadata(&path) {
        Ok(meta) if meta.is_file() && meta.len() > 0 => {}
        _ => {
            debug!(path = %path.display(), "silero_vad.onnx absent; using RMS fallback for follow-up VAD");
            return None;
        }
    }
    if let Some(err) = ort_init_error() {
        warn!(error = %err, "ONNX Runtime unavailable for Silero VAD");
        return None;
    }
    if !resolve_ort_candidates(ort_dylib_path)
        .iter()
        .any(|p| p.is_file())
    {
        warn!("ONNX Runtime shared library not found for Silero VAD");
        return None;
    }
    debug!(
        path = %path.display(),
        "Configured lazy Silero VAD ONNX session for full-duplex audio (loads on first capture)"
    );
    Some(SileroVadSession::new_lazy(
        path,
        ort_dylib_path.to_path_buf(),
    ))
}

fn reject_symlink_ancestors_and_leaf(dir: &Path, leaf: &Path) -> Result<(), WakeError> {
    fs_safe::reject_symlink_path(dir).map_err(WakeError::Io)?;
    fs_safe::reject_symlink_path(leaf).map_err(WakeError::Io)?;
    Ok(())
}

/// Downloads missing wake-word ONNX models into `models_dir` on explicit user request.
pub async fn download_wake_models(models_dir: &Path) -> Result<Vec<PathBuf>, WakeError> {
    Ok(crate::ort_runtime::download::install(models_dir, &wake_model_specs()).await?)
}

/// Resolved ONNX file paths for the wake-word pipeline.
#[derive(Debug, Clone)]
pub struct ResolvedWakeModels {
    pub silero_vad: PathBuf,
    pub melspectrogram: PathBuf,
    pub embedding: PathBuf,
    pub wake_classifier: PathBuf,
    pub wake_model_name: String,
    pub using_fallback: bool,
}

/// Checks whether all 4 required ONNX models exist in `config.models_dir`.
///
/// Looks for `config.wake_model` (default `hey_orca.onnx`) first. Only falls back to
/// `config.fallback_wake_model` when explicitly configured (`Some(...)`); never silently loads
/// a different wake phrase.
pub fn resolve_wake_models(config: &WakeConfig) -> Result<ResolvedWakeModels, String> {
    let dir = &config.models_dir;
    let silero = dir.join("silero_vad.onnx");
    let mel = dir.join("melspectrogram.onnx");
    let emb = dir.join("embedding_model.onnx");

    let mut missing = Vec::new();
    if !silero.is_file() {
        missing.push("silero_vad.onnx");
    }
    if !mel.is_file() {
        missing.push("melspectrogram.onnx");
    }
    if !emb.is_file() {
        missing.push("embedding_model.onnx");
    }

    let primary = dir.join(&config.wake_model);
    let configured_fallback = config
        .fallback_wake_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let (wake_classifier, wake_model_name, using_fallback) = if primary.is_file() {
        (primary, config.wake_model.clone(), false)
    } else if let Some(fb_name) = configured_fallback {
        let fallback = dir.join(fb_name);
        if fallback.is_file() {
            (fallback, fb_name.to_string(), true)
        } else {
            missing.push(config.wake_model.as_str());
            missing.push(fb_name);
            (primary, config.wake_model.clone(), false)
        }
    } else {
        missing.push(config.wake_model.as_str());
        (primary, config.wake_model.clone(), false)
    };

    if !missing.is_empty() {
        return Err(format!(
            "Wake unavailable (missing {} in {}). Push-to-talk still works. Run orca-ctl download-models --wake for the base files. Supply your own {} or explicitly select the included Hey Jarvis model in [wake], then restart orcad.",
            missing.join(", "),
            dir.display(),
            config.wake_model,
        ));
    }

    Ok(ResolvedWakeModels {
        silero_vad: silero,
        melspectrogram: mel,
        embedding: emb,
        wake_classifier,
        wake_model_name,
        using_fallback,
    })
}

/// Parses `wpctl get-volume @DEFAULT_AUDIO_SOURCE@` stdout to check hardware mic mute.
pub fn parse_wpctl_muted(stdout: &str) -> bool {
    stdout.contains("[MUTED]")
}

/// Checks if the default PipeWire microphone source is hardware-muted via `wpctl`.
pub async fn is_mic_muted() -> bool {
    let out = match tokio::time::timeout(
        Duration::from_millis(200),
        crate::proc::tokio_command("wpctl")
            .args(["get-volume", "@DEFAULT_AUDIO_SOURCE@"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .output(),
    )
    .await
    {
        Ok(Ok(out)) if out.status.success() => out,
        _ => return false,
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    parse_wpctl_muted(&stdout)
}

/// Returns `true` when a `pactl subscribe` (`LC_ALL=C`) line represents a PipeWire / PulseAudio
/// `source` or `server` event that may affect the default microphone's mute state.
///
/// Explicitly ignores high-frequency unrelated facilities (`sink-input`, `source-output`, `sink`,
/// `client`, `module`, `card`) so idle wake listening executes zero redundant `wpctl` queries.
pub fn is_mic_mute_subscribe_event(line: &str) -> bool {
    let Some((_, after_on)) = line.split_once(" on ") else {
        return false;
    };
    let facility = after_on
        .trim_start()
        .split(|c: char| c.is_ascii_whitespace() || c == '#')
        .next()
        .unwrap_or("");
    matches!(facility, "source" | "server")
}

/// Event-driven PipeWire/PulseAudio microphone mute watcher backed by a single lightweight
/// `pactl subscribe` child process (0 subprocess spawns/hour while idle in a quiet room).
///
/// Coalesces rapid `source`/`server` event bursts over a ~150 ms trailing-edge debounce window
/// (bounded by 400 ms max debounce) into a single `wpctl` mute query. Falls back to a slow 30 s
/// poll ONLY if `pactl` is unavailable or exits unexpectedly, logging a single `warn!`.
struct MicMuteWatcher<R = BufReader<tokio::process::ChildStdout>> {
    child: Option<tokio::process::Child>,
    lines: Option<Lines<R>>,
    debounce: Duration,
    max_debounce: Duration,
    fallback_poll: Duration,
    first_event_at: Option<tokio::time::Instant>,
    debounce_deadline: Option<tokio::time::Instant>,
    fallback_interval: Option<tokio::time::Interval>,
    fallback_warned: bool,
}

impl MicMuteWatcher<BufReader<tokio::process::ChildStdout>> {
    fn spawn() -> Self {
        match crate::proc::tokio_command("pactl")
            .env("LC_ALL", "C")
            .arg("subscribe")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
        {
            Ok(mut child) => {
                if let Some(stdout) = child.stdout.take() {
                    return Self {
                        child: Some(child),
                        lines: Some(BufReader::new(stdout).lines()),
                        debounce: MIC_MUTE_DEBOUNCE,
                        max_debounce: MIC_MUTE_MAX_DEBOUNCE,
                        fallback_poll: MIC_MUTE_FALLBACK_POLL,
                        first_event_at: None,
                        debounce_deadline: None,
                        fallback_interval: None,
                        fallback_warned: false,
                    };
                }
                let _ = child.start_kill();
                warn!("pactl subscribe stdout unavailable; falling back to 30s mic mute polling");
                Self::fallback_only(Some(child), MIC_MUTE_FALLBACK_POLL)
            }
            Err(err) => {
                warn!(
                    error = %err,
                    "pactl subscribe unavailable; falling back to 30s mic mute polling"
                );
                Self::fallback_only(None, MIC_MUTE_FALLBACK_POLL)
            }
        }
    }

    fn fallback_only(child: Option<tokio::process::Child>, fallback_poll: Duration) -> Self {
        let mut interval =
            tokio::time::interval_at(tokio::time::Instant::now() + fallback_poll, fallback_poll);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        Self {
            child,
            lines: None,
            debounce: MIC_MUTE_DEBOUNCE,
            max_debounce: MIC_MUTE_MAX_DEBOUNCE,
            fallback_poll,
            first_event_at: None,
            debounce_deadline: None,
            fallback_interval: Some(interval),
            fallback_warned: true,
        }
    }
}

impl<R: AsyncBufRead + Unpin> MicMuteWatcher<R> {
    #[cfg(test)]
    fn from_reader_for_test(
        reader: R,
        debounce: Duration,
        max_debounce: Duration,
        fallback_poll: Duration,
    ) -> Self {
        Self {
            child: None,
            lines: Some(reader.lines()),
            debounce,
            max_debounce,
            fallback_poll,
            first_event_at: None,
            debounce_deadline: None,
            fallback_interval: None,
            fallback_warned: false,
        }
    }

    #[cfg(test)]
    fn is_fallback_active(&self) -> bool {
        self.lines.is_none() && self.fallback_interval.is_some()
    }

    fn transition_to_fallback(&mut self, reason: Option<std::io::Error>) {
        self.lines = None;
        if let Some(mut child) = self.child.take() {
            let _ = child.start_kill();
            if child.try_wait().ok().flatten().is_none() {
                tokio::spawn(async move {
                    let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
                });
            }
        }
        if !self.fallback_warned {
            self.fallback_warned = true;
            match reason {
                Some(err) => warn!(
                    error = %err,
                    "pactl subscribe stream error; falling back to 30s mic mute polling"
                ),
                None => warn!(
                    "pactl subscribe exited unexpectedly; falling back to 30s mic mute polling"
                ),
            }
        }
        if self.fallback_interval.is_none() {
            let mut interval = tokio::time::interval_at(
                tokio::time::Instant::now() + self.fallback_poll,
                self.fallback_poll,
            );
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            self.fallback_interval = Some(interval);
        }
    }

    fn record_matching_event(&mut self) {
        let now = tokio::time::Instant::now();
        let first = *self.first_event_at.get_or_insert(now);
        let max_deadline = first + self.max_debounce;
        self.debounce_deadline = Some((now + self.debounce).min(max_deadline));
    }

    /// Cancel-safe waiter that resolves ONLY when a debounced `source`/`server` event fires
    /// (or when the 30 s fallback poll ticks after `pactl` failure).
    async fn wait_for_refresh(&mut self) {
        loop {
            if let Some(deadline) = self.debounce_deadline {
                if let Some(lines) = self.lines.as_mut() {
                    tokio::select! {
                        biased;
                        _ = tokio::time::sleep_until(deadline) => {
                            self.debounce_deadline = None;
                            self.first_event_at = None;
                            return;
                        }
                        next = lines.next_line() => match next {
                            Ok(Some(line)) => {
                                if is_mic_mute_subscribe_event(&line) {
                                    self.record_matching_event();
                                }
                            }
                            Ok(None) => {
                                self.debounce_deadline = None;
                                self.first_event_at = None;
                                self.transition_to_fallback(None);
                                return;
                            }
                            Err(err) => {
                                self.debounce_deadline = None;
                                self.first_event_at = None;
                                self.transition_to_fallback(Some(err));
                                return;
                            }
                        }
                    }
                } else {
                    tokio::time::sleep_until(deadline).await;
                    self.debounce_deadline = None;
                    self.first_event_at = None;
                    return;
                }
            } else if let Some(lines) = self.lines.as_mut() {
                match lines.next_line().await {
                    Ok(Some(line)) => {
                        if is_mic_mute_subscribe_event(&line) {
                            self.record_matching_event();
                        }
                    }
                    Ok(None) => {
                        self.transition_to_fallback(None);
                    }
                    Err(err) => {
                        self.transition_to_fallback(Some(err));
                    }
                }
            } else if let Some(interval) = self.fallback_interval.as_mut() {
                interval.tick().await;
                return;
            } else {
                std::future::pending::<()>().await;
            }
        }
    }

    /// Cleanly terminates and reaps the `pactl subscribe` child process.
    async fn stop(mut self) {
        self.lines = None;
        if let Some(mut child) = self.child.take() {
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_millis(250), child.wait()).await;
        }
    }
}

impl<R> Drop for MicMuteWatcher<R> {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.start_kill();
        }
    }
}

/// Mandatory openWakeWord mel-spectrogram scaling transform: `x / 10.0 + 2.0`.
#[inline]
pub fn scale_oww_mel(x: f32) -> f32 {
    x / 10.0 + 2.0
}

/// Pure rolling context framing helper for Silero VAD v5 (`64` context + `512` samples = `576`).
#[derive(Debug, Clone)]
pub struct SileroFrameBuffer {
    context: [f32; SILERO_CONTEXT_SAMPLES],
}

impl Default for SileroFrameBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl SileroFrameBuffer {
    pub fn new() -> Self {
        Self {
            context: [0.0; SILERO_CONTEXT_SAMPLES],
        }
    }

    /// Converts 512 `i16` samples to normalized `[-1.0, 1.0]` `f32`, prepends the 64-sample
    /// context tail, updates the context tail, and returns the 576-sample v5 input buffer.
    pub fn push_i16_frame(&mut self, frame_512: &[i16]) -> Vec<f32> {
        let mut out = Vec::with_capacity(SILERO_V5_INPUT_SAMPLES);
        self.push_i16_frame_into(frame_512, &mut out);
        out
    }

    /// Zero-allocation variant of [`Self::push_i16_frame`] reusing a caller-owned scratch buffer.
    pub fn push_i16_frame_into(&mut self, frame_512: &[i16], out: &mut Vec<f32>) {
        out.clear();
        if out.capacity() < SILERO_V5_INPUT_SAMPLES {
            out.reserve(SILERO_V5_INPUT_SAMPLES - out.capacity());
        }
        out.extend_from_slice(&self.context);
        for &s in frame_512.iter().take(VAD_FRAME_SAMPLES) {
            out.push(s as f32 / 32768.0);
        }
        if out.len() < SILERO_V5_INPUT_SAMPLES {
            out.resize(SILERO_V5_INPUT_SAMPLES, 0.0);
        }
        self.context
            .copy_from_slice(&out[SILERO_V5_INPUT_SAMPLES - SILERO_CONTEXT_SAMPLES..]);
    }

    pub fn reset(&mut self) {
        self.context = [0.0; SILERO_CONTEXT_SAMPLES];
    }
}

/// Pure rolling feature buffers for openWakeWord's 3-stage pipeline:
/// - `raw_audio` + `audio_overlap`: accumulates 1280-sample (80 ms) steps and prepends
///   `OWW_MEL_OVERLAP_SAMPLES` (480 samples = `160 * 3`) raw int16-scale `f32` lookback samples
///   (`-32768.0..=32767.0`), matching `openWakeWord`'s `AudioFeatures._streaming_melspectrogram`.
/// - `mel_frames`: pre-seeded with `OWW_MEL_WINDOW_FRAMES` (76) baseline frames so the very first
///   80 ms chunk emits a `[1, 76, 32, 1]` window into `embedding_model.onnx`.
/// - `embeddings`: pre-seeded with `OWW_EMBEDDING_WINDOW` (16) silence/baseline embeddings so a
///   short `"Hey Orca"` / `"Hey Jarvis"` utterance evaluates immediately on start/reset without
///   waiting ~2 seconds for empty buffers to fill.
#[derive(Debug, Clone)]
pub struct OwwFeatureBuffers {
    raw_audio: VecDeque<i16>,
    audio_overlap: [i16; OWW_MEL_OVERLAP_SAMPLES],
    mel_frames: VecDeque<[f32; OWW_MEL_BINS]>,
    mel_since_last_embed: usize,
    embeddings: VecDeque<[f32; OWW_EMBEDDING_DIM]>,
    baseline_mel: Vec<[f32; OWW_MEL_BINS]>,
    baseline_embeddings: Vec<[f32; OWW_EMBEDDING_DIM]>,
}

impl Default for OwwFeatureBuffers {
    fn default() -> Self {
        Self::new()
    }
}

impl OwwFeatureBuffers {
    /// Creates rolling feature buffers pre-seeded with `openWakeWord`-compatible silence baselines
    /// (`76` mel frames of `1.0` and `16` baseline embeddings) so wake evaluation starts on the
    /// very first 80 ms speech step.
    pub fn new() -> Self {
        let baseline_mel = vec![[OWW_DEFAULT_MEL_BASELINE; OWW_MEL_BINS]; OWW_MEL_WINDOW_FRAMES];
        let baseline_embeddings = vec![[0.0f32; OWW_EMBEDDING_DIM]; OWW_EMBEDDING_WINDOW];
        let mut this = Self {
            raw_audio: VecDeque::with_capacity(OWW_FRAME_SAMPLES * 2),
            audio_overlap: [0i16; OWW_MEL_OVERLAP_SAMPLES],
            mel_frames: VecDeque::with_capacity(OWW_MEL_WINDOW_FRAMES + OWW_MEL_STEP_FRAMES * 2),
            mel_since_last_embed: 0,
            embeddings: VecDeque::with_capacity(OWW_EMBEDDING_WINDOW + 2),
            baseline_mel,
            baseline_embeddings,
        };
        this.reset();
        this
    }

    /// Installs model-derived silence baseline frames (computed once at ONNX load time from
    /// quiet room-floor audio) and resets the live rolling buffers to those baselines.
    pub fn seed_baselines(
        &mut self,
        baseline_mel: Vec<[f32; OWW_MEL_BINS]>,
        baseline_embeddings: Vec<[f32; OWW_EMBEDDING_DIM]>,
    ) {
        if baseline_mel.len() >= OWW_MEL_WINDOW_FRAMES {
            let start = baseline_mel.len() - OWW_MEL_WINDOW_FRAMES;
            self.baseline_mel = baseline_mel[start..].to_vec();
        }
        if baseline_embeddings.len() >= OWW_EMBEDDING_WINDOW {
            let start = baseline_embeddings.len() - OWW_EMBEDDING_WINDOW;
            self.baseline_embeddings = baseline_embeddings[start..].to_vec();
        }
        self.reset();
    }

    /// Appends raw 16 kHz `i16` samples to the internal staging queue without allocating chunks.
    fn push_raw_audio(&mut self, samples: &[i16]) {
        self.raw_audio.extend(samples.iter().copied());
    }

    /// Pops the next complete `1760`-sample (`480` STFT overlap + `1280` new) int16-scale `f32`
    /// window into the pre-allocated `out` scratch buffer. Returns `false` when fewer than
    /// `OWW_FRAME_SAMPLES` remain queued.
    fn pop_next_audio_chunk_into(&mut self, out: &mut Vec<f32>) -> bool {
        if self.raw_audio.len() < OWW_FRAME_SAMPLES {
            return false;
        }
        let mut new_i16 = [0i16; OWW_FRAME_SAMPLES];
        for slot in &mut new_i16 {
            if let Some(s) = self.raw_audio.pop_front() {
                *slot = s;
            }
        }
        out.clear();
        if out.capacity() < OWW_MEL_CHUNK_INPUT_SAMPLES {
            out.reserve(OWW_MEL_CHUNK_INPUT_SAMPLES - out.capacity());
        }
        for &s in &self.audio_overlap {
            out.push(s as f32);
        }
        for &s in &new_i16 {
            out.push(s as f32);
        }
        self.audio_overlap
            .copy_from_slice(&new_i16[OWW_FRAME_SAMPLES - OWW_MEL_OVERLAP_SAMPLES..]);
        true
    }

    /// Pushes 16 kHz `i16` samples and yields every complete `1760`-sample (`480` overlap +
    /// `1280` new) window converted to raw int16-scale `f32` (`-32768.0..=32767.0`), matching
    /// `openWakeWord`'s `melspectrogram.onnx` training distribution and STFT lookback.
    pub fn push_audio_and_drain_chunks(&mut self, samples: &[i16]) -> Vec<Vec<f32>> {
        self.push_raw_audio(samples);
        let mut chunks = Vec::new();
        loop {
            let mut chunk = Vec::with_capacity(OWW_MEL_CHUNK_INPUT_SAMPLES);
            if !self.pop_next_audio_chunk_into(&mut chunk) {
                break;
            }
            chunks.push(chunk);
        }
        chunks
    }

    /// Zero-allocation variant of [`Self::push_mel_raw_and_drain_windows`]: scales raw mel output
    /// into the rolling mel ring, materializes each ready `[1, 76, 32, 1]` window into `scratch`,
    /// and invokes `on_window(window_slice, self)` in chronological order.
    fn push_mel_raw_and_process_windows<E>(
        &mut self,
        raw_mel_flat: &[f32],
        scratch: &mut Vec<f32>,
        mut on_window: impl FnMut(&[f32], &mut Self) -> Result<(), E>,
    ) -> Result<(), E> {
        let win_len = OWW_MEL_WINDOW_FRAMES * OWW_MEL_BINS;
        for frame in raw_mel_flat.as_chunks::<OWW_MEL_BINS>().0 {
            let mut scaled = [0.0f32; OWW_MEL_BINS];
            for (dst, &val) in scaled.iter_mut().zip(frame.iter()) {
                *dst = scale_oww_mel(val);
            }
            self.mel_frames.push_back(scaled);
            self.mel_since_last_embed += 1;

            // Keep bounded mel history (slightly above 76 frames).
            while self.mel_frames.len() > OWW_MEL_WINDOW_FRAMES + OWW_MEL_STEP_FRAMES {
                self.mel_frames.pop_front();
            }

            if self.mel_frames.len() >= OWW_MEL_WINDOW_FRAMES
                && self.mel_since_last_embed >= OWW_MEL_STEP_FRAMES
            {
                self.mel_since_last_embed = 0;
                let start = self.mel_frames.len() - OWW_MEL_WINDOW_FRAMES;
                scratch.clear();
                if scratch.capacity() < win_len {
                    scratch.reserve(win_len - scratch.capacity());
                }
                for mel_frame in self.mel_frames.iter().skip(start) {
                    scratch.extend_from_slice(mel_frame);
                }
                on_window(scratch.as_slice(), self)?;
            }
        }
        Ok(())
    }

    /// Appends raw `melspectrogram.onnx` output values (flat `[frames * 32]`), applies the
    /// mandatory openWakeWord transform `x / 10.0 + 2.0`, and returns any ready `[1, 76, 32, 1]`
    /// flattened embedding input windows (stepped every 8 frames).
    pub fn push_mel_raw_and_drain_windows(&mut self, raw_mel_flat: &[f32]) -> Vec<Vec<f32>> {
        let mut windows = Vec::new();
        let mut scratch = Vec::with_capacity(OWW_MEL_WINDOW_FRAMES * OWW_MEL_BINS);
        let _: Result<(), ()> =
            self.push_mel_raw_and_process_windows(raw_mel_flat, &mut scratch, |win, _| {
                windows.push(win.to_vec());
                Ok(())
            });
        windows
    }

    /// Zero-allocation variant of [`Self::push_embedding`] writing the flattened `[1, 16, 96]`
    /// tensor slice into a pre-allocated scratch buffer.
    fn push_embedding_into(&mut self, embedding_96: &[f32], out: &mut Vec<f32>) -> bool {
        if embedding_96.len() < OWW_EMBEDDING_DIM {
            return false;
        }
        let mut arr = [0.0f32; OWW_EMBEDDING_DIM];
        arr.copy_from_slice(&embedding_96[..OWW_EMBEDDING_DIM]);
        self.embeddings.push_back(arr);
        while self.embeddings.len() > OWW_EMBEDDING_WINDOW {
            self.embeddings.pop_front();
        }
        if self.embeddings.len() == OWW_EMBEDDING_WINDOW {
            let flat_len = OWW_EMBEDDING_WINDOW * OWW_EMBEDDING_DIM;
            out.clear();
            if out.capacity() < flat_len {
                out.reserve(flat_len - out.capacity());
            }
            for emb in &self.embeddings {
                out.extend_from_slice(emb);
            }
            true
        } else {
            false
        }
    }

    /// Appends a 96-dim speech embedding and returns a flattened `[1, 16, 96]` tensor slice
    /// ready for the wake-word classifier.
    pub fn push_embedding(&mut self, embedding_96: &[f32]) -> Option<Vec<f32>> {
        let mut flat = Vec::with_capacity(OWW_EMBEDDING_WINDOW * OWW_EMBEDDING_DIM);
        if self.push_embedding_into(embedding_96, &mut flat) {
            Some(flat)
        } else {
            None
        }
    }

    /// Resets rolling buffers back to pre-seeded silence/baseline frames so the next short
    /// utterance is scored immediately without a ~2-second warmup blind period.
    pub fn reset(&mut self) {
        self.raw_audio.clear();
        self.audio_overlap = [0i16; OWW_MEL_OVERLAP_SAMPLES];
        self.mel_frames.clear();
        self.mel_frames.extend(self.baseline_mel.iter().copied());
        self.mel_since_last_embed = 0;
        self.embeddings.clear();
        self.embeddings
            .extend(self.baseline_embeddings.iter().copied());
    }

    /// Current number of mel frames buffered (starts pre-seeded at `OWW_MEL_WINDOW_FRAMES`).
    pub fn mel_len(&self) -> usize {
        self.mel_frames.len()
    }

    /// Current number of embedding frames buffered (starts pre-seeded at `OWW_EMBEDDING_WINDOW`).
    pub fn embedding_len(&self) -> usize {
        self.embeddings.len()
    }
}

/// Pure continuous-feed wake decision gate matching reference openWakeWord `Model.predict`:
///
/// - Feature extraction (`melspectrogram -> embedding -> wake`) is NEVER gated on Silero VAD;
///   every 80 ms (1280-sample) step advances the rolling feature buffers continuously so
///   pre-VAD onset frames (e.g. the opening `"Hey"`) are never clipped and prior utterances
///   age out naturally on live room audio without mid-silence resets.
/// - ONLY the wake trigger decision is gated on a rolling look-back VAD window
///   (`OWW_VAD_LOOKBACK_FRAMES` trailing 80 ms steps = `560 ms`). Setting `vad_threshold <= 0.0`
///   cleanly disables VAD gating.
/// - Triggering immediately clears the look-back window and arms a frame-step cooldown (paired
///   with an immediate engine reset) so the same utterance never double-triggers.
#[derive(Debug, Clone)]
pub struct ContinuousWakeGate {
    threshold: f32,
    vad_threshold: f32,
    lookback_len: usize,
    cooldown_steps: usize,
    pending_step_max_vad: f32,
    vad_lookback: VecDeque<f32>,
    cooldown_remaining_steps: usize,
}

impl ContinuousWakeGate {
    /// Creates a gate using canonical openWakeWord look-back (`7 * 80 ms = 560 ms`) and
    /// post-trigger cooldown (`15 * 80 ms = 1200 ms`) windows.
    pub fn new(threshold: f32, vad_threshold: f32) -> Self {
        Self::with_window(
            threshold,
            vad_threshold,
            OWW_VAD_LOOKBACK_FRAMES,
            OWW_TRIGGER_COOLDOWN_STEPS,
        )
    }

    /// Creates a gate with explicit look-back and cooldown lengths (in 80 ms openWakeWord steps).
    pub fn with_window(
        threshold: f32,
        vad_threshold: f32,
        lookback_len: usize,
        cooldown_steps: usize,
    ) -> Self {
        let lookback_len = lookback_len.max(1);
        Self {
            threshold,
            vad_threshold,
            lookback_len,
            cooldown_steps,
            pending_step_max_vad: 0.0,
            vad_lookback: VecDeque::with_capacity(lookback_len + 1),
            cooldown_remaining_steps: 0,
        }
    }

    /// Records a Silero VAD frame probability (32 ms step) into the current 80 ms bucket.
    pub fn observe_vad_frame(&mut self, vad_prob: f32) {
        if vad_prob.is_finite() && vad_prob > self.pending_step_max_vad {
            self.pending_step_max_vad = vad_prob;
        }
    }

    /// Returns `true` when VAD gating is disabled (`vad_threshold <= 0.0`) or at least one
    /// trailing 80 ms step in the look-back window reached `vad_threshold`.
    pub fn has_recent_vad_speech(&self) -> bool {
        if self.vad_threshold <= 0.0 {
            return true;
        }
        self.vad_lookback
            .iter()
            .any(|&prob| prob >= self.vad_threshold)
    }

    /// Commits the current 80 ms step's max VAD probability to the rolling look-back ring and
    /// evaluates whether `wake_score` should fire a wake trigger.
    ///
    /// When this returns `true`, the gate has already cleared the look-back ring and armed its
    /// post-trigger cooldown; the caller must immediately reset both VAD and openWakeWord state.
    pub fn evaluate_oww_step(&mut self, wake_score: f32) -> bool {
        let step_vad = self.pending_step_max_vad;
        self.pending_step_max_vad = 0.0;
        self.vad_lookback.push_back(step_vad);
        while self.vad_lookback.len() > self.lookback_len {
            self.vad_lookback.pop_front();
        }

        if self.cooldown_remaining_steps > 0 {
            self.cooldown_remaining_steps -= 1;
            return false;
        }

        if wake_score.is_finite() && wake_score >= self.threshold && self.has_recent_vad_speech() {
            self.arm_cooldown();
            return true;
        }

        false
    }

    /// Convenience helper combining [`Self::observe_vad_frame`] and [`Self::evaluate_oww_step`]
    /// for callers stepping directly at 80 ms granularity.
    pub fn step_80ms(&mut self, vad_prob: f32, wake_score: f32) -> bool {
        self.observe_vad_frame(vad_prob);
        self.evaluate_oww_step(wake_score)
    }

    /// Advances the look-back ring and post-trigger cooldown by one silent 80 ms step without
    /// running openWakeWord inference (used while the silence gate keeps OWW asleep so stale VAD
    /// history and cooldown expire identically to always-on mode).
    pub fn advance_silent_step(&mut self) {
        self.pending_step_max_vad = 0.0;
        self.vad_lookback.push_back(0.0);
        while self.vad_lookback.len() > self.lookback_len {
            self.vad_lookback.pop_front();
        }
        if self.cooldown_remaining_steps > 0 {
            self.cooldown_remaining_steps -= 1;
        }
    }

    /// Clears the look-back ring and arms a full post-trigger cooldown window.
    pub fn arm_cooldown(&mut self) {
        self.pending_step_max_vad = 0.0;
        self.vad_lookback.clear();
        self.cooldown_remaining_steps = self.cooldown_steps;
    }

    /// Resets look-back history and cooldown (used on explicit pause/resume or stream restart).
    pub fn reset(&mut self) {
        self.pending_step_max_vad = 0.0;
        self.vad_lookback.clear();
        self.cooldown_remaining_steps = 0;
    }

    /// Remaining cooldown steps (80 ms each).
    pub fn cooldown_remaining_steps(&self) -> usize {
        self.cooldown_remaining_steps
    }

    /// Current number of 80 ms steps stored in the look-back VAD ring.
    pub fn lookback_len(&self) -> usize {
        self.vad_lookback.len()
    }
}

/// Computes normalized root-mean-square energy (`0.0..=1.0`) for a 16-bit PCM frame.
#[inline]
pub fn rms_f32(frame: &[i16]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = frame
        .iter()
        .map(|&s| {
            let v = f64::from(s) / 32768.0;
            v * v
        })
        .sum();
    let rms = (sum_sq / frame.len() as f64).sqrt() as f32;
    if rms.is_finite() && rms > 0.0 {
        rms
    } else {
        0.0
    }
}

/// Silence-gated openWakeWord state machine with lossless 1.44 s PCM backfill.
///
/// - Continuously records raw 16 kHz PCM into a lightweight rolling 2.5 s ring buffer (`40,000`
///   samples = ~80 KB).
/// - In dead room silence (`active_tail_frames == 0` and `rms < SILENCE_RMS_GATE`), skips BOTH
///   `silero_vad.onnx` and `OpenWakeWordPipeline::predict` (0 ONNX calls).
/// - When RMS exceeds `SILENCE_RMS_GATE`, runs cheap `silero_vad.onnx`; once speech is detected
///   (`vad_prob >= 0.15 || rms >= 0.012`), enters a 48-frame (~1.5 s) active speech window and
///   replays the last `1.44 s` (`23,040` samples = `18 x 80 ms` chunks) strictly prior to the
///   current frame through OWW so all 16 embedding frames are identically primed to always-on mode.
/// - After 1.5 s of trailing silence (`active_tail_frames` reaches `0`), marks `oww_sleeping = true`
///   so idle wake listening drops back to ~0% CPU.
#[derive(Debug, Clone)]
pub struct SilenceGateState {
    pcm_ring: AudioRingBuffer,
    active_tail_frames: usize,
    oww_sleeping: bool,
    skipped_oww_samples: usize,
}

impl Default for SilenceGateState {
    fn default() -> Self {
        Self::new()
    }
}

impl SilenceGateState {
    pub fn new() -> Self {
        Self {
            pcm_ring: AudioRingBuffer::new(SILENCE_GATE_PCM_RING_SAMPLES),
            active_tail_frames: 0,
            oww_sleeping: true,
            skipped_oww_samples: 0,
        }
    }

    pub fn is_oww_sleeping(&self) -> bool {
        self.oww_sleeping
    }

    pub fn active_tail_frames(&self) -> usize {
        self.active_tail_frames
    }

    pub fn pcm_ring_len(&self) -> usize {
        self.pcm_ring.len()
    }

    /// Resets active speech tail and puts OWW back to sleep while clearing buffered PCM so stale
    /// pre-command or pre-pause audio is never replayed on subsequent wake-ups.
    pub fn reset(&mut self) {
        self.pcm_ring.clear();
        self.active_tail_frames = 0;
        self.oww_sleeping = true;
        self.skipped_oww_samples = 0;
    }

    fn advance_sleeping_clock(&mut self, gate: &mut ContinuousWakeGate, samples: usize) {
        self.skipped_oww_samples += samples;
        while self.skipped_oww_samples >= OWW_FRAME_SAMPLES {
            self.skipped_oww_samples -= OWW_FRAME_SAMPLES;
            gate.advance_silent_step();
        }
    }
}

/// Internal abstraction allowing the production continuous-feed and silence-gated listening steps
/// ([`process_listening_frame`], [`process_silence_gated_listening_frame`]) to be unit-tested
/// deterministically without ONNX files.
trait WakeInferenceBackend {
    fn infer_vad(&mut self, frame_512: &[i16]) -> Result<f32, WakeError>;
    fn predict_oww(&mut self, samples: &[i16]) -> Result<Option<f32>, WakeError>;
    fn reset_oww(&mut self);
    fn reset(&mut self);
    fn model_name(&self) -> &str;
}

/// Runs one active-listening 32 ms (`512`-sample) frame through Silero VAD and openWakeWord
/// continuously, gating ONLY the trigger decision on `gate`'s rolling VAD look-back window.
///
/// - `predict_oww` is ALWAYS called regardless of `vad_prob` or cooldown so 80 ms mel/embedding
///   rolling buffers advance continuously on live silence and speech with zero onset clipping.
/// - Never resets `oww` during silence; calls `backend.reset()` ONLY when a wake trigger fires
///   (alongside `gate`'s cooldown) or on explicit pause/resume handled by the caller.
#[cfg_attr(not(test), allow(dead_code))]
fn process_listening_frame<B: WakeInferenceBackend>(
    backend: &mut B,
    gate: &mut ContinuousWakeGate,
    frame_512: &[i16],
) -> Result<Option<(f32, String)>, WakeError> {
    let vad_prob = backend.infer_vad(frame_512)?;
    gate.observe_vad_frame(vad_prob);
    let wake_score = backend.predict_oww(frame_512)?;
    if let Some(score) = wake_score {
        if gate.evaluate_oww_step(score) {
            let model_name = backend.model_name().to_string();
            backend.reset();
            return Ok(Some((score, model_name)));
        }
    }
    Ok(None)
}

/// Production silence-gated listening step with lossless `1.44 s` PCM backfill:
///
/// - Skips BOTH `silero_vad.onnx` and `OpenWakeWordPipeline::predict` when idle in dead room
///   silence (`active_tail_frames == 0 && rms < SILENCE_RMS_GATE`).
/// - On speech onset (`vad_prob >= 0.15 || rms >= 0.012`), replays up to `23,040` samples
///   (`18 * 80 ms = 1.44 s`) from the rolling `2.5 s` PCM ring buffer into freshly reset OWW
///   feature buffers right before scoring `frame_512`.
/// - Stays continuously active for `48` frames (`~1.5 s`) after the last speech activity, then
///   puts OWW back to sleep.
fn process_silence_gated_listening_frame<B: WakeInferenceBackend>(
    backend: &mut B,
    gate: &mut ContinuousWakeGate,
    silence_gate: &mut SilenceGateState,
    frame_512: &[i16],
) -> Result<Option<(f32, String)>, WakeError> {
    let rms = rms_f32(frame_512);

    if silence_gate.active_tail_frames == 0 {
        if rms < SILENCE_RMS_GATE {
            // Dead room silence: 0 ONNX calls.
            silence_gate.pcm_ring.push_slice(frame_512);
            silence_gate.advance_sleeping_clock(gate, frame_512.len());
            return Ok(None);
        }

        let vad_prob = backend.infer_vad(frame_512)?;
        if vad_prob < SILENCE_GATE_VAD_THRESHOLD && rms < FAST_ONSET_RMS_THRESHOLD {
            // Non-speech room noise: keep OWW asleep while preserving raw PCM for backfill.
            silence_gate.pcm_ring.push_slice(frame_512);
            silence_gate.advance_sleeping_clock(gate, frame_512.len());
            return Ok(None);
        }

        // Speech onset detected: enter ~1.5 s active window and losslessly re-prime OWW if asleep.
        silence_gate.active_tail_frames = SILENCE_GATE_ACTIVE_TAIL_FRAMES;
        silence_gate.skipped_oww_samples = 0;

        if silence_gate.oww_sleeping {
            backend.reset_oww();
            let backfill = silence_gate.pcm_ring.last_n(OWW_BACKFILL_SAMPLES);
            if !backfill.is_empty() {
                let _ = backend.predict_oww(&backfill)?;
            }
            silence_gate.oww_sleeping = false;
        }

        silence_gate.pcm_ring.push_slice(frame_512);
        gate.observe_vad_frame(vad_prob);
        if let Some(score) = backend.predict_oww(frame_512)? {
            if gate.evaluate_oww_step(score) {
                let model_name = backend.model_name().to_string();
                backend.reset();
                silence_gate.reset();
                return Ok(Some((score, model_name)));
            }
        }
        return Ok(None);
    }

    // Active speech window: run Silero VAD + OWW continuously while keeping PCM ring current.
    silence_gate.pcm_ring.push_slice(frame_512);
    let vad_prob = backend.infer_vad(frame_512)?;
    if vad_prob >= SILENCE_GATE_VAD_THRESHOLD || rms >= FAST_ONSET_RMS_THRESHOLD {
        silence_gate.active_tail_frames = SILENCE_GATE_ACTIVE_TAIL_FRAMES;
    } else {
        silence_gate.active_tail_frames = silence_gate.active_tail_frames.saturating_sub(1);
    }

    gate.observe_vad_frame(vad_prob);
    let wake_score = backend.predict_oww(frame_512)?;
    if let Some(score) = wake_score {
        if gate.evaluate_oww_step(score) {
            let model_name = backend.model_name().to_string();
            backend.reset();
            silence_gate.reset();
            return Ok(Some((score, model_name)));
        }
    }

    if silence_gate.active_tail_frames == 0 {
        silence_gate.oww_sleeping = true;
        silence_gate.skipped_oww_samples = 0;
    }
    Ok(None)
}

/// Deterministic quiet room-floor noise generator (`[-64, 63]` i16) used once at model load to
/// compute authentic baseline silence mel & embedding frames matching `openWakeWord`.
fn deterministic_baseline_audio(sample_count: usize) -> Vec<i16> {
    let mut state: u64 = 0x5EED_0DCA_1600_0001;
    let mut samples = Vec::with_capacity(sample_count);
    for _ in 0..sample_count {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let centered = ((state >> 57) as i16) - 64; // [-64, 63]
        samples.push(centered);
    }
    samples
}

/// Legacy lead-in cushion constant retained for compatibility (`96 ms` = 3 × 32 ms frames).
pub const POST_WAKE_LEADIN_MS: u64 = 96;
/// Sample count corresponding to [`POST_WAKE_LEADIN_MS`] at 16 kHz (`3 * 512 = 1,536`).
pub const POST_WAKE_LEADIN_SAMPLES: usize = 3 * VAD_FRAME_SAMPLES;
/// Early wake-tail grace window (`4 × 32 ms = 128 ms`) used to distinguish bare `"Hey Orca"`
/// vowel decay (0–3 frames) from continuous one-breath wake commands like `"Hey Orca, mute"`.
pub const CONTINUOUS_GRACE_FRAMES: usize = 4;
/// Minimum voiced frames inside [`CONTINUOUS_GRACE_FRAMES`] (`1..=4`) required for one-breath
/// continuous speech detection across the wake trigger.
pub const MIN_CONTINUOUS_GRACE_VOICED_FRAMES: usize = 2;
/// Minimum voiced frames after [`CONTINUOUS_GRACE_FRAMES`] (`> 4`, without an intervening pause)
/// required alongside [`MIN_CONTINUOUS_GRACE_VOICED_FRAMES`] to detect one-breath continuous
/// speech (e.g. `"Hey Orca, mute"` voicing frames `1..=8`).
pub const MIN_CONTINUOUS_POST_GRACE_VOICED_FRAMES: usize = 2;
/// Consecutive unvoiced frames (`3 × 32 ms = 96 ms`) that break continuous one-breath chaining
/// from the wake trigger so paused commands trim cleanly without `"Hey Orca"` pre-buffer bleed.
pub const CONTINUOUS_BREAK_SILENCE_FRAMES: usize = 3;
/// Grace window immediately after wake trigger (`6 × 32 ms = 192 ms`) for paused post-wake
/// commands so trailing `"Orca"` vowel energy never triggers paused-command detection.
pub const WAKE_TAIL_GRACE_FRAMES: usize = 6;
/// Minimum voiced frames AFTER [`WAKE_TAIL_GRACE_FRAMES`] (`3 × 32 ms = 96 ms`) required to
/// classify a paused post-wake utterance as a spoken command instead of a bare wake word.
pub const MIN_POST_WAKE_SPEECH_FRAMES: usize = 3;
/// Pre-speech padding (`6 × 32 ms = 192 ms` = `3,072` samples) retained before the first
/// post-grace voiced frame when trimming paused command audio.
pub const PRE_SPEECH_PAD_SAMPLES: usize = 6 * VAD_FRAME_SAMPLES;
/// Minimum silent listening window after wake trigger (`5,000 ms` / 32 ms = `156` frames, ~5 s)
/// before declaring a bare wake word, letting the user speak naturally anytime within 5 seconds
/// without being interrupted by a greeting prompt.
pub const MIN_POST_WAKE_LISTEN_MS: u64 = 5_000;

/// Pure end-of-speech state machine after a wake-word detection.
///
/// Stores the full rolling `pre_buffer` (~1,000 ms) separately from `post_wake_samples`:
/// - **One-breath continuous speech right through the trigger** (e.g. `"Hey Orca, mute"` where
///   voicing continues across `1..=4` and past `128 ms` into `>= 192 ms` without an intervening
///   pause): classifies as `heard_speech_after_wake = true` with `continuous_from_trigger = true`
///   and concatenates `pre_buffer + post_wake_samples` so short one-breath commands never clip
///   (`strip_wake_prefix` cleanly strips `"Hey Orca"`).
/// - **Paused command after wake**: trim to `PRE_SPEECH_PAD_SAMPLES` before the
///   first command frame. After a locally verified address, speech that starts
///   almost at the trigger can be part of the same breath. Keep the normal
///   command buffer in that case so a quiet first word survives the trim.
/// - **Bare `"Hey Orca"` + silence** (trailing vowel decays within `<= 128 ms` with `< 2`
///   post-grace voiced frames): waits silently up to `MIN_POST_WAKE_LISTEN_MS` (~5 s) and returns
///   an empty `Vec` so `orcad` handles `BareWake` locally with zero ASR call.
#[derive(Debug, Clone)]
pub struct WakeCommandCapture {
    phrase_check: Option<phrase::PhraseCheck>,
    preview: Option<CancellationToken>,
    previews_started: u8,
    pre_buffer: Vec<i16>,
    command_lookback: usize,
    post_wake_samples: Vec<i16>,
    wake_score: f64,
    silence_frames: usize,
    trailing_silence_frames_limit: usize,
    silence_budget: AdaptiveSilenceBudget,
    max_post_samples: usize,
    heard_speech_after_wake: bool,
    min_post_wake_frames: usize,
    post_wake_frames: usize,
    grace_voiced_frames: usize,
    post_grace_voiced_frames: usize,
    voiced_after_192ms: usize,
    first_command_sample_idx: Option<usize>,
    continuous_chain_broken: bool,
    continuous_from_trigger: bool,
}

impl WakeCommandCapture {
    pub fn start(pre_buffer: Vec<i16>, wake_score: f64, config: &WakeConfig) -> Self {
        let frame_ms = (VAD_FRAME_SAMPLES as u64 * 1000) / CAPTURE_SAMPLE_RATE_HZ as u64; // 32 ms
        let trailing_silence_frames_limit =
            (config.trailing_silence_ms.max(frame_ms) / frame_ms).max(1) as usize;
        // Wait silently for ~5 seconds (5,000 ms / 32 ms = 156 frames) after wake trigger before
        // declaring a bare wake so the user can speak naturally anytime within those 5 seconds.
        let min_post_wake_frames = (MIN_POST_WAKE_LISTEN_MS / frame_ms).max(1) as usize;
        // Budget the full 5s initial silent wait PLUS `config.max_command_ms` so pausing 4.5s
        // before speaking a full-length command is never cut off early.
        let max_post_ms = MIN_POST_WAKE_LISTEN_MS.saturating_add(config.max_command_ms);
        let max_post_samples = (((max_post_ms as u128 * CAPTURE_SAMPLE_RATE_HZ as u128) / 1000)
            as usize)
            .max(VAD_FRAME_SAMPLES);

        Self {
            phrase_check: None,
            preview: None,
            previews_started: 0,
            command_lookback: pre_buffer.len(),
            pre_buffer,
            post_wake_samples: Vec::new(),
            wake_score,
            silence_frames: 0,
            trailing_silence_frames_limit,
            silence_budget: AdaptiveSilenceBudget::new(config.trailing_silence_ms),
            max_post_samples,
            heard_speech_after_wake: false,
            min_post_wake_frames,
            post_wake_frames: 0,
            grace_voiced_frames: 0,
            post_grace_voiced_frames: 0,
            voiced_after_192ms: 0,
            first_command_sample_idx: None,
            continuous_chain_broken: false,
            continuous_from_trigger: false,
        }
    }

    /// Feeds one 512-sample (32 ms) frame and its Silero VAD probability.
    /// Returns `true` when post-wake listening has endpointed (either as a spoken command or as a
    /// bare wake word — inspect [`Self::has_post_wake_speech`] to distinguish).
    pub fn push_frame(&mut self, frame: &[i16], vad_prob: f32, vad_threshold: f32) -> bool {
        let frame_start_idx = self.post_wake_samples.len();
        self.post_wake_samples.extend_from_slice(frame);
        self.post_wake_frames += 1;

        let was_hearing_command = self.heard_speech_after_wake;
        let is_voiced = vad_prob >= vad_threshold;
        if is_voiced {
            if let Some(preview) = self.preview.take() {
                preview.cancel();
            }
            self.silence_frames = 0;
            if self.post_wake_frames <= CONTINUOUS_GRACE_FRAMES {
                self.grace_voiced_frames += 1;
            } else {
                if !self.continuous_chain_broken {
                    self.post_grace_voiced_frames += 1;
                    if self.grace_voiced_frames >= MIN_CONTINUOUS_GRACE_VOICED_FRAMES
                        && self.post_grace_voiced_frames >= MIN_CONTINUOUS_POST_GRACE_VOICED_FRAMES
                    {
                        self.heard_speech_after_wake = true;
                        self.continuous_from_trigger = true;
                    }
                }
                if self.post_wake_frames > WAKE_TAIL_GRACE_FRAMES {
                    self.voiced_after_192ms += 1;
                    if self.first_command_sample_idx.is_none() {
                        self.first_command_sample_idx = Some(frame_start_idx);
                    }
                    if self.voiced_after_192ms >= MIN_POST_WAKE_SPEECH_FRAMES {
                        self.heard_speech_after_wake = true;
                    }
                }
            }
        } else {
            self.silence_frames += 1;
            if !self.continuous_from_trigger
                && self.silence_frames >= CONTINUOUS_BREAK_SILENCE_FRAMES
            {
                self.continuous_chain_broken = true;
            }
        }

        if self.heard_speech_after_wake {
            if !was_hearing_command {
                // Seed adaptive budget with initial command speech frames (excluding pre-command wait).
                let seed_frames = if self.continuous_from_trigger {
                    self.grace_voiced_frames
                        .saturating_add(self.post_grace_voiced_frames)
                } else {
                    self.voiced_after_192ms
                }
                .max(1);
                for _ in 0..seed_frames {
                    self.silence_budget.observe_frame(true);
                }
            } else {
                self.silence_budget.observe_frame(is_voiced);
            }
        }

        self.at_capture_limit() || self.reached_silence()
    }

    fn at_capture_limit(&self) -> bool {
        self.post_wake_samples.len() >= self.max_post_samples
    }

    fn reached_silence(&self) -> bool {
        if self.heard_speech_after_wake {
            self.silence_budget.should_endpoint()
        } else {
            self.post_wake_frames >= self.min_post_wake_frames
                && self.silence_frames >= self.trailing_silence_frames_limit
        }
    }

    /// Returns the active adaptive silence threshold (ms) currently applied to command speech.
    pub fn required_silence_ms(&self) -> u64 {
        self.silence_budget.required_silence_ms()
    }

    /// Returns `true` when post-wake speech was detected (either continuous one-breath speech
    /// across the trigger or paused post-wake speech within the 5-second listening window).
    pub fn has_post_wake_speech(&self) -> bool {
        self.heard_speech_after_wake
    }

    /// Returns `true` when speech continued uninterrupted across the wake trigger (one-breath
    /// command like `"Hey Orca, mute"`), causing the full rolling `pre_buffer` to be prepended.
    pub fn is_continuous_from_trigger(&self) -> bool {
        self.continuous_from_trigger
    }

    // A correction can replace one cancelled preview. Skip long speech, a
    // still-unverified phrase, or a short endpoint budget. This never
    // changes the audio or the decision to finish waiting for corrections.
    fn preview_at_pause(&mut self) -> Option<WakePause> {
        if self.previews_started >= 2
            || self.preview.is_some()
            || !self.heard_speech_after_wake
            || self.silence_frames < 8
            || self.required_silence_ms() < 700
            || self.post_wake_samples.len() > 5 * CAPTURE_SAMPLE_RATE_HZ as usize
            || self.phrase_check.as_ref().is_some_and(|p| !p.verified())
        {
            return None;
        }
        let resumed = CancellationToken::new();
        self.previews_started += 1;
        self.preview = Some(resumed.clone());
        Some(WakePause {
            samples: self.command_samples().into(),
            resumed,
        })
    }

    /// Returns post-wake command samples when [`Self::has_post_wake_speech`] is `true`, or an
    /// empty `Vec` when only a bare wake word was spoken:
    /// - Continuous one-breath commands prepend the full rolling `pre_buffer` so early syllables
    ///   (e.g. `"mute"` or `"open"`) are never clipped.
    /// - Paused commands normally retain [`PRE_SPEECH_PAD_SAMPLES`] before
    ///   the first post-grace voiced frame. Locally verified speech near
    ///   the trigger can include the same lookback as a one-breath command.
    pub fn into_command_samples_and_score(self) -> (Vec<i16>, f64) {
        (self.command_samples(), self.wake_score)
    }

    fn command_samples(&self) -> Vec<i16> {
        self.trim_command(
            self.phrase_check
                .as_ref()
                .is_some_and(|check| check.verified()),
        )
    }

    fn trim_command(&self, verified: bool) -> Vec<i16> {
        if !self.heard_speech_after_wake {
            return Vec::new();
        }
        // A soft onset ("what", "don't") can fall into a gap in the VAD
        // chain. When the usual trim would land within one 128 ms grace
        // period of the trigger, keep the whole address as an ASR cue.
        // Never include the additional local-only verification lookback.
        let near_trigger = verified
            && self.command_lookback != 0
            && self.first_command_sample_idx.is_some_and(|first| {
                first < PRE_SPEECH_PAD_SAMPLES + CONTINUOUS_GRACE_FRAMES * VAD_FRAME_SAMPLES
            });
        if self.continuous_from_trigger || near_trigger {
            let mut combined =
                Vec::with_capacity(self.pre_buffer.len() + self.post_wake_samples.len());
            let start = self.pre_buffer.len().saturating_sub(self.command_lookback);
            combined.extend_from_slice(&self.pre_buffer[start..]);
            combined.extend_from_slice(&self.post_wake_samples);
            return combined;
        }
        let start_idx = self
            .first_command_sample_idx
            .map(|idx| idx.saturating_sub(PRE_SPEECH_PAD_SAMPLES))
            .unwrap_or(0)
            .min(self.post_wake_samples.len());
        self.post_wake_samples[start_idx..].to_vec()
    }

    /// Returns trimmed post-wake command samples (or empty `Vec` on bare wake) and wake score.
    pub fn into_samples_and_score(self) -> (Vec<i16>, f64) {
        self.into_command_samples_and_score()
    }
}

/// Event emitted to `orcad` when a wake-word utterance finishes recording.
#[derive(Clone)]
pub struct WakeEvent {
    /// Complete 16 kHz mono command. Never reuse a path across turns.
    pub samples: Arc<[i16]>,
    pub wake_score: f64,
    pub audio_duration_ms: i64,
    pub model_used: String,
}

impl std::fmt::Debug for WakeEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WakeEvent")
            .field("audio_duration_ms", &self.audio_duration_ms)
            .field("wake_score", &self.wake_score)
            .finish_non_exhaustive()
    }
}

/// Transient input to on-device speech preparation only. Not a command.
#[derive(Clone)]
pub struct WakePause {
    pub samples: Arc<[i16]>,
    pub resumed: CancellationToken,
}

impl std::fmt::Debug for WakePause {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WakePause").finish_non_exhaustive()
    }
}

/// Real-time lifecycle notifications emitted by the local wake-word listener.
///
/// - `Detected` fires immediately when `score >= wake_cfg.threshold` so `orcad` can perform
///   `<2ms` TTS barge-in cancellation and show the `"Listening..."` status pill right away.
/// - `SegmentReady` fires once Silero VAD captures genuine post-wake command speech, detects
///   trailing silence and passes only the trimmed command in memory.
/// - `BareWake` fires when the user spoke only the wake phrase (`"Hey Orca"`) followed by
///   silence with no post-wake command so `orcad` can acknowledge locally and open a follow-up
///   listen window without sending the wake phrase to a provider.
/// - `CaptureAborted` fires whenever an active post-wake capture is discarded without emitting
///   `SegmentReady` or `BareWake` (e.g., paused for PTT, wake toggled off, mic muted, capture
///   error, or failed phrase check) so `orcad` releases its `orca_active` submap hold without leaking.
#[derive(Debug, Clone)]
pub enum WakeNotification {
    Detected {
        capture_epoch: u64,
        wake_score: f64,
        model_used: String,
    },
    /// Best-effort local rendering opportunity. Does not release capture.
    Pause(WakePause),
    SegmentReady(WakeEvent),
    /// User spoke only the wake phrase ("Hey Orca") followed by silence (no post-wake command).
    /// `orcad` should acknowledge locally ("How can I help?") and open a follow-up listen window
    /// without sending the wake phrase to a provider.
    BareWake {
        wake_score: f64,
        model_used: String,
    },
    CaptureAborted,
}

struct LoadedSileroOrt {
    session: Session,
    is_v5: bool,
}

/// Silero VAD ONNX session supporting both v5 (`state` `[2,1,128]`, 576 samples) and v4 (`h`/`c`).
///
/// Supports both eager loading ([`Self::load`], used by wake-word initialization and download
/// verification) and lazy loading ([`Self::new_lazy`] / [`try_load_silero_vad`], used by
/// full-duplex follow-up/barge-in so `orcad` avoids holding a duplicate `silero_vad.onnx` session
/// when `conversation_mode = false`). Reuses pre-allocated input scratch buffers across frames.
pub struct SileroVadSession {
    model_path: PathBuf,
    ort_dylib_path: Option<PathBuf>,
    loaded: Option<LoadedSileroOrt>,
    last_load_failure: Option<Instant>,
    last_used: Option<Instant>,
    frame_buf: SileroFrameBuffer,
    state: Vec<f32>,
    h: Vec<f32>,
    c: Vec<f32>,
    input_scratch: Vec<f32>,
    sr_scalar: [i64; 1],
}

impl SileroVadSession {
    fn load_ort_session(path: &Path) -> Result<LoadedSileroOrt, WakeError> {
        let session = Session::builder()
            .map_err(|e| WakeError::OrtRuntime(e.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| WakeError::OrtRuntime(e.to_string()))?
            .with_intra_threads(1)
            .map_err(|e| WakeError::OrtRuntime(e.to_string()))?
            .commit_from_file(path)
            .map_err(|e| WakeError::OrtRuntime(format!("silero_vad load failed: {e}")))?;

        let is_v5 = session.inputs().iter().any(|inp| inp.name() == "state");
        Ok(LoadedSileroOrt { session, is_v5 })
    }

    pub fn load(path: &Path) -> Result<Self, WakeError> {
        let loaded = Self::load_ort_session(path)?;
        Ok(Self {
            model_path: path.to_path_buf(),
            ort_dylib_path: None,
            loaded: Some(loaded),
            last_load_failure: None,
            last_used: Some(Instant::now()),
            frame_buf: SileroFrameBuffer::new(),
            state: vec![0.0f32; SILERO_STATE_LEN],
            h: vec![0.0f32; 2 * 64],
            c: vec![0.0f32; 2 * 64],
            input_scratch: Vec::with_capacity(SILERO_V5_INPUT_SAMPLES),
            sr_scalar: [CAPTURE_SAMPLE_RATE_HZ as i64],
        })
    }

    /// Creates a lazy-loading Silero VAD session handle whose ONNX Runtime session is not loaded
    /// until the first [`Self::infer`] call.
    pub fn new_lazy(path: PathBuf, ort_dylib_path: PathBuf) -> Self {
        Self {
            model_path: path,
            ort_dylib_path: Some(ort_dylib_path),
            loaded: None,
            last_load_failure: None,
            last_used: None,
            frame_buf: SileroFrameBuffer::new(),
            state: vec![0.0f32; SILERO_STATE_LEN],
            h: vec![0.0f32; 2 * 64],
            c: vec![0.0f32; 2 * 64],
            input_scratch: Vec::with_capacity(SILERO_V5_INPUT_SAMPLES),
            sr_scalar: [CAPTURE_SAMPLE_RATE_HZ as i64],
        }
    }

    /// Returns `true` when the underlying ONNX Runtime session is currently resident in memory.
    pub fn is_loaded(&self) -> bool {
        self.loaded.is_some()
    }

    /// Drops the resident ONNX Runtime session (if loaded) and resets LSTM state.
    /// Returns `true` if a loaded session was released.
    ///
    /// Callers that guard this session with a mutex should release the lock before calling
    /// [`crate::ort_runtime::trim_glibc_heap`] to reclaim freed glibc heap pages back to the OS.
    pub fn unload(&mut self) -> bool {
        let was_loaded = self.loaded.take().is_some();
        self.reset();
        if was_loaded {
            self.last_used = None;
            debug!(
                path = %self.model_path.display(),
                "Unloaded Silero VAD ONNX session"
            );
        }
        was_loaded
    }

    /// Drops the resident ONNX Runtime session if it has been idle for at least `max_idle`.
    /// Returns `true` if a loaded session was released; callers should drop any surrounding
    /// mutex guard before calling [`crate::ort_runtime::trim_glibc_heap`].
    pub fn unload_if_idle(&mut self, max_idle: Duration) -> bool {
        if !self.is_loaded() {
            return false;
        }
        if self
            .last_used
            .is_some_and(|used| used.elapsed() >= max_idle)
        {
            return self.unload();
        }
        false
    }

    fn ensure_loaded(&mut self) -> Result<(), WakeError> {
        if self.loaded.is_some() {
            return Ok(());
        }
        if let Some(failed_at) = self.last_load_failure {
            if failed_at.elapsed() < SILERO_LAZY_LOAD_RETRY_BACKOFF {
                return Err(WakeError::OrtRuntime(
                    "silero_vad lazy load recently failed (backing off)".into(),
                ));
            }
        }
        if let Some(ref ort_path) = self.ort_dylib_path {
            if let Err(err) = ensure_ort_initialized(ort_path) {
                self.last_load_failure = Some(Instant::now());
                return Err(WakeError::OrtInit(err));
            }
        }
        match Self::load_ort_session(&self.model_path) {
            Ok(loaded) => {
                self.loaded = Some(loaded);
                self.last_load_failure = None;
                self.last_used = Some(Instant::now());
                info!(
                    path = %self.model_path.display(),
                    "Loaded Silero VAD ONNX session on demand"
                );
                Ok(())
            }
            Err(err) => {
                self.last_load_failure = Some(Instant::now());
                warn!(
                    path = %self.model_path.display(),
                    error = %err,
                    "Failed to lazy-load Silero VAD ONNX session"
                );
                Err(err)
            }
        }
    }

    pub fn reset(&mut self) {
        self.frame_buf.reset();
        self.state.fill(0.0);
        self.h.fill(0.0);
        self.c.fill(0.0);
    }

    pub fn infer(&mut self, frame_512: &[i16]) -> Result<f32, WakeError> {
        self.ensure_loaded()?;
        let loaded = self
            .loaded
            .as_mut()
            .expect("Silero VAD session present after ensure_loaded");

        if loaded.is_v5 {
            self.frame_buf
                .push_i16_frame_into(frame_512, &mut self.input_scratch);
            let (prob, next_state_buf) = {
                let input_tensor = TensorRef::from_array_view((
                    [1usize, SILERO_V5_INPUT_SAMPLES],
                    self.input_scratch.as_slice(),
                ))
                .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;
                let state_tensor =
                    TensorRef::from_array_view(([2usize, 1, 128], self.state.as_slice()))
                        .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;
                let sr_tensor = TensorRef::from_array_view(((), self.sr_scalar.as_slice()))
                    .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;

                let outputs = loaded
                    .session
                    .run(ort::inputs![
                        "input" => input_tensor,
                        "state" => state_tensor,
                        "sr" => sr_tensor,
                    ])
                    .map_err(|e| WakeError::OrtRuntime(format!("silero_vad v5 run failed: {e}")))?;

                let (_, prob_slice) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;
                let prob = prob_slice.first().copied().unwrap_or(0.0);

                let mut next_state = [0.0f32; SILERO_STATE_LEN];
                let mut has_next_state = false;
                if outputs.len() > 1 {
                    let (_, next_slice) = outputs[1]
                        .try_extract_tensor::<f32>()
                        .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;
                    if next_slice.len() == next_state.len() {
                        next_state.copy_from_slice(next_slice);
                        has_next_state = true;
                    }
                }
                (prob, has_next_state.then_some(next_state))
            };
            if let Some(next_state) = next_state_buf {
                self.state.copy_from_slice(&next_state);
            }
            self.last_used = Some(Instant::now());
            Ok(prob)
        } else {
            self.input_scratch.clear();
            for &s in frame_512.iter().take(VAD_FRAME_SAMPLES) {
                self.input_scratch.push(s as f32 / 32768.0);
            }
            if self.input_scratch.len() < VAD_FRAME_SAMPLES {
                self.input_scratch.resize(VAD_FRAME_SAMPLES, 0.0);
            }

            let (prob, next_hc) = {
                let input_tensor = TensorRef::from_array_view((
                    [1usize, VAD_FRAME_SAMPLES],
                    &self.input_scratch[..VAD_FRAME_SAMPLES],
                ))
                .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;
                let h_tensor = TensorRef::from_array_view(([2usize, 1, 64], self.h.as_slice()))
                    .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;
                let c_tensor = TensorRef::from_array_view(([2usize, 1, 64], self.c.as_slice()))
                    .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;
                let sr_tensor = TensorRef::from_array_view(([1usize], self.sr_scalar.as_slice()))
                    .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;

                let outputs = loaded
                    .session
                    .run(ort::inputs![
                        "input" => input_tensor,
                        "h" => h_tensor,
                        "c" => c_tensor,
                        "sr" => sr_tensor,
                    ])
                    .map_err(|e| WakeError::OrtRuntime(format!("silero_vad v4 run failed: {e}")))?;

                let (_, prob_slice) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;
                let prob = prob_slice.first().copied().unwrap_or(0.0);

                let mut next_h = None;
                let mut next_c = None;
                if outputs.len() >= 3 {
                    if let Ok((_, hn)) = outputs[1].try_extract_tensor::<f32>() {
                        if hn.len() == 2 * 64 {
                            let mut buf = [0.0f32; 2 * 64];
                            buf.copy_from_slice(hn);
                            next_h = Some(buf);
                        }
                    }
                    if let Ok((_, cn)) = outputs[2].try_extract_tensor::<f32>() {
                        if cn.len() == 2 * 64 {
                            let mut buf = [0.0f32; 2 * 64];
                            buf.copy_from_slice(cn);
                            next_c = Some(buf);
                        }
                    }
                }
                (prob, (next_h, next_c))
            };
            if let Some(hn) = next_hc.0 {
                self.h.copy_from_slice(&hn);
            }
            if let Some(cn) = next_hc.1 {
                self.c.copy_from_slice(&cn);
            }
            self.last_used = Some(Instant::now());
            Ok(prob)
        }
    }
}

/// 3-stage openWakeWord ONNX inference pipeline (`melspectrogram` -> `embedding` -> `wake`)
/// reusing pre-allocated mel, embedding, and wake-window scratch buffers across 80 ms steps.
struct OpenWakeWordPipeline {
    mel_session: Session,
    emb_session: Session,
    wake_session: Session,
    buffers: OwwFeatureBuffers,
    model_name: String,
    mel_input_scratch: Vec<f32>,
    emb_window_scratch: Vec<f32>,
    wake_window_scratch: Vec<f32>,
}

impl OpenWakeWordPipeline {
    fn load(models: &ResolvedWakeModels) -> Result<Self, WakeError> {
        let load_session = |path: &Path, label: &str| -> Result<Session, WakeError> {
            Session::builder()
                .map_err(|e| WakeError::OrtRuntime(e.to_string()))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| WakeError::OrtRuntime(e.to_string()))?
                .with_intra_threads(1)
                .map_err(|e| WakeError::OrtRuntime(e.to_string()))?
                .commit_from_file(path)
                .map_err(|e| WakeError::OrtRuntime(format!("{label} load failed: {e}")))
        };

        let mut pipeline = Self {
            mel_session: load_session(&models.melspectrogram, "melspectrogram")?,
            emb_session: load_session(&models.embedding, "embedding_model")?,
            wake_session: load_session(&models.wake_classifier, &models.wake_model_name)?,
            buffers: OwwFeatureBuffers::new(),
            model_name: models.wake_model_name.clone(),
            mel_input_scratch: Vec::with_capacity(OWW_MEL_CHUNK_INPUT_SAMPLES),
            emb_window_scratch: Vec::with_capacity(OWW_MEL_WINDOW_FRAMES * OWW_MEL_BINS),
            wake_window_scratch: Vec::with_capacity(OWW_EMBEDDING_WINDOW * OWW_EMBEDDING_DIM),
        };
        if let Err(err) = pipeline.preseed_silence_baselines() {
            debug!(
                error = %err,
                "using default openWakeWord silence baselines (ONNX warmup skipped)"
            );
        }
        Ok(pipeline)
    }

    /// Computes authentic model-derived silence mel and embedding baselines once at load time
    /// (matching `openWakeWord.utils.AudioFeatures.__init__`) so every start and reset has warm
    /// rolling buffers ready to score a short wake phrase on the very first 80 ms chunk.
    fn preseed_silence_baselines(&mut self) -> Result<(), WakeError> {
        // 2.5 seconds of low-amplitude room-floor noise produces >240 mel frames and >20 embeddings.
        let warmup_samples = deterministic_baseline_audio(CAPTURE_SAMPLE_RATE_HZ as usize * 5 / 2);
        let mut scratch = OwwFeatureBuffers::new();
        let mut mel_history = Vec::new();
        let mut emb_history = Vec::new();

        scratch.push_raw_audio(&warmup_samples);
        while scratch.pop_next_audio_chunk_into(&mut self.mel_input_scratch) {
            let mel_in = TensorRef::from_array_view((
                [1usize, self.mel_input_scratch.len()],
                self.mel_input_scratch.as_slice(),
            ))
            .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;
            let mel_out = self
                .mel_session
                .run(ort::inputs![mel_in])
                .map_err(|e| WakeError::OrtRuntime(format!("melspectrogram warmup: {e}")))?;
            let (_, mel_raw) = mel_out[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;

            for frame in mel_raw.as_chunks::<OWW_MEL_BINS>().0 {
                let mut scaled = [0.0f32; OWW_MEL_BINS];
                for (dst, &val) in scaled.iter_mut().zip(frame.iter()) {
                    *dst = scale_oww_mel(val);
                }
                mel_history.push(scaled);
            }

            let emb_session = &mut self.emb_session;
            scratch.push_mel_raw_and_process_windows(
                mel_raw,
                &mut self.emb_window_scratch,
                |window, _| {
                    let emb_in = TensorRef::from_array_view((
                        [1usize, OWW_MEL_WINDOW_FRAMES, OWW_MEL_BINS, 1],
                        window,
                    ))
                    .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;
                    let emb_out = emb_session.run(ort::inputs![emb_in]).map_err(|e| {
                        WakeError::OrtRuntime(format!("embedding_model warmup: {e}"))
                    })?;
                    let (_, emb_vec) = emb_out[0]
                        .try_extract_tensor::<f32>()
                        .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;
                    if emb_vec.len() >= OWW_EMBEDDING_DIM {
                        let mut arr = [0.0f32; OWW_EMBEDDING_DIM];
                        arr.copy_from_slice(&emb_vec[..OWW_EMBEDDING_DIM]);
                        emb_history.push(arr);
                    }
                    Ok::<(), WakeError>(())
                },
            )?;
        }

        if mel_history.len() >= OWW_MEL_WINDOW_FRAMES && emb_history.len() >= OWW_EMBEDDING_WINDOW {
            self.buffers.seed_baselines(mel_history, emb_history);
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.buffers.reset();
    }

    /// Feeds 16 kHz `i16` samples continuously (draining every complete 1280-sample / 80 ms step
    /// through `melspectrogram -> embedding -> wake` using pre-allocated scratch buffers) and
    /// returns the highest wake score produced.
    fn predict(&mut self, samples: &[i16]) -> Result<Option<f32>, WakeError> {
        self.buffers.push_raw_audio(samples);
        let mut best_score: Option<f32> = None;

        while self
            .buffers
            .pop_next_audio_chunk_into(&mut self.mel_input_scratch)
        {
            let mel_in = TensorRef::from_array_view((
                [1usize, self.mel_input_scratch.len()],
                self.mel_input_scratch.as_slice(),
            ))
            .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;
            let mel_out = self
                .mel_session
                .run(ort::inputs![mel_in])
                .map_err(|e| WakeError::OrtRuntime(format!("melspectrogram run: {e}")))?;
            let (_, mel_raw) = mel_out[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;

            let emb_session = &mut self.emb_session;
            let wake_session = &mut self.wake_session;
            let emb_window_scratch = &mut self.emb_window_scratch;
            let wake_window_scratch = &mut self.wake_window_scratch;

            self.buffers.push_mel_raw_and_process_windows(
                mel_raw,
                emb_window_scratch,
                |window, buffers| {
                    let emb_in = TensorRef::from_array_view((
                        [1usize, OWW_MEL_WINDOW_FRAMES, OWW_MEL_BINS, 1],
                        window,
                    ))
                    .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;
                    let emb_out = emb_session
                        .run(ort::inputs![emb_in])
                        .map_err(|e| WakeError::OrtRuntime(format!("embedding_model run: {e}")))?;
                    let (_, emb_vec) = emb_out[0]
                        .try_extract_tensor::<f32>()
                        .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;

                    if buffers.push_embedding_into(emb_vec, wake_window_scratch) {
                        let wake_in = TensorRef::from_array_view((
                            [1usize, OWW_EMBEDDING_WINDOW, OWW_EMBEDDING_DIM],
                            wake_window_scratch.as_slice(),
                        ))
                        .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;
                        let wake_out = wake_session.run(ort::inputs![wake_in]).map_err(|e| {
                            WakeError::OrtRuntime(format!("wake classifier run: {e}"))
                        })?;
                        let (_, score_slice) = wake_out[0]
                            .try_extract_tensor::<f32>()
                            .map_err(|e| WakeError::OrtRuntime(e.to_string()))?;
                        if let Some(&score) = score_slice.first() {
                            best_score = Some(best_score.map_or(score, |prev| prev.max(score)));
                        }
                    }
                    Ok::<(), WakeError>(())
                },
            )?;
        }

        Ok(best_score)
    }
}

struct OrtWakeBackend {
    vad: SileroVadSession,
    oww: OpenWakeWordPipeline,
}

impl WakeInferenceBackend for OrtWakeBackend {
    fn infer_vad(&mut self, frame_512: &[i16]) -> Result<f32, WakeError> {
        self.vad.infer(frame_512)
    }

    fn predict_oww(&mut self, samples: &[i16]) -> Result<Option<f32>, WakeError> {
        self.oww.predict(samples)
    }

    fn reset_oww(&mut self) {
        self.oww.reset();
    }

    fn reset(&mut self) {
        self.vad.reset();
        self.oww.reset();
    }

    fn model_name(&self) -> &str {
        &self.oww.model_name
    }
}

struct LoadedWakeEngine {
    backend: OrtWakeBackend,
    gate: ContinuousWakeGate,
    silence_gate: SilenceGateState,
}

impl LoadedWakeEngine {
    fn new(
        vad: SileroVadSession,
        oww: OpenWakeWordPipeline,
        threshold: f32,
        vad_threshold: f32,
    ) -> Self {
        Self {
            backend: OrtWakeBackend { vad, oww },
            gate: ContinuousWakeGate::new(threshold, vad_threshold),
            silence_gate: SilenceGateState::new(),
        }
    }

    fn process_listening_frame(
        &mut self,
        frame_512: &[i16],
    ) -> Result<Option<(f32, String)>, WakeError> {
        process_silence_gated_listening_frame(
            &mut self.backend,
            &mut self.gate,
            &mut self.silence_gate,
            frame_512,
        )
    }

    fn infer_command_vad(&mut self, frame_512: &[i16]) -> Result<(f32, String), WakeError> {
        let vad_prob = self.backend.infer_vad(frame_512)?;
        Ok((vad_prob, self.backend.model_name().to_string()))
    }

    fn on_command_capture_finished(&mut self) {
        self.backend.reset();
        self.gate.arm_cooldown();
        self.silence_gate.reset();
    }

    fn reset_all(&mut self) {
        self.backend.reset();
        self.gate.reset();
        self.silence_gate.reset();
    }
}

// A foreground turn, a duplex microphone, and a still-closing recorder
// can all overlap. Releasing any one of them must not resume detection
// until the last owner has left.
#[derive(Default)]
struct DetectionPauses {
    manual: AtomicBool,
    owners: AtomicUsize,
}

impl DetectionPauses {
    fn active(&self) -> bool {
        self.manual.load(Ordering::SeqCst) || self.owners.load(Ordering::SeqCst) != 0
    }

    fn acquire(self: &Arc<Self>, notify: &Arc<Notify>) -> DetectionPause {
        if self.owners.fetch_add(1, Ordering::SeqCst) == 0 {
            notify.notify_waiters();
        }
        DetectionPause {
            pauses: Arc::clone(self),
            notify: Arc::clone(notify),
        }
    }
}

/// Independent suspension of the background detector. Dropping the last
/// guard permits it to resume if the user has kept listening enabled.
#[must_use]
pub struct DetectionPause {
    pauses: Arc<DetectionPauses>,
    notify: Arc<Notify>,
}

impl Drop for DetectionPause {
    fn drop(&mut self) {
        if self.pauses.owners.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.notify.notify_waiters();
        }
    }
}

/// Runtime controller for the local always-on trigger-word engine.
///
/// Degrades gracefully if ONNX models or `libonnxruntime.so` are absent, keeping
/// Push-to-Talk fully operational while reporting actionable setup hints via `status_note()`.
pub struct WakeController {
    wake_config: WakeConfig,
    audio_config: AudioConfig,
    enabled: Arc<AtomicBool>,
    available: bool,
    paused: Arc<AtomicBool>,
    duplex_paused: Arc<DetectionPauses>,
    cancel_epoch: Arc<AtomicU64>,
    status_note: Option<String>,
    resolved_models: Option<ResolvedWakeModels>,
    engine: Option<Arc<Mutex<LoadedWakeEngine>>>,
    phrase_recognizer: Option<Arc<crate::asr::OnnxAsrEngine>>,
    state_notify: Arc<Notify>,
}

impl WakeController {
    /// Probes ONNX Runtime and wake-word models without failing startup if models are missing.
    pub fn new(wake_config: WakeConfig, audio_config: AudioConfig) -> Self {
        Self::new_with_asr(
            wake_config,
            audio_config,
            &crate::asr::AsrEngine::new(Default::default()),
        )
    }

    /// Share the daemon's on-device recognizer, including its idle unload
    /// and cancellation logic. The packaged Jarvis model needs a second
    /// local check even when the main conversation uses cloud audio.
    pub fn new_with_asr(
        wake_config: WakeConfig,
        audio_config: AudioConfig,
        asr: &crate::asr::AsrEngine,
    ) -> Self {
        let mut available = false;
        let mut status_note = None;
        let mut resolved_models = None;
        let mut engine = None;

        let mut phrase_recognizer = None;
        let models = resolve_wake_models(&wake_config).and_then(|models| {
            if !wake_config.full_assistant && !asr.local_recognizer().is_installed() {
                return Err("The hands-free clock needs local recognition. Run orca-ctl download-models --asr and restart orcad.".into());
            }
            if models.wake_model_name == phrase::JARVIS {
                let local = asr.local_recognizer();
                if !local.is_installed() {
                    return Err("Hey Jarvis requires local phrase verification. Run orca-ctl download-models --asr and restart orcad. Push-to-talk is independent.".to_string());
                }
                phrase_recognizer = Some(local);
            }
            Ok(models)
        });
        match models {
            Err(hint) => {
                warn!("{hint}");
                status_note = Some(hint);
            }
            Ok(models) => match ensure_ort_initialized(&wake_config.ort_dylib_path) {
                Err(err) => {
                    let note = format!("Wake-word disabled: {err}. PTT still works.");
                    warn!("{note}");
                    status_note = Some(note);
                }
                Ok(_) => match (
                    SileroVadSession::load(&models.silero_vad),
                    OpenWakeWordPipeline::load(&models),
                ) {
                    (Ok(vad), Ok(oww)) => {
                        available = true;
                        if models.using_fallback {
                            let note = format!(
                                "Using configured fallback wake model {} until {} is installed",
                                models.wake_model_name, wake_config.wake_model
                            );
                            info!("{note}");
                            status_note = Some(note);
                        } else {
                            info!(model = %models.wake_model_name, "wake-word engine ready");
                        }
                        resolved_models = Some(models);
                        engine = Some(Arc::new(Mutex::new(LoadedWakeEngine::new(
                            vad,
                            oww,
                            wake_config.threshold,
                            wake_config.vad_threshold,
                        ))));
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        let note =
                            format!("Wake-word disabled (ONNX load error: {e}). PTT still works.");
                        warn!("{note}");
                        status_note = Some(note);
                    }
                },
            },
        }

        let initially_enabled = available && wake_config.enabled;

        Self {
            wake_config,
            audio_config,
            enabled: Arc::new(AtomicBool::new(initially_enabled)),
            available,
            paused: Arc::new(AtomicBool::new(false)),
            duplex_paused: Arc::default(),
            cancel_epoch: Arc::new(AtomicU64::new(0)),
            status_note,
            resolved_models,
            engine,
            phrase_recognizer,
            state_notify: Arc::new(Notify::new()),
        }
    }

    pub fn is_available(&self) -> bool {
        self.available
    }

    pub fn is_enabled(&self) -> bool {
        self.available && self.enabled.load(Ordering::SeqCst)
    }

    pub fn status_note(&self) -> Option<String> {
        self.status_note.clone()
    }

    /// Fixed for this listener's lifetime. Toggling capture or changing
    /// runtime mode can never widen the permissions of an existing recording.
    pub fn full_assistant(&self) -> bool {
        self.wake_config.full_assistant
    }

    pub fn verifies_phrase(&self) -> bool {
        self.is_available() && self.phrase_recognizer.is_some()
    }

    pub fn active_model_name(&self) -> Option<&str> {
        self.resolved_models
            .as_ref()
            .map(|m| m.wake_model_name.as_str())
    }

    /// Pause the detector for the lifetime of one turn or microphone.
    pub fn pause_detection(&self) -> DetectionPause {
        self.duplex_paused.acquire(&self.state_notify)
    }

    /// Temporarily pauses wake-word listening (e.g. while PTT capture or TTS playback is active).
    pub fn set_paused(&self, paused: bool) {
        let prev = self.paused.swap(paused, Ordering::SeqCst);
        if prev != paused {
            self.state_notify.notify_waiters();
        }
    }

    /// Independent pause flag used by Full-Duplex follow-up & speaking barge-in streams so
    /// duplex teardown can never accidentally unpause an active Push-to-Talk session.
    pub fn set_duplex_paused(&self, paused: bool) {
        let prev = self.duplex_paused.manual.swap(paused, Ordering::SeqCst);
        if prev != paused {
            self.state_notify.notify_waiters();
        }
    }

    /// Immediately cancels any in-flight post-wake command capture (e.g. when the user presses
    /// Escape while `"Listening..."`), bumping the monotonic cancel epoch and waking the capture
    /// loop so no `SegmentReady` or `BareWake` can be emitted for the aborted capture.
    pub fn cancel_active_capture(&self) -> u64 {
        let next = self
            .cancel_epoch
            .fetch_add(1, Ordering::SeqCst)
            .wrapping_add(1);
        self.state_notify.notify_waiters();
        next
    }

    /// Returns the current monotonic wake-capture cancel epoch so callers can also ignore any
    /// stale notifications that raced with an Escape cancellation.
    pub fn current_cancel_epoch(&self) -> u64 {
        self.cancel_epoch.load(Ordering::SeqCst)
    }

    /// Applies runtime `orca-ctl wake on|off|toggle` and returns the resulting enabled state.
    pub fn apply_action(&self, action: WakeAction) -> Result<bool, WakeError> {
        match action {
            WakeAction::Off => {
                if self.enabled.swap(false, Ordering::SeqCst) {
                    self.cancel_active_capture();
                }
                Ok(false)
            }
            WakeAction::On => {
                if !self.available {
                    return Err(WakeError::MissingModels(
                        self.status_note
                            .clone()
                            .unwrap_or_else(|| "wake-word models unavailable".into()),
                    ));
                }
                if !self.enabled.swap(true, Ordering::SeqCst) {
                    self.state_notify.notify_waiters();
                }
                Ok(true)
            }
            WakeAction::Toggle => {
                let current = self.enabled.load(Ordering::SeqCst);
                if current {
                    self.apply_action(WakeAction::Off)
                } else {
                    self.apply_action(WakeAction::On)
                }
            }
        }
    }

    /// Spawns the continuous background PipeWire -> Silero VAD -> openWakeWord listener task,
    /// emitting both immediate [`WakeNotification::Detected`] signals (for `<2ms` TTS barge-in)
    /// and completed [`WakeNotification::SegmentReady`] events.
    ///
    /// Returns `None` cleanly if wake-word models are not installed so `orcad` consumes zero
    /// audio/CPU resources until models are downloaded.
    pub fn spawn_listener_notifications(
        &self,
        notifications_tx: mpsc::Sender<WakeNotification>,
        shutdown: CancellationToken,
    ) -> Option<JoinHandle<()>> {
        let engine = self.engine.as_ref()?.clone();
        let phrase_recognizer = self.phrase_recognizer.clone();
        let wake_cfg = self.wake_config.clone();
        let audio_cfg = self.audio_config.clone();
        let enabled = Arc::clone(&self.enabled);
        let paused = Arc::clone(&self.paused);
        let duplex_paused = Arc::clone(&self.duplex_paused);
        let cancel_epoch = Arc::clone(&self.cancel_epoch);
        let notify = Arc::clone(&self.state_notify);

        Some(tokio::spawn(async move {
            run_wake_loop(WakeLoopParams {
                engine,
                phrase_recognizer,
                wake_cfg,
                audio_cfg,
                enabled,
                paused,
                duplex_paused,
                cancel_epoch,
                notify,
                notifications_tx,
                shutdown,
            })
            .await;
        }))
    }

    /// Convenience wrapper over [`Self::spawn_listener_notifications`] forwarding only completed
    /// [`WakeEvent`] segments (prefer [`Self::spawn_listener_notifications`] for instant barge-in).
    pub fn spawn_listener(
        &self,
        events_tx: mpsc::Sender<WakeEvent>,
        shutdown: CancellationToken,
    ) -> Option<JoinHandle<()>> {
        let (notif_tx, mut notif_rx) = mpsc::channel::<WakeNotification>(16);
        let inner_shutdown = shutdown.clone();
        let listener = self.spawn_listener_notifications(notif_tx, inner_shutdown)?;
        Some(tokio::spawn(async move {
            loop {
                let next = tokio::select! {
                    biased;
                    _ = shutdown.cancelled() => None,
                    n = notif_rx.recv() => n,
                };
                let Some(notif) = next else {
                    break;
                };
                if let WakeNotification::SegmentReady(ev) = notif {
                    let sent = tokio::select! {
                        biased;
                        _ = shutdown.cancelled() => false,
                        res = events_tx.send(ev) => res.is_ok(),
                    };
                    if !sent {
                        break;
                    }
                }
            }
            let _ = listener.await;
        }))
    }
}

async fn abort_active_wake_capture(
    active_capture: &mut Option<(WakeCommandCapture, u64)>,
    notifications_tx: &mpsc::Sender<WakeNotification>,
    shutdown: &CancellationToken,
) {
    if active_capture.take().is_some() {
        tokio::select! {
            biased;
            _ = shutdown.cancelled() => {}
            _ = notifications_tx.send(WakeNotification::CaptureAborted) => {}
        }
    }
}

#[inline]
fn is_capture_cancelled(cancel_epoch: &AtomicU64, capture_epoch: u64) -> bool {
    cancel_epoch.load(Ordering::SeqCst) != capture_epoch
}

async fn emit_capture_aborted(
    notifications_tx: &mpsc::Sender<WakeNotification>,
    shutdown: &CancellationToken,
) {
    tokio::select! {
        biased;
        _ = shutdown.cancelled() => {}
        _ = notifications_tx.send(WakeNotification::CaptureAborted) => {}
    }
}

async fn abort_cancelled_capture_if_needed(
    active_capture: &mut Option<(WakeCommandCapture, u64)>,
    cancel_epoch: &AtomicU64,
    pre_buffer: &mut AudioRingBuffer,
    on_finished: impl FnOnce(),
    notifications_tx: &mpsc::Sender<WakeNotification>,
    shutdown: &CancellationToken,
) -> bool {
    let cancelled = active_capture
        .as_ref()
        .is_some_and(|(_, epoch)| is_capture_cancelled(cancel_epoch, *epoch));
    if cancelled {
        active_capture.take();
        pre_buffer.clear();
        on_finished();
        emit_capture_aborted(notifications_tx, shutdown).await;
        return true;
    }
    false
}

struct CommandCaptureVadCtx<'a> {
    active_capture: &'a mut Option<(WakeCommandCapture, u64)>,
    frame: &'a [i16],
    vad_prob: f32,
    vad_threshold: f32,
    model_used: String,
    cancel_epoch: &'a AtomicU64,
    pre_buffer: &'a mut AudioRingBuffer,
    notifications_tx: &'a mpsc::Sender<WakeNotification>,
    shutdown: &'a CancellationToken,
}

/// Processes one Silero VAD frame during an active post-wake capture, enforcing immediate
/// `cancel_epoch` checks before processing and right before emitting
/// `BareWake` or `SegmentReady` so an Escape cancellation NEVER emits a stale segment or bare wake.
///
/// Returns `false` only if `notifications_tx` was closed or `shutdown` fired while sending.
async fn handle_command_capture_vad_frame(
    ctx: CommandCaptureVadCtx<'_>,
    on_finished: impl FnOnce(),
) -> bool {
    let CommandCaptureVadCtx {
        active_capture,
        frame,
        vad_prob,
        vad_threshold,
        model_used,
        cancel_epoch,
        pre_buffer,
        notifications_tx,
        shutdown,
    } = ctx;
    let Some((mut capture, capture_epoch)) = active_capture.take() else {
        return true;
    };
    if is_capture_cancelled(cancel_epoch, capture_epoch) {
        pre_buffer.clear();
        on_finished();
        emit_capture_aborted(notifications_tx, shutdown).await;
        return true;
    }

    let finished = capture.push_frame(frame, vad_prob, vad_threshold);
    if let Some(check) = &mut capture.phrase_check {
        if !check
            .can_continue(
                &capture.pre_buffer,
                &capture.post_wake_samples,
                finished,
                shutdown,
            )
            .await
        {
            debug!("Discarding unconfirmed wake locally");
            pre_buffer.clear();
            on_finished();
            emit_capture_aborted(notifications_tx, shutdown).await;
            return true;
        }
    }
    if !finished {
        if is_capture_cancelled(cancel_epoch, capture_epoch) {
            pre_buffer.clear();
            on_finished();
            emit_capture_aborted(notifications_tx, shutdown).await;
        } else {
            // Reserve capacity for lifecycle notifications. Never wait on
            // speech preparation or slow down the microphone loop.
            if notifications_tx.capacity() > 1 {
                if let Some(pause) = capture.preview_at_pause() {
                    let _ = notifications_tx.try_send(WakeNotification::Pause(pause));
                }
            }
            *active_capture = Some((capture, capture_epoch));
        }
        return true;
    }

    if is_capture_cancelled(cancel_epoch, capture_epoch) {
        pre_buffer.clear();
        on_finished();
        emit_capture_aborted(notifications_tx, shutdown).await;
        return true;
    }

    if capture.at_capture_limit() && !capture.reached_silence() {
        warn!("Wake capture hit the duration limit before speech ended; discarding command");
        pre_buffer.clear();
        on_finished();
        emit_capture_aborted(notifications_tx, shutdown).await;
        return true;
    }

    if !capture.has_post_wake_speech() {
        let (_, score) = capture.into_command_samples_and_score();
        if is_capture_cancelled(cancel_epoch, capture_epoch) {
            pre_buffer.clear();
            on_finished();
            emit_capture_aborted(notifications_tx, shutdown).await;
            return true;
        }
        info!(
            score,
            model = %model_used,
            "Bare wake word detected with no trailing command"
        );
        let sent = tokio::select! {
            biased;
            _ = shutdown.cancelled() => false,
            res = notifications_tx.send(WakeNotification::BareWake {
                wake_score: score,
                model_used,
            }) => res.is_ok(),
        };
        pre_buffer.clear();
        on_finished();
        return sent;
    }

    let (samples, score) = capture.into_command_samples_and_score();
    if is_capture_cancelled(cancel_epoch, capture_epoch) {
        pre_buffer.clear();
        on_finished();
        emit_capture_aborted(notifications_tx, shutdown).await;
        return true;
    }

    let audio_duration_ms = pcm_duration_ms(samples.len(), CAPTURE_SAMPLE_RATE_HZ);
    debug!(score, audio_duration_ms, "wake command segment captured");
    let event = WakeEvent {
        samples: samples.into(),
        wake_score: score,
        audio_duration_ms,
        model_used,
    };
    let sent = tokio::select! {
        biased;
        _ = shutdown.cancelled() => false,
        res = notifications_tx.send(WakeNotification::SegmentReady(event)) => res.is_ok(),
    };
    pre_buffer.clear();
    on_finished();
    sent
}

trait WakeEngineOps: Send + 'static {
    fn process_listening_frame(
        &mut self,
        frame_512: &[i16],
    ) -> Result<Option<(f32, String)>, WakeError>;
    fn infer_command_vad(&mut self, frame_512: &[i16]) -> Result<(f32, String), WakeError>;
    fn on_command_capture_finished(&mut self);
    fn reset_all(&mut self);
}

impl WakeEngineOps for LoadedWakeEngine {
    fn process_listening_frame(
        &mut self,
        frame_512: &[i16],
    ) -> Result<Option<(f32, String)>, WakeError> {
        LoadedWakeEngine::process_listening_frame(self, frame_512)
    }

    fn infer_command_vad(&mut self, frame_512: &[i16]) -> Result<(f32, String), WakeError> {
        LoadedWakeEngine::infer_command_vad(self, frame_512)
    }

    fn on_command_capture_finished(&mut self) {
        LoadedWakeEngine::on_command_capture_finished(self);
    }

    fn reset_all(&mut self) {
        LoadedWakeEngine::reset_all(self);
    }
}

/// Bounded channel depth between the async PipeWire capture loop and the dedicated
/// `orca-wake-infer` OS inference thread.
const WAKE_INFER_CHANNEL_CAP: usize = 8;

enum WakeInferRequest {
    ListeningFrame(Vec<i16>),
    CommandVadFrame(Vec<i16>),
    CommandCaptureFinished,
    ResetAll,
}

enum WakeStepOutcome {
    CommandVad {
        frame: Vec<i16>,
        vad_prob: f32,
        model_used: String,
    },
    Listening {
        triggered: Option<(f32, String)>,
    },
}

/// Dedicated OS thread (`orca-wake-infer`) owning wake-word / Silero VAD inference for the
/// duration of an active listening session, eliminating 31.25×/sec `tokio::task::spawn_blocking`
/// dispatch and cross-worker contention.
///
/// Dropping or calling [`Self::shutdown`] closes the bounded request channel and cleanly joins the
/// OS thread.
struct WakeInferWorker {
    req_tx: Option<mpsc::Sender<WakeInferRequest>>,
    resp_rx: Option<mpsc::Receiver<Result<WakeStepOutcome, WakeError>>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl WakeInferWorker {
    fn spawn<E: WakeEngineOps>(engine: Arc<Mutex<E>>) -> Result<Self, std::io::Error> {
        let (req_tx, mut req_rx) = mpsc::channel::<WakeInferRequest>(WAKE_INFER_CHANNEL_CAP);
        let (resp_tx, resp_rx) =
            mpsc::channel::<Result<WakeStepOutcome, WakeError>>(WAKE_INFER_CHANNEL_CAP);

        let thread = std::thread::Builder::new()
            .name("orca-wake-infer".into())
            .spawn(move || {
                let mut guard = match engine.lock() {
                    Ok(g) => g,
                    Err(poisoned) => {
                        warn!("wake engine mutex poisoned; recovering inner state");
                        poisoned.into_inner()
                    }
                };
                while let Some(req) = req_rx.blocking_recv() {
                    match req {
                        WakeInferRequest::ListeningFrame(frame) => {
                            let res = guard
                                .process_listening_frame(&frame)
                                .map(|triggered| WakeStepOutcome::Listening { triggered });
                            if resp_tx.blocking_send(res).is_err() {
                                break;
                            }
                        }
                        WakeInferRequest::CommandVadFrame(frame) => {
                            let res =
                                guard
                                    .infer_command_vad(&frame)
                                    .map(|(vad_prob, model_used)| WakeStepOutcome::CommandVad {
                                        frame,
                                        vad_prob,
                                        model_used,
                                    });
                            if resp_tx.blocking_send(res).is_err() {
                                break;
                            }
                        }
                        WakeInferRequest::CommandCaptureFinished => {
                            guard.on_command_capture_finished();
                        }
                        WakeInferRequest::ResetAll => {
                            guard.reset_all();
                        }
                    }
                }
                guard.reset_all();
            })?;

        Ok(Self {
            req_tx: Some(req_tx),
            resp_rx: Some(resp_rx),
            thread: Some(thread),
        })
    }

    async fn process_listening_frame(
        &mut self,
        frame: Vec<i16>,
        shutdown: &CancellationToken,
    ) -> Option<Result<WakeStepOutcome, WakeError>> {
        self.send_and_recv(WakeInferRequest::ListeningFrame(frame), shutdown)
            .await
    }

    async fn infer_command_vad(
        &mut self,
        frame: Vec<i16>,
        shutdown: &CancellationToken,
    ) -> Option<Result<WakeStepOutcome, WakeError>> {
        self.send_and_recv(WakeInferRequest::CommandVadFrame(frame), shutdown)
            .await
    }

    async fn send_and_recv(
        &mut self,
        req: WakeInferRequest,
        shutdown: &CancellationToken,
    ) -> Option<Result<WakeStepOutcome, WakeError>> {
        let tx = self.req_tx.as_ref()?;
        let sent = tokio::select! {
            biased;
            _ = shutdown.cancelled() => return None,
            res = tx.send(req) => res.is_ok(),
        };
        if !sent {
            return None;
        }
        let rx = self.resp_rx.as_mut()?;
        tokio::select! {
            biased;
            _ = shutdown.cancelled() => None,
            res = rx.recv() => res,
        }
    }

    fn on_command_capture_finished(&self) {
        if let Some(ref tx) = self.req_tx {
            let _ = tx.try_send(WakeInferRequest::CommandCaptureFinished);
        }
    }

    fn reset_all(&self) {
        if let Some(ref tx) = self.req_tx {
            let _ = tx.try_send(WakeInferRequest::ResetAll);
        }
    }

    /// Closes the request channel and joins the dedicated `orca-wake-infer` OS thread without
    /// blocking the Tokio async worker.
    async fn shutdown(mut self) {
        self.req_tx.take();
        self.resp_rx.take();
        if let Some(handle) = self.thread.take() {
            let _ = tokio::task::spawn_blocking(move || {
                let _ = handle.join();
            })
            .await;
        }
    }
}

impl Drop for WakeInferWorker {
    fn drop(&mut self) {
        self.req_tx.take();
        self.resp_rx.take();
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

struct WakeLoopParams {
    phrase_recognizer: Option<Arc<crate::asr::OnnxAsrEngine>>,
    engine: Arc<Mutex<LoadedWakeEngine>>,
    wake_cfg: WakeConfig,
    audio_cfg: AudioConfig,
    enabled: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    duplex_paused: Arc<DetectionPauses>,
    cancel_epoch: Arc<AtomicU64>,
    notify: Arc<Notify>,
    notifications_tx: mpsc::Sender<WakeNotification>,
    shutdown: CancellationToken,
}

async fn run_wake_loop(params: WakeLoopParams) {
    let WakeLoopParams {
        engine,
        phrase_recognizer,
        wake_cfg,
        audio_cfg,
        enabled,
        paused,
        duplex_paused,
        cancel_epoch,
        notify,
        notifications_tx,
        shutdown,
    } = params;
    // Extra lookback is exclusive to the local phrase check. Keep command
    // context at the configured size, including for cloud audio.
    let lookback_ms = if phrase_recognizer.is_some() {
        wake_cfg.pre_buffer_ms.max(phrase::LOOKBACK_MS)
    } else {
        wake_cfg.pre_buffer_ms
    };
    let mut pre_buffer = AudioRingBuffer::for_duration_ms(lookback_ms, CAPTURE_SAMPLE_RATE_HZ);
    let mut active_capture: Option<(WakeCommandCapture, u64)> = None;

    loop {
        if shutdown.is_cancelled() {
            abort_active_wake_capture(&mut active_capture, &notifications_tx, &shutdown).await;
            break;
        }

        // Sleep with zero CPU (no pw-record, no pactl subscribe, no inference thread) when
        // wake-word is toggled off or paused.
        let wake_wait = notify.notified();
        tokio::pin!(wake_wait);
        wake_wait.as_mut().enable();
        if !enabled.load(Ordering::SeqCst)
            || paused.load(Ordering::SeqCst)
            || duplex_paused.active()
        {
            abort_active_wake_capture(&mut active_capture, &notifications_tx, &shutdown).await;
            pre_buffer.clear();
            if let Ok(mut guard) = engine.lock() {
                guard.reset_all();
            }
            tokio::select! {
                biased;
                _ = shutdown.cancelled() => break,
                _ = &mut wake_wait => continue,
            }
        }

        let mut infer_worker = match WakeInferWorker::spawn(Arc::clone(&engine)) {
            Ok(w) => w,
            Err(err) => {
                warn!(error = %err, "failed to spawn wake inference thread; retrying in 2s");
                tokio::select! {
                    biased;
                    _ = shutdown.cancelled() => break,
                    _ = tokio::time::sleep(Duration::from_secs(2)) => continue,
                }
            }
        };

        let mut stream = match CaptureStream::spawn(
            CAPTURE_SAMPLE_RATE_HZ,
            audio_cfg.capture_target.as_deref(),
            VAD_FRAME_SAMPLES,
        ) {
            Ok(s) => s,
            Err(err) => {
                infer_worker.shutdown().await;
                warn!(error = %err, "failed to start pw-record for wake listener; retrying in 2s");
                tokio::select! {
                    biased;
                    _ = shutdown.cancelled() => break,
                    _ = tokio::time::sleep(Duration::from_secs(2)) => continue,
                }
            }
        };

        // Ensure fresh rolling buffers whenever a new capture stream starts or resumes.
        pre_buffer.clear();
        infer_worker.reset_all();

        // Start event-driven `pactl subscribe` BEFORE seeding initial mute state so toggles
        // racing with startup are never missed (0 `wpctl` spawns/hour while idle!).
        let mut mute_watcher = MicMuteWatcher::spawn();
        let mut mic_muted = tokio::select! {
            biased;
            _ = shutdown.cancelled() => {
                mute_watcher.stop().await;
                stream.stop().await;
                infer_worker.shutdown().await;
                break;
            }
            muted = is_mic_muted() => muted,
        };
        let mut exit_loop = false;

        // Inner capture loop while enabled and unpaused.
        loop {
            let state_change = notify.notified();
            tokio::pin!(state_change);
            state_change.as_mut().enable();

            if shutdown.is_cancelled()
                || !enabled.load(Ordering::SeqCst)
                || paused.load(Ordering::SeqCst)
                || duplex_paused.active()
            {
                break;
            }

            if abort_cancelled_capture_if_needed(
                &mut active_capture,
                &cancel_epoch,
                &mut pre_buffer,
                || infer_worker.on_command_capture_finished(),
                &notifications_tx,
                &shutdown,
            )
            .await
            {
                continue;
            }

            let frame = tokio::select! {
                biased;
                _ = shutdown.cancelled() => break,
                _ = &mut state_change => {
                    if !enabled.load(Ordering::SeqCst)
                        || paused.load(Ordering::SeqCst)
                        || duplex_paused.active()
                    {
                        break;
                    }
                    let _ = abort_cancelled_capture_if_needed(
                        &mut active_capture,
                        &cancel_epoch,
                        &mut pre_buffer,
                        || infer_worker.on_command_capture_finished(),
                        &notifications_tx,
                        &shutdown,
                    )
                    .await;
                    continue;
                }
                () = mute_watcher.wait_for_refresh() => {
                    let now_muted = tokio::select! {
                        biased;
                        _ = shutdown.cancelled() => break,
                        muted = is_mic_muted() => muted,
                    };
                    if now_muted && !mic_muted {
                        abort_active_wake_capture(
                            &mut active_capture,
                            &notifications_tx,
                            &shutdown,
                        )
                        .await;
                        pre_buffer.clear();
                        infer_worker.reset_all();
                    }
                    mic_muted = now_muted;
                    continue;
                }
                res = tokio::time::timeout(Duration::from_secs(2), stream.next_frame(&shutdown)) => match res {
                    Ok(Ok(Some(f))) => f,
                    Ok(Ok(None)) => break,
                    Err(_) => {
                        warn!("wake recorder stalled, discarding incomplete audio");
                        break;
                    }
                    Ok(Err(err)) => {
                        warn!(error = %err, "wake pw-record stream interrupted");
                        break;
                    }
                }
            };

            if mic_muted {
                abort_active_wake_capture(&mut active_capture, &notifications_tx, &shutdown).await;
                pre_buffer.clear();
                continue;
            }

            if abort_cancelled_capture_if_needed(
                &mut active_capture,
                &cancel_epoch,
                &mut pre_buffer,
                || infer_worker.on_command_capture_finished(),
                &notifications_tx,
                &shutdown,
            )
            .await
            {
                continue;
            }

            // Always keep rolling pre-buffer warm so one-breath commands preserve full audio.
            pre_buffer.push_slice(&frame);

            let in_command = active_capture.is_some();
            let infer_res = if in_command {
                infer_worker.infer_command_vad(frame, &shutdown).await
            } else {
                infer_worker.process_listening_frame(frame, &shutdown).await
            };

            let outcome = match infer_res {
                Some(Ok(outcome)) => outcome,
                Some(Err(err)) => {
                    warn!(error = %err, "wake ONNX inference error");
                    continue;
                }
                None => break,
            };

            match outcome {
                WakeStepOutcome::CommandVad {
                    frame,
                    vad_prob,
                    model_used,
                } => {
                    let keep_going = handle_command_capture_vad_frame(
                        CommandCaptureVadCtx {
                            active_capture: &mut active_capture,
                            frame: &frame,
                            vad_prob,
                            vad_threshold: wake_cfg.vad_threshold,
                            model_used,
                            cancel_epoch: &cancel_epoch,
                            pre_buffer: &mut pre_buffer,
                            notifications_tx: &notifications_tx,
                            shutdown: &shutdown,
                        },
                        || infer_worker.on_command_capture_finished(),
                    )
                    .await;
                    if !keep_going {
                        exit_loop = true;
                        break;
                    }
                }
                WakeStepOutcome::Listening {
                    triggered: Some((score, model_used)),
                } => {
                    info!(score, model = %model_used, "wake word detected");
                    // Snapshot cancel epoch BEFORE emitting `Detected` so an immediate Escape
                    // pressed right after `Detected` aborts this capture cleanly.
                    let capture_epoch = cancel_epoch.load(Ordering::SeqCst);
                    // Emit immediate barge-in notification BEFORE capturing trailing speech
                    // so `orcad` cancels active TTS (<2ms) and shows "Listening...".
                    // Note: `process_silence_gated_listening_frame` already reset VAD + OWW and
                    // armed cooldown.
                    let detected = WakeNotification::Detected {
                        capture_epoch,
                        wake_score: f64::from(score),
                        model_used,
                    };
                    match notifications_tx.try_send(detected) {
                        Ok(()) => {}
                        Err(mpsc::error::TrySendError::Closed(_)) => {
                            exit_loop = true;
                            break;
                        }
                        Err(mpsc::error::TrySendError::Full(_)) => {
                            // Never attach a new segment to an older detection.
                            pre_buffer.clear();
                            infer_worker.on_command_capture_finished();
                            continue;
                        }
                    }
                    let mut capture = WakeCommandCapture::start(
                        pre_buffer.snapshot(),
                        f64::from(score),
                        &wake_cfg,
                    );
                    if let Some(recognizer) = &phrase_recognizer {
                        capture.command_lookback = (wake_cfg.pre_buffer_ms as usize)
                            .saturating_mul(CAPTURE_SAMPLE_RATE_HZ as usize / 1000);
                        capture.phrase_check = Some(phrase::PhraseCheck::new(
                            Arc::clone(recognizer),
                            Arc::clone(&notify),
                        ));
                    }
                    active_capture = Some((capture, capture_epoch));
                }
                WakeStepOutcome::Listening { triggered: None } => {}
            }
        }

        abort_active_wake_capture(&mut active_capture, &notifications_tx, &shutdown).await;
        mute_watcher.stop().await;
        stream.stop().await;
        infer_worker.shutdown().await;
        if exit_loop || shutdown.is_cancelled() {
            return;
        }
        // A recorder that immediately exits must not cause a tight respawn loop.
        if enabled.load(Ordering::SeqCst)
            && !paused.load(Ordering::SeqCst)
            && !duplex_paused.active()
        {
            tokio::select! {
                _ = shutdown.cancelled() => return,
                _ = notify.notified() => (),
                _ = tokio::time::sleep(Duration::from_millis(500)) => (),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silero_frame_buffer_prepends_64_context_samples() {
        let mut fb = SileroFrameBuffer::new();
        let frame1 = vec![16384i16; VAD_FRAME_SAMPLES]; // 0.5
        let out1 = fb.push_i16_frame(&frame1);
        assert_eq!(out1.len(), SILERO_V5_INPUT_SAMPLES);
        // First 64 samples are zero context.
        assert!(out1[..SILERO_CONTEXT_SAMPLES].iter().all(|&v| v == 0.0));
        assert!((out1[SILERO_CONTEXT_SAMPLES] - 0.5).abs() < 1e-4);

        // Second frame receives the 0.5 tail as its 64-sample context.
        let frame2 = vec![0i16; VAD_FRAME_SAMPLES];
        let out2 = fb.push_i16_frame(&frame2);
        assert_eq!(out2.len(), SILERO_V5_INPUT_SAMPLES);
        assert!(out2[..SILERO_CONTEXT_SAMPLES]
            .iter()
            .all(|&v| (v - 0.5).abs() < 1e-4));
        assert!(out2[SILERO_CONTEXT_SAMPLES..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn oww_feature_buffers_scale_raw_int16_and_apply_mel_transform() {
        assert!((scale_oww_mel(0.0) - 2.0).abs() < 1e-6);
        assert!((scale_oww_mel(-20.0) - 0.0).abs() < 1e-6);
        assert!((scale_oww_mel(10.0) - 3.0).abs() < 1e-6);
        assert!((scale_oww_mel(-15.0) - 0.5).abs() < 1e-6);

        let mut bufs = OwwFeatureBuffers::new();
        assert_eq!(bufs.mel_len(), OWW_MEL_WINDOW_FRAMES);
        assert_eq!(bufs.embedding_len(), OWW_EMBEDDING_WINDOW);

        // 512 + 512 = 1024 (< 1280) -> 0 chunks; +512 = 1536 -> 1 chunk (256 leftover).
        let sample_val: i16 = -12_345;
        assert!(bufs
            .push_audio_and_drain_chunks(&vec![sample_val; 512])
            .is_empty());
        assert!(bufs
            .push_audio_and_drain_chunks(&vec![sample_val; 512])
            .is_empty());
        let chunks = bufs.push_audio_and_drain_chunks(&vec![sample_val; 512]);
        assert_eq!(chunks.len(), 1);
        // Must include 480-sample STFT overlap + 1280 new samples = 1760 raw int16-scale f32s.
        assert_eq!(chunks[0].len(), OWW_MEL_CHUNK_INPUT_SAMPLES);
        assert!(chunks[0][..OWW_MEL_OVERLAP_SAMPLES]
            .iter()
            .all(|&v| v == 0.0));
        // Raw int16 cast to f32 (NOT normalized / 32768.0).
        assert_eq!(chunks[0][OWW_MEL_OVERLAP_SAMPLES], -12_345.0);
        assert_eq!(*chunks[0].last().unwrap(), -12_345.0);

        // Second chunk receives the tail of the first chunk as its 480-sample overlap context,
        // followed by the 256 leftover `-12345` samples from the third 512-sample push, then `25000`.
        let chunks2 = bufs.push_audio_and_drain_chunks(&vec![25_000i16; OWW_FRAME_SAMPLES]);
        assert_eq!(chunks2.len(), 1);
        assert_eq!(chunks2[0][0], -12_345.0);
        assert_eq!(chunks2[0][OWW_MEL_OVERLAP_SAMPLES - 1], -12_345.0);
        assert_eq!(chunks2[0][OWW_MEL_OVERLAP_SAMPLES], -12_345.0);
        assert_eq!(chunks2[0][OWW_MEL_OVERLAP_SAMPLES + 255], -12_345.0);
        assert_eq!(chunks2[0][OWW_MEL_OVERLAP_SAMPLES + 256], 25_000.0);
        assert_eq!(*chunks2[0].last().unwrap(), 25_000.0);
    }

    #[test]
    fn oww_preseeded_buffers_evaluate_immediately_on_short_1s_utterance_after_reset() {
        let mut bufs = OwwFeatureBuffers::new();
        bufs.reset();

        assert_eq!(bufs.mel_len(), OWW_MEL_WINDOW_FRAMES);
        assert_eq!(bufs.embedding_len(), OWW_EMBEDDING_WINDOW);

        // Simulate a short 1-second ("Hey Orca" / "Hey Jarvis") utterance: 16,000 samples = 12 full 80ms chunks.
        let one_sec_utterance = vec![4000i16; CAPTURE_SAMPLE_RATE_HZ as usize];
        let chunks = bufs.push_audio_and_drain_chunks(&one_sec_utterance);
        assert_eq!(chunks.len(), 12);

        let mut wake_evaluations = 0usize;
        for (step, _chunk) in chunks.iter().enumerate() {
            // Each 1760-sample chunk yields 8 mel frames (step = 8).
            let raw_mel = vec![10.0f32; OWW_MEL_STEP_FRAMES * OWW_MEL_BINS];
            let emb_windows = bufs.push_mel_raw_and_drain_windows(&raw_mel);
            // Because mel_frames is pre-seeded with 76 baseline frames, step 0 immediately emits a window!
            assert_eq!(
                emb_windows.len(),
                1,
                "step {step} should emit an embedding window immediately without 2s blind delay"
            );
            assert_eq!(emb_windows[0].len(), OWW_MEL_WINDOW_FRAMES * OWW_MEL_BINS);
            // Leading baseline frames are 1.0 (before being shifted out), trailing new frames are (10/10)+2 = 3.0.
            let last_val = *emb_windows[0].last().unwrap();
            assert!((last_val - 3.0).abs() < 1e-6);

            let emb = vec![(step + 1) as f32; OWW_EMBEDDING_DIM];
            let wake_win = bufs.push_embedding(&emb).expect(
                "pre-seeded embedding buffer must yield [1, 16, 96] on the very first step",
            );
            assert_eq!(wake_win.len(), OWW_EMBEDDING_WINDOW * OWW_EMBEDDING_DIM);
            assert_eq!(*wake_win.last().unwrap(), (step + 1) as f32);
            wake_evaluations += 1;
        }

        // Every 80ms step of a 1-second utterance right after reset evaluates the wake classifier.
        assert_eq!(wake_evaluations, 12);
    }

    #[test]
    fn ort_dylib_discovery_prefers_env_config_system_user_before_superwhisper() {
        let candidates = resolve_ort_candidates_with_env(
            Path::new("/custom/configured/libonnxruntime.so"),
            Some("/env/override/libonnxruntime.so"),
            None,
            Some("/home/alice"),
        );
        assert_eq!(
            candidates,
            vec![
                PathBuf::from("/env/override/libonnxruntime.so"),
                PathBuf::from("/custom/configured/libonnxruntime.so"),
                PathBuf::from("/usr/lib/libonnxruntime.so"),
                PathBuf::from("/home/alice/.local/share/orca/lib/libonnxruntime.so"),
                PathBuf::from("/opt/superwhisper/lib/libonnxruntime.so"),
            ]
        );

        // When configured_path and ORT_DYLIB_PATH are empty, system ORT and user ORT are checked
        // strictly BEFORE `/opt/superwhisper/lib/libonnxruntime.so`.
        let auto = resolve_ort_candidates_with_env(
            Path::new(""),
            None,
            Some("/xdg/data"),
            Some("/home/alice"),
        );
        assert_eq!(
            auto,
            vec![
                PathBuf::from("/usr/lib/libonnxruntime.so"),
                PathBuf::from("/xdg/data/orca/lib/libonnxruntime.so"),
                PathBuf::from("/opt/superwhisper/lib/libonnxruntime.so"),
            ]
        );
    }

    #[test]
    fn closing_an_old_capture_cannot_resume_a_busy_listener() {
        let pauses = Arc::new(DetectionPauses::default());
        let changes = Arc::new(Notify::new());
        let closing = pauses.acquire(&changes);
        let next = pauses.acquire(&changes);
        assert!(pauses.active());
        drop(closing);
        assert!(pauses.active());
        pauses.manual.store(true, Ordering::SeqCst);
        drop(next);
        assert!(pauses.active());
        pauses.manual.store(false, Ordering::SeqCst);
        assert!(!pauses.active());
    }

    #[test]
    fn resolve_wake_models_no_silent_fallback_unless_configured() {
        let tmp =
            std::env::temp_dir().join(format!("orca-wake-fallback-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        for f in [
            "silero_vad.onnx",
            "melspectrogram.onnx",
            "embedding_model.onnx",
            "hey_jarvis_v0.1.onnx",
        ] {
            std::fs::write(tmp.join(f), b"stub").unwrap();
        }

        // Default `fallback_wake_model: None` MUST NOT silently load `hey_jarvis_v0.1.onnx`.
        let cfg_no_fb = WakeConfig {
            models_dir: tmp.clone(),
            fallback_wake_model: None,
            ..WakeConfig::default()
        };
        let err = resolve_wake_models(&cfg_no_fb).unwrap_err();
        assert!(err.contains("hey_orca.onnx"));
        assert!(err.contains("orca-ctl download-models --wake"));
        assert!(!err.contains("curl "));

        // Explicit opt-in `fallback_wake_model: Some("hey_jarvis_v0.1.onnx")` succeeds cleanly.
        let cfg_with_fb = WakeConfig {
            models_dir: tmp.clone(),
            fallback_wake_model: Some("hey_jarvis_v0.1.onnx".to_string()),
            ..WakeConfig::default()
        };
        let resolved = resolve_wake_models(&cfg_with_fb).unwrap();
        assert!(resolved.using_fallback);
        assert_eq!(resolved.wake_model_name, "hey_jarvis_v0.1.onnx");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn only_verified_near_trigger_speech_keeps_the_requested_command_lookback() {
        for gap in [0, 1, 2, 3, 4, 12] {
            for keep in [0, 1_600, 16_000] {
                let mut pre = vec![71; 21_600 - keep];
                pre.extend(vec![42; keep]);
                let mut cap = WakeCommandCapture::start(pre, 0.9, &WakeConfig::default());
                cap.command_lookback = keep;
                for _ in 0..WAKE_TAIL_GRACE_FRAMES + gap {
                    cap.push_frame(&[1; VAD_FRAME_SAMPLES], 0.03, 0.5);
                }
                assert!(cap.trim_command(true).is_empty());
                for _ in 0..MIN_POST_WAKE_SPEECH_FRAMES {
                    cap.push_frame(&[3; VAD_FRAME_SAMPLES], 0.99, 0.5);
                }
                assert!(!cap.is_continuous_from_trigger());
                let normal = cap.command_samples();
                assert_eq!(
                    normal.len(),
                    PRE_SPEECH_PAD_SAMPLES + MIN_POST_WAKE_SPEECH_FRAMES * VAD_FRAME_SAMPLES
                );
                let command = cap.trim_command(true);
                if gap < 4 && keep > 0 {
                    assert_eq!(command[..keep], vec![42; keep]);
                    assert_eq!(command[keep..], cap.post_wake_samples);
                } else {
                    assert_eq!(command, normal);
                }
                assert!(!command.contains(&71));
            }
        }
    }

    #[test]
    fn local_lookback_for_verification_never_extends_the_command_buffer() {
        for keep in [0, 1600, 16000] {
            let mut pre = vec![71; 21600 - keep];
            pre.extend(vec![42; keep]);
            let mut cap = WakeCommandCapture::start(pre, 0.9, &WakeConfig::default());
            cap.command_lookback = keep;
            for _ in 0..12 {
                cap.push_frame(&[3; VAD_FRAME_SAMPLES], 0.99, 0.5);
            }
            assert!(cap.is_continuous_from_trigger());
            let (command, _) = cap.into_command_samples_and_score();
            assert_eq!(command.len(), keep + 12 * VAD_FRAME_SAMPLES);
            assert!(!command.contains(&71));
            assert!(command[..keep].iter().all(|&s| s == 42));
        }
    }

    #[test]
    fn wake_capture_at_limit_does_not_have_a_silence_endpoint() {
        let cfg = WakeConfig {
            max_command_ms: 500,
            ..WakeConfig::default()
        };
        let mut cap = WakeCommandCapture::start(vec![1; 16_000], 0.9, &cfg);
        let endpoint = (1..200).find(|_| cap.push_frame(&[3; VAD_FRAME_SAMPLES], 0.99, 0.5));
        assert!(endpoint.is_some());
        assert!(cap.at_capture_limit());
        assert!(cap.has_post_wake_speech());
        assert!(!cap.reached_silence());
    }

    #[test]
    fn wake_command_capture_bare_wake_drops_prebuffer_and_reports_no_speech() {
        let cfg = WakeConfig {
            trailing_silence_ms: 550,
            max_command_ms: 5000,
            vad_threshold: 0.5,
            ..WakeConfig::default()
        };
        // Full 1,000 ms "Hey Orca" rolling pre-buffer followed by pure silence.
        let pre = vec![42i16; 16_000];
        let mut cap = WakeCommandCapture::start(pre, 0.91, &cfg);

        // Must wait silently for the full 5-second window (5,000 ms / 32 ms = 156 frames)
        // before declaring a bare wake.
        let mut ended_at = None;
        for i in 1..=200 {
            if cap.push_frame(&[0i16; VAD_FRAME_SAMPLES], 0.05, 0.5) {
                ended_at = Some(i);
                break;
            }
        }
        assert_eq!(ended_at, Some(156));
        assert!(
            !cap.has_post_wake_speech(),
            "silence after wake must be classified as bare wake, not command speech"
        );
        let (samples, score) = cap.into_command_samples_and_score();
        assert!(
            samples.is_empty(),
            "bare wake must NEVER forward the 1,000 ms pre-buffer to ASR"
        );
        assert!((score - 0.91).abs() < 1e-6);
    }

    #[test]
    fn wake_command_capture_ignores_wake_tail_vowel_energy_in_grace_window() {
        let cfg = WakeConfig {
            trailing_silence_ms: 550,
            max_command_ms: 5000,
            vad_threshold: 0.5,
            ..WakeConfig::default()
        };

        // Test 1..=5 voiced frames immediately after trigger (final vowel "a" of "Orca" decaying
        // within 128 ms grace window or with < 2 post-grace frames) followed by silence:
        // every case MUST wait ~5s and stay a bare wake!
        for tail_frames in [
            1usize,
            3,
            CONTINUOUS_GRACE_FRAMES,
            CONTINUOUS_GRACE_FRAMES + 1,
        ] {
            let pre = vec![42i16; 16_000];
            let mut cap = WakeCommandCapture::start(pre, 0.88, &cfg);

            for _ in 0..tail_frames {
                assert!(
                    !cap.push_frame(&[500i16; VAD_FRAME_SAMPLES], 0.92, 0.5),
                    "grace-window vowel tail must not endpoint early"
                );
            }

            let mut ended_at = None;
            for i in (tail_frames + 1)..=200 {
                if cap.push_frame(&[0i16; VAD_FRAME_SAMPLES], 0.04, 0.5) {
                    ended_at = Some(i);
                    break;
                }
            }
            assert_eq!(ended_at, Some(156), "tail_frames={tail_frames}");
            assert!(
                !cap.has_post_wake_speech(),
                "tail_frames={tail_frames} inside grace window must NOT false-trigger ASR"
            );
            let (samples, score) = cap.into_samples_and_score();
            assert!(samples.is_empty(), "tail_frames={tail_frames}");
            assert!((score - 0.88).abs() < 1e-6);
        }

        // 2 brief transient frames after the grace window (< MIN_POST_WAKE_SPEECH_FRAMES = 3)
        // followed by silence also stays a bare wake after the 5-second window.
        let mut cap = WakeCommandCapture::start(vec![42i16; 16_000], 0.85, &cfg);
        for _ in 0..WAKE_TAIL_GRACE_FRAMES {
            assert!(!cap.push_frame(&[0i16; VAD_FRAME_SAMPLES], 0.05, 0.5));
        }
        assert!(!cap.push_frame(&[300i16; VAD_FRAME_SAMPLES], 0.80, 0.5));
        assert!(!cap.push_frame(&[300i16; VAD_FRAME_SAMPLES], 0.80, 0.5));
        let mut ended_at = None;
        for i in (WAKE_TAIL_GRACE_FRAMES + 3)..=200 {
            if cap.push_frame(&[0i16; VAD_FRAME_SAMPLES], 0.05, 0.5) {
                ended_at = Some(i);
                break;
            }
        }
        assert_eq!(ended_at, Some(156));
        assert!(!cap.has_post_wake_speech());
        assert!(cap.into_command_samples_and_score().0.is_empty());
    }

    #[test]
    fn wake_command_capture_trims_post_wake_speech_and_excludes_1s_prebuffer() {
        let cfg = WakeConfig {
            trailing_silence_ms: 550,
            max_command_ms: 5000,
            vad_threshold: 0.5,
            ..WakeConfig::default()
        };

        // Case 1: Silence during grace window, then 5 genuine post-wake speech frames + trailing silence.
        let pre = vec![42i16; 16_000];
        let mut cap = WakeCommandCapture::start(pre, 0.87, &cfg);
        for _ in 0..WAKE_TAIL_GRACE_FRAMES {
            assert!(!cap.push_frame(&[10i16; VAD_FRAME_SAMPLES], 0.05, 0.5));
        }
        for _ in 0..5 {
            assert!(!cap.push_frame(&[200i16; VAD_FRAME_SAMPLES], 0.9, 0.5));
        }
        // 550 ms ceiling (18 frames) + 2-frame VAD hangover = 20 trailing silence frames.
        let mut ended_at = None;
        for i in 1..=25 {
            if cap.push_frame(&[0i16; VAD_FRAME_SAMPLES], 0.05, 0.5) {
                ended_at = Some(i);
                break;
            }
        }
        assert_eq!(ended_at, Some(20));
        assert!(cap.has_post_wake_speech());
        let (samples, score) = cap.into_command_samples_and_score();
        // Trimmed audio starts at frame 1 (6 grace pad + 5 speech + 20 trailing silence = 31 frames),
        // completely excluding the 16,000-sample (1,000 ms) "Hey Orca" pre-buffer!
        assert_eq!(samples.len(), (6 + 5 + 20) * VAD_FRAME_SAMPLES);
        assert!(samples.len() < 16_000);
        assert_eq!(samples[0], 10);
        assert!(!samples.contains(&42));
        assert!((score - 0.87).abs() < 1e-6);

        // Case 2: Continuous one-breath speech right across trigger prepends the FULL rolling
        // pre_buffer (~1,000 ms) + post_wake_samples so short commands ("Hey Orca, mute" /
        // "Hey Orca, open Firefox") NEVER lose their first word (`strip_wake_prefix` strips
        // "Hey Orca" cleanly downstream).
        let mut cap_fast = WakeCommandCapture::start(vec![42i16; 16_000], 0.93, &cfg);
        for _ in 0..WAKE_TAIL_GRACE_FRAMES {
            assert!(!cap_fast.push_frame(&[150i16; VAD_FRAME_SAMPLES], 0.92, 0.5));
        }
        for _ in 0..5 {
            assert!(!cap_fast.push_frame(&[250i16; VAD_FRAME_SAMPLES], 0.92, 0.5));
        }
        let mut ended_fast = None;
        for i in 1..=25 {
            if cap_fast.push_frame(&[0i16; VAD_FRAME_SAMPLES], 0.05, 0.5) {
                ended_fast = Some(i);
                break;
            }
        }
        assert_eq!(ended_fast, Some(20));
        assert!(cap_fast.has_post_wake_speech());
        assert!(cap_fast.is_continuous_from_trigger());
        let (fast_samples, _) = cap_fast.into_command_samples_and_score();
        assert_eq!(
            fast_samples.len(),
            16_000 + (6 + 5 + 20) * VAD_FRAME_SAMPLES
        );
        assert_eq!(
            fast_samples.iter().take_while(|&&s| s == 42).count(),
            16_000
        );
        assert_eq!(fast_samples[16_000], 150);
    }

    #[test]
    fn wake_command_capture_allows_700ms_natural_pause_before_command() {
        let cfg = WakeConfig {
            trailing_silence_ms: 550,
            max_command_ms: 5000,
            vad_threshold: 0.5,
            ..WakeConfig::default()
        };
        let pre = vec![42i16; 16_000];
        let mut cap = WakeCommandCapture::start(pre, 0.89, &cfg);

        // 2 frames of trailing "Orca" vowel (64 ms) + 20 frames of natural breath pause (640 ms)
        // = 704 ms total pause before the user starts speaking their command.
        for _ in 0..2 {
            assert!(!cap.push_frame(&[77i16; VAD_FRAME_SAMPLES], 0.88, 0.5));
        }
        for _ in 0..20 {
            assert!(
                !cap.push_frame(&[5i16; VAD_FRAME_SAMPLES], 0.04, 0.5),
                "700 ms natural pause after 'Hey Orca' must NOT endpoint prematurely"
            );
        }

        // User speaks command for 5 frames (160 ms), then pauses for trailing silence.
        for _ in 0..5 {
            assert!(!cap.push_frame(&[300i16; VAD_FRAME_SAMPLES], 0.94, 0.5));
        }
        let mut ended_at = None;
        for i in 1..=25 {
            if cap.push_frame(&[0i16; VAD_FRAME_SAMPLES], 0.04, 0.5) {
                ended_at = Some(i);
                break;
            }
        }
        assert_eq!(ended_at, Some(20));
        assert!(cap.has_post_wake_speech());

        let (samples, score) = cap.into_command_samples_and_score();
        // Trimmed to 192 ms (6 frames) pre-speech pad + 5 speech + 20 silence = 31 frames.
        // Both the 1,000 ms pre-buffer (42) AND the trailing "Orca" vowel frames (77) are stripped!
        assert_eq!(samples.len(), (6 + 5 + 20) * VAD_FRAME_SAMPLES);
        assert!(!samples.contains(&42));
        assert!(!samples.contains(&77));
        assert_eq!(samples[0], 5);
        assert_eq!(samples[PRE_SPEECH_PAD_SAMPLES], 300);
        assert!((score - 0.89).abs() < 1e-6);
    }

    #[test]
    fn wake_command_capture_captures_mid_window_3500ms_and_4500ms_full_command() {
        // Case 1: User pauses 3.5 seconds (110 × 32 ms = 3,520 ms) after "Hey Orca", then speaks.
        let cfg = WakeConfig {
            trailing_silence_ms: 550,
            max_command_ms: 5000,
            vad_threshold: 0.5,
            ..WakeConfig::default()
        };
        let mut cap = WakeCommandCapture::start(vec![42i16; 16_000], 0.90, &cfg);
        for _ in 0..3 {
            assert!(!cap.push_frame(&[77i16; VAD_FRAME_SAMPLES], 0.88, 0.5));
        }
        for _ in 0..107 {
            assert!(
                !cap.push_frame(&[5i16; VAD_FRAME_SAMPLES], 0.04, 0.5),
                "3.5s silent wait after wake must not endpoint early"
            );
        }
        // User speaks 5 voiced frames, then pauses 550 ms (18 ceiling + 2 hangover = 20 frames).
        for _ in 0..5 {
            assert!(!cap.push_frame(&[320i16; VAD_FRAME_SAMPLES], 0.94, 0.5));
        }
        let mut ended_at = None;
        for i in 1..=25 {
            if cap.push_frame(&[0i16; VAD_FRAME_SAMPLES], 0.04, 0.5) {
                ended_at = Some(i);
                break;
            }
        }
        assert_eq!(ended_at, Some(20));
        assert!(cap.has_post_wake_speech());
        let (samples, score) = cap.into_command_samples_and_score();
        // Trimmed to ONLY 192 ms pre-speech pad + 5 speech + 20 trailing silence = 31 frames;
        // the entire 3.5s dead air, wake tail (77), and 1s pre-buffer (42) are stripped!
        assert_eq!(samples.len(), (6 + 5 + 20) * VAD_FRAME_SAMPLES);
        assert!(!samples.contains(&42));
        assert!(!samples.contains(&77));
        assert_eq!(samples[0], 5);
        assert_eq!(samples[PRE_SPEECH_PAD_SAMPLES], 320);
        assert!((score - 0.90).abs() < 1e-6);

        // Case 2: User pauses 4.5 seconds (141 × 32 ms = 4,512 ms) and then speaks a full
        // `max_command_ms` (2,000 ms = 62 frames) command: `max_samples` MUST budget
        // `MIN_POST_WAKE_LISTEN_MS + max_command_ms` so the command is NEVER cut off early!
        let short_cmd_cfg = WakeConfig {
            trailing_silence_ms: 550,
            max_command_ms: 2000,
            vad_threshold: 0.5,
            ..WakeConfig::default()
        };
        let mut cap_late = WakeCommandCapture::start(vec![42i16; 16_000], 0.92, &short_cmd_cfg);
        for _ in 0..141 {
            assert!(
                !cap_late.push_frame(&[5i16; VAD_FRAME_SAMPLES], 0.03, 0.5),
                "4.5s silent wait must stay open"
            );
        }
        for frame_idx in 0..62 {
            assert!(
                !cap_late.push_frame(&[400i16; VAD_FRAME_SAMPLES], 0.95, 0.5),
                "full 2s command after 4.5s wait must not hit max_samples early (frame {frame_idx})"
            );
        }
        // Ends cleanly on adaptive trailing silence (or max_samples cap right after).
        let mut ended_late = false;
        for _ in 0..40 {
            if cap_late.push_frame(&[0i16; VAD_FRAME_SAMPLES], 0.03, 0.5) {
                ended_late = true;
                break;
            }
        }
        assert!(ended_late);
        assert!(cap_late.has_post_wake_speech());
        let (late_samples, _) = cap_late.into_command_samples_and_score();
        assert!(!late_samples.contains(&42));
        assert!(late_samples.len() >= (6 + 62) * VAD_FRAME_SAMPLES);
    }

    #[test]
    fn wpctl_muted_parser_works() {
        assert!(parse_wpctl_muted("Volume: 0.85 [MUTED]\n"));
        assert!(!parse_wpctl_muted("Volume: 0.85\n"));
        assert!(!parse_wpctl_muted(""));
    }

    #[test]
    fn graceful_degradation_when_models_missing() {
        let missing_dir =
            std::env::temp_dir().join(format!("orca-missing-models-{}", uuid::Uuid::new_v4()));
        let wake_cfg = WakeConfig {
            enabled: true,
            models_dir: missing_dir,
            ..WakeConfig::default()
        };
        let ctrl = WakeController::new(wake_cfg, AudioConfig::default());
        assert!(!ctrl.is_available());
        assert!(!ctrl.is_enabled());
        let note = ctrl.status_note().expect("should provide setup hint");
        assert!(note.contains("silero_vad.onnx"));
        assert!(note.contains("hey_orca.onnx"));
        assert!(!ctrl.apply_action(WakeAction::Off).unwrap());
        assert!(ctrl.apply_action(WakeAction::On).is_err());
    }

    #[test]
    fn ort_dylib_loads_when_present() {
        let candidates = resolve_ort_candidates(Path::new(""));
        if let Some(dylib) = candidates.into_iter().find(|p| p.is_file()) {
            let loaded = ensure_ort_initialized(&dylib)
                .expect("ort 2.0.0-rc.13 (api-24) should load libonnxruntime.so cleanly");
            assert!(loaded.is_file());
        }
    }

    #[tokio::test]
    async fn download_silero_vad_enforces_https_only_size_cap_and_raii_temp_cleanup() {
        let root = std::env::temp_dir().join(format!("orca-vad-h1-{}", uuid::Uuid::new_v4()));
        let models_dir = root.join("models");
        std::fs::create_dir_all(&models_dir).unwrap();

        // 1. HTTPS-only client rejects plain `http://` URLs immediately without connecting.
        let http_err = download_silero_vad_from_url_with_verifier(
            "http://127.0.0.1:1/silero_vad.onnx",
            "silero_vad.onnx",
            &models_dir,
            SILERO_VAD_MAX_BYTES,
            |_| Ok(()),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(http_err, WakeError::Http(_)),
            "expected Http error for non-HTTPS URL, got {http_err:?}"
        );

        // 2. Hard size cap rejects oversized payloads BEFORE writing any file.
        let dest = models_dir.join("silero_vad.onnx");
        let oversized = vec![0xAAu8; 1025];
        let cap_err = write_and_verify_vad_bytes(&oversized, &models_dir, &dest, 1024, |_| Ok(()))
            .await
            .unwrap_err();
        assert!(cap_err.to_string().contains("exceeds hard cap"));
        assert!(!dest.exists());

        // 3. Verifier failure & panic both clean up `.silero_vad.tmp.*` via RAII TempFileGuard.
        let err_fail = write_and_verify_vad_bytes(b"bad-onnx", &models_dir, &dest, 1024, |_| {
            Err(WakeError::OrtRuntime("invalid onnx".into()))
        })
        .await
        .unwrap_err();
        assert!(err_fail.to_string().contains("invalid onnx"));
        assert!(!dest.exists());
        assert_eq!(std::fs::read_dir(&models_dir).unwrap().count(), 0);

        let err_panic = write_and_verify_vad_bytes(b"panic-onnx", &models_dir, &dest, 1024, |_| {
            panic!("simulated verifier panic");
        })
        .await
        .unwrap_err();
        assert!(err_panic.to_string().contains("verify task failed"));
        assert!(!dest.exists());
        assert_eq!(std::fs::read_dir(&models_dir).unwrap().count(), 0);

        // 4. Valid write succeeds atomically with `0600` permissions and leaves zero temp files.
        let ok_path = write_and_verify_vad_bytes(b"valid-onnx", &models_dir, &dest, 1024, |p| {
            assert!(p.is_file());
            Ok(())
        })
        .await
        .unwrap();
        assert_eq!(ok_path, dest);
        assert_eq!(std::fs::read(&dest).unwrap(), b"valid-onnx");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&dest).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        assert_eq!(std::fs::read_dir(&models_dir).unwrap().count(), 1);

        // 5. Symlink destination is refused without clobbering target.
        #[cfg(unix)]
        {
            std::fs::remove_file(&dest).unwrap();
            let victim = root.join("victim.onnx");
            std::fs::write(&victim, b"keep-me").unwrap();
            std::os::unix::fs::symlink(&victim, &dest).unwrap();
            let sym_err = write_and_verify_vad_bytes(b"evil", &models_dir, &dest, 1024, |_| Ok(()))
                .await
                .unwrap_err();
            assert!(sym_err.to_string().contains("symlink"));
            assert_eq!(std::fs::read(&victim).unwrap(), b"keep-me");
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Deterministic fake backend backed by real [`OwwFeatureBuffers`] for verifying continuous
    /// 80 ms feature feeding, silence-gated backfill, VAD look-back gating, and reset/cooldown
    /// invariants.
    struct FakeContinuousWakeBackend {
        buffers: OwwFeatureBuffers,
        vad_schedule: VecDeque<f32>,
        score_schedule: VecDeque<f32>,
        default_vad: f32,
        default_score: f32,
        vad_calls: usize,
        predict_calls: usize,
        predict_sample_lens: Vec<usize>,
        chunks_drained: usize,
        mel_windows_produced: usize,
        embeddings_pushed: usize,
        last_wake_window_tail: f32,
        oww_reset_calls: usize,
        reset_calls: usize,
    }

    impl FakeContinuousWakeBackend {
        fn new(default_vad: f32, default_score: f32) -> Self {
            Self {
                buffers: OwwFeatureBuffers::new(),
                vad_schedule: VecDeque::new(),
                score_schedule: VecDeque::new(),
                default_vad,
                default_score,
                vad_calls: 0,
                predict_calls: 0,
                predict_sample_lens: Vec::new(),
                chunks_drained: 0,
                mel_windows_produced: 0,
                embeddings_pushed: 0,
                last_wake_window_tail: 0.0,
                oww_reset_calls: 0,
                reset_calls: 0,
            }
        }
    }

    impl WakeInferenceBackend for FakeContinuousWakeBackend {
        fn infer_vad(&mut self, _frame_512: &[i16]) -> Result<f32, WakeError> {
            self.vad_calls += 1;
            Ok(self.vad_schedule.pop_front().unwrap_or(self.default_vad))
        }

        fn predict_oww(&mut self, samples: &[i16]) -> Result<Option<f32>, WakeError> {
            self.predict_calls += 1;
            self.predict_sample_lens.push(samples.len());
            let chunks = self.buffers.push_audio_and_drain_chunks(samples);
            let mut best: Option<f32> = None;
            for chunk in chunks {
                self.chunks_drained += 1;
                // Map mean abs amplitude of the 1280 new samples into synthetic mel/embedding
                // values so tests can prove pre-VAD onset audio reached the rolling buffers.
                let mean_amp = chunk[OWW_MEL_OVERLAP_SAMPLES..]
                    .iter()
                    .map(|v| v.abs())
                    .sum::<f32>()
                    / OWW_FRAME_SAMPLES as f32;
                let raw_mel = vec![mean_amp / 100.0; OWW_MEL_STEP_FRAMES * OWW_MEL_BINS];
                let emb_windows = self.buffers.push_mel_raw_and_drain_windows(&raw_mel);
                self.mel_windows_produced += emb_windows.len();
                for win in emb_windows {
                    let emb_val = *win.last().unwrap_or(&0.0);
                    let emb = vec![emb_val; OWW_EMBEDDING_DIM];
                    if let Some(wake_win) = self.buffers.push_embedding(&emb) {
                        self.embeddings_pushed += 1;
                        self.last_wake_window_tail = *wake_win.last().unwrap_or(&0.0);
                        let s = self
                            .score_schedule
                            .pop_front()
                            .unwrap_or(self.default_score);
                        best = Some(best.map_or(s, |prev| prev.max(s)));
                    }
                }
            }
            Ok(best)
        }

        fn reset_oww(&mut self) {
            self.oww_reset_calls += 1;
            self.buffers.reset();
            self.last_wake_window_tail = 0.0;
        }

        fn reset(&mut self) {
            self.reset_calls += 1;
            self.buffers.reset();
            self.last_wake_window_tail = 0.0;
        }

        fn model_name(&self) -> &str {
            "hey_orca.onnx"
        }
    }

    #[test]
    fn continuous_feature_feed_advances_mel_and_embeddings_on_pre_vad_onset_and_never_resets_mid_silence(
    ) {
        let mut backend = FakeContinuousWakeBackend::new(0.05, 0.01);
        let mut gate = ContinuousWakeGate::new(0.90, 0.50);

        // 1. Feed 100 silent 32 ms frames (3.2 s = 40 x 80 ms steps, exceeding the old 64-frame
        //    mid-silence reset): OWW must advance continuously and NEVER trigger a mid-silence reset.
        let silent = [0i16; VAD_FRAME_SAMPLES];
        for _ in 0..100 {
            let res = process_listening_frame(&mut backend, &mut gate, &silent).unwrap();
            assert!(res.is_none());
        }
        assert_eq!(backend.predict_calls, 100);
        assert_eq!(backend.chunks_drained, 40);
        assert_eq!(backend.mel_windows_produced, 40);
        assert_eq!(backend.embeddings_pushed, 40);
        assert_eq!(
            backend.reset_calls, 0,
            "mid-silence oww.reset() must not drop rolling context"
        );
        // Silence (amp 0) maps via scale_oww_mel(0.0) = 2.0.
        assert!((backend.last_wake_window_tail - 2.0).abs() < 1e-5);

        // 2. Feed 5 pre-VAD "Hey" onset frames (160 ms = 2 x 80 ms chunks) with vad_prob = 0.12
        //    (< vad_threshold 0.50): mel & embedding buffers MUST still advance on onset audio!
        backend.default_vad = 0.12;
        let onset = [5000i16; VAD_FRAME_SAMPLES]; // mean_amp=5000 -> raw_mel=50 -> scaled=7.0
        for _ in 0..5 {
            let res = process_listening_frame(&mut backend, &mut gate, &onset).unwrap();
            assert!(res.is_none());
        }
        assert_eq!(backend.chunks_drained, 42);
        assert_eq!(backend.mel_windows_produced, 42);
        assert_eq!(backend.embeddings_pushed, 42);
        assert_eq!(backend.reset_calls, 0);
        assert!(
            (backend.last_wake_window_tail - 7.0).abs() < 1e-5,
            "pre-VAD onset audio must advance mel/embedding features without clipping"
        );
    }

    #[test]
    fn trigger_suppressed_without_recent_vad_speech_and_vad_disabled_when_threshold_nonpositive() {
        // 1. High wake score with NO recent VAD speech in the look-back window -> suppressed,
        //    while feature extraction still ran continuously and no spurious reset occurred.
        let mut backend = FakeContinuousWakeBackend::new(0.08, 0.99);
        let mut gate = ContinuousWakeGate::new(0.90, 0.50);
        let frame = [1000i16; VAD_FRAME_SAMPLES];
        for _ in 0..10 {
            let res = process_listening_frame(&mut backend, &mut gate, &frame).unwrap();
            assert!(
                res.is_none(),
                "trigger must remain suppressed with no recent VAD speech"
            );
        }
        assert_eq!(backend.chunks_drained, 4);
        assert_eq!(backend.reset_calls, 0);
        assert!(!gate.has_recent_vad_speech());

        // 2. Prior VAD speech ages out once `OWW_VAD_LOOKBACK_FRAMES` silent 80 ms steps pass.
        let mut gate_age = ContinuousWakeGate::new(0.90, 0.50);
        assert!(!gate_age.step_80ms(0.92, 0.10));
        assert!(gate_age.has_recent_vad_speech());
        for _ in 0..OWW_VAD_LOOKBACK_FRAMES {
            assert!(!gate_age.step_80ms(0.05, 0.10));
        }
        assert!(!gate_age.has_recent_vad_speech());
        assert!(
            !gate_age.step_80ms(0.05, 0.98),
            "stale speech outside look-back window must not unlock trigger"
        );

        // 3. `vad_threshold <= 0.0` cleanly disables VAD gating (even when vad_prob == 0.0).
        for disabled_thresh in [0.0f32, -0.25f32] {
            let mut backend_no_vad = FakeContinuousWakeBackend::new(0.0, 0.95);
            let mut gate_no_vad = ContinuousWakeGate::new(0.90, disabled_thresh);
            // 3 x 512 samples = 1536 >= 1280 -> first 80 ms step emits 0.95 and fires immediately.
            assert!(
                process_listening_frame(&mut backend_no_vad, &mut gate_no_vad, &frame)
                    .unwrap()
                    .is_none()
            );
            assert!(
                process_listening_frame(&mut backend_no_vad, &mut gate_no_vad, &frame)
                    .unwrap()
                    .is_none()
            );
            let fired = process_listening_frame(&mut backend_no_vad, &mut gate_no_vad, &frame)
                .unwrap()
                .expect("vad_threshold <= 0.0 must disable VAD gating");
            assert!((fired.0 - 0.95).abs() < 1e-6);
            assert_eq!(backend_no_vad.reset_calls, 1);
        }
    }

    #[test]
    fn trigger_fires_with_silero_vad_lag_and_resets_post_trigger_without_double_firing() {
        let mut backend = FakeContinuousWakeBackend::new(0.05, 0.10);
        let mut gate = ContinuousWakeGate::with_window(0.90, 0.50, 7, 4);

        // Simulate a 5-step (400 ms = 12.5 x 32 ms -> use 13 frames, 5 chunks) wake utterance:
        // - Steps 0..1 (frames 0..4): "Hey" onset arrives with 2-step Silero VAD lag (< 0.50)
        // - Steps 2..3 (frames 5..9): Silero catches up (>= 0.85) on "ey Or-"
        // - Step 4 (frames 10..12):   Silero already dropped to 0.10 at end of "ca", while
        //                             `hey_orca.onnx` peaks at 0.96 >= 0.90!
        backend.vad_schedule = VecDeque::from(vec![
            0.05, 0.08,
            0.10, // step 0 (3 frames -> 1536 samples, 1 chunk, 256 left): pre-VAD lag
            0.12, 0.18, // step 1 (2 frames -> 1280 samples, 1 chunk, 0 left): pre-VAD lag
            0.85, 0.90, 0.88, // step 2 (3 frames): Silero fires!
            0.91, 0.82, // step 3 (2 frames): Silero active
            0.10, 0.08, 0.06, // step 4 (3 frames): Silero dropped, wake classifier peaks!
        ]);
        backend.score_schedule = VecDeque::from(vec![0.05, 0.12, 0.35, 0.72, 0.96]);

        let speech = [6000i16; VAD_FRAME_SAMPLES];
        let mut fired_at_frame = None;
        for idx in 0..13 {
            if let Some((score, model)) =
                process_listening_frame(&mut backend, &mut gate, &speech).unwrap()
            {
                assert!((score - 0.96).abs() < 1e-6);
                assert_eq!(model, "hey_orca.onnx");
                fired_at_frame = Some(idx);
            }
        }
        assert_eq!(
            fired_at_frame,
            Some(12),
            "look-back VAD window must catch wake peak after 2-frame onset lag + trailing VAD drop"
        );
        assert_eq!(
            backend.reset_calls, 1,
            "trigger must immediately reset VAD + OWW state"
        );
        assert_eq!(gate.cooldown_remaining_steps(), 4);
        assert_eq!(gate.lookback_len(), 0);

        // Immediately feed 4 more 80 ms steps (10 x 512 samples = 5120 = 4 x 1280) with high VAD
        // and high wake score (tail of the same utterance): MUST NOT double-trigger!
        backend.default_vad = 0.95;
        backend.default_score = 0.98;
        for _ in 0..10 {
            let res = process_listening_frame(&mut backend, &mut gate, &speech).unwrap();
            assert!(
                res.is_none(),
                "cooldown must prevent double-firing on the same utterance"
            );
        }
        assert_eq!(backend.reset_calls, 1);
        assert_eq!(gate.cooldown_remaining_steps(), 0);

        // After cooldown expires, the very next 80 ms step (3 frames = 1536 samples) with fresh
        // speech + high score triggers cleanly again.
        let mut second_fire = None;
        for _ in 0..3 {
            if let Some(hit) = process_listening_frame(&mut backend, &mut gate, &speech).unwrap() {
                second_fire = Some(hit);
            }
        }
        assert!(
            second_fire.is_some(),
            "fresh utterance after cooldown must trigger cleanly"
        );
        assert_eq!(backend.reset_calls, 2);
    }

    /// Measures real wall-clock latency per 80 ms continuous step (2.5 x Silero VAD + 1 x OWW
    /// `melspectrogram -> embedding -> hey_orca`) using the locally installed ONNX models.
    #[test]
    #[ignore = "benchmarks live ONNX models in ~/.local/share/orca/models"]
    fn bench_continuous_80ms_oww_and_vad_latency() {
        let cfg = WakeConfig {
            // Opt in to a separately installed classifier without renaming it.
            fallback_wake_model: std::env::var("ORCA_TEST_WAKE_MODEL").ok(),
            ..WakeConfig::default()
        };
        let Ok(models) = resolve_wake_models(&cfg) else {
            eprintln!(
                "skipping latency bench: wake models not installed in {}",
                cfg.models_dir.display()
            );
            return;
        };
        if let Err(err) = ensure_ort_initialized(&cfg.ort_dylib_path) {
            eprintln!("skipping latency bench: {err}");
            return;
        }
        let mut vad = SileroVadSession::load(&models.silero_vad).expect("load silero_vad");
        let mut oww = OpenWakeWordPipeline::load(&models).expect("load oww pipeline");

        // Warmup 10 x 80 ms steps (25 x 32 ms VAD frames).
        let audio = deterministic_baseline_audio(CAPTURE_SAMPLE_RATE_HZ as usize * 12);
        for chunk in audio[..OWW_FRAME_SAMPLES * 10]
            .as_chunks::<VAD_FRAME_SAMPLES>()
            .0
        {
            let _ = vad.infer(chunk).unwrap();
            let _ = oww.predict(chunk).unwrap();
        }

        // Benchmark 100 x 80 ms steps (8.0 seconds of audio = 250 x 32 ms VAD frames).
        const BENCH_OWW_STEPS: usize = 100;
        const BENCH_VAD_FRAMES: usize = BENCH_OWW_STEPS * OWW_FRAME_SAMPLES / VAD_FRAME_SAMPLES; // 250
        let bench_slice = &audio[..BENCH_VAD_FRAMES * VAD_FRAME_SAMPLES];

        let t0_vad = Instant::now();
        for frame in bench_slice.as_chunks::<VAD_FRAME_SAMPLES>().0 {
            let _ = vad.infer(frame).unwrap();
        }
        let vad_total = t0_vad.elapsed();

        let t0_oww = Instant::now();
        let mut oww_scores = 0usize;
        for frame in bench_slice.as_chunks::<VAD_FRAME_SAMPLES>().0 {
            if oww.predict(frame).unwrap().is_some() {
                oww_scores += 1;
            }
        }
        let oww_total = t0_oww.elapsed();
        assert_eq!(oww_scores, BENCH_OWW_STEPS);

        let oww_ms_per_80ms = oww_total.as_secs_f64() * 1000.0 / BENCH_OWW_STEPS as f64;
        let vad_ms_per_32ms = vad_total.as_secs_f64() * 1000.0 / BENCH_VAD_FRAMES as f64;
        let vad_ms_per_80ms = vad_ms_per_32ms * 2.5;
        let combined_ms_per_80ms = oww_ms_per_80ms + vad_ms_per_80ms;
        eprintln!(
            "BENCH continuous 80ms frame ({} steps, model={}): oww={:.3} ms/80ms ({:.2}% of 1 core), vad={:.3} ms/32ms ({:.3} ms/80ms, {:.2}% of 1 core), combined={:.3} ms/80ms ({:.2}% of 1 core)",
            BENCH_OWW_STEPS,
            models.wake_model_name,
            oww_ms_per_80ms,
            (oww_ms_per_80ms / 80.0) * 100.0,
            vad_ms_per_32ms,
            vad_ms_per_80ms,
            (vad_ms_per_80ms / 80.0) * 100.0,
            combined_ms_per_80ms,
            (combined_ms_per_80ms / 80.0) * 100.0,
        );
    }

    #[test]
    fn r2_finding_8_short_one_breath_wake_command_8_frames_captured_while_bare_wake_stays_silent() {
        let cfg = WakeConfig {
            trailing_silence_ms: 550,
            max_command_ms: 5000,
            vad_threshold: 0.5,
            ..WakeConfig::default()
        };

        // 1. Short one-breath `"Hey Orca, mute"` voicing 8 frames (256 ms: frames 1..=8) —
        //    previously discarded because only 2 frames fell after 192 ms (< 3)!
        let pre = vec![42i16; 16_000];
        let mut cap = WakeCommandCapture::start(pre, 0.94, &cfg);
        for _ in 0..8 {
            assert!(!cap.push_frame(&[220i16; VAD_FRAME_SAMPLES], 0.92, 0.5));
        }
        assert!(cap.has_post_wake_speech());
        assert!(cap.is_continuous_from_trigger());
        let mut ended_at = None;
        for i in 1..=25 {
            if cap.push_frame(&[0i16; VAD_FRAME_SAMPLES], 0.04, 0.5) {
                ended_at = Some(i);
                break;
            }
        }
        assert_eq!(ended_at, Some(20));
        let (samples, score) = cap.into_command_samples_and_score();
        assert_eq!(samples.len(), 16_000 + (8 + 20) * VAD_FRAME_SAMPLES);
        assert_eq!(&samples[..16_000], &[42i16; 16_000]);
        assert_eq!(samples[16_000], 220);
        assert!((score - 0.94).abs() < 1e-6);

        // 2. Short one-breath `"Hey Orca, mute"` with brief 2-frame (64 ms) stop-consonant dip
        //    between `"Orca"` (frames 1..=2) and `"mute"` (frames 5..=8): still continuous!
        let mut cap_dip = WakeCommandCapture::start(vec![42i16; 16_000], 0.91, &cfg);
        for _ in 0..2 {
            assert!(!cap_dip.push_frame(&[180i16; VAD_FRAME_SAMPLES], 0.90, 0.5));
        }
        for _ in 0..2 {
            assert!(!cap_dip.push_frame(&[0i16; VAD_FRAME_SAMPLES], 0.05, 0.5));
        }
        for _ in 0..4 {
            assert!(!cap_dip.push_frame(&[240i16; VAD_FRAME_SAMPLES], 0.93, 0.5));
        }
        assert!(cap_dip.has_post_wake_speech());
        assert!(cap_dip.is_continuous_from_trigger());
        for i in 1..=25 {
            if cap_dip.push_frame(&[0i16; VAD_FRAME_SAMPLES], 0.04, 0.5) {
                assert_eq!(i, 20);
                break;
            }
        }
        let (dip_samples, _) = cap_dip.into_command_samples_and_score();
        assert_eq!(dip_samples.len(), 16_000 + (8 + 20) * VAD_FRAME_SAMPLES);

        // 3. Bare `"Hey Orca"` decaying in 3 frames (<= 96 ms) + 4 frames silence + 2-frame cough
        //    MUST NOT trigger continuous mode and MUST remain BareWake after 5 s silence!
        let mut cap_bare = WakeCommandCapture::start(vec![42i16; 16_000], 0.86, &cfg);
        for _ in 0..3 {
            assert!(!cap_bare.push_frame(&[500i16; VAD_FRAME_SAMPLES], 0.90, 0.5));
        }
        for _ in 0..4 {
            assert!(!cap_bare.push_frame(&[0i16; VAD_FRAME_SAMPLES], 0.03, 0.5));
        }
        for _ in 0..2 {
            assert!(!cap_bare.push_frame(&[300i16; VAD_FRAME_SAMPLES], 0.80, 0.5));
        }
        assert!(!cap_bare.has_post_wake_speech());
        assert!(!cap_bare.is_continuous_from_trigger());
        let mut bare_end = None;
        for i in 10..=200 {
            if cap_bare.push_frame(&[0i16; VAD_FRAME_SAMPLES], 0.03, 0.5) {
                bare_end = Some(i);
                break;
            }
        }
        assert_eq!(bare_end, Some(156));
        assert!(!cap_bare.has_post_wake_speech());
        assert!(cap_bare.into_command_samples_and_score().0.is_empty());
    }

    #[tokio::test]
    async fn r2_finding_19_cancel_active_capture_aborts_immediately_and_blocks_segment_and_bare_wake(
    ) {
        // 1. WakeController exposes monotonic `cancel_active_capture` + `current_cancel_epoch`
        //    and immediately notifies `state_notify`.
        let missing_dir =
            std::env::temp_dir().join(format!("orca-r2-cancel-epoch-{}", uuid::Uuid::new_v4()));
        let ctrl = WakeController::new(
            WakeConfig {
                enabled: false,
                models_dir: missing_dir,
                ..WakeConfig::default()
            },
            AudioConfig::default(),
        );
        assert_eq!(ctrl.current_cancel_epoch(), 0);
        let notify = Arc::clone(&ctrl.state_notify);
        let waiter = tokio::spawn(async move {
            notify.notified().await;
            true
        });
        tokio::task::yield_now().await;
        assert_eq!(ctrl.cancel_active_capture(), 1);
        assert_eq!(ctrl.current_cancel_epoch(), 1);
        assert_eq!(ctrl.cancel_active_capture(), 2);
        assert_eq!(ctrl.current_cancel_epoch(), 2);
        assert!(tokio::time::timeout(Duration::from_secs(1), waiter)
            .await
            .expect("cancel_active_capture must wake state_notify")
            .unwrap());

        // 2. Mid-capture Escape cancellation during an active command capture immediately discards
        //    `active_capture`, clears `pre_buffer`, runs `on_finished`, emits `CaptureAborted`,
        //    and NEVER emits `SegmentReady` or `BareWake`!
        let cfg = WakeConfig {
            trailing_silence_ms: 550,
            max_command_ms: 5000,
            vad_threshold: 0.5,
            ..WakeConfig::default()
        };
        let wav_path =
            std::env::temp_dir().join(format!("orca-r2-cancel-test-{}.wav", uuid::Uuid::new_v4()));
        let cancel_epoch = Arc::new(AtomicU64::new(7));
        let (tx, mut rx) = mpsc::channel::<WakeNotification>(8);
        let shutdown = CancellationToken::new();

        // Scenario A: Cancel right before the endpointing frame of a spoken command!
        let mut pre_buf = AudioRingBuffer::for_duration_ms(1000, CAPTURE_SAMPLE_RATE_HZ);
        pre_buf.push_slice(&vec![42i16; 16_000]);
        let mut cap = WakeCommandCapture::start(pre_buf.snapshot(), 0.95, &cfg);
        for _ in 0..8 {
            assert!(!cap.push_frame(&[220i16; VAD_FRAME_SAMPLES], 0.92, 0.5));
        }
        // Push 19 of 20 trailing silence frames (one frame away from endpointing).
        for _ in 0..19 {
            assert!(!cap.push_frame(&[0i16; VAD_FRAME_SAMPLES], 0.03, 0.5));
        }
        let mut active_capture = Some((cap, 7u64));
        // User presses Escape!
        cancel_epoch.fetch_add(1, Ordering::SeqCst);
        let mut finished_called = false;
        let keep_going = handle_command_capture_vad_frame(
            CommandCaptureVadCtx {
                active_capture: &mut active_capture,
                frame: &[0i16; VAD_FRAME_SAMPLES],
                vad_prob: 0.03,
                vad_threshold: 0.5,
                model_used: "hey_orca.onnx".to_string(),
                cancel_epoch: &cancel_epoch,
                pre_buffer: &mut pre_buf,
                notifications_tx: &tx,
                shutdown: &shutdown,
            },
            || finished_called = true,
        )
        .await;
        assert!(keep_going);
        assert!(active_capture.is_none());
        assert!(finished_called);
        assert!(pre_buf.snapshot().is_empty());
        assert!(
            !wav_path.exists(),
            "cancelled capture must NEVER write wake WAV"
        );
        assert!(matches!(
            rx.try_recv(),
            Ok(WakeNotification::CaptureAborted)
        ));
        assert!(
            rx.try_recv().is_err(),
            "cancelled capture must NEVER emit SegmentReady or BareWake"
        );

        // Scenario B: Immediate `abort_cancelled_capture_if_needed` (on state_notify wakeup)
        // aborts a pending bare-wake capture cleanly before 5s silence completes.
        let epoch_b = cancel_epoch.load(Ordering::SeqCst);
        pre_buf.push_slice(&vec![11i16; 512]);
        let mut active_bare = Some((
            WakeCommandCapture::start(pre_buf.snapshot(), 0.88, &cfg),
            epoch_b,
        ));
        cancel_epoch.fetch_add(1, Ordering::SeqCst);
        let mut finished_b = false;
        let aborted = abort_cancelled_capture_if_needed(
            &mut active_bare,
            &cancel_epoch,
            &mut pre_buf,
            || finished_b = true,
            &tx,
            &shutdown,
        )
        .await;
        assert!(aborted);
        assert!(active_bare.is_none());
        assert!(finished_b);
        assert!(pre_buf.snapshot().is_empty());
        assert!(matches!(
            rx.try_recv(),
            Ok(WakeNotification::CaptureAborted)
        ));
        assert!(rx.try_recv().is_err());

        // Scenario C: Uncancelled command capture DOES emit `SegmentReady` normally.
        let epoch_c = cancel_epoch.load(Ordering::SeqCst);
        let mut cap_ok = WakeCommandCapture::start(vec![42i16; 16_000], 0.96, &cfg);
        for _ in 0..8 {
            assert!(!cap_ok.push_frame(&[220i16; VAD_FRAME_SAMPLES], 0.92, 0.5));
        }
        for _ in 0..19 {
            assert!(!cap_ok.push_frame(&[0i16; VAD_FRAME_SAMPLES], 0.03, 0.5));
        }
        let mut active_ok = Some((cap_ok, epoch_c));
        let mut finished_c = false;
        assert!(
            handle_command_capture_vad_frame(
                CommandCaptureVadCtx {
                    active_capture: &mut active_ok,
                    frame: &[0i16; VAD_FRAME_SAMPLES],
                    vad_prob: 0.03,
                    vad_threshold: 0.5,
                    model_used: "hey_orca.onnx".to_string(),
                    cancel_epoch: &cancel_epoch,
                    pre_buffer: &mut pre_buf,
                    notifications_tx: &tx,
                    shutdown: &shutdown,
                },
                || finished_c = true,
            )
            .await
        );
        assert!(active_ok.is_none());
        assert!(finished_c);
        let Ok(WakeNotification::SegmentReady(event)) = rx.try_recv() else {
            panic!("missing command")
        };
        assert!(!event.samples.is_empty());
        assert!(!format!("{event:?}").contains("samples"));
        assert!(!wav_path.exists(), "wake event must stay in memory");
    }

    #[test]
    fn pactl_subscribe_mic_mute_line_filter_matches_source_and_server_only() {
        // Must trigger mute refresh: source & server events.
        assert!(is_mic_mute_subscribe_event(
            "Event 'change' on source #52\n"
        ));
        assert!(is_mic_mute_subscribe_event("Event 'new' on source #55"));
        assert!(is_mic_mute_subscribe_event("Event 'remove' on source #55"));
        assert!(is_mic_mute_subscribe_event("Event 'change' on server #0\n"));
        assert!(is_mic_mute_subscribe_event("Event 'change' on server"));

        // Must be ignored (0 redundant wpctl queries): sink-input, source-output, client, sink, card.
        assert!(!is_mic_mute_subscribe_event(
            "Event 'new' on sink-input #34\n"
        ));
        assert!(!is_mic_mute_subscribe_event(
            "Event 'change' on sink-input #34\n"
        ));
        assert!(!is_mic_mute_subscribe_event(
            "Event 'remove' on sink-input #34\n"
        ));
        assert!(!is_mic_mute_subscribe_event("Event 'new' on client #12\n"));
        assert!(!is_mic_mute_subscribe_event(
            "Event 'change' on client #12\n"
        ));
        assert!(!is_mic_mute_subscribe_event(
            "Event 'new' on source-output #91\n"
        ));
        assert!(!is_mic_mute_subscribe_event("Event 'change' on sink #40\n"));
        assert!(!is_mic_mute_subscribe_event("Event 'change' on card #1\n"));
        assert!(!is_mic_mute_subscribe_event("Event 'new' on module #3\n"));
        assert!(!is_mic_mute_subscribe_event(""));
        assert!(!is_mic_mute_subscribe_event("unrelated log output"));
    }

    #[tokio::test]
    async fn mic_mute_watcher_debounces_source_bursts_ignores_noise_and_falls_back_on_eof() {
        use tokio::io::AsyncWriteExt;

        let (mut writer, reader) = tokio::io::duplex(4096);
        let mut watcher = MicMuteWatcher::from_reader_for_test(
            BufReader::new(reader),
            Duration::from_millis(40),
            Duration::from_millis(120),
            Duration::from_millis(60),
        );

        // 1. Unrelated events (sink-input / client / source-output) must NOT trigger a refresh.
        writer
            .write_all(
                b"Event 'new' on sink-input #12\nEvent 'change' on client #7\nEvent 'new' on source-output #3\n",
            )
            .await
            .unwrap();
        let ignored =
            tokio::time::timeout(Duration::from_millis(90), watcher.wait_for_refresh()).await;
        assert!(
            ignored.is_err(),
            "sink-input/client/source-output lines must never wake mute refresh"
        );

        // 2. Rapid burst of 5 `source` events must coalesce into ONE debounced refresh.
        for i in 0..5 {
            writer
                .write_all(format!("Event 'change' on source #{i}\n").as_bytes())
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        tokio::time::timeout(Duration::from_millis(250), watcher.wait_for_refresh())
            .await
            .expect("debounced source burst must trigger one refresh");
        assert!(
            tokio::time::timeout(Duration::from_millis(90), watcher.wait_for_refresh())
                .await
                .is_err(),
            "burst must coalesce into exactly 1 refresh, not 5"
        );

        // 3. `server` default-source change triggers a refresh.
        writer
            .write_all(b"Event 'change' on server #0\n")
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_millis(200), watcher.wait_for_refresh())
            .await
            .expect("server event must trigger mute refresh");

        // 4. Unexpected EOF switches cleanly to fallback polling without spinning.
        drop(writer);
        tokio::time::timeout(Duration::from_millis(250), watcher.wait_for_refresh())
            .await
            .expect("fallback interval must tick after unexpected pactl EOF");
        assert!(watcher.is_fallback_active());
    }

    #[test]
    fn silence_gate_skips_onnx_in_dead_silence_backfills_1440ms_on_onset_and_sleeps_after_1500ms() {
        let mut backend = FakeContinuousWakeBackend::new(0.05, 0.01);
        let mut gate = ContinuousWakeGate::new(0.90, 0.50);
        let mut sg = SilenceGateState::new();

        assert!(sg.is_oww_sleeping());
        assert_eq!(sg.active_tail_frames(), 0);

        // 1. Dead room silence (100 x 32 ms = 3.2 s, RMS = 0 and RMS = 40/32768 ≈ 0.00122 < 0.0018):
        //    MUST execute 0 Silero VAD calls and 0 OWW calls while keeping the 2.5 s PCM ring warm!
        let digital_silence = [0i16; VAD_FRAME_SAMPLES];
        let quiet_floor = [40i16; VAD_FRAME_SAMPLES];
        assert!(rms_f32(&quiet_floor) < SILENCE_RMS_GATE);
        for i in 0..100 {
            let frame = if i < 50 {
                &digital_silence
            } else {
                &quiet_floor
            };
            let hit =
                process_silence_gated_listening_frame(&mut backend, &mut gate, &mut sg, frame)
                    .unwrap();
            assert!(hit.is_none());
        }
        assert_eq!(backend.vad_calls, 0, "dead silence must run 0 VAD calls");
        assert_eq!(
            backend.predict_calls, 0,
            "dead silence must run 0 OWW calls"
        );
        assert_eq!(backend.oww_reset_calls, 0);
        assert!(sg.is_oww_sleeping());
        assert_eq!(sg.pcm_ring_len(), SILENCE_GATE_PCM_RING_SAMPLES);

        // 2. Soft non-speech room noise (RMS = 100/32768 ≈ 0.00305 >= 0.0018, < 0.012) with
        //    low VAD (0.04 < 0.15): runs Silero VAD ONLY, keeps OWW sleeping (0 OWW calls!).
        let room_noise = [100i16; VAD_FRAME_SAMPLES];
        assert!(rms_f32(&room_noise) >= SILENCE_RMS_GATE);
        assert!(rms_f32(&room_noise) < FAST_ONSET_RMS_THRESHOLD);
        backend.default_vad = 0.04;
        for _ in 0..5 {
            let hit = process_silence_gated_listening_frame(
                &mut backend,
                &mut gate,
                &mut sg,
                &room_noise,
            )
            .unwrap();
            assert!(hit.is_none());
        }
        assert_eq!(backend.vad_calls, 5);
        assert_eq!(
            backend.predict_calls, 0,
            "non-speech noise below VAD threshold must keep OWW asleep"
        );
        assert!(sg.is_oww_sleeping());

        // 3. Soft speech onset (RMS ≈ 0.0061 >= 0.0018, VAD = 0.65 >= 0.15):
        //    MUST reset OWW only, replay exact 1.44 s (23,040 samples = 18 x 80 ms chunks) from
        //    rolling PCM ring strictly prior to onset, then feed the current 512-sample frame!
        let soft_speech = [200i16; VAD_FRAME_SAMPLES];
        backend.default_vad = 0.65;
        let hit =
            process_silence_gated_listening_frame(&mut backend, &mut gate, &mut sg, &soft_speech)
                .unwrap();
        assert!(hit.is_none());
        assert!(!sg.is_oww_sleeping());
        assert_eq!(sg.active_tail_frames(), SILENCE_GATE_ACTIVE_TAIL_FRAMES);
        assert_eq!(backend.oww_reset_calls, 1);
        assert_eq!(backend.reset_calls, 0);
        assert_eq!(
            backend.predict_sample_lens,
            vec![OWW_BACKFILL_SAMPLES, VAD_FRAME_SAMPLES],
            "wake-up must backfill exactly 23,040 samples (18 x 80 ms) before scoring current frame"
        );
        assert_eq!(backend.chunks_drained, 18);
        assert_eq!(backend.embeddings_pushed, 18);

        // 4. Subsequent speech frames score normally and fire a wake trigger cleanly.
        //    Feed 2 more frames (total 3 x 512 = 1536 >= 1280 -> 1 fresh 80 ms step) with score 0.95!
        backend.score_schedule = VecDeque::from(vec![0.95]);
        assert!(process_silence_gated_listening_frame(
            &mut backend,
            &mut gate,
            &mut sg,
            &soft_speech,
        )
        .unwrap()
        .is_none());
        let fired =
            process_silence_gated_listening_frame(&mut backend, &mut gate, &mut sg, &soft_speech)
                .unwrap()
                .expect("wake phrase after silence-gate backfill must trigger cleanly");
        assert!((fired.0 - 0.95).abs() < 1e-6);
        assert_eq!(fired.1, "hey_orca.onnx");
        assert_eq!(backend.reset_calls, 1);
        assert!(sg.is_oww_sleeping());

        // 5. Re-enter active window via speech, then feed 48 trailing silent frames (~1.536 s):
        //    OWW MUST stay awake for all 48 frames and return to sleep on frame 48, then run
        //    0 ONNX calls during subsequent dead silence!
        gate.reset();
        backend.default_vad = 0.70;
        backend.default_score = 0.05;
        let _ =
            process_silence_gated_listening_frame(&mut backend, &mut gate, &mut sg, &soft_speech)
                .unwrap();
        assert!(!sg.is_oww_sleeping());
        assert_eq!(sg.active_tail_frames(), SILENCE_GATE_ACTIVE_TAIL_FRAMES);

        backend.default_vad = 0.02;
        for step in 1..SILENCE_GATE_ACTIVE_TAIL_FRAMES {
            let _ = process_silence_gated_listening_frame(
                &mut backend,
                &mut gate,
                &mut sg,
                &digital_silence,
            )
            .unwrap();
            assert!(
                !sg.is_oww_sleeping(),
                "OWW must remain awake during 1.5 s trailing window (frame {step})"
            );
            assert_eq!(
                sg.active_tail_frames(),
                SILENCE_GATE_ACTIVE_TAIL_FRAMES - step
            );
        }
        // 48th trailing silent frame puts OWW back to sleep.
        let _ = process_silence_gated_listening_frame(
            &mut backend,
            &mut gate,
            &mut sg,
            &digital_silence,
        )
        .unwrap();
        assert!(sg.is_oww_sleeping());
        assert_eq!(sg.active_tail_frames(), 0);

        let vad_after_sleep = backend.vad_calls;
        let predict_after_sleep = backend.predict_calls;
        for _ in 0..60 {
            let _ = process_silence_gated_listening_frame(
                &mut backend,
                &mut gate,
                &mut sg,
                &digital_silence,
            )
            .unwrap();
        }
        assert_eq!(
            backend.vad_calls, vad_after_sleep,
            "0 VAD calls after returning to sleep"
        );
        assert_eq!(
            backend.predict_calls, predict_after_sleep,
            "0 OWW calls after returning to sleep"
        );
    }

    #[test]
    fn silence_gate_fast_onset_safety_net_and_sleeping_cooldown_expiry() {
        let mut backend = FakeContinuousWakeBackend::new(0.02, 0.05);
        let mut gate = ContinuousWakeGate::with_window(0.90, 0.50, 7, 4);
        let mut sg = SilenceGateState::new();

        // 1. Arm a 4-step cooldown (5,120 samples = 10 x 512 frames) and sit in dead silence:
        //    cooldown MUST expire cleanly even while OWW is asleep (0 ONNX calls!).
        gate.arm_cooldown();
        assert_eq!(gate.cooldown_remaining_steps(), 4);
        let silence = [0i16; VAD_FRAME_SAMPLES];
        for _ in 0..50 {
            assert!(process_silence_gated_listening_frame(
                &mut backend,
                &mut gate,
                &mut sg,
                &silence,
            )
            .unwrap()
            .is_none());
        }
        assert_eq!(backend.vad_calls, 0);
        assert_eq!(backend.predict_calls, 0);
        assert_eq!(
            gate.cooldown_remaining_steps(),
            0,
            "post-trigger cooldown must age out during dead room silence"
        );

        // 2. Fast plosive onset (RMS = 500/32768 ≈ 0.0153 >= 0.012) MUST wake OWW immediately
        //    even when Silero VAD lags (`vad_prob = 0.02 < 0.15`)!
        let plosive = [500i16; VAD_FRAME_SAMPLES];
        assert!(rms_f32(&plosive) >= FAST_ONSET_RMS_THRESHOLD);
        backend.default_vad = 0.02;
        assert!(
            process_silence_gated_listening_frame(&mut backend, &mut gate, &mut sg, &plosive,)
                .unwrap()
                .is_none()
        );
        assert!(!sg.is_oww_sleeping());
        assert_eq!(sg.active_tail_frames(), SILENCE_GATE_ACTIVE_TAIL_FRAMES);
        assert_eq!(backend.oww_reset_calls, 1);
        assert_eq!(
            backend.predict_sample_lens,
            vec![OWW_BACKFILL_SAMPLES, VAD_FRAME_SAMPLES]
        );
    }

    #[test]
    fn try_load_silero_vad_is_lazy_and_unload_is_idempotent() {
        let tmp = std::env::temp_dir().join(format!("orca-lazy-vad-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let fake_ort = tmp.join("libonnxruntime.so");
        std::fs::write(&fake_ort, b"stub-ort").unwrap();

        // 1. Missing model -> None.
        assert!(try_load_silero_vad(&tmp, &fake_ort).is_none());

        // 2. Empty (0-byte) model -> None.
        let model_path = tmp.join("silero_vad.onnx");
        std::fs::write(&model_path, b"").unwrap();
        assert!(try_load_silero_vad(&tmp, &fake_ort).is_none());

        // 3. Non-empty model + present ORT path -> returns lazy session WITHOUT eager ORT load!
        std::fs::write(&model_path, b"not-yet-loaded-onnx").unwrap();
        let mut session = try_load_silero_vad(&tmp, &fake_ort)
            .expect("should return lazy SileroVadSession when model & ORT dylib exist");
        assert!(
            !session.is_loaded(),
            "full-duplex SileroVadSession must NOT eagerly load ORT session at startup"
        );
        // `reset()` must not trigger eager loading.
        session.reset();
        assert!(!session.is_loaded());
        assert!(!session.unload());
        assert!(!session.unload_if_idle(Duration::ZERO));

        let _ = std::fs::remove_dir_all(&tmp);

        // 4. If real local `silero_vad.onnx` and ORT dylib are present, verify full lazy-load ->
        //    on-demand infer -> unload -> reload lifecycle end to end.
        let default_cfg = WakeConfig::default();
        if let Some(mut live) =
            try_load_silero_vad(&default_cfg.models_dir, &default_cfg.ort_dylib_path)
        {
            assert!(!live.is_loaded(), "real model must stay lazy before infer");
            let prob = live
                .infer(&[0i16; VAD_FRAME_SAMPLES])
                .expect("lazy Silero VAD must load on first infer");
            assert!(prob.is_finite());
            assert!(live.is_loaded(), "session must be loaded after first infer");
            assert!(live.unload(), "unload must release loaded ORT session");
            assert!(!live.is_loaded());
            let prob2 = live
                .infer(&[0i16; VAD_FRAME_SAMPLES])
                .expect("unloaded Silero VAD must reload cleanly on next infer");
            assert!(prob2.is_finite());
            assert!(live.is_loaded());
            assert!(live.unload_if_idle(Duration::ZERO));
            assert!(!live.is_loaded());
        }
    }

    #[tokio::test]
    async fn wake_infer_worker_runs_on_single_named_os_thread_and_joins_cleanly() {
        struct RecordingEngine {
            thread_ids: Vec<std::thread::ThreadId>,
            thread_names: Vec<Option<String>>,
            listening_frames: usize,
            command_frames: usize,
            finished_calls: usize,
            reset_calls: usize,
        }

        impl WakeEngineOps for RecordingEngine {
            fn process_listening_frame(
                &mut self,
                _frame_512: &[i16],
            ) -> Result<Option<(f32, String)>, WakeError> {
                let current = std::thread::current();
                self.thread_ids.push(current.id());
                self.thread_names.push(current.name().map(str::to_string));
                self.listening_frames += 1;
                Ok(None)
            }

            fn infer_command_vad(
                &mut self,
                _frame_512: &[i16],
            ) -> Result<(f32, String), WakeError> {
                let current = std::thread::current();
                self.thread_ids.push(current.id());
                self.thread_names.push(current.name().map(str::to_string));
                self.command_frames += 1;
                Ok((0.82, "hey_orca.onnx".to_string()))
            }

            fn on_command_capture_finished(&mut self) {
                self.finished_calls += 1;
            }

            fn reset_all(&mut self) {
                self.reset_calls += 1;
            }
        }

        let engine = Arc::new(Mutex::new(RecordingEngine {
            thread_ids: Vec::new(),
            thread_names: Vec::new(),
            listening_frames: 0,
            command_frames: 0,
            finished_calls: 0,
            reset_calls: 0,
        }));
        let shutdown = CancellationToken::new();
        let mut worker = WakeInferWorker::spawn(Arc::clone(&engine)).expect("spawn infer worker");

        worker.reset_all();
        for _ in 0..5 {
            let out = worker
                .process_listening_frame(vec![0i16; VAD_FRAME_SAMPLES], &shutdown)
                .await
                .expect("worker response")
                .expect("no error");
            assert!(matches!(
                out,
                WakeStepOutcome::Listening { triggered: None }
            ));
        }
        let cmd_out = worker
            .infer_command_vad(vec![123i16; VAD_FRAME_SAMPLES], &shutdown)
            .await
            .expect("command vad response")
            .expect("no error");
        match cmd_out {
            WakeStepOutcome::CommandVad {
                frame,
                vad_prob,
                model_used,
            } => {
                assert_eq!(frame.len(), VAD_FRAME_SAMPLES);
                assert_eq!(frame[0], 123);
                assert!((vad_prob - 0.82).abs() < 1e-6);
                assert_eq!(model_used, "hey_orca.onnx");
            }
            WakeStepOutcome::Listening { .. } => panic!("expected CommandVad outcome"),
        }
        worker.on_command_capture_finished();
        worker.shutdown().await;

        let guard = engine.lock().expect("engine unlocked after worker join");
        assert_eq!(guard.listening_frames, 5);
        assert_eq!(guard.command_frames, 1);
        assert_eq!(guard.finished_calls, 1);
        // 1 explicit `reset_all()` + 1 cleanup `reset_all()` on worker exit.
        assert_eq!(guard.reset_calls, 2);
        assert_eq!(guard.thread_ids.len(), 6);
        let first_id = guard.thread_ids[0];
        assert!(
            guard.thread_ids.iter().all(|&id| id == first_id),
            "all frames must run on the exact same dedicated OS thread"
        );
        assert_ne!(
            first_id,
            std::thread::current().id(),
            "inference must not run on the async caller thread"
        );
        assert!(
            guard
                .thread_names
                .iter()
                .all(|n| n.as_deref() == Some("orca-wake-infer")),
            "dedicated thread must be named `orca-wake-infer`"
        );
    }

    /// Benchmarks real wall-clock latency of the lossless 1.44 s (`23,040`-sample = 18 × 80 ms)
    /// openWakeWord backfill and compares silence-gated backfill vs always-on score parity using
    /// the locally installed ONNX models in `~/.local/share/orca/models/`.
    #[test]
    #[ignore = "benchmarks live ONNX backfill latency in ~/.local/share/orca/models"]
    fn bench_silence_gate_backfill_latency_and_score_parity() {
        let cfg = WakeConfig {
            // Opt in to a separately installed classifier without renaming it.
            fallback_wake_model: std::env::var("ORCA_TEST_WAKE_MODEL").ok(),
            ..WakeConfig::default()
        };
        let Ok(models) = resolve_wake_models(&cfg) else {
            eprintln!(
                "skipping backfill bench: wake models not installed in {}",
                cfg.models_dir.display()
            );
            return;
        };
        if let Err(err) = ensure_ort_initialized(&cfg.ort_dylib_path) {
            eprintln!("skipping backfill bench: {err}");
            return;
        }

        let mut oww_always_on = OpenWakeWordPipeline::load(&models).expect("load always-on oww");
        let mut oww_backfill = OpenWakeWordPipeline::load(&models).expect("load backfill oww");

        // 2.5 s quiet floor + 0.8 s test utterance (10 x 80 ms steps).
        let quiet = deterministic_baseline_audio(SILENCE_GATE_PCM_RING_SAMPLES);
        let mut utterance = Vec::with_capacity(OWW_FRAME_SAMPLES * 10);
        for i in 0..(OWW_FRAME_SAMPLES * 10) {
            let phase = (i as f32) * 2.0 * std::f32::consts::PI * 320.0 / 16_000.0;
            utterance.push((phase.sin() * 4500.0) as i16);
        }

        // Always-on pipeline processes the full 2.5 s quiet prefix + utterance continuously.
        let _ = oww_always_on.predict(&quiet).unwrap();
        let mut always_on_scores = Vec::new();
        for chunk in utterance.as_chunks::<OWW_FRAME_SAMPLES>().0 {
            always_on_scores.push(oww_always_on.predict(chunk).unwrap().unwrap_or(0.0));
        }

        // Silence-gated pipeline sleeps during quiet prefix, then backfills exact 23,040 samples.
        let backfill_slice = &quiet[quiet.len() - OWW_BACKFILL_SAMPLES..];
        // Warm up ORT once before timing.
        oww_backfill.reset();
        let _ = oww_backfill.predict(backfill_slice).unwrap();

        const RUNS: usize = 5;
        let t0 = Instant::now();
        for _ in 0..RUNS {
            oww_backfill.reset();
            let _ = oww_backfill.predict(backfill_slice).unwrap();
        }
        let avg_backfill_ms = t0.elapsed().as_secs_f64() * 1000.0 / RUNS as f64;

        let mut backfill_scores = Vec::new();
        for chunk in utterance.as_chunks::<OWW_FRAME_SAMPLES>().0 {
            backfill_scores.push(oww_backfill.predict(chunk).unwrap().unwrap_or(0.0));
        }

        let max_diff = always_on_scores
            .iter()
            .zip(backfill_scores.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "BENCH lossless 1.44s backfill (18x80ms, model={}): avg={:.2} ms, max_score_diff_vs_always_on={:.6}",
            models.wake_model_name, avg_backfill_ms, max_diff
        );
        assert!(
            max_diff < 1e-3,
            "backfilled score diverged from always-on score by {max_diff}"
        );
    }

    #[test]
    fn warmup_is_revoked_at_resumption_and_cannot_end_a_command() {
        let cfg = WakeConfig::default();
        let mut cap = WakeCommandCapture::start(vec![42i16; 16_000], 0.93, &cfg);
        let speech = [319i16; VAD_FRAME_SAMPLES];
        let quiet = [0i16; VAD_FRAME_SAMPLES];
        assert!(cap.preview_at_pause().is_none());
        for _ in 0..20 {
            assert!(!cap.push_frame(&speech, 0.92, 0.5));
            assert!(cap.preview_at_pause().is_none());
        }
        for _ in 0..7 {
            assert!(!cap.push_frame(&quiet, 0.02, 0.5));
            assert!(cap.preview_at_pause().is_none());
        }
        assert!(!cap.push_frame(&quiet, 0.02, 0.5));
        let mut control = cap.clone();
        let preview = cap.preview_at_pause().unwrap();
        assert!(!preview.resumed.is_cancelled());
        assert!(!format!("{preview:?}").contains("319"));
        assert!(cap.preview_at_pause().is_none());
        let mut replacement = None;
        for frame in std::iter::repeat_n(&speech, 10)
            .chain(std::iter::repeat_n(&quiet, 12))
            .chain(std::iter::repeat_n(&speech, 10))
            .chain(std::iter::repeat_n(&quiet, 65))
        {
            let score = if frame[0] == 0 { 0.02 } else { 0.9 };
            let done = cap.push_frame(frame, score, 0.5);
            assert_eq!(done, control.push_frame(frame, score, 0.5));
            assert!(preview.resumed.is_cancelled());
            if let Some(next) = cap.preview_at_pause() {
                assert!(!next.resumed.is_cancelled());
                assert!(next.samples.len() > preview.samples.len());
                assert!(replacement.replace(next).is_none());
            }
            if done {
                break;
            }
        }
        assert!(cap.reached_silence());
        assert!(replacement.unwrap().resumed.is_cancelled());
        assert_eq!(
            cap.into_command_samples_and_score(),
            control.into_command_samples_and_score()
        );
    }

    #[test]
    fn wake_command_capture_adaptive_silence_stretches_on_mid_sentence_pause() {
        let cfg = WakeConfig::default();
        assert_eq!(cfg.trailing_silence_ms, 950);

        let mut cap = WakeCommandCapture::start(vec![42i16; 16_000], 0.93, &cfg);
        for _ in 0..WAKE_TAIL_GRACE_FRAMES {
            assert!(!cap.push_frame(&[0i16; VAD_FRAME_SAMPLES], 0.05, 0.5));
        }
        // User speaks first clause (10 frames = 320 ms).
        for _ in 0..10 {
            assert!(!cap.push_frame(&[300i16; VAD_FRAME_SAMPLES], 0.92, 0.5));
        }
        assert!(cap.has_post_wake_speech());
        assert_eq!(cap.required_silence_ms(), 950);

        // User pauses 320 ms (10 silent frames >= 250 ms) mid-sentence to think, then resumes!
        for _ in 0..10 {
            assert!(!cap.push_frame(&[0i16; VAD_FRAME_SAMPLES], 0.04, 0.5));
        }
        for _ in 0..6 {
            assert!(!cap.push_frame(&[320i16; VAD_FRAME_SAMPLES], 0.94, 0.5));
        }
        // Adaptive silence patience MUST stretch from 950 ms -> 1400 ms (+450 ms)!
        assert_eq!(cap.required_silence_ms(), 1_400);

        // 1400 ms ceiling (44 frames) + 2 hangover frames = 46 silent frames to endpoint!
        let mut ended_at = None;
        for i in 1..=55 {
            if cap.push_frame(&[0i16; VAD_FRAME_SAMPLES], 0.04, 0.5) {
                ended_at = Some(i);
                break;
            }
        }
        assert_eq!(ended_at, Some(46));
    }
}
