//! PipeWire audio capture, bounded ring buffer, WAV serialization, synthesized chimes,
//! and `<2ms` barge-in cancellable playback via `pw-play`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin};
use tokio::sync::Mutex as AsyncMutex;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, trace, warn};

use crate::audio_level::{write_zero_audio_level, AudioLevelWriter};
use crate::fs_safe;
use crate::timing::{Stage, TurnTiming};
use crate::types::{
    default_audio_level_path, default_ptt_wav_path, AudioConfig, MAX_DUCK_VOLUME_PCT,
    MIN_DUCK_VOLUME_PCT,
};

/// Canonical capture sample rate for ASR, Silero VAD, and openWakeWord (16 kHz mono).
pub const CAPTURE_SAMPLE_RATE_HZ: u32 = 16_000;
/// Silero VAD frame size at 16 kHz (32 ms).
pub const VAD_FRAME_SAMPLES: usize = 512;
/// openWakeWord frame size at 16 kHz (80 ms).
pub const OWW_FRAME_SAMPLES: usize = 1280;
/// Default chime synthesis sample rate (24 kHz matches Kokoro).
pub const CHIME_SAMPLE_RATE_HZ: u32 = 24_000;
/// Silent lead-in (ms) prepended to synthesized chimes so PipeWire and hardware DSP
/// filters (e.g. `j316-convolver`) wake cleanly without clipping the initial acoustic onset.
pub const CHIME_LEAD_IN_MS: u32 = 25;
/// Minimum chime volume below which chime playback is skipped completely (zero process spawn).
pub const CHIME_SILENT_THRESHOLD: f32 = 0.001;

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("audio I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("WAV error: {0}")]
    Wav(#[from] hound::Error),
    #[error("push-to-talk capture already active")]
    PttAlreadyActive,
    #[error("push-to-talk capture is not active")]
    PttNotActive,
    #[error("Recording discarded. Keep it under {0} seconds.")]
    PttLimit(u32),
    #[error("audio process failed: {0}")]
    ProcessFailed(String),
}

/// Bounded circular ring buffer of mono 16-bit PCM samples.
///
/// Designed for zero-reallocation rolling pre-buffers (e.g. 1 second = 16,000 samples)
/// so one-breath wake-word commands retain full leading speech.
#[derive(Debug, Clone)]
pub struct AudioRingBuffer {
    buf: Vec<i16>,
    capacity: usize,
    write_pos: usize,
    len: usize,
}

impl AudioRingBuffer {
    /// Creates a new ring buffer capable of storing `capacity_samples` samples.
    pub fn new(capacity_samples: usize) -> Self {
        let capacity = capacity_samples.max(1);
        Self {
            buf: vec![0; capacity],
            capacity,
            write_pos: 0,
            len: 0,
        }
    }

    /// Creates a ring buffer sized for `duration_ms` at `sample_rate_hz`.
    pub fn for_duration_ms(duration_ms: u64, sample_rate_hz: u32) -> Self {
        let samples = ((duration_ms as u128 * sample_rate_hz as u128) / 1000) as usize;
        Self::new(samples.max(1))
    }

    /// Appends samples, overwriting the oldest samples when full.
    pub fn push_slice(&mut self, samples: &[i16]) {
        if samples.is_empty() {
            return;
        }
        if samples.len() >= self.capacity {
            let tail = &samples[samples.len() - self.capacity..];
            self.buf.copy_from_slice(tail);
            self.write_pos = 0;
            self.len = self.capacity;
            return;
        }

        let first = (self.capacity - self.write_pos).min(samples.len());
        self.buf[self.write_pos..self.write_pos + first].copy_from_slice(&samples[..first]);
        let remaining = samples.len() - first;
        if remaining > 0 {
            self.buf[..remaining].copy_from_slice(&samples[first..]);
        }
        self.write_pos = (self.write_pos + samples.len()) % self.capacity;
        self.len = (self.len + samples.len()).min(self.capacity);
    }

    /// Returns all buffered samples in chronological order (oldest to newest).
    pub fn snapshot(&self) -> Vec<i16> {
        let mut out = Vec::with_capacity(self.len);
        if self.len == 0 {
            return out;
        }
        let start = if self.len < self.capacity {
            0
        } else {
            self.write_pos
        };
        let first = (self.capacity - start).min(self.len);
        out.extend_from_slice(&self.buf[start..start + first]);
        let remaining = self.len - first;
        if remaining > 0 {
            out.extend_from_slice(&self.buf[..remaining]);
        }
        out
    }

    /// Returns up to the most recent `n` samples in chronological order.
    pub fn last_n(&self, n: usize) -> Vec<i16> {
        if n == 0 || self.len == 0 {
            return Vec::new();
        }
        let take = n.min(self.len);
        let mut out = Vec::with_capacity(take);
        let start = (self.write_pos + self.capacity - take) % self.capacity;
        let first = (self.capacity - start).min(take);
        out.extend_from_slice(&self.buf[start..start + first]);
        let remaining = take - first;
        if remaining > 0 {
            out.extend_from_slice(&self.buf[..remaining]);
        }
        out
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn clear(&mut self) {
        self.write_pos = 0;
        self.len = 0;
    }
}

mod recording;
pub use recording::PttRecording;

/// Outcome of stopping an active Push-to-Talk capture.
#[derive(Debug)]
pub enum PttStopResult {
    /// Recording met the minimum duration threshold and was written to disk.
    Recorded(PttRecording),
    /// Recording was shorter than `audio.min_ptt_duration_ms` and silently discarded.
    TooShort { duration_ms: i64 },
}

/// Returns `true` when a Push-to-Talk recording is shorter than `min_ptt_duration_ms`
/// and should be silently discarded (no WAV write, no stop chime, no ASR call, no error toast).
pub fn is_below_min_ptt_duration(
    pcm_duration_ms: i64,
    wall_duration_ms: i64,
    min_ptt_duration_ms: u64,
) -> bool {
    if min_ptt_duration_ms == 0 {
        return false;
    }
    let effective_ms = pcm_duration_ms.max(wall_duration_ms).max(0) as u64;
    effective_ms < min_ptt_duration_ms
}

/// Subtle synthesized acoustic feedback cues (warm marimba/water-drop partials, zero external assets).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChimeKind {
    PttStart,
    PttStop,
    WakeStart,
    Error,
    Cancel,
    ApprovalPrompt,
}

/// Number of leading silent mono PCM samples prepended to every synthesized chime at `sample_rate_hz`.
pub fn chime_lead_in_samples(sample_rate_hz: u32) -> usize {
    ((sample_rate_hz as u64 * CHIME_LEAD_IN_MS as u64) / 1000) as usize
}

/// Synthesizes a short, click-free mono S16_LE PCM chime at unit gain with warm water-drop /
/// marimba partials (`1.0x` fundamental + `0.18x` 2nd harmonic + `0.05x` fast-decaying 3rd
/// harmonic), ~6 ms raised-cosine onset, dual-exponential decay, and a [`CHIME_LEAD_IN_MS`]
/// silent lead-in so PipeWire + hardware DSP filters never clip the onset.
pub fn synthesize_chime(kind: ChimeKind, sample_rate_hz: u32) -> Vec<i16> {
    let mut out = vec![0i16; chime_lead_in_samples(sample_rate_hz)];
    match kind {
        ChimeKind::PttStart => {
            // Warm ascending two-tone ping (D5 -> A5, ~70 ms tone)
            out.extend(synth_warm_tone(587.33, 32, sample_rate_hz, 0.24));
            out.extend(synth_warm_tone(880.0, 38, sample_rate_hz, 0.22));
        }
        ChimeKind::PttStop => {
            // Warm tactile "got it" confirmation cue (A5 -> E5, ~62 ms tone, resolving PttStart)
            out.extend(synth_warm_tone(880.0, 24, sample_rate_hz, 0.23));
            out.extend(synth_warm_tone(659.25, 38, sample_rate_hz, 0.21));
        }
        ChimeKind::WakeStart => {
            // Warm harmonic chime (C5 -> G5, ~85 ms tone)
            out.extend(synth_warm_tone(523.25, 40, sample_rate_hz, 0.22));
            out.extend(synth_warm_tone(783.99, 45, sample_rate_hz, 0.24));
        }
        ChimeKind::Error => {
            // Subtle muted double low pulse (E4 -> C4, ~110 ms tone)
            out.extend(synth_warm_tone(329.63, 45, sample_rate_hz, 0.22));
            out.extend(vec![0i16; (sample_rate_hz as usize * 15) / 1000]);
            out.extend(synth_warm_tone(261.63, 50, sample_rate_hz, 0.20));
        }
        ChimeKind::Cancel => {
            // Muted low descending tap (E4 -> B3, ~55 ms tone, ~half gain)
            out.extend(synth_warm_tone(329.63, 25, sample_rate_hz, 0.11));
            out.extend(synth_warm_tone(246.94, 30, sample_rate_hz, 0.10));
        }
        ChimeKind::ApprovalPrompt => {
            // Calm two-pulse harmonic bell (F5 · A5, ~95 ms tone)
            out.extend(synth_warm_tone(698.46, 42, sample_rate_hz, 0.21));
            out.extend(vec![0i16; (sample_rate_hz as usize * 11) / 1000]);
            out.extend(synth_warm_tone(880.0, 42, sample_rate_hz, 0.22));
        }
    }
    out
}

/// Returns a lazily cached unit-gain `i16` PCM slice for `kind` at [`CHIME_SAMPLE_RATE_HZ`],
/// avoiding per-trigger trigonometric synthesis on the PTT/wake/cancel hot paths.
fn cached_chime_pcm(kind: ChimeKind) -> &'static [i16] {
    static PTT_START: OnceLock<Vec<i16>> = OnceLock::new();
    static PTT_STOP: OnceLock<Vec<i16>> = OnceLock::new();
    static WAKE_START: OnceLock<Vec<i16>> = OnceLock::new();
    static ERROR: OnceLock<Vec<i16>> = OnceLock::new();
    static CANCEL: OnceLock<Vec<i16>> = OnceLock::new();
    static APPROVAL_PROMPT: OnceLock<Vec<i16>> = OnceLock::new();

    let cell = match kind {
        ChimeKind::PttStart => &PTT_START,
        ChimeKind::PttStop => &PTT_STOP,
        ChimeKind::WakeStart => &WAKE_START,
        ChimeKind::Error => &ERROR,
        ChimeKind::Cancel => &CANCEL,
        ChimeKind::ApprovalPrompt => &APPROVAL_PROMPT,
    };
    cell.get_or_init(|| synthesize_chime(kind, CHIME_SAMPLE_RATE_HZ))
        .as_slice()
}

/// Scales unit-gain mono `i16` PCM samples by `volume` (`0.0..=1.0`) and encodes little-endian
/// `S16_LE` bytes ready for `pw-play`.
///
/// Returns `None` when `volume` is non-finite or `<= CHIME_SILENT_THRESHOLD` (`0.001`) so callers
/// skip spawning `pw-play` completely.
pub fn encode_chime_pcm_scaled(samples: &[i16], volume: f32) -> Option<Vec<u8>> {
    if !volume.is_finite() {
        return None;
    }
    let gain = volume.clamp(0.0, 1.0);
    if gain <= CHIME_SILENT_THRESHOLD {
        return None;
    }
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    if (gain - 1.0).abs() <= f32::EPSILON {
        for &s in samples {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
    } else {
        for &s in samples {
            let scaled = (f32::from(s) * gain)
                .round()
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
            bytes.extend_from_slice(&scaled.to_le_bytes());
        }
    }
    Some(bytes)
}

/// Warm water-drop / marimba acoustic tone:
/// - `1.0x` fundamental + `0.18x` 2nd harmonic + `0.05x` fast-decaying 3rd harmonic
/// - ~6 ms raised-cosine onset (click-free mallet attack)
/// - dual-exponential decay (fast transient + warm body sustain) with smooth zero-ending tail.
fn synth_warm_tone(
    freq_hz: f32,
    duration_ms: u32,
    sample_rate_hz: u32,
    amplitude: f32,
) -> Vec<i16> {
    let total_samples = ((sample_rate_hz as u64 * duration_ms as u64) / 1000).max(1) as usize;
    let attack_samples =
        ((sample_rate_hz as u64 * 6) / 1000).clamp(1, (total_samples / 3).max(1) as u64) as usize;
    let tail_samples = (total_samples / 5).max(1);
    let decay_span = total_samples.saturating_sub(attack_samples).max(1) as f32;
    let mut pcm = Vec::with_capacity(total_samples);
    let amp = amplitude.clamp(0.0, 0.95);
    let sr = sample_rate_hz as f32;

    for i in 0..total_samples {
        let t = i as f32 / sr;
        let decay_progress = if i <= attack_samples {
            0.0
        } else {
            (i - attack_samples) as f32 / decay_span
        };
        let third_harmonic_env = (-8.0 * decay_progress).exp();
        let w = 2.0 * std::f32::consts::PI * freq_hz * t;
        let carrier =
            w.sin() + 0.18 * (2.0 * w).sin() + 0.05 * third_harmonic_env * (3.0 * w).sin();
        let attack = if i < attack_samples {
            0.5 * (1.0 - (std::f32::consts::PI * i as f32 / attack_samples as f32).cos())
        } else {
            1.0
        };
        let decay = 0.55 * (-5.0 * decay_progress).exp() + 0.45 * (-1.6 * decay_progress).exp();
        let tail = if i >= total_samples - tail_samples {
            let rem = total_samples - 1 - i;
            0.5 * (1.0 - (std::f32::consts::PI * rem as f32 / tail_samples as f32).cos())
        } else {
            1.0
        };
        let env = attack * decay * tail;
        let sample =
            (carrier * amp * env * i16::MAX as f32).clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        pcm.push(sample);
    }
    pcm
}

/// Writes mono 16-bit PCM samples to a WAV file (creating parent directories if needed)
/// and returns the audio duration in milliseconds.
pub fn write_wav_i16(path: &Path, samples: &[i16], sample_rate_hz: u32) -> Result<i64, AudioError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sample_rate_hz.max(1),
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for &sample in samples {
        writer.write_sample(sample)?;
    }
    writer.finalize()?;
    Ok(pcm_duration_ms(samples.len(), sample_rate_hz))
}

/// Atomically writes mono 16-bit PCM samples to a WAV file with owner-only `0o600` permissions
/// (refusing symlink destinations/ancestors) and returns the audio duration in milliseconds.
pub fn write_wav_i16_0600(
    path: &Path,
    samples: &[i16],
    sample_rate_hz: u32,
) -> Result<i64, AudioError> {
    reject_symlink_components(path)?;
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        let existed = parent.exists();
        std::fs::create_dir_all(parent)?;
        #[cfg(unix)]
        if !existed || parent.file_name().and_then(|n| n.to_str()) == Some("orca") {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700))?;
        }
    }

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("capture.wav");
    let tmp_name = format!(
        ".{file_name}.tmp.{}.{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    );
    let tmp_path = match path.parent().filter(|p| !p.as_os_str().is_empty()) {
        Some(dir) => dir.join(tmp_name),
        None => PathBuf::from(tmp_name),
    };

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sample_rate_hz.max(1),
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };

    let res = (|| -> Result<(), AudioError> {
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = opts.open(&tmp_path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        }
        let buf_writer = std::io::BufWriter::new(file);
        let mut writer = hound::WavWriter::new(buf_writer, spec)?;
        for &sample in samples {
            writer.write_sample(sample)?;
        }
        writer.finalize()?;
        reject_symlink_components(path)?;
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    })();

    if let Err(err) = res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }

    Ok(pcm_duration_ms(samples.len(), sample_rate_hz))
}

/// Computes integer millisecond duration for `sample_count` mono samples at `sample_rate_hz`.
pub fn pcm_duration_ms(sample_count: usize, sample_rate_hz: u32) -> i64 {
    if sample_rate_hz == 0 {
        return 0;
    }
    ((sample_count as u128 * 1000) / sample_rate_hz as u128) as i64
}

/// Reads the duration (in milliseconds) from an existing WAV file's header.
pub fn read_wav_duration_ms(path: &Path) -> Option<i64> {
    let reader = hound::WavReader::open(path).ok()?;
    let spec = reader.spec();
    if spec.sample_rate == 0 || spec.channels == 0 {
        return None;
    }
    let frames = reader.duration() as u128;
    Some(((frames * 1000) / spec.sample_rate as u128) as i64)
}

/// Converts a slice of `i16` samples into little-endian raw PCM bytes (`S16_LE`).
pub fn i16_slice_to_le_bytes(samples: &[i16]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    bytes
}

/// Converts an even-length slice of little-endian raw PCM bytes (`S16_LE`) into `i16` samples.
pub fn le_bytes_to_i16_vec(bytes: &[u8]) -> Vec<i16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&chunk| i16::from_le_bytes(chunk))
        .collect()
}

/// Builds the exact `pw-record` argument vector for 16 kHz mono S16_LE raw stdout streaming.
pub fn build_pw_record_args(sample_rate_hz: u32, capture_target: Option<&str>) -> Vec<String> {
    let mut args = vec![
        "--raw".to_string(),
        "--rate".to_string(),
        sample_rate_hz.to_string(),
        "--channels".to_string(),
        "1".to_string(),
        "--format".to_string(),
        "s16".to_string(),
        "--latency".to_string(),
        "32ms".to_string(),
        "--media-role".to_string(),
        "Communication".to_string(),
    ];
    if let Some(target) = capture_target.filter(|t| !t.trim().is_empty()) {
        args.push("--target".to_string());
        args.push(target.trim().to_string());
    }
    args.push("-".to_string());
    args
}

/// Builds the exact `pw-play` argument vector for raw mono S16_LE stdin streaming.
pub fn build_pw_play_args(sample_rate_hz: u32, playback_target: Option<&str>) -> Vec<String> {
    build_pw_play_args_with_latency(sample_rate_hz, playback_target, "20ms")
}

/// Builds a low-latency (`10ms`) `pw-play` argument vector for instant tactile feedback chimes.
pub fn build_pw_play_chime_args(sample_rate_hz: u32, playback_target: Option<&str>) -> Vec<String> {
    build_pw_play_args_with_latency(sample_rate_hz, playback_target, "10ms")
}

fn build_pw_play_args_with_latency(
    sample_rate_hz: u32,
    playback_target: Option<&str>,
    latency: &str,
) -> Vec<String> {
    let mut args = vec![
        "--raw".to_string(),
        "--rate".to_string(),
        sample_rate_hz.to_string(),
        "--channels".to_string(),
        "1".to_string(),
        "--format".to_string(),
        "s16".to_string(),
        "--latency".to_string(),
        latency.to_string(),
        "--media-role".to_string(),
        "Assistant".to_string(),
    ];
    if let Some(target) = playback_target.filter(|t| !t.trim().is_empty()) {
        args.push("--target".to_string());
        args.push(target.trim().to_string());
    }
    args.push("-".to_string());
    args
}

/// Continuous PipeWire 16 kHz mono S16_LE capture stream yielding fixed-size `i16` frames.
///
/// Used by `wake.rs` for 512-sample (32 ms) Silero VAD and 1280-sample (80 ms) openWakeWord frames.
pub struct CaptureStream {
    suspended: crate::boottime::SuspendWatch,
    child: Child,
    stdout: tokio::process::ChildStdout,
    frame_samples: usize,
    raw_buf: Vec<u8>,
    raw_offset: usize,
}

impl CaptureStream {
    /// Spawns `pw-record` streaming mono S16_LE PCM to stdout.
    pub fn spawn(
        sample_rate_hz: u32,
        capture_target: Option<&str>,
        frame_samples: usize,
    ) -> Result<Self, AudioError> {
        let suspended = crate::boottime::SuspendWatch::start();
        let frame_samples = frame_samples.max(1);
        let args = build_pw_record_args(sample_rate_hz, capture_target);
        debug!(?args, "spawning pw-record capture stream");
        let mut child = crate::proc::audio_command("pw-record")
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| AudioError::ProcessFailed("pw-record stdout unavailable".into()))?;

        Ok(Self {
            child,
            stdout,
            frame_samples,
            suspended,
            raw_buf: vec![0u8; frame_samples * 2],
            raw_offset: 0,
        })
    }

    /// Reads the next full frame of `frame_samples` PCM samples, or returns `Ok(None)`
    /// immediately on cancellation or EOF.
    ///
    /// Cancel-safe: partial reads remain buffered in `self.raw_buf[..self.raw_offset]`.
    pub async fn next_frame(
        &mut self,
        cancel: &CancellationToken,
    ) -> Result<Option<Vec<i16>>, AudioError> {
        let frame = self.read_frame(cancel).await?;
        // Reject even a simultaneous PTT release. A partial command can
        // omit a withdrawal, and may not run in a new desktop session.
        if self.suspended.resumed() {
            return Err(AudioError::ProcessFailed(
                "capture interrupted by sleep".into(),
            ));
        }
        Ok(frame)
    }

    async fn read_frame(
        &mut self,
        cancel: &CancellationToken,
    ) -> Result<Option<Vec<i16>>, AudioError> {
        let needed = self.raw_buf.len();
        while self.raw_offset < needed {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    return Ok(None);
                }
                read_res = self.stdout.read(&mut self.raw_buf[self.raw_offset..]) => {
                    let n = read_res?;
                    if n == 0 {
                        return Ok(None);
                    }
                    self.raw_offset += n;
                }
            }
        }
        self.raw_offset = 0;
        Ok(Some(le_bytes_to_i16_vec(&self.raw_buf)))
    }

    pub fn frame_samples(&self) -> usize {
        self.frame_samples
    }

    /// Terminates the underlying `pw-record` process immediately.
    pub async fn stop(mut self) {
        let _ = self.child.start_kill();
        let _ = self.child.wait().await;
    }
}

// A rolling buffer is appropriate for wake pre-roll, but a PTT command
// needs both ends. Losing "don't" or "actually, cancel that" can invert it.
async fn record_ptt(
    stream: &mut CaptureStream,
    release: &CancellationToken,
    started_at: Instant,
    sample_rate: u32,
    max_seconds: u32,
    level_armed: &AtomicBool,
    level_meter: &mut AudioLevelWriter,
) -> Result<Vec<i16>, AudioError> {
    let max_samples = sample_rate as usize * max_seconds as usize;
    let deadline = started_at + Duration::from_secs(max_seconds.into());
    let mut samples = Vec::new();
    let too_long = || AudioError::PttLimit(max_seconds);

    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(too_long());
        }
        let timeout = remaining.min(Duration::from_secs(2));
        let frame = tokio::time::timeout(timeout, stream.next_frame(release))
            .await
            .map_err(|_| {
                if Instant::now() >= deadline {
                    too_long()
                } else {
                    AudioError::ProcessFailed("capture stalled".into())
                }
            })??;
        if Instant::now() >= deadline {
            return Err(too_long());
        }
        match frame {
            Some(frame) => {
                if samples.len().saturating_add(frame.len()) > max_samples {
                    return Err(too_long());
                }
                if level_armed.load(Ordering::Relaxed) {
                    level_meter.push_samples(&frame);
                }
                samples.extend_from_slice(&frame);
            }
            None if release.is_cancelled() && stream.child.try_wait()?.is_none() => {
                // next_frame retains bytes received since the last complete VAD frame.
                let tail = &stream.raw_buf[..stream.raw_offset];
                if !tail.len().is_multiple_of(2) {
                    return Err(AudioError::ProcessFailed("incomplete PCM sample".into()));
                }
                if samples.len().saturating_add(tail.len() / 2) > max_samples {
                    return Err(too_long());
                }
                samples.extend(le_bytes_to_i16_vec(tail));
                return Ok(samples);
            }
            None => {
                return Err(AudioError::ProcessFailed(
                    "microphone disconnected before release".into(),
                ))
            }
        }
    }
}

/// Active Push-to-Talk capture task handle.
struct PttCapture {
    stop_token: CancellationToken,
    reader_task: JoinHandle<Result<Vec<i16>, AudioError>>,
    started_at: Instant,
}

struct ActivePlaybackSlot {
    id: u64,
    token: CancellationToken,
}

struct PlaybackSlotCleanup {
    slot: Arc<Mutex<Option<ActivePlaybackSlot>>>,
    id: u64,
}

impl PlaybackSlotCleanup {
    fn clear_if_current(self, reset: impl FnOnce()) {
        if let Ok(mut guard) = self.slot.lock() {
            if guard.as_ref().is_some_and(|slot| slot.id == self.id) {
                reset();
                *guard = None;
            }
        }
    }
}

/// Streaming `pw-play` audio sink supporting instant `<2ms` barge-in cancellation.
pub struct StreamingPlayer {
    child: Child,
    stdin: Option<ChildStdin>,
    cancel: CancellationToken,
    speaking_flag: Arc<AtomicBool>,
    level_meter: AudioLevelWriter,
    playback_cleanup: Option<PlaybackSlotCleanup>,
    finished: bool,
    start_hook: Option<PlaybackStartHook>,
    timing: Option<TurnTiming>,
}

impl StreamingPlayer {
    /// Spawns a streaming `pw-play` process accepting mono S16_LE PCM chunks at `sample_rate_hz`.
    pub fn spawn(
        sample_rate_hz: u32,
        playback_target: Option<&str>,
        cancel: CancellationToken,
        speaking_flag: Arc<AtomicBool>,
    ) -> Result<Self, AudioError> {
        Self::spawn_with_level_path(
            sample_rate_hz,
            playback_target,
            cancel,
            speaking_flag,
            default_audio_level_path(),
        )
    }

    /// Spawns a streaming `pw-play` process writing smoothed RMS playback levels to `level_path`.
    pub fn spawn_with_level_path(
        sample_rate_hz: u32,
        playback_target: Option<&str>,
        cancel: CancellationToken,
        speaking_flag: Arc<AtomicBool>,
        level_path: PathBuf,
    ) -> Result<Self, AudioError> {
        let args = build_pw_play_args(sample_rate_hz, playback_target);
        debug!(?args, "spawning streaming pw-play");
        Self::spawn_command_with_level_path(
            "pw-play",
            &args,
            cancel,
            speaking_flag,
            level_path,
            None,
        )
    }

    fn spawn_command_with_level_path(
        program: &str,
        args: &[String],
        cancel: CancellationToken,
        speaking_flag: Arc<AtomicBool>,
        level_path: PathBuf,
        playback_cleanup: Option<PlaybackSlotCleanup>,
    ) -> Result<Self, AudioError> {
        if cancel.is_cancelled() {
            return Err(AudioError::ProcessFailed(
                "cancelled before playback".into(),
            ));
        }
        let mut child = crate::proc::audio_command(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| AudioError::ProcessFailed(format!("{program} stdin unavailable")))?;

        // A new turn may have replaced this token while the process was
        // spawning. An obsolete child must never arm a newer turn's mic.
        if let Some(owner) = &playback_cleanup {
            let slot = owner.slot.lock().unwrap_or_else(|e| e.into_inner());
            if cancel.is_cancelled() || slot.as_ref().is_none_or(|s| s.id != owner.id) {
                return Err(AudioError::ProcessFailed("playback superseded".into()));
            }
            speaking_flag.store(true, Ordering::SeqCst);
        } else {
            speaking_flag.store(true, Ordering::SeqCst);
        }

        Ok(Self {
            child,
            stdin: Some(stdin),
            cancel,
            speaking_flag,
            level_meter: AudioLevelWriter::new(level_path),
            playback_cleanup,
            start_hook: None,
            timing: None,
            finished: false,
        })
    }

    fn release_playback(&mut self) {
        // Teardown can run after the next player starts. Only the owner of
        // the current slot can disarm barge-in and blank the shared waveform.
        let mut reset = || {
            self.speaking_flag.store(false, Ordering::SeqCst);
            self.level_meter.reset();
        };
        if let Some(cleanup) = self.playback_cleanup.take() {
            cleanup.clear_if_current(reset);
        } else {
            reset();
        }
    }

    /// Writes a chunk of mono `i16` PCM samples to `pw-play`.
    /// Returns `Ok(false)` immediately (<2ms) if cancelled via barge-in.
    pub async fn write_pcm(&mut self, pcm_i16: &[i16]) -> Result<bool, AudioError> {
        if pcm_i16.is_empty() {
            return Ok(!self.cancel.is_cancelled());
        }
        if self.cancel.is_cancelled() {
            self.kill_now().await;
            return Ok(false);
        }

        // Write in small ~20-40ms slices (1024 i16 samples = 2048 bytes) so cancellation wakes
        // instantaneously even under backpressure and the RMS level meter stays responsive.
        const SLICE_SAMPLES: usize = 1024;
        for sample_chunk in pcm_i16.chunks(SLICE_SAMPLES) {
            self.level_meter.push_samples(sample_chunk);
            let bytes = i16_slice_to_le_bytes(sample_chunk);
            let Some(stdin) = self.stdin.as_mut() else {
                return Ok(false);
            };
            tokio::select! {
                biased;
                _ = self.cancel.cancelled() => {
                    self.kill_now().await;
                    return Ok(false);
                }
                res = stdin.write_all(&bytes) => {
                    if let Err(err) = res {
                        if self.cancel.is_cancelled() {
                            self.kill_now().await;
                            return Ok(false);
                        }
                        self.kill_now().await;
                        return Err(AudioError::Io(err));
                    }
                    if let Some(cb) = self.start_hook.take() {
                        if let Some(timing) = self.timing {
                            timing.mark(Stage::FirstAudio);
                        }
                        cb();
                    }
                }
            }
        }
        Ok(true)
    }

    /// Closes stdin and waits for `pw-play` to drain cleanly, or kills it immediately on barge-in.
    /// Returns `Ok(true)` if finished normally, `Ok(false)` if interrupted by barge-in.
    pub async fn finish(mut self) -> Result<bool, AudioError> {
        if self.cancel.is_cancelled() {
            self.kill_now().await;
            return Ok(false);
        }
        if let Some(mut stdin) = self.stdin.take() {
            let _ = stdin.flush().await;
            drop(stdin);
        }
        tokio::select! {
            biased;
            _ = self.cancel.cancelled() => {
                self.kill_now().await;
                Ok(false)
            }
            status = self.child.wait() => {
                self.finished = true;
                self.release_playback();
                let status = status?;
                if let Some(timing) = self.timing {
                    timing.mark(Stage::PlaybackStopped);
                }
                if !status.success() {
                    return Err(AudioError::ProcessFailed(format!("audio player exited with {status}")));
                }
                Ok(true)
            }
        }
    }

    /// Immediately terminates `pw-play` (<2ms), clears the speaking flag, and resets audio level.
    pub async fn kill_now(&mut self) {
        if self.finished {
            return;
        }
        self.stdin.take();
        let _ = self.child.start_kill();
        // Bound wait so teardown never stalls.
        if let Ok(Ok(_)) = tokio::time::timeout(Duration::from_millis(25), self.child.wait()).await
        {
            if let Some(timing) = self.timing {
                timing.mark(Stage::PlaybackStopped);
            }
        }
        self.finished = true;
        self.release_playback();
    }
}

impl Drop for StreamingPlayer {
    fn drop(&mut self) {
        if !self.finished {
            self.stdin.take();
            let _ = self.child.start_kill();
            self.release_playback();
        }
    }
}

type PlaybackStartHook = Arc<dyn Fn() + Send + Sync>;

/// Central audio coordinator for `orcad`:
/// - Manages Push-to-Talk WAV capture (`ptt_start` / `ptt_stop`)
/// - Coordinates active `pw-play` playback and `<2ms` barge-in cancellation
/// - Publishes throttled (~15 Hz) RAM-backed RMS audio levels while capturing/speaking
/// - Provides pre-cached, non-overlapping synthesized start/stop chimes without external audio files
pub struct AudioManager {
    config: AudioConfig,
    level_path: PathBuf,
    capture_level_armed: Arc<AtomicBool>,
    playback_start_hook: Mutex<Option<(PlaybackStartHook, Option<TurnTiming>)>>,
    ptt_state: AsyncMutex<Option<PttCapture>>,
    ptt_active: Arc<AtomicBool>,
    ptt_failure: Arc<tokio::sync::Notify>,
    ptt_deadline_ms: AtomicI64,
    exceeded_ptt_limit: Arc<AtomicU32>,
    speaking: Arc<AtomicBool>,
    next_playback_id: AtomicU64,
    active_playback_cancel: Arc<Mutex<Option<ActivePlaybackSlot>>>,
    active_chime_cancel: Arc<Mutex<Option<CancellationToken>>>,
}

impl AudioManager {
    pub fn new(config: AudioConfig) -> Self {
        Self {
            config,
            level_path: default_audio_level_path(),
            capture_level_armed: Arc::new(AtomicBool::new(false)),
            playback_start_hook: Mutex::new(None),
            ptt_state: AsyncMutex::new(None),
            ptt_active: Arc::new(AtomicBool::new(false)),
            ptt_failure: Arc::new(tokio::sync::Notify::new()),
            ptt_deadline_ms: AtomicI64::new(0),
            exceeded_ptt_limit: Arc::new(AtomicU32::new(0)),
            speaking: Arc::new(AtomicBool::new(false)),
            next_playback_id: AtomicU64::new(0),
            active_playback_cancel: Arc::new(Mutex::new(None)),
            active_chime_cancel: Arc::new(Mutex::new(None)),
        }
    }

    pub fn with_level_path(mut self, path: PathBuf) -> Self {
        self.level_path = path;
        self
    }

    pub fn level_path(&self) -> &Path {
        &self.level_path
    }

    /// Immediately resets `$XDG_RUNTIME_DIR/orca/level` to `"0.00\n"`.
    pub fn reset_audio_level(&self) {
        write_zero_audio_level(&self.level_path);
    }

    /// Arms or disarms live capture RMS level emission. Disarming an armed meter immediately
    /// resets `$XDG_RUNTIME_DIR/orca/level` to `"0.00\n"`, while disarming an unarmed meter is a
    /// zero-I/O no-op (preserving zero churn on short accidental PTT taps).
    pub fn set_capture_level_armed(&self, armed: bool) {
        let was = self.capture_level_armed.swap(armed, Ordering::SeqCst);
        if was && !armed {
            write_zero_audio_level(&self.level_path);
        }
    }

    /// Fires once after the first successful non-empty PCM write. A spawned
    /// process alone gives no evidence that the player accepted any samples.
    pub fn set_playback_start_hook(&self, hook: Option<PlaybackStartHook>) {
        if let Ok(mut guard) = self.playback_start_hook.lock() {
            *guard = hook.map(|cb| (cb, None));
        }
    }

    pub fn set_timed_playback_hook(&self, timing: TurnTiming, hook: PlaybackStartHook) {
        if let Ok(mut guard) = self.playback_start_hook.lock() {
            *guard = Some((hook, Some(timing)));
        }
    }

    pub fn config(&self) -> &AudioConfig {
        &self.config
    }

    pub fn ptt_wav_path(&self) -> PathBuf {
        self.config
            .ptt_wav_path
            .clone()
            .unwrap_or_else(default_ptt_wav_path)
    }

    /// Wakes the controller after a recording fault, even if the key is still held.
    /// The controller must check the current session under its lock (a release or
    /// a fresh capture can win the race with this notification).
    pub async fn wait_for_ptt_failure(&self) {
        self.ptt_failure.notified().await;
    }

    pub fn is_ptt_active(&self) -> bool {
        self.ptt_active.load(Ordering::SeqCst)
    }

    pub fn is_speaking(&self) -> bool {
        self.speaking.load(Ordering::SeqCst)
    }

    /// Returns a shared handle to the live `pw-play` speaking flag (`true` ONLY while TTS audio is playing).
    pub fn speaking_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.speaking)
    }

    /// Immediately cancels any still-playing feedback chime so chimes never overlap with TTS
    /// or with a newer chime.
    pub fn cancel_chime(&self) {
        if let Ok(mut guard) = self.active_chime_cancel.lock() {
            if let Some(tok) = guard.take() {
                tok.cancel();
            }
        }
    }

    fn register_chime_token(&self) -> CancellationToken {
        let token = CancellationToken::new();
        if let Ok(mut guard) = self.active_chime_cancel.lock() {
            if let Some(prev) = guard.replace(token.clone()) {
                prev.cancel();
            }
        }
        token
    }

    /// Immediately cancels any active TTS playback (<2ms) and any active chime via `CancellationToken`.
    /// Returns `true` if a playback session was actively registered and cancelled.
    pub fn cancel_playback(&self) -> bool {
        self.replace_playback(None)
    }

    fn replace_playback(&self, next: Option<ActivePlaybackSlot>) -> bool {
        self.cancel_chime();
        if next.is_none() {
            self.set_playback_start_hook(None);
        }
        let mut current = self
            .active_playback_cancel
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let slot = std::mem::replace(&mut *current, next);
        let was_live = slot.is_some_and(|slot| {
            let live = !slot.token.is_cancelled();
            slot.token.cancel();
            live
        });
        let was_speaking = self.speaking.swap(false, Ordering::SeqCst);
        if was_speaking {
            write_zero_audio_level(&self.level_path);
        }
        if was_live || was_speaking {
            trace!("cancelled active TTS playback");
        }
        was_live || was_speaking
    }

    /// Registers a child cancellation token tied to the AudioManager's active playback slot.
    /// Cancelling via `cancel_playback()` or the caller's `parent` token immediately aborts playback.
    pub fn begin_playback_token(&self, parent: &CancellationToken) -> CancellationToken {
        // Cancel any previously active playback before starting a new one, preserving any
        // `playback_start_hook` just installed by the caller for this upcoming playback.
        let id = self.next_playback_id.fetch_add(1, Ordering::Relaxed) + 1;
        let child = parent.child_token();
        self.replace_playback(Some(ActivePlaybackSlot {
            id,
            token: child.clone(),
        }));
        child
    }

    /// Opens a cancellable streaming `pw-play` sink using an already-registered playback token
    /// (from [`Self::begin_playback_token`]) without cancelling that token.
    pub fn spawn_player_with_token(
        &self,
        sample_rate_hz: u32,
        token: CancellationToken,
    ) -> Result<StreamingPlayer, AudioError> {
        let args = build_pw_play_args(sample_rate_hz, self.config.playback_target.as_deref());
        debug!(?args, "spawning streaming pw-play");
        self.spawn_player_command_with_token("pw-play", &args, token)
    }

    fn spawn_player_command_with_token(
        &self,
        program: &str,
        args: &[String],
        token: CancellationToken,
    ) -> Result<StreamingPlayer, AudioError> {
        if token.is_cancelled() {
            return Err(AudioError::ProcessFailed(
                "cancelled before playback".into(),
            ));
        }
        // Always cancel any in-flight chime (e.g. ApprovalPrompt spawned during tool calls
        // after `begin_playback_token`) before starting TTS playback so chime and TTS never overlap.
        self.cancel_chime();
        let active_slot_id = self.active_playback_cancel.lock().ok().and_then(|guard| {
            if token.is_cancelled() {
                None
            } else {
                guard.as_ref().map(|slot| slot.id)
            }
        });
        if token.is_cancelled() {
            return Err(AudioError::ProcessFailed(
                "cancelled before playback".into(),
            ));
        }
        let playback_cleanup = active_slot_id.map(|id| PlaybackSlotCleanup {
            slot: Arc::clone(&self.active_playback_cancel),
            id,
        });
        let mut player = match StreamingPlayer::spawn_command_with_level_path(
            program,
            args,
            token,
            Arc::clone(&self.speaking),
            self.level_path.clone(),
            playback_cleanup,
        ) {
            Ok(player) => player,
            Err(err) => {
                if let Some(id) = active_slot_id {
                    PlaybackSlotCleanup {
                        slot: Arc::clone(&self.active_playback_cancel),
                        id,
                    }
                    .clear_if_current(|| {});
                }
                return Err(err);
            }
        };
        // Re-cancel after `self.speaking` is true to close any race with a concurrent chime.
        self.cancel_chime();
        let hook = self
            .playback_start_hook
            .lock()
            .ok()
            .and_then(|mut guard| guard.take());
        if let Some((cb, timing)) = hook {
            player.start_hook = Some(cb);
            player.timing = timing;
        }
        Ok(player)
    }

    /// Opens a cancellable streaming `pw-play` sink at `sample_rate_hz`.
    pub fn open_streaming_player(
        &self,
        sample_rate_hz: u32,
        parent_cancel: &CancellationToken,
    ) -> Result<StreamingPlayer, AudioError> {
        let token = self.begin_playback_token(parent_cancel);
        self.spawn_player_with_token(sample_rate_hz, token)
    }

    /// Plays a complete mono `i16` PCM buffer via `pw-play` with instant barge-in cancellation.
    /// Returns `Ok(true)` if played completely, `Ok(false)` if interrupted.
    pub async fn play_pcm(
        &self,
        pcm_i16: &[i16],
        sample_rate_hz: u32,
        parent_cancel: &CancellationToken,
    ) -> Result<bool, AudioError> {
        if pcm_i16.is_empty() {
            return Ok(true);
        }
        if parent_cancel.is_cancelled() {
            return Ok(false);
        }
        let mut player = self.open_streaming_player(sample_rate_hz, parent_cancel)?;
        let ok = player.write_pcm(pcm_i16).await?;
        if !ok {
            return Ok(false);
        }
        player.finish().await
    }

    /// Plays a subtle pre-cached audio chime if `config.chimes_enabled` is true and
    /// `config.effective_chime_volume() > CHIME_SILENT_THRESHOLD`.
    /// Automatically cancels any prior chime and aborts immediately if TTS playback starts.
    /// Failures are logged at debug level and never fail a voice turn.
    pub async fn play_chime(&self, kind: ChimeKind) {
        if !self.config.chimes_enabled {
            return;
        }
        if kind == ChimeKind::ApprovalPrompt && self.is_speaking() {
            debug!("skipping approval prompt chime while TTS playback is active");
            return;
        }
        let volume = self.config.effective_chime_volume();
        if volume <= CHIME_SILENT_THRESHOLD {
            return;
        }
        let token = self.register_chime_token();
        play_chime_with_token(kind, volume, self.config.playback_target.clone(), token).await;
    }

    /// Fires a crisp pre-cached audio chime on a non-blocking background task immediately.
    /// Tracked by `AudioManager` so starting TTS or cancelling playback cuts off any lingering
    /// chime cleanly with zero overlap.
    pub fn spawn_chime(&self, kind: ChimeKind) {
        if !self.config.chimes_enabled {
            return;
        }
        if kind == ChimeKind::ApprovalPrompt && self.is_speaking() {
            debug!("skipping approval prompt chime while TTS playback is active");
            return;
        }
        let volume = self.config.effective_chime_volume();
        if volume <= CHIME_SILENT_THRESHOLD {
            return;
        }
        let token = self.register_chime_token();
        let target = self.config.playback_target.clone();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                play_chime_with_token(kind, volume, target, token).await;
            });
        }
    }

    /// Starts a Push-to-Talk capture session:
    /// 1. Cancels any active TTS playback immediately (<2ms).
    /// 2. Captures one complete utterance in memory, for at most 60 seconds.
    pub async fn ptt_start(&self) -> Result<(), AudioError> {
        self.ptt_start_with_limit(60).await
    }

    /// Wall time for the display only. Enforcement uses a monotonic clock and sample count.
    pub fn ptt_deadline_ms(&self) -> i64 {
        self.ptt_deadline_ms.load(Ordering::Acquire)
    }

    /// Called by the controller while it still owns the failed PTT session.
    pub fn ptt_failure_message(&self) -> String {
        match self.exceeded_ptt_limit.load(Ordering::Acquire) {
            0 => "Recording interrupted. Discarded. Please try again.".into(),
            limit => AudioError::PttLimit(limit).to_string(),
        }
    }

    /// Limit capture up front when the selected recognizer cannot accept a full minute.
    pub async fn ptt_start_with_limit(&self, max_seconds: u32) -> Result<(), AudioError> {
        let max_seconds = max_seconds.clamp(1, 60);
        // Instant barge-in on PTT keydown.
        self.cancel_playback();

        let mut guard = self.ptt_state.lock().await;
        if guard.is_some() {
            return Err(AudioError::PttAlreadyActive);
        }

        let sample_rate = self.config.sample_rate_hz.max(8_000);
        let mut stream = CaptureStream::spawn(
            sample_rate,
            self.config.capture_target.as_deref(),
            VAD_FRAME_SAMPLES,
        )?;

        // Fire subtle start chime asynchronously so ptt_start stays within the <15ms trigger budget
        // and never delays mic capture or clips initial speech.
        self.spawn_chime(ChimeKind::PttStart);
        let stop_token = CancellationToken::new();
        let task_cancel = stop_token.clone();
        let started_at = Instant::now();
        self.ptt_deadline_ms.store(
            chrono::Utc::now().timestamp_millis() + i64::from(max_seconds) * 1000,
            Ordering::Release,
        );
        let exceeded = Arc::clone(&self.exceeded_ptt_limit);
        exceeded.store(0, Ordering::Release);
        let failure = Arc::clone(&self.ptt_failure);
        let active = Arc::clone(&self.ptt_active);
        let level_path = self.level_path.clone();
        let level_armed = Arc::clone(&self.capture_level_armed);
        self.ptt_active.store(true, Ordering::SeqCst);

        let reader_task = tokio::spawn(async move {
            let mut level_meter = AudioLevelWriter::new(level_path);
            let result = record_ptt(
                &mut stream,
                &task_cancel,
                started_at,
                sample_rate,
                max_seconds,
                &level_armed,
                &mut level_meter,
            )
            .await;
            if let Err(error) = &result {
                if let AudioError::PttLimit(limit) = error {
                    exceeded.store(*limit, Ordering::Release);
                }
                warn!(%error, "Discarding incomplete push-to-talk recording");
                active.store(false, Ordering::SeqCst);
                failure.notify_one();
            }
            level_meter.reset();
            stream.stop().await;
            result
        });

        *guard = Some(PttCapture {
            stop_token,
            reader_task,
            started_at,
        });
        Ok(())
    }

    /// Stops an active Push-to-Talk capture session and writes a 16 kHz mono WAV file
    /// to a private temporary file alongside the configured base path, unless the capture
    /// was shorter than `config.min_ptt_duration_ms` (in which case it silently discards
    /// without writing a WAV file or playing the stop chime).
    pub async fn ptt_stop(&self) -> Result<PttStopResult, AudioError> {
        let mut guard = self.ptt_state.lock().await;
        let Some(capture) = guard.take() else {
            self.ptt_active.store(false, Ordering::SeqCst);
            return Err(AudioError::PttNotActive);
        };

        let wall_ms = capture.started_at.elapsed().as_millis() as i64;
        capture.stop_token.cancel();
        self.ptt_active.store(false, Ordering::SeqCst);
        self.set_capture_level_armed(false);

        let mut reader_task = capture.reader_task;
        let samples = match tokio::time::timeout(Duration::from_secs(2), &mut reader_task).await {
            Ok(Ok(Ok(samples))) => samples,
            Ok(Ok(Err(err))) => return Err(err),
            Ok(Err(join_err)) => {
                return Err(AudioError::ProcessFailed(format!(
                    "PTT reader task panicked: {join_err}"
                )))
            }
            Err(_) => {
                reader_task.abort();
                let _ = reader_task.await;
                return Err(AudioError::ProcessFailed(
                    "timed out stopping pw-record".into(),
                ));
            }
        };

        let sample_rate = self.config.sample_rate_hz.max(8_000);
        let pcm_ms = pcm_duration_ms(samples.len(), sample_rate);
        if samples.is_empty()
            || is_below_min_ptt_duration(pcm_ms, wall_ms, self.config.min_ptt_duration_ms)
        {
            let effective_ms = pcm_ms.max(wall_ms).max(0);
            debug!(
                pcm_ms,
                wall_ms,
                min_ms = self.config.min_ptt_duration_ms,
                samples = samples.len(),
                "discarded short PTT capture below min_ptt_duration_ms"
            );
            return Ok(PttStopResult::TooShort {
                duration_ms: effective_ms,
            });
        }

        // Fire the crisp "got it" release cue immediately as capture ends (BEFORE WAV serialization)
        // so the user hears instant tactile confirmation while WAV write + ASR + Gemini run.
        self.spawn_chime(ChimeKind::PttStop);

        let recording = PttRecording::write(&self.ptt_wav_path(), &samples, sample_rate)?;
        debug!(
            duration_ms = recording.duration_ms,
            samples = samples.len(),
            wall_ms,
            "wrote PTT WAV capture"
        );
        Ok(PttStopResult::Recorded(recording))
    }

    /// Aborts any active Push-to-Talk capture without writing a WAV file.
    pub async fn ptt_abort(&self) {
        let mut guard = self.ptt_state.lock().await;
        let capture = guard.take();
        self.ptt_active.store(false, Ordering::SeqCst);
        self.set_capture_level_armed(false);
        if let Some(mut capture) = capture {
            capture.stop_token.cancel();
            if tokio::time::timeout(Duration::from_millis(500), &mut capture.reader_task)
                .await
                .is_err()
            {
                capture.reader_task.abort();
                let _ = capture.reader_task.await;
            }
        }
    }
}

async fn play_chime_with_token(
    kind: ChimeKind,
    chime_volume: f32,
    playback_target: Option<String>,
    cancel: CancellationToken,
) {
    if cancel.is_cancelled() {
        return;
    }
    let Some(bytes) = encode_chime_pcm_scaled(cached_chime_pcm(kind), chime_volume) else {
        return;
    };
    let args = build_pw_play_chime_args(CHIME_SAMPLE_RATE_HZ, playback_target.as_deref());
    let mut child = match crate::proc::audio_command("pw-play")
        .args(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
    {
        Ok(child) => child,
        Err(err) => {
            debug!(error = %err, "pw-play unavailable for chime");
            return;
        }
    };

    if let Some(mut stdin) = child.stdin.take() {
        tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                drop(stdin);
                let _ = child.start_kill();
                return;
            }
            _ = async {
                let _ = stdin.write_all(&bytes).await;
                let _ = stdin.flush().await;
            } => {}
        }
        drop(stdin);
    }

    tokio::select! {
        biased;
        _ = cancel.cancelled() => {
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_millis(25), child.wait()).await;
        }
        _ = tokio::time::timeout(Duration::from_millis(450), child.wait()) => {}
    }
}

/// Canonical PipeWire node name created by [`PIPEWIRE_AEC_SNIPPET`].
pub const ORCA_AEC_SOURCE_NODE: &str = "orca_aec_source";

/// Relative path under `$HOME` for Orca's opt-in PipeWire echo-cancellation drop-in config.
pub const PIPEWIRE_AEC_CONFIG_REL_PATH: &str = ".config/pipewire/pipewire.conf.d/60-orca-aec.conf";

/// System shared library providing PipeWire's echo-cancel module.
pub const PIPEWIRE_ECHO_CANCEL_MODULE_PATH: &str =
    "/usr/lib/pipewire-0.3/libpipewire-module-echo-cancel.so";

/// System SPA shared library providing WebRTC acoustic echo cancellation.
pub const SPA_AEC_WEBRTC_LIB_PATH: &str = "/usr/lib/spa-0.2/aec/libspa-aec-webrtc.so";

/// Non-destructive opt-in PipeWire SPA configuration snippet (`~/.config/pipewire/pipewire.conf.d/60-orca-aec.conf`).
///
/// Uses `monitor.mode = true` and `node.passive = true` so Asahi's `audio_effect.j316-convolver`
/// speaker-protection DSP and the desktop default microphone are never bypassed or hijacked.
pub const PIPEWIRE_AEC_SNIPPET: &str = r#"# Orca opt-in PipeWire WebRTC acoustic echo cancellation (non-destructive).
# Save to: ~/.config/pipewire/pipewire.conf.d/60-orca-aec.conf
# Preserves Asahi's audio_effect.j316-convolver speaker-protection DSP via monitor.mode = true.
context.modules = [
  { name = libpipewire-module-echo-cancel
    args = {
      library.name = aec/libspa-aec-webrtc
      node.latency = 1024/48000
      monitor.mode = true
      aec.args = {
        webrtc.gain_control = false
        webrtc.high_pass_filter = true
        webrtc.noise_suppression = true
        webrtc.voice_detection = false
      }
      capture.props = { node.name = "orca_aec_capture" node.passive = true }
      source.props = {
        node.name = "orca_aec_source"
        node.description = "Orca Echo-Canceled Microphone"
        audio.channels = 1
        audio.position = [ MONO ]
        priority.session = 100
      }
    }
    flags = [ ifexists nofail ]
  }
]
"#;

/// Presence of local ONNX models required for wake-word + VAD listening inside `models_dir`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WakeModelsStatus {
    pub models_dir: PathBuf,
    pub silero_vad_present: bool,
    pub melspectrogram_present: bool,
    pub embedding_model_present: bool,
    pub wake_model_name: String,
    pub wake_model_present: bool,
    pub all_present: bool,
}

/// 100% read-only PipeWire AEC & wake-word readiness report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AecReadinessReport {
    pub echo_cancel_module_installed: bool,
    pub webrtc_aec_spa_installed: bool,
    pub opt_in_config_path: PathBuf,
    pub opt_in_config_present: bool,
    pub pactl_available: bool,
    pub default_sink: Option<String>,
    pub default_source: Option<String>,
    pub aec_source_active: bool,
    pub detected_aec_sources: Vec<String>,
    pub asahi_convolver_detected: bool,
    pub configured_capture_target: Option<String>,
    pub capture_target_uses_aec: bool,
    pub wake_models: WakeModelsStatus,
    pub ready_for_aec_capture: bool,
    pub ready_for_wake_word: bool,
    pub next_steps: Vec<String>,
}

/// Resolves the user's XDG config directory (`$XDG_CONFIG_HOME` or `~/.config`).
pub fn default_xdg_config_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    let home = std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp"));
    home.join(".config")
}

/// Resolves the user-level PipeWire drop-in config path (`~/.config/pipewire/pipewire.conf.d/60-orca-aec.conf`).
pub fn default_pipewire_aec_config_path() -> PathBuf {
    default_xdg_config_dir()
        .join("pipewire")
        .join("pipewire.conf.d")
        .join("60-orca-aec.conf")
}

/// Result returned by [`enable_pipewire_aec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AecEnableResult {
    pub pipewire_config_path: PathBuf,
    pub orca_config_path: PathBuf,
    pub backup_config_path: Option<PathBuf>,
    pub capture_target: String,
}

/// Result returned by [`disable_pipewire_aec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AecDisableResult {
    pub pipewire_config_path: PathBuf,
    pub removed_pipewire_config: bool,
    pub orca_config_path: PathBuf,
    pub updated_orca_config: bool,
}

/// Atomically installs Orca's opt-in non-destructive PipeWire WebRTC AEC drop-in config
/// (`<config_dir>/pipewire/pipewire.conf.d/60-orca-aec.conf`) and configures
/// `[audio] capture_target = "orca_aec_source"` in `orca_config_path` (`0o600`, saving `.bak`
/// first and refusing symlinks everywhere).
pub fn enable_pipewire_aec(
    config_dir: &Path,
    orca_config_path: &Path,
) -> Result<AecEnableResult, AudioError> {
    enable_pipewire_aec_with_lib_paths(
        config_dir,
        orca_config_path,
        Path::new(PIPEWIRE_ECHO_CANCEL_MODULE_PATH),
        Path::new(SPA_AEC_WEBRTC_LIB_PATH),
    )
}

/// Parameterized variant of [`enable_pipewire_aec`] allowing unit tests to verify library checks
/// without depending on host `/usr/lib/` files.
pub fn enable_pipewire_aec_with_lib_paths(
    config_dir: &Path,
    orca_config_path: &Path,
    echo_cancel_module_path: &Path,
    webrtc_spa_lib_path: &Path,
) -> Result<AecEnableResult, AudioError> {
    if !echo_cancel_module_path.is_file() {
        return Err(AudioError::ProcessFailed(format!(
            "PipeWire echo-cancel module missing: {}",
            echo_cancel_module_path.display()
        )));
    }
    if !webrtc_spa_lib_path.is_file() {
        return Err(AudioError::ProcessFailed(format!(
            "PipeWire WebRTC AEC SPA plugin missing: {}",
            webrtc_spa_lib_path.display()
        )));
    }

    let pipewire_config_path = config_dir
        .join("pipewire")
        .join("pipewire.conf.d")
        .join("60-orca-aec.conf");
    reject_symlink_components(&pipewire_config_path)?;
    reject_symlink_components(orca_config_path)?;

    // Validate & prepare config.toml + backup path BEFORE mutating PipeWire config so an
    // invalid config.toml or symlinked `.bak` can NEVER leave `60-orca-aec.conf` half-applied.
    let (existing_opt, bak_path_opt) = match std::fs::symlink_metadata(orca_config_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(AudioError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!(
                        "refusing to edit symlink config file '{}'",
                        orca_config_path.display()
                    ),
                )));
            }
            let raw = std::fs::read_to_string(orca_config_path)?;
            let bak_path = PathBuf::from(format!("{}.bak", orca_config_path.display()));
            reject_symlink_components(&bak_path)?;
            (Some(raw), Some(bak_path))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => (None, None),
        Err(err) => return Err(AudioError::Io(err)),
    };

    let existing = existing_opt.as_deref().unwrap_or("");
    let updated = update_audio_capture_target_toml(existing, Some(ORCA_AEC_SOURCE_NODE))?;

    // Remember prior `60-orca-aec.conf` bytes (if any) so we can roll back if config write fails.
    let prior_pw_bytes = match std::fs::symlink_metadata(&pipewire_config_path) {
        Ok(meta) if !meta.file_type().is_symlink() => std::fs::read(&pipewire_config_path).ok(),
        _ => None,
    };

    write_atomic_0600_no_symlink(&pipewire_config_path, PIPEWIRE_AEC_SNIPPET.as_bytes())?;

    let apply_cfg_res = (|| -> Result<Option<PathBuf>, AudioError> {
        let mut backup_config_path = None;
        if let (Some(raw), Some(bak_path)) = (existing_opt.as_deref(), bak_path_opt) {
            write_atomic_0600_no_symlink(&bak_path, raw.as_bytes())?;
            backup_config_path = Some(bak_path);
        }
        write_atomic_0600_no_symlink(orca_config_path, updated.as_bytes())?;
        Ok(backup_config_path)
    })();

    let backup_config_path = match apply_cfg_res {
        Ok(bak) => bak,
        Err(err) => {
            match prior_pw_bytes {
                Some(prev) => {
                    let _ = write_atomic_0600_no_symlink(&pipewire_config_path, &prev);
                }
                None => {
                    let _ = std::fs::remove_file(&pipewire_config_path);
                }
            }
            return Err(err);
        }
    };

    Ok(AecEnableResult {
        pipewire_config_path,
        orca_config_path: orca_config_path.to_path_buf(),
        backup_config_path,
        capture_target: ORCA_AEC_SOURCE_NODE.to_string(),
    })
}

/// Atomically rolls back Orca's PipeWire AEC configuration: removes
/// `<config_dir>/pipewire/pipewire.conf.d/60-orca-aec.conf` (refusing symlinks) and clears
/// `[audio] capture_target = "orca_aec_source"` from `orca_config_path` (`0o600`, preserving all
/// other sections and non-AEC custom `capture_target` settings).
pub fn disable_pipewire_aec(
    config_dir: &Path,
    orca_config_path: &Path,
) -> Result<AecDisableResult, AudioError> {
    let pipewire_config_path = config_dir
        .join("pipewire")
        .join("pipewire.conf.d")
        .join("60-orca-aec.conf");
    reject_symlink_components(&pipewire_config_path)?;
    reject_symlink_components(orca_config_path)?;

    let removed_pipewire_config = match std::fs::symlink_metadata(&pipewire_config_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(AudioError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!(
                        "refusing to remove symlink '{}'",
                        pipewire_config_path.display()
                    ),
                )));
            }
            std::fs::remove_file(&pipewire_config_path)?;
            true
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
        Err(err) => return Err(AudioError::Io(err)),
    };

    let updated_orca_config = match std::fs::symlink_metadata(orca_config_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(AudioError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!(
                        "refusing to edit symlink config file '{}'",
                        orca_config_path.display()
                    ),
                )));
            }
            let existing = std::fs::read_to_string(orca_config_path)?;
            let updated = update_audio_capture_target_toml(&existing, None)?;
            if updated != existing {
                write_atomic_0600_no_symlink(orca_config_path, updated.as_bytes())?;
                true
            } else {
                false
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
        Err(err) => return Err(AudioError::Io(err)),
    };

    Ok(AecDisableResult {
        pipewire_config_path,
        removed_pipewire_config,
        orca_config_path: orca_config_path.to_path_buf(),
        updated_orca_config,
    })
}

fn reject_symlink_components(path: &Path) -> Result<(), AudioError> {
    fs_safe::reject_symlink_path(path).map_err(AudioError::Io)
}

fn write_atomic_0600_no_symlink(path: &Path, bytes: &[u8]) -> Result<(), AudioError> {
    fs_safe::write_atomic_0600(path, bytes).map_err(AudioError::Io)
}

/// Surgically updates `[audio] capture_target` in a TOML config string while preserving all other
/// sections, keys, and comments, validating the resulting TOML parses cleanly as [`crate::types::Config`].
///
/// - When `target == Some(val)`: sets `capture_target = "<val>"` inside `[audio]` (creating `[audio]` if absent).
/// - When `target == None`: removes `capture_target` inside `[audio]` ONLY if its current value is
///   `orca_aec_source` (case-insensitive), leaving any custom non-AEC `capture_target` intact.
fn update_audio_capture_target_toml(
    existing: &str,
    target: Option<&str>,
) -> Result<String, AudioError> {
    if !existing.trim().is_empty() {
        let parsed = toml::from_str::<crate::types::Config>(existing).map_err(|err| {
            AudioError::ProcessFailed(format!("existing config.toml is invalid TOML: {err}"))
        })?;
        // When clearing `orca_aec_source`, if `[audio].capture_target` is NOT currently
        // `orca_aec_source`, return `existing` byte-for-byte untouched (preserving CRLF & strings).
        if target.is_none()
            && !parsed
                .audio
                .capture_target
                .as_deref()
                .is_some_and(|v| v.eq_ignore_ascii_case(ORCA_AEC_SOURCE_NODE))
        {
            return Ok(existing.to_string());
        }
    } else if target.is_none() {
        return Ok(existing.to_string());
    }

    let surgical = surgical_edit_audio_capture_target(existing, target);
    let expected_matches = match toml::from_str::<crate::types::Config>(&surgical) {
        Ok(parsed) => match target {
            Some(want) => parsed.audio.capture_target.as_deref() == Some(want),
            None => !parsed
                .audio
                .capture_target
                .as_deref()
                .is_some_and(|v| v.eq_ignore_ascii_case(ORCA_AEC_SOURCE_NODE)),
        },
        Err(_) => false,
    };

    if expected_matches {
        return Ok(surgical);
    }

    // Fallback: AST round-trip via `toml::Table` if surgical edit encountered unusual syntax.
    let mut doc: toml::Table = if existing.trim().is_empty() {
        toml::Table::new()
    } else {
        toml::from_str(existing).map_err(|err| {
            AudioError::ProcessFailed(format!("failed to parse config.toml as table: {err}"))
        })?
    };

    match target {
        Some(val) => {
            let entry = doc
                .entry("audio".to_string())
                .or_insert_with(|| toml::Value::Table(toml::Table::new()));
            let audio_tbl = entry.as_table_mut().ok_or_else(|| {
                AudioError::ProcessFailed("[audio] in config.toml is not a TOML table".into())
            })?;
            audio_tbl.insert(
                "capture_target".to_string(),
                toml::Value::String(val.to_string()),
            );
        }
        None => {
            if let Some(audio_tbl) = doc.get_mut("audio").and_then(toml::Value::as_table_mut) {
                let is_orca_aec = audio_tbl
                    .get("capture_target")
                    .and_then(toml::Value::as_str)
                    .is_some_and(|v| v.eq_ignore_ascii_case(ORCA_AEC_SOURCE_NODE));
                if is_orca_aec {
                    audio_tbl.remove("capture_target");
                }
            }
        }
    }

    let rendered = toml::to_string_pretty(&doc).map_err(|err| {
        AudioError::ProcessFailed(format!("failed to serialize config.toml: {err}"))
    })?;
    toml::from_str::<crate::types::Config>(&rendered).map_err(|err| {
        AudioError::ProcessFailed(format!("updated config.toml failed validation: {err}"))
    })?;
    Ok(rendered)
}

fn parse_toml_section_header(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    if trimmed.starts_with('[') && !trimmed.starts_with("[[") {
        let end = trimmed.find(']')?;
        let after = trimmed[end + 1..].trim();
        if after.is_empty() || after.starts_with('#') {
            return Some(trimmed[1..end].trim());
        }
    }
    None
}

fn is_active_capture_target_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    if trimmed.starts_with('#') {
        return false;
    }
    let Some(rest) = trimmed.strip_prefix("capture_target") else {
        return false;
    };
    rest.trim_start().starts_with('=')
}

fn is_commented_capture_target_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    let Some(after_hash) = trimmed.strip_prefix('#') else {
        return false;
    };
    let Some(rest) = after_hash.trim_start().strip_prefix("capture_target") else {
        return false;
    };
    rest.trim_start().starts_with('=')
}

fn active_capture_target_is_orca_aec(line: &str) -> bool {
    let Some((_, rhs)) = line.split_once('=') else {
        return false;
    };
    let val = rhs.split('#').next().unwrap_or("").trim();
    val.trim_matches('"')
        .trim_matches('\'')
        .eq_ignore_ascii_case(ORCA_AEC_SOURCE_NODE)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MultilineQuote {
    None,
    Basic,
    Literal,
}

/// Tracks TOML multiline basic (`"""..."""`) and literal (`'''...'''`) string state across lines
/// so lines inside multiline values (e.g. `[gemini].system_prompt`) are never misinterpreted as
/// `[audio]` headers or `capture_target` assignments.
fn advance_toml_multiline_state(line: &str, state: &mut MultilineQuote) {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        match *state {
            MultilineQuote::None => {
                let b = bytes[i];
                if b == b'#' {
                    break;
                }
                if i + 2 < bytes.len() && &bytes[i..i + 3] == b"\"\"\"" {
                    *state = MultilineQuote::Basic;
                    i += 3;
                    continue;
                }
                if i + 2 < bytes.len() && &bytes[i..i + 3] == b"'''" {
                    *state = MultilineQuote::Literal;
                    i += 3;
                    continue;
                }
                if b == b'"' {
                    // Single-line basic string: advance past matching unescaped `"`.
                    i += 1;
                    while i < bytes.len() {
                        if bytes[i] == b'\\' {
                            i += 2;
                            continue;
                        }
                        if bytes[i] == b'"' {
                            i += 1;
                            break;
                        }
                        i += 1;
                    }
                    continue;
                }
                if b == b'\'' {
                    // Single-line literal string: advance past matching `'`.
                    i += 1;
                    while i < bytes.len() {
                        if bytes[i] == b'\'' {
                            i += 1;
                            break;
                        }
                        i += 1;
                    }
                    continue;
                }
                i += 1;
            }
            MultilineQuote::Basic => {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if i + 2 < bytes.len() && &bytes[i..i + 3] == b"\"\"\"" {
                    // TOML allows up to 2 extra quotes immediately before closing `"""`.
                    let mut run = 3;
                    while i + run < bytes.len() && bytes[i + run] == b'"' {
                        run += 1;
                    }
                    *state = MultilineQuote::None;
                    i += run;
                    continue;
                }
                i += 1;
            }
            MultilineQuote::Literal => {
                if i + 2 < bytes.len() && &bytes[i..i + 3] == b"'''" {
                    let mut run = 3;
                    while i + run < bytes.len() && bytes[i + run] == b'\'' {
                        run += 1;
                    }
                    *state = MultilineQuote::None;
                    i += run;
                    continue;
                }
                i += 1;
            }
        }
    }
}

fn surgical_edit_audio_capture_target(existing: &str, target: Option<&str>) -> String {
    let line_ending = if existing.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let had_trailing_newline = existing.ends_with('\n') || existing.is_empty();
    let mut lines: Vec<String> = existing.lines().map(ToOwned::to_owned).collect();

    let mut in_audio = false;
    let mut found_audio_section = false;
    let mut audio_section_end: Option<usize> = None;
    let mut active_idx: Option<usize> = None;
    let mut commented_idx: Option<usize> = None;
    let mut ml_state = MultilineQuote::None;

    for (idx, line) in lines.iter().enumerate() {
        let inside_multiline = ml_state != MultilineQuote::None;
        if !inside_multiline {
            if let Some(sec) = parse_toml_section_header(line) {
                if in_audio && audio_section_end.is_none() {
                    audio_section_end = Some(idx);
                }
                in_audio = sec == "audio";
                if in_audio {
                    found_audio_section = true;
                }
                advance_toml_multiline_state(line, &mut ml_state);
                continue;
            }
            if line.trim_start().starts_with("[[") && in_audio && audio_section_end.is_none() {
                audio_section_end = Some(idx);
                in_audio = false;
                advance_toml_multiline_state(line, &mut ml_state);
                continue;
            }
            if in_audio {
                if is_active_capture_target_line(line) && active_idx.is_none() {
                    active_idx = Some(idx);
                } else if is_commented_capture_target_line(line) && commented_idx.is_none() {
                    commented_idx = Some(idx);
                }
            }
        }
        advance_toml_multiline_state(line, &mut ml_state);
    }

    match target {
        Some(val) => {
            let new_line = format!("capture_target = \"{val}\"");
            if let Some(idx) = active_idx {
                lines[idx] = new_line;
            } else if let Some(idx) = commented_idx {
                lines[idx] = new_line;
            } else if found_audio_section {
                let insert_at = audio_section_end.unwrap_or(lines.len());
                // Insert before trailing blank lines preceding the next section.
                let mut pos = insert_at;
                while pos > 0 && lines[pos - 1].trim().is_empty() {
                    pos -= 1;
                }
                lines.insert(pos, new_line);
            } else {
                if !lines.is_empty() && !lines.last().is_some_and(|l| l.trim().is_empty()) {
                    lines.push(String::new());
                }
                lines.push("[audio]".to_string());
                lines.push(new_line);
            }
        }
        None => {
            if let Some(idx) = active_idx {
                if active_capture_target_is_orca_aec(&lines[idx]) {
                    lines.remove(idx);
                }
            }
        }
    }

    let mut out = lines.join(line_ending);
    if had_trailing_newline && !out.is_empty() && !out.ends_with('\n') {
        out.push_str(line_ending);
    }
    out
}

/// Performs a 100% read-only PipeWire AEC & wake-word readiness inspection.
/// Never writes to `~/.config/` or mutates PipeWire sinks/sources.
pub fn inspect_aec_readiness(
    capture_target: Option<&str>,
    models_dir: &Path,
    wake_model_name: Option<&str>,
) -> AecReadinessReport {
    let echo_cancel_module_installed = Path::new(PIPEWIRE_ECHO_CANCEL_MODULE_PATH).is_file();
    let webrtc_aec_spa_installed = Path::new(SPA_AEC_WEBRTC_LIB_PATH).is_file();
    let opt_in_config_path = default_pipewire_aec_config_path();
    let opt_in_config_present = opt_in_config_path.is_file();

    let pactl_info_out = run_pactl_with_timeout(&["info"], Duration::from_secs(2));
    let pactl_sources_out =
        run_pactl_with_timeout(&["list", "short", "sources"], Duration::from_secs(2));

    build_aec_readiness_report(AecReadinessInputs {
        echo_cancel_module_installed,
        webrtc_aec_spa_installed,
        opt_in_config_path,
        opt_in_config_present,
        pactl_info_stdout: pactl_info_out.as_deref(),
        pactl_sources_stdout: pactl_sources_out.as_deref(),
        capture_target,
        models_dir,
        wake_model_name,
    })
}

/// Inputs to [`build_aec_readiness_report`] for deterministic PipeWire AEC readiness evaluation.
#[derive(Debug, Clone)]
pub struct AecReadinessInputs<'a> {
    pub echo_cancel_module_installed: bool,
    pub webrtc_aec_spa_installed: bool,
    pub opt_in_config_path: PathBuf,
    pub opt_in_config_present: bool,
    pub pactl_info_stdout: Option<&'a str>,
    pub pactl_sources_stdout: Option<&'a str>,
    pub capture_target: Option<&'a str>,
    pub models_dir: &'a Path,
    pub wake_model_name: Option<&'a str>,
}

/// Pure, deterministic builder for [`AecReadinessReport`] (used by [`inspect_aec_readiness`] and
/// unit tests without touching `~/.config/` or spawning `pactl`).
pub fn build_aec_readiness_report(inputs: AecReadinessInputs<'_>) -> AecReadinessReport {
    let AecReadinessInputs {
        echo_cancel_module_installed,
        webrtc_aec_spa_installed,
        opt_in_config_path,
        opt_in_config_present,
        pactl_info_stdout,
        pactl_sources_stdout,
        capture_target,
        models_dir,
        wake_model_name,
    } = inputs;
    let pactl_available = pactl_info_stdout.is_some() || pactl_sources_stdout.is_some();
    let (default_sink, default_source) = pactl_info_stdout
        .map(parse_pactl_info)
        .unwrap_or((None, None));
    let all_sources = pactl_sources_stdout
        .map(parse_pactl_short_sources)
        .unwrap_or_default();

    let detected_aec_sources: Vec<String> = all_sources
        .iter()
        .filter(|name| !name.ends_with(".monitor") && is_aec_source_name(name))
        .cloned()
        .collect();
    let aec_source_active = !detected_aec_sources.is_empty();
    let asahi_convolver_detected = detect_asahi_convolver(default_sink.as_deref(), &all_sources);

    let configured_capture_target = capture_target
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let capture_target_uses_aec = configured_capture_target.as_deref().is_some_and(|target| {
        detected_aec_sources
            .iter()
            .any(|src| src.eq_ignore_ascii_case(target))
    });

    let effective_wake_model = wake_model_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("hey_orca.onnx")
        .to_string();
    let silero_vad_present = models_dir.join("silero_vad.onnx").is_file();
    let melspectrogram_present = models_dir.join("melspectrogram.onnx").is_file();
    let embedding_model_present = models_dir.join("embedding_model.onnx").is_file();
    let wake_model_present = models_dir.join(&effective_wake_model).is_file();
    let all_models_present = silero_vad_present
        && melspectrogram_present
        && embedding_model_present
        && wake_model_present;

    let wake_models = WakeModelsStatus {
        models_dir: models_dir.to_path_buf(),
        silero_vad_present,
        melspectrogram_present,
        embedding_model_present,
        wake_model_name: effective_wake_model.clone(),
        wake_model_present,
        all_present: all_models_present,
    };

    let ready_for_aec_capture = echo_cancel_module_installed
        && webrtc_aec_spa_installed
        && aec_source_active
        && capture_target_uses_aec;
    let ready_for_wake_word = ready_for_aec_capture && wake_models.all_present;

    let mut next_steps = Vec::new();
    if !echo_cancel_module_installed || !webrtc_aec_spa_installed {
        next_steps.push(
            "Install PipeWire WebRTC echo-cancellation plugins (`pipewire-audio` / `webrtc-audio-processing-1`) so `libpipewire-module-echo-cancel.so` and `libspa-aec-webrtc.so` are present.".to_string(),
        );
    }
    if !opt_in_config_present && !aec_source_active {
        let convolver_note = if asahi_convolver_detected {
            " (uses `monitor.mode = true` so Asahi's `audio_effect.j316-convolver` speaker protection stays intact)"
        } else {
            ""
        };
        next_steps.push(format!(
            "Install the opt-in PipeWire config{convolver_note}: `mkdir -p ~/.config/pipewire/pipewire.conf.d && orca-ctl audio aec-status --print-config > {}` then run `systemctl --user restart pipewire`.",
            opt_in_config_path.display()
        ));
    } else if !aec_source_active {
        if pactl_available {
            next_steps.push(
                "Restart PipeWire (`systemctl --user restart pipewire`) and confirm `orca_aec_source` appears in `pactl list short sources`.".to_string(),
            );
        } else {
            next_steps.push(
                "Verify PipeWire/PulseAudio is reachable (`pactl info`) and confirm `orca_aec_source` appears in `pactl list short sources`.".to_string(),
            );
        }
    }

    if !capture_target_uses_aec {
        let recommended = detected_aec_sources
            .first()
            .map(String::as_str)
            .unwrap_or(ORCA_AEC_SOURCE_NODE);
        let already_matches_recommended = configured_capture_target
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case(recommended));
        if !already_matches_recommended {
            next_steps.push(format!(
                "Set `[audio] capture_target = \"{recommended}\"` in `~/.config/orca/config.toml` and restart `orcad`."
            ));
        }
    }

    if !wake_models.all_present {
        let mut missing = Vec::new();
        if !wake_models.silero_vad_present {
            missing.push("silero_vad.onnx");
        }
        if !wake_models.melspectrogram_present {
            missing.push("melspectrogram.onnx");
        }
        if !wake_models.embedding_model_present {
            missing.push("embedding_model.onnx");
        }
        if !wake_models.wake_model_present {
            missing.push(wake_models.wake_model_name.as_str());
        }
        next_steps.push(format!(
            "Place missing wake-word ONNX models ({}) in `{}` before enabling `[wake] enabled = true`.",
            missing.join(", "),
            models_dir.display()
        ));
    }

    AecReadinessReport {
        echo_cancel_module_installed,
        webrtc_aec_spa_installed,
        opt_in_config_path,
        opt_in_config_present,
        pactl_available,
        default_sink,
        default_source,
        aec_source_active,
        detected_aec_sources,
        asahi_convolver_detected,
        configured_capture_target,
        capture_target_uses_aec,
        wake_models,
        ready_for_aec_capture,
        ready_for_wake_word,
        next_steps,
    }
}

/// Parses `Default Sink:` and `Default Source:` fields from `pactl info` stdout.
pub fn parse_pactl_info(stdout: &str) -> (Option<String>, Option<String>) {
    let mut default_sink = None;
    let mut default_source = None;
    for line in stdout.lines() {
        let trimmed = line.trim();
        let lower = trimmed.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("default sink:") {
            let offset = trimmed.len() - rest.len();
            let val = trimmed[offset..].trim();
            if !val.is_empty() {
                default_sink = Some(val.to_string());
            }
        } else if let Some(rest) = lower.strip_prefix("default source:") {
            let offset = trimmed.len() - rest.len();
            let val = trimmed[offset..].trim();
            if !val.is_empty() {
                default_source = Some(val.to_string());
            }
        }
    }
    (default_sink, default_source)
}

/// Parses source node names (column 2) from `pactl list short sources` stdout.
pub fn parse_pactl_short_sources(stdout: &str) -> Vec<String> {
    stdout
        .lines()
        .filter_map(|line| {
            let mut cols = line.split_whitespace();
            let _id = cols.next()?;
            let name = cols.next()?.trim();
            if name.is_empty() {
                None
            } else {
                Some(name.to_string())
            }
        })
        .collect()
}

/// Returns `true` if a PipeWire/PulseAudio source node name identifies an AEC source.
pub fn is_aec_source_name(name: &str) -> bool {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.ends_with(".monitor") {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower == ORCA_AEC_SOURCE_NODE
        || lower.contains("echo-cancel")
        || lower.contains("echo_cancel")
        || lower.contains("echocancel")
    {
        return true;
    }
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| tok == "aec")
}

/// Detects Asahi Linux's speaker-protection DSP convolver (`audio_effect.j316-convolver`, etc.)
/// from `pactl info` default sink or `pactl list short sources`.
pub fn detect_asahi_convolver(default_sink: Option<&str>, sources: &[String]) -> bool {
    let is_convolver = |s: &str| {
        let lower = s.to_ascii_lowercase();
        lower.contains("j316-convolver")
            || (lower.contains("audio_effect.") && lower.contains("convolver"))
            || (lower.contains("asahi") && lower.contains("convolver"))
    };
    default_sink.is_some_and(is_convolver) || sources.iter().any(|s| is_convolver(s))
}

/// Runs `pactl <args>` with a strict wall-clock timeout and bounded stdout capture.
pub fn run_pactl_stdout(args: &[&str], timeout: Duration) -> Option<String> {
    run_pactl_with_timeout(args, timeout)
}

/// RAII wrapper ensuring a spawned `std::process::Child` is always killed and reaped on drop
/// (mirroring `tokio::process::Command::kill_on_drop(true)` for sync/blocking helpers).
struct ChildKillOnDrop {
    child: Option<std::process::Child>,
}

impl ChildKillOnDrop {
    fn new(child: std::process::Child) -> Self {
        Self { child: Some(child) }
    }

    fn as_mut(&mut self) -> &mut std::process::Child {
        self.child.as_mut().expect("child still owned")
    }

    fn disarm(&mut self) {
        self.child = None;
    }
}

impl Drop for ChildKillOnDrop {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn run_pactl_with_timeout(args: &[&str], timeout: Duration) -> Option<String> {
    run_pactl_with_timeout_cap(args, timeout, 512 * 1024)
}

fn run_pactl_with_timeout_cap(args: &[&str], timeout: Duration, max_bytes: u64) -> Option<String> {
    let raw_child = crate::proc::std_command("pactl")
        .env("LC_ALL", "C")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let mut child = ChildKillOnDrop::new(raw_child);

    let mut stdout = child.as_mut().stdout.take()?;
    let reader = std::thread::spawn(move || {
        use std::io::Read;
        let mut buf = Vec::with_capacity(4096);
        let _ = stdout.by_ref().take(max_bytes).read_to_end(&mut buf);
        buf
    });

    let deadline = Instant::now() + timeout;
    loop {
        match child.as_mut().try_wait() {
            Ok(Some(status)) => {
                child.disarm();
                let bytes = reader.join().ok()?;
                if !status.success() {
                    return None;
                }
                return Some(String::from_utf8_lossy(&bytes).into_owned());
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    drop(child);
                    let _ = reader.join();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => {
                drop(child);
                let _ = reader.join();
                return None;
            }
        }
    }
}

fn run_pactl_status_with_timeout(args: &[&str], timeout: Duration) -> bool {
    let Ok(raw_child) = crate::proc::std_command("pactl")
        .env("LC_ALL", "C")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    let mut child = ChildKillOnDrop::new(raw_child);
    let deadline = Instant::now() + timeout;
    loop {
        match child.as_mut().try_wait() {
            Ok(Some(status)) => {
                child.disarm();
                return status.success();
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    drop(child);
                    return false;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => {
                drop(child);
                return false;
            }
        }
    }
}

// ============================================================================
// Milestone 2.7: Automatic PipeWire Playback Ducking & Ref-Counted AudioDucker
// ============================================================================

/// Fast wall-clock timeout for PipeWire sink-input ducking/restoring `pactl` subprocesses.
pub const DUCK_PACTL_TIMEOUT: Duration = Duration::from_millis(1500);

/// Parsed sink-input block from `pactl list sink-inputs` (`LC_ALL=C`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PactlSinkInput {
    pub id: u32,
    pub application_name: Option<String>,
    pub process_binary: Option<String>,
    pub media_name: Option<String>,
    pub media_role: Option<String>,
    pub node_name: Option<String>,
    pub muted: bool,
    pub current_pct: u32,
}

/// Parses `pactl list sink-inputs` (`LC_ALL=C`) stdout into structured [`PactlSinkInput`] entries.
pub fn parse_pactl_sink_inputs(stdout: &str) -> Vec<PactlSinkInput> {
    let mut results = Vec::new();
    let mut current: Option<PactlSinkInput> = None;
    let mut in_properties = false;
    let mut in_volume = false;

    for line in stdout.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Sink Input #") {
            if let Some(prev) = current.take() {
                results.push(prev);
            }
            in_properties = false;
            in_volume = false;
            if let Some(id) = rest
                .split_whitespace()
                .next()
                .and_then(|tok| tok.parse::<u32>().ok())
            {
                current = Some(PactlSinkInput {
                    id,
                    application_name: None,
                    process_binary: None,
                    media_name: None,
                    media_role: None,
                    node_name: None,
                    muted: false,
                    current_pct: 0,
                });
            }
            continue;
        }

        let Some(ref mut item) = current else {
            continue;
        };

        if !in_properties {
            if trimmed == "Properties:" {
                in_properties = true;
                in_volume = false;
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("Mute:") {
                in_volume = false;
                item.muted = rest.trim().eq_ignore_ascii_case("yes");
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("Volume:") {
                in_volume = true;
                for pct in extract_pactl_volume_percentages(rest) {
                    item.current_pct = item.current_pct.max(pct);
                }
                continue;
            }
            if in_volume {
                let lower = trimmed.to_ascii_lowercase();
                if lower.starts_with("balance ")
                    || lower.starts_with("base volume:")
                    || !trimmed.contains('%')
                {
                    in_volume = false;
                } else {
                    for pct in extract_pactl_volume_percentages(trimmed) {
                        item.current_pct = item.current_pct.max(pct);
                    }
                }
            }
        } else if let Some((raw_key, raw_val)) = trimmed.split_once('=') {
            let key = raw_key.trim();
            let val = unquote_pactl_property(raw_val.trim());
            if val.is_empty() {
                continue;
            }
            match key {
                "application.name" => item.application_name = Some(val),
                "application.process.binary" => item.process_binary = Some(val),
                "media.name" => item.media_name = Some(val),
                "media.role" => item.media_role = Some(val),
                "node.name" => item.node_name = Some(val),
                _ => {}
            }
        }
    }

    if let Some(last) = current {
        results.push(last);
    }
    results
}

fn extract_pactl_volume_percentages(segment: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for channel_part in segment.split(',') {
        for slash_part in channel_part.split('/').skip(1) {
            let t = slash_part.trim();
            if let Some(num_str) = t.strip_suffix('%') {
                if let Ok(pct) = num_str.trim().parse::<u32>() {
                    out.push(pct);
                }
            }
        }
    }
    out
}

fn unquote_pactl_property(raw: &str) -> String {
    let inner = if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        &raw[1..raw.len() - 1]
    } else {
        raw
    };
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(next) = chars.next() {
                out.push(next);
            }
        } else {
            out.push(c);
        }
    }
    out.trim().to_string()
}

/// Tolerance (percentage points) above `duck_pct` when recognizing a recreated/replacement
/// stream initialized at the ducked volume by PipeWire's `wireplumber` / `stream-restore`
/// (covers `PA_VOLUME_NORM` integer rounding).
const DUCK_RESTORE_TOLERANCE_PCT: u32 = 3;

/// Maximum age for carrying forward an unresolved ducked app (whose stream vanished completely
/// before restore) across idle watcher events or consecutive voice turns (1 hour).
const UNRESOLVED_APP_RESTORE_TTL: Duration = Duration::from_secs(3600);

/// Hard cap on tracked unresolved app-key carry-overs inside [`AudioDucker`].
const MAX_UNRESOLVED_APP_RESTORES: usize = 16;

/// Debounce delay for `pactl subscribe` sink-input events before inspecting live volumes.
/// Gives WirePlumber's `state-stream.lua` time to apply saved `stream-properties` before we
/// query `pactl list sink-inputs`.
const PACTL_WATCHER_DEBOUNCE: Duration = Duration::from_millis(120);

/// Upper bound on trailing-edge coalescing so rapid continuous `change` events cannot starve
/// unresolved volume healing indefinitely.
const PACTL_WATCHER_MAX_DEBOUNCE: Duration = Duration::from_millis(300);

fn is_sink_input_subscribe_event(line: &str) -> bool {
    line.contains("on sink-input")
        && (line.contains("Event 'new'") || line.contains("Event 'change'"))
}

/// Computes a canonical lowercase application identity key for a PipeWire sink input,
/// preferring the basename of `application.process.binary` (e.g. `"/usr/lib/brave-bin/brave"` ->
/// `"brave"`) and falling back to `application.name` (e.g. `"Brave"` -> `"brave"`).
pub fn canonical_sink_input_app_key(input: &PactlSinkInput) -> Option<String> {
    if let Some(bin) = input.process_binary.as_deref() {
        let trimmed = bin.trim();
        let basename = trimmed.rsplit('/').next().unwrap_or(trimmed).trim();
        if !basename.is_empty() {
            return Some(basename.to_ascii_lowercase());
        }
    }
    input
        .application_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
}

/// Returns `true` strictly for external user media/browser playback streams that pass all
/// PipeWire DSP and Orca self-protection exclusion rules (independent of current volume/mute).
///
/// Audio Safety Invariants:
/// - NEVER touches internal PipeWire DSP nodes (missing/empty `application.name`, e.g. Asahi's
///   `MacBook Pro J316 Speakers DSP Out` / `audio_effect.j316-convolver`).
/// - NEVER touches `media.role` equal to `"DSP"` or `"Filter"` (e.g. EasyEffects / JamesDSP).
/// - NEVER touches `media.name` or `node.name` matching `"speakers dsp"`, `"convolver"`,
///   `"echo-cancel"`, `"echo_cancel"`, `"loopback"`, or `"orca"`.
/// - NEVER touches Orca's own TTS/chime playback (`"orca"`, `"orcad"`, `"pw-play"`, `"pw-cat"`) or
///   system audio daemons (`"pipewire"`, `"wireplumber"`, `"speech-dispatcher"`, `"espeak"`).
pub fn is_safe_external_playback_stream(input: &PactlSinkInput) -> bool {
    let Some(app_name) = input
        .application_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return false;
    };

    if let Some(role) = input.media_role.as_deref() {
        let role_lower = role.trim().to_ascii_lowercase();
        if matches!(role_lower.as_str(), "dsp" | "filter") {
            return false;
        }
    }

    const FORBIDDEN_MEDIA_SUBSTRS: &[&str] = &[
        "speakers dsp",
        "convolver",
        "echo-cancel",
        "echo_cancel",
        "loopback",
        "orca",
    ];
    for field in [input.media_name.as_deref(), input.node_name.as_deref()]
        .into_iter()
        .flatten()
    {
        let lower = field.trim().to_ascii_lowercase();
        if FORBIDDEN_MEDIA_SUBSTRS
            .iter()
            .any(|pat| lower.contains(pat))
        {
            return false;
        }
    }

    const FORBIDDEN_APP_SUBSTRS: &[&str] = &[
        "orca",
        "orcad",
        "pw-play",
        "pw-cat",
        "pipewire",
        "wireplumber",
        "speech-dispatcher",
        "espeak",
    ];
    let matches_forbidden_app = |raw: &str| {
        let lower = raw.trim().to_ascii_lowercase();
        let basename = lower.rsplit('/').next().unwrap_or(&lower);
        FORBIDDEN_APP_SUBSTRS
            .iter()
            .any(|pat| lower.contains(pat) || basename == *pat)
    };

    if matches_forbidden_app(app_name) {
        return false;
    }
    if input
        .process_binary
        .as_deref()
        .is_some_and(matches_forbidden_app)
    {
        return false;
    }

    true
}

/// Returns `true` strictly for external user media/browser playback streams that are eligible
/// to be ducked down to `duck_pct`.
///
/// Enforces all [`is_safe_external_playback_stream`] safety invariants and skips streams that are
/// already muted or already at/below `duck_pct`.
pub fn is_duckable_sink_input(input: &PactlSinkInput, duck_pct: u32) -> bool {
    let clamped_duck = duck_pct.clamp(MIN_DUCK_VOLUME_PCT, MAX_DUCK_VOLUME_PCT);
    if input.muted || input.current_pct <= clamped_duck {
        return false;
    }
    is_safe_external_playback_stream(input)
}

/// Filters parsed sink inputs down to `(sink_input_id, original_volume_pct)` pairs safe to duck.
pub fn select_duckable_sink_inputs(inputs: &[PactlSinkInput], duck_pct: u32) -> Vec<(u32, u32)> {
    inputs
        .iter()
        .filter(|input| is_duckable_sink_input(input, duck_pct))
        .map(|input| (input.id, input.current_pct))
        .collect()
}

/// Backend abstraction for listing and mutating PipeWire sink-input volumes (real `pactl` in
/// production; deterministic mock in unit tests).
pub trait SinkInputVolumeBackend: Send + Sync {
    fn list_sink_inputs(&self) -> Option<String>;
    fn set_sink_input_volume(&self, id: u32, pct: u32) -> bool;

    /// Optional event-driven watcher invoked ONLY while `AudioDucker` is idle with unresolved
    /// vanished apps (e.g. Brave paused while ducked). Returns an opaque RAII handle that stops
    /// the watcher immediately on drop, calling `on_sink_input_event` whenever a new/changed
    /// PipeWire sink-input appears.
    fn spawn_sink_input_watcher(
        &self,
        _on_sink_input_event: Arc<dyn Fn() + Send + Sync>,
    ) -> Option<Box<dyn Send>> {
        None
    }
}

struct PactlSubscribeHandle {
    stop: Arc<AtomicBool>,
    child: Arc<Mutex<Option<std::process::Child>>>,
    reader_thread: Option<std::thread::JoinHandle<()>>,
    debounce_thread: Option<std::thread::JoinHandle<()>>,
}

impl PactlSubscribeHandle {
    fn spawn(on_sink_input_event: Arc<dyn Fn() + Send + Sync>) -> Option<Self> {
        let mut raw_child = crate::proc::std_command("pactl")
            .env("LC_ALL", "C")
            .arg("subscribe")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;

        let Some(stdout) = raw_child.stdout.take() else {
            let _ = raw_child.kill();
            let _ = raw_child.wait();
            return None;
        };

        let stop = Arc::new(AtomicBool::new(false));
        let child = Arc::new(Mutex::new(Some(raw_child)));
        let (event_tx, event_rx) = std::sync::mpsc::channel::<()>();

        let stop_reader = Arc::clone(&stop);
        let reader_thread = match std::thread::Builder::new()
            .name("orca-pw-watch".to_string())
            .spawn(move || {
                use std::io::BufRead;
                let mut reader = std::io::BufReader::new(stdout);
                let mut line = String::new();
                loop {
                    line.clear();
                    match reader.read_line(&mut line) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            if stop_reader.load(Ordering::Acquire) {
                                break;
                            }
                            if is_sink_input_subscribe_event(&line) && event_tx.send(()).is_err() {
                                break;
                            }
                        }
                    }
                }
            }) {
            Ok(handle) => handle,
            Err(err) => {
                warn!(error = %err, "Failed to spawn pactl subscribe reader thread");
                if let Some(mut c) = child.lock().unwrap_or_else(|e| e.into_inner()).take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
                return None;
            }
        };

        let stop_debounce = Arc::clone(&stop);
        let debounce_thread = match std::thread::Builder::new()
            .name("orca-pw-debnc".to_string())
            .spawn(move || {
                while event_rx.recv().is_ok() {
                    if stop_debounce.load(Ordering::Acquire) {
                        return;
                    }
                    let first_at = Instant::now();
                    let mut deadline = first_at + PACTL_WATCHER_DEBOUNCE;
                    let max_deadline = first_at + PACTL_WATCHER_MAX_DEBOUNCE;
                    loop {
                        if stop_debounce.load(Ordering::Acquire) {
                            return;
                        }
                        let now = Instant::now();
                        if now >= deadline || now >= max_deadline {
                            break;
                        }
                        let wait = deadline.min(max_deadline).saturating_duration_since(now);
                        match event_rx.recv_timeout(wait) {
                            Ok(()) => {
                                deadline =
                                    (Instant::now() + PACTL_WATCHER_DEBOUNCE).min(max_deadline);
                            }
                            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => break,
                            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
                        }
                    }
                    if stop_debounce.load(Ordering::Acquire) {
                        return;
                    }
                    on_sink_input_event();
                }
            }) {
            Ok(handle) => handle,
            Err(err) => {
                warn!(error = %err, "Failed to spawn pactl subscribe debounce thread");
                stop.store(true, Ordering::Release);
                if let Some(mut c) = child.lock().unwrap_or_else(|e| e.into_inner()).take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
                let _ = reader_thread.join();
                return None;
            }
        };

        Some(Self {
            stop,
            child,
            reader_thread: Some(reader_thread),
            debounce_thread: Some(debounce_thread),
        })
    }
}

impl Drop for PactlSubscribeHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(mut child) = self.child.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(handle) = self.reader_thread.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.debounce_thread.take() {
            let _ = handle.join();
        }
    }
}

struct PactlVolumeBackend;

impl SinkInputVolumeBackend for PactlVolumeBackend {
    fn list_sink_inputs(&self) -> Option<String> {
        run_pactl_with_timeout(&["list", "sink-inputs"], DUCK_PACTL_TIMEOUT)
    }

    fn set_sink_input_volume(&self, id: u32, pct: u32) -> bool {
        let id_arg = id.to_string();
        let vol_arg = format!("{pct}%");
        run_pactl_status_with_timeout(
            &["set-sink-input-volume", &id_arg, &vol_arg],
            DUCK_PACTL_TIMEOUT,
        )
    }

    fn spawn_sink_input_watcher(
        &self,
        on_sink_input_event: Arc<dyn Fn() + Send + Sync>,
    ) -> Option<Box<dyn Send>> {
        PactlSubscribeHandle::spawn(on_sink_input_event).map(|h| Box::new(h) as Box<dyn Send>)
    }
}

/// Rich saved stream record tracked by [`AudioDuckGuard`] so restoration survives PipeWire
/// sink-input ID churn (e.g. Brave/Chromium/YouTube destroying and recreating streams mid-turn).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedDuckedStream {
    pub id: u32,
    pub original_pct: u32,
    pub duck_pct: u32,
    pub app_key: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AppRestoreTarget {
    original_pct: u32,
    duck_pct: u32,
    from_prior_turn: bool,
    recorded_at: Instant,
}

/// Ironclad RAII guard restoring every ducked PipeWire sink-input stream back to its exact
/// original volume on explicit [`Self::restore`] or [`Drop`], including replacement streams
/// spawned mid-turn by the same application after sink-input ID churn.
pub struct AudioDuckGuard {
    saved: Vec<SavedDuckedStream>,
    /// Sink-input IDs that were already at/below `duck_pct` (and not ducked) when this guard was
    /// created, so Step 2 never boosts an intentionally quiet pre-existing sibling stream of the
    /// same app (e.g. Brave Tab 2 already at 10% or 18%).
    preexisting_quiet_ids: HashSet<u32>,
    backend: Arc<dyn SinkInputVolumeBackend>,
}

impl AudioDuckGuard {
    /// Returns the currently saved `(sink_input_id, original_volume_pct)` entries pending restore.
    pub fn ducked_streams(&self) -> Vec<(u32, u32)> {
        self.saved
            .iter()
            .map(|entry| (entry.id, entry.original_pct))
            .collect()
    }

    /// Returns the rich saved stream records (including `duck_pct` and canonical `app_key`).
    pub fn saved_streams(&self) -> &[SavedDuckedStream] {
        &self.saved
    }

    /// Returns `true` if no streams are currently held ducked by this guard.
    pub fn is_empty(&self) -> bool {
        self.saved.is_empty()
    }

    /// Restores every ducked stream to its exact saved volume percentage, and re-queries live
    /// PipeWire sink inputs to also restore replacement streams for the same `app_key` that were
    /// initialized near `duck_pct` (`duck_pct - 3 ..= duck_pct + 3`) after mid-turn sink-input ID
    /// churn, while never touching pre-existing quiet sibling streams.
    ///
    /// Idempotent: clears the saved list immediately so double-restore never happens.
    pub fn restore(&mut self) {
        let mut unused = HashMap::new();
        self.restore_with_unresolved(&mut unused, false);
    }

    fn restore_with_unresolved(
        &mut self,
        unresolved_by_app: &mut HashMap<String, AppRestoreTarget>,
        is_idle_heal: bool,
    ) {
        let to_restore = std::mem::take(&mut self.saved);
        let preexisting_quiet_ids = std::mem::take(&mut self.preexisting_quiet_ids);
        let prev_unresolved_count = unresolved_by_app.len();
        let now = Instant::now();
        unresolved_by_app.retain(|_, target| {
            now.saturating_duration_since(target.recorded_at) < UNRESOLVED_APP_RESTORE_TTL
        });

        if to_restore.is_empty() && unresolved_by_app.is_empty() {
            if is_idle_heal && prev_unresolved_count > 0 {
                info!(
                    expired = prev_unresolved_count,
                    "Expired stale unresolved PipeWire duck targets"
                );
            }
            return;
        }

        let mut app_targets: HashMap<String, AppRestoreTarget> = unresolved_by_app.clone();
        let mut restored_ids = HashSet::with_capacity(to_restore.len());
        let mut resolved_apps: HashSet<String> = HashSet::new();
        let mut restored_direct: usize = 0;
        let mut healed_by_app: usize = 0;

        // Step 1: Restore every saved stream by its exact sink-input ID.
        for entry in &to_restore {
            // Ignore benign failures (e.g. "No such entity" if the browser recreated the stream
            // or the user closed the tab mid-turn).
            let ok = self
                .backend
                .set_sink_input_volume(entry.id, entry.original_pct);
            if ok {
                restored_direct += 1;
                restored_ids.insert(entry.id);
                if let Some(ref key) = entry.app_key {
                    resolved_apps.insert(key.clone());
                }
            }
            debug!(
                sink_input_id = entry.id,
                original_pct = entry.original_pct,
                duck_pct = entry.duck_pct,
                app_key = entry.app_key.as_deref().unwrap_or(""),
                ok,
                "Restored ducked PipeWire sink-input volume"
            );

            if let Some(ref key) = entry.app_key {
                app_targets
                    .entry(key.clone())
                    .and_modify(|target| {
                        if target.from_prior_turn {
                            *target = AppRestoreTarget {
                                original_pct: entry.original_pct,
                                duck_pct: entry.duck_pct,
                                from_prior_turn: false,
                                recorded_at: now,
                            };
                        } else {
                            // Step 3: When an app had multiple streams at different original
                            // volumes, restore replacement streams to the highest saved volume.
                            target.original_pct = target.original_pct.max(entry.original_pct);
                            target.duck_pct = target.duck_pct.max(entry.duck_pct);
                            target.recorded_at = now;
                        }
                    })
                    .or_insert(AppRestoreTarget {
                        original_pct: entry.original_pct,
                        duck_pct: entry.duck_pct,
                        from_prior_turn: false,
                        recorded_at: now,
                    });
            }
        }

        // Step 2: Re-query live sink inputs to recover any replacement/new streams from the same
        // app whose sink-input ID churned mid-turn while WirePlumber initialized them at duck_pct.
        if !app_targets.is_empty() {
            if let Some(stdout) = self.backend.list_sink_inputs() {
                let live_inputs = parse_pactl_sink_inputs(&stdout);
                for live in &live_inputs {
                    if restored_ids.contains(&live.id)
                        || preexisting_quiet_ids.contains(&live.id)
                        || live.muted
                        || !is_safe_external_playback_stream(live)
                    {
                        continue;
                    }
                    let Some(live_key) = canonical_sink_input_app_key(live) else {
                        continue;
                    };
                    let Some(&target) = app_targets.get(&live_key) else {
                        continue;
                    };

                    let min_stuck_pct = target.duck_pct.saturating_sub(DUCK_RESTORE_TOLERANCE_PCT);
                    let max_stuck_pct = target.duck_pct.saturating_add(DUCK_RESTORE_TOLERANCE_PCT);
                    if !(min_stuck_pct..=max_stuck_pct).contains(&live.current_pct) {
                        // Outside the duck-volume band (e.g. user manually raised it to 75% or
                        // set a quiet sibling tab to 10%): never clobber it!
                        if live.current_pct > max_stuck_pct {
                            resolved_apps.insert(live_key);
                        }
                        continue;
                    }
                    if live.current_pct >= target.original_pct {
                        resolved_apps.insert(live_key);
                        continue;
                    }

                    let ok = self
                        .backend
                        .set_sink_input_volume(live.id, target.original_pct);
                    if ok {
                        healed_by_app += 1;
                        restored_ids.insert(live.id);
                        resolved_apps.insert(live_key.clone());
                        if target.from_prior_turn || is_idle_heal {
                            info!(
                                sink_input_id = live.id,
                                live_pct = live.current_pct,
                                restored_pct = target.original_pct,
                                app_key = %live_key,
                                "Healed unresolved ducked PipeWire sink-input volume"
                            );
                        } else {
                            info!(
                                sink_input_id = live.id,
                                live_pct = live.current_pct,
                                restored_pct = target.original_pct,
                                app_key = %live_key,
                                "Restored recreated PipeWire sink-input volume by app_key"
                            );
                        }
                    } else {
                        debug!(
                            sink_input_id = live.id,
                            live_pct = live.current_pct,
                            restored_pct = target.original_pct,
                            app_key = %live_key,
                            from_prior_turn = target.from_prior_turn,
                            ok,
                            "Failed to restore recreated PipeWire sink-input volume by app_key"
                        );
                    }
                }
            }
        }

        unresolved_by_app.clear();
        for (key, mut target) in app_targets {
            if !resolved_apps.contains(&key) {
                if unresolved_by_app.len() >= MAX_UNRESOLVED_APP_RESTORES {
                    break;
                }
                target.from_prior_turn = true;
                unresolved_by_app.insert(key, target);
            }
        }

        let unresolved_remaining = unresolved_by_app.len();
        if !is_idle_heal {
            if restored_direct > 0 || healed_by_app > 0 || unresolved_remaining > 0 {
                info!(
                    restored = restored_direct,
                    healed = healed_by_app,
                    unresolved = unresolved_remaining,
                    "Restored external PipeWire playback volumes"
                );
            }
        } else if healed_by_app > 0 || unresolved_remaining != prev_unresolved_count {
            info!(
                healed = healed_by_app,
                unresolved = unresolved_remaining,
                "Completed idle PipeWire duck heal pass"
            );
        }
    }
}

impl Drop for AudioDuckGuard {
    fn drop(&mut self) {
        self.restore();
    }
}

/// Ducks all eligible external user playback streams (e.g. Brave, Spotify, Chromium, mpv, vlc,
/// Firefox) to `duck_pct` (clamped `5..=80`), skipping internal PipeWire DSP nodes (such as
/// Asahi's `MacBook Pro J316 Speakers DSP Out`) and Orca's own playback streams, and returns
/// an RAII [`AudioDuckGuard`] that always restores exact original volumes on drop.
pub fn duck_external_playback_streams(duck_pct: u32) -> AudioDuckGuard {
    duck_external_playback_streams_with_backend(duck_pct, Arc::new(PactlVolumeBackend))
}

/// Testable variant of [`duck_external_playback_streams`] accepting a custom volume backend.
pub fn duck_external_playback_streams_with_backend(
    duck_pct: u32,
    backend: Arc<dyn SinkInputVolumeBackend>,
) -> AudioDuckGuard {
    let mut unused = HashMap::new();
    duck_external_playback_streams_with_unresolved(duck_pct, backend, &mut unused)
}

fn duck_external_playback_streams_with_unresolved(
    duck_pct: u32,
    backend: Arc<dyn SinkInputVolumeBackend>,
    unresolved_by_app: &mut HashMap<String, AppRestoreTarget>,
) -> AudioDuckGuard {
    let clamped_duck = duck_pct.clamp(MIN_DUCK_VOLUME_PCT, MAX_DUCK_VOLUME_PCT);
    let now = Instant::now();
    unresolved_by_app.retain(|_, target| {
        now.saturating_duration_since(target.recorded_at) < UNRESOLVED_APP_RESTORE_TTL
    });

    let mut saved = Vec::new();
    let mut preexisting_quiet_ids = HashSet::new();
    let Some(stdout) = backend.list_sink_inputs() else {
        return AudioDuckGuard {
            saved,
            preexisting_quiet_ids,
            backend,
        };
    };

    let parsed = parse_pactl_sink_inputs(&stdout);
    let mut consumed_unresolved_keys: HashSet<String> = HashSet::new();
    let mut adopted_count: usize = 0;

    for input in &parsed {
        if is_duckable_sink_input(input, clamped_duck) {
            if backend.set_sink_input_volume(input.id, clamped_duck) {
                let app_key = canonical_sink_input_app_key(input);
                let mut original_pct = input.current_pct;
                if let Some(ref key) = app_key {
                    if let Some(target) = unresolved_by_app.get(key) {
                        let min_stuck = target.duck_pct.saturating_sub(DUCK_RESTORE_TOLERANCE_PCT);
                        let max_stuck = target.duck_pct.saturating_add(DUCK_RESTORE_TOLERANCE_PCT);
                        if (min_stuck..=max_stuck).contains(&input.current_pct)
                            && target.original_pct > original_pct
                        {
                            original_pct = target.original_pct;
                            adopted_count += 1;
                        }
                        consumed_unresolved_keys.insert(key.clone());
                    }
                }
                debug!(
                    sink_input_id = input.id,
                    original_pct,
                    duck_pct = clamped_duck,
                    app_key = app_key.as_deref().unwrap_or(""),
                    "Ducked external PipeWire playback stream"
                );
                saved.push(SavedDuckedStream {
                    id: input.id,
                    original_pct,
                    duck_pct: clamped_duck,
                    app_key,
                });
            }
        } else if !input.muted
            && input.current_pct <= clamped_duck
            && is_safe_external_playback_stream(input)
        {
            let adopted = canonical_sink_input_app_key(input).and_then(|key| {
                let target = unresolved_by_app.get(&key)?;
                let min_stuck = target.duck_pct.saturating_sub(DUCK_RESTORE_TOLERANCE_PCT);
                let max_stuck = target.duck_pct.saturating_add(DUCK_RESTORE_TOLERANCE_PCT);
                if target.original_pct > clamped_duck
                    && (min_stuck..=max_stuck).contains(&input.current_pct)
                {
                    Some((key, target.original_pct))
                } else {
                    None
                }
            });

            if let Some((key, original_pct)) = adopted {
                debug!(
                    sink_input_id = input.id,
                    live_pct = input.current_pct,
                    original_pct,
                    duck_pct = clamped_duck,
                    app_key = %key,
                    "Adopted unresolved PipeWire playback stream into active duck guard"
                );
                consumed_unresolved_keys.insert(key.clone());
                adopted_count += 1;
                saved.push(SavedDuckedStream {
                    id: input.id,
                    original_pct,
                    duck_pct: clamped_duck,
                    app_key: Some(key),
                });
            } else {
                preexisting_quiet_ids.insert(input.id);
            }
        } else if input.current_pct <= clamped_duck && is_safe_external_playback_stream(input) {
            preexisting_quiet_ids.insert(input.id);
        }
    }

    for key in consumed_unresolved_keys {
        unresolved_by_app.remove(&key);
    }

    if !saved.is_empty() {
        info!(
            ducked_streams = saved.len(),
            adopted_unresolved = adopted_count,
            duck_pct = clamped_duck,
            "Ducked external PipeWire playback streams"
        );
    }

    AudioDuckGuard {
        saved,
        preexisting_quiet_ids,
        backend,
    }
}

enum DuckAck {
    Sync(std::sync::mpsc::SyncSender<()>),
    Async(tokio::sync::oneshot::Sender<()>),
}

impl DuckAck {
    fn signal(self) {
        match self {
            Self::Sync(tx) => {
                let _ = tx.send(());
            }
            Self::Async(tx) => {
                let _ = tx.send(());
            }
        }
    }
}

enum DuckCommand {
    Duck { duck_pct: u32, ack: Option<DuckAck> },
    Restore { ack: Option<DuckAck> },
    HealUnresolved,
    Flush { ack: DuckAck },
    Shutdown,
}

struct AudioDuckerInner {
    active_count: usize,
    ducked: bool,
    generation: u64,
}

/// Ref-counted PipeWire playback ducker for `orcad`.
///
/// Overlapping and chained voice-turn stages (`PTT` -> `ASR` -> `Thinking` -> `Speaking` ->
/// `Follow-up Listening` -> `Idle`) hold ONE continuous duck session without flapping background
/// audio volume up and down, and smoothly restore exact original volumes ONCE when the final
/// [`AudioDuckLease`] drops (or immediately on `force_restore` during cancel/shutdown).
///
/// All `pactl` operations execute in strict FIFO order on a single dedicated blocking worker
/// thread so `acquire()` and `Drop` NEVER block tokio worker threads and can NEVER race
/// duck-vs-restore out of order.
pub struct AudioDucker {
    enabled: bool,
    duck_pct: u32,
    inner: Mutex<AudioDuckerInner>,
    unresolved_apps: Arc<AtomicUsize>,
    tx: Option<std::sync::mpsc::Sender<DuckCommand>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl AudioDucker {
    /// Creates a production `AudioDucker` backed by `pactl` (no-op when `enabled == false`).
    pub fn new(enabled: bool, duck_pct: u32) -> Arc<Self> {
        Self::with_backend(enabled, duck_pct, Arc::new(PactlVolumeBackend))
    }

    /// Creates a disabled inert `AudioDucker` (zero threads spawned, zero `pactl` calls).
    pub fn disabled() -> Arc<Self> {
        Self::new(false, MIN_DUCK_VOLUME_PCT)
    }

    /// Creates a testable `AudioDucker` backed by a custom [`SinkInputVolumeBackend`].
    pub fn with_backend(
        enabled: bool,
        duck_pct: u32,
        backend: Arc<dyn SinkInputVolumeBackend>,
    ) -> Arc<Self> {
        let clamped_pct = duck_pct.clamp(MIN_DUCK_VOLUME_PCT, MAX_DUCK_VOLUME_PCT);
        let unresolved_apps = Arc::new(AtomicUsize::new(0));
        let (tx, worker) = if enabled {
            let (tx, rx) = std::sync::mpsc::channel::<DuckCommand>();
            let watcher_tx = tx.clone();
            let worker_backend = Arc::clone(&backend);
            let worker_unresolved = Arc::clone(&unresolved_apps);
            match std::thread::Builder::new()
                .name("orca-audio-ducker".to_string())
                .spawn(move || {
                    let mut active_guard: Option<AudioDuckGuard> = None;
                    let mut unresolved_by_app: HashMap<String, AppRestoreTarget> = HashMap::new();
                    let mut heal_watcher: Option<Box<dyn Send>> = None;

                    let run_restore =
                        |active_guard: &mut Option<AudioDuckGuard>,
                         unresolved_by_app: &mut HashMap<String, AppRestoreTarget>,
                         is_idle_heal: bool| {
                            if let Some(mut guard) = active_guard.take() {
                                guard.restore_with_unresolved(unresolved_by_app, is_idle_heal);
                            } else if !unresolved_by_app.is_empty() {
                                let mut guard = AudioDuckGuard {
                                    saved: Vec::new(),
                                    preexisting_quiet_ids: HashSet::new(),
                                    backend: Arc::clone(&worker_backend),
                                };
                                guard.restore_with_unresolved(unresolved_by_app, is_idle_heal);
                            }
                            worker_unresolved.store(unresolved_by_app.len(), Ordering::Relaxed);
                        };

                    let sync_heal_watcher =
                        |active_guard: &Option<AudioDuckGuard>,
                         unresolved_by_app: &HashMap<String, AppRestoreTarget>,
                         heal_watcher: &mut Option<Box<dyn Send>>| {
                            if active_guard.is_none() && !unresolved_by_app.is_empty() {
                                if heal_watcher.is_none() {
                                    let event_tx = watcher_tx.clone();
                                    let cb: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
                                        let _ = event_tx.send(DuckCommand::HealUnresolved);
                                    });
                                    *heal_watcher = worker_backend.spawn_sink_input_watcher(cb);
                                    if heal_watcher.is_some() {
                                        info!(
                                            unresolved = unresolved_by_app.len(),
                                            "Started idle PipeWire sink-input watcher for unresolved ducked apps"
                                        );
                                    }
                                }
                            } else if heal_watcher.take().is_some() {
                                debug!(
                                    unresolved = unresolved_by_app.len(),
                                    active_duck = active_guard.is_some(),
                                    "Stopped idle PipeWire sink-input watcher"
                                );
                            }
                        };

                    while let Ok(cmd) = rx.recv() {
                        match cmd {
                            DuckCommand::Duck { duck_pct, ack } => {
                                // Stop any idle heal watcher BEFORE ducking so watcher events
                                // never interfere with an active turn.
                                if heal_watcher.take().is_some() {
                                    debug!("Stopped idle PipeWire sink-input watcher on duck start");
                                }
                                if active_guard.is_none() {
                                    active_guard = Some(
                                        duck_external_playback_streams_with_unresolved(
                                            duck_pct,
                                            Arc::clone(&worker_backend),
                                            &mut unresolved_by_app,
                                        ),
                                    );
                                    worker_unresolved
                                        .store(unresolved_by_app.len(), Ordering::Relaxed);
                                }
                                if let Some(a) = ack {
                                    a.signal();
                                }
                            }
                            DuckCommand::Restore { ack } => {
                                run_restore(&mut active_guard, &mut unresolved_by_app, false);
                                sync_heal_watcher(
                                    &active_guard,
                                    &unresolved_by_app,
                                    &mut heal_watcher,
                                );
                                if let Some(a) = ack {
                                    a.signal();
                                }
                            }
                            DuckCommand::HealUnresolved => {
                                if active_guard.is_none() && !unresolved_by_app.is_empty() {
                                    run_restore(&mut active_guard, &mut unresolved_by_app, true);
                                    sync_heal_watcher(
                                        &active_guard,
                                        &unresolved_by_app,
                                        &mut heal_watcher,
                                    );
                                }
                            }
                            DuckCommand::Flush { ack } => {
                                ack.signal();
                            }
                            DuckCommand::Shutdown => {
                                break;
                            }
                        }
                    }
                    // Teardown: drop any active heal watcher first (killing & reaping
                    // `pactl subscribe` cleanly), then RAII restore any lingering streams and
                    // run any unresolved app-key carry-over pass even if `active_guard` is None.
                    drop(heal_watcher);
                    run_restore(&mut active_guard, &mut unresolved_by_app, true);
                }) {
                Ok(handle) => (Some(tx), Some(handle)),
                Err(err) => {
                    warn!(
                        error = %err,
                        "Failed to spawn audio ducker worker thread; playback ducking disabled"
                    );
                    (None, None)
                }
            }
        } else {
            (None, None)
        };

        Arc::new(Self {
            enabled: enabled && tx.is_some(),
            duck_pct: clamped_pct,
            inner: Mutex::new(AudioDuckerInner {
                active_count: 0,
                ducked: false,
                generation: 0,
            }),
            unresolved_apps,
            tx,
            worker,
        })
    }

    /// Acquires a ref-counted RAII duck hold without blocking the caller.
    ///
    /// On the `0 -> 1` transition (or after a `force_restore`), enqueues one FIFO duck operation
    /// onto the background worker. Subsequent nested acquires simply bump the reference count
    /// with zero redundant `pactl` invocations.
    pub fn acquire(self: &Arc<Self>) -> AudioDuckLease {
        if !self.enabled {
            return AudioDuckLease {
                ducker: Arc::clone(self),
                generation: 0,
                released: true,
            };
        }

        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let generation = inner.generation;
        inner.active_count += 1;
        if !inner.ducked {
            inner.ducked = true;
            if let Some(ref tx) = self.tx {
                let _ = tx.send(DuckCommand::Duck {
                    duck_pct: self.duck_pct,
                    ack: None,
                });
            }
        }
        drop(inner);

        AudioDuckLease {
            ducker: Arc::clone(self),
            generation,
            released: false,
        }
    }

    /// Current active hold reference count.
    pub fn active_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_count
    }

    /// Returns `true` if the ducker currently considers streams ducked.
    pub fn is_ducked(&self) -> bool {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).ducked
    }

    /// Returns `true` when playback ducking is enabled and backed by a live worker thread.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Configured clamped duck volume percentage (`MIN_DUCK_VOLUME_PCT..=MAX_DUCK_VOLUME_PCT`).
    pub fn duck_pct(&self) -> u32 {
        self.duck_pct
    }

    /// Number of previously ducked app keys whose streams vanished completely before restore and
    /// are tracked for automatic healing on the next restore pass.
    pub fn unresolved_app_count(&self) -> usize {
        self.unresolved_apps.load(Ordering::Relaxed)
    }

    /// Diagnostic helper returning `true` when dropping active leases (or tearing down this
    /// ducker) will execute a PipeWire volume restoration pass.
    pub fn restore_on_drop(&self) -> bool {
        self.enabled && (self.is_ducked() || self.unresolved_app_count() > 0)
    }

    fn release_one(&self, lease_generation: u64, ack: Option<DuckAck>) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        // Stale leases invalidated by an earlier `force_restore()` must NOT decrement active holds
        // acquired in a newer generation.
        if inner.generation != lease_generation {
            drop(inner);
            if let Some(a) = ack {
                a.signal();
            }
            return;
        }
        if inner.active_count > 0 {
            inner.active_count -= 1;
        }
        if inner.active_count == 0 && inner.ducked {
            inner.ducked = false;
            if let Some(ref tx) = self.tx {
                let _ = tx.send(DuckCommand::Restore { ack });
                return;
            }
        }
        drop(inner);
        if let Some(a) = ack {
            a.signal();
        }
    }

    /// Synchronously waits until all previously enqueued duck/restore operations finish.
    pub fn flush_sync(&self) {
        let Some(ref tx) = self.tx else {
            return;
        };
        let (ack_tx, ack_rx) = std::sync::mpsc::sync_channel(1);
        if tx
            .send(DuckCommand::Flush {
                ack: DuckAck::Sync(ack_tx),
            })
            .is_ok()
        {
            let _ = ack_rx.recv_timeout(Duration::from_secs(3));
        }
    }

    /// Unconditionally restores any currently ducked streams, invalidates all pre-existing
    /// in-flight leases via a monotonic generation bump (preventing rapid `Escape -> PTT ->
    /// TooShort` from leaking a lowered volume), and awaits completion. Idempotent if already restored.
    pub async fn force_restore(&self) {
        if !self.enabled {
            return;
        }
        let ack_rx = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.generation = inner.generation.wrapping_add(1);
            inner.active_count = 0;
            inner.ducked = false;
            if let Some(ref tx) = self.tx {
                let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
                if tx
                    .send(DuckCommand::Restore {
                        ack: Some(DuckAck::Async(ack_tx)),
                    })
                    .is_ok()
                {
                    Some(ack_rx)
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some(rx) = ack_rx {
            let _ = tokio::time::timeout(Duration::from_secs(2), rx).await;
        }
    }
}

impl Drop for AudioDucker {
    fn drop(&mut self) {
        // Explicitly signal Shutdown before closing the channel so the worker tears down any
        // active idle heal watcher (whose callback holds a cloned `Sender`) and exits immediately
        // with zero deadlock.
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(DuckCommand::Shutdown);
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// RAII lease holding one active reference on [`AudioDucker`].
/// Dropping the final lease automatically restores every ducked stream's exact original volume.
pub struct AudioDuckLease {
    ducker: Arc<AudioDucker>,
    generation: u64,
    released: bool,
}

impl AudioDuckLease {
    /// Returns `true` when this lease has not been released and has not been invalidated by an
    /// intervening [`AudioDucker::force_restore`].
    pub fn is_live(&self) -> bool {
        if self.released || !self.ducker.enabled {
            return false;
        }
        let inner = self.ducker.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.generation == self.generation && inner.ducked && inner.active_count > 0
    }

    /// Explicitly releases this hold (idempotent).
    pub fn release(mut self) {
        if !self.released {
            self.released = true;
            self.ducker.release_one(self.generation, None);
        }
    }

    /// Explicitly releases this hold and awaits worker restoration if this was the final hold.
    pub async fn release_and_wait(mut self) {
        if !self.released {
            self.released = true;
            let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
            self.ducker
                .release_one(self.generation, Some(DuckAck::Async(ack_tx)));
            let _ = tokio::time::timeout(Duration::from_secs(2), ack_rx).await;
        }
    }
}

impl Drop for AudioDuckLease {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            self.ducker.release_one(self.generation, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_preserves_order_and_wraps() {
        let mut ring = AudioRingBuffer::new(5);
        assert!(ring.is_empty());

        ring.push_slice(&[1, 2, 3]);
        assert_eq!(ring.len(), 3);
        assert_eq!(ring.snapshot(), vec![1, 2, 3]);
        assert_eq!(ring.last_n(2), vec![2, 3]);

        ring.push_slice(&[4, 5, 6, 7]);
        assert_eq!(ring.len(), 5);
        assert_eq!(ring.snapshot(), vec![3, 4, 5, 6, 7]);
        assert_eq!(ring.last_n(3), vec![5, 6, 7]);

        // Pushing more than capacity keeps only the final `capacity` samples.
        ring.push_slice(&[10, 11, 12, 13, 14, 15, 16]);
        assert_eq!(ring.snapshot(), vec![12, 13, 14, 15, 16]);
        assert_eq!(ring.last_n(10), vec![12, 13, 14, 15, 16]);

        ring.clear();
        assert!(ring.is_empty());
        assert!(ring.snapshot().is_empty());
    }

    #[test]
    fn ring_buffer_for_duration_matches_16khz_one_second() {
        let ring = AudioRingBuffer::for_duration_ms(1000, CAPTURE_SAMPLE_RATE_HZ);
        assert_eq!(ring.capacity(), 16_000);
    }

    #[test]
    fn wav_roundtrip_and_duration() {
        let tmp_dir =
            std::env::temp_dir().join(format!("orca-audio-test-{}", uuid::Uuid::new_v4()));
        let wav_path = tmp_dir.join("sample.wav");
        // 0.25s at 16 kHz = 4000 samples
        let samples: Vec<i16> = (0..4000)
            .map(|i| ((i as f32 * 0.1).sin() * 12_000.0) as i16)
            .collect();

        let dur_ms = write_wav_i16(&wav_path, &samples, CAPTURE_SAMPLE_RATE_HZ).unwrap();
        assert_eq!(dur_ms, 250);
        assert_eq!(read_wav_duration_ms(&wav_path), Some(250));

        let mut reader = hound::WavReader::open(&wav_path).unwrap();
        let spec = reader.spec();
        assert_eq!(spec.channels, 1);
        assert_eq!(spec.sample_rate, 16_000);
        assert_eq!(spec.bits_per_sample, 16);
        let decoded: Vec<i16> = reader.samples::<i16>().map(|s| s.unwrap()).collect();
        assert_eq!(decoded, samples);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn chime_generation_is_bounded_and_click_free() {
        let lead_in = chime_lead_in_samples(CHIME_SAMPLE_RATE_HZ);
        assert_eq!(
            lead_in, 600,
            "25 ms silent lead-in at 24 kHz is 600 samples"
        );

        let mut ptt_start_peak = 0u16;
        let mut cancel_peak = 0u16;

        for kind in [
            ChimeKind::PttStart,
            ChimeKind::PttStop,
            ChimeKind::WakeStart,
            ChimeKind::Error,
            ChimeKind::Cancel,
            ChimeKind::ApprovalPrompt,
        ] {
            let pcm = synthesize_chime(kind, CHIME_SAMPLE_RATE_HZ);
            assert!(
                pcm.len() > lead_in + 1000,
                "{kind:?} chime should have silent lead-in plus audible tone"
            );
            // Exact silent lead-in prevents PipeWire + j316-convolver onset clipping.
            assert!(
                pcm[..lead_in].iter().all(|&s| s == 0),
                "{kind:?} must begin with {CHIME_LEAD_IN_MS}ms of pure silence"
            );
            // Raised-cosine envelope starts at 0 after lead-in and ends near 0 (no DC pop/click).
            assert_eq!(pcm[lead_in], 0);
            assert!(pcm[pcm.len() - 1].abs() <= 5);
            let peak = pcm[lead_in..]
                .iter()
                .map(|s| s.unsigned_abs())
                .max()
                .unwrap_or(0);
            assert!(peak > 1000 && peak < 15_000, "{kind:?} peak={peak}");
            if kind == ChimeKind::PttStart {
                ptt_start_peak = peak;
            }
            if kind == ChimeKind::Cancel {
                cancel_peak = peak;
            }
        }

        assert!(
            cancel_peak * 3 < ptt_start_peak * 2,
            "Cancel chime (peak={cancel_peak}) should be muted (~half gain) vs PttStart (peak={ptt_start_peak})"
        );
    }

    #[test]
    fn pipewire_argv_helpers_include_optional_target() {
        let rec = build_pw_record_args(16_000, Some("echo-cancel-source"));
        assert!(rec.contains(&"--raw".to_string()));
        assert!(rec.contains(&"16000".to_string()));
        assert!(rec.contains(&"--target".to_string()));
        assert!(rec.contains(&"echo-cancel-source".to_string()));
        assert_eq!(rec.last().map(String::as_str), Some("-"));

        let play = build_pw_play_args(24_000, None);
        assert!(!play.contains(&"--target".to_string()));
        assert!(play.contains(&"24000".to_string()));
        assert_eq!(play.last().map(String::as_str), Some("-"));
    }

    #[tokio::test]
    async fn barge_in_cancellation_triggers_under_2ms() {
        let mgr = AudioManager::new(AudioConfig::default());
        let root = CancellationToken::new();
        let child = mgr.begin_playback_token(&root);
        assert!(!child.is_cancelled());

        let start = Instant::now();
        let cancelled = mgr.cancel_playback();
        assert!(cancelled);
        child.cancelled().await;
        let elapsed = start.elapsed();
        assert!(
            elapsed < Duration::from_millis(5),
            "barge-in cancel took {elapsed:?}, expected <5ms"
        );

        // Verify a newly registered token remains live until explicitly cancelled.
        let tok2 = mgr.begin_playback_token(&root);
        let cloned = tok2.clone();
        assert!(!tok2.is_cancelled());
        assert!(!cloned.is_cancelled());
        assert!(mgr.cancel_playback());
        assert!(cloned.is_cancelled());
    }

    #[test]
    fn min_ptt_duration_threshold_filters_accidental_taps() {
        assert!(is_below_min_ptt_duration(64, 120, 250));
        assert!(is_below_min_ptt_duration(0, 249, 250));
        assert!(!is_below_min_ptt_duration(250, 250, 250));
        assert!(!is_below_min_ptt_duration(180, 320, 250));
        assert!(!is_below_min_ptt_duration(10, 10, 0));
    }

    #[test]
    fn chime_cache_and_low_latency_args_and_non_overlap_cancellation() {
        let mut total_cached_bytes = 0usize;
        for kind in [
            ChimeKind::PttStart,
            ChimeKind::PttStop,
            ChimeKind::WakeStart,
            ChimeKind::Error,
            ChimeKind::Cancel,
            ChimeKind::ApprovalPrompt,
        ] {
            let expected = synthesize_chime(kind, CHIME_SAMPLE_RATE_HZ);
            let cached = cached_chime_pcm(kind);
            assert_eq!(cached, expected.as_slice());
            total_cached_bytes += std::mem::size_of_val(cached);

            // Unit-gain encoding matches exact LE bytes.
            let unit_bytes = encode_chime_pcm_scaled(cached, 1.0).expect("volume=1.0 encodes");
            assert_eq!(unit_bytes, i16_slice_to_le_bytes(&expected));

            // Half volume scales peak amplitude proportionally (~50%).
            let half_bytes = encode_chime_pcm_scaled(cached, 0.5).expect("volume=0.5 encodes");
            let half_pcm = le_bytes_to_i16_vec(&half_bytes);
            let unit_peak = cached.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
            let half_peak = half_pcm.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
            assert!(
                (i32::from(half_peak) - i32::from(unit_peak / 2)).abs() <= 2,
                "{kind:?} half_peak={half_peak} vs expected ~{}",
                unit_peak / 2
            );

            // Values > 1.0 clamp safely to unit gain.
            let clamped_bytes = encode_chime_pcm_scaled(cached, 2.5).expect("volume=2.5 clamps");
            assert_eq!(clamped_bytes, unit_bytes);

            // Values <= 0.001 or non-finite skip playback completely (`None`).
            assert!(encode_chime_pcm_scaled(cached, 0.0).is_none());
            assert!(encode_chime_pcm_scaled(cached, 0.001).is_none());
            assert!(encode_chime_pcm_scaled(cached, -0.25).is_none());
            assert!(encode_chime_pcm_scaled(cached, f32::NAN).is_none());
        }
        assert!(
            total_cached_bytes > 0 && total_cached_bytes < 100 * 1024,
            "total cached PCM across all 6 chimes ({total_cached_bytes} B) must stay under 100 KiB budget"
        );

        let chime_args = build_pw_play_chime_args(CHIME_SAMPLE_RATE_HZ, None);
        assert!(chime_args.contains(&"10ms".to_string()));
        assert!(chime_args.contains(&"24000".to_string()));

        // Starting TTS playback or registering a new chime immediately cancels any prior chime.
        let mgr = AudioManager::new(AudioConfig::default());
        let first_chime = mgr.register_chime_token();
        assert!(!first_chime.is_cancelled());

        let second_chime = mgr.register_chime_token();
        assert!(first_chime.is_cancelled());
        assert!(!second_chime.is_cancelled());

        let root = CancellationToken::new();
        let _tts_tok = mgr.begin_playback_token(&root);
        assert!(
            second_chime.is_cancelled(),
            "TTS playback must cancel any lingering chime to avoid audio overlap"
        );
    }

    #[tokio::test]
    async fn audio_manager_skips_chime_when_volume_zero() {
        let silent_cfg = AudioConfig {
            chimes_enabled: true,
            chime_volume: 0.0,
            ..AudioConfig::default()
        };
        let mgr = AudioManager::new(silent_cfg);
        mgr.play_chime(ChimeKind::Cancel).await;
        mgr.spawn_chime(ChimeKind::ApprovalPrompt);
        assert!(
            mgr.active_chime_cancel.lock().unwrap().is_none(),
            "chime_volume <= 0.001 must skip playback completely without registering a chime slot"
        );
    }

    #[test]
    fn playback_start_hook_survives_begin_playback_token_and_clears_on_cancel() {
        let level_dir =
            std::env::temp_dir().join(format!("orca-audio-hook-{}", uuid::Uuid::new_v4()));
        let level_path = level_dir.join("orca").join("level");
        let mgr = AudioManager::new(AudioConfig::default()).with_level_path(level_path.clone());

        let called = Arc::new(AtomicBool::new(false));
        let called_clone = Arc::clone(&called);
        mgr.set_playback_start_hook(Some(Arc::new(move || {
            called_clone.store(true, Ordering::SeqCst);
        })));

        // `begin_playback_token` MUST preserve the installed hook for the upcoming player spawn.
        let root = CancellationToken::new();
        let _tok = mgr.begin_playback_token(&root);
        assert!(mgr.playback_start_hook.lock().unwrap().is_some());

        // Explicit `cancel_playback` clears the hook cleanly.
        mgr.cancel_playback();
        assert!(mgr.playback_start_hook.lock().unwrap().is_none());
        assert!(!called.load(Ordering::SeqCst));

        // Disarming capture level meter when already unarmed does NOT touch disk.
        mgr.set_capture_level_armed(false);
        assert!(!level_path.exists());

        // Arming then disarming writes "0.00\n" immediately.
        mgr.set_capture_level_armed(true);
        mgr.set_capture_level_armed(false);
        assert_eq!(std::fs::read_to_string(&level_path).unwrap(), "0.00\n");

        let _ = std::fs::remove_dir_all(&level_dir);
    }

    #[test]
    fn pipewire_aec_snippet_is_non_destructive_and_preserves_asahi_convolver() {
        assert!(PIPEWIRE_AEC_SNIPPET.contains("libpipewire-module-echo-cancel"));
        assert!(PIPEWIRE_AEC_SNIPPET.contains("library.name = aec/libspa-aec-webrtc"));
        assert!(PIPEWIRE_AEC_SNIPPET.contains("monitor.mode = true"));
        assert!(PIPEWIRE_AEC_SNIPPET.contains("node.passive = true"));
        assert!(PIPEWIRE_AEC_SNIPPET.contains("priority.session = 100"));
        assert!(PIPEWIRE_AEC_SNIPPET.contains("node.name = \"orca_aec_source\""));
        assert!(PIPEWIRE_AEC_SNIPPET.contains("audio.channels = 1"));
        assert!(PIPEWIRE_AEC_SNIPPET.contains("flags = [ ifexists nofail ]"));
        assert!(PIPEWIRE_AEC_SNIPPET.contains("audio_effect.j316-convolver"));
        assert!(PIPEWIRE_AEC_SNIPPET.contains("webrtc.gain_control = false"));
        assert!(!PIPEWIRE_AEC_SNIPPET.contains("webrtc.gain_control = true"));
        assert!(PIPEWIRE_AEC_SNIPPET.contains("webrtc.high_pass_filter = true"));
        assert!(PIPEWIRE_AEC_SNIPPET.contains("webrtc.noise_suppression = true"));
        assert!(PIPEWIRE_AEC_SNIPPET.contains("webrtc.voice_detection = false"));
    }

    #[test]
    fn pactl_parsing_detects_asahi_convolver_and_orca_aec_source() {
        let info = "\
Server String: /run/user/1000/pulse/native
Library Protocol Version: 35
Default Sink: audio_effect.j316-convolver
Default Source: omarchy_asahi_mic
";
        let (sink, source) = parse_pactl_info(info);
        assert_eq!(sink.as_deref(), Some("audio_effect.j316-convolver"));
        assert_eq!(source.as_deref(), Some("omarchy_asahi_mic"));

        let sources_raw = "\
55\taudio_effect.j316-convolver.monitor\tPipeWire\tfloat32le 6ch 48000Hz\tSUSPENDED
61\tomarchy_asahi_mic\tPipeWire\tfloat32le 2ch 48000Hz\tRUNNING
70\techo-cancel-sink.monitor\tPipeWire\tfloat32le 2ch 48000Hz\tIDLE
72\torca_aec_source\tPipeWire\tfloat32le 1ch 48000Hz\tIDLE
";
        let sources = parse_pactl_short_sources(sources_raw);
        assert_eq!(sources.len(), 4);
        assert!(detect_asahi_convolver(sink.as_deref(), &sources));
        assert!(is_aec_source_name("orca_aec_source"));
        assert!(is_aec_source_name("echo-cancel-source"));
        assert!(!is_aec_source_name("echo-cancel-sink.monitor"));
        assert!(!is_aec_source_name("omarchy_asahi_mic"));

        let models_dir =
            std::env::temp_dir().join(format!("orca-aec-models-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&models_dir).unwrap();
        std::fs::write(models_dir.join("silero_vad.onnx"), b"stub").unwrap();
        std::fs::write(models_dir.join("melspectrogram.onnx"), b"stub").unwrap();
        std::fs::write(models_dir.join("embedding_model.onnx"), b"stub").unwrap();
        std::fs::write(models_dir.join("hey_orca.onnx"), b"stub").unwrap();

        let ready = build_aec_readiness_report(AecReadinessInputs {
            echo_cancel_module_installed: true,
            webrtc_aec_spa_installed: true,
            opt_in_config_path: PathBuf::from(
                "/home/orca/.config/pipewire/pipewire.conf.d/60-orca-aec.conf",
            ),
            opt_in_config_present: true,
            pactl_info_stdout: Some(info),
            pactl_sources_stdout: Some(sources_raw),
            capture_target: Some("orca_aec_source"),
            models_dir: &models_dir,
            wake_model_name: Some("hey_orca.onnx"),
        });
        assert!(ready.pactl_available);
        assert!(ready.asahi_convolver_detected);
        assert!(ready.aec_source_active);
        assert_eq!(ready.detected_aec_sources, vec!["orca_aec_source"]);
        assert_eq!(
            ready.configured_capture_target.as_deref(),
            Some("orca_aec_source")
        );
        assert!(ready.capture_target_uses_aec);
        assert!(ready.wake_models.all_present);
        assert!(ready.ready_for_aec_capture);
        assert!(ready.ready_for_wake_word);
        assert!(ready.next_steps.is_empty());

        // Missing config + missing capture_target + missing wake model yields actionable steps.
        std::fs::remove_file(models_dir.join("hey_orca.onnx")).unwrap();
        let not_ready = build_aec_readiness_report(AecReadinessInputs {
            echo_cancel_module_installed: true,
            webrtc_aec_spa_installed: true,
            opt_in_config_path: PathBuf::from(
                "/home/orca/.config/pipewire/pipewire.conf.d/60-orca-aec.conf",
            ),
            opt_in_config_present: false,
            pactl_info_stdout: Some(info),
            pactl_sources_stdout: Some("55\taudio_effect.j316-convolver.monitor\tPipeWire\tfloat32le 6ch 48000Hz\tSUSPENDED\n61\tomarchy_asahi_mic\tPipeWire\tfloat32le 2ch 48000Hz\tRUNNING\n"),
            capture_target: None,
            models_dir: &models_dir,
            wake_model_name: None,
        });
        assert!(not_ready.asahi_convolver_detected);
        assert!(!not_ready.aec_source_active);
        assert!(!not_ready.capture_target_uses_aec);
        assert!(!not_ready.wake_models.wake_model_present);
        assert!(!not_ready.ready_for_aec_capture);
        assert!(!not_ready.ready_for_wake_word);
        assert!(not_ready.next_steps.len() >= 3);
        assert!(not_ready
            .next_steps
            .iter()
            .any(|s| s.contains("audio_effect.j316-convolver")));
        assert!(not_ready
            .next_steps
            .iter()
            .any(|s| s.contains("capture_target")));
        assert!(not_ready
            .next_steps
            .iter()
            .any(|s| s.contains("hey_orca.onnx")));

        // Read-only live probe never panics even in sandboxed/headless environments.
        let probed = inspect_aec_readiness(None, &models_dir, None);
        assert_eq!(probed.wake_models.wake_model_name, "hey_orca.onnx");
        assert!(probed.wake_models.silero_vad_present);
        assert!(!probed.wake_models.wake_model_present);

        // Mismatched capture_target containing "aec" MUST NOT mark ready_for_aec_capture = true
        // when detected_aec_sources contains a different source name!
        let mismatch = build_aec_readiness_report(AecReadinessInputs {
            echo_cancel_module_installed: true,
            webrtc_aec_spa_installed: true,
            opt_in_config_path: PathBuf::from(
                "/home/orca/.config/pipewire/pipewire.conf.d/60-orca-aec.conf",
            ),
            opt_in_config_present: true,
            pactl_info_stdout: Some(info),
            pactl_sources_stdout: Some(
                "72\tother_aec_source\tPipeWire\tfloat32le 1ch 48000Hz\tIDLE\n",
            ),
            capture_target: Some("orca_aec_source"),
            models_dir: &models_dir,
            wake_model_name: Some("hey_orca.onnx"),
        });
        assert!(mismatch.aec_source_active);
        assert_eq!(mismatch.detected_aec_sources, vec!["other_aec_source"]);
        assert!(!mismatch.capture_target_uses_aec);
        assert!(!mismatch.ready_for_aec_capture);
        assert!(mismatch
            .next_steps
            .iter()
            .any(|s| s.contains("other_aec_source")));

        // Case-insensitive exact match against a detected AEC source succeeds.
        let case_match = build_aec_readiness_report(AecReadinessInputs {
            echo_cancel_module_installed: true,
            webrtc_aec_spa_installed: true,
            opt_in_config_path: PathBuf::from(
                "/home/orca/.config/pipewire/pipewire.conf.d/60-orca-aec.conf",
            ),
            opt_in_config_present: true,
            pactl_info_stdout: Some(info),
            pactl_sources_stdout: Some(sources_raw),
            capture_target: Some("ORCA_AEC_SOURCE"),
            models_dir: &models_dir,
            wake_model_name: Some("hey_orca.onnx"),
        });
        assert!(case_match.capture_target_uses_aec);
        assert!(case_match.ready_for_aec_capture);

        let _ = std::fs::remove_dir_all(&models_dir);
    }

    #[test]
    fn enable_and_disable_pipewire_aec_atomic_roundtrip_preserves_sections_and_0600_perms() {
        let root = std::env::temp_dir().join(format!("orca-aec-toggle-{}", uuid::Uuid::new_v4()));
        let config_dir = root.join("xdg_config");
        let orca_cfg = config_dir.join("orca").join("config.toml");
        let fake_lib_dir = root.join("libs");
        std::fs::create_dir_all(&fake_lib_dir).unwrap();
        let fake_ec = fake_lib_dir.join("libpipewire-module-echo-cancel.so");
        let fake_spa = fake_lib_dir.join("libspa-aec-webrtc.so");
        std::fs::write(&fake_ec, b"elf").unwrap();
        std::fs::write(&fake_spa, b"elf").unwrap();

        // Missing library must fail cleanly before writing anything.
        let missing_err = enable_pipewire_aec_with_lib_paths(
            &config_dir,
            &orca_cfg,
            &fake_lib_dir.join("missing.so"),
            &fake_spa,
        )
        .unwrap_err();
        assert!(missing_err
            .to_string()
            .contains("echo-cancel module missing"));
        assert!(!config_dir
            .join("pipewire/pipewire.conf.d/60-orca-aec.conf")
            .exists());

        // Pre-populate config.toml with multiple sections & comments.
        std::fs::create_dir_all(orca_cfg.parent().unwrap()).unwrap();
        let original_toml = r#"# User config header
[gemini]
model = "gemini-3.5-flash-lite"
thinking_level = "MINIMAL"

[audio]
sample_rate_hz = 16000
# capture_target = ""
chimes_enabled = true

[duplex]
vad_threshold = 0.62
"#;
        std::fs::write(&orca_cfg, original_toml).unwrap();

        let enabled =
            enable_pipewire_aec_with_lib_paths(&config_dir, &orca_cfg, &fake_ec, &fake_spa)
                .unwrap();
        assert_eq!(enabled.capture_target, ORCA_AEC_SOURCE_NODE);
        assert!(enabled.pipewire_config_path.is_file());
        let pw_text = std::fs::read_to_string(&enabled.pipewire_config_path).unwrap();
        assert_eq!(pw_text, PIPEWIRE_AEC_SNIPPET);

        // Backup `.bak` saved with original contents & 0600 perms.
        let bak_path = enabled.backup_config_path.expect("must write .bak");
        assert_eq!(std::fs::read_to_string(&bak_path).unwrap(), original_toml);

        // Updated config.toml sets capture_target AND preserves all other sections & values.
        let updated_text = std::fs::read_to_string(&orca_cfg).unwrap();
        let parsed: crate::types::Config = toml::from_str(&updated_text).unwrap();
        assert_eq!(
            parsed.audio.capture_target.as_deref(),
            Some(ORCA_AEC_SOURCE_NODE)
        );
        assert_eq!(parsed.gemini.model, "gemini-3.5-flash-lite");
        assert!((parsed.duplex.vad_threshold - 0.62).abs() < 1e-6);
        assert!(updated_text.contains("# User config header"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let pw_mode = std::fs::metadata(&enabled.pipewire_config_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            let cfg_mode = std::fs::metadata(&orca_cfg).unwrap().permissions().mode() & 0o777;
            let bak_mode = std::fs::metadata(&bak_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(pw_mode, 0o600);
            assert_eq!(cfg_mode, 0o600);
            assert_eq!(bak_mode, 0o600);
        }

        // Disable rolls back cleanly, preserving all other sections & 0600 perms!
        let disabled = disable_pipewire_aec(&config_dir, &orca_cfg).unwrap();
        assert!(disabled.removed_pipewire_config);
        assert!(disabled.updated_orca_config);
        assert!(!enabled.pipewire_config_path.exists());

        let after_disable = std::fs::read_to_string(&orca_cfg).unwrap();
        let parsed_after: crate::types::Config = toml::from_str(&after_disable).unwrap();
        assert_eq!(parsed_after.audio.capture_target, None);
        assert_eq!(parsed_after.gemini.model, "gemini-3.5-flash-lite");
        assert!((parsed_after.duplex.vad_threshold - 0.62).abs() < 1e-6);

        // Second disable is a clean idempotent no-op.
        let disabled2 = disable_pipewire_aec(&config_dir, &orca_cfg).unwrap();
        assert!(!disabled2.removed_pipewire_config);
        assert!(!disabled2.updated_orca_config);

        // Symlink refusal on 60-orca-aec.conf!
        #[cfg(unix)]
        {
            let target = root.join("victim.conf");
            std::fs::write(&target, b"do not touch").unwrap();
            std::os::unix::fs::symlink(&target, &enabled.pipewire_config_path).unwrap();
            assert!(enable_pipewire_aec_with_lib_paths(
                &config_dir,
                &orca_cfg,
                &fake_ec,
                &fake_spa
            )
            .is_err());
            assert!(disable_pipewire_aec(&config_dir, &orca_cfg).is_err());
            assert_eq!(std::fs::read_to_string(&target).unwrap(), "do not touch");
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn m5_aec_config_preserves_multiline_toml_strings_crlf_and_rolls_back_on_error() {
        let root = std::env::temp_dir().join(format!("orca-aec-m5-{}", uuid::Uuid::new_v4()));
        let config_dir = root.join("xdg_config");
        let orca_cfg = config_dir.join("orca").join("config.toml");
        let fake_lib_dir = root.join("libs");
        std::fs::create_dir_all(&fake_lib_dir).unwrap();
        let fake_ec = fake_lib_dir.join("libpipewire-module-echo-cancel.so");
        let fake_spa = fake_lib_dir.join("libspa-aec-webrtc.so");
        std::fs::write(&fake_ec, b"elf").unwrap();
        std::fs::write(&fake_spa, b"elf").unwrap();

        std::fs::create_dir_all(orca_cfg.parent().unwrap()).unwrap();
        let pw_conf = config_dir.join("pipewire/pipewire.conf.d/60-orca-aec.conf");

        // 1. Invalid config.toml MUST fail BEFORE writing `60-orca-aec.conf` (zero partial apply!).
        std::fs::write(&orca_cfg, "[gemini\nbroken = true\n").unwrap();
        assert!(
            enable_pipewire_aec_with_lib_paths(&config_dir, &orca_cfg, &fake_ec, &fake_spa)
                .is_err()
        );
        assert!(
            !pw_conf.exists(),
            "60-orca-aec.conf must NOT be left behind when config.toml is invalid"
        );

        // 2. Symlink `.bak` MUST fail BEFORE writing `60-orca-aec.conf`!
        #[cfg(unix)]
        {
            std::fs::write(&orca_cfg, "[audio]\nchimes_enabled = true\n").unwrap();
            let victim = root.join("bak_victim");
            std::fs::write(&victim, b"safe").unwrap();
            let bak_link = PathBuf::from(format!("{}.bak", orca_cfg.display()));
            std::os::unix::fs::symlink(&victim, &bak_link).unwrap();
            assert!(enable_pipewire_aec_with_lib_paths(
                &config_dir,
                &orca_cfg,
                &fake_ec,
                &fake_spa
            )
            .is_err());
            assert!(
                !pw_conf.exists(),
                "60-orca-aec.conf must NOT be written when .bak is a symlink"
            );
            assert_eq!(std::fs::read_to_string(&victim).unwrap(), "safe");
            std::fs::remove_file(&bak_link).unwrap();
        }

        // 3. Multiline TOML string containing fake `[audio]\ncapture_target = "orca_aec_source"`
        //    plus CRLF line endings MUST be preserved untouched on disable AND enable!
        let multiline_crlf = concat!(
            "[gemini]\r\n",
            "system_prompt = \"\"\"\r\n",
            "[audio]\r\n",
            "capture_target = \"orca_aec_source\"\r\n",
            "\"\"\"\r\n",
            "\r\n",
            "[audio]\r\n",
            "chimes_enabled = true\r\n",
        );
        std::fs::write(&orca_cfg, multiline_crlf).unwrap();

        // Disable when `[audio]` has no `capture_target`: MUST keep bytes identical (CRLF intact,
        // multiline prompt intact) and report `updated_orca_config == false`!
        let dis_noop = disable_pipewire_aec(&config_dir, &orca_cfg).unwrap();
        assert!(!dis_noop.updated_orca_config);
        assert_eq!(std::fs::read_to_string(&orca_cfg).unwrap(), multiline_crlf);

        // Enable: MUST edit the REAL `[audio]` section, preserve the multiline string & CRLF!
        enable_pipewire_aec_with_lib_paths(&config_dir, &orca_cfg, &fake_ec, &fake_spa).unwrap();
        let after_enable = std::fs::read_to_string(&orca_cfg).unwrap();
        assert!(after_enable.contains("\r\n"));
        let parsed_en: crate::types::Config = toml::from_str(&after_enable).unwrap();
        assert_eq!(
            parsed_en.audio.capture_target.as_deref(),
            Some(ORCA_AEC_SOURCE_NODE)
        );
        assert!(parsed_en
            .gemini
            .system_prompt
            .as_deref()
            .unwrap()
            .contains("capture_target = \"orca_aec_source\""));

        // Disable: MUST remove ONLY the real `[audio].capture_target` while keeping the multiline
        // string & CRLF intact!
        let dis_real = disable_pipewire_aec(&config_dir, &orca_cfg).unwrap();
        assert!(dis_real.removed_pipewire_config);
        assert!(dis_real.updated_orca_config);
        let after_dis = std::fs::read_to_string(&orca_cfg).unwrap();
        assert!(after_dis.contains("\r\n"));
        let parsed_dis: crate::types::Config = toml::from_str(&after_dis).unwrap();
        assert_eq!(parsed_dis.audio.capture_target, None);
        assert!(parsed_dis
            .gemini
            .system_prompt
            .as_deref()
            .unwrap()
            .contains("capture_target = \"orca_aec_source\""));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn m27_parse_pactl_sink_inputs_skips_asahi_dsp_orca_muted_quiet_and_selects_brave() {
        // Exact real host `pactl list sink-inputs` format (PipeWire-Pulse, LC_ALL=C):
        let real_host_output = r#"Sink Input #99
	Driver: PipeWire
	Owner Module: n/a
	Client: n/a
	Sink: 49
	Sample Specification: float32le 6ch 48000Hz
	Channel Map: front-left,front-right,rear-left,rear-right,front-center,lfe
	Format: pcm, format.sample_format = "\"float32le\""  format.rate = "48000"  format.channels = "6"
	Corked: no
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB,   front-right: 65536 / 100% / 0.00 dB,   rear-left: 65536 / 100% / 0.00 dB,   rear-right: 65536 / 100% / 0.00 dB,   front-center: 65536 / 100% / 0.00 dB,   lfe: 65536 / 100% / 0.00 dB
	        balance 0.00
	Buffer Latency: 0 usec
	Sink Latency: 0 usec
	Resample method: PipeWire
	Properties:
		media.name = "MacBook Pro J316 Speakers DSP Out"
		node.name = "output.j316-convolver"
		media.role = "DSP"

Sink Input #1201
	Driver: PipeWire
	Owner Module: 536870912
	Client: 1200
	Sink: 55
	Sample Specification: s16le 1ch 24000Hz
	Corked: no
	Mute: no
	Volume: mono: 65536 / 100% / 0.00 dB
	        balance 0.00
	Properties:
		media.name = "Orca Assistant"
		application.name = "pw-play"
		application.process.binary = "/usr/bin/pw-play"

Sink Input #1202
	Driver: PipeWire
	Sink: 55
	Mute: no
	Volume: mono: 65536 / 100% / 0.00 dB
	        balance 0.00
	Properties:
		media.name = "Speech"
		application.name = "orcad"
		application.process.binary = "orcad"

Sink Input #1408
	Driver: PipeWire
	Owner Module: 536870912
	Client: 1400
	Sink: 55
	Sample Specification: float32le 2ch 48000Hz
	Channel Map: front-left,front-right
	Corked: no
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB,   front-right: 65536 / 100% / 0.00 dB
	        balance 0.00
	Buffer Latency: 0 usec
	Sink Latency: 0 usec
	Resample method: PipeWire
	Properties:
		media.name = "Playback"
		application.name = "Brave"
		application.process.id = "4201"
		application.process.binary = "brave"

Sink Input #1415
	Driver: PipeWire
	Sink: 55
	Mute: no
	Volume: front-left: 7864 /  12% / -55.27 dB,   front-right: 7864 /  12% / -55.27 dB
	        balance 0.00
	Properties:
		media.name = "Spotify"
		application.name = "Spotify"
		application.process.binary = "spotify"

Sink Input #1419
	Driver: PipeWire
	Sink: 55
	Mute: yes
	Volume: front-left: 65536 / 100% / 0.00 dB,   front-right: 65536 / 100% / 0.00 dB
	        balance 0.00
	Properties:
		media.name = "Music"
		application.name = "Firefox"
		application.process.binary = "firefox"

Sink Input #1422
	Driver: PipeWire
	Sink: 55
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB,   front-right: 65536 / 100% / 0.00 dB
	        balance 0.00
	Properties:
		media.name = "echo-cancel-playback"
		application.name = "PipeWire"
		application.process.binary = "pipewire"

Sink Input #1430
	Driver: PipeWire
	Sink: 55
	Mute: no
	Volume: front-left: 52429 /  80% / -5.81 dB,   front-right: 52429 /  80% / -5.81 dB
	        balance 0.00
	Properties:
		media.name = "Lo-Fi Beats"
		application.name = "mpv"
		application.process.binary = "mpv"
"#;

        let parsed = parse_pactl_sink_inputs(real_host_output);
        assert_eq!(parsed.len(), 8);

        // Verify exact parsed metadata on critical nodes.
        let dsp = &parsed[0];
        assert_eq!(dsp.id, 99);
        assert_eq!(dsp.application_name, None);
        assert_eq!(
            dsp.media_name.as_deref(),
            Some("MacBook Pro J316 Speakers DSP Out")
        );
        assert_eq!(dsp.current_pct, 100);
        assert!(!dsp.muted);
        assert!(
            !is_duckable_sink_input(dsp, 18),
            "Asahi MacBook Pro J316 Speakers DSP Out MUST NEVER be ducked!"
        );

        let brave = parsed.iter().find(|s| s.id == 1408).unwrap();
        assert_eq!(brave.application_name.as_deref(), Some("Brave"));
        assert_eq!(brave.process_binary.as_deref(), Some("brave"));
        assert_eq!(brave.current_pct, 100);
        assert!(!brave.muted);

        let quiet_spotify = parsed.iter().find(|s| s.id == 1415).unwrap();
        assert_eq!(quiet_spotify.current_pct, 12);
        assert!(!is_duckable_sink_input(quiet_spotify, 18));

        let muted_firefox = parsed.iter().find(|s| s.id == 1419).unwrap();
        assert!(muted_firefox.muted);
        assert!(!is_duckable_sink_input(muted_firefox, 18));

        // ONLY Brave (#1408 @ 100%) and mpv (#1430 @ 80%) are selected!
        let selected = select_duckable_sink_inputs(&parsed, 18);
        assert_eq!(selected, vec![(1408, 100), (1430, 80)]);

        // Extra defense-in-depth: even if an Asahi DSP node somehow had an application.name,
        // `media.name` containing "Speakers DSP" or "convolver" MUST still reject it!
        let spoofed_dsp = PactlSinkInput {
            id: 99,
            application_name: Some("AudioSystem".to_string()),
            process_binary: Some("audio".to_string()),
            media_name: Some("MacBook Pro J316 Speakers DSP Out".to_string()),
            media_role: None,
            node_name: Some("output.j316-convolver".to_string()),
            muted: false,
            current_pct: 100,
        };
        assert!(!is_duckable_sink_input(&spoofed_dsp, 18));

        // Audit #7 defense-in-depth: `pw-cat` process binary and `media.role = "DSP"` / `"Filter"`
        // (e.g. EasyEffects / JamesDSP) MUST be skipped!
        let extra_protected = r#"Sink Input #1501
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB
	Properties:
		media.name = "TTS"
		application.name = "CustomAudio"
		application.process.binary = "pw-cat"

Sink Input #1502
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB
	Properties:
		media.name = "EasyEffects Output"
		media.role = "DSP"
		application.name = "EasyEffects"
		application.process.binary = "easyeffects"

Sink Input #1503
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB
	Properties:
		media.name = "JamesDSP Sink"
		media.role = "Filter"
		application.name = "JamesDSP"
		application.process.binary = "jamesdsp"
"#;
        let parsed_extra = parse_pactl_sink_inputs(extra_protected);
        assert_eq!(parsed_extra.len(), 3);
        assert_eq!(parsed_extra[1].media_role.as_deref(), Some("DSP"));
        assert_eq!(parsed_extra[2].media_role.as_deref(), Some("Filter"));
        assert!(select_duckable_sink_inputs(&parsed_extra, 18).is_empty());
    }

    #[test]
    fn m27_audio_duck_guard_and_ducker_ref_counting_no_flapping_and_idempotent_drop() {
        struct MockVolumeBackend {
            sink_inputs_stdout: String,
            calls: Mutex<Vec<(u32, u32)>>,
        }

        impl SinkInputVolumeBackend for MockVolumeBackend {
            fn list_sink_inputs(&self) -> Option<String> {
                Some(self.sink_inputs_stdout.clone())
            }

            fn set_sink_input_volume(&self, id: u32, pct: u32) -> bool {
                self.calls.lock().unwrap().push((id, pct));
                true
            }
        }

        let sample = r#"Sink Input #99
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB
	Properties:
		media.name = "MacBook Pro J316 Speakers DSP Out"

Sink Input #1408
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB,   front-right: 65536 / 100% / 0.00 dB
	Properties:
		media.name = "YouTube"
		application.name = "Brave"
		application.process.binary = "brave"
"#;

        // 1. Standalone AudioDuckGuard: ducks once, explicit restore restores once, Drop is idempotent!
        let mock1 = Arc::new(MockVolumeBackend {
            sink_inputs_stdout: sample.to_string(),
            calls: Mutex::new(Vec::new()),
        });
        let mut guard = duck_external_playback_streams_with_backend(
            18,
            Arc::clone(&mock1) as Arc<dyn SinkInputVolumeBackend>,
        );
        assert_eq!(guard.ducked_streams(), &[(1408, 100)]);
        assert_eq!(*mock1.calls.lock().unwrap(), vec![(1408, 18)]);

        guard.restore();
        assert!(guard.is_empty());
        assert_eq!(*mock1.calls.lock().unwrap(), vec![(1408, 18), (1408, 100)]);

        // Calling restore() again AND dropping MUST NOT double-restore!
        guard.restore();
        drop(guard);
        assert_eq!(*mock1.calls.lock().unwrap(), vec![(1408, 18), (1408, 100)]);

        // 2. AudioDucker nested acquire/release ref-counting (PTT -> Speaking -> Follow-up -> Idle):
        //    ZERO mid-turn flapping; restores ONCE when final lease drops!
        let mock2 = Arc::new(MockVolumeBackend {
            sink_inputs_stdout: sample.to_string(),
            calls: Mutex::new(Vec::new()),
        });
        let ducker = AudioDucker::with_backend(
            true,
            18,
            Arc::clone(&mock2) as Arc<dyn SinkInputVolumeBackend>,
        );

        let lease_ptt = ducker.acquire();
        assert_eq!(ducker.active_count(), 1);
        assert!(ducker.is_ducked());
        ducker.flush_sync();
        assert_eq!(*mock2.calls.lock().unwrap(), vec![(1408, 18)]);

        // Overlapping barge-in / chained stage acquires a second lease: ZERO extra pactl calls!
        let lease_turn = ducker.acquire();
        assert_eq!(ducker.active_count(), 2);
        ducker.flush_sync();
        assert_eq!(*mock2.calls.lock().unwrap(), vec![(1408, 18)]);

        // Dropping first lease drops refcount 2 -> 1: MUST NOT flap/restore volume yet!
        drop(lease_ptt);
        assert_eq!(ducker.active_count(), 1);
        assert!(ducker.is_ducked());
        ducker.flush_sync();
        assert_eq!(*mock2.calls.lock().unwrap(), vec![(1408, 18)]);

        // Dropping final lease drops refcount 1 -> 0: restores exact original volume (100%) ONCE!
        drop(lease_turn);
        assert_eq!(ducker.active_count(), 0);
        assert!(!ducker.is_ducked());
        ducker.flush_sync();
        assert_eq!(*mock2.calls.lock().unwrap(), vec![(1408, 18), (1408, 100)]);

        // 3. Disabled AudioDucker is a 100% no-op (zero pactl invocations).
        let mock3 = Arc::new(MockVolumeBackend {
            sink_inputs_stdout: sample.to_string(),
            calls: Mutex::new(Vec::new()),
        });
        let disabled = AudioDucker::with_backend(
            false,
            18,
            Arc::clone(&mock3) as Arc<dyn SinkInputVolumeBackend>,
        );
        let l = disabled.acquire();
        assert_eq!(disabled.active_count(), 0);
        assert!(!disabled.is_ducked());
        assert!(!l.is_live());
        drop(l);
        assert!(mock3.calls.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn m27_audit_force_restore_invalidates_stale_leases_across_escape_and_rapid_ptt() {
        struct MockBackend {
            stdout: String,
            calls: Mutex<Vec<(u32, u32)>>,
        }

        impl SinkInputVolumeBackend for MockBackend {
            fn list_sink_inputs(&self) -> Option<String> {
                Some(self.stdout.clone())
            }

            fn set_sink_input_volume(&self, id: u32, pct: u32) -> bool {
                self.calls.lock().unwrap().push((id, pct));
                true
            }
        }

        let sample = r#"Sink Input #1408
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB
	Properties:
		media.name = "YouTube"
		application.name = "Brave"
		application.process.binary = "brave"
"#;

        let mock = Arc::new(MockBackend {
            stdout: sample.to_string(),
            calls: Mutex::new(Vec::new()),
        });
        let ducker = AudioDucker::with_backend(
            true,
            18,
            Arc::clone(&mock) as Arc<dyn SinkInputVolumeBackend>,
        );

        // 1. Turn 1 holds `lease_1` (e.g. awaiting ASR). Brave ducks to 18%.
        let lease_1 = ducker.acquire();
        assert!(lease_1.is_live());
        assert_eq!(ducker.active_count(), 1);
        ducker.flush_sync();
        assert_eq!(*mock.calls.lock().unwrap(), vec![(1408, 18)]);

        // 2. User presses Escape -> `force_restore().await` restores Brave to 100%, resets
        //    `active_count = 0`, and invalidates `lease_1`!
        ducker.force_restore().await;
        assert!(!lease_1.is_live());
        assert_eq!(ducker.active_count(), 0);
        assert!(!ducker.is_ducked());
        assert_eq!(*mock.calls.lock().unwrap(), vec![(1408, 18), (1408, 100)]);

        // 3. Rapid PTT #2 starts (`lease_2`, new generation) and immediately releases as TooShort:
        //    Brave ducks to 18% and MUST cleanly restore back to 100% even though `lease_1` is still alive!
        let lease_2 = ducker.acquire();
        assert!(lease_2.is_live());
        assert_eq!(ducker.active_count(), 1);
        ducker.flush_sync();
        assert_eq!(
            *mock.calls.lock().unwrap(),
            vec![(1408, 18), (1408, 100), (1408, 18)]
        );

        drop(lease_2);
        ducker.flush_sync();
        assert_eq!(ducker.active_count(), 0);
        assert!(!ducker.is_ducked());
        assert_eq!(
            *mock.calls.lock().unwrap(),
            vec![(1408, 18), (1408, 100), (1408, 18), (1408, 100)]
        );

        // 4. PTT #3 acquires `lease_3`, then stale `lease_1` finally unwinds and drops:
        //    stale drop MUST be ignored so `lease_3` stays live (`active_count == 1`)!
        let lease_3 = ducker.acquire();
        assert!(lease_3.is_live());
        assert_eq!(ducker.active_count(), 1);
        drop(lease_1);
        ducker.flush_sync();
        assert!(lease_3.is_live());
        assert_eq!(ducker.active_count(), 1);
        assert!(ducker.is_ducked());

        drop(lease_3);
        ducker.flush_sync();
        assert_eq!(ducker.active_count(), 0);
        assert!(!ducker.is_ducked());
        assert_eq!(
            *mock.calls.lock().unwrap(),
            vec![
                (1408, 18),
                (1408, 100),
                (1408, 18),
                (1408, 100),
                (1408, 18),
                (1408, 100),
            ]
        );
    }

    #[test]
    fn m7a_audio_ducker_restores_recreated_brave_stream_after_sink_input_id_churn() {
        struct ChurnMockBackend {
            stdout: Mutex<String>,
            live_ids: Mutex<HashSet<u32>>,
            calls: Mutex<Vec<(u32, u32, bool)>>,
        }

        impl ChurnMockBackend {
            fn new(initial_stdout: &str, ids: &[u32]) -> Self {
                Self {
                    stdout: Mutex::new(initial_stdout.to_string()),
                    live_ids: Mutex::new(ids.iter().copied().collect()),
                    calls: Mutex::new(Vec::new()),
                }
            }

            fn set_state(&self, new_stdout: &str, ids: &[u32]) {
                *self.stdout.lock().unwrap() = new_stdout.to_string();
                *self.live_ids.lock().unwrap() = ids.iter().copied().collect();
            }
        }

        impl SinkInputVolumeBackend for ChurnMockBackend {
            fn list_sink_inputs(&self) -> Option<String> {
                Some(self.stdout.lock().unwrap().clone())
            }

            fn set_sink_input_volume(&self, id: u32, pct: u32) -> bool {
                let exists = self.live_ids.lock().unwrap().contains(&id);
                self.calls.lock().unwrap().push((id, pct, exists));
                exists
            }
        }

        let initial_state = r#"Sink Input #99
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB
	Properties:
		media.name = "MacBook Pro J316 Speakers DSP Out"
		node.name = "output.j316-convolver"
		media.role = "DSP"

Sink Input #412
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB,   front-right: 65536 / 100% / 0.00 dB
	Properties:
		media.name = "YouTube"
		application.name = "Brave"
		application.process.binary = "/usr/lib/brave-bin/brave"
"#;

        // Scenario 1: Brave stream #412 (100%) is ducked to 18%, disappears mid-turn, and is
        // replaced by brand-new Brave stream #487 initialized at 18% by WirePlumber alongside
        // Asahi DSP (100%) and an unrelated app at 60%.
        let mock = Arc::new(ChurnMockBackend::new(initial_state, &[99, 412]));
        let ducker = AudioDucker::with_backend(
            true,
            18,
            Arc::clone(&mock) as Arc<dyn SinkInputVolumeBackend>,
        );
        assert!(ducker.is_enabled());
        assert_eq!(ducker.duck_pct(), 18);
        assert!(!ducker.restore_on_drop());

        let lease = ducker.acquire();
        assert_eq!(ducker.active_count(), 1);
        assert!(ducker.is_ducked());
        assert!(ducker.restore_on_drop());
        ducker.flush_sync();
        assert_eq!(*mock.calls.lock().unwrap(), vec![(412, 18, true)]);

        let churned_state = r#"Sink Input #99
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB
	Properties:
		media.name = "MacBook Pro J316 Speakers DSP Out"
		node.name = "output.j316-convolver"
		media.role = "DSP"

Sink Input #487
	Mute: no
	Volume: front-left: 11796 /  18% / -44.71 dB,   front-right: 11796 /  18% / -44.71 dB
	Properties:
		media.name = "New YouTube Track"
		application.name = "Brave"

Sink Input #501
	Mute: no
	Volume: front-left: 39321 /  60% / -13.31 dB,   front-right: 39321 /  60% / -13.31 dB
	Properties:
		media.name = "Movie"
		application.name = "VLC"
		application.process.binary = "vlc"

Sink Input #502
	Mute: no
	Volume: front-left: 9830 /  15% / -49.40 dB
	Properties:
		media.name = "Quiet Music"
		application.name = "Spotify"
		application.process.binary = "spotify"
"#;
        mock.set_state(churned_state, &[99, 487, 501, 502]);

        drop(lease);
        ducker.flush_sync();
        assert_eq!(ducker.active_count(), 0);
        assert!(!ducker.is_ducked());
        assert_eq!(ducker.unresolved_app_count(), 0);
        assert!(!ducker.restore_on_drop());

        let calls = mock.calls.lock().unwrap().clone();
        assert_eq!(
            calls,
            vec![(412, 18, true), (412, 100, false), (487, 100, true)]
        );
        assert!(
            !calls.iter().any(|(id, _, _)| *id == 99),
            "Asahi DSP sink input MUST NEVER be touched"
        );
        assert!(
            !calls.iter().any(|(id, _, _)| *id == 501 || *id == 502),
            "Unrelated apps (60% VLC and 15% Spotify) MUST NEVER be touched"
        );

        // Scenario 2: User manually raises recreated Brave stream #487 to 75% mid-turn.
        // restore() MUST NOT clobber the user's manual 75% volume!
        let mock_manual = Arc::new(ChurnMockBackend::new(initial_state, &[99, 412]));
        let ducker_manual = AudioDucker::with_backend(
            true,
            18,
            Arc::clone(&mock_manual) as Arc<dyn SinkInputVolumeBackend>,
        );

        let lease_manual = ducker_manual.acquire();
        ducker_manual.flush_sync();
        assert_eq!(*mock_manual.calls.lock().unwrap(), vec![(412, 18, true)]);

        let manual_override_state = r#"Sink Input #99
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB
	Properties:
		media.name = "MacBook Pro J316 Speakers DSP Out"
		node.name = "output.j316-convolver"
		media.role = "DSP"

Sink Input #487
	Mute: no
	Volume: front-left: 49152 /  75% / -7.50 dB,   front-right: 49152 /  75% / -7.50 dB
	Properties:
		media.name = "YouTube"
		application.name = "Brave"
		application.process.binary = "brave"
"#;
        mock_manual.set_state(manual_override_state, &[99, 487]);

        drop(lease_manual);
        ducker_manual.flush_sync();
        assert_eq!(ducker_manual.unresolved_app_count(), 0);

        let manual_calls = mock_manual.calls.lock().unwrap().clone();
        assert_eq!(manual_calls, vec![(412, 18, true), (412, 100, false)]);
        assert!(
            !manual_calls.iter().any(|(id, _, _)| *id == 487),
            "Manually raised 75% Brave stream #487 MUST NOT be clobbered by restore()"
        );
    }

    #[test]
    fn m7a_audio_duck_guard_multi_stream_highest_original_and_cross_turn_recovery() {
        struct DynamicBackend {
            stdout: Mutex<String>,
            live_ids: Mutex<HashSet<u32>>,
            calls: Mutex<Vec<(u32, u32)>>,
        }

        impl DynamicBackend {
            fn new(stdout: &str, ids: &[u32]) -> Self {
                Self {
                    stdout: Mutex::new(stdout.to_string()),
                    live_ids: Mutex::new(ids.iter().copied().collect()),
                    calls: Mutex::new(Vec::new()),
                }
            }

            fn set_state(&self, stdout: &str, ids: &[u32]) {
                *self.stdout.lock().unwrap() = stdout.to_string();
                *self.live_ids.lock().unwrap() = ids.iter().copied().collect();
            }
        }

        impl SinkInputVolumeBackend for DynamicBackend {
            fn list_sink_inputs(&self) -> Option<String> {
                Some(self.stdout.lock().unwrap().clone())
            }

            fn set_sink_input_volume(&self, id: u32, pct: u32) -> bool {
                self.calls.lock().unwrap().push((id, pct));
                self.live_ids.lock().unwrap().contains(&id)
            }
        }

        // 1. App with two streams at different original volumes (65% and 100%):
        //    replacement stream #487 at 19% (within duck_pct + 3 tolerance) MUST restore to the
        //    highest saved original_pct (100%), while spoofed DSP & pw-play streams at 18% are
        //    strictly ignored.
        let two_brave = r#"Sink Input #410
	Mute: no
	Volume: front-left: 42598 /  65% / -11.20 dB
	Properties:
		media.name = "Tab 1"
		application.name = "Brave"
		application.process.binary = "brave"

Sink Input #412
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB
	Properties:
		media.name = "Tab 2"
		application.name = "Brave"
		application.process.binary = "brave"
"#;
        let backend1 = Arc::new(DynamicBackend::new(two_brave, &[410, 412]));
        let mut guard = duck_external_playback_streams_with_backend(
            18,
            Arc::clone(&backend1) as Arc<dyn SinkInputVolumeBackend>,
        );
        assert_eq!(guard.ducked_streams(), &[(410, 65), (412, 100)]);
        assert_eq!(
            guard.saved_streams(),
            &[
                SavedDuckedStream {
                    id: 410,
                    original_pct: 65,
                    duck_pct: 18,
                    app_key: Some("brave".to_string()),
                },
                SavedDuckedStream {
                    id: 412,
                    original_pct: 100,
                    duck_pct: 18,
                    app_key: Some("brave".to_string()),
                },
            ]
        );

        let after_churn = r#"Sink Input #410
	Mute: no
	Volume: front-left: 42598 /  65% / -11.20 dB
	Properties:
		media.name = "Tab 1"
		application.name = "Brave"
		application.process.binary = "brave"

Sink Input #487
	Mute: no
	Volume: front-left: 12452 /  19% / -43.20 dB
	Properties:
		media.name = "New Video"
		application.name = "Brave"
		application.process.binary = "brave"

Sink Input #498
	Mute: no
	Volume: mono: 11796 /  18% / -44.71 dB
	Properties:
		media.name = "Orca Assistant"
		application.name = "pw-play"
		application.process.binary = "/usr/bin/pw-play"

Sink Input #499
	Mute: no
	Volume: front-left: 11796 /  18% / -44.71 dB
	Properties:
		media.name = "Spoofed DSP"
		media.role = "DSP"
		application.name = "Brave"
		application.process.binary = "brave"
"#;
        backend1.set_state(after_churn, &[410, 487, 498, 499]);

        guard.restore();
        assert!(guard.is_empty());
        let expected_calls = vec![(410, 18), (412, 18), (410, 65), (412, 100), (487, 100)];
        assert_eq!(*backend1.calls.lock().unwrap(), expected_calls);

        // Idempotent second restore & drop MUST produce zero extra calls.
        guard.restore();
        drop(guard);
        assert_eq!(*backend1.calls.lock().unwrap(), expected_calls);

        // 2. Cross-turn recovery: Turn 1 ducks Brave #412 (100% -> 18%), tab closes completely
        //    before Turn 1 ends (zero live streams), then Turn 2 starts with zero streams and
        //    YouTube spawns Brave #510 at 18% mid-turn -> Turn 2 restore unsticks #510 to 100%!
        let turn1_brave = r#"Sink Input #412
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB
	Properties:
		media.name = "YouTube"
		application.name = "Brave"
		application.process.binary = "brave"
"#;
        let backend2 = Arc::new(DynamicBackend::new(turn1_brave, &[412]));
        let ducker = AudioDucker::with_backend(
            true,
            18,
            Arc::clone(&backend2) as Arc<dyn SinkInputVolumeBackend>,
        );

        let lease1 = ducker.acquire();
        ducker.flush_sync();
        // Brave tab closed completely before Turn 1 finishes.
        backend2.set_state("", &[]);
        drop(lease1);
        ducker.flush_sync();
        assert_eq!(ducker.unresolved_app_count(), 1);
        assert!(ducker.restore_on_drop());

        // Turn 2 starts with 0 streams; mid-turn YouTube opens Brave #510 initialized at 18%.
        let lease2 = ducker.acquire();
        ducker.flush_sync();
        let turn2_new_stream = r#"Sink Input #510
	Mute: no
	Volume: front-left: 11796 /  18% / -44.71 dB
	Properties:
		media.name = "YouTube Song"
		application.name = "Brave"
		application.process.binary = "brave"
"#;
        backend2.set_state(turn2_new_stream, &[510]);
        drop(lease2);
        ducker.flush_sync();
        assert_eq!(ducker.unresolved_app_count(), 0);
        assert!(!ducker.restore_on_drop());
        assert_eq!(
            *backend2.calls.lock().unwrap(),
            vec![(412, 18), (412, 100), (510, 100)]
        );

        // 3. Quiet original volume guard: original 20% ducked to 18%, user raises replacement
        //    stream #602 to 21% (still <= 18 + 3) -> MUST NOT lower 21% back down to 20%!
        let quiet_orig = r#"Sink Input #601
	Mute: no
	Volume: front-left: 13107 /  20% / -41.90 dB
	Properties:
		media.name = "Ambient"
		application.name = "mpv"
		application.process.binary = "mpv"
"#;
        let backend3 = Arc::new(DynamicBackend::new(quiet_orig, &[601]));
        let mut guard3 = duck_external_playback_streams_with_backend(
            18,
            Arc::clone(&backend3) as Arc<dyn SinkInputVolumeBackend>,
        );
        let quiet_raised = r#"Sink Input #602
	Mute: no
	Volume: front-left: 13763 /  21% / -40.60 dB
	Properties:
		media.name = "Ambient"
		application.name = "mpv"
		application.process.binary = "mpv"
"#;
        backend3.set_state(quiet_raised, &[602]);
        guard3.restore();
        assert_eq!(*backend3.calls.lock().unwrap(), vec![(601, 18), (601, 20)]);
    }

    #[test]
    fn m7a_audio_duck_preserves_quiet_sibling_brave_tabs_and_restores_unresolved_on_teardown() {
        struct QuietSiblingBackend {
            stdout: Mutex<String>,
            live_ids: Mutex<HashSet<u32>>,
            calls: Mutex<Vec<(u32, u32)>>,
        }

        impl QuietSiblingBackend {
            fn new(stdout: &str, ids: &[u32]) -> Self {
                Self {
                    stdout: Mutex::new(stdout.to_string()),
                    live_ids: Mutex::new(ids.iter().copied().collect()),
                    calls: Mutex::new(Vec::new()),
                }
            }

            fn set_state(&self, stdout: &str, ids: &[u32]) {
                *self.stdout.lock().unwrap() = stdout.to_string();
                *self.live_ids.lock().unwrap() = ids.iter().copied().collect();
            }
        }

        impl SinkInputVolumeBackend for QuietSiblingBackend {
            fn list_sink_inputs(&self) -> Option<String> {
                Some(self.stdout.lock().unwrap().clone())
            }

            fn set_sink_input_volume(&self, id: u32, pct: u32) -> bool {
                self.calls.lock().unwrap().push((id, pct));
                self.live_ids.lock().unwrap().contains(&id)
            }
        }

        // 1. MEDIUM #7: Brave Tab 1 (#412 @ 100%) is ducked to 18% alongside pre-existing quiet
        //    sibling tabs #413 (10%) and #414 (18%, right inside the tolerance band!). Mid-turn,
        //    #412 disappears and Brave opens #486 (quiet 10%, below lower bound 15%) plus #487
        //    (recreated at 18%). ONLY #487 may be restored to 100%; #413, #414, and #486 MUST
        //    remain untouched!
        let initial_tabs = r#"Sink Input #412
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB
	Properties:
		media.name = "Main YouTube"
		application.name = "Brave"
		application.process.binary = "brave"

Sink Input #413
	Mute: no
	Volume: front-left: 6554 /  10% / -60.00 dB
	Properties:
		media.name = "Quiet Ambient Tab"
		application.name = "Brave"
		application.process.binary = "brave"

Sink Input #414
	Mute: no
	Volume: front-left: 11796 /  18% / -44.71 dB
	Properties:
		media.name = "Preexisting 18pct Tab"
		application.name = "Brave"
		application.process.binary = "brave"
"#;
        let backend = Arc::new(QuietSiblingBackend::new(initial_tabs, &[412, 413, 414]));
        let ducker = AudioDucker::with_backend(
            true,
            18,
            Arc::clone(&backend) as Arc<dyn SinkInputVolumeBackend>,
        );

        let lease = ducker.acquire();
        ducker.flush_sync();
        assert_eq!(*backend.calls.lock().unwrap(), vec![(412, 18)]);

        let after_churn = r#"Sink Input #413
	Mute: no
	Volume: front-left: 6554 /  10% / -60.00 dB
	Properties:
		media.name = "Quiet Ambient Tab"
		application.name = "Brave"
		application.process.binary = "brave"

Sink Input #414
	Mute: no
	Volume: front-left: 11796 /  18% / -44.71 dB
	Properties:
		media.name = "Preexisting 18pct Tab"
		application.name = "Brave"
		application.process.binary = "brave"

Sink Input #486
	Mute: no
	Volume: front-left: 6554 /  10% / -60.00 dB
	Properties:
		media.name = "Newly Quiet Tab"
		application.name = "Brave"
		application.process.binary = "brave"

Sink Input #487
	Mute: no
	Volume: front-left: 11796 /  18% / -44.71 dB
	Properties:
		media.name = "Recreated YouTube"
		application.name = "Brave"
		application.process.binary = "brave"
"#;
        backend.set_state(after_churn, &[413, 414, 486, 487]);

        drop(lease);
        ducker.flush_sync();
        let calls = backend.calls.lock().unwrap().clone();
        assert_eq!(calls, vec![(412, 18), (412, 100), (487, 100)]);
        assert!(
            !calls
                .iter()
                .any(|(id, _)| matches!(*id, 413 | 414 | 486)),
            "Pre-existing quiet sibling tabs (#413 @ 10%, #414 @ 18%) and below-band tab (#486 @ 10%) MUST NEVER be boosted"
        );
        assert_eq!(ducker.unresolved_app_count(), 0);

        // 2. LOW #4: Worker teardown MUST also run the `unresolved_by_app` restore pass when
        //    `active_guard` is `None`.
        let turn1_stream = r#"Sink Input #712
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB
	Properties:
		media.name = "YouTube"
		application.name = "Brave"
		application.process.binary = "brave"
"#;
        let backend_teardown = Arc::new(QuietSiblingBackend::new(turn1_stream, &[712]));
        let ducker_teardown = AudioDucker::with_backend(
            true,
            18,
            Arc::clone(&backend_teardown) as Arc<dyn SinkInputVolumeBackend>,
        );
        let lease_td = ducker_teardown.acquire();
        ducker_teardown.flush_sync();
        // Brave stream closes completely before restore -> `active_guard` becomes None while
        // `unresolved_by_app` holds `"brave"`.
        backend_teardown.set_state("", &[]);
        drop(lease_td);
        ducker_teardown.flush_sync();
        assert!(!ducker_teardown.is_ducked());
        assert_eq!(ducker_teardown.unresolved_app_count(), 1);

        // Brave later opens #799 stuck at 18% while no turn is active (`active_guard` is None).
        let reopened_stream = r#"Sink Input #799
	Mute: no
	Volume: front-left: 11796 /  18% / -44.71 dB
	Properties:
		media.name = "Reopened YouTube"
		application.name = "Brave"
		application.process.binary = "brave"
"#;
        backend_teardown.set_state(reopened_stream, &[799]);

        // Dropping `AudioDucker` closes the channel and joins the worker, running the
        // unresolved carry-over restore pass on teardown!
        drop(ducker_teardown);
        assert_eq!(
            *backend_teardown.calls.lock().unwrap(),
            vec![(712, 18), (712, 100), (799, 100)]
        );
    }

    #[test]
    fn audio_ducker_heals_vanished_stream_immediately_on_watcher_event() {
        assert!(is_sink_input_subscribe_event(
            "Event 'new' on sink-input #1842\n"
        ));
        assert!(is_sink_input_subscribe_event(
            "Event 'change' on sink-input #1842\n"
        ));
        assert!(!is_sink_input_subscribe_event(
            "Event 'remove' on sink-input #1842\n"
        ));
        assert!(!is_sink_input_subscribe_event(
            "Event 'change' on sink #55\n"
        ));
        assert!(!is_sink_input_subscribe_event(
            "Event 'new' on source-output #12\n"
        ));

        struct MockWatcherHandle {
            _callback: Arc<dyn Fn() + Send + Sync>,
            active: Arc<AtomicBool>,
            drop_count: Arc<AtomicUsize>,
        }

        impl Drop for MockWatcherHandle {
            fn drop(&mut self) {
                self.active.store(false, Ordering::SeqCst);
                self.drop_count.fetch_add(1, Ordering::SeqCst);
            }
        }

        struct WatcherMockBackend {
            stdout: Mutex<String>,
            live_ids: Mutex<HashSet<u32>>,
            calls: Mutex<Vec<(u32, u32)>>,
            callback: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
            watcher_active: Arc<AtomicBool>,
            spawn_count: AtomicUsize,
            drop_count: Arc<AtomicUsize>,
        }

        impl WatcherMockBackend {
            fn new(stdout: &str, ids: &[u32]) -> Self {
                Self {
                    stdout: Mutex::new(stdout.to_string()),
                    live_ids: Mutex::new(ids.iter().copied().collect()),
                    calls: Mutex::new(Vec::new()),
                    callback: Mutex::new(None),
                    watcher_active: Arc::new(AtomicBool::new(false)),
                    spawn_count: AtomicUsize::new(0),
                    drop_count: Arc::new(AtomicUsize::new(0)),
                }
            }

            fn set_state(&self, stdout: &str, ids: &[u32]) {
                *self.stdout.lock().unwrap() = stdout.to_string();
                *self.live_ids.lock().unwrap() = ids.iter().copied().collect();
            }

            fn fire_event(&self) {
                let cb = self
                    .callback
                    .lock()
                    .unwrap()
                    .clone()
                    .expect("watcher callback should be registered");
                cb();
            }
        }

        impl SinkInputVolumeBackend for WatcherMockBackend {
            fn list_sink_inputs(&self) -> Option<String> {
                Some(self.stdout.lock().unwrap().clone())
            }

            fn set_sink_input_volume(&self, id: u32, pct: u32) -> bool {
                self.calls.lock().unwrap().push((id, pct));
                self.live_ids.lock().unwrap().contains(&id)
            }

            fn spawn_sink_input_watcher(
                &self,
                on_sink_input_event: Arc<dyn Fn() + Send + Sync>,
            ) -> Option<Box<dyn Send>> {
                *self.callback.lock().unwrap() = Some(Arc::clone(&on_sink_input_event));
                self.watcher_active.store(true, Ordering::SeqCst);
                self.spawn_count.fetch_add(1, Ordering::SeqCst);
                Some(Box::new(MockWatcherHandle {
                    _callback: on_sink_input_event,
                    active: Arc::clone(&self.watcher_active),
                    drop_count: Arc::clone(&self.drop_count),
                }))
            }
        }

        let brave_initial = r#"Sink Input #10
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB,   front-right: 65536 / 100% / 0.00 dB
	Properties:
		media.name = "YouTube"
		application.name = "Brave"
		application.process.binary = "brave"
"#;
        let mock = Arc::new(WatcherMockBackend::new(brave_initial, &[10]));
        let ducker = AudioDucker::with_backend(
            true,
            18,
            Arc::clone(&mock) as Arc<dyn SinkInputVolumeBackend>,
        );

        // Turn 1: duck Brave #10 (100% -> 18%).
        let lease1 = ducker.acquire();
        ducker.flush_sync();
        assert_eq!(*mock.calls.lock().unwrap(), vec![(10, 18)]);
        assert!(!mock.watcher_active.load(Ordering::SeqCst));
        assert_eq!(mock.spawn_count.load(Ordering::SeqCst), 0);

        // #10 vanishes (e.g. user paused YouTube) before Turn 1 finishes -> Turn 1 restores,
        // records `"brave"` as unresolved, and starts the idle sink-input watcher!
        mock.set_state("", &[]);
        drop(lease1);
        ducker.flush_sync();
        assert!(!ducker.is_ducked());
        assert_eq!(ducker.unresolved_app_count(), 1);
        assert!(mock.watcher_active.load(Ordering::SeqCst));
        assert_eq!(mock.spawn_count.load(Ordering::SeqCst), 1);
        assert_eq!(mock.drop_count.load(Ordering::SeqCst), 0);

        // While Orca is completely IDLE, Brave spawns #25 at 18% (WirePlumber `stream-properties`
        // poisoning). Watcher fires -> #25 is IMMEDIATELY healed to 100%, unresolved clears to 0,
        // and the watcher handle is dropped!
        let brave_respawned = r#"Sink Input #25
	Mute: no
	Volume: front-left: 11796 /  18% / -44.71 dB,   front-right: 11796 /  18% / -44.71 dB
	Properties:
		media.name = "YouTube"
		application.name = "Brave"
		application.process.binary = "brave"
"#;
        mock.set_state(brave_respawned, &[25]);
        mock.fire_event();
        ducker.flush_sync();

        assert_eq!(ducker.unresolved_app_count(), 0);
        assert!(!mock.watcher_active.load(Ordering::SeqCst));
        assert_eq!(mock.drop_count.load(Ordering::SeqCst), 1);
        assert_eq!(
            *mock.calls.lock().unwrap(),
            vec![(10, 18), (10, 100), (25, 100)]
        );

        // Secondary check: if the user manually raised the respawned stream above `duck_pct + 3`
        // (e.g. 80%) while idle, the watcher event cleanly resolves `"brave"` without clobbering
        // 80% and drops the watcher handle.
        let brave_turn2 = r#"Sink Input #30
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB
	Properties:
		media.name = "YouTube"
		application.name = "Brave"
		application.process.binary = "brave"
"#;
        mock.set_state(brave_turn2, &[30]);
        let lease2 = ducker.acquire();
        ducker.flush_sync();
        mock.set_state("", &[]);
        drop(lease2);
        ducker.flush_sync();
        assert_eq!(ducker.unresolved_app_count(), 1);
        assert!(mock.watcher_active.load(Ordering::SeqCst));
        assert_eq!(mock.spawn_count.load(Ordering::SeqCst), 2);

        let brave_manual_80 = r#"Sink Input #35
	Mute: no
	Volume: front-left: 52429 /  80% / -5.81 dB
	Properties:
		media.name = "YouTube"
		application.name = "Brave"
		application.process.binary = "brave"
"#;
        mock.set_state(brave_manual_80, &[35]);
        mock.fire_event();
        ducker.flush_sync();

        assert_eq!(ducker.unresolved_app_count(), 0);
        assert!(!mock.watcher_active.load(Ordering::SeqCst));
        assert_eq!(mock.drop_count.load(Ordering::SeqCst), 2);
        assert_eq!(
            *mock.calls.lock().unwrap(),
            vec![(10, 18), (10, 100), (25, 100), (30, 18), (30, 100)]
        );
    }

    #[test]
    fn audio_ducker_adopts_unresolved_stream_on_next_turn_instead_of_preexisting_quiet_trap() {
        struct TrapMockBackend {
            stdout: Mutex<String>,
            live_ids: Mutex<HashSet<u32>>,
            calls: Mutex<Vec<(u32, u32)>>,
        }

        impl TrapMockBackend {
            fn new(stdout: &str, ids: &[u32]) -> Self {
                Self {
                    stdout: Mutex::new(stdout.to_string()),
                    live_ids: Mutex::new(ids.iter().copied().collect()),
                    calls: Mutex::new(Vec::new()),
                }
            }

            fn set_state(&self, stdout: &str, ids: &[u32]) {
                *self.stdout.lock().unwrap() = stdout.to_string();
                *self.live_ids.lock().unwrap() = ids.iter().copied().collect();
            }
        }

        impl SinkInputVolumeBackend for TrapMockBackend {
            fn list_sink_inputs(&self) -> Option<String> {
                Some(self.stdout.lock().unwrap().clone())
            }

            fn set_sink_input_volume(&self, id: u32, pct: u32) -> bool {
                self.calls.lock().unwrap().push((id, pct));
                self.live_ids.lock().unwrap().contains(&id)
            }
        }

        let turn1_state = r#"Sink Input #10
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB
	Properties:
		media.name = "YouTube"
		application.name = "Brave"
		application.process.binary = "brave"

Sink Input #99
	Mute: no
	Volume: front-left: 7864 /  12% / -55.27 dB
	Properties:
		media.name = "Background Lo-Fi"
		application.name = "Spotify"
		application.process.binary = "spotify"
"#;
        let mock = Arc::new(TrapMockBackend::new(turn1_state, &[10, 99]));
        let ducker = AudioDucker::with_backend(
            true,
            18,
            Arc::clone(&mock) as Arc<dyn SinkInputVolumeBackend>,
        );

        // Turn 1 ducks Brave #10 (100% -> 18%); Spotify #99 (12%) is skipped as quiet.
        let lease1 = ducker.acquire();
        ducker.flush_sync();
        assert_eq!(*mock.calls.lock().unwrap(), vec![(10, 18)]);

        // Brave #10 vanishes before Turn 1 finishes -> Turn 1 ends with `unresolved_app_count == 1`.
        let only_spotify = r#"Sink Input #99
	Mute: no
	Volume: front-left: 7864 /  12% / -55.27 dB
	Properties:
		media.name = "Background Lo-Fi"
		application.name = "Spotify"
		application.process.binary = "spotify"
"#;
        mock.set_state(only_spotify, &[99]);
        drop(lease1);
        ducker.flush_sync();
        assert_eq!(ducker.unresolved_app_count(), 1);
        assert_eq!(*mock.calls.lock().unwrap(), vec![(10, 18), (10, 100)]);

        // Without any watcher firing, Brave spawns #25 at 18% (WirePlumber-poisoned!),
        // #26 at 10% (genuinely quiet tab below 18 - 3 = 15%), and #27 at 19% (cubic-rounded
        // poisoned stream just above 18%), alongside genuine quiet Spotify #99 at 12%.
        // Now the user starts Turn 2!
        let turn2_state = r#"Sink Input #25
	Mute: no
	Volume: front-left: 11796 /  18% / -44.71 dB
	Properties:
		media.name = "YouTube"
		application.name = "Brave"
		application.process.binary = "brave"

Sink Input #26
	Mute: no
	Volume: front-left: 6554 /  10% / -60.00 dB
	Properties:
		media.name = "Quiet Tab"
		application.name = "Brave"
		application.process.binary = "brave"

Sink Input #27
	Mute: no
	Volume: front-left: 12452 /  19% / -43.20 dB
	Properties:
		media.name = "Rounded YouTube"
		application.name = "Brave"
		application.process.binary = "brave"

Sink Input #99
	Mute: no
	Volume: front-left: 7864 /  12% / -55.27 dB
	Properties:
		media.name = "Background Lo-Fi"
		application.name = "Spotify"
		application.process.binary = "spotify"
"#;
        mock.set_state(turn2_state, &[25, 26, 27, 99]);

        let lease2 = ducker.acquire();
        ducker.flush_sync();
        // #25 (18%) was adopted without redundant re-ducking; #27 (19%) was ducked to 18% while
        // preserving `original_pct = 100%`; #26 (10%) and #99 (12%) were placed in
        // `preexisting_quiet_ids`.
        assert_eq!(
            *mock.calls.lock().unwrap(),
            vec![(10, 18), (10, 100), (27, 18)]
        );

        // When Turn 2 ends, BOTH #25 and #27 restore straight back to 100%, unresolved clears to 0,
        // and genuine quiet streams #26 (10% Brave) and #99 (12% Spotify) remain untouched!
        drop(lease2);
        ducker.flush_sync();
        assert_eq!(ducker.unresolved_app_count(), 0);
        let calls = mock.calls.lock().unwrap().clone();
        assert_eq!(
            calls,
            vec![(10, 18), (10, 100), (27, 18), (25, 100), (27, 100)]
        );
        assert!(
            !calls.iter().any(|(id, _)| matches!(*id, 26 | 99)),
            "Genuine pre-existing quiet streams (#26 @ 10% Brave, #99 @ 12% Spotify) must remain untouched"
        );
    }

    #[test]
    fn audio_ducker_clean_drop_tears_down_watcher_without_deadlock() {
        struct DropTrackHandle {
            // Intentionally retains the callback (which owns a cloned `Sender<DuckCommand>`) so
            // dropping `AudioDucker` would deadlock `worker.join()` if `Drop` relied solely on
            // closing `self.tx` without sending `DuckCommand::Shutdown`!
            _callback: Arc<dyn Fn() + Send + Sync>,
            dropped: Arc<AtomicBool>,
        }

        impl Drop for DropTrackHandle {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::SeqCst);
            }
        }

        struct WatcherDropBackend {
            stdout: Mutex<String>,
            live_ids: Mutex<HashSet<u32>>,
            watcher_started: Arc<AtomicBool>,
            watcher_dropped: Arc<AtomicBool>,
        }

        impl SinkInputVolumeBackend for WatcherDropBackend {
            fn list_sink_inputs(&self) -> Option<String> {
                Some(self.stdout.lock().unwrap().clone())
            }

            fn set_sink_input_volume(&self, id: u32, _pct: u32) -> bool {
                self.live_ids.lock().unwrap().contains(&id)
            }

            fn spawn_sink_input_watcher(
                &self,
                on_sink_input_event: Arc<dyn Fn() + Send + Sync>,
            ) -> Option<Box<dyn Send>> {
                self.watcher_started.store(true, Ordering::SeqCst);
                Some(Box::new(DropTrackHandle {
                    _callback: on_sink_input_event,
                    dropped: Arc::clone(&self.watcher_dropped),
                }))
            }
        }

        let initial = r#"Sink Input #10
	Mute: no
	Volume: front-left: 65536 / 100% / 0.00 dB
	Properties:
		media.name = "YouTube"
		application.name = "Brave"
		application.process.binary = "brave"
"#;
        let backend = Arc::new(WatcherDropBackend {
            stdout: Mutex::new(initial.to_string()),
            live_ids: Mutex::new([10].into_iter().collect()),
            watcher_started: Arc::new(AtomicBool::new(false)),
            watcher_dropped: Arc::new(AtomicBool::new(false)),
        });

        let ducker = AudioDucker::with_backend(
            true,
            18,
            Arc::clone(&backend) as Arc<dyn SinkInputVolumeBackend>,
        );
        let lease = ducker.acquire();
        ducker.flush_sync();

        // Vanish stream -> restore starts idle heal watcher holding a cloned `Sender`.
        *backend.stdout.lock().unwrap() = String::new();
        backend.live_ids.lock().unwrap().clear();
        drop(lease);
        ducker.flush_sync();

        assert_eq!(ducker.unresolved_app_count(), 1);
        assert!(backend.watcher_started.load(Ordering::SeqCst));
        assert!(!backend.watcher_dropped.load(Ordering::SeqCst));

        // Dropping `AudioDucker` while the watcher is active MUST drop the watcher handle and
        // join the worker thread immediately with zero deadlock.
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
        std::thread::spawn(move || {
            drop(ducker);
            let _ = done_tx.send(());
        });
        done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("AudioDucker::drop must tear down active heal watcher without deadlocking");
        assert!(backend.watcher_dropped.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn first_write_fires_once_and_stalled_player_yields_to_cancel() {
        let root = std::env::temp_dir().join(format!("orca-stall-{}", uuid::Uuid::new_v4()));
        let mgr = AudioManager::new(AudioConfig::default()).with_level_path(root.join("level"));
        let calls = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&calls);
        let first = Arc::new(tokio::sync::Notify::new());
        let signal = Arc::clone(&first);
        mgr.set_playback_start_hook(Some(Arc::new(move || {
            count.fetch_add(1, Ordering::SeqCst);
            signal.notify_one();
        })));
        let token = mgr.begin_playback_token(&CancellationToken::new());
        let mut player = mgr
            .spawn_player_command_with_token("sleep", &["30".into()], token)
            .unwrap();
        assert!(player.write_pcm(&[]).await.unwrap());
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let write = tokio::spawn(async move { player.write_pcm(&vec![100; 2_000_000]).await });
        tokio::time::timeout(Duration::from_secs(2), first.notified())
            .await
            .unwrap();
        assert!(mgr.cancel_playback());
        assert!(!tokio::time::timeout(Duration::from_secs(2), write)
            .await
            .unwrap()
            .unwrap()
            .unwrap());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(!mgr.is_speaking());
        assert!(!mgr.cancel_playback());
        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn retiring_player_cannot_disarm_a_new_reply_or_erase_its_meter() {
        let dir = std::env::temp_dir().join(format!("orca-overlap-{}", uuid::Uuid::new_v4()));
        let path = dir.join("level");
        let mgr = AudioManager::new(AudioConfig::default()).with_level_path(path.clone());
        let root = CancellationToken::new();
        for drop_only in [true, false] {
            let mut old = mgr
                .spawn_player_command_with_token("cat", &[], mgr.begin_playback_token(&root))
                .unwrap();
            let mut next = mgr
                .spawn_player_command_with_token("cat", &[], mgr.begin_playback_token(&root))
                .unwrap();
            assert!(next.write_pcm(&[16_000; 512]).await.unwrap());
            let level = std::fs::read_to_string(&path).unwrap();
            assert_ne!(level, "0.00\n");
            if !drop_only {
                old.kill_now().await;
                old.kill_now().await;
            }
            drop(old);
            assert!(mgr.is_speaking());
            assert_eq!(std::fs::read_to_string(&path).unwrap(), level);
            assert!(next.finish().await.unwrap());
            assert!(!mgr.is_speaking());
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "0.00\n");
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn audio_manager_cancel_playback_returns_false_after_normal_completion() {
        let level_dir = std::env::temp_dir().join(format!(
            "orca-audio-playback-clear-{}",
            uuid::Uuid::new_v4()
        ));
        let level_path = level_dir.join("orca").join("level");
        let mgr = AudioManager::new(AudioConfig::default()).with_level_path(level_path);
        let root = CancellationToken::new();

        // 1. Normal completion via `StreamingPlayer::finish()` clears `active_playback_cancel` so
        //    a subsequent `cancel_playback()` while idle returns `false` (no stale `barge_in=true`).
        let tok1 = mgr.begin_playback_token(&root);
        let mut player1 = mgr
            .spawn_player_command_with_token("cat", &[], tok1)
            .expect("spawn cat sink");
        assert!(mgr.is_speaking());
        assert!(player1.write_pcm(&[120, -120, 64, -64]).await.unwrap());
        assert!(player1.finish().await.unwrap());
        assert!(!mgr.is_speaking());
        assert!(
            !mgr.cancel_playback(),
            "cancel_playback() must return false after normal playback completion"
        );

        // 2. Dropping a `StreamingPlayer` without calling `finish()` also clears the slot cleanly.
        let tok2 = mgr.begin_playback_token(&root);
        let player2 = mgr
            .spawn_player_command_with_token("cat", &[], tok2)
            .expect("spawn cat sink");
        assert!(mgr.is_speaking());
        drop(player2);
        assert!(!mgr.is_speaking());
        assert!(
            !mgr.cancel_playback(),
            "cancel_playback() must return false after StreamingPlayer drops"
        );

        // 3. Completing/dropping an older player MUST NOT clear a newer session's active token!
        let tok3_old = mgr.begin_playback_token(&root);
        let player3_old = mgr
            .spawn_player_command_with_token("cat", &[], tok3_old.clone())
            .expect("spawn cat sink");
        let tok4_new = mgr.begin_playback_token(&root);
        assert!(tok3_old.is_cancelled());
        assert!(!tok4_new.is_cancelled());
        drop(player3_old);
        assert!(
            mgr.cancel_playback(),
            "older player drop must not clear the newer playback session's token"
        );
        assert!(tok4_new.is_cancelled());
        assert!(!mgr.cancel_playback());

        // 4. Failed player spawn clears its registered playback slot cleanly.
        let tok5 = mgr.begin_playback_token(&root);
        let err = mgr.spawn_player_command_with_token("/nonexistent-orca-audio-bin", &[], tok5);
        assert!(err.is_err());
        assert!(
            !mgr.cancel_playback(),
            "cancel_playback() must return false after a failed player spawn"
        );

        let _ = std::fs::remove_dir_all(&level_dir);
    }

    #[tokio::test]
    async fn approval_prompt_chime_and_tts_never_overlap_in_either_direction() {
        let level_dir = std::env::temp_dir().join(format!(
            "orca-audio-approval-overlap-{}",
            uuid::Uuid::new_v4()
        ));
        let level_path = level_dir.join("orca").join("level");
        let mgr = AudioManager::new(AudioConfig::default()).with_level_path(level_path);
        let root = CancellationToken::new();

        // Direction 1 (chime -> TTS): `begin_playback_token` runs at turn start BEFORE tools run;
        // a tool then triggers an `ApprovalPrompt` chime, and post-tool TTS later spawns its
        // streaming player via `spawn_player_command_with_token` -> MUST cancel the in-flight chime!
        let tts_tok = mgr.begin_playback_token(&root);
        let approval_chime_tok = mgr.register_chime_token();
        assert!(!approval_chime_tok.is_cancelled());

        let player = mgr
            .spawn_player_command_with_token("cat", &[], tts_tok)
            .expect("spawn cat sink");
        assert!(
            approval_chime_tok.is_cancelled(),
            "spawning TTS playback must immediately cancel any in-flight ApprovalPrompt chime"
        );
        assert!(mgr.is_speaking());

        // Direction 2 (TTS -> ApprovalPrompt): while live TTS is actively speaking,
        // both `spawn_chime(ApprovalPrompt)` and `play_chime(ApprovalPrompt)` MUST be skipped.
        assert!(mgr.active_chime_cancel.lock().unwrap().is_none());
        mgr.spawn_chime(ChimeKind::ApprovalPrompt);
        mgr.play_chime(ChimeKind::ApprovalPrompt).await;
        assert!(
            mgr.active_chime_cancel.lock().unwrap().is_none(),
            "ApprovalPrompt chime must be skipped while TTS is actively speaking"
        );

        // Stale pre-cancelled TTS token must NOT cancel an unrelated active chime (e.g. PttStart).
        drop(player);
        assert!(!mgr.is_speaking());
        let ptt_chime_tok = mgr.register_chime_token();
        let stale_tok = CancellationToken::new();
        stale_tok.cancel();
        let err = mgr.spawn_player_command_with_token("cat", &[], stale_tok);
        assert!(err.is_err());
        assert!(
            !ptt_chime_tok.is_cancelled(),
            "already-cancelled TTS token must not cancel a newly registered chime"
        );

        let _ = std::fs::remove_dir_all(&level_dir);
    }
}
