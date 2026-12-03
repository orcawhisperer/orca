//! Full-Duplex Conversation Mode & Live Voice Barge-In engine.
//!
//! Provides:
//! - [`VadDetector`]: Silero VAD v4/v5 ONNX frame scorer with an adaptive RMS energy fallback
//!   so Layer 1 auto-follow-up works out of the box even before `silero_vad.onnx` is downloaded.
//! - [`FollowupEndpointMachine`] & [`capture_followup_utterance`]: 16 kHz mono 512-sample (32 ms)
//!   capture with `500 ms` pre-roll [`AudioRingBuffer`], live tmpfs audio level updates,
//!   `>= 128 ms` speech onset, `750 ms` trailing silence endpointing, `8 s` listen timeout,
//!   `20 s` max utterance cap, and `0600` WAV output.
//! - [`BargeInTriggerMachine`] & [`SpeakingBargeInMonitor`]: concurrent speaking-time Silero VAD
//!   monitor (armed ONLY when `SileroVadSession` is loaded and AEC policy is satisfied) enforcing
//!   an AEC3 convergence warmup (`650 ms`), stricter speaking-time VAD threshold (`0.85`), near-end
//!   PCM RMS energy floor (`0.045`), and sustained speech (`>= 380 ms`) before firing `<2 ms` TTS
//!   cancellation and handing the live `CaptureStream` plus `500 ms` pre-roll PCM directly into
//!   utterance completion without clipping the first syllable.
//! - [`is_probable_self_echo`] & [`advance_barge_in_circuit_breaker`]: speaking-time self-echo
//!   transcript filter and consecutive barge-in circuit breaker (`<= 2`) eliminating acoustic
//!   self-talk loops without ever blocking explicit short control commands (`"stop"`, `"wait"`,
//!   `"hold on"`).
//! - [`is_conversation_exit_phrase`] & [`is_explicit_disable_conversation_mode_phrase`]: strict
//!   short-utterance (`<= 5` words) end-of-conversation matchers.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};
use uuid::Uuid;

use crate::audio::{
    write_wav_i16_0600, AudioError, AudioRingBuffer, CaptureStream, CAPTURE_SAMPLE_RATE_HZ,
    VAD_FRAME_SAMPLES,
};
use crate::router_t0::strip_wake_prefix;
use crate::types::{AudioConfig, DuplexConfig};
use crate::ui_state::AudioLevelWriter;
use crate::wake::SileroVadSession;

/// Duration of one 512-sample VAD frame at 16 kHz (`32 ms`).
pub const VAD_FRAME_MS: u64 = 32;
/// Minimum sustained speech onset (ms) required before follow-up capture latches into recording.
pub const DEFAULT_SPEECH_ONSET_MS: u64 = 128;
/// Hard safety cap on any single follow-up or barge-in utterance (ms).
pub const DEFAULT_MAX_UTTERANCE_MS: u64 = 20_000;
/// Rolling pre-roll buffer duration (ms) kept ahead of follow-up speech onset.
pub const FOLLOWUP_PRE_ROLL_MS: u64 = 500;
/// Maximum wall-clock stall wait (ms) for any single PipeWire capture frame during recording
/// or barge-in Phase 2 before aborting cleanly (prevents wedging `turn_gate` if PipeWire stalls).
pub const RECORDING_FRAME_STALL_TIMEOUT_MS: u64 = 3_000;
/// Maximum consecutive speaking-time barge-in turns allowed before requiring a fresh PTT,
/// wake-word, or post-TTS follow-up turn (circuit breaker against acoustic self-talk loops).
pub const MAX_CONSECUTIVE_BARGE_INS: u32 = 2;

/// Converts a millisecond duration to whole VAD frames (ceiling, minimum 1).
#[inline]
pub fn ms_to_vad_frames(ms: u64) -> usize {
    ms.div_ceil(VAD_FRAME_MS).max(1) as usize
}

/// Computes normalized root-mean-square energy (`0.0..=1.0`) for a 16-bit PCM audio frame:
/// `sqrt(mean((sample / 32768.0)^2))`. Returns `0.0` for empty or non-finite input.
pub fn frame_rms(frame: &[i16]) -> f32 {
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

/// Abstract 16 kHz mono frame source (`CaptureStream` in production; synthetic stream in tests).
#[async_trait]
pub trait FrameSource: Send {
    async fn next_frame(
        &mut self,
        cancel: &CancellationToken,
    ) -> Result<Option<Vec<i16>>, AudioError>;
    async fn stop(self: Box<Self>);
}

#[async_trait]
impl FrameSource for CaptureStream {
    async fn next_frame(
        &mut self,
        cancel: &CancellationToken,
    ) -> Result<Option<Vec<i16>>, AudioError> {
        CaptureStream::next_frame(self, cancel).await
    }

    async fn stop(self: Box<Self>) {
        CaptureStream::stop(*self).await;
    }
}

/// Synchronous frame-level speech probability scorer (`0.0..=1.0`).
pub trait FrameSpeechScorer: Send {
    fn score_frame(&mut self, frame_512: &[i16]) -> f32;
    fn reset(&mut self);
}

/// Reusable VAD frame scorer: uses a loaded [`SileroVadSession`] when available, optionally
/// falling back to an adaptive RMS energy detector for Layer 1 follow-up listening when
/// `silero_vad.onnx` has not been downloaded yet.
///
/// Inside [`SpeakingBargeInMonitor`], `allow_rms_fallback` is set to `false` so ONNX errors
/// fail quiet (`0.0`) rather than falling back to RMS during speaker playback.
pub struct VadDetector {
    silero: Option<Arc<Mutex<SileroVadSession>>>,
    allow_rms_fallback: bool,
    rms_noise_floor: f32,
    rms_frames_seen: u32,
}

impl VadDetector {
    /// Creates a detector backed by `silero` when `Some`, or adaptive RMS fallback when `None`.
    pub fn new(silero: Option<Arc<Mutex<SileroVadSession>>>) -> Self {
        let mut detector = Self {
            silero,
            allow_rms_fallback: true,
            rms_noise_floor: 0.008,
            rms_frames_seen: 0,
        };
        detector.reset();
        detector
    }

    /// Creates a strict Silero-only detector (`allow_rms_fallback = false`) for speaking-time
    /// voice barge-in so ONNX errors fail quiet (`0.0`) rather than triggering on speaker RMS.
    pub fn silero_only(silero: Arc<Mutex<SileroVadSession>>) -> Self {
        let mut detector = Self {
            silero: Some(silero),
            allow_rms_fallback: false,
            rms_noise_floor: 0.008,
            rms_frames_seen: 0,
        };
        detector.reset();
        detector
    }

    /// Configures whether adaptive RMS fallback is permitted when Silero VAD is absent or errors.
    pub fn with_rms_fallback(mut self, allow: bool) -> Self {
        self.allow_rms_fallback = allow;
        self
    }

    /// Creates a pure adaptive RMS fallback detector (no ONNX session).
    pub fn rms_fallback() -> Self {
        Self::new(None)
    }

    /// Returns `true` when backed by a loaded Silero VAD ONNX session.
    pub fn has_silero(&self) -> bool {
        self.silero.is_some()
    }

    /// Returns `true` when adaptive RMS fallback is permitted on missing/errored Silero VAD.
    pub fn allows_rms_fallback(&self) -> bool {
        self.allow_rms_fallback
    }

    /// Resets Silero LSTM state (if present) and adaptive RMS floor state.
    pub fn reset(&mut self) {
        self.rms_noise_floor = 0.008;
        self.rms_frames_seen = 0;
        if let Some(ref session) = self.silero {
            if let Ok(mut guard) = session.lock() {
                guard.reset();
            }
        }
    }

    /// Scores one 512-sample (32 ms) 16 kHz frame synchronously, returning speech probability `0.0..=1.0`.
    pub fn score_frame_sync(&mut self, frame_512: &[i16]) -> f32 {
        if let Some(ref session) = self.silero {
            if let Ok(mut guard) = session.lock() {
                match guard.infer(frame_512) {
                    Ok(prob) if prob.is_finite() => return prob.clamp(0.0, 1.0),
                    Ok(_) => return 0.0,
                    Err(err) => {
                        if self.allow_rms_fallback {
                            warn!(error = %err, "Silero VAD inference failed; falling back to RMS frame score");
                        } else {
                            warn!(error = %err, "Silero VAD inference failed during barge-in; failing quiet (0.0)");
                            return 0.0;
                        }
                    }
                }
            } else if !self.allow_rms_fallback {
                return 0.0;
            }
        }
        if !self.allow_rms_fallback {
            return 0.0;
        }
        self.score_rms_adaptive(frame_512)
    }

    /// Async frame scorer offloading ONNX inference to `spawn_blocking` when Silero VAD is active.
    pub async fn score_frame(&mut self, frame_512: Vec<i16>) -> f32 {
        if let Some(ref session) = self.silero {
            let session_clone = Arc::clone(session);
            let frame_clone = frame_512.clone();
            match tokio::task::spawn_blocking(move || {
                let mut guard = session_clone
                    .lock()
                    .map_err(|_| "silero vad mutex poisoned".to_string())?;
                guard.infer(&frame_clone).map_err(|e| e.to_string())
            })
            .await
            {
                Ok(Ok(prob)) if prob.is_finite() => return prob.clamp(0.0, 1.0),
                Ok(Ok(_)) => return 0.0,
                Ok(Err(err)) => {
                    if self.allow_rms_fallback {
                        warn!(error = %err, "Silero VAD inference error; falling back to RMS score");
                    } else {
                        warn!(error = %err, "Silero VAD inference error during barge-in; failing quiet (0.0)");
                        return 0.0;
                    }
                }
                Err(err) => {
                    if self.allow_rms_fallback {
                        warn!(error = %err, "Silero VAD task join error; falling back to RMS score");
                    } else {
                        warn!(error = %err, "Silero VAD task join error during barge-in; failing quiet (0.0)");
                        return 0.0;
                    }
                }
            }
        }
        if !self.allow_rms_fallback {
            return 0.0;
        }
        self.score_rms_adaptive(&frame_512)
    }

    fn score_rms_adaptive(&mut self, frame_512: &[i16]) -> f32 {
        let rms = frame_rms(frame_512);
        if rms <= 0.0 {
            return 0.0;
        }

        // Slowly track quiet room floor while ignoring speech bursts.
        if self.rms_frames_seen < 6 {
            let capped = rms.clamp(0.004, 0.025);
            self.rms_noise_floor = 0.75 * self.rms_noise_floor + 0.25 * capped;
        } else if rms < self.rms_noise_floor * 1.8 {
            self.rms_noise_floor = (0.95 * self.rms_noise_floor + 0.05 * rms).clamp(0.004, 0.035);
        }
        self.rms_frames_seen = self.rms_frames_seen.saturating_add(1);

        let speech_floor = (self.rms_noise_floor * 2.5).max(0.016);
        let speech_ceiling = (speech_floor * 2.8).max(0.055);
        if rms <= speech_floor {
            return 0.0;
        }
        ((rms - speech_floor) / (speech_ceiling - speech_floor)).clamp(0.0, 1.0)
    }
}

impl FrameSpeechScorer for VadDetector {
    fn score_frame(&mut self, frame_512: &[i16]) -> f32 {
        self.score_frame_sync(frame_512)
    }

    fn reset(&mut self) {
        VadDetector::reset(self);
    }
}

/// Phase transition result emitted by [`FollowupEndpointMachine::push_frame`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EndpointStep {
    /// Keep feeding frames.
    Continue,
    /// Silence exceeded `followup_listen_timeout_ms` before speech onset.
    TimedOut,
    /// Utterance finished (trailing silence reached or max utterance duration capped).
    Complete(Vec<i16>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EndpointPhase {
    WaitingForSpeech,
    Recording,
}

/// Pure, deterministic VAD endpointing state machine with rolling `500 ms` pre-roll capture.
#[derive(Debug, Clone)]
pub struct FollowupEndpointMachine {
    pre_roll: AudioRingBuffer,
    phase: EndpointPhase,
    vad_threshold: f32,
    listen_timeout_frames: usize,
    speech_onset_frames: usize,
    speech_end_silence_frames: usize,
    max_recording_samples: usize,
    elapsed_wait_frames: usize,
    consecutive_speech_frames: usize,
    recorded_samples: Vec<i16>,
    trailing_silence_frames: usize,
}

impl FollowupEndpointMachine {
    /// Starts in `WaitingForSpeech` mode with a rolling `pre_roll_ms` (`500 ms`) buffer.
    pub fn new(
        vad_threshold: f32,
        followup_listen_timeout_ms: u64,
        speech_onset_ms: u64,
        speech_end_silence_ms: u64,
        max_utterance_ms: u64,
        pre_roll_ms: u64,
    ) -> Self {
        let effective_pre_roll_ms = pre_roll_ms.max(speech_onset_ms).max(VAD_FRAME_MS);
        let pre_roll =
            AudioRingBuffer::for_duration_ms(effective_pre_roll_ms, CAPTURE_SAMPLE_RATE_HZ);
        let pre_roll_capacity = pre_roll.capacity();
        let max_utterance_samples = ((max_utterance_ms.max(VAD_FRAME_MS) as u128
            * CAPTURE_SAMPLE_RATE_HZ as u128)
            / 1000) as usize;
        Self {
            pre_roll,
            phase: EndpointPhase::WaitingForSpeech,
            vad_threshold,
            listen_timeout_frames: ms_to_vad_frames(followup_listen_timeout_ms),
            speech_onset_frames: ms_to_vad_frames(speech_onset_ms),
            speech_end_silence_frames: ms_to_vad_frames(speech_end_silence_ms),
            max_recording_samples: pre_roll_capacity.saturating_add(max_utterance_samples),
            elapsed_wait_frames: 0,
            consecutive_speech_frames: 0,
            recorded_samples: Vec::new(),
            trailing_silence_frames: 0,
        }
    }

    /// Starts directly in `Recording` mode seeded with `pre_roll_samples` (used when
    /// [`SpeakingBargeInMonitor`] hands over its live stream after detecting interrupting speech).
    pub fn start_already_speaking(
        pre_roll_samples: Vec<i16>,
        vad_threshold: f32,
        speech_end_silence_ms: u64,
        max_utterance_ms: u64,
    ) -> Self {
        let max_post_samples = ((max_utterance_ms.max(VAD_FRAME_MS) as u128
            * CAPTURE_SAMPLE_RATE_HZ as u128)
            / 1000) as usize;
        let max_recording_samples = pre_roll_samples.len().saturating_add(max_post_samples);
        Self {
            pre_roll: AudioRingBuffer::new(1),
            phase: EndpointPhase::Recording,
            vad_threshold,
            listen_timeout_frames: 1,
            speech_onset_frames: 1,
            speech_end_silence_frames: ms_to_vad_frames(speech_end_silence_ms),
            max_recording_samples,
            elapsed_wait_frames: 0,
            consecutive_speech_frames: 0,
            recorded_samples: pre_roll_samples,
            trailing_silence_frames: 0,
        }
    }

    /// Returns `true` once speech onset has been confirmed and the machine is actively recording.
    pub fn is_recording(&self) -> bool {
        self.phase == EndpointPhase::Recording
    }

    /// Feeds one 512-sample (32 ms) frame and its VAD speech probability.
    pub fn push_frame(&mut self, frame: &[i16], vad_prob: f32) -> EndpointStep {
        match self.phase {
            EndpointPhase::WaitingForSpeech => {
                self.pre_roll.push_slice(frame);
                self.elapsed_wait_frames = self.elapsed_wait_frames.saturating_add(1);

                if vad_prob >= self.vad_threshold {
                    self.consecutive_speech_frames =
                        self.consecutive_speech_frames.saturating_add(1);
                    if self.consecutive_speech_frames >= self.speech_onset_frames {
                        self.phase = EndpointPhase::Recording;
                        self.recorded_samples = self.pre_roll.snapshot();
                        self.trailing_silence_frames = 0;
                    }
                    EndpointStep::Continue
                } else {
                    self.consecutive_speech_frames = 0;
                    if self.elapsed_wait_frames >= self.listen_timeout_frames {
                        EndpointStep::TimedOut
                    } else {
                        EndpointStep::Continue
                    }
                }
            }
            EndpointPhase::Recording => {
                self.recorded_samples.extend_from_slice(frame);
                if vad_prob >= self.vad_threshold {
                    self.trailing_silence_frames = 0;
                } else {
                    self.trailing_silence_frames = self.trailing_silence_frames.saturating_add(1);
                }

                if self.trailing_silence_frames >= self.speech_end_silence_frames
                    || self.recorded_samples.len() >= self.max_recording_samples
                {
                    let samples = std::mem::take(&mut self.recorded_samples);
                    EndpointStep::Complete(samples)
                } else {
                    EndpointStep::Continue
                }
            }
        }
    }
}

/// Pure, deterministic speaking-time barge-in trigger state machine.
///
/// Maintains a rolling `pre_roll_ms` (`500 ms`) [`AudioRingBuffer`] and triggers ONLY when:
/// 1. `armed` has remained continuously `true` past `aec_warmup_ms` (`650 ms` by default, giving
///    PipeWire WebRTC AEC3 time to converge after TTS onset while still filling pre-roll),
/// 2. Each frame passes BOTH `vad_prob >= vad_threshold` (`0.85` default) AND
///    `frame_rms(frame) >= min_rms` (`0.045` default) so low-energy post-AEC speaker echo never
///    triggers false barge-in, and
/// 3. Continuous qualifying speech sustains for `>= min_speech_ms` (`380 ms` default).
#[derive(Debug, Clone)]
pub struct BargeInTriggerMachine {
    pre_roll: AudioRingBuffer,
    vad_threshold: f32,
    min_rms: f32,
    aec_warmup_frames: usize,
    armed_frames: usize,
    min_speech_frames: usize,
    consecutive_speech_frames: usize,
}

impl BargeInTriggerMachine {
    /// Creates a trigger machine with VAD + sustained-duration guards only (`min_rms = 0.0`,
    /// `aec_warmup_ms = 0`). For live speaking-time barge-in with full anti-echo hardening, use
    /// [`Self::with_echo_guards`].
    pub fn new(vad_threshold: f32, min_speech_ms: u64, pre_roll_ms: u64) -> Self {
        Self::with_echo_guards(vad_threshold, 0.0, 0, min_speech_ms, pre_roll_ms)
    }

    /// Creates a hardened speaking-time barge-in trigger machine enforcing VAD probability,
    /// near-end PCM RMS energy floor, and AEC3 convergence warmup duration.
    pub fn with_echo_guards(
        vad_threshold: f32,
        min_rms: f32,
        aec_warmup_ms: u64,
        min_speech_ms: u64,
        pre_roll_ms: u64,
    ) -> Self {
        let effective_pre_roll_ms = pre_roll_ms.max(min_speech_ms).max(VAD_FRAME_MS);
        let aec_warmup_frames = if aec_warmup_ms == 0 {
            0
        } else {
            ms_to_vad_frames(aec_warmup_ms)
        };
        let min_rms = if min_rms.is_finite() {
            min_rms.max(0.0)
        } else {
            0.0
        };
        Self {
            pre_roll: AudioRingBuffer::for_duration_ms(
                effective_pre_roll_ms,
                CAPTURE_SAMPLE_RATE_HZ,
            ),
            vad_threshold,
            min_rms,
            aec_warmup_frames,
            armed_frames: 0,
            min_speech_frames: ms_to_vad_frames(min_speech_ms),
            consecutive_speech_frames: 0,
        }
    }

    pub fn min_speech_frames(&self) -> usize {
        self.min_speech_frames
    }

    pub fn aec_warmup_frames(&self) -> usize {
        self.aec_warmup_frames
    }

    pub fn armed_frames(&self) -> usize {
        self.armed_frames
    }

    pub fn consecutive_speech_frames(&self) -> usize {
        self.consecutive_speech_frames
    }

    /// Always updates the rolling pre-roll buffer (including during AEC warmup and while
    /// disarmed). When `armed` drops to `false`, resets both `armed_frames` and
    /// `consecutive_speech_frames`. Once `armed` has held past `aec_warmup_frames`, accumulates
    /// frames passing BOTH `vad_prob >= vad_threshold` and `frame_rms(frame) >= min_rms`,
    /// returning `Some(pre_roll_pcm)` the moment continuous speech reaches `min_speech_ms`.
    pub fn push_frame(&mut self, frame: &[i16], vad_prob: f32, armed: bool) -> Option<Vec<i16>> {
        self.pre_roll.push_slice(frame);
        if !armed {
            self.consecutive_speech_frames = 0;
            self.armed_frames = 0;
            return None;
        }
        self.armed_frames = self.armed_frames.saturating_add(1);
        if self.armed_frames <= self.aec_warmup_frames {
            self.consecutive_speech_frames = 0;
            return None;
        }
        if vad_prob >= self.vad_threshold && frame_rms(frame) >= self.min_rms {
            self.consecutive_speech_frames = self.consecutive_speech_frames.saturating_add(1);
            if self.consecutive_speech_frames >= self.min_speech_frames {
                self.consecutive_speech_frames = 0;
                return Some(self.pre_roll.snapshot());
            }
        } else {
            self.consecutive_speech_frames = 0;
        }
        None
    }

    pub fn reset(&mut self) {
        self.pre_roll.clear();
        self.consecutive_speech_frames = 0;
        self.armed_frames = 0;
    }
}

/// Outcome of hands-free follow-up capture after Orca finishes speaking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FollowupCapture {
    Speech { wav_path: PathBuf, duration_ms: i64 },
    TimedOut,
    Cancelled,
}

/// Allocates a unique per-capture WAV path inside `$XDG_RUNTIME_DIR/orca/` (or `ptt_wav_path` dir).
pub fn next_duplex_wav_path(audio_cfg: &AudioConfig, prefix: &str) -> PathBuf {
    let dir = audio_cfg
        .ptt_wav_path
        .as_deref()
        .and_then(Path::parent)
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| {
            if let Ok(runtime) = std::env::var("XDG_RUNTIME_DIR") {
                if !runtime.is_empty() {
                    return PathBuf::from(runtime).join("orca");
                }
            }
            PathBuf::from("/tmp/orca")
        });
    dir.join(format!("{prefix}-{}.wav", Uuid::new_v4().simple()))
}

/// Captures a single hands-free follow-up utterance from PipeWire (`16 kHz` mono, `512`-sample
/// chunks), updating the live tmpfs audio level meter, maintaining a `500 ms` pre-roll buffer,
/// timing out quietly on silence, and writing a `0600` WAV file on speech completion.
pub async fn capture_followup_utterance(
    audio_cfg: &AudioConfig,
    duplex_cfg: &DuplexConfig,
    vad_session: Option<Arc<Mutex<SileroVadSession>>>,
    level_path: PathBuf,
    wav_path: PathBuf,
    cancel: CancellationToken,
) -> Result<FollowupCapture, AudioError> {
    if cancel.is_cancelled() {
        return Ok(FollowupCapture::Cancelled);
    }
    let stream = CaptureStream::spawn(
        CAPTURE_SAMPLE_RATE_HZ,
        audio_cfg.capture_target.as_deref(),
        VAD_FRAME_SAMPLES,
    )?;
    let detector = VadDetector::new(vad_session);
    capture_followup_utterance_from_source(
        Box::new(stream),
        detector,
        duplex_cfg,
        level_path,
        wav_path,
        cancel,
    )
    .await
}

/// Internal/testable driver for [`capture_followup_utterance`] accepting any [`FrameSource`].
pub async fn capture_followup_utterance_from_source(
    mut stream: Box<dyn FrameSource>,
    mut detector: VadDetector,
    duplex_cfg: &DuplexConfig,
    level_path: PathBuf,
    wav_path: PathBuf,
    cancel: CancellationToken,
) -> Result<FollowupCapture, AudioError> {
    detector.reset();
    let mut level_meter = AudioLevelWriter::new(level_path);
    let mut machine = FollowupEndpointMachine::new(
        duplex_cfg.vad_threshold,
        duplex_cfg.followup_listen_timeout_ms,
        DEFAULT_SPEECH_ONSET_MS,
        duplex_cfg.speech_end_silence_ms,
        DEFAULT_MAX_UTTERANCE_MS,
        FOLLOWUP_PRE_ROLL_MS,
    );
    let started = Instant::now();
    // Wall-clock backstops so a stalled PipeWire stream can never wedge `turn_gate` indefinitely.
    let wall_listen_deadline =
        Duration::from_millis(duplex_cfg.followup_listen_timeout_ms.saturating_add(750));
    let mut recording_started_at: Option<Instant> = None;
    let max_recording_wall = Duration::from_millis(DEFAULT_MAX_UTTERANCE_MS.saturating_add(2_000));
    let stall_timeout = Duration::from_millis(RECORDING_FRAME_STALL_TIMEOUT_MS);

    let outcome = loop {
        if cancel.is_cancelled() {
            break Ok(FollowupCapture::Cancelled);
        }

        let frame_res = if !machine.is_recording() {
            let remaining = wall_listen_deadline.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                break Ok(FollowupCapture::TimedOut);
            }
            match tokio::time::timeout(remaining, stream.next_frame(&cancel)).await {
                Ok(res) => res,
                Err(_) => break Ok(FollowupCapture::TimedOut),
            }
        } else {
            let rec_start = *recording_started_at.get_or_insert_with(Instant::now);
            let remaining = max_recording_wall.saturating_sub(rec_start.elapsed());
            if remaining.is_zero() {
                break Ok(FollowupCapture::Cancelled);
            }
            match tokio::time::timeout(remaining.min(stall_timeout), stream.next_frame(&cancel))
                .await
            {
                Ok(res) => res,
                Err(_) => {
                    warn!("Follow-up PipeWire capture stalled during recording; aborting cleanly");
                    break Ok(FollowupCapture::Cancelled);
                }
            }
        };

        let frame = match frame_res {
            Ok(Some(f)) => f,
            Ok(None) => {
                if cancel.is_cancelled() {
                    break Ok(FollowupCapture::Cancelled);
                }
                break Ok(FollowupCapture::TimedOut);
            }
            Err(err) => break Err(err),
        };

        level_meter.push_samples(&frame);
        let vad_prob = detector.score_frame(frame.clone()).await;

        // Re-check cancellation immediately after ONNX scoring so a cancelled turn never writes a WAV
        // or returns `TimedOut`.
        if cancel.is_cancelled() {
            break Ok(FollowupCapture::Cancelled);
        }

        match machine.push_frame(&frame, vad_prob) {
            EndpointStep::Continue => {
                if machine.is_recording() && recording_started_at.is_none() {
                    recording_started_at = Some(Instant::now());
                }
            }
            EndpointStep::TimedOut => break Ok(FollowupCapture::TimedOut),
            EndpointStep::Complete(samples) => {
                if cancel.is_cancelled() {
                    break Ok(FollowupCapture::Cancelled);
                }
                match write_wav_i16_0600(&wav_path, &samples, CAPTURE_SAMPLE_RATE_HZ) {
                    Ok(duration_ms) => {
                        debug!(
                            wav = %wav_path.display(),
                            duration_ms,
                            samples = samples.len(),
                            silero = detector.has_silero(),
                            "Captured hands-free follow-up utterance"
                        );
                        break Ok(FollowupCapture::Speech {
                            wav_path,
                            duration_ms,
                        });
                    }
                    Err(err) => break Err(err),
                }
            }
        }
    };

    level_meter.reset();
    stream.stop().await;
    outcome
}

/// Outcome returned by [`SpeakingBargeInMonitor::finish`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BargeInOutcome {
    /// Sustained user speech triggered `<2 ms` TTS cancellation and the full interrupting
    /// utterance was captured directly from the live `CaptureStream` into `wav_path` (`0600`).
    Interrupted { wav_path: PathBuf, duration_ms: i64 },
    /// TTS finished normally without voice barge-in.
    CompletedNormally,
    /// Outer turn was cancelled (e.g. Escape, PTT, or daemon shutdown).
    Cancelled,
}

/// Concurrent speaking-time Silero VAD barge-in monitor.
///
/// Runs alongside Kokoro TTS playback ONLY when `SileroVadSession` is loaded and AEC policy is
/// satisfied. On sustained speech (`>= barge_in_min_speech_ms`), immediately cancels `tts_cancel`
/// (`<2 ms` PipeWire stop) and seamlessly continues capturing on the SAME `CaptureStream` (seeded
/// with the `500 ms` pre-roll ring buffer) until `speech_end_silence_ms` silence!
pub struct SpeakingBargeInMonitor {
    monitor_stop: CancellationToken,
    task: Option<JoinHandle<Result<BargeInOutcome, AudioError>>>,
}

/// Optional predicate blocking speaking-time barge-in (e.g. while an A2UI `ApprovalOverlay` is visible).
pub type BargeInBlockCheck = Arc<dyn Fn() -> bool + Send + Sync>;

/// Configuration and synchronization handles for [`SpeakingBargeInMonitor`].
pub struct BargeInMonitorConfig {
    pub duplex_cfg: DuplexConfig,
    pub speaking_flag: Arc<AtomicBool>,
    pub is_blocked: BargeInBlockCheck,
    pub level_path: PathBuf,
    pub wav_path: PathBuf,
    pub tts_cancel: CancellationToken,
    pub outer_cancel: CancellationToken,
}

impl SpeakingBargeInMonitor {
    /// Spawns a live PipeWire speaking-time barge-in monitor backed by a loaded [`SileroVadSession`].
    ///
    /// Uses [`VadDetector::silero_only`] (`allow_rms_fallback = false`) so ONNX errors fail quiet
    /// (`0.0`) rather than falling back to RMS while speakers are playing.
    pub fn spawn<F>(
        audio_cfg: &AudioConfig,
        vad_session: Arc<Mutex<SileroVadSession>>,
        cfg: BargeInMonitorConfig,
        on_triggered: F,
    ) -> Result<Self, AudioError>
    where
        F: FnOnce() + Send + 'static,
    {
        let stream = CaptureStream::spawn(
            CAPTURE_SAMPLE_RATE_HZ,
            audio_cfg.capture_target.as_deref(),
            VAD_FRAME_SAMPLES,
        )?;
        let detector = VadDetector::silero_only(vad_session);
        Ok(Self::spawn_with_source(
            Box::new(stream),
            detector,
            cfg,
            on_triggered,
        ))
    }

    /// Testable constructor accepting any [`FrameSource`] and [`VadDetector`].
    pub fn spawn_with_source<F>(
        stream: Box<dyn FrameSource>,
        detector: VadDetector,
        cfg: BargeInMonitorConfig,
        on_triggered: F,
    ) -> Self
    where
        F: FnOnce() + Send + 'static,
    {
        let monitor_stop = CancellationToken::new();
        let stop_for_task = monitor_stop.clone();

        let task = tokio::spawn(async move {
            run_speaking_barge_in_loop(stream, detector, cfg, stop_for_task, on_triggered).await
        });

        Self {
            monitor_stop,
            task: Some(task),
        }
    }

    /// Signals that TTS playback finished normally and awaits clean teardown (or completion of an
    /// already-triggered barge-in utterance capture). Always reaps the underlying `pw-record` child.
    pub async fn finish(mut self) -> Result<BargeInOutcome, AudioError> {
        self.monitor_stop.cancel();
        let Some(handle) = self.task.take() else {
            return Ok(BargeInOutcome::CompletedNormally);
        };
        match handle.await {
            Ok(res) => res,
            Err(err) => Err(AudioError::ProcessFailed(format!(
                "barge-in monitor task panicked: {err}"
            ))),
        }
    }
}

impl Drop for SpeakingBargeInMonitor {
    fn drop(&mut self) {
        self.monitor_stop.cancel();
        if let Some(handle) = self.task.take() {
            handle.abort();
        }
    }
}

async fn run_speaking_barge_in_loop<F>(
    mut stream: Box<dyn FrameSource>,
    mut detector: VadDetector,
    cfg: BargeInMonitorConfig,
    monitor_stop: CancellationToken,
    on_triggered: F,
) -> Result<BargeInOutcome, AudioError>
where
    F: FnOnce() + Send + 'static,
{
    let BargeInMonitorConfig {
        duplex_cfg,
        speaking_flag,
        is_blocked,
        level_path,
        wav_path,
        tts_cancel,
        outer_cancel,
    } = cfg;
    detector.reset();
    let mut trigger = BargeInTriggerMachine::with_echo_guards(
        duplex_cfg.effective_barge_in_vad_threshold(),
        duplex_cfg.effective_barge_in_min_rms(),
        duplex_cfg.barge_in_aec_warmup_ms,
        duplex_cfg.barge_in_min_speech_ms,
        duplex_cfg.barge_in_pre_roll_ms,
    );

    // Phase 1: Monitor live microphone frames while TTS is speaking.
    // Derive a combined cancel token for pre-trigger `stream.next_frame` so EITHER `outer_cancel`
    // OR `monitor_stop` (normal TTS completion) wakes `next_frame` instantaneously.
    let pre_trigger_cancel = CancellationToken::new();
    let pre_trigger_watcher_cancel = pre_trigger_cancel.clone();
    let outer_watch = outer_cancel.clone();
    let stop_watch = monitor_stop.clone();
    let watcher = tokio::spawn(async move {
        tokio::select! {
            biased;
            _ = outer_watch.cancelled() => pre_trigger_watcher_cancel.cancel(),
            _ = stop_watch.cancelled() => pre_trigger_watcher_cancel.cancel(),
            _ = pre_trigger_watcher_cancel.cancelled() => {}
        }
    });

    let mut triggered_pre_roll: Option<Vec<i16>> = None;
    let mut phase1_err: Option<AudioError> = None;

    loop {
        if outer_cancel.is_cancelled() || monitor_stop.is_cancelled() {
            break;
        }
        let frame = match stream.next_frame(&pre_trigger_cancel).await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(err) => {
                phase1_err = Some(err);
                break;
            }
        };

        let armed = speaking_flag.load(Ordering::SeqCst) && !is_blocked();
        let vad_prob = if armed {
            detector.score_frame(frame.clone()).await
        } else {
            0.0
        };

        if let Some(pre_roll_samples) = trigger.push_frame(&frame, vad_prob, armed) {
            if outer_cancel.is_cancelled() || monitor_stop.is_cancelled() || is_blocked() {
                break;
            }
            // Instant <2ms TTS stop!
            tts_cancel.cancel();
            on_triggered();
            triggered_pre_roll = Some(pre_roll_samples);
            break;
        }
    }

    pre_trigger_cancel.cancel();
    let _ = watcher.await;

    if let Some(err) = phase1_err {
        stream.stop().await;
        return Err(err);
    }

    let Some(pre_roll_samples) = triggered_pre_roll else {
        stream.stop().await;
        if outer_cancel.is_cancelled() {
            return Ok(BargeInOutcome::Cancelled);
        }
        return Ok(BargeInOutcome::CompletedNormally);
    };

    // Phase 2: Barge-in triggered! Ignore `monitor_stop` (which fires as TTS unwinds) and finish
    // capturing the interrupting utterance directly on the SAME live `CaptureStream` until
    // `speech_end_silence_ms` silence, `outer_cancel`, or bounded wall-clock stall timeout.
    let mut level_meter = AudioLevelWriter::new(level_path);
    let mut endpoint = FollowupEndpointMachine::start_already_speaking(
        pre_roll_samples,
        duplex_cfg.vad_threshold,
        duplex_cfg.speech_end_silence_ms,
        DEFAULT_MAX_UTTERANCE_MS,
    );
    let phase2_started = Instant::now();
    let max_phase2_wall = Duration::from_millis(DEFAULT_MAX_UTTERANCE_MS.saturating_add(2_000));
    let stall_timeout = Duration::from_millis(RECORDING_FRAME_STALL_TIMEOUT_MS);

    let outcome = loop {
        if outer_cancel.is_cancelled() || is_blocked() {
            break Ok(BargeInOutcome::Cancelled);
        }
        let remaining = max_phase2_wall.saturating_sub(phase2_started.elapsed());
        if remaining.is_zero() {
            break Ok(BargeInOutcome::Cancelled);
        }
        let frame_res = match tokio::time::timeout(
            remaining.min(stall_timeout),
            stream.next_frame(&outer_cancel),
        )
        .await
        {
            Ok(res) => res,
            Err(_) => {
                warn!("Barge-in Phase 2 PipeWire capture stalled; aborting cleanly");
                break Ok(BargeInOutcome::Cancelled);
            }
        };

        let frame = match frame_res {
            Ok(Some(f)) => f,
            Ok(None) => break Ok(BargeInOutcome::Cancelled),
            Err(err) => break Err(err),
        };

        level_meter.push_samples(&frame);
        let vad_prob = detector.score_frame(frame.clone()).await;

        // Re-check cancellation & overlay block immediately after ONNX inference.
        if outer_cancel.is_cancelled() || is_blocked() {
            break Ok(BargeInOutcome::Cancelled);
        }

        if let EndpointStep::Complete(samples) = endpoint.push_frame(&frame, vad_prob) {
            if outer_cancel.is_cancelled() || is_blocked() {
                break Ok(BargeInOutcome::Cancelled);
            }
            match write_wav_i16_0600(&wav_path, &samples, CAPTURE_SAMPLE_RATE_HZ) {
                Ok(duration_ms) => {
                    debug!(
                        wav = %wav_path.display(),
                        duration_ms,
                        samples = samples.len(),
                        "Captured live voice barge-in utterance"
                    );
                    break Ok(BargeInOutcome::Interrupted {
                        wav_path,
                        duration_ms,
                    });
                }
                Err(err) => break Err(err),
            }
        }
    };

    level_meter.reset();
    stream.stop().await;
    outcome
}

/// Normalizes a short spoken utterance for end-of-conversation phrase matching.
fn normalize_exit_phrase(raw: &str) -> String {
    let stripped = strip_wake_prefix(raw);
    let lowered: String = stripped
        .chars()
        .map(|c| match c {
            '\u{2018}' | '\u{2019}' => '\'',
            c if c.is_ascii_alphanumeric() || c == '\'' => c.to_ascii_lowercase(),
            _ => ' ',
        })
        .collect();
    lowered.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Returns `true` when `text` is a short (`<= 5` words) polite wrap-up / exit phrase that should
/// end the current hands-free follow-up loop without sending another cloud turn.
///
/// Strictly matches complete normalized phrases so multi-clause commands like
/// `"thanks, now open YouTube"` return `false`!
pub fn is_conversation_exit_phrase(text: &str) -> bool {
    let norm = normalize_exit_phrase(text);
    if norm.is_empty() {
        return false;
    }
    let word_count = norm.split_whitespace().count();
    if word_count > 5 {
        return false;
    }

    matches!(
        norm.as_str(),
        "thanks"
            | "thank you"
            | "thanks orca"
            | "thank you orca"
            | "thanks a lot"
            | "thank you so much"
            | "ok thanks"
            | "okay thanks"
            | "ok thank you"
            | "okay thank you"
            | "no thanks"
            | "no thank you"
            | "nope thanks"
            | "nope thank you"
            | "that's all"
            | "thats all"
            | "that is all"
            | "that'll be all"
            | "that will be all"
            | "that's it"
            | "thats it"
            | "that is it"
            | "all good"
            | "i'm all good"
            | "im all good"
            | "we're all good"
            | "were all good"
            | "all set"
            | "i'm all set"
            | "im all set"
            | "never mind"
            | "nevermind"
            | "never mind orca"
            | "nevermind orca"
            | "nothing else"
            | "no nothing else"
            | "nope nothing else"
            | "nothing else thanks"
            | "nothing else thank you"
            | "we're done"
            | "were done"
            | "we are done"
            | "i'm done"
            | "im done"
            | "i am done"
            | "done"
            | "done thanks"
            | "done thank you"
            | "stop listening"
            | "stop listening orca"
            | "exit conversation mode"
            | "stop conversation mode"
            | "disable conversation mode"
            | "turn off conversation mode"
            | "leave conversation mode"
            | "end conversation"
            | "end conversation mode"
            | "end the conversation"
            | "exit duplex mode"
            | "stop duplex mode"
            | "disable duplex mode"
            | "goodbye"
            | "bye"
            | "bye orca"
            | "goodbye orca"
    )
}

/// Returns `true` when the spoken exit phrase explicitly asks to disable persistent
/// Conversation Mode (not just politely wrapping up a single follow-up).
pub fn is_explicit_disable_conversation_mode_phrase(text: &str) -> bool {
    let norm = normalize_exit_phrase(text);
    matches!(
        norm.as_str(),
        "exit conversation mode"
            | "stop conversation mode"
            | "disable conversation mode"
            | "turn off conversation mode"
            | "leave conversation mode"
            | "end conversation mode"
            | "end conversation"
            | "end the conversation"
            | "exit duplex mode"
            | "stop duplex mode"
            | "disable duplex mode"
    )
}

/// Advances the speaking-time barge-in circuit breaker for the next duplex turn.
///
/// - Increments `barge_in_streak` on each non-echo speaking-time barge-in (`is_from_barge_in = true`).
/// - Resets `barge_in_streak` to `0` on Priority 2 post-TTS follow-up (`is_from_barge_in = false`).
/// - Returns `(next_barge_in_streak, arm_barge_in_next)` where `arm_barge_in_next` requires both
///   `turn_streak < max_turns` AND `next_barge_in_streak < MAX_CONSECUTIVE_BARGE_INS (2)`.
pub fn advance_barge_in_circuit_breaker(
    is_from_barge_in: bool,
    turn_streak: u32,
    max_turns: u32,
    barge_in_streak: u32,
) -> (u32, bool) {
    let next_streak = if is_from_barge_in {
        barge_in_streak.saturating_add(1)
    } else {
        0
    };
    let arm_next = turn_streak < max_turns && next_streak < MAX_CONSECUTIVE_BARGE_INS;
    (next_streak, arm_next)
}

/// Hard cap on words inspected from `spoken_reply` in [`is_probable_self_echo`].
const MAX_ECHO_REPLY_WORDS: usize = 160;
/// Hard cap on character length for any transcript or reply window compared with Levenshtein.
const MAX_ECHO_WINDOW_CHARS: usize = 160;

/// Normalizes text for self-echo comparison: lowercase, smart apostrophes -> `'`, strip
/// punctuation other than internal apostrophes, and split on whitespace (optionally capped to
/// `max_words` tokens so adversarial long strings run in strictly bounded time).
fn normalize_echo_words(raw: &str, max_words: Option<usize>) -> Vec<String> {
    let cap = max_words.unwrap_or(usize::MAX);
    let mut words = Vec::new();
    let mut cur = String::new();
    for c in raw.chars() {
        match c {
            '\u{2018}' | '\u{2019}' => cur.push('\''),
            c if c.is_alphanumeric() || c == '\'' => {
                for lc in c.to_lowercase() {
                    cur.push(lc);
                }
            }
            _ => {
                if !cur.is_empty() {
                    let trimmed = cur.trim_matches('\'');
                    if !trimmed.is_empty() {
                        words.push(trimmed.to_string());
                        if words.len() >= cap {
                            return words;
                        }
                    }
                    cur.clear();
                }
            }
        }
    }
    if !cur.is_empty() && words.len() < cap {
        let trimmed = cur.trim_matches('\'');
        if !trimmed.is_empty() {
            words.push(trimmed.to_string());
        }
    }
    words
}

/// Common English filler / desktop command stopwords excluded from the word-overlap rule so
/// shared function words (e.g. `"can"`, `"you"`, `"open"`, `"the"`, `"set"`, `"to"`) cannot
/// falsely discard genuine user barge-ins.
fn is_echo_stopword(word: &str) -> bool {
    matches!(
        word,
        "i" | "a"
            | "an"
            | "the"
            | "to"
            | "in"
            | "on"
            | "of"
            | "for"
            | "is"
            | "it"
            | "be"
            | "do"
            | "can"
            | "you"
            | "your"
            | "me"
            | "my"
            | "we"
            | "that"
            | "this"
            | "with"
            | "and"
            | "or"
            | "at"
            | "by"
            | "set"
            | "get"
            | "open"
            | "have"
            | "has"
            | "was"
            | "are"
    )
}

/// Explicit short user control phrases that MUST NEVER be discarded as self-echo.
fn is_short_barge_in_control_phrase(norm: &str) -> bool {
    matches!(
        norm,
        "stop"
            | "wait"
            | "no"
            | "yes"
            | "cancel"
            | "abort"
            | "pause"
            | "quiet"
            | "be quiet"
            | "hold on"
            | "hang on"
            | "no wait"
            | "wait stop"
            | "wait a second"
            | "wait a minute"
            | "can you stop"
            | "can you mute"
            | "can you pause"
            | "stop talking"
            | "shut up"
    )
}

/// Classic character-level Levenshtein edit distance in `O(min(m, n))` auxiliary memory.
fn levenshtein_chars(a: &[char], b: &[char]) -> usize {
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let mut prev: Vec<usize> = (0..=short.len()).collect();
    let mut curr = vec![0usize; short.len() + 1];
    for (i, &cl) in long.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cs) in short.iter().enumerate() {
            let cost = usize::from(cl != cs);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[short.len()]
}

/// Returns `true` when a **speaking-time barge-in** transcript is very likely a garbled acoustic
/// echo of `spoken_reply` (Orca's own TTS audio bleeding through the microphone).
///
/// **Safety invariants:**
/// - MUST ONLY be called for Priority 1 speaking-time barge-in captures — NEVER for Priority 2
///   post-TTS follow-up turns (so answering `"Open Chrome"` to `"Open Chrome or Brave?"` is never
///   rejected).
/// - NEVER blocks explicit exit/control phrases (`is_conversation_exit_phrase`, `"stop"`, `"wait"`,
///   `"no"`, `"yes"`, `"cancel"`, `"hold on"`, `"no wait"`, `"wait stop"`, `"can you stop"`,
///   `"can you mute"`, `"can you pause"`) or single-word (`< 2` words) commands.
/// - Strictly bounded CPU: inspects at most the first `160` words of `spoken_reply` and caps
///   compared windows to `160` chars with an `O(1)` length-ratio pre-check before Levenshtein.
/// - Rejects echo matches against any window missing a numeric token introduced by the user
///   (e.g. `"Set the volume to 80"` vs `"I set the system volume to 50 percent."`).
/// - Evaluates short-to-medium (`2..=12` words) transcripts against contiguous word windows of
///   length `n - 1`, `n`, and `n + 1` in `spoken_reply`:
///   - normalized character Levenshtein similarity `>= 0.66` (or `>= 0.62` within the opening
///     `max(8, n + 3)` words where TTS echo originates), OR
///   - non-stopword content-token overlap `>= 0.65` with at least 2 matching content words of
///     length `>= 2`.
pub fn is_probable_self_echo(transcript: &str, spoken_reply: &str) -> bool {
    if is_conversation_exit_phrase(transcript) {
        return false;
    }
    // Parse at most 13 words so any >12-word transcript exits in O(1).
    let t_words = normalize_echo_words(transcript, Some(13));
    let n = t_words.len();
    if !(2..=12).contains(&n) {
        return false;
    }
    let t_joined = t_words.join(" ");
    if is_short_barge_in_control_phrase(&t_joined) {
        return false;
    }

    let r_words = normalize_echo_words(spoken_reply, Some(MAX_ECHO_REPLY_WORDS));
    if r_words.is_empty() {
        return false;
    }

    let t_chars: Vec<char> = t_joined.chars().collect();
    if t_chars.is_empty() || t_chars.len() > MAX_ECHO_WINDOW_CHARS {
        return false;
    }

    let t_numeric_tokens: Vec<&str> = t_words
        .iter()
        .map(String::as_str)
        .filter(|w| w.chars().any(|c| c.is_ascii_digit()))
        .collect();

    let opening_word_limit = 8usize.max(n + 3);
    let mut window_lens = [n.saturating_sub(1), n, n + 1];
    window_lens.sort_unstable();

    let mut prev_w_len = 0usize;
    for w_len in window_lens {
        if w_len == 0 || w_len == prev_w_len || w_len > r_words.len() {
            continue;
        }
        prev_w_len = w_len;

        for start in 0..=(r_words.len() - w_len) {
            let window = &r_words[start..start + w_len];

            // If the user introduced a specific number/target not present in this reply window
            // (e.g. "Set the volume to 80" vs "...to 50 percent"), never treat this window as echo.
            if !t_numeric_tokens.is_empty()
                && t_numeric_tokens
                    .iter()
                    .any(|num_tok| !window.iter().any(|rw| rw == num_tok))
            {
                continue;
            }

            let w_joined = window.join(" ");
            let w_chars: Vec<char> = w_joined.chars().collect();
            let max_chars = t_chars.len().max(w_chars.len());
            let min_chars = t_chars.len().min(w_chars.len());
            let in_opening = start + w_len <= opening_word_limit;
            let threshold = if in_opening { 0.62 } else { 0.66 };

            if max_chars > 0
                && w_chars.len() <= MAX_ECHO_WINDOW_CHARS
                && (min_chars as f64 / max_chars as f64) >= threshold
            {
                let dist = levenshtein_chars(&t_chars, &w_chars);
                let sim = 1.0 - (dist as f64 / max_chars as f64);
                if sim >= threshold {
                    return true;
                }
            }

            // Content-word overlap (strictly excluding common stopwords so shared filler words
            // like "can you" / "open the" never falsely drop genuine user barge-ins).
            let mut used = vec![false; w_len];
            let mut matched_content = 0usize;
            for tw in &t_words {
                if is_echo_stopword(tw) || tw.chars().count() < 2 {
                    continue;
                }
                if let Some(pos) = window
                    .iter()
                    .enumerate()
                    .find(|(idx, rw)| !used[*idx] && *rw == tw)
                    .map(|(idx, _)| idx)
                {
                    used[pos] = true;
                    matched_content += 1;
                }
            }
            let overlap = matched_content as f64 / n.max(w_len) as f64;
            if matched_content >= 2 && overlap >= 0.65 {
                return true;
            }
        }
    }

    false
}

/// Read-only live probe checking whether PipeWire WebRTC AEC is active AND configured as Orca's
/// `capture_target` (suitable for running inside `spawn_blocking` at boot or on mode changes).
pub fn probe_live_aec_active(audio_cfg: &AudioConfig) -> bool {
    let report = crate::audio::inspect_aec_readiness(
        audio_cfg.capture_target.as_deref(),
        Path::new(""),
        None,
    );
    report.ready_for_aec_capture
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    fn silent_frame() -> Vec<i16> {
        vec![0i16; VAD_FRAME_SAMPLES]
    }

    fn speech_frame(amplitude: f32) -> Vec<i16> {
        (0..VAD_FRAME_SAMPLES)
            .map(|i| ((i as f32 * 0.25).sin() * amplitude) as i16)
            .collect()
    }

    fn tagged_frame(tag: i16) -> Vec<i16> {
        vec![tag; VAD_FRAME_SAMPLES]
    }

    struct VecFrameSource {
        frames: VecDeque<Vec<i16>>,
        delay: Duration,
        stopped: Arc<AtomicBool>,
    }

    impl VecFrameSource {
        fn new(frames: Vec<Vec<i16>>, delay: Duration, stopped: Arc<AtomicBool>) -> Self {
            Self {
                frames: frames.into(),
                delay,
                stopped,
            }
        }
    }

    #[async_trait]
    impl FrameSource for VecFrameSource {
        async fn next_frame(
            &mut self,
            cancel: &CancellationToken,
        ) -> Result<Option<Vec<i16>>, AudioError> {
            if !self.delay.is_zero() {
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return Ok(None),
                    _ = tokio::time::sleep(self.delay) => {}
                }
            } else if cancel.is_cancelled() {
                return Ok(None);
            }
            Ok(self.frames.pop_front())
        }

        async fn stop(self: Box<Self>) {
            self.stopped.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn duplex_config_defaults_match_spec() {
        let cfg = DuplexConfig::default();
        assert!(cfg.auto_followup_on_question);
        assert!(!cfg.conversation_mode_default);
        assert_eq!(cfg.followup_listen_timeout_ms, 8_000);
        assert_eq!(cfg.speech_end_silence_ms, 750);
        assert_eq!(cfg.post_tts_decay_ms, 350);
        assert!(cfg.barge_in_enabled);
        assert!(cfg.barge_in_require_aec);
        assert!(cfg.barge_in_headset_only);
        assert_eq!(cfg.barge_in_min_speech_ms, 380);
        assert_eq!(cfg.barge_in_pre_roll_ms, 500);
        assert!((cfg.barge_in_vad_threshold - 0.85).abs() < 1e-6);
        assert!((cfg.effective_barge_in_vad_threshold() - 0.85).abs() < 1e-6);
        assert!((cfg.barge_in_min_rms - 0.045).abs() < 1e-6);
        assert!((cfg.effective_barge_in_min_rms() - 0.045).abs() < 1e-6);
        assert_eq!(cfg.barge_in_aec_warmup_ms, 650);
        assert!((cfg.vad_threshold - 0.55).abs() < 1e-6);
        assert_eq!(cfg.max_continuous_turns, 12);
    }

    #[test]
    fn exit_phrase_matcher_handles_positives_and_rejects_multi_clause_commands() {
        let positives = [
            "thanks",
            "Thanks!",
            "Thank you.",
            "Thanks, Orca!",
            "thank you orca",
            "that's all",
            "That is all.",
            "all good",
            "never mind",
            "nevermind",
            "nothing else",
            "No, nothing else.",
            "we're done",
            "I'm done.",
            "stop listening",
            "exit conversation mode",
            "stop conversation mode",
            "end conversation",
            "Hey Orca, thanks!",
        ];
        for phrase in positives {
            assert!(
                is_conversation_exit_phrase(phrase),
                "expected exit phrase match for '{phrase}'"
            );
        }

        let negatives = [
            "",
            "   ",
            "thanks, now open YouTube",
            "Thanks, can you check my battery?",
            "all good, now switch to workspace 2",
            "I'm done with this file, open the browser",
            "never mind that, what time is it?",
            "tell me a joke about whales",
            "yes please",
            "open github",
            "that's all I remember about the bug, can you fix it?",
        ];
        for phrase in negatives {
            assert!(
                !is_conversation_exit_phrase(phrase),
                "MUST NOT exit conversation on '{phrase}'"
            );
        }

        assert!(is_explicit_disable_conversation_mode_phrase(
            "exit conversation mode"
        ));
        assert!(is_explicit_disable_conversation_mode_phrase(
            "Stop conversation mode."
        ));
        assert!(is_explicit_disable_conversation_mode_phrase(
            "end conversation"
        ));
        assert!(!is_explicit_disable_conversation_mode_phrase("thanks"));
        assert!(!is_explicit_disable_conversation_mode_phrase("that's all"));
    }

    #[test]
    fn adaptive_rms_fallback_distinguishes_silence_from_speech() {
        let mut vad = VadDetector::rms_fallback();
        assert!(!vad.has_silero());

        for _ in 0..10 {
            let p = vad.score_frame_sync(&silent_frame());
            assert!(p < 0.1, "silence scored {p}");
        }
        let room_noise = vec![150i16; VAD_FRAME_SAMPLES];
        for _ in 0..10 {
            let p = vad.score_frame_sync(&room_noise);
            assert!(p < 0.2, "room noise scored {p}");
        }

        let speech = speech_frame(4500.0);
        let p = vad.score_frame_sync(&speech);
        assert!(p >= 0.75, "moderate speech should score >= 0.75, got {p}");
    }

    #[test]
    fn followup_endpoint_machine_prepends_pre_roll_and_endpoints_on_silence() {
        // 500ms pre-roll (8000 samples = 15.625 frames), 128ms onset (4 frames), 750ms silence (24 frames).
        let mut m = FollowupEndpointMachine::new(0.55, 8_000, 128, 750, 20_000, 500);

        // Push 10 quiet pre-roll frames tagged 1..=10 (so pre-roll fills & wraps past 8000 samples).
        for tag in 1..=10i16 {
            assert_eq!(
                m.push_frame(&tagged_frame(tag), 0.1),
                EndpointStep::Continue
            );
            assert!(!m.is_recording());
        }

        // Brief 2-frame spike (< 128ms) must NOT latch recording.
        assert_eq!(m.push_frame(&tagged_frame(99), 0.9), EndpointStep::Continue);
        assert_eq!(m.push_frame(&tagged_frame(99), 0.9), EndpointStep::Continue);
        assert_eq!(m.push_frame(&tagged_frame(11), 0.1), EndpointStep::Continue);
        assert!(!m.is_recording());

        // Sustained 4 frames (128ms) of speech latches into Recording WITH full 500ms pre-roll!
        for tag in 20..=23i16 {
            assert_eq!(
                m.push_frame(&tagged_frame(tag), 0.85),
                EndpointStep::Continue
            );
        }
        assert!(m.is_recording());

        // 5 more speech frames.
        for tag in 24..=28i16 {
            assert_eq!(
                m.push_frame(&tagged_frame(tag), 0.9),
                EndpointStep::Continue
            );
        }

        // 23 silent frames (< 750ms) -> still recording; 24th silent frame (>= 750ms) -> Complete!
        let mut completed = None;
        for idx in 0..24 {
            match m.push_frame(&tagged_frame(100 + idx as i16), 0.05) {
                EndpointStep::Continue => assert!(idx < 23, "should complete on 24th silent frame"),
                EndpointStep::Complete(samples) => {
                    assert_eq!(idx, 23);
                    completed = Some(samples);
                }
                EndpointStep::TimedOut => panic!("unexpected timeout while recording"),
            }
        }
        let samples = completed.expect("must emit Complete");
        // Verify leading pre-roll was preserved ahead of onset tag 20!
        assert!(
            samples.contains(&11) && samples.contains(&20) && samples.contains(&28),
            "captured PCM must retain pre-roll + speech onset + body"
        );
        // Must equal exact 500ms pre-roll (8000) + 5 body frames + 24 trailing silence frames.
        assert_eq!(samples.len(), 8_000 + (5 + 24) * VAD_FRAME_SAMPLES);
    }

    #[test]
    fn followup_endpoint_machine_times_out_cleanly_on_silence() {
        // 320ms timeout = 10 frames of 32ms.
        let mut m = FollowupEndpointMachine::new(0.55, 320, 128, 750, 20_000, 500);
        for i in 0..9 {
            assert_eq!(
                m.push_frame(&silent_frame(), 0.05),
                EndpointStep::Continue,
                "frame {i} should not time out yet"
            );
        }
        assert_eq!(m.push_frame(&silent_frame(), 0.05), EndpointStep::TimedOut);
    }

    #[test]
    fn barge_in_trigger_requires_sustained_speech_and_rejects_short_coughs() {
        // min_speech_ms = 280ms -> 9 frames (288ms); pre_roll = 500ms (8000 samples).
        let mut trigger = BargeInTriggerMachine::new(0.55, 280, 500);
        assert_eq!(trigger.min_speech_frames(), 9);

        // Pre-fill 6 frames of background before cough.
        for tag in 1..=6i16 {
            assert!(trigger.push_frame(&tagged_frame(tag), 0.1, true).is_none());
        }

        // Short cough/click: 4 frames (128ms < 150ms) above threshold followed by silence -> MUST NOT trigger!
        for _ in 0..4 {
            assert!(trigger.push_frame(&tagged_frame(50), 0.92, true).is_none());
        }
        assert!(trigger.push_frame(&tagged_frame(0), 0.05, true).is_none());
        assert_eq!(trigger.consecutive_speech_frames(), 0);

        // Even 8 frames (256ms < 280ms) followed by silence -> MUST NOT trigger!
        for _ in 0..8 {
            assert!(trigger.push_frame(&tagged_frame(60), 0.85, true).is_none());
        }
        assert!(trigger.push_frame(&tagged_frame(0), 0.1, true).is_none());

        // When NOT armed (e.g. TTS not playing yet), even 12 frames MUST NOT trigger!
        for _ in 0..12 {
            assert!(trigger.push_frame(&tagged_frame(70), 0.95, false).is_none());
        }

        // Real sustained interrupting speech: 9 consecutive frames (288ms >= 280ms) while armed -> TRIGGERS!
        for i in 0..8 {
            assert!(
                trigger
                    .push_frame(&tagged_frame(200 + i), 0.85, true)
                    .is_none(),
                "should not trigger before 9th frame (frame {i})"
            );
        }
        let pre_roll = trigger
            .push_frame(&tagged_frame(208), 0.85, true)
            .expect("9th sustained speech frame (>= 280ms) must trigger barge-in");
        assert_eq!(
            pre_roll.len(),
            8_000,
            "500ms pre-roll = 8000 samples at 16kHz"
        );
        assert_eq!(*pre_roll.last().unwrap(), 208);
        assert!(
            pre_roll.contains(&70) && pre_roll.contains(&200),
            "pre-roll must preserve audio leading into the interrupting sentence"
        );
    }

    #[tokio::test]
    async fn async_followup_capture_handles_speech_timeout_and_cancel_with_0600_wav() {
        let root = std::env::temp_dir().join(format!("orca-duplex-fu-{}", Uuid::new_v4()));
        let level_path = root.join("level");
        let wav_path = root.join("followup.wav");

        let duplex_cfg = DuplexConfig {
            followup_listen_timeout_ms: 320,
            speech_end_silence_ms: 160, // 5 frames for fast deterministic test
            vad_threshold: 0.55,
            ..DuplexConfig::default()
        };

        // 1. Speech + trailing silence -> FollowupCapture::Speech with 0600 WAV file!
        let mut frames = Vec::new();
        for _ in 0..4 {
            frames.push(silent_frame());
        }
        for _ in 0..8 {
            frames.push(speech_frame(9000.0));
        }
        for _ in 0..6 {
            frames.push(silent_frame());
        }
        let stopped = Arc::new(AtomicBool::new(false));
        let source = VecFrameSource::new(frames, Duration::ZERO, Arc::clone(&stopped));
        let res = capture_followup_utterance_from_source(
            Box::new(source),
            VadDetector::rms_fallback(),
            &duplex_cfg,
            level_path.clone(),
            wav_path.clone(),
            CancellationToken::new(),
        )
        .await
        .unwrap();
        assert!(stopped.load(Ordering::SeqCst), "stream must be reaped");
        match res {
            FollowupCapture::Speech {
                wav_path: out,
                duration_ms,
            } => {
                assert_eq!(out, wav_path);
                assert!(duration_ms > 300, "duration_ms={duration_ms}");
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let mode = std::fs::metadata(&out).unwrap().permissions().mode() & 0o777;
                    assert_eq!(mode, 0o600);
                }
            }
            other => panic!("expected Speech, got {other:?}"),
        }
        assert_eq!(std::fs::read_to_string(&level_path).unwrap(), "0.00\n");

        // 2. Silence only -> FollowupCapture::TimedOut (no WAV written!).
        let wav_timeout = root.join("timeout.wav");
        let stopped2 = Arc::new(AtomicBool::new(false));
        let silence_frames = vec![silent_frame(); 15];
        let res2 = capture_followup_utterance_from_source(
            Box::new(VecFrameSource::new(
                silence_frames,
                Duration::ZERO,
                Arc::clone(&stopped2),
            )),
            VadDetector::rms_fallback(),
            &duplex_cfg,
            level_path.clone(),
            wav_timeout.clone(),
            CancellationToken::new(),
        )
        .await
        .unwrap();
        assert_eq!(res2, FollowupCapture::TimedOut);
        assert!(stopped2.load(Ordering::SeqCst));
        assert!(!wav_timeout.exists());

        // 3. Cancellation -> FollowupCapture::Cancelled immediately & reaps stream!
        let wav_cancel = root.join("cancel.wav");
        let stopped3 = Arc::new(AtomicBool::new(false));
        let cancel = CancellationToken::new();
        let cancel_trigger = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(15)).await;
            cancel_trigger.cancel();
        });
        let res3 = capture_followup_utterance_from_source(
            Box::new(VecFrameSource::new(
                vec![silent_frame(); 50],
                Duration::from_millis(10),
                Arc::clone(&stopped3),
            )),
            VadDetector::rms_fallback(),
            &duplex_cfg,
            level_path.clone(),
            wav_cancel.clone(),
            cancel,
        )
        .await
        .unwrap();
        assert_eq!(res3, FollowupCapture::Cancelled);
        assert!(stopped3.load(Ordering::SeqCst));
        assert!(!wav_cancel.exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn speaking_barge_in_monitor_cuts_tts_and_captures_full_interrupting_utterance() {
        let root = std::env::temp_dir().join(format!("orca-duplex-bi-{}", Uuid::new_v4()));
        let level_path = root.join("level");
        let wav_path = root.join("bargein.wav");

        let duplex_cfg = DuplexConfig {
            barge_in_min_speech_ms: 280, // 9 frames
            barge_in_pre_roll_ms: 500,
            barge_in_aec_warmup_ms: 0, // tested separately in m27_barge_in_hardening_*
            speech_end_silence_ms: 160, // 5 frames
            vad_threshold: 0.55,
            ..DuplexConfig::default()
        };

        // 4 silent pre-roll + 4 cough frames + 2 silent + 12 sustained speech frames + 6 trailing silent frames.
        let mut frames = Vec::new();
        for _ in 0..4 {
            frames.push(silent_frame());
        }
        for _ in 0..4 {
            frames.push(speech_frame(9500.0)); // short cough (< 150ms)
        }
        for _ in 0..2 {
            frames.push(silent_frame());
        }
        for _ in 0..12 {
            frames.push(speech_frame(11_000.0)); // real sustained interrupting speech!
        }
        for _ in 0..6 {
            frames.push(silent_frame()); // trailing silence to endpoint
        }

        let stopped = Arc::new(AtomicBool::new(false));
        let speaking_flag = Arc::new(AtomicBool::new(true));
        let tts_cancel = CancellationToken::new();
        let outer_cancel = CancellationToken::new();
        let triggered_cb = Arc::new(AtomicBool::new(false));
        let triggered_cb_clone = Arc::clone(&triggered_cb);

        let monitor = SpeakingBargeInMonitor::spawn_with_source(
            Box::new(VecFrameSource::new(
                frames,
                Duration::from_millis(2),
                Arc::clone(&stopped),
            )),
            VadDetector::rms_fallback(),
            BargeInMonitorConfig {
                duplex_cfg,
                speaking_flag,
                is_blocked: Arc::new(|| false),
                level_path: level_path.clone(),
                wav_path: wav_path.clone(),
                tts_cancel: tts_cancel.clone(),
                outer_cancel,
            },
            move || {
                triggered_cb_clone.store(true, Ordering::SeqCst);
            },
        );

        // Wait for barge-in to cut TTS (<500ms).
        tokio::time::timeout(Duration::from_secs(2), tts_cancel.cancelled())
            .await
            .expect("barge-in must cancel tts_cancel on sustained speech");
        assert!(triggered_cb.load(Ordering::SeqCst));

        // Even as TTS finishes unwinding and calls `monitor.finish()`, monitor MUST keep capturing
        // on the live stream until trailing silence and return `Interrupted`!
        let outcome = monitor.finish().await.unwrap();
        assert!(stopped.load(Ordering::SeqCst));
        match outcome {
            BargeInOutcome::Interrupted {
                wav_path: out,
                duration_ms,
            } => {
                assert_eq!(out, wav_path);
                assert!(
                    duration_ms >= 500,
                    "must include 500ms pre-roll + continuation, got {duration_ms}ms"
                );
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let mode = std::fs::metadata(&out).unwrap().permissions().mode() & 0o777;
                    assert_eq!(mode, 0o600);
                }
            }
            other => panic!("expected Interrupted, got {other:?}"),
        }

        // Also verify normal completion (only a 4-frame cough, no sustained speech) -> CompletedNormally!
        let stopped_norm = Arc::new(AtomicBool::new(false));
        let tts_cancel_norm = CancellationToken::new();
        let mut cough_only = vec![silent_frame(); 3];
        for _ in 0..4 {
            cough_only.push(speech_frame(9500.0));
        }
        cough_only.extend(vec![silent_frame(); 20]);

        let monitor_norm = SpeakingBargeInMonitor::spawn_with_source(
            Box::new(VecFrameSource::new(
                cough_only,
                Duration::from_millis(2),
                Arc::clone(&stopped_norm),
            )),
            VadDetector::rms_fallback(),
            BargeInMonitorConfig {
                duplex_cfg: DuplexConfig::default(),
                speaking_flag: Arc::new(AtomicBool::new(true)),
                is_blocked: Arc::new(|| false),
                level_path: level_path.clone(),
                wav_path: root.join("norm.wav"),
                tts_cancel: tts_cancel_norm.clone(),
                outer_cancel: CancellationToken::new(),
            },
            || panic!("short cough must NOT trigger barge-in"),
        );

        tokio::time::sleep(Duration::from_millis(30)).await;
        let norm_outcome = monitor_norm.finish().await.unwrap();
        assert_eq!(norm_outcome, BargeInOutcome::CompletedNormally);
        assert!(!tts_cancel_norm.is_cancelled());
        assert!(stopped_norm.load(Ordering::SeqCst));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn h2_overlay_block_prevents_barge_in_and_l7_disables_rms_fallback() {
        let root = std::env::temp_dir().join(format!("orca-duplex-h2-l7-{}", Uuid::new_v4()));
        let level_path = root.join("level");

        // L7: VadDetector with `allow_rms_fallback = false` fails quiet (0.0) even on loud speech!
        let mut strict_vad = VadDetector::rms_fallback().with_rms_fallback(false);
        assert!(!strict_vad.allows_rms_fallback());
        assert_eq!(strict_vad.score_frame_sync(&speech_frame(16_000.0)), 0.0);
        assert_eq!(strict_vad.score_frame(speech_frame(16_000.0)).await, 0.0);

        // H2: Active ApprovalOverlay (`is_blocked == true`) blocks speaking-time barge-in completely.
        let overlay_active = Arc::new(AtomicBool::new(true));
        let overlay_check = Arc::clone(&overlay_active);
        let stopped = Arc::new(AtomicBool::new(false));
        let tts_cancel = CancellationToken::new();
        let loud_frames = vec![speech_frame(14_000.0); 20];

        let monitor = SpeakingBargeInMonitor::spawn_with_source(
            Box::new(VecFrameSource::new(
                loud_frames,
                Duration::from_millis(1),
                Arc::clone(&stopped),
            )),
            VadDetector::rms_fallback(),
            BargeInMonitorConfig {
                duplex_cfg: DuplexConfig::default(),
                speaking_flag: Arc::new(AtomicBool::new(true)),
                is_blocked: Arc::new(move || overlay_check.load(Ordering::SeqCst)),
                level_path: level_path.clone(),
                wav_path: root.join("blocked.wav"),
                tts_cancel: tts_cancel.clone(),
                outer_cancel: CancellationToken::new(),
            },
            || panic!("barge-in MUST NOT fire while ApprovalOverlay is active"),
        );

        tokio::time::sleep(Duration::from_millis(40)).await;
        let outcome = monitor.finish().await.unwrap();
        assert_eq!(outcome, BargeInOutcome::CompletedNormally);
        assert!(!tts_cancel.is_cancelled());
        assert!(stopped.load(Ordering::SeqCst));
        assert!(!root.join("blocked.wav").exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn m4_wav_error_resets_level_and_reaps_stream_and_post_vad_cancel_skips_wav() {
        let root = std::env::temp_dir().join(format!("orca-duplex-m4-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let level_path = root.join("level");

        // 1. WAV write failure (destination is a directory!) MUST still reset `level` to "0.00\n"
        //    and explicitly call `stream.stop()`!
        let bad_wav_dir = root.join("not_a_file.wav");
        std::fs::create_dir_all(&bad_wav_dir).unwrap();
        let duplex_cfg = DuplexConfig {
            followup_listen_timeout_ms: 320,
            speech_end_silence_ms: 160,
            vad_threshold: 0.55,
            ..DuplexConfig::default()
        };
        let mut frames = vec![speech_frame(12_000.0); 8];
        frames.extend(vec![silent_frame(); 6]);
        let stopped = Arc::new(AtomicBool::new(false));
        let err = capture_followup_utterance_from_source(
            Box::new(VecFrameSource::new(
                frames,
                Duration::ZERO,
                Arc::clone(&stopped),
            )),
            VadDetector::rms_fallback(),
            &duplex_cfg,
            level_path.clone(),
            bad_wav_dir.clone(),
            CancellationToken::new(),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, AudioError::Io(_)));
        assert!(
            stopped.load(Ordering::SeqCst),
            "stream must be reaped on WAV write error"
        );
        assert_eq!(
            std::fs::read_to_string(&level_path).unwrap(),
            "0.00\n",
            "level meter must reset to 0.00 even on WAV write error"
        );

        // 2. Cancellation triggered right after final frame is read (before/after VAD scoring)
        //    MUST return `Cancelled` and write ZERO WAV file!
        struct CancelOnLastFrameSource {
            frames: VecDeque<Vec<i16>>,
            cancel: CancellationToken,
            stopped: Arc<AtomicBool>,
        }

        #[async_trait]
        impl FrameSource for CancelOnLastFrameSource {
            async fn next_frame(
                &mut self,
                cancel: &CancellationToken,
            ) -> Result<Option<Vec<i16>>, AudioError> {
                if cancel.is_cancelled() {
                    return Ok(None);
                }
                let frame = self.frames.pop_front();
                if self.frames.is_empty() {
                    // Cancel right as the final endpointing silence frame is handed out!
                    self.cancel.cancel();
                }
                Ok(frame)
            }

            async fn stop(self: Box<Self>) {
                self.stopped.store(true, Ordering::SeqCst);
            }
        }

        let mut frames2 = vec![speech_frame(12_000.0); 8];
        frames2.extend(vec![silent_frame(); 5]); // exact 5th silent frame would trigger Complete
        let cancel = CancellationToken::new();
        let stopped2 = Arc::new(AtomicBool::new(false));
        let wav_after_cancel = root.join("cancelled.wav");
        let res = capture_followup_utterance_from_source(
            Box::new(CancelOnLastFrameSource {
                frames: frames2.into(),
                cancel: cancel.clone(),
                stopped: Arc::clone(&stopped2),
            }),
            VadDetector::rms_fallback(),
            &duplex_cfg,
            level_path.clone(),
            wav_after_cancel.clone(),
            cancel,
        )
        .await
        .unwrap();
        assert_eq!(res, FollowupCapture::Cancelled);
        assert!(stopped2.load(Ordering::SeqCst));
        assert!(!wav_after_cancel.exists());
        assert_eq!(std::fs::read_to_string(&level_path).unwrap(), "0.00\n");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn m27_frame_rms_and_barge_in_hardening_guards_vad_rms_and_aec_warmup() {
        assert_eq!(frame_rms(&[]), 0.0);
        assert_eq!(frame_rms(&silent_frame()), 0.0);

        let quiet_echo = speech_frame(800.0); // RMS ~0.017 < 0.045
        let loud_user = speech_frame(6_000.0); // RMS ~0.129 >= 0.045
        assert!(frame_rms(&quiet_echo) > 0.01 && frame_rms(&quiet_echo) < 0.045);
        assert!(frame_rms(&loud_user) >= 0.045);

        // Default hardened parameters: vad >= 0.85, min_rms >= 0.045, warmup 650ms (21 frames),
        // min_speech 380ms (12 frames), pre_roll 500ms (8000 samples).
        let mut trigger = BargeInTriggerMachine::with_echo_guards(0.85, 0.045, 650, 380, 500);
        assert_eq!(trigger.aec_warmup_frames(), 21);
        assert_eq!(trigger.min_speech_frames(), 12);
        assert_eq!(trigger.armed_frames(), 0);

        // 1. Even loud high-VAD speech during the 650ms (21-frame) AEC warmup MUST NOT trigger,
        //    while pre-roll stays populated.
        for i in 0..21 {
            let mut f = loud_user.clone();
            f[0] = 500 + i as i16;
            assert!(
                trigger.push_frame(&f, 0.99, true).is_none(),
                "must remain suppressed during warmup frame {i}"
            );
            assert_eq!(trigger.consecutive_speech_frames(), 0);
        }
        assert_eq!(trigger.armed_frames(), 21);

        // 2. Post-warmup: high VAD (0.95) with low-energy speaker echo (< 0.045 RMS) MUST NOT trigger!
        for _ in 0..20 {
            assert!(trigger.push_frame(&quiet_echo, 0.95, true).is_none());
            assert_eq!(trigger.consecutive_speech_frames(), 0);
        }

        // 3. Post-warmup: loud frame with VAD below stricter 0.85 threshold (e.g. 0.78) MUST NOT trigger!
        for _ in 0..20 {
            assert!(trigger.push_frame(&loud_user, 0.78, true).is_none());
            assert_eq!(trigger.consecutive_speech_frames(), 0);
        }

        // 4. Dropping `armed` back to `false` MUST reset `armed_frames` so warmup runs fresh next time!
        assert!(trigger.push_frame(&loud_user, 0.95, false).is_none());
        assert_eq!(trigger.armed_frames(), 0);
        assert_eq!(trigger.consecutive_speech_frames(), 0);

        // Re-arming requires another 21 warmup frames before speech starts accumulating.
        for i in 0..21 {
            let tag_frame = tagged_frame(2000 + i as i16); // RMS = ~0.061 >= 0.045
            assert!(trigger.push_frame(&tag_frame, 0.98, true).is_none());
            assert_eq!(trigger.consecutive_speech_frames(), 0);
        }

        // 5. After fresh warmup, 11 qualifying frames (< 380ms) do not trigger; 12th (>= 380ms) DOES,
        //    preserving warmup pre-roll audio!
        for i in 0..11 {
            let f = tagged_frame(3000 + i as i16);
            assert!(
                trigger.push_frame(&f, 0.88, true).is_none(),
                "must not trigger before 12th frame (frame {i})"
            );
        }
        let pre_roll = trigger
            .push_frame(&tagged_frame(3011), 0.88, true)
            .expect("12th post-warmup qualifying frame (>= 380ms) must trigger barge-in");
        assert_eq!(pre_roll.len(), 8_000);
        assert!(
            pre_roll.contains(&2020) && pre_roll.contains(&3000) && pre_roll.contains(&3011),
            "pre-roll must include frames buffered during AEC warmup + interrupting onset"
        );
    }

    #[tokio::test]
    async fn m27_speaking_barge_in_monitor_enforces_warmup_and_rms_floor_end_to_end() {
        let root = std::env::temp_dir().join(format!("orca-duplex-m27-{}", Uuid::new_v4()));
        let level_path = root.join("level");

        // Case A: Loud speech ONLY during the 650ms (21-frame) AEC warmup + low-RMS residual echo
        // afterward MUST NOT trigger barge-in with default `DuplexConfig`!
        let mut echo_only_frames = vec![speech_frame(10_000.0); 21]; // inside 650ms AEC warmup
        echo_only_frames.extend(vec![speech_frame(900.0); 25]); // post-warmup low-RMS (<0.045) echo
        let stopped_echo = Arc::new(AtomicBool::new(false));
        let tts_cancel_echo = CancellationToken::new();
        let monitor_echo = SpeakingBargeInMonitor::spawn_with_source(
            Box::new(VecFrameSource::new(
                echo_only_frames,
                Duration::from_millis(1),
                Arc::clone(&stopped_echo),
            )),
            VadDetector::rms_fallback(),
            BargeInMonitorConfig {
                duplex_cfg: DuplexConfig::default(),
                speaking_flag: Arc::new(AtomicBool::new(true)),
                is_blocked: Arc::new(|| false),
                level_path: level_path.clone(),
                wav_path: root.join("echo.wav"),
                tts_cancel: tts_cancel_echo.clone(),
                outer_cancel: CancellationToken::new(),
            },
            || panic!("warmup + low-RMS residual echo MUST NOT trigger barge-in"),
        );
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert_eq!(
            monitor_echo.finish().await.unwrap(),
            BargeInOutcome::CompletedNormally
        );
        assert!(!tts_cancel_echo.is_cancelled());
        assert!(stopped_echo.load(Ordering::SeqCst));

        // Case B: 21 silent warmup frames + 14 loud user frames (>= 380ms) + 6 trailing silent frames
        // triggers barge-in cleanly with default hardened thresholds (`0.85`, `0.045`, `650ms`, `380ms`).
        let mut real_barge_in_frames = vec![silent_frame(); 21];
        real_barge_in_frames.extend(vec![speech_frame(11_000.0); 14]);
        real_barge_in_frames.extend(vec![silent_frame(); 6]);
        let stopped_real = Arc::new(AtomicBool::new(false));
        let tts_cancel_real = CancellationToken::new();
        let wav_real = root.join("real_bargein.wav");
        let cfg_real = DuplexConfig {
            speech_end_silence_ms: 160, // 5 frames for deterministic finish
            ..DuplexConfig::default()
        };
        let monitor_real = SpeakingBargeInMonitor::spawn_with_source(
            Box::new(VecFrameSource::new(
                real_barge_in_frames,
                Duration::from_millis(1),
                Arc::clone(&stopped_real),
            )),
            VadDetector::rms_fallback(),
            BargeInMonitorConfig {
                duplex_cfg: cfg_real,
                speaking_flag: Arc::new(AtomicBool::new(true)),
                is_blocked: Arc::new(|| false),
                level_path: level_path.clone(),
                wav_path: wav_real.clone(),
                tts_cancel: tts_cancel_real.clone(),
                outer_cancel: CancellationToken::new(),
            },
            || {},
        );
        tokio::time::timeout(Duration::from_secs(2), tts_cancel_real.cancelled())
            .await
            .expect("sustained post-warmup loud user speech must trigger barge-in");
        let outcome = monitor_real.finish().await.unwrap();
        assert!(matches!(outcome, BargeInOutcome::Interrupted { .. }));
        assert!(stopped_real.load(Ordering::SeqCst));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn m27_is_probable_self_echo_catches_real_ledger_echoes_and_allows_genuine_barge_ins() {
        // All THREE real live-observed ledger echo pairs MUST return `true`.
        let real_echo_pairs = [
            (
                "Hi, Glenn doesn't.",
                "Hyprland doesn't tile floating windows into a single window.",
            ),
            (
                "Could you see?",
                "Could you say that again? I didn't quite catch what you meant.",
            ),
            (
                "I can see her.",
                "I can see your active Brave browser window and terminal.",
            ),
        ];
        for (transcript, spoken_reply) in real_echo_pairs {
            assert!(
                is_probable_self_echo(transcript, spoken_reply),
                "expected self-echo=true for transcript={transcript:?} vs reply={spoken_reply:?}"
            );
        }

        // Genuine user barge-ins & short control/exit commands MUST return `false`.
        let genuine_user_barge_ins = [
            ("Stop", "Hyprland doesn't tile floating windows."),
            (
                "Wait hold on",
                "I can see your active Brave browser window.",
            ),
            ("Hold on", "Hold on, let me check your active Brave window."),
            ("No wait", "No wait, let me explain how Hyprland works."),
            ("Wait stop", "Wait stop and listen to the options."),
            ("Can you stop", "I can help you stop the service."),
            ("Can you mute?", "Sure, I can help you with that"),
            ("Can you pause", "Sure, I can pause your music."),
            ("Open the terminal", "I can open the browser for you"),
            (
                "Set the volume to 80",
                "I set the system volume to 50 percent.",
            ),
            ("Cancel", "Cancel that? No, I can see your terminal."),
            ("Thanks", "Thanks for waiting, I opened Brave."),
            (
                "No I meant set YouTube volume to max",
                "I've set the system volume to maximum.",
            ),
            (
                "Never mind open Firefox instead",
                "I can see your active Brave browser window.",
            ),
            ("", "Hyprland doesn't tile floating windows."),
            (
                "One two three four five six seven eight nine ten eleven twelve thirteen",
                "One two three four five six seven eight nine ten eleven twelve thirteen",
            ),
        ];
        for (transcript, spoken_reply) in genuine_user_barge_ins {
            assert!(
                !is_probable_self_echo(transcript, spoken_reply),
                "MUST NOT flag genuine barge-in transcript={transcript:?} vs reply={spoken_reply:?}"
            );
        }

        // Audit #3 DoS bound: huge reply (>160 words) only inspects the opening 160-word prefix,
        // and huge unbroken URL tokens (>160 chars) skip Levenshtein cleanly without stalling!
        let mut huge_reply = "alpha ".repeat(170);
        huge_reply.push_str("Hyprland doesn't tile floating windows.");
        assert!(
            !is_probable_self_echo("Hi, Glenn doesn't.", &huge_reply),
            "words past the 160-word cap must not be scanned"
        );
        let huge_token_reply = format!("https://example.com/{}", "a".repeat(2000));
        assert!(!is_probable_self_echo(
            &format!("open {}", "a".repeat(200)),
            &huge_token_reply
        ));
    }

    #[test]
    fn m27_barge_in_circuit_breaker_caps_consecutive_chain_at_two_and_resets_on_followup() {
        // 1st barge-in: streak 0 -> 1, still armed (1 < 2).
        assert_eq!(advance_barge_in_circuit_breaker(true, 1, 12, 0), (1, true));
        // 2nd consecutive barge-in: streak 1 -> 2, circuit breaker disarms next barge-in (2 < 2 == false)!
        assert_eq!(advance_barge_in_circuit_breaker(true, 2, 12, 1), (2, false));
        // Priority 2 post-TTS follow-up resets streak back to 0 and re-arms barge-in!
        assert_eq!(advance_barge_in_circuit_breaker(false, 3, 12, 2), (0, true));
        // Reaching `max_continuous_turns` always disarms regardless of `barge_in_streak`.
        assert_eq!(
            advance_barge_in_circuit_breaker(false, 12, 12, 0),
            (0, false)
        );
    }
}
