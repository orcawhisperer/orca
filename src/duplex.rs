//! Full-Duplex Conversation Mode & Live Voice Barge-In engine.
//!
//! Provides:
//! - [`VadDetector`]: Silero VAD v4/v5 ONNX frame scorer with an adaptive RMS energy fallback
//!   so Layer 1 auto-follow-up works out of the box even before `silero_vad.onnx` is downloaded.
//! - [`FollowupEndpointMachine`] (aliased as [`AdaptiveEndpointDetector`]),
//!   [`capture_followup_utterance`], and [`capture_followup_session`]: 16 kHz mono 512-sample
//!   (`32 ms`) capture with `500 ms` pre-roll [`AudioRingBuffer`], live tmpfs audio level updates,
//!   `>= 128 ms` speech onset, adaptive acoustic silence patience (`1050 ms` base stretching up to
//!   `1600 ms` on long/paused speech + `2`-frame VAD hangover), optional live-mic keep-open
//!   [`LiveMicContinuation`] for semantic end-of-turn detection, `8 s` listen timeout, `20 s` max
//!   utterance cap, and `0600` WAV output.
//! - [`BargeInTriggerMachine`] & [`SpeakingBargeInMonitor`]: concurrent speaking-time Silero VAD
//!   monitor (armed ONLY when `SileroVadSession` is loaded and AEC/output policy is satisfied)
//!   supporting a dual headset vs built-in-speaker+AEC3 profile with plosive-dip hangover tolerance
//!   before firing `<2 ms` TTS cancellation and handing the live `CaptureStream` plus `500 ms`
//!   pre-roll PCM directly into utterance completion without clipping the first syllable.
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
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};
use uuid::Uuid;

use crate::audio::{
    write_wav_i16_0600, AudioError, AudioRingBuffer, CaptureStream, CAPTURE_SAMPLE_RATE_HZ,
    VAD_FRAME_SAMPLES,
};
use crate::endpointing::AdaptiveSilenceBudget;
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
/// Rolling pre-roll buffer duration (ms) kept ahead of resumed semantic continuation speech.
pub const CONTINUATION_PRE_ROLL_MS: u64 = 320;
/// Sustained speech onset (ms) required to latch resumed speech on a live continuation stream (`3` frames).
pub const CONTINUATION_SPEECH_ONSET_MS: u64 = 96;
/// Hard wall-clock idle cap (ms) for a background live-mic continuation stream awaiting caller commands.
const CONTINUATION_BACKGROUND_IDLE_CAP_MS: u64 = 20_000;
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
    /// Utterance exceeded the recording budget before trailing silence.
    LimitReached,
    /// Utterance finished with a trailing silence endpoint.
    Complete(Vec<i16>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EndpointPhase {
    WaitingForSpeech,
    Recording,
}

/// Pure, deterministic adaptive VAD endpointing state machine with rolling `500 ms` pre-roll
/// capture, 2-frame (`64 ms`) speech hangover, and adaptive acoustic patience on long or paused
/// utterances.
#[derive(Debug, Clone)]
pub struct FollowupEndpointMachine {
    pre_roll: AudioRingBuffer,
    phase: EndpointPhase,
    vad_threshold: f32,
    listen_timeout_frames: usize,
    speech_onset_frames: usize,
    budget: AdaptiveSilenceBudget,
    max_recording_samples: usize,
    elapsed_wait_frames: usize,
    consecutive_speech_frames: usize,
    recorded_samples: Vec<i16>,
    last_completed_speech_ms: u64,
    last_completed_pauses: usize,
    last_completed_sample_count: usize,
}

/// Alias emphasizing [`FollowupEndpointMachine`]'s adaptive acoustic silence patience.
pub type AdaptiveEndpointDetector = FollowupEndpointMachine;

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
            budget: AdaptiveSilenceBudget::new(speech_end_silence_ms),
            max_recording_samples: pre_roll_capacity.saturating_add(max_utterance_samples),
            elapsed_wait_frames: 0,
            consecutive_speech_frames: 0,
            recorded_samples: Vec::new(),
            last_completed_speech_ms: 0,
            last_completed_pauses: 0,
            last_completed_sample_count: 0,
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
            budget: AdaptiveSilenceBudget::new(speech_end_silence_ms),
            max_recording_samples,
            elapsed_wait_frames: 0,
            consecutive_speech_frames: 0,
            recorded_samples: pre_roll_samples,
            last_completed_speech_ms: 0,
            last_completed_pauses: 0,
            last_completed_sample_count: 0,
        }
    }

    /// Returns `true` once speech onset has been confirmed and the machine is actively recording.
    pub fn is_recording(&self) -> bool {
        self.phase == EndpointPhase::Recording
    }

    /// Returns total active speech duration (ms) observed during the current/last recording.
    pub fn active_speech_ms(&self) -> u64 {
        self.budget
            .active_speech_ms()
            .max(self.last_completed_speech_ms)
    }

    /// Returns internal mid-sentence pauses observed during the current/last recording.
    pub fn internal_pause_count(&self) -> usize {
        self.budget
            .internal_pause_count()
            .max(self.last_completed_pauses)
    }

    /// Returns the dynamic silence threshold currently required before endpointing (ms).
    pub fn required_silence_ms(&self) -> u64 {
        self.budget.required_silence_ms()
    }

    /// Returns remaining sample capacity before the `max_utterance_ms` hard cap is reached.
    pub fn remaining_max_samples(&self) -> usize {
        let used = self
            .recorded_samples
            .len()
            .max(self.last_completed_sample_count);
        self.max_recording_samples.saturating_sub(used)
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
                        for _ in 0..self.consecutive_speech_frames {
                            self.budget.observe_frame(true);
                        }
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
                self.budget.observe_frame(vad_prob >= self.vad_threshold);

                if self.budget.should_endpoint() {
                    self.last_completed_speech_ms = self.budget.active_speech_ms();
                    self.last_completed_pauses = self.budget.internal_pause_count();
                    self.last_completed_sample_count = self.recorded_samples.len();
                    let samples = std::mem::take(&mut self.recorded_samples);
                    EndpointStep::Complete(samples)
                } else if self.recorded_samples.len() >= self.max_recording_samples {
                    self.recorded_samples.clear();
                    EndpointStep::LimitReached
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
/// 1. `armed` has remained continuously `true` past `aec_warmup_ms` (giving PipeWire WebRTC AEC3
///    time to converge after TTS onset while still filling pre-roll),
/// 2. Frames pass BOTH `vad_prob >= vad_threshold` AND `frame_rms(frame) >= min_rms` so
///    low-energy post-AEC speaker echo never triggers false barge-in, and
/// 3. Qualifying speech accumulates to `>= min_speech_ms` while tolerating brief plosive /
///    syllable dips up to `max_dip_frames` (`0` by default; `1` frame = `32 ms` for speaker+AEC3,
///    `2` frames = `64 ms` for headsets).
#[derive(Debug, Clone)]
pub struct BargeInTriggerMachine {
    pre_roll: AudioRingBuffer,
    vad_threshold: f32,
    min_rms: f32,
    aec_warmup_frames: usize,
    armed_frames: usize,
    min_speech_frames: usize,
    consecutive_speech_frames: usize,
    max_dip_frames: usize,
    missed_frames: usize,
}

impl BargeInTriggerMachine {
    /// Creates a trigger machine with VAD + sustained-duration guards only (`min_rms = 0.0`,
    /// `aec_warmup_ms = 0`, `max_dip_frames = 0`). For live speaking-time barge-in with full
    /// anti-echo hardening and plosive-dip hangover, use [`Self::with_echo_guards`] +
    /// [`Self::with_hangover`].
    pub fn new(vad_threshold: f32, min_speech_ms: u64, pre_roll_ms: u64) -> Self {
        Self::with_echo_guards(vad_threshold, 0.0, 0, min_speech_ms, pre_roll_ms)
    }

    /// Creates a hardened speaking-time barge-in trigger machine enforcing VAD probability,
    /// near-end PCM RMS energy floor, and AEC3 convergence warmup duration (`max_dip_frames = 0`
    /// by default; chain [`Self::with_hangover`] for plosive/syllable dip tolerance).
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
            max_dip_frames: 0,
            missed_frames: 0,
        }
    }

    /// Configures brief plosive/consonant dip tolerance (`max_dip_frames` consecutive
    /// non-qualifying 32 ms frames permitted before resetting accumulated speech credit).
    pub fn with_hangover(mut self, max_dip_frames: usize) -> Self {
        self.max_dip_frames = max_dip_frames;
        self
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

    pub fn max_dip_frames(&self) -> usize {
        self.max_dip_frames
    }

    /// Always updates the rolling pre-roll buffer (including during AEC warmup and while
    /// disarmed). When `armed` drops to `false`, resets `armed_frames`,
    /// `consecutive_speech_frames`, and `missed_frames`. Once `armed` has held past
    /// `aec_warmup_frames`, accumulates frames passing BOTH `vad_prob >= vad_threshold` and
    /// `frame_rms(frame) >= min_rms` (resetting credit only once `missed_frames > max_dip_frames`),
    /// returning `Some(pre_roll_pcm)` the moment qualifying speech reaches `min_speech_ms`.
    pub fn push_frame(&mut self, frame: &[i16], vad_prob: f32, armed: bool) -> Option<Vec<i16>> {
        self.pre_roll.push_slice(frame);
        if !armed {
            self.consecutive_speech_frames = 0;
            self.missed_frames = 0;
            self.armed_frames = 0;
            return None;
        }
        self.armed_frames = self.armed_frames.saturating_add(1);
        if self.armed_frames <= self.aec_warmup_frames {
            self.consecutive_speech_frames = 0;
            self.missed_frames = 0;
            return None;
        }
        if vad_prob >= self.vad_threshold && frame_rms(frame) >= self.min_rms {
            self.missed_frames = 0;
            self.consecutive_speech_frames = self.consecutive_speech_frames.saturating_add(1);
            if self.consecutive_speech_frames >= self.min_speech_frames {
                self.consecutive_speech_frames = 0;
                self.missed_frames = 0;
                return Some(self.pre_roll.snapshot());
            }
        } else if self.consecutive_speech_frames > 0 {
            self.missed_frames = self.missed_frames.saturating_add(1);
            if self.missed_frames > self.max_dip_frames {
                self.consecutive_speech_frames = 0;
                self.missed_frames = 0;
            }
        }
        None
    }

    pub fn reset(&mut self) {
        self.pre_roll.clear();
        self.consecutive_speech_frames = 0;
        self.missed_frames = 0;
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

/// Outcome of polling or waiting on an already-open [`LiveMicContinuation`] stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContinuationOutcome {
    /// User resumed speaking (either during ASR or within `extra_wait_ms`) and reached the next
    /// acoustic endpoint. `new_pcm` holds all new samples since the prior endpoint with zero lost
    /// syllables. When `can_continue_more` is `true`, the live mic remains open for another pass.
    Resumed {
        new_pcm: Vec<i16>,
        extra_speech_ms: u64,
        can_continue_more: bool,
    },
    /// User stayed silent through the grace window; the live mic stream has been cleanly stopped.
    NoContinuation,
    /// Outer turn was cancelled, blocked by an overlay, or stalled; the live mic has been stopped.
    Cancelled,
}

enum ContinuationCmd {
    WaitOrFinish {
        extra_wait_ms: u64,
        reply: oneshot::Sender<ContinuationOutcome>,
    },
    Close,
}

/// Handle to an already-open PipeWire capture stream kept alive across ASR for zero-syllable-loss
/// semantic end-of-turn continuation.
///
/// - Dropping or calling [`Self::close`] immediately cancels the background task so the underlying
///   `pw-record` process is cleanly stopped and reaped on every path.
/// - [`Self::has_resumed_speech`] is an `O(1)` atomic check indicating whether the speaker already
///   resumed talking while ASR was running.
pub struct LiveMicContinuation {
    cmd_tx: mpsc::Sender<ContinuationCmd>,
    stop_token: CancellationToken,
    speech_resumed: Arc<AtomicBool>,
    task: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for LiveMicContinuation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiveMicContinuation")
            .field("speech_resumed", &self.has_resumed_speech())
            .field("active", &self.task.is_some())
            .finish()
    }
}

struct ContinuationTaskParams {
    stream: Box<dyn FrameSource>,
    detector: VadDetector,
    level_meter: AudioLevelWriter,
    vad_threshold: f32,
    speech_end_silence_ms: u64,
    prior_speech_ms: u64,
    prior_pauses: usize,
    remaining_max_samples: usize,
    stop_token: CancellationToken,
    is_blocked: BargeInBlockCheck,
    speech_resumed: Arc<AtomicBool>,
}

impl LiveMicContinuation {
    fn spawn(params: ContinuationTaskParams) -> Self {
        let stop_token = params.stop_token.clone();
        let speech_resumed = Arc::clone(&params.speech_resumed);
        let (cmd_tx, cmd_rx) = mpsc::channel(4);
        let task = tokio::spawn(run_live_continuation_task(params, cmd_rx));
        Self {
            cmd_tx,
            stop_token,
            speech_resumed,
            task: Some(task),
        }
    }

    /// Returns `true` if the user has already resumed speaking on the open mic while ASR ran.
    pub fn has_resumed_speech(&self) -> bool {
        self.speech_resumed.load(Ordering::SeqCst)
    }

    /// Polls for already-resumed speech (`extra_wait_ms == 0`) or waits up to `extra_wait_ms`
    /// on the already-open mic stream for the user to finish an incomplete thought.
    pub async fn wait_or_finish(&mut self, extra_wait_ms: u64) -> ContinuationOutcome {
        if self.stop_token.is_cancelled() {
            self.finish_task().await;
            return ContinuationOutcome::Cancelled;
        }
        let (reply_tx, reply_rx) = oneshot::channel();
        if self
            .cmd_tx
            .send(ContinuationCmd::WaitOrFinish {
                extra_wait_ms,
                reply: reply_tx,
            })
            .await
            .is_err()
        {
            self.finish_task().await;
            return if self.stop_token.is_cancelled() {
                ContinuationOutcome::Cancelled
            } else {
                ContinuationOutcome::NoContinuation
            };
        }

        let outcome = match reply_rx.await {
            Ok(out) => out,
            Err(_) => {
                if self.stop_token.is_cancelled() {
                    ContinuationOutcome::Cancelled
                } else {
                    ContinuationOutcome::NoContinuation
                }
            }
        };

        if !matches!(
            outcome,
            ContinuationOutcome::Resumed {
                can_continue_more: true,
                ..
            }
        ) {
            self.finish_task().await;
        }
        outcome
    }

    /// Immediately stops the live microphone stream and awaits deterministic `pw-record` reaping.
    pub async fn close(mut self) {
        let _ = self.cmd_tx.try_send(ContinuationCmd::Close);
        self.stop_token.cancel();
        self.finish_task().await;
    }

    async fn finish_task(&mut self) {
        if let Some(handle) = self.task.take() {
            let _ = handle.await;
        }
    }
}

impl Drop for LiveMicContinuation {
    fn drop(&mut self) {
        self.stop_token.cancel();
    }
}

enum ContState {
    Waiting {
        pre_roll: AudioRingBuffer,
        consecutive_speech: usize,
    },
    Recording {
        recorded: Vec<i16>,
        speech_frames: usize,
        budget: AdaptiveSilenceBudget,
        started_at: tokio::time::Instant,
    },
    ReadyToDeliver {
        completed_pcm: Vec<i16>,
        extra_speech_ms: u64,
        next_pre_roll: AudioRingBuffer,
        next_consecutive_speech: usize,
    },
}

async fn run_live_continuation_task(
    params: ContinuationTaskParams,
    mut cmd_rx: mpsc::Receiver<ContinuationCmd>,
) {
    let ContinuationTaskParams {
        stream,
        mut detector,
        mut level_meter,
        vad_threshold,
        speech_end_silence_ms,
        mut prior_speech_ms,
        prior_pauses,
        mut remaining_max_samples,
        stop_token,
        is_blocked,
        speech_resumed,
    } = params;

    let onset_frames = ms_to_vad_frames(CONTINUATION_SPEECH_ONSET_MS);
    let mut prior_pauses = prior_pauses.saturating_add(1);
    let mut stream_opt: Option<Box<dyn FrameSource>> = Some(stream);
    let mut state = ContState::Waiting {
        pre_roll: AudioRingBuffer::for_duration_ms(
            CONTINUATION_PRE_ROLL_MS,
            CAPTURE_SAMPLE_RATE_HZ,
        ),
        consecutive_speech: 0,
    };
    let mut pending_reply: Option<oneshot::Sender<ContinuationOutcome>> = None;
    let mut wait_deadline: Option<tokio::time::Instant> = None;
    let mut background_idle_deadline =
        tokio::time::Instant::now() + Duration::from_millis(CONTINUATION_BACKGROUND_IDLE_CAP_MS);
    let mut last_frame_at = tokio::time::Instant::now();
    let max_recording_wall = Duration::from_millis(DEFAULT_MAX_UTTERANCE_MS.saturating_add(2_000));
    let stall_timeout = Duration::from_millis(RECORDING_FRAME_STALL_TIMEOUT_MS);

    loop {
        if stop_token.is_cancelled() || is_blocked() {
            if let Some(reply) = pending_reply.take() {
                let _ = reply.send(ContinuationOutcome::Cancelled);
            }
            break;
        }

        let active_deadline = match &state {
            ContState::Recording { started_at, .. } => {
                (*started_at + max_recording_wall).min(last_frame_at + stall_timeout)
            }
            ContState::Waiting { .. } => wait_deadline.unwrap_or(background_idle_deadline),
            ContState::ReadyToDeliver { .. } => background_idle_deadline,
        };

        let next_frame_fut = async {
            match stream_opt.as_mut() {
                Some(s) => s.next_frame(&stop_token).await,
                None => std::future::pending().await,
            }
        };

        tokio::select! {
            biased;
            _ = stop_token.cancelled() => {
                if let Some(reply) = pending_reply.take() {
                    let _ = reply.send(ContinuationOutcome::Cancelled);
                }
                break;
            }
            cmd = cmd_rx.recv() => {
                match cmd {
                    Some(ContinuationCmd::Close) | None => {
                        if let Some(reply) = pending_reply.take() {
                            let _ = reply.send(ContinuationOutcome::Cancelled);
                        }
                        break;
                    }
                    Some(ContinuationCmd::WaitOrFinish { extra_wait_ms, reply }) => {
                        if stop_token.is_cancelled() || is_blocked() {
                            let _ = reply.send(ContinuationOutcome::Cancelled);
                            break;
                        }
                        match &mut state {
                            ContState::ReadyToDeliver {
                                completed_pcm,
                                extra_speech_ms,
                                next_pre_roll,
                                next_consecutive_speech,
                            } => {
                                let pcm = std::mem::take(completed_pcm);
                                let speech_ms = *extra_speech_ms;
                                let next_pre = std::mem::replace(
                                    next_pre_roll,
                                    AudioRingBuffer::new(1),
                                );
                                let next_consec = *next_consecutive_speech;
                                remaining_max_samples =
                                    remaining_max_samples.saturating_sub(pcm.len());
                                prior_speech_ms = prior_speech_ms.saturating_add(speech_ms);
                                prior_pauses = prior_pauses.saturating_add(1);
                                let can_continue_more = stream_opt.is_some()
                                    && remaining_max_samples >= VAD_FRAME_SAMPLES;
                                speech_resumed.store(next_consec >= onset_frames, Ordering::SeqCst);
                                let _ = reply.send(ContinuationOutcome::Resumed {
                                    new_pcm: pcm,
                                    extra_speech_ms: speech_ms,
                                    can_continue_more,
                                });
                                wait_deadline = None;
                                background_idle_deadline = tokio::time::Instant::now()
                                    + Duration::from_millis(CONTINUATION_BACKGROUND_IDLE_CAP_MS);
                                state = ContState::Waiting {
                                    pre_roll: next_pre,
                                    consecutive_speech: next_consec,
                                };
                                if !can_continue_more {
                                    break;
                                }
                            }
                            ContState::Recording { .. } => {
                                pending_reply = Some(reply);
                            }
                            ContState::Waiting { .. } => {
                                if extra_wait_ms == 0
                                    || stream_opt.is_none()
                                    || remaining_max_samples < VAD_FRAME_SAMPLES
                                {
                                    let _ = reply.send(ContinuationOutcome::NoContinuation);
                                    break;
                                }
                                pending_reply = Some(reply);
                                wait_deadline = Some(
                                    tokio::time::Instant::now()
                                        + Duration::from_millis(extra_wait_ms),
                                );
                            }
                        }
                    }
                }
            }
            _ = tokio::time::sleep_until(active_deadline) => {
                match state {
                    ContState::Recording { .. } => {
                        stop_token.cancel();
                        warn!("Live continuation capture stalled or hit max wall cap; aborting cleanly");
                        if let Some(reply) = pending_reply.take() {
                            let _ = reply.send(ContinuationOutcome::Cancelled);
                        }
                    }
                    ContState::Waiting { .. } => {
                        if let Some(reply) = pending_reply.take() {
                            let _ = reply.send(ContinuationOutcome::NoContinuation);
                        }
                    }
                    ContState::ReadyToDeliver { .. } => {
                        stop_token.cancel();
                        if let Some(reply) = pending_reply.take() {
                            let _ = reply.send(ContinuationOutcome::Cancelled);
                        }
                    }
                }
                break;
            }
            frame_res = next_frame_fut => {
                match frame_res {
                    Ok(Some(frame)) => {
                        last_frame_at = tokio::time::Instant::now();
                        level_meter.push_samples(&frame);
                        let vad_prob = detector.score_frame(frame.clone()).await;
                        if stop_token.is_cancelled() || is_blocked() {
                            if let Some(reply) = pending_reply.take() {
                                let _ = reply.send(ContinuationOutcome::Cancelled);
                            }
                            break;
                        }
                        let is_speech = vad_prob >= vad_threshold;
                        match &mut state {
                            ContState::Waiting {
                                pre_roll,
                                consecutive_speech,
                            } => {
                                pre_roll.push_slice(&frame);
                                if is_speech {
                                    *consecutive_speech = consecutive_speech.saturating_add(1);
                                    if *consecutive_speech >= onset_frames {
                                        let recorded = pre_roll.snapshot();
                                        if recorded.len() >= remaining_max_samples {
                                            stop_token.cancel();
                                            break;
                                        }
                                        let mut budget =
                                            AdaptiveSilenceBudget::new(speech_end_silence_ms)
                                                .with_prior_context(prior_speech_ms, prior_pauses);
                                        for _ in 0..*consecutive_speech {
                                            budget.observe_frame(true);
                                        }
                                        let speech_frames = *consecutive_speech;
                                        speech_resumed.store(true, Ordering::SeqCst);
                                        wait_deadline = None;
                                        state = ContState::Recording {
                                            recorded,
                                            speech_frames,
                                            budget,
                                            started_at: tokio::time::Instant::now(),
                                        };
                                    }
                                } else {
                                    *consecutive_speech = 0;
                                }
                            }
                            ContState::Recording {
                                recorded,
                                speech_frames,
                                budget,
                                ..
                            } => {
                                recorded.extend_from_slice(&frame);
                                budget.observe_frame(is_speech);
                                if is_speech {
                                    *speech_frames = speech_frames.saturating_add(1);
                                }
                                if recorded.len() >= remaining_max_samples && !budget.should_endpoint() {
                                    stop_token.cancel();
                                    break;
                                }
                                if budget.should_endpoint() {
                                    let completed_pcm = std::mem::take(recorded);
                                    let extra_speech_ms =
                                        (*speech_frames as u64) * VAD_FRAME_MS;
                                    if let Some(reply) = pending_reply.take() {
                                        remaining_max_samples = remaining_max_samples
                                            .saturating_sub(completed_pcm.len());
                                        prior_speech_ms =
                                            prior_speech_ms.saturating_add(extra_speech_ms);
                                        prior_pauses = prior_pauses.saturating_add(1);
                                        let can_continue_more = stream_opt.is_some()
                                            && remaining_max_samples >= VAD_FRAME_SAMPLES;
                                        speech_resumed.store(false, Ordering::SeqCst);
                                        let _ = reply.send(ContinuationOutcome::Resumed {
                                            new_pcm: completed_pcm,
                                            extra_speech_ms,
                                            can_continue_more,
                                        });
                                        wait_deadline = None;
                                        background_idle_deadline = tokio::time::Instant::now()
                                            + Duration::from_millis(
                                                CONTINUATION_BACKGROUND_IDLE_CAP_MS,
                                            );
                                        state = ContState::Waiting {
                                            pre_roll: AudioRingBuffer::for_duration_ms(
                                                CONTINUATION_PRE_ROLL_MS,
                                                CAPTURE_SAMPLE_RATE_HZ,
                                            ),
                                            consecutive_speech: 0,
                                        };
                                        if !can_continue_more {
                                            break;
                                        }
                                    } else {
                                        state = ContState::ReadyToDeliver {
                                            completed_pcm,
                                            extra_speech_ms,
                                            next_pre_roll: AudioRingBuffer::for_duration_ms(
                                                CONTINUATION_PRE_ROLL_MS,
                                                CAPTURE_SAMPLE_RATE_HZ,
                                            ),
                                            next_consecutive_speech: 0,
                                        };
                                    }
                                }
                            }
                            ContState::ReadyToDeliver {
                                completed_pcm,
                                extra_speech_ms,
                                next_pre_roll,
                                next_consecutive_speech,
                            } => {
                                next_pre_roll.push_slice(&frame);
                                if is_speech {
                                    *next_consecutive_speech =
                                        next_consecutive_speech.saturating_add(1);
                                    if *next_consecutive_speech >= onset_frames {
                                        let mut merged = std::mem::take(completed_pcm);
                                        merged.extend_from_slice(&next_pre_roll.snapshot());
                                        if merged.len() >= remaining_max_samples {
                                            stop_token.cancel();
                                            break;
                                        }
                                        let prev_frames =
                                            (*extra_speech_ms / VAD_FRAME_MS) as usize;
                                        let mut budget =
                                            AdaptiveSilenceBudget::new(speech_end_silence_ms)
                                                .with_prior_context(
                                                    prior_speech_ms
                                                        .saturating_add(*extra_speech_ms),
                                                    prior_pauses.saturating_add(1),
                                                );
                                        for _ in 0..*next_consecutive_speech {
                                            budget.observe_frame(true);
                                        }
                                        let speech_frames =
                                            prev_frames.saturating_add(*next_consecutive_speech);
                                        state = ContState::Recording {
                                            recorded: merged,
                                            speech_frames,
                                            budget,
                                            started_at: tokio::time::Instant::now(),
                                        };
                                    }
                                } else {
                                    *next_consecutive_speech = 0;
                                }
                            }
                        }
                    }
                    Ok(None) | Err(_) => {
                        if let Some(s) = stream_opt.take() {
                            s.stop().await;
                        }
                        if stop_token.is_cancelled() || is_blocked() {
                            if let Some(reply) = pending_reply.take() {
                                let _ = reply.send(ContinuationOutcome::Cancelled);
                            }
                            break;
                        }
                        match &state {
                            // A closed stream is never evidence of trailing silence.
                            // Persist the fault for ASR even when nobody is waiting yet.
                            ContState::Recording { .. }
                            | ContState::Waiting { consecutive_speech: 1.., .. }
                            | ContState::ReadyToDeliver { next_consecutive_speech: 1.., .. } => {
                                stop_token.cancel();
                                break;
                            }
                            ContState::ReadyToDeliver { .. } => {
                                // Keep completed continuation deliverable until caller polls/closes.
                            }
                            _ => {
                                if let Some(reply) = pending_reply.take() {
                                    let _ = reply.send(ContinuationOutcome::NoContinuation);
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    speech_resumed.store(false, Ordering::SeqCst);
    level_meter.reset();
    if let Some(s) = stream_opt.take() {
        s.stop().await;
    }
}

/// Captured utterance payload alongside optional live-mic continuation handle.
#[derive(Debug)]
pub struct SpeechCapture {
    pub wav_path: PathBuf,
    pub duration_ms: i64,
    pub speech_duration_ms: u64,
    pub pcm: Vec<i16>,
    pub continuation: Option<LiveMicContinuation>,
}

/// Outcome of [`capture_followup_session`] preserving the live mic for semantic continuation.
#[derive(Debug)]
pub enum FollowupSessionCapture {
    Speech(SpeechCapture),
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

/// Captures a hands-free follow-up utterance and, when `duplex_cfg.semantic_endpointing_enabled`
/// is `true`, keeps the live PipeWire capture stream open inside [`LiveMicContinuation`] while
/// ASR runs so mid-sentence pauses never clip resumed speech.
pub async fn capture_followup_session(
    audio_cfg: &AudioConfig,
    duplex_cfg: &DuplexConfig,
    vad_session: Option<Arc<Mutex<SileroVadSession>>>,
    level_path: PathBuf,
    wav_path: PathBuf,
    cancel: CancellationToken,
) -> Result<FollowupSessionCapture, AudioError> {
    if cancel.is_cancelled() {
        return Ok(FollowupSessionCapture::Cancelled);
    }
    let stream = CaptureStream::spawn(
        CAPTURE_SAMPLE_RATE_HZ,
        audio_cfg.capture_target.as_deref(),
        VAD_FRAME_SAMPLES,
    )?;
    let detector = VadDetector::new(vad_session);
    capture_followup_session_from_source(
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
    stream: Box<dyn FrameSource>,
    detector: VadDetector,
    duplex_cfg: &DuplexConfig,
    level_path: PathBuf,
    wav_path: PathBuf,
    cancel: CancellationToken,
) -> Result<FollowupCapture, AudioError> {
    match capture_followup_session_inner(
        stream, detector, duplex_cfg, level_path, wav_path, cancel, false,
    )
    .await?
    {
        FollowupSessionCapture::Speech(cap) => {
            if let Some(cont) = cap.continuation {
                cont.close().await;
            }
            Ok(FollowupCapture::Speech {
                wav_path: cap.wav_path,
                duration_ms: cap.duration_ms,
            })
        }
        FollowupSessionCapture::TimedOut => Ok(FollowupCapture::TimedOut),
        FollowupSessionCapture::Cancelled => Ok(FollowupCapture::Cancelled),
    }
}

/// Internal/testable driver for [`capture_followup_session`] accepting any [`FrameSource`].
pub async fn capture_followup_session_from_source(
    stream: Box<dyn FrameSource>,
    detector: VadDetector,
    duplex_cfg: &DuplexConfig,
    level_path: PathBuf,
    wav_path: PathBuf,
    cancel: CancellationToken,
) -> Result<FollowupSessionCapture, AudioError> {
    capture_followup_session_inner(
        stream,
        detector,
        duplex_cfg,
        level_path,
        wav_path,
        cancel,
        duplex_cfg.semantic_endpointing_enabled,
    )
    .await
}

async fn capture_followup_session_inner(
    mut stream: Box<dyn FrameSource>,
    mut detector: VadDetector,
    duplex_cfg: &DuplexConfig,
    level_path: PathBuf,
    wav_path: PathBuf,
    cancel: CancellationToken,
    keep_open_for_continuation: bool,
) -> Result<FollowupSessionCapture, AudioError> {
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
            break Ok(FollowupSessionCapture::Cancelled);
        }

        let frame_res = if !machine.is_recording() {
            let remaining = wall_listen_deadline.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                break Ok(FollowupSessionCapture::TimedOut);
            }
            match tokio::time::timeout(remaining, stream.next_frame(&cancel)).await {
                Ok(res) => res,
                Err(_) => break Ok(FollowupSessionCapture::TimedOut),
            }
        } else {
            let rec_start = *recording_started_at.get_or_insert_with(Instant::now);
            let remaining = max_recording_wall.saturating_sub(rec_start.elapsed());
            if remaining.is_zero() {
                break Ok(FollowupSessionCapture::Cancelled);
            }
            match tokio::time::timeout(remaining.min(stall_timeout), stream.next_frame(&cancel))
                .await
            {
                Ok(res) => res,
                Err(_) => {
                    warn!("Follow-up PipeWire capture stalled during recording; aborting cleanly");
                    break Ok(FollowupSessionCapture::Cancelled);
                }
            }
        };

        let frame = match frame_res {
            Ok(Some(f)) => f,
            Ok(None) => {
                if cancel.is_cancelled() {
                    break Ok(FollowupSessionCapture::Cancelled);
                }
                break Ok(FollowupSessionCapture::TimedOut);
            }
            Err(err) => break Err(err),
        };

        level_meter.push_samples(&frame);
        let vad_prob = detector.score_frame(frame.clone()).await;

        // Re-check cancellation immediately after ONNX scoring so a cancelled turn never writes a WAV
        // or returns `TimedOut`.
        if cancel.is_cancelled() {
            break Ok(FollowupSessionCapture::Cancelled);
        }

        match machine.push_frame(&frame, vad_prob) {
            EndpointStep::Continue => {
                if machine.is_recording() && recording_started_at.is_none() {
                    recording_started_at = Some(Instant::now());
                }
            }
            EndpointStep::TimedOut => break Ok(FollowupSessionCapture::TimedOut),
            EndpointStep::LimitReached => break Ok(FollowupSessionCapture::Cancelled),
            EndpointStep::Complete(samples) => {
                if cancel.is_cancelled() {
                    break Ok(FollowupSessionCapture::Cancelled);
                }
                match write_wav_i16_0600(&wav_path, &samples, CAPTURE_SAMPLE_RATE_HZ) {
                    Ok(duration_ms) => {
                        let speech_duration_ms = machine.active_speech_ms();
                        let remaining_max_samples = machine.remaining_max_samples();
                        debug!(
                            wav = %wav_path.display(),
                            duration_ms,
                            speech_duration_ms,
                            samples = samples.len(),
                            silero = detector.has_silero(),
                            keep_open = keep_open_for_continuation,
                            "Captured hands-free follow-up utterance"
                        );
                        if keep_open_for_continuation
                            && remaining_max_samples >= VAD_FRAME_SAMPLES
                            && !cancel.is_cancelled()
                        {
                            let continuation = LiveMicContinuation::spawn(ContinuationTaskParams {
                                stream,
                                detector,
                                level_meter,
                                vad_threshold: duplex_cfg.vad_threshold,
                                speech_end_silence_ms: duplex_cfg.speech_end_silence_ms,
                                prior_speech_ms: speech_duration_ms,
                                prior_pauses: machine.internal_pause_count(),
                                remaining_max_samples,
                                stop_token: cancel.child_token(),
                                is_blocked: Arc::new(|| false),
                                speech_resumed: Arc::new(AtomicBool::new(false)),
                            });
                            return Ok(FollowupSessionCapture::Speech(SpeechCapture {
                                wav_path,
                                duration_ms,
                                speech_duration_ms,
                                pcm: samples,
                                continuation: Some(continuation),
                            }));
                        }
                        break Ok(FollowupSessionCapture::Speech(SpeechCapture {
                            wav_path,
                            duration_ms,
                            speech_duration_ms,
                            pcm: samples,
                            continuation: None,
                        }));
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

/// Rich outcome returned by [`SpeakingBargeInMonitor::finish_session`], optionally keeping the
/// live capture stream open inside [`LiveMicContinuation`] for semantic end-of-turn detection.
#[derive(Debug)]
pub enum BargeInSessionOutcome {
    Interrupted(SpeechCapture),
    CompletedNormally,
    Cancelled,
}

/// Concurrent speaking-time Silero VAD barge-in monitor.
///
/// Runs alongside Kokoro TTS playback ONLY when `SileroVadSession` is loaded and AEC/output policy
/// is satisfied. On sustained speech matching the active headset or speaker+AEC3 profile,
/// immediately cancels `tts_cancel` (`<2 ms` PipeWire stop) and seamlessly continues capturing on
/// the SAME `CaptureStream` (seeded with the `500 ms` pre-roll ring buffer) until adaptive
/// trailing silence!
pub struct SpeakingBargeInMonitor {
    monitor_stop: CancellationToken,
    task: Option<JoinHandle<Result<BargeInSessionOutcome, AudioError>>>,
}

/// Optional predicate blocking speaking-time barge-in (e.g. while an A2UI `ApprovalOverlay` is visible).
pub type BargeInBlockCheck = Arc<dyn Fn() -> bool + Send + Sync>;

/// Configuration and synchronization handles for [`SpeakingBargeInMonitor`].
pub struct BargeInMonitorConfig {
    pub duplex_cfg: DuplexConfig,
    /// `true` when output is currently routed to built-in laptop speakers (selects hardened
    /// speaker+AEC3 thresholds); `false` on headphones/Bluetooth/USB (selects crisp headset profile).
    pub builtin_speaker_active: bool,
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
    /// already-triggered barge-in utterance capture), closing any live continuation stream so the
    /// underlying `pw-record` child is deterministically reaped before returning.
    pub async fn finish(self) -> Result<BargeInOutcome, AudioError> {
        match self.finish_session().await? {
            BargeInSessionOutcome::Interrupted(cap) => {
                if let Some(cont) = cap.continuation {
                    cont.close().await;
                }
                Ok(BargeInOutcome::Interrupted {
                    wav_path: cap.wav_path,
                    duration_ms: cap.duration_ms,
                })
            }
            BargeInSessionOutcome::CompletedNormally => Ok(BargeInOutcome::CompletedNormally),
            BargeInSessionOutcome::Cancelled => Ok(BargeInOutcome::Cancelled),
        }
    }

    /// Variant of [`Self::finish`] returning [`BargeInSessionOutcome`] with an open
    /// [`LiveMicContinuation`] when semantic endpointing is enabled so the daemon can evaluate
    /// turn completeness without closing the live microphone between soft endpoint and ASR.
    pub async fn finish_session(mut self) -> Result<BargeInSessionOutcome, AudioError> {
        self.monitor_stop.cancel();
        let Some(handle) = self.task.take() else {
            return Ok(BargeInSessionOutcome::CompletedNormally);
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
) -> Result<BargeInSessionOutcome, AudioError>
where
    F: FnOnce() + Send + 'static,
{
    let BargeInMonitorConfig {
        duplex_cfg,
        builtin_speaker_active,
        speaking_flag,
        is_blocked,
        level_path,
        wav_path,
        tts_cancel,
        outer_cancel,
    } = cfg;
    detector.reset();
    let profile = duplex_cfg.effective_barge_in_profile(builtin_speaker_active);
    let mut trigger = BargeInTriggerMachine::with_echo_guards(
        profile.vad_threshold,
        profile.min_rms,
        profile.aec_warmup_ms,
        profile.min_speech_ms,
        duplex_cfg.barge_in_pre_roll_ms,
    )
    .with_hangover(profile.hangover_frames);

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
        let blocked_at_start = is_blocked();
        let frame = match stream.next_frame(&pre_trigger_cancel).await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(err) => {
                phase1_err = Some(err);
                break;
            }
        };

        // Disarmed frames normally populate the pre-roll so we don't clip
        // speech onset. Audio from an approval or unsafe route must never
        // enter a subsequent utterance, even if a frame straddles dismissal.
        if blocked_at_start || is_blocked() {
            if trigger.armed_frames() > 0 {
                detector.reset();
            }
            trigger.reset();
            continue;
        }
        let armed = speaking_flag.load(Ordering::SeqCst);
        let vad_prob = if armed {
            detector.score_frame(frame.clone()).await
        } else {
            0.0
        };

        if is_blocked() {
            detector.reset();
            trigger.reset();
            continue;
        }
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
            return Ok(BargeInSessionOutcome::Cancelled);
        }
        return Ok(BargeInSessionOutcome::CompletedNormally);
    };

    // Phase 2: Barge-in triggered! Ignore `monitor_stop` (which fires as TTS unwinds) and finish
    // capturing the interrupting utterance directly on the SAME live `CaptureStream` until
    // adaptive trailing silence, `outer_cancel`, or bounded wall-clock stall timeout.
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
            break Ok(BargeInSessionOutcome::Cancelled);
        }
        let remaining = max_phase2_wall.saturating_sub(phase2_started.elapsed());
        if remaining.is_zero() {
            break Ok(BargeInSessionOutcome::Cancelled);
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
                break Ok(BargeInSessionOutcome::Cancelled);
            }
        };

        let frame = match frame_res {
            Ok(Some(f)) => f,
            Ok(None) => break Ok(BargeInSessionOutcome::Cancelled),
            Err(err) => break Err(err),
        };

        level_meter.push_samples(&frame);
        let vad_prob = detector.score_frame(frame.clone()).await;

        // Re-check cancellation & overlay block immediately after ONNX inference.
        if outer_cancel.is_cancelled() || is_blocked() {
            break Ok(BargeInSessionOutcome::Cancelled);
        }

        let step = endpoint.push_frame(&frame, vad_prob);
        if matches!(step, EndpointStep::LimitReached) {
            break Ok(BargeInSessionOutcome::Cancelled);
        }
        if let EndpointStep::Complete(samples) = step {
            if outer_cancel.is_cancelled() || is_blocked() {
                break Ok(BargeInSessionOutcome::Cancelled);
            }
            match write_wav_i16_0600(&wav_path, &samples, CAPTURE_SAMPLE_RATE_HZ) {
                Ok(duration_ms) => {
                    let speech_duration_ms = endpoint.active_speech_ms();
                    let remaining_max_samples = endpoint.remaining_max_samples();
                    debug!(
                        wav = %wav_path.display(),
                        duration_ms,
                        speech_duration_ms,
                        samples = samples.len(),
                        builtin_speaker_active,
                        "Captured live voice barge-in utterance"
                    );
                    if duplex_cfg.semantic_endpointing_enabled
                        && remaining_max_samples >= VAD_FRAME_SAMPLES
                        && !outer_cancel.is_cancelled()
                        && !is_blocked()
                    {
                        let continuation = LiveMicContinuation::spawn(ContinuationTaskParams {
                            stream,
                            detector,
                            level_meter,
                            vad_threshold: duplex_cfg.vad_threshold,
                            speech_end_silence_ms: duplex_cfg.speech_end_silence_ms,
                            prior_speech_ms: speech_duration_ms,
                            prior_pauses: endpoint.internal_pause_count(),
                            remaining_max_samples,
                            stop_token: outer_cancel.child_token(),
                            is_blocked,
                            speech_resumed: Arc::new(AtomicBool::new(false)),
                        });
                        return Ok(BargeInSessionOutcome::Interrupted(SpeechCapture {
                            wav_path,
                            duration_ms,
                            speech_duration_ms,
                            pcm: samples,
                            continuation: Some(continuation),
                        }));
                    }
                    break Ok(BargeInSessionOutcome::Interrupted(SpeechCapture {
                        wav_path,
                        duration_ms,
                        speech_duration_ms,
                        pcm: samples,
                        continuation: None,
                    }));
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

/// Explicit requests for collaboration merit a brief reply window even when
/// the assistant ends its first suggestion with a statement. A quoted command,
/// a routine adjustment or a generic offer of further help does not.
pub fn invites_dialogue(request: &str, reply: &str) -> bool {
    let utterance = normalize_exit_phrase(request);
    if utterance.is_empty() || reply.trim().is_empty() || is_conversation_exit_phrase(request) {
        return false;
    }
    let answer = normalize_exit_phrase(reply);
    let generic = [
        "anything else",
        "can i help with anything else",
        "is there anything else",
        "what else can i help you with",
    ]
    .iter()
    .any(|suffix| answer.ends_with(suffix));
    if crate::discourse::reply_ends_with_question(reply) && !generic {
        return true;
    }
    let mut start = utterance.as_str();
    for prefix in ["please ", "can you ", "could you ", "would you ", "please "] {
        start = start.strip_prefix(prefix).unwrap_or(start);
    }
    [
        "help me plan",
        "help me choose",
        "help me decide",
        "help me figure out",
        "help me work through",
        "help me design",
        "help me troubleshoot",
        "help me debug",
        "talk me through",
        "walk me through",
        "let's plan",
        "let's discuss",
        "let's talk",
        "let's figure out",
        "let's work through",
        "let's brainstorm",
        "brainstorm",
        "i need help with",
        "i'm trying to decide",
        "what do you think about",
    ]
    .iter()
    .any(|prefix| {
        start
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with(' '))
    })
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
            | "turn off duplex mode"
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
            | "turn off duplex mode"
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
    fn speech_at_the_capture_limit_is_never_returned_as_complete() {
        let mut machine =
            FollowupEndpointMachine::start_already_speaking(tagged_frame(7), 0.5, 300, 64);
        assert_eq!(
            machine.push_frame(&tagged_frame(5), 0.9),
            EndpointStep::Continue
        );
        assert_eq!(
            machine.push_frame(&tagged_frame(5), 0.9),
            EndpointStep::LimitReached
        );
    }

    #[tokio::test]
    async fn continued_speech_needs_a_real_endpoint_even_if_asr_finishes_late() {
        let root = std::env::temp_dir().join(format!("orca-cont-{}", Uuid::new_v4()));
        for count in [6, 60] {
            let stopped = Arc::new(AtomicBool::new(false));
            let mut cont = LiveMicContinuation::spawn(ContinuationTaskParams {
                stream: Box::new(VecFrameSource::new(
                    vec![speech_frame(12_000.0); count],
                    Duration::ZERO,
                    Arc::clone(&stopped),
                )),
                detector: VadDetector::rms_fallback(),
                level_meter: AudioLevelWriter::new(root.join("level")),
                vad_threshold: 0.5,
                speech_end_silence_ms: 320,
                prior_speech_ms: 400,
                prior_pauses: 0,
                remaining_max_samples: VAD_FRAME_SAMPLES * 20,
                stop_token: CancellationToken::new(),
                is_blocked: Arc::new(|| false),
                speech_resumed: Arc::new(AtomicBool::new(false)),
            });
            tokio::time::timeout(Duration::from_secs(2), cont.finish_task())
                .await
                .unwrap();
            assert!(stopped.load(Ordering::SeqCst));
            assert!(matches!(
                cont.wait_or_finish(0).await,
                ContinuationOutcome::Cancelled
            ));
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn duplex_config_defaults_match_spec() {
        let cfg = DuplexConfig::default();
        assert!(!cfg.auto_followup_on_question);
        assert!(!cfg.conversation_mode_default);
        assert_eq!(cfg.followup_listen_timeout_ms, 8_000);
        assert_eq!(cfg.speech_end_silence_ms, 1_050);
        assert!(cfg.semantic_endpointing_enabled);
        assert_eq!(cfg.semantic_extra_wait_ms, 2_200);
        assert_eq!(cfg.semantic_max_extensions, 2);
        assert_eq!(cfg.post_tts_decay_ms, 350);
        assert!(cfg.barge_in_enabled);
        assert!(cfg.barge_in_require_aec);
        assert!(!cfg.barge_in_headset_only);
        assert_eq!(cfg.barge_in_min_speech_ms, 288);
        assert_eq!(cfg.barge_in_pre_roll_ms, 500);
        assert!((cfg.barge_in_vad_threshold - 0.85).abs() < 1e-6);
        assert!((cfg.effective_barge_in_vad_threshold() - 0.85).abs() < 1e-6);
        assert!((cfg.barge_in_min_rms - 0.045).abs() < 1e-6);
        assert!((cfg.effective_barge_in_min_rms() - 0.045).abs() < 1e-6);
        assert_eq!(cfg.barge_in_aec_warmup_ms, 450);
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

        // 2-frame (64ms) VAD hangover + 24 silence frames (750ms) = 26 silent frames -> Complete!
        let mut completed = None;
        for idx in 0..26 {
            match m.push_frame(&tagged_frame(100 + idx as i16), 0.05) {
                EndpointStep::Continue => assert!(idx < 25, "should complete on 26th silent frame"),
                EndpointStep::Complete(samples) => {
                    assert_eq!(idx, 25);
                    completed = Some(samples);
                }
                EndpointStep::LimitReached | EndpointStep::TimedOut => {
                    panic!("unexpected timeout while recording")
                }
            }
        }
        let samples = completed.expect("must emit Complete");
        // Verify leading pre-roll was preserved ahead of onset tag 20!
        assert!(
            samples.contains(&11) && samples.contains(&20) && samples.contains(&28),
            "captured PCM must retain pre-roll + speech onset + body"
        );
        // Must equal exact 500ms pre-roll (8000) + 5 body frames + 26 trailing silence frames (2 hangover + 24).
        assert_eq!(samples.len(), 8_000 + (5 + 26) * VAD_FRAME_SAMPLES);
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
        for _ in 0..8 {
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
        for _ in 0..8 {
            frames.push(silent_frame()); // trailing silence (2 hangover + 5 base) to endpoint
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
                builtin_speaker_active: true,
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
                builtin_speaker_active: true,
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
    async fn approval_frames_never_enter_the_next_barge_in_pre_roll() {
        struct ReviewSource {
            blocked: Arc<AtomicBool>,
            index: usize,
        }
        #[async_trait]
        impl FrameSource for ReviewSource {
            async fn next_frame(
                &mut self,
                _: &CancellationToken,
            ) -> Result<Option<Vec<i16>>, AudioError> {
                self.index += 1;
                self.blocked.store(self.index < 4, Ordering::SeqCst);
                Ok(match self.index {
                    // Frame 4 began while blocked and ended after dismissal.
                    1..=4 => Some(tagged_frame(22_222)),
                    5 => Some(tagged_frame(2)),
                    6..=11 => Some(tagged_frame(12_000)),
                    12..=27 => Some(silent_frame()),
                    _ => None,
                })
            }
            async fn stop(self: Box<Self>) {}
        }
        let blocked = Arc::new(AtomicBool::new(true));
        let root = std::env::temp_dir().join(format!("orca-review-boundary-{}", Uuid::new_v4()));
        let result = run_speaking_barge_in_loop(
            Box::new(ReviewSource {
                blocked: blocked.clone(),
                index: 0,
            }),
            VadDetector::rms_fallback(),
            BargeInMonitorConfig {
                duplex_cfg: DuplexConfig {
                    barge_in_aec_warmup_ms: 0,
                    barge_in_min_speech_ms: 128,
                    speech_end_silence_ms: 160,
                    semantic_endpointing_enabled: false,
                    ..Default::default()
                },
                builtin_speaker_active: true,
                speaking_flag: Arc::new(AtomicBool::new(true)),
                is_blocked: Arc::new(move || blocked.load(Ordering::SeqCst)),
                level_path: root.join("level"),
                wav_path: root.join("reply.wav"),
                tts_cancel: CancellationToken::new(),
                outer_cancel: CancellationToken::new(),
            },
            CancellationToken::new(),
            || {},
        )
        .await
        .unwrap();
        let BargeInSessionOutcome::Interrupted(capture) = result else {
            panic!("expected speech after dismissal");
        };
        assert!(!capture.pcm.contains(&22_222));
        assert_eq!(capture.pcm[0], 2);
        assert_eq!(
            capture.pcm.iter().filter(|&&v| v == 12_000).count(),
            6 * VAD_FRAME_SAMPLES
        );
        let _ = std::fs::remove_dir_all(root);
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
                builtin_speaker_active: true,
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
        frames.extend(vec![silent_frame(); 8]);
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
        frames2.extend(vec![silent_frame(); 7]); // 2 hangover + 5 silence frames would trigger Complete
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

        // Case A: Loud speech ONLY during the 450ms (15-frame) speaker AEC warmup + low-RMS residual echo
        // afterward MUST NOT trigger barge-in with default `DuplexConfig` on built-in speakers!
        let mut echo_only_frames = vec![speech_frame(10_000.0); 15]; // inside 450ms AEC warmup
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
                builtin_speaker_active: true,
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

        // Case B: 15 silent warmup frames + 11 loud user frames (>= 288ms) + 8 trailing silent frames
        // triggers barge-in cleanly with default hardened speaker+AEC3 thresholds (`0.85`, `0.045`, `450ms`, `288ms`).
        let mut real_barge_in_frames = vec![silent_frame(); 15];
        real_barge_in_frames.extend(vec![speech_frame(11_000.0); 11]);
        real_barge_in_frames.extend(vec![silent_frame(); 8]);
        let stopped_real = Arc::new(AtomicBool::new(false));
        let tts_cancel_real = CancellationToken::new();
        let wav_real = root.join("real_bargein.wav");
        let cfg_real = DuplexConfig {
            speech_end_silence_ms: 160, // 5 frames (+2 hangover) for deterministic finish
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
                builtin_speaker_active: true,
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

    #[test]
    fn barge_in_trigger_hangover_tolerates_plosive_dips_and_resets_on_sustained_silence() {
        let loud = speech_frame(7_000.0);
        let quiet_echo = speech_frame(700.0); // RMS < 0.045

        // 1. Speaker + AEC3 profile: 1-frame (32ms) plosive dip tolerance, 288ms (9 frames), 0.045 RMS.
        let mut speaker =
            BargeInTriggerMachine::with_echo_guards(0.85, 0.045, 0, 288, 500).with_hangover(1);
        assert_eq!(speaker.min_speech_frames(), 9);
        assert_eq!(speaker.max_dip_frames(), 1);

        // 4 speech frames + 1 consonant dip frame (32ms) + 5 speech frames -> TRIGGERS cleanly!
        for _ in 0..4 {
            assert!(speaker.push_frame(&loud, 0.92, true).is_none());
        }
        assert!(speaker.push_frame(&silent_frame(), 0.05, true).is_none());
        assert_eq!(
            speaker.consecutive_speech_frames(),
            4,
            "1-frame plosive dip must preserve speech credit"
        );
        for _ in 0..4 {
            assert!(speaker.push_frame(&loud, 0.92, true).is_none());
        }
        assert!(
            speaker.push_frame(&loud, 0.92, true).is_some(),
            "9th qualifying speech frame after 1-frame dip must trigger speaker barge-in"
        );

        // Sustained 2-frame silence (> 1 dip frame) resets speech credit cleanly!
        for _ in 0..4 {
            assert!(speaker.push_frame(&loud, 0.92, true).is_none());
        }
        assert!(speaker.push_frame(&silent_frame(), 0.05, true).is_none());
        assert!(speaker.push_frame(&silent_frame(), 0.05, true).is_none());
        assert_eq!(
            speaker.consecutive_speech_frames(),
            0,
            "2 consecutive non-qualifying frames must reset speaker+AEC credit"
        );

        // Continuous low-RMS echo NEVER triggers despite hangover.
        for _ in 0..25 {
            assert!(speaker.push_frame(&quiet_echo, 0.95, true).is_none());
        }
        assert_eq!(speaker.consecutive_speech_frames(), 0);

        // 2. Headset profile: 2-frame (64ms) plosive dip tolerance, 224ms (7 frames), 0.015 RMS.
        let mut headset =
            BargeInTriggerMachine::with_echo_guards(0.72, 0.015, 0, 224, 500).with_hangover(2);
        assert_eq!(headset.min_speech_frames(), 7);
        assert_eq!(headset.max_dip_frames(), 2);

        for _ in 0..3 {
            assert!(headset.push_frame(&loud, 0.80, true).is_none());
        }
        // 2-frame syllable gap (64ms) preserves credit!
        assert!(headset.push_frame(&silent_frame(), 0.05, true).is_none());
        assert!(headset.push_frame(&silent_frame(), 0.05, true).is_none());
        assert_eq!(headset.consecutive_speech_frames(), 3);
        for _ in 0..3 {
            assert!(headset.push_frame(&loud, 0.80, true).is_none());
        }
        assert!(
            headset.push_frame(&loud, 0.80, true).is_some(),
            "7th qualifying frame after 2-frame dip must trigger headset barge-in"
        );

        // 3 consecutive silent frames (> 2 dip frames) resets headset credit cleanly!
        for _ in 0..3 {
            assert!(headset.push_frame(&loud, 0.80, true).is_none());
        }
        for _ in 0..3 {
            assert!(headset.push_frame(&silent_frame(), 0.05, true).is_none());
        }
        assert_eq!(headset.consecutive_speech_frames(), 0);
    }

    #[tokio::test]
    async fn speaking_barge_in_dual_profile_headset_triggers_faster_than_speaker() {
        let root = std::env::temp_dir().join(format!("orca-duplex-dual-{}", Uuid::new_v4()));
        let level_path = root.join("level");

        // Moderate speech after 6 quiet room-noise warmup frames (192ms > headset 180ms,
        // < speaker 450ms; non-zero room floor calibrates `VadDetector::rms_fallback` cleanly)
        // with a 2-frame syllable dip inside 7+ speech frames:
        // - MUST trigger on headset (`builtin_speaker_active = false`)
        // - MUST NOT trigger on built-in speaker (`builtin_speaker_active = true`)!
        let room_noise = vec![100i16; VAD_FRAME_SAMPLES];
        let mut frames = vec![room_noise; 6];
        frames.extend(vec![speech_frame(4_500.0); 3]); // calibrated RMS ~0.097 -> VAD ~1.0 >= 0.72
        frames.extend(vec![silent_frame(); 2]); // 2-frame (64ms) syllable gap
        frames.extend(vec![speech_frame(4_500.0); 5]); // reaches 7+ frames on headset!
        frames.extend(vec![silent_frame(); 8]);

        let cfg = DuplexConfig {
            speech_end_silence_ms: 160,
            ..DuplexConfig::default()
        };

        // Headset triggers cleanly!
        let stopped_hs = Arc::new(AtomicBool::new(false));
        let tts_cancel_hs = CancellationToken::new();
        let monitor_hs = SpeakingBargeInMonitor::spawn_with_source(
            Box::new(VecFrameSource::new(
                frames.clone(),
                Duration::from_millis(1),
                Arc::clone(&stopped_hs),
            )),
            VadDetector::rms_fallback(),
            BargeInMonitorConfig {
                duplex_cfg: cfg.clone(),
                builtin_speaker_active: false,
                speaking_flag: Arc::new(AtomicBool::new(true)),
                is_blocked: Arc::new(|| false),
                level_path: level_path.clone(),
                wav_path: root.join("headset.wav"),
                tts_cancel: tts_cancel_hs.clone(),
                outer_cancel: CancellationToken::new(),
            },
            || {},
        );
        tokio::time::timeout(Duration::from_secs(2), tts_cancel_hs.cancelled())
            .await
            .expect("headset profile must trigger after 180ms warmup + 7 speech frames with 2-frame dip");
        let hs_out = monitor_hs.finish().await.unwrap();
        assert!(matches!(hs_out, BargeInOutcome::Interrupted { .. }));
        assert!(stopped_hs.load(Ordering::SeqCst));

        // Same short sequence inside speaker's 450ms AEC warmup MUST NOT trigger on built-in speakers!
        let stopped_sp = Arc::new(AtomicBool::new(false));
        let tts_cancel_sp = CancellationToken::new();
        let monitor_sp = SpeakingBargeInMonitor::spawn_with_source(
            Box::new(VecFrameSource::new(
                frames,
                Duration::from_millis(1),
                Arc::clone(&stopped_sp),
            )),
            VadDetector::rms_fallback(),
            BargeInMonitorConfig {
                duplex_cfg: cfg,
                builtin_speaker_active: true,
                speaking_flag: Arc::new(AtomicBool::new(true)),
                is_blocked: Arc::new(|| false),
                level_path: level_path.clone(),
                wav_path: root.join("speaker.wav"),
                tts_cancel: tts_cancel_sp.clone(),
                outer_cancel: CancellationToken::new(),
            },
            || panic!("speaker profile must hold through 450ms AEC warmup"),
        );
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(
            monitor_sp.finish().await.unwrap(),
            BargeInOutcome::CompletedNormally
        );
        assert!(!tts_cancel_sp.is_cancelled());
        assert!(stopped_sp.load(Ordering::SeqCst));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn live_mic_continuation_merges_resumed_speech_handles_silence_and_reaps_stream() {
        let root = std::env::temp_dir().join(format!("orca-duplex-cont-{}", Uuid::new_v4()));
        let level_path = root.join("level");
        let cfg = DuplexConfig {
            followup_listen_timeout_ms: 400,
            speech_end_silence_ms: 160, // 5 frames (+2 hangover = 7)
            semantic_endpointing_enabled: true,
            vad_threshold: 0.55,
            ..DuplexConfig::default()
        };

        // Case A: User ALREADY resumes speaking while ASR runs after the first soft endpoint!
        // Initial: 2 quiet + 6 speech + 7 silence -> soft endpoint!
        // Resumed during ASR: 1 quiet + 5 speech + 22 silence (covers adaptive stretch on pause!) -> ReadyToDeliver!
        let mut frames_a = Vec::new();
        frames_a.extend(vec![silent_frame(); 2]);
        frames_a.extend(vec![speech_frame(10_000.0); 6]);
        frames_a.extend(vec![silent_frame(); 7]);
        frames_a.push(silent_frame());
        frames_a.extend(vec![speech_frame(11_000.0); 5]);
        frames_a.extend(vec![silent_frame(); 25]);

        let stopped_a = Arc::new(AtomicBool::new(false));
        let cap_a = match capture_followup_session_from_source(
            Box::new(VecFrameSource::new(
                frames_a,
                Duration::from_millis(1),
                Arc::clone(&stopped_a),
            )),
            VadDetector::rms_fallback(),
            &cfg,
            level_path.clone(),
            root.join("case_a.wav"),
            CancellationToken::new(),
        )
        .await
        .unwrap()
        {
            FollowupSessionCapture::Speech(cap) => cap,
            other => panic!("expected Speech, got {other:?}"),
        };
        let mut cont_a = cap_a
            .continuation
            .expect("semantic continuation handle must stay open");
        // Simulate ASR taking 60ms while user resumes speaking on the ALREADY-OPEN mic!
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(
            cont_a.has_resumed_speech(),
            "continuation must detect resumed speech during ASR"
        );
        match cont_a.wait_or_finish(0).await {
            ContinuationOutcome::Resumed {
                new_pcm,
                extra_speech_ms,
                ..
            } => {
                assert!(new_pcm.len() >= 5 * VAD_FRAME_SAMPLES);
                assert!(extra_speech_ms >= 128);
                let combined_len = cap_a.pcm.len() + new_pcm.len();
                assert!(combined_len > cap_a.pcm.len());
            }
            other => panic!("expected Resumed for Case A, got {other:?}"),
        }
        cont_a.close().await;
        assert!(
            stopped_a.load(Ordering::SeqCst),
            "Case A must cleanly reap stream on close()"
        );

        // Case B1: Incomplete transcript waits on open mic -> user resumes speaking mid-grace-window -> Resumed!
        let mut frames_b1 = vec![speech_frame(10_000.0); 6];
        frames_b1.extend(vec![silent_frame(); 7]); // soft endpoint
        frames_b1.extend(vec![silent_frame(); 12]); // 60ms quiet pause while waiting in grace window
        frames_b1.extend(vec![speech_frame(11_500.0); 6]); // user finishes their sentence!
        frames_b1.extend(vec![silent_frame(); 25]); // adaptive trailing silence -> endpoint
        let stopped_b1 = Arc::new(AtomicBool::new(false));
        let cap_b1 = match capture_followup_session_from_source(
            Box::new(VecFrameSource::new(
                frames_b1,
                Duration::from_millis(5),
                Arc::clone(&stopped_b1),
            )),
            VadDetector::rms_fallback(),
            &cfg,
            level_path.clone(),
            root.join("case_b1.wav"),
            CancellationToken::new(),
        )
        .await
        .unwrap()
        {
            FollowupSessionCapture::Speech(cap) => cap,
            other => panic!("expected Speech, got {other:?}"),
        };
        let mut cont_b1 = cap_b1.continuation.expect("open continuation");
        assert!(!cont_b1.has_resumed_speech());
        match cont_b1.wait_or_finish(500).await {
            ContinuationOutcome::Resumed {
                new_pcm,
                extra_speech_ms,
                ..
            } => {
                assert!(new_pcm.len() >= 6 * VAD_FRAME_SAMPLES);
                assert!(extra_speech_ms >= 160);
            }
            other => panic!("expected Resumed for Case B1, got {other:?}"),
        }
        cont_b1.close().await;
        assert!(
            stopped_b1.load(Ordering::SeqCst),
            "Case B1 must reap stream on close()"
        );

        // Case B2: Incomplete transcript waits on open mic -> silent grace window returns NoContinuation & reaps!
        let mut frames_b = vec![speech_frame(10_000.0); 6];
        frames_b.extend(vec![silent_frame(); 7]);
        frames_b.extend(vec![silent_frame(); 30]); // stays silent through grace window
        let stopped_b = Arc::new(AtomicBool::new(false));
        let cap_b = match capture_followup_session_from_source(
            Box::new(VecFrameSource::new(
                frames_b,
                Duration::from_millis(5),
                Arc::clone(&stopped_b),
            )),
            VadDetector::rms_fallback(),
            &cfg,
            level_path.clone(),
            root.join("case_b.wav"),
            CancellationToken::new(),
        )
        .await
        .unwrap()
        {
            FollowupSessionCapture::Speech(cap) => cap,
            other => panic!("expected Speech, got {other:?}"),
        };
        let mut cont_b = cap_b.continuation.expect("open continuation");
        assert!(!cont_b.has_resumed_speech());
        assert_eq!(
            cont_b.wait_or_finish(45).await,
            ContinuationOutcome::NoContinuation
        );
        cont_b.close().await;
        assert!(
            stopped_b.load(Ordering::SeqCst),
            "Case B2 must reap stream after silent grace timeout"
        );

        // Case D: Outer cancellation during grace window returns Cancelled & reaps stream immediately!
        let mut frames_d = vec![speech_frame(10_000.0); 6];
        frames_d.extend(vec![silent_frame(); 7]);
        frames_d.extend(vec![silent_frame(); 80]);
        let stopped_d = Arc::new(AtomicBool::new(false));
        let cancel_d = CancellationToken::new();
        let cap_d = match capture_followup_session_from_source(
            Box::new(VecFrameSource::new(
                frames_d,
                Duration::from_millis(5),
                Arc::clone(&stopped_d),
            )),
            VadDetector::rms_fallback(),
            &cfg,
            level_path.clone(),
            root.join("case_d.wav"),
            cancel_d.clone(),
        )
        .await
        .unwrap()
        {
            FollowupSessionCapture::Speech(cap) => cap,
            other => panic!("expected Speech, got {other:?}"),
        };
        let mut cont_d = cap_d.continuation.expect("open continuation");
        let cancel_trigger = cancel_d.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            cancel_trigger.cancel();
        });
        assert_eq!(
            cont_d.wait_or_finish(500).await,
            ContinuationOutcome::Cancelled
        );
        cont_d.close().await;
        assert!(
            stopped_d.load(Ordering::SeqCst),
            "Case D outer cancel must reap stream immediately"
        );

        // Case C: Complete transcript -> immediate close() reaps stream with 0 ms grace wait!
        let mut frames_c = vec![speech_frame(10_000.0); 6];
        frames_c.extend(vec![silent_frame(); 7]);
        frames_c.extend(vec![silent_frame(); 50]);
        let stopped_c = Arc::new(AtomicBool::new(false));
        let cap_c = match capture_followup_session_from_source(
            Box::new(VecFrameSource::new(
                frames_c,
                Duration::from_millis(5),
                Arc::clone(&stopped_c),
            )),
            VadDetector::rms_fallback(),
            &cfg,
            level_path.clone(),
            root.join("case_c.wav"),
            CancellationToken::new(),
        )
        .await
        .unwrap()
        {
            FollowupSessionCapture::Speech(cap) => cap,
            other => panic!("expected Speech, got {other:?}"),
        };
        let t0 = Instant::now();
        cap_c.continuation.expect("open continuation").close().await;
        assert!(
            t0.elapsed() < Duration::from_millis(200),
            "Case C close() must stop immediately without waiting"
        );
        assert!(stopped_c.load(Ordering::SeqCst));
        assert_eq!(std::fs::read_to_string(&level_path).unwrap(), "0.00\n");

        let _ = std::fs::remove_dir_all(&root);
    }
}
