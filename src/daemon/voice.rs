//! Voice runtime: PTT, wake-word, bare-wake, duplex follow-ups, speaking-time barge-in, and speaker cache.

use std::collections::HashMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use chrono::Utc;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};
use uuid::Uuid;

use orca::actions::{filter_tools_for_privacy_mode, filter_tools_for_runtime_mode};
use orca::asr::AsrError;
use orca::audio::{
    write_wav_i16_0600, AudioDuckLease, AudioError, CaptureStream, ChimeKind, PttRecording,
    CAPTURE_SAMPLE_RATE_HZ, VAD_FRAME_SAMPLES,
};
use orca::context::FocusTarget;
use orca::duplex::{
    advance_barge_in_circuit_breaker, capture_followup_session, is_conversation_exit_phrase,
    is_explicit_disable_conversation_mode_phrase, is_probable_self_echo, next_duplex_wav_path,
    probe_live_aec_active, BargeInBlockCheck, BargeInMonitorConfig, BargeInSessionOutcome,
    ContinuationOutcome, FollowupSessionCapture, FrameSource, LiveMicContinuation,
    SpeakingBargeInMonitor, SpeechCapture, VadDetector,
};
use orca::endpointing::{
    merge_transcript_segments, HeuristicTurnCompleteness, TurnCompleteness,
    TurnCompletenessEvaluator,
};
use orca::ipc::IpcResponse;
use orca::live::{
    connect_and_setup_live_session, run_cloud_live_session, LiveBridgeParams, LivePrewarmParams,
    LiveSessionOutcome, LiveThinkingLevel, PrewarmedLiveSession, DEFAULT_PREWARM_MAX_AGE,
    DEFAULT_SETUP_TIMEOUT,
};
use orca::os_tools::detect_builtin_speaker_output_for_target;
use orca::router_t0::is_bare_wake_transcript;
use orca::timing::{Stage, TurnTiming};
use orca::tts::{speak_text, SpeakOutcome};
use orca::types::{AsrResult, Config, RouteKind, RuntimeMode, ToolResult, TriggerMode, TurnRecord};
use orca::ui_state::{SpeakingUpdate, UiRoute, UiStatePublisher, UiTriggerMode};
use orca::wake::WakeEvent;

use super::input::{
    AwaitingFollowupGuard, BargeInCapture, PttStartOutcome, PttStopAction, PttToggleAction,
    SubmapGuard, BARE_WAKE_PROMPT,
};
use super::state::{ActiveTurnGuard, ConversationCapture, DaemonState, PrewarmedLiveSlot};
use super::turn::TurnInput;

/// Held from before Live setup or local reply capture until the recorder
/// and any semantic continuation have been stopped. The off switch can wait
/// concurrently with another off request without consuming its completion.
pub(crate) struct ConversationGuard {
    slot: Arc<Mutex<Option<Arc<ConversationCapture>>>>,
    current: Arc<ConversationCapture>,
}

impl ConversationGuard {
    pub(crate) fn register(
        slot: &Arc<Mutex<Option<Arc<ConversationCapture>>>>,
        cancel: &CancellationToken,
        requires_mode: Option<&AtomicBool>,
    ) -> Option<Self> {
        let mut owner = slot.lock().unwrap_or_else(|e| e.into_inner());
        if owner.is_some()
            || cancel.is_cancelled()
            || requires_mode.is_some_and(|enabled| !enabled.load(Ordering::SeqCst))
        {
            return None;
        }
        let current = Arc::new(ConversationCapture {
            cancel: cancel.clone(),
            closed: CancellationToken::new(),
        });
        *owner = Some(Arc::clone(&current));
        Some(Self {
            slot: Arc::clone(slot),
            current,
        })
    }
}

impl Drop for ConversationGuard {
    fn drop(&mut self) {
        let mut owner = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if owner
            .as_ref()
            .is_some_and(|c| Arc::ptr_eq(c, &self.current))
        {
            owner.take();
        }
        drop(owner);
        self.current.closed.cancel();
    }
}

impl ConversationCapture {
    pub(crate) async fn stop(&self, budget: Duration) -> bool {
        self.cancel.cancel();
        tokio::time::timeout(budget, self.closed.cancelled())
            .await
            .is_ok()
    }
}

/// Wait for residual echo while the cancellation owner is already
/// registered. Only publish "Your turn" after this wait and the submap ack.
pub(crate) async fn followup_after_decay(
    decay: Duration,
    cancel: &CancellationToken,
    shutdown: &CancellationToken,
    eligible: impl Fn() -> bool,
) -> bool {
    if !decay.is_zero() {
        tokio::select! {
            biased;
            _ = cancel.cancelled() => return false,
            _ = shutdown.cancelled() => return false,
            _ = tokio::time::sleep(decay) => {}
        }
    }
    !cancel.is_cancelled() && !shutdown.is_cancelled() && eligible()
}

pub(crate) struct WakeDuplexPauseGuard {
    _pause: orca::wake::DetectionPause,
}

impl WakeDuplexPauseGuard {
    pub(crate) fn new(state: &Arc<DaemonState>) -> Self {
        Self {
            _pause: state.voice.wake.pause_detection(),
        }
    }
}

/// The owner travels with the recorder through semantic continuations.
/// Do not start a recorder during a slow provider call, TTS synthesis or
/// approval. Advertise voice interruption only after receiving a frame.
struct PlaybackMic {
    target: Option<String>,
    stream: Option<CaptureStream>,
    speaking: Arc<AtomicBool>,
    blocked: BargeInBlockCheck,
    ui: Arc<UiStatePublisher>,
    generation: u64,
    announced: bool,
    _capture: ConversationGuard,
}

#[async_trait::async_trait]
impl FrameSource for PlaybackMic {
    async fn next_frame(
        &mut self,
        cancel: &CancellationToken,
    ) -> Result<Option<Vec<i16>>, AudioError> {
        while self.stream.is_none() {
            if cancel.is_cancelled() || (self.blocked)() {
                return Ok(None);
            }
            match self.ui.playback_started(self.generation) {
                None => return Ok(None),
                Some(true) if self.speaking.load(Ordering::SeqCst) => {
                    self.stream = Some(CaptureStream::spawn(
                        CAPTURE_SAMPLE_RATE_HZ,
                        self.target.as_deref(),
                        VAD_FRAME_SAMPLES,
                    )?);
                }
                _ => tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return Ok(None),
                    _ = tokio::time::sleep(Duration::from_millis(16)) => {}
                },
            }
        }
        if cancel.is_cancelled() || (self.blocked)() {
            return Ok(None);
        }
        let Some(stream) = &mut self.stream else {
            return Ok(None);
        };
        let frame = stream.next_frame(cancel).await?;
        if cancel.is_cancelled() || (self.blocked)() {
            return Ok(None);
        }
        if !self.announced && frame.is_some() {
            if !self.ui.playback_mic(self.generation, true) {
                return Ok(None);
            }
            self.announced = true;
        }
        Ok(frame)
    }

    async fn stop(mut self: Box<Self>) {
        if let Some(stream) = self.stream.take() {
            stream.stop().await;
        }
    }
}

impl Drop for PlaybackMic {
    fn drop(&mut self) {
        if self.announced {
            self.ui.playback_mic(self.generation, false);
        }
    }
}

pub(crate) struct ActiveBargeIn {
    pub(crate) monitor: SpeakingBargeInMonitor,
    pub(crate) triggered_ui_gen: Arc<AtomicU64>,
    pub(crate) wake_pause: WakeDuplexPauseGuard,
}

struct StashedBargeInContinuation {
    pcm: Vec<i16>,
    speech_duration_ms: u64,
    continuation: LiveMicContinuation,
    _wake_pause: WakeDuplexPauseGuard,
}

fn barge_in_continuation_stash() -> &'static Mutex<HashMap<PathBuf, StashedBargeInContinuation>> {
    static STASH: OnceLock<Mutex<HashMap<PathBuf, StashedBargeInContinuation>>> = OnceLock::new();
    STASH.get_or_init(|| Mutex::new(HashMap::new()))
}

async fn stash_barge_in_continuation(wav_path: PathBuf, stashed: StashedBargeInContinuation) {
    let superseded: Vec<StashedBargeInContinuation> = {
        let mut map = barge_in_continuation_stash()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let old: Vec<_> = map.drain().map(|(_, v)| v).collect();
        map.insert(wav_path, stashed);
        old
    };
    for StashedBargeInContinuation {
        continuation,
        _wake_pause,
        ..
    } in superseded
    {
        continuation.close().await;
        drop(_wake_pause);
    }
}

fn take_stashed_barge_in_continuation(wav_path: &Path) -> Option<StashedBargeInContinuation> {
    barge_in_continuation_stash()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(wav_path)
}

async fn close_stashed_barge_in_continuation(wav_path: &Path) {
    if let Some(StashedBargeInContinuation {
        continuation,
        _wake_pause,
        ..
    }) = take_stashed_barge_in_continuation(wav_path)
    {
        continuation.close().await;
        drop(_wake_pause);
    }
}

async fn close_all_stashed_barge_in_continuations() {
    let items: Vec<StashedBargeInContinuation> = {
        let mut map = barge_in_continuation_stash()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.drain().map(|(_, v)| v).collect()
    };
    for StashedBargeInContinuation {
        continuation,
        _wake_pause,
        ..
    } in items
    {
        continuation.close().await;
        drop(_wake_pause);
    }
}

struct LiveTranscriptResolveReq<'a> {
    timing: TurnTiming,
    ui_trigger: UiTriggerMode,
    capture_ui_gen: u64,
    initial_wav: PathBuf,
    initial_duration_ms: i64,
    initial_speech_ms: u64,
    initial_pcm: Vec<i16>,
    continuation: Option<LiveMicContinuation>,
    initial_extensions_used: u8,
    transcript_prefix: Option<&'a str>,
    cancel: &'a CancellationToken,
    extra_abort: &'a (dyn Fn() -> bool + Send + Sync),
}

enum LiveTranscriptOutcome {
    Transcript {
        transcript: String,
        latency_asr_ms: i64,
        audio_duration_ms: Option<i64>,
        transcribing_gen: u64,
    },
    EmptyOrNoSpeech {
        last_ui_gen: u64,
    },
    Cancelled {
        last_ui_gen: u64,
    },
    Error {
        err: AsrError,
        last_ui_gen: u64,
    },
}

/// Delay before re-probing PipeWire's default playback sink after a Bluetooth `connect` or
/// `disconnect` so BlueZ/PipeWire A2DP sink switching completes before caching speaker status.
pub(crate) const BLUETOOTH_SPEAKER_REPROBE_DELAY: Duration = Duration::from_millis(1800);

/// Classifies how a completed tool result should refresh the cached built-in speaker probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpeakerCacheRefreshKind {
    None,
    Immediate,
    InvalidateAndDelayedBluetooth,
}

pub(crate) fn classify_speaker_cache_refresh(result: &ToolResult) -> SpeakerCacheRefreshKind {
    if !result.ok {
        return SpeakerCacheRefreshKind::None;
    }
    match result.name.as_str() {
        "audio_device" => SpeakerCacheRefreshKind::Immediate,
        "bluetooth_control" => {
            let action = result
                .args
                .get("action")
                .and_then(serde_json::Value::as_str)
                .or_else(|| {
                    result
                        .data
                        .as_ref()
                        .and_then(|d| d.get("action"))
                        .and_then(serde_json::Value::as_str)
                })
                .map(|s| s.trim().to_ascii_lowercase());
            match action.as_deref() {
                Some("connect" | "disconnect") => {
                    SpeakerCacheRefreshKind::InvalidateAndDelayedBluetooth
                }
                Some("power_on" | "power_off" | "power_toggle") => {
                    SpeakerCacheRefreshKind::Immediate
                }
                _ => SpeakerCacheRefreshKind::None,
            }
        }
        _ => SpeakerCacheRefreshKind::None,
    }
}

pub(crate) fn invalidate_speaker_cache_timestamp(checked_at: &Mutex<Option<Instant>>) {
    *checked_at.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// Invalidates the cached speaker probe timestamp immediately, cancels any superseded delayed
/// Bluetooth re-probe task, and spawns a shutdown-cancellable delayed re-probe task.
pub(crate) fn schedule_delayed_speaker_reprobe_with<F, Fut>(
    checked_at: &Mutex<Option<Instant>>,
    cancel_slot: &Mutex<Option<CancellationToken>>,
    shutdown: &CancellationToken,
    delay: Duration,
    reprobe: F,
) where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send + 'static,
{
    invalidate_speaker_cache_timestamp(checked_at);
    let task_cancel = shutdown.child_token();
    {
        let mut guard = cancel_slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev) = guard.replace(task_cancel.clone()) {
            prev.cancel();
        }
    }
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        return;
    };
    handle.spawn(async move {
        tokio::select! {
            biased;
            _ = task_cancel.cancelled() => return,
            _ = tokio::time::sleep(delay) => {}
        }
        if task_cancel.is_cancelled() {
            return;
        }
        reprobe().await;
    });
}

/// Maximum PCM samples loaded from a pre-captured WAV when seeding a Cloud Live session
/// (120 seconds at 16 kHz = 1,920,000 samples / ~3.84 MiB).
const MAX_LIVE_SEED_WAV_SAMPLES: usize = 16_000 * 120;

fn read_wav_pcm_16k_bounded(path: &Path) -> Vec<i16> {
    let Ok(mut reader) = hound::WavReader::open(path) else {
        return Vec::new();
    };
    let spec = reader.spec();
    if spec.bits_per_sample != 16
        || spec.sample_format != hound::SampleFormat::Int
        || spec.channels != 1
        || spec.sample_rate != 16_000
        || reader.len() as usize > MAX_LIVE_SEED_WAV_SAMPLES
    {
        return Vec::new();
    }
    let declared = reader.len() as usize;
    let Ok(samples) = reader.samples::<i16>().collect::<Result<Vec<_>, _>>() else {
        return Vec::new();
    };
    if samples.len() != declared || samples.iter().all(|&sample| sample == 0) {
        return Vec::new();
    }
    samples
}

/// Keep one cancellation identity from key release through Live, ASR fallback,
/// and follow-ups. A late completion must never install a fresh turn token.
pub(crate) struct VoiceTurn {
    interrupted: bool,
    timing: TurnTiming,
    cancel: CancellationToken,
    guard: ActiveTurnGuard,
    _submap: Option<SubmapGuard>,
}

struct CloudLiveLaunchReq {
    focus: FocusTarget,
    pending: Arc<VoiceTurn>,
    trigger_mode: TriggerMode,
    ui_trigger: UiTriggerMode,
    wake_score: Option<f64>,
    initial_pcm: Vec<i16>,
    single_turn: bool,
    cancel_epoch: Option<u64>,
    on_setup_complete: Option<oneshot::Sender<()>>,
}

enum CloudLiveAttempt {
    Handled(LiveSessionOutcome),
    Fallback,
}

/// The Live provider cannot use a disabled integration, even if it
/// produces a function call absent from the setup declarations.
fn live_tools(cfg: &Config, available: &[orca::types::ToolSpec]) -> Vec<orca::types::ToolSpec> {
    let mut tools = orca::live::bridge::with_voice_controls(filter_tools_for_runtime_mode(
        filter_tools_for_privacy_mode(available.to_vec(), cfg.ledger.privacy_mode),
        RuntimeMode::Cloud,
    ));
    tools.retain(|t| {
        (cfg.browser.enabled || !t.name.starts_with("browser_"))
            && (cfg.jobs.enabled
                || !matches!(
                    t.name.as_str(),
                    "get_job_details" | "delegate_task" | "control_job"
                ))
    });
    tools
}

impl DaemonState {
    fn begin_voice_turn(
        self: &Arc<Self>,
        submap: Option<SubmapGuard>,
        timing: TurnTiming,
    ) -> Arc<VoiceTurn> {
        let (id, cancel, interrupted) = self.install_timed_turn(timing);
        Arc::new(VoiceTurn {
            interrupted,
            timing,
            cancel,
            guard: ActiveTurnGuard {
                state: Arc::clone(self),
                id,
            },
            _submap: submap,
        })
    }

    // A background detection is never a request to cancel a foreground
    // task. Reserve an idle slot atomically, sharing the cancellation
    // identity through ASR, Live setup and any continuation.
    fn begin_wake_turn(self: &Arc<Self>, epoch: u64) -> Option<Arc<VoiceTurn>> {
        let mut slot = self
            .brain
            .active_turn
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if slot.is_some() || self.should_abort_bare_wake(epoch) {
            return None;
        }
        let timing = TurnTiming::default();
        let cancel = self.shutdown.child_token();
        let id = self.brain.next_turn_seq.fetch_add(1, Ordering::Relaxed) + 1;
        *slot = Some(super::input::ActiveTurn {
            id,
            cancel: cancel.clone(),
            timing,
            _wake: self.voice.wake.pause_detection(),
        });
        Some(Arc::new(VoiceTurn {
            interrupted: false,
            timing,
            cancel,
            guard: ActiveTurnGuard {
                state: Arc::clone(self),
                id,
            },
            _submap: None,
        }))
    }

    /// Resolves the Gemini API key used for `RuntimeMode::Cloud` live audio sessions following
    /// the exact same precedence as [`orca::config::is_cloud_live_configured_with_env`].
    pub(crate) fn resolve_cloud_live_api_key(&self, cfg: &Config) -> Option<String> {
        orca::config::google_live_key(cfg, self.brain.startup_gemini_api_key.as_deref(), |key| {
            std::env::var(key).ok()
        })
    }

    /// Pre-warms a `gemini-4-live` WebSocket (`connect` + `BidiSetup` + `setupComplete`, zero
    /// audio bytes sent) in the background while the user speaks after `"Hey Orca"` or PTT press,
    /// eliminating ~500–800 ms of connection/setup latency on the critical path.
    pub(crate) fn spawn_live_prewarm(self: &Arc<Self>, trigger: TriggerMode) {
        let manual_activity = trigger == TriggerMode::Ptt && !self.is_conversation_mode();
        let cfg = self.config_snapshot();
        if cfg.runtime.mode != RuntimeMode::Cloud
            || cfg.runtime.duplex_preview
            || (trigger == TriggerMode::WakeWord && !self.voice.wake.full_assistant())
        {
            return;
        }
        let Some(api_key) = self.resolve_cloud_live_api_key(&cfg) else {
            return;
        };
        let Ok(thinking_level) = LiveThinkingLevel::parse(&cfg.runtime.live_thinking_level) else {
            return;
        };
        let live_model = cfg.runtime.live_model.trim().to_string();
        let live_voice = cfg.runtime.live_voice.trim().to_string();
        let privacy_mode = cfg.ledger.privacy_mode;

        {
            let guard = self
                .voice
                .prewarmed_live
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = guard.as_ref() {
                let fresh = existing.created_at.elapsed()
                    < DEFAULT_PREWARM_MAX_AGE.saturating_sub(Duration::from_secs(3));
                if fresh
                    && !existing.cancel.is_cancelled()
                    && existing.live_model == live_model
                    && existing.live_voice == live_voice
                    && existing.thinking_level == thinking_level
                    && existing.privacy_mode == privacy_mode
                    && existing.manual_activity == manual_activity
                {
                    return;
                }
            }
        }

        let prewarm_cancel = self.shutdown.child_token();
        let (ready_tx, ready_rx) = tokio::sync::watch::channel(false);
        let result_holder = Arc::new(tokio::sync::Mutex::new(None));
        let slot = PrewarmedLiveSlot {
            manual_activity,
            cancel: prewarm_cancel.clone(),
            live_model,
            live_voice,
            thinking_level,
            privacy_mode,
            created_at: Instant::now(),
            ready_rx,
            result: Arc::clone(&result_holder),
        };
        if let Some(prev) = self
            .voice
            .prewarmed_live
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replace(slot)
        {
            prev.cancel.cancel();
        }

        let tools = live_tools(&cfg, &self.brain.tools);
        let runtime_mode_gate = Arc::clone(&self.runtime_mode);
        let shutdown = self.shutdown.clone();

        tokio::spawn(async move {
            let res = connect_and_setup_live_session(LivePrewarmParams {
                manual_activity,
                config: cfg,
                runtime_mode_gate: Some(runtime_mode_gate),
                api_key,
                tools,
                cancel: prewarm_cancel.clone(),
                shutdown: shutdown.clone(),
            })
            .await;

            let established_ok = res.is_ok();
            if let Err(ref err) = res {
                debug!(error = %err, "Background Gemini 4 Live prewarm did not complete");
            }
            {
                let mut guard = result_holder.lock().await;
                *guard = Some(res);
            }
            let _ = ready_tx.send(true);

            if !established_ok {
                return;
            }

            // Hold unclaimed socket up to DEFAULT_PREWARM_MAX_AGE (zero audio sent -> $0/min),
            // closing cleanly on cancel, shutdown, or expiry so no WebSocket can ever leak.
            tokio::select! {
                biased;
                _ = prewarm_cancel.cancelled() => {}
                _ = shutdown.cancelled() => {}
                _ = tokio::time::sleep(DEFAULT_PREWARM_MAX_AGE) => {}
            }
            if let Some(Ok(unclaimed)) = result_holder.lock().await.take() {
                unclaimed.close_cleanly("prewarm expired").await;
            }
        });
    }

    async fn take_matching_live_prewarm(
        &self,
        cfg: &Config,
        manual_activity: bool,
        cancel: &CancellationToken,
    ) -> Option<PrewarmedLiveSession> {
        let slot = self
            .voice
            .prewarmed_live
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()?;

        let Ok(thinking_level) = LiveThinkingLevel::parse(&cfg.runtime.live_thinking_level) else {
            slot.cancel.cancel();
            return None;
        };
        let live_model = cfg.runtime.live_model.trim();
        let live_voice = cfg.runtime.live_voice.trim();
        let privacy_mode = cfg.ledger.privacy_mode;
        if slot.created_at.elapsed() >= DEFAULT_PREWARM_MAX_AGE
            || slot.live_model != live_model
            || slot.live_voice != live_voice
            || slot.thinking_level != thinking_level
            || slot.privacy_mode != privacy_mode
            || slot.manual_activity != manual_activity
        {
            slot.cancel.cancel();
            return None;
        }

        if let Some(res) = slot.result.lock().await.take() {
            slot.cancel.cancel();
            return res.ok();
        }

        let mut ready_rx = slot.ready_rx;
        let wait_ok = tokio::select! {
            biased;
            _ = cancel.cancelled() => false,
            _ = self.shutdown.cancelled() => false,
            res = tokio::time::timeout(
                DEFAULT_SETUP_TIMEOUT,
                ready_rx.wait_for(|done| *done),
            ) => res.is_ok_and(|inner| inner.is_ok()),
        };
        let claimed = if wait_ok {
            slot.result.lock().await.take().and_then(Result::ok)
        } else {
            None
        };
        slot.cancel.cancel();
        claimed
    }

    async fn try_run_cloud_live_session(
        self: &Arc<Self>,
        req: CloudLiveLaunchReq,
        duck_lease: &mut Option<AudioDuckLease>,
    ) -> CloudLiveAttempt {
        let cfg = self.config_snapshot();
        if cfg.runtime.mode != RuntimeMode::Cloud
            || (req.trigger_mode == TriggerMode::WakeWord && !self.voice.wake.full_assistant())
        {
            return CloudLiveAttempt::Fallback;
        }
        if self.resolve_cloud_live_api_key(&cfg).is_none() {
            warn!("Cloud mode is active but GEMINI_API_KEY is missing; falling back to Hybrid voice pipeline");
            return CloudLiveAttempt::Fallback;
        }

        let gate = tokio::select! {
            biased;
            _ = req.pending.cancel.cancelled() => {
                return CloudLiveAttempt::Handled(LiveSessionOutcome::UserCancelled {
                    turns_completed: 0,
                });
            }
            gate = self.brain.turn_mutex.lock() => gate,
        };
        // Re-snapshot live config after acquiring turn_mutex so a racing `orca-ctl mode set`
        // cannot start a Cloud Live session after leaving RuntimeMode::Cloud.
        let cfg = self.config_snapshot();
        if cfg.runtime.mode != RuntimeMode::Cloud {
            drop(gate);
            return CloudLiveAttempt::Fallback;
        }
        let Some(api_key) = self.resolve_cloud_live_api_key(&cfg) else {
            drop(gate);
            warn!("Cloud mode is active but GEMINI_API_KEY is missing; falling back to Hybrid voice pipeline");
            return CloudLiveAttempt::Fallback;
        };
        if let Some(epoch) = req.cancel_epoch {
            if self.should_abort_bare_wake(epoch) {
                drop(gate);
                return CloudLiveAttempt::Handled(LiveSessionOutcome::UserCancelled {
                    turns_completed: 0,
                });
            }
        }
        if self.shutdown.is_cancelled() {
            drop(gate);
            return CloudLiveAttempt::Handled(LiveSessionOutcome::UserCancelled {
                turns_completed: 0,
            });
        }

        let active_turn_guard = req.pending;
        let turn_cancel = active_turn_guard.cancel.clone();
        let wake_pause = WakeDuplexPauseGuard::new(self);
        let capture_gen = self.ui.publisher.current_generation();
        if turn_cancel.is_cancelled() {
            return CloudLiveAttempt::Handled(LiveSessionOutcome::UserCancelled {
                turns_completed: 0,
            });
        }

        // Register before waiting for a warm connection or any desktop IPC.
        // Downgrading an old Conversation to a single bare wake would still
        // open the mic after the user switched Conversation off.
        let allow_wake_followup = req.single_turn
            && req.trigger_mode == TriggerMode::WakeWord
            && cfg.duplex.auto_followup_on_question;
        let bare_wake = req.trigger_mode == TriggerMode::WakeWord && req.initial_pcm.is_empty();
        let capture = if !req.single_turn || allow_wake_followup || bare_wake {
            let Some(guard) = ConversationGuard::register(
                &self.voice.live_conversation,
                &turn_cancel,
                (!req.single_turn).then_some(&self.voice.conversation_mode),
            ) else {
                self.ui.publisher.transition_to_idle_if_gen(capture_gen);
                return CloudLiveAttempt::Handled(LiveSessionOutcome::UserCancelled {
                    turns_completed: 0,
                });
            };
            Some(guard)
        } else {
            None
        };

        if !duck_lease.as_ref().is_some_and(AudioDuckLease::is_live) {
            *duck_lease = Some(self.voice.ducker.acquire());
        }

        let submap_guard = self.voice.submap.enter().await;
        if turn_cancel.is_cancelled()
            || self.shutdown.is_cancelled()
            || req
                .cancel_epoch
                .is_some_and(|epoch| self.should_abort_bare_wake(epoch))
        {
            submap_guard.release().await;
            self.ui.publisher.transition_to_idle_if_gen(capture_gen);
            drop(capture);
            drop(wake_pause);
            drop(active_turn_guard);
            drop(gate);
            return CloudLiveAttempt::Handled(LiveSessionOutcome::UserCancelled {
                turns_completed: 0,
            });
        }

        self.clear_local_offers();
        let setup_started = Instant::now();
        active_turn_guard.timing.mark(Stage::LiveSetupStart);
        let launch_generation = self.ui.publisher.set_transcribing(req.ui_trigger);
        let prewarmed = self
            .take_matching_live_prewarm(
                &cfg,
                req.trigger_mode == TriggerMode::Ptt && req.single_turn,
                &turn_cancel,
            )
            .await;
        if turn_cancel.is_cancelled()
            || self.shutdown.is_cancelled()
            || req
                .cancel_epoch
                .is_some_and(|epoch| self.should_abort_bare_wake(epoch))
        {
            self.ui
                .publisher
                .transition_to_idle_if_gen(launch_generation);
            return CloudLiveAttempt::Handled(LiveSessionOutcome::UserCancelled {
                turns_completed: 0,
            });
        }
        let desktop_context = orca::live::bridge::live_desktop_context(&cfg).await;
        let tools = live_tools(&cfg, &self.brain.tools);

        if req
            .cancel_epoch
            .is_some_and(|epoch| self.should_abort_bare_wake(epoch))
        {
            self.ui
                .publisher
                .transition_to_idle_if_gen(launch_generation);
            return CloudLiveAttempt::Handled(LiveSessionOutcome::UserCancelled {
                turns_completed: 0,
            });
        }
        // Use the local result for the spoken acknowledgement. A continuous
        // session keeps the microphone, so report there via the desktop only.
        let state = Arc::downgrade(self);
        let (receipt_tx, mut receipt_rx) = tokio::sync::mpsc::channel::<String>(1);
        let single_turn = req.single_turn;
        // Keep the identity captured when speech began, even if the cloud
        // service takes time to connect. Dispatch verifies it again.
        let res = Box::pin(run_cloud_live_session(LiveBridgeParams {
            guide: orca::live::bridge::LiveGuide {
                focus: req.focus.clone(),
                browser: self.delegation.browser.clone(),
                cancel: turn_cancel.clone(),
            },
            on_local_receipt: Some(Arc::new(move |text, timers_changed| {
                if let Some(state) = state.upgrade() {
                    state.notify_status(text);
                    if timers_changed {
                        if state.ui.timers.active_count() > 0 {
                            state.publish_timers_card(true);
                        } else {
                            state.clear_timers_card();
                        }
                    }
                    if single_turn {
                        let _ = receipt_tx.try_send(text.to_string());
                    }
                }
            })),
            continuity: self.voice.live_continuity.clone(),
            timing: active_turn_guard.timing,
            setup_started,
            config: Arc::clone(&cfg),
            runtime_mode_gate: Some(Arc::clone(&self.runtime_mode)),
            api_key,
            trigger_mode: req.trigger_mode,
            ui_trigger: req.ui_trigger,
            wake_score: req.wake_score,
            session_id: self.session_id.clone(),
            single_turn: req.single_turn,
            allow_wake_followup,
            initial_pcm: req.initial_pcm,
            tools,
            actions: self.brain.actions.clone().with_focus(req.focus),
            ui: Arc::clone(&self.ui.publisher),
            ledger: self.storage.ledger.clone(),
            desktop_context,
            active_browser_origin: None,
            level_path: self.voice.audio.level_path().to_path_buf(),
            speaking_flag: self.voice.audio.speaking_flag(),
            wake_enabled: self.voice.wake.is_enabled(),
            wake_available: self.voice.wake.is_available(),
            aec_active: self.voice.aec_active.load(Ordering::SeqCst),
            builtin_speaker: Arc::clone(&self.voice.builtin_speaker_active),
            vad: self.voice.vad_session.clone(),
            awaiting_followup: Arc::clone(&self.voice.awaiting_followup),
            cancel: turn_cancel.clone(),
            shutdown: self.shutdown.clone(),
            on_setup_complete: req.on_setup_complete,
            prewarmed,
        }))
        .await;
        if single_turn && !turn_cancel.is_cancelled() && !self.shutdown.is_cancelled() {
            let reply = match &res {
                Ok(LiveSessionOutcome::SingleTurnComplete { .. }) => receipt_rx.try_recv().ok(),
                Ok(LiveSessionOutcome::IdleTimeout { turns_completed: 0 }) => {
                    let text = "I didn't get a voice response. Please try again.";
                    self.notify_status(text);
                    Some(text.to_owned())
                }
                _ => None,
            };
            if let Some(receipt) = reply {
                let _ = self.speak_single(&receipt, turn_cancel.child_token()).await;
            }
        }

        // Keep the turn owner and Escape submap through the spoken mode
        // acknowledgement. A new PTT must be able to interrupt this audio.
        if let Ok(LiveSessionOutcome::ModeSwitch { target_mode, .. }) = &res {
            let generation = self.ui.publisher.current_generation();
            if !turn_cancel.is_cancelled() && !self.shutdown.is_cancelled() {
                let spoken = match self.switch_mode(*target_mode, false).await {
                    IpcResponse::ModeStatus {
                        mode,
                        continuing_jobs,
                        ..
                    } => Self::mode_receipt(mode, continuing_jobs.len()).to_string(),
                    IpcResponse::Error { message } => message,
                    _ => "I couldn't confirm the mode change.".to_string(),
                };
                if !turn_cancel.is_cancelled() && !self.shutdown.is_cancelled() {
                    self.notify_status(&spoken);
                    self.ui.publisher.set_speaking(
                        generation,
                        SpeakingUpdate {
                            reply: Some(&spoken),
                            ..Default::default()
                        },
                    );
                    let _ = self.speak_single(&spoken, turn_cancel.child_token()).await;
                    self.ui.publisher.transition_to_idle_if_gen(generation);
                }
            }
        }
        if turn_cancel.is_cancelled() {
            self.ui
                .publisher
                .transition_to_idle_if_gen(launch_generation);
        }
        drop(capture);
        submap_guard.release().await;
        drop(wake_pause);
        drop(active_turn_guard);
        drop(gate);

        if turn_cancel.is_cancelled() || self.shutdown.is_cancelled() {
            return CloudLiveAttempt::Handled(LiveSessionOutcome::UserCancelled {
                turns_completed: 0,
            });
        }
        match res {
            Ok(outcome) => {
                if matches!(outcome, LiveSessionOutcome::ConversationDisabled { .. }) {
                    self.voice.conversation_mode.store(false, Ordering::SeqCst);
                    self.ui
                        .publisher
                        .update_duplex_state(false, self.is_duplex_barge_in_armed());
                    self.notify_status("Conversation mode off");
                }
                self.refresh_usage_summary().await;
                CloudLiveAttempt::Handled(outcome)
            }
            Err(err) if err.is_pre_setup_failure() => {
                warn!(
                    error = %err,
                    "Cloud Live session failed before setupComplete; falling back to Hybrid voice pipeline"
                );
                CloudLiveAttempt::Fallback
            }
            Err(err) => {
                warn!(error = %err, "Cloud Live session ended with error");
                self.ui
                    .publisher
                    .set_error(&format!("Cloud Live error: {err}"));
                CloudLiveAttempt::Handled(LiveSessionOutcome::RemoteClosed {
                    code: None,
                    reason: err.to_string(),
                    turns_completed: 0,
                })
            }
        }
    }

    pub(crate) fn install_first_audio_hook(
        &self,
        turn_gen: u64,
        turn_start: Instant,
        timing: TurnTiming,
        fallback_reply: Option<String>,
    ) {
        let ui = Arc::clone(&self.ui.publisher);
        self.voice.audio.set_timed_playback_hook(
            timing,
            Arc::new(move || {
                let ttfa_ms = turn_start.elapsed().as_millis() as i64;
                ui.record_first_audio(turn_gen, ttfa_ms, fallback_reply.as_deref());
            }),
        );
    }

    pub(crate) fn is_conversation_mode(&self) -> bool {
        self.voice.conversation_mode.load(Ordering::SeqCst)
    }

    pub(crate) fn is_awaiting_followup(&self) -> bool {
        self.voice.awaiting_followup.load(Ordering::SeqCst)
    }

    pub(crate) fn is_duplex_barge_in_armed(&self) -> bool {
        let cfg = self.config_snapshot();
        cfg.duplex.should_arm_barge_in(
            self.voice.vad_session.is_some(),
            self.voice.aec_active.load(Ordering::SeqCst),
            self.voice.builtin_speaker_active.load(Ordering::SeqCst),
        )
    }

    pub(crate) async fn refresh_builtin_speaker_status(&self, force: bool) -> bool {
        const SPEAKER_CACHE_TTL: Duration = Duration::from_secs(10);
        if !force {
            let cached_fresh = self
                .voice
                .builtin_speaker_checked_at
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_some_and(|t| t.elapsed() < SPEAKER_CACHE_TTL);
            if cached_fresh {
                return self.voice.builtin_speaker_active.load(Ordering::SeqCst);
            }
        }
        let playback_target = self.config_snapshot().audio.playback_target.clone();
        let builtin = detect_builtin_speaker_output_for_target(playback_target.as_deref()).await;
        self.voice
            .builtin_speaker_active
            .store(builtin, Ordering::SeqCst);
        *self
            .voice
            .builtin_speaker_checked_at
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
        self.ui
            .publisher
            .update_duplex_state(self.is_conversation_mode(), self.is_duplex_barge_in_armed());
        builtin
    }

    /// Triggers a non-blocking background speaker-sink refresh whenever the 10 s cache is stale
    /// (or immediately when `force == true`, e.g. right after `audio_device`),
    /// ensuring Gemini turn start NEVER blocks synchronously on PipeWire/pactl subprocesses.
    pub(crate) fn spawn_builtin_speaker_refresh_if_stale(self: &Arc<Self>, force: bool) {
        const SPEAKER_CACHE_TTL: Duration = Duration::from_secs(10);
        {
            let mut guard = self
                .voice
                .builtin_speaker_checked_at
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !force && guard.is_some_and(|t| t.elapsed() < SPEAKER_CACHE_TTL) {
                return;
            }
            // Stamp now so concurrent turns do not stampede duplicate `pactl` probes.
            *guard = Some(Instant::now());
        }
        let state = Arc::clone(self);
        tokio::spawn(async move {
            let _ = state.refresh_builtin_speaker_status(true).await;
        });
    }

    /// Invalidates the cached built-in speaker probe immediately and schedules a delayed
    /// background re-probe (~1.8 s, cancelled cleanly on shutdown or a newer connect/disconnect)
    /// so PipeWire's A2DP sink switch completes before speaker vs headset status is cached.
    pub(crate) fn schedule_delayed_bluetooth_speaker_reprobe(self: &Arc<Self>) {
        let state = Arc::clone(self);
        schedule_delayed_speaker_reprobe_with(
            &self.voice.builtin_speaker_checked_at,
            &self.voice.bluetooth_speaker_reprobe_cancel,
            &self.shutdown,
            BLUETOOTH_SPEAKER_REPROBE_DELAY,
            move || async move {
                let _ = state.refresh_builtin_speaker_status(true).await;
            },
        );
    }

    /// Dispatches immediate or delayed speaker-cache invalidation/re-probe based on completed
    /// tool results (`audio_device` vs `bluetooth_control` `connect`/`disconnect`).
    pub(crate) fn handle_speaker_cache_refresh_for_results(
        self: &Arc<Self>,
        results: &[ToolResult],
    ) {
        let mut saw_immediate = false;
        let mut saw_bt_delayed = false;
        for res in results {
            match classify_speaker_cache_refresh(res) {
                SpeakerCacheRefreshKind::Immediate => saw_immediate = true,
                SpeakerCacheRefreshKind::InvalidateAndDelayedBluetooth => saw_bt_delayed = true,
                SpeakerCacheRefreshKind::None => {}
            }
        }
        if saw_bt_delayed {
            self.schedule_delayed_bluetooth_speaker_reprobe();
        } else if saw_immediate {
            self.spawn_builtin_speaker_refresh_if_stale(true);
        }
    }

    pub(crate) async fn refresh_duplex_status(&self) -> (bool, bool) {
        let audio_cfg = self.config_snapshot().audio.clone();
        let aec_live = tokio::task::spawn_blocking(move || probe_live_aec_active(&audio_cfg))
            .await
            .unwrap_or(false);
        self.voice.aec_active.store(aec_live, Ordering::SeqCst);
        let builtin_speaker = self.refresh_builtin_speaker_status(true).await;
        (aec_live, builtin_speaker)
    }

    pub(crate) fn maybe_arm_barge_in(
        self: &Arc<Self>,
        duplex_enabled: bool,
        ui_trigger: UiTriggerMode,
        generation: u64,
        tts_cancel: CancellationToken,
        outer_cancel: CancellationToken,
    ) -> Option<ActiveBargeIn> {
        let cfg = self.config_snapshot();
        if !duplex_enabled
            || !self.is_conversation_mode()
            || !cfg.duplex.barge_in_enabled
            || self.ui.registry.snapshot().0.is_some()
        {
            return None;
        }
        let Some(ref vad) = self.voice.vad_session else {
            if !self
                .voice
                .barge_in_missing_vad_logged
                .swap(true, Ordering::Relaxed)
            {
                info!("Speaking-time voice barge-in skipped: silero_vad.onnx is not installed (run `orca-ctl audio download-vad` to enable)");
            }
            return None;
        };
        // Refresh stale (>10s) speaker state in parallel with Gemini/TTS (0 ms turn-start delay)
        // so both the dual headset/speaker DSP profile and fail-closed speaker AEC policy stay fresh.
        self.spawn_builtin_speaker_refresh_if_stale(false);
        let aec_active = self.voice.aec_active.load(Ordering::SeqCst);
        let builtin_speaker_active = self.voice.builtin_speaker_active.load(Ordering::SeqCst);
        if !cfg
            .duplex
            .should_arm_barge_in(true, aec_active, builtin_speaker_active)
        {
            debug!(
                aec_active,
                builtin_speaker_active,
                headset_only = cfg.duplex.barge_in_headset_only,
                "Speaking-time voice barge-in skipped by duplex policy"
            );
            return None;
        }

        let wake_pause = WakeDuplexPauseGuard::new(self);
        let ui = Arc::clone(&self.ui.publisher);
        let triggered_ui_gen = Arc::new(AtomicU64::new(0));
        let triggered_ui_gen_cb = Arc::clone(&triggered_ui_gen);
        let surfaces_for_block = Arc::clone(&self.ui.registry);
        let speaker_for_block = Arc::clone(&self.voice.builtin_speaker_active);
        // If armed with the crisp headset profile (`!builtin_speaker_active`) or if speaker
        // barge-in is disallowed (`barge_in_headset_only || !aec_active`), immediately disarm if
        // output switches to built-in speakers mid-utterance so headset thresholds never run on speakers.
        let block_on_builtin_speaker =
            cfg.duplex.barge_in_headset_only || !aec_active || !builtin_speaker_active;
        let is_blocked = Arc::new(move || {
            surfaces_for_block.snapshot().0.is_some()
                || (block_on_builtin_speaker && speaker_for_block.load(Ordering::SeqCst))
        });
        let wav_path = next_duplex_wav_path(&cfg.audio, "bargein");
        let capture = ConversationGuard::register(
            &self.voice.live_conversation,
            &outer_cancel,
            Some(&self.voice.conversation_mode),
        )?;
        let stream = PlaybackMic {
            target: cfg.audio.capture_target.clone(),
            stream: None,
            speaking: self.voice.audio.speaking_flag(),
            blocked: is_blocked.clone(),
            generation,
            ui: Arc::clone(&ui),
            announced: false,
            _capture: capture,
        };
        let monitor = SpeakingBargeInMonitor::spawn_with_source(
            Box::new(stream),
            VadDetector::silero_only(Arc::clone(vad)),
            BargeInMonitorConfig {
                duplex_cfg: cfg.duplex.clone(),
                builtin_speaker_active,
                speaking_flag: self.voice.audio.speaking_flag(),
                is_blocked,
                level_path: self.voice.audio.level_path().to_path_buf(),
                wav_path,
                tts_cancel,
                outer_cancel,
            },
            move || {
                let gen = ui.interruption_listening(ui_trigger, generation);
                triggered_ui_gen_cb.store(gen, Ordering::SeqCst);
            },
        );
        Some(ActiveBargeIn {
            monitor,
            triggered_ui_gen,
            wake_pause,
        })
    }

    pub(crate) async fn finish_barge_in(
        active: Option<ActiveBargeIn>,
        ui: &UiStatePublisher,
    ) -> Option<BargeInCapture> {
        let active = active?;
        let ActiveBargeIn {
            monitor,
            triggered_ui_gen,
            wake_pause,
        } = active;
        match monitor.finish_session().await {
            Ok(BargeInSessionOutcome::Interrupted(SpeechCapture {
                wav_path,
                duration_ms,
                speech_duration_ms,
                pcm,
                continuation,
            })) => {
                if let Some(cont) = continuation {
                    stash_barge_in_continuation(
                        wav_path.clone(),
                        StashedBargeInContinuation {
                            pcm,
                            speech_duration_ms,
                            continuation: cont,
                            _wake_pause: wake_pause,
                        },
                    )
                    .await;
                } else {
                    drop(wake_pause);
                }
                Some(BargeInCapture {
                    wav_path,
                    duration_ms,
                    ui_gen: triggered_ui_gen.load(Ordering::SeqCst),
                })
            }
            Ok(BargeInSessionOutcome::CompletedNormally | BargeInSessionOutcome::Cancelled) => {
                drop(wake_pause);
                // If `on_triggered()` already flipped UI to `Listening` before Phase 2 ended on
                // EOF/cancel/stall, cleanly restore `Idle` iff no newer PTT/Cancel took over!
                let gen = triggered_ui_gen.load(Ordering::SeqCst);
                if gen != 0 {
                    ui.transition_to_idle_if_gen(gen);
                }
                None
            }
            Err(err) => {
                drop(wake_pause);
                warn!(error = %err, "Speaking-time voice barge-in monitor error");
                let gen = triggered_ui_gen.load(Ordering::SeqCst);
                if gen != 0 {
                    ui.transition_to_idle_if_gen(gen);
                }
                None
            }
        }
    }

    pub(crate) async fn speak_with_barge_in(
        self: &Arc<Self>,
        text: &str,
        duplex_enabled: bool,
        ui_trigger: UiTriggerMode,
        generation: u64,
        burst_cancel: &CancellationToken,
    ) -> (Option<SpeakOutcome>, Option<BargeInCapture>) {
        let tts_cancel = burst_cancel.child_token();
        let barge_in = self.maybe_arm_barge_in(
            duplex_enabled,
            ui_trigger,
            generation,
            tts_cancel.clone(),
            burst_cancel.clone(),
        );
        let outcome = self.speak_single(text, tts_cancel).await;
        let capture = Self::finish_barge_in(barge_in, &self.ui.publisher).await;
        (outcome, capture)
    }

    pub(crate) async fn release_wake_submap(&self) {
        self.voice.wake_hold.release().await;
    }

    /// Queue behind the current owner *before* waiting for capture teardown.
    /// Its cancellation cleanup may still write history, play audio or
    /// publish a result. Clear that state only once the owner has exited.
    /// A spoken reset already owns the gate and takes the shorter path.
    pub(crate) async fn handle_new_topic(&self) -> IpcResponse {
        let _pause = self.voice.wake.pause_detection();
        let (_turn, _) = tokio::join!(
            biased;
            self.brain.turn_mutex.lock(),
            self.stop_foreground(false),
        );
        self.reset_conversation_thread().await;
        self.ui.publisher.set_idle_if_active();
        IpcResponse::Ok {
            message: "Started a new conversation topic.".into(),
        }
    }

    pub(crate) async fn handle_cancel(&self) -> IpcResponse {
        self.stop_foreground(true).await
    }

    async fn stop_foreground(&self, announce: bool) -> IpcResponse {
        // Immediately abort any in-flight post-wake command capture so Escape stops wake
        // listening right away and prevents raced BareWake/SegmentReady dispatch.
        self.voice.wake.cancel_active_capture();
        // A backend abort can wait for the audio subprocess. Signal any queued
        // or executing request first, then check again after the PTT handoff.
        let stopped_launch = self.ui.registry.cancel_starting_jobs();
        let interrupted_before_abort = self.cancel_active_turn();
        let cleared_approval = self.dismiss_active_overlay();
        let dismissed_result = self.ui.publisher.clear_result();
        let dismissed_note = self.revoke_note_list();
        let dismissed_memory = self.revoke_memory_review(None);
        let aborted_recording = self.voice.ptt.abort_for_cancel(self).await;
        if aborted_recording {
            self.voice.wake.set_paused(false);
        }
        let aborted_wake = self.voice.wake_hold.release_returning_was_active().await;
        self.clear_live_prewarm();
        let interrupted_turn = self.cancel_active_turn() || interrupted_before_abort;
        self.clear_local_offers();
        close_all_stashed_barge_in_continuations().await;
        let cancelled_browser = self.cancel_active_browser_ops();
        let dismissed_overlay = self.dismiss_active_overlay() || cleared_approval || stopped_launch;
        self.voice.audio.reset_audio_level();
        self.ui.publisher.clear_awaiting_followup_if_set();
        self.voice.submap.force_reset().await;
        self.voice.ducker.force_restore().await;
        if announce {
            if aborted_recording
                || aborted_wake
                || interrupted_turn
                || cancelled_browser
                || dismissed_overlay
                || dismissed_note
                || dismissed_result
                || dismissed_memory
            {
                self.voice.audio.spawn_chime(ChimeKind::Cancel);
                self.ui.publisher.set_cancelled(Some("Cancelled."));
            } else {
                self.ui.publisher.set_idle_if_active();
            }
            self.notify_status("Cancelled");
        }

        let message = if aborted_recording && (interrupted_turn || cancelled_browser) {
            "Cancelled active recording and speech/turn.".to_string()
        } else if aborted_recording {
            "Cancelled active recording.".to_string()
        } else if aborted_wake {
            "Cancelled active wake listening.".to_string()
        } else if interrupted_turn {
            "Cancelled active speech/turn.".to_string()
        } else if cancelled_browser {
            "Cancelled active browser operation.".to_string()
        } else if dismissed_memory {
            "Discarded the one-time memory review.".to_string()
        } else if dismissed_note {
            "Discarded the pending note excerpt.".to_string()
        } else if stopped_launch {
            "Stopped a pending job launch.".to_string()
        } else if dismissed_overlay {
            "Dismissed active approval overlay.".to_string()
        } else {
            "Nothing active to cancel.".to_string()
        };
        IpcResponse::Ok { message }
    }

    pub(crate) async fn handle_ptt_start(self: Arc<Self>) -> IpcResponse {
        let notify_state = Arc::clone(&self);
        let res = self
            .voice
            .ptt
            .start_hold(
                self.as_ref(),
                || {
                    self.cancel_active_turn();
                },
                |paused| self.voice.wake.set_paused(paused),
                move || {
                    if notify_state.config_snapshot().runtime.mode == RuntimeMode::Cloud {
                        notify_state.spawn_live_prewarm(TriggerMode::Ptt);
                    }
                    notify_state.voice.audio.set_capture_level_armed(true);
                    notify_state.ui.publisher.set_manual_listening(
                        UiTriggerMode::Ptt,
                        notify_state.voice.audio.ptt_deadline_ms(),
                    );
                    notify_state.notify_status("Listening...");
                },
            )
            .await;

        match res {
            Ok(PttStartOutcome::StartedImmediate) => {
                let _capture = self.voice.ptt.lock_for_change().await;
                if !self.voice.audio.is_ptt_active() {
                    return IpcResponse::Ok {
                        message: "Recording has ended.".into(),
                    };
                }
                if self.config_snapshot().runtime.mode == RuntimeMode::Cloud {
                    self.spawn_live_prewarm(TriggerMode::Ptt);
                } else {
                    self.voice.asr.spawn_prewarm();
                    self.spawn_tts_prewarm();
                }
                // Release any lingering wake submap + duck lease AFTER PTT acquired its own duck
                // lease so ref-count transitions 1 -> 2 -> 1 (zero flapping, zero leaked ref-count).
                self.release_wake_submap().await;
                self.voice.audio.set_capture_level_armed(true);
                self.ui
                    .publisher
                    .set_manual_listening(UiTriggerMode::Ptt, self.voice.audio.ptt_deadline_ms());
                self.notify_status("Listening...");
                IpcResponse::Ok {
                    message: "Push-to-talk started.".to_string(),
                }
            }
            Ok(PttStartOutcome::StartedDeferred) => {
                if self.config_snapshot().runtime.mode != RuntimeMode::Cloud {
                    self.voice.asr.spawn_prewarm();
                    self.spawn_tts_prewarm();
                }
                self.release_wake_submap().await;
                IpcResponse::Ok {
                    message: "Push-to-talk started.".to_string(),
                }
            }
            Ok(PttStartOutcome::AlreadyActive) => {
                self.release_wake_submap().await;
                IpcResponse::Ok {
                    message: "Already listening.".to_string(),
                }
            }
            Err(err) => {
                self.release_wake_submap().await;
                IpcResponse::Error {
                    message: format!("failed to start push-to-talk: {err}"),
                }
            }
        }
    }

    pub(crate) async fn handle_ptt_stop(self: Arc<Self>) -> IpcResponse {
        match self
            .voice
            .ptt
            .stop_hold(self.as_ref(), |guard, timing, focus| {
                (self.begin_voice_turn(guard.take(), timing), focus)
            })
            .await
        {
            Ok(PttStopAction::Discarded(message)) => IpcResponse::Ok { message },
            Ok(PttStopAction::NotActive) => IpcResponse::Ok {
                message: "Push-to-talk is not active.".to_string(),
            },
            Ok(PttStopAction::IgnoredToggleActive) => IpcResponse::Ok {
                message: "Ignored ptt-stop during toggle-listen session.".to_string(),
            },
            Ok(PttStopAction::TooShort { duration_ms }) => {
                self.clear_live_prewarm();
                self.clear_local_offers();
                self.voice.wake.set_paused(false);
                self.ui.publisher.set_idle_if_active();
                debug!(
                    duration_ms,
                    min_ms = self.config_snapshot().audio.min_ptt_duration_ms,
                    "Silently discarded short push-to-talk capture"
                );
                IpcResponse::Ok {
                    message: format!("Discarded short capture ({duration_ms}ms)."),
                }
            }
            Ok(PttStopAction::Recorded(recording, duck_lease, pending)) => {
                self.transcribe_and_run_ptt(pending, recording, UiTriggerMode::Ptt, duck_lease)
                    .await
            }
            Err(err) => {
                self.clear_live_prewarm();
                self.voice.wake.set_paused(false);
                self.clear_local_offers();
                if let orca::audio::AudioError::PttLimit(_) = &err {
                    self.ui.publisher.set_error(&err.to_string());
                } else {
                    self.ui.publisher.set_idle_if_active();
                }
                IpcResponse::Error {
                    message: format!("failed to stop push-to-talk: {err}"),
                }
            }
        }
    }

    pub(crate) async fn handle_ptt_toggle(self: Arc<Self>) -> IpcResponse {
        match self
            .voice
            .ptt
            .toggle(
                self.as_ref(),
                || {
                    self.cancel_active_turn();
                },
                |paused| self.voice.wake.set_paused(paused),
                |guard, timing, focus| (self.begin_voice_turn(guard.take(), timing), focus),
            )
            .await
        {
            Ok(PttToggleAction::Discarded(message)) => IpcResponse::Ok { message },
            Ok(PttToggleAction::Started) => {
                let _capture = self.voice.ptt.lock_for_change().await;
                if !self.voice.audio.is_ptt_active() {
                    return IpcResponse::Ok {
                        message: "Recording has ended.".into(),
                    };
                }
                if self.config_snapshot().runtime.mode == RuntimeMode::Cloud {
                    self.spawn_live_prewarm(TriggerMode::Ptt);
                } else {
                    self.voice.asr.spawn_prewarm();
                    self.spawn_tts_prewarm();
                }
                // Release any lingering wake submap + duck lease AFTER Toggle acquired its own
                // duck lease so ref-count transitions 1 -> 2 -> 1 (zero flapping, zero leak).
                self.release_wake_submap().await;
                self.voice.audio.set_capture_level_armed(true);
                self.ui.publisher.set_manual_listening(
                    UiTriggerMode::Toggle,
                    self.voice.audio.ptt_deadline_ms(),
                );
                self.notify_status("Listening...");
                IpcResponse::Ok {
                    message: "Listening started (toggle).".to_string(),
                }
            }
            Ok(PttToggleAction::TooShort { duration_ms }) => {
                self.clear_live_prewarm();
                self.clear_local_offers();
                self.release_wake_submap().await;
                self.voice.wake.set_paused(false);
                self.ui.publisher.set_idle_if_active();
                debug!(
                    duration_ms,
                    min_ms = self.config_snapshot().audio.min_ptt_duration_ms,
                    "Silently discarded short toggle-listen capture"
                );
                IpcResponse::Ok {
                    message: format!("Discarded short capture ({duration_ms}ms)."),
                }
            }
            Ok(PttToggleAction::Recorded(recording, duck_lease, pending)) => {
                self.release_wake_submap().await;
                self.transcribe_and_run_ptt(pending, recording, UiTriggerMode::Toggle, duck_lease)
                    .await
            }
            Err(err) => {
                self.clear_live_prewarm();
                self.release_wake_submap().await;
                self.voice.wake.set_paused(false);
                self.clear_local_offers();
                if let orca::audio::AudioError::PttLimit(_) = &err {
                    self.ui.publisher.set_error(&err.to_string());
                } else {
                    self.ui.publisher.set_idle_if_active();
                }
                IpcResponse::Error {
                    message: format!("failed to toggle push-to-talk: {err}"),
                }
            }
        }
    }

    async fn transcribe_and_run_ptt(
        self: Arc<Self>,
        (pending, focus): (Arc<VoiceTurn>, FocusTarget),
        recording: PttRecording,
        ui_trigger: UiTriggerMode,
        mut duck_lease: Option<AudioDuckLease>,
    ) -> IpcResponse {
        if self.config_snapshot().runtime.mode == RuntimeMode::Cloud {
            let wav_for_pcm = recording.wav_path().to_owned();
            let initial_pcm =
                tokio::task::spawn_blocking(move || read_wav_pcm_16k_bounded(&wav_for_pcm))
                    .await
                    .unwrap_or_default();
            if !self.voice.ptt.is_active() {
                self.voice.wake.set_paused(false);
            }
            if pending.cancel.is_cancelled() || self.shutdown.is_cancelled() {
                return IpcResponse::Ok {
                    message: "Cancelled.".into(),
                };
            }
            if initial_pcm.is_empty() {
                self.clear_live_prewarm();
                self.ui.publisher.set_idle_if_active();
                return IpcResponse::Ok {
                    message: "No audio captured.".into(),
                };
            }
            let single_turn = !self.is_conversation_mode();
            if single_turn {
                if let CloudLiveAttempt::Handled(outcome) = self
                    .try_run_cloud_live_session(
                        CloudLiveLaunchReq {
                            focus: focus.clone(),
                            pending: Arc::clone(&pending),
                            trigger_mode: TriggerMode::Ptt,
                            ui_trigger,
                            wake_score: None,
                            initial_pcm,
                            single_turn: true,
                            cancel_epoch: None,
                            on_setup_complete: None,
                        },
                        &mut duck_lease,
                    )
                    .await
                {
                    drop(duck_lease);
                    return IpcResponse::Ok {
                        message: format!("Cloud Live turn finished ({outcome:?})."),
                    };
                }
            } else {
                let (setup_tx, setup_rx) = oneshot::channel();
                let (fallback_tx, fallback_rx) = oneshot::channel::<Option<AudioDuckLease>>();
                let state_bg = Arc::clone(&self);
                let mut lease_bg = duck_lease.take();
                let pending_bg = Arc::clone(&pending);
                let focus_bg = focus.clone();
                tokio::spawn(async move {
                    let attempt = state_bg
                        .try_run_cloud_live_session(
                            CloudLiveLaunchReq {
                                focus: focus_bg,
                                pending: pending_bg,
                                trigger_mode: TriggerMode::Ptt,
                                ui_trigger,
                                wake_score: None,
                                initial_pcm,
                                single_turn: false,
                                cancel_epoch: None,
                                on_setup_complete: Some(setup_tx),
                            },
                            &mut lease_bg,
                        )
                        .await;
                    if matches!(attempt, CloudLiveAttempt::Fallback) {
                        let _ = fallback_tx.send(lease_bg);
                    }
                });
                tokio::select! {
                    biased;
                    Ok(()) = setup_rx => {
                        return IpcResponse::Ok {
                            message: "Cloud Live voice session active.".to_string(),
                        };
                    }
                    Ok(returned_lease) = fallback_rx => {
                        duck_lease = returned_lease;
                    }
                    else => {
                        return IpcResponse::Ok {
                            message: "Cloud Live session ended.".to_string(),
                        };
                    }
                }
            }
        }

        if pending.cancel.is_cancelled() || self.shutdown.is_cancelled() {
            if !self.voice.ptt.is_active() {
                self.voice.wake.set_paused(false);
            }
            return IpcResponse::Ok {
                message: "Cancelled.".into(),
            };
        }
        self.ui.publisher.set_transcribing(ui_trigger);
        self.notify_status("Transcribing...");
        pending.timing.mark(Stage::AsrStart);
        let asr_res = tokio::select! {
            biased;
            _ = pending.cancel.cancelled() => None,
            _ = self.shutdown.cancelled() => None,
            result = self.voice.asr.transcribe(recording.wav_path()) => Some(result),
        };
        pending.timing.mark(Stage::AsrEnd);
        let duration_ms = recording.duration_ms;
        drop(recording);
        if !self.voice.ptt.is_active() {
            self.voice.wake.set_paused(false);
        }
        let Some(asr_res) = asr_res.filter(|_| !pending.cancel.is_cancelled()) else {
            return IpcResponse::Ok {
                message: "Cancelled.".into(),
            };
        };

        // A deliberate recording which failed to transcribe is an
        // intervening turn. A subsequent number must not finish an old
        // timer or choose a file. Short key taps were filtered earlier.
        if asr_res.as_ref().map_or_else(AsrError::is_no_speech, |r| {
            r.transcript_raw.trim().is_empty()
        }) {
            drop(duck_lease);
            self.clear_local_offers();
            let message = orca::ui_state::MISSED_SPEECH;
            self.ui.publisher.set_error(message);
            self.notify_status(message);
            return IpcResponse::Ok {
                message: format!("No speech detected. {message}"),
            };
        }
        if asr_res.is_err() {
            self.clear_local_offers();
        }
        match asr_res {
            Ok(AsrResult {
                transcript_raw,
                latency_asr_ms,
                audio_duration_ms,
            }) => {
                let dur = audio_duration_ms.or(Some(duration_ms));
                let turn = self
                    .run_turn_and_duplex_followups_returning_first(
                        TurnInput {
                            selected_routine: None,
                            focus,
                            trigger_mode: TriggerMode::Ptt,
                            ui_trigger,
                            wake_score: None,
                            transcript_raw,
                            latency_asr_ms: Some(latency_asr_ms),
                            audio_duration_ms: dur,
                            speak: true,
                            duplex_enabled: true,
                        },
                        duck_lease,
                        Some(pending),
                    )
                    .await;
                IpcResponse::Turn(Box::new(turn))
            }
            Err(err @ (AsrError::RecordingTooLong | AsrError::IncompleteTranscript)) => {
                drop(duck_lease);
                let message = err.to_string();
                self.voice.audio.play_chime(ChimeKind::Error).await;
                self.ui.publisher.set_error(&message);
                self.notify_status(&message);
                IpcResponse::Error { message }
            }
            Err(err) => {
                drop(duck_lease);
                self.voice.audio.play_chime(ChimeKind::Error).await;
                self.ui
                    .publisher
                    .set_error(&format!("Transcription failed: {err}"));
                self.notify_status("Transcription failed");
                IpcResponse::Error {
                    message: format!("ASR failed: {err}"),
                }
            }
        }
    }

    pub(crate) async fn handle_wake_detected(
        self: &Arc<Self>,
        wake_score: f64,
        model_used: &str,
        cancel_epoch: u64,
    ) -> bool {
        // No detector score is permission to interrupt a task, dismiss
        // an approval, or speak over a reply. Conversation mode owns
        // voice interruption while a reply is playing.
        let watchdog_timeout = Duration::from_millis(
            self.config_snapshot()
                .wake
                .max_command_ms
                .saturating_add(12_000),
        );
        let st_timeout = Arc::clone(self);
        let acquired = self
            .voice
            .wake_hold
            .acquire_with_watchdog_if(
                &self.voice.submap,
                &self.voice.ducker,
                watchdog_timeout,
                || {
                    !self.should_abort_bare_wake(cancel_epoch)
                        && self
                            .brain
                            .active_turn
                            .lock()
                            .is_ok_and(|slot| slot.is_none())
                },
                move || {
                    if !st_timeout.voice.ptt.is_active() {
                        st_timeout.voice.audio.reset_audio_level();
                        st_timeout.ui.publisher.clear_wake_capture();
                    }
                },
            )
            .await;
        if !acquired {
            debug!(
                ptt_active = self.voice.ptt.is_active(),
                wake_enabled = self.voice.wake.is_enabled(),
                "Ignoring stale or raced wake detection"
            );
            return false;
        }
        if self.voice.wake.full_assistant()
            && self.config_snapshot().runtime.mode == RuntimeMode::Cloud
        {
            // A detector hit is provisional for locally verified phrases.
            // Avoid opening a provider session until verification succeeds.
            if !self.voice.wake.verifies_phrase() {
                self.spawn_live_prewarm(TriggerMode::WakeWord);
            }
        } else {
            self.voice.asr.spawn_prewarm();
            self.spawn_tts_prewarm();
        }
        info!(
            score = wake_score,
            model = %model_used,
            "Wake word detected"
        );
        // The previous check included an await. A newer active request
        // must keep its indicator even if it arrived during that await.
        let admitted = {
            let slot = self
                .brain
                .active_turn
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if slot.is_none() && !self.should_abort_bare_wake(cancel_epoch) {
                self.ui.publisher.set_listening(UiTriggerMode::Wake);
                true
            } else {
                false
            }
        };
        if !admitted {
            self.release_wake_submap().await;
            return false;
        }
        self.notify_status("Listening...");
        let audio = Arc::clone(&self.voice.audio);
        tokio::spawn(async move {
            audio.play_chime(ChimeKind::WakeStart).await;
        });
        true
    }

    /// Returns `true` when bare-wake prompt / follow-up capture must abort cleanly before ducking
    /// media or speaking `"Okay, I'm listening — what should I do?"` (PTT active, daemon shutting
    /// down, wake capture cancelled via Escape/epoch bump, or a blocking/approval overlay active).
    pub(crate) fn should_abort_bare_wake(&self, cancel_epoch: u64) -> bool {
        self.voice.ptt.is_active()
            || !self.voice.wake.is_enabled()
            || self.shutdown.is_cancelled()
            || self.voice.wake.current_cancel_epoch() != cancel_epoch
            || self.ui.registry.snapshot().0.is_some()
    }

    pub(crate) async fn handle_bare_wake(
        self: Arc<Self>,
        wake_score: f64,
        model_used: String,
        cancel_epoch: u64,
    ) {
        if self.should_abort_bare_wake(cancel_epoch) {
            self.release_wake_submap().await;
            if !self.voice.ptt.is_active() {
                self.voice.audio.reset_audio_level();
                self.ui.publisher.clear_wake_capture();
            }
            return;
        }
        self.spawn_tts_prewarm();
        let duck_lease = Some(
            self.voice
                .wake_hold
                .take_duck_lease_and_release_submap(&self.voice.ducker)
                .await,
        );
        self.handle_bare_wake_with_lease(wake_score, model_used, duck_lease, cancel_epoch)
            .await;
    }

    pub(crate) async fn handle_bare_wake_with_lease(
        self: Arc<Self>,
        wake_score: f64,
        model_used: String,
        mut duck_lease: Option<AudioDuckLease>,
        cancel_epoch: u64,
    ) {
        if self.should_abort_bare_wake(cancel_epoch) {
            drop(duck_lease);
            if !self.voice.ptt.is_active() {
                self.voice.audio.reset_audio_level();
                self.ui.publisher.clear_wake_capture();
            }
            return;
        }
        let Some(active_turn_guard) = self.begin_wake_turn(cancel_epoch) else {
            self.ui.publisher.clear_wake_capture();
            return;
        };
        if self.voice.wake.full_assistant()
            && self.config_snapshot().runtime.mode == RuntimeMode::Cloud
        {
            if let CloudLiveAttempt::Handled(_) = self
                .try_run_cloud_live_session(
                    CloudLiveLaunchReq {
                        focus: FocusTarget::capture().await,
                        pending: Arc::clone(&active_turn_guard),
                        trigger_mode: TriggerMode::WakeWord,
                        ui_trigger: UiTriggerMode::Wake,
                        wake_score: Some(wake_score),
                        initial_pcm: Vec::new(),
                        single_turn: !self.is_conversation_mode(),
                        cancel_epoch: Some(cancel_epoch),
                        on_setup_complete: None,
                    },
                    &mut duck_lease,
                )
                .await
            {
                drop(duck_lease);
                return;
            }
        }
        self.spawn_tts_prewarm();

        let gate = self.brain.turn_mutex.lock().await;
        if active_turn_guard.cancel.is_cancelled() || self.should_abort_bare_wake(cancel_epoch) {
            drop(duck_lease);
            if !self.voice.ptt.is_active() {
                self.voice.audio.reset_audio_level();
                self.ui.publisher.clear_wake_capture();
            }
            return;
        }

        let focus = if self.voice.wake.full_assistant() {
            FocusTarget::capture().await
        } else {
            FocusTarget::default()
        };
        let bare_cancel = active_turn_guard.cancel.clone();
        let Some(capture) =
            ConversationGuard::register(&self.voice.live_conversation, &bare_cancel, None)
        else {
            return;
        };
        let wake_pause = WakeDuplexPauseGuard::new(&self);

        info!(
            score = wake_score,
            model = %model_used,
            "Bare wake phrase detected; speaking local prompt and opening follow-up capture"
        );
        let prompt_gen = self
            .ui
            .publisher
            .begin_turn(UiTriggerMode::Wake, "Hey Orca");
        let speaking_submap = self.voice.submap.enter().await;
        if bare_cancel.is_cancelled()
            || self.shutdown.is_cancelled()
            || self.voice.ptt.is_active()
            || self.voice.wake.current_cancel_epoch() != cancel_epoch
            || self.ui.registry.snapshot().0.is_some()
        {
            speaking_submap.release().await;
            drop(wake_pause);
            drop(duck_lease);
            self.ui.publisher.transition_to_idle_if_gen(prompt_gen);
            return;
        }

        self.ui.publisher.set_speaking(
            prompt_gen,
            SpeakingUpdate {
                reply: Some(BARE_WAKE_PROMPT),
                route: Some(UiRoute::T0Fixed),
                tool_name: Some("bare_wake"),
                ..Default::default()
            },
        );
        self.notify_status(BARE_WAKE_PROMPT);
        let _ = speak_text(
            Arc::clone(&self.voice.tts),
            Arc::clone(&self.voice.audio),
            BARE_WAKE_PROMPT,
            bare_cancel.clone(),
        )
        .await;
        speaking_submap.release().await;

        let cfg = self.config_snapshot();
        let decay_ms = cfg.duplex.post_tts_decay_ms.min(200);
        if decay_ms > 0 && !bare_cancel.is_cancelled() && !self.shutdown.is_cancelled() {
            tokio::select! {
                biased;
                _ = bare_cancel.cancelled() => {}
                _ = self.shutdown.cancelled() => {}
                _ = tokio::time::sleep(Duration::from_millis(decay_ms)) => {}
            }
        }

        if bare_cancel.is_cancelled()
            || self.shutdown.is_cancelled()
            || self.voice.ptt.is_active()
            || self.voice.wake.current_cancel_epoch() != cancel_epoch
            || self.ui.registry.snapshot().0.is_some()
        {
            drop(wake_pause);
            drop(duck_lease);
            self.ui.publisher.transition_to_idle_if_gen(prompt_gen);
            return;
        }

        let awaiting_guard = AwaitingFollowupGuard::new(
            &self.voice.awaiting_followup,
            Arc::clone(&self.ui.publisher),
        );
        let followup_submap = self.voice.submap.enter().await;
        if bare_cancel.is_cancelled()
            || self.shutdown.is_cancelled()
            || self.voice.ptt.is_active()
            || self.voice.wake.current_cancel_epoch() != cancel_epoch
            || self.ui.registry.snapshot().0.is_some()
        {
            followup_submap.release().await;
            drop(awaiting_guard);
            drop(wake_pause);
            drop(duck_lease);
            self.ui.publisher.transition_to_idle_if_gen(prompt_gen);
            return;
        }

        if !duck_lease.as_ref().is_some_and(AudioDuckLease::is_live) {
            duck_lease = Some(self.voice.ducker.acquire());
        }

        let followup_gen = self
            .ui
            .publisher
            .set_followup_listening(UiTriggerMode::Wake);
        awaiting_guard.set_ui_gen(followup_gen);

        active_turn_guard.timing.mark(Stage::CaptureStart);
        let wav_path = next_duplex_wav_path(&cfg.audio, "bare_wake");
        let capture_res = capture_followup_session(
            &cfg.audio,
            &cfg.duplex,
            self.voice.vad_session.clone(),
            self.voice.audio.level_path().to_path_buf(),
            wav_path,
            bare_cancel.clone(),
        )
        .await;

        if !matches!(capture_res, Ok(FollowupSessionCapture::Speech(_))) {
            active_turn_guard.timing.mark(Stage::CaptureStopped);
        }
        match capture_res {
            Ok(FollowupSessionCapture::Speech(cap)) => {
                let extra_abort = || {
                    self.voice.ptt.is_active()
                        || self.voice.wake.current_cancel_epoch() != cancel_epoch
                };
                let resolved = self
                    .resolve_live_capture_transcript(LiveTranscriptResolveReq {
                        timing: active_turn_guard.timing,
                        ui_trigger: UiTriggerMode::Wake,
                        capture_ui_gen: followup_gen,
                        initial_wav: cap.wav_path,
                        initial_duration_ms: cap.duration_ms,
                        initial_speech_ms: cap.speech_duration_ms,
                        initial_pcm: cap.pcm,
                        continuation: cap.continuation,
                        initial_extensions_used: 0,
                        transcript_prefix: None,
                        cancel: &bare_cancel,
                        extra_abort: &extra_abort,
                    })
                    .await;

                followup_submap.release().await;

                match resolved {
                    LiveTranscriptOutcome::Transcript {
                        transcript,
                        latency_asr_ms,
                        audio_duration_ms,
                        transcribing_gen,
                    } if !transcript.trim().is_empty() && !is_bare_wake_transcript(&transcript) => {
                        awaiting_guard.disarm_idle_on_drop();
                        drop(awaiting_guard);
                        drop(wake_pause);
                        drop(capture);
                        drop(gate);
                        let _ = transcribing_gen;
                        self.run_turn_and_duplex_followups(
                            TurnInput {
                                selected_routine: None,
                                focus,
                                trigger_mode: TriggerMode::WakeWord,
                                ui_trigger: UiTriggerMode::Wake,
                                wake_score: Some(wake_score),
                                transcript_raw: transcript,
                                latency_asr_ms: Some(latency_asr_ms),
                                audio_duration_ms,
                                speak: true,
                                duplex_enabled: self.voice.wake.full_assistant(),
                            },
                            None,
                            duck_lease,
                            active_turn_guard,
                        )
                        .await;
                    }
                    LiveTranscriptOutcome::Transcript {
                        transcribing_gen, ..
                    } => {
                        debug!("Bare-wake follow-up produced empty or bare-wake transcript; returning to Idle");
                        awaiting_guard.disarm_idle_on_drop();
                        drop(awaiting_guard);
                        drop(wake_pause);
                        drop(duck_lease);
                        self.ui
                            .publisher
                            .transition_to_idle_if_gen(transcribing_gen);
                    }
                    LiveTranscriptOutcome::EmptyOrNoSpeech { last_ui_gen } => {
                        debug!("Bare-wake follow-up audio had no speech; returning to Idle");
                        awaiting_guard.disarm_idle_on_drop();
                        drop(awaiting_guard);
                        drop(wake_pause);
                        drop(duck_lease);
                        if last_ui_gen != 0 {
                            self.ui.publisher.transition_to_idle_if_gen(last_ui_gen);
                        }
                    }
                    LiveTranscriptOutcome::Cancelled { last_ui_gen } => {
                        awaiting_guard.disarm_idle_on_drop();
                        drop(awaiting_guard);
                        drop(wake_pause);
                        drop(duck_lease);
                        if last_ui_gen != 0 {
                            self.ui.publisher.transition_to_idle_if_gen(last_ui_gen);
                        }
                    }
                    LiveTranscriptOutcome::Error { err, last_ui_gen } => {
                        warn!(error = %err, "Bare-wake follow-up ASR failed");
                        awaiting_guard.disarm_idle_on_drop();
                        drop(awaiting_guard);
                        drop(wake_pause);
                        drop(duck_lease);
                        if last_ui_gen != 0 {
                            self.ui.publisher.transition_to_idle_if_gen(last_ui_gen);
                        }
                    }
                }
            }
            Ok(FollowupSessionCapture::TimedOut) => {
                followup_submap.release().await;
                debug!("Bare-wake follow-up listening timed out; returning to Idle");
                drop(awaiting_guard);
                drop(wake_pause);
                drop(duck_lease);
            }
            Ok(FollowupSessionCapture::Cancelled) => {
                followup_submap.release().await;
                debug!("Bare-wake follow-up listening cancelled");
                drop(awaiting_guard);
                drop(wake_pause);
                drop(duck_lease);
            }
            Err(err) => {
                followup_submap.release().await;
                warn!(error = %err, "Bare-wake follow-up audio capture failed");
                drop(awaiting_guard);
                drop(wake_pause);
                drop(duck_lease);
            }
        }
    }

    /// Runs ASR on a soft-endpointed capture while keeping `LiveMicContinuation` open so:
    /// - **Case A:** If the user already resumed speaking during ASR, zero syllables are lost;
    ///   recording completes to the next acoustic endpoint and re-transcribes combined PCM.
    /// - **Case B:** If the transcript is semantically incomplete (`HeuristicTurnCompleteness`),
    ///   UI stays in `Listening` while waiting up to `extra_wait_ms` on the already-open mic stream.
    /// - **Case C:** If complete and user is silent, the live mic closes immediately (`0 ms` added latency).
    async fn resolve_live_capture_transcript(
        &self,
        req: LiveTranscriptResolveReq<'_>,
    ) -> LiveTranscriptOutcome {
        let timing = req.timing;
        let live = req.continuation.is_some();
        if !live {
            timing.mark(Stage::CaptureStopped);
        }
        let result = self.resolve_transcript_with_continuation(req).await;
        if live {
            timing.mark(Stage::CaptureStopped);
        }
        result
    }

    async fn resolve_transcript_with_continuation(
        &self,
        req: LiveTranscriptResolveReq<'_>,
    ) -> LiveTranscriptOutcome {
        let cfg = self.config_snapshot();
        let semantic_enabled = cfg.duplex.semantic_endpointing_enabled;
        let max_extensions = cfg.duplex.effective_semantic_max_extensions();
        let evaluator = HeuristicTurnCompleteness::with_limits(
            cfg.duplex.effective_semantic_extra_wait_ms(),
            max_extensions,
        );

        let mut combined_pcm = req.initial_pcm;
        let mut total_speech_ms = req.initial_speech_ms;
        let mut current_wav = req.initial_wav;
        let mut current_dur_ms = req.initial_duration_ms;
        let mut continuation = req.continuation;
        let mut extensions_used = req.initial_extensions_used;
        let mut current_asr;
        let mut transcribing_gen: u64 = 0;

        let is_aborted = || {
            req.cancel.is_cancelled()
                || self.shutdown.is_cancelled()
                || (req.extra_abort)()
                || self.ui.registry.snapshot().0.is_some()
        };

        loop {
            if is_aborted() {
                let _ = std::fs::remove_file(&current_wav);
                if let Some(cont) = continuation.take() {
                    cont.close().await;
                }
                return LiveTranscriptOutcome::Cancelled {
                    last_ui_gen: if transcribing_gen != 0 {
                        transcribing_gen
                    } else {
                        req.capture_ui_gen
                    },
                };
            }

            if continuation.is_none() && transcribing_gen == 0 {
                transcribing_gen = self.ui.publisher.set_transcribing(req.ui_trigger);
            }

            req.timing.mark(Stage::AsrStart);
            let asr_res = tokio::select! {
                biased;
                _ = req.cancel.cancelled() => None,
                _ = self.shutdown.cancelled() => None,
                res = async {
                    if req.ui_trigger == UiTriggerMode::Wake && !self.voice.wake.full_assistant() {
                        self.voice.asr.local_command_file(&current_wav).await
                    } else {
                        self.voice.asr.transcribe(&current_wav).await
                    }
                } => Some(res),
            };
            req.timing.mark(Stage::AsrEnd);
            let _ = std::fs::remove_file(&current_wav);

            let Some(asr_res) = asr_res else {
                if let Some(cont) = continuation.take() {
                    cont.close().await;
                }
                return LiveTranscriptOutcome::Cancelled {
                    last_ui_gen: if transcribing_gen != 0 {
                        transcribing_gen
                    } else {
                        req.capture_ui_gen
                    },
                };
            };

            if is_aborted() {
                if let Some(cont) = continuation.take() {
                    cont.close().await;
                }
                return LiveTranscriptOutcome::Cancelled {
                    last_ui_gen: if transcribing_gen != 0 {
                        transcribing_gen
                    } else {
                        req.capture_ui_gen
                    },
                };
            }

            // Each resumed utterance replaces the previous hypothesis. The
            // additional speech could retract it, so never reuse an earlier
            // transcript if the combined recording cannot be transcribed.
            current_asr = match asr_res {
                Ok(AsrResult {
                    transcript_raw,
                    latency_asr_ms,
                    audio_duration_ms,
                }) if !transcript_raw.trim().is_empty() => {
                    let dur = audio_duration_ms.or(Some(current_dur_ms));
                    Some((transcript_raw, latency_asr_ms, dur))
                }
                Err(err) if !err.is_no_speech() => {
                    if let Some(cont) = continuation.take() {
                        cont.close().await;
                    }
                    return LiveTranscriptOutcome::Error {
                        err,
                        last_ui_gen: if transcribing_gen != 0 {
                            transcribing_gen
                        } else {
                            req.capture_ui_gen
                        },
                    };
                }
                Ok(_) | Err(_) => {
                    let already_resumed = continuation
                        .as_ref()
                        .is_some_and(LiveMicContinuation::has_resumed_speech);
                    if !(semantic_enabled && already_resumed && extensions_used < max_extensions) {
                        if let Some(cont) = continuation.take() {
                            cont.close().await;
                        }
                        return LiveTranscriptOutcome::EmptyOrNoSpeech {
                            last_ui_gen: if transcribing_gen != 0 {
                                transcribing_gen
                            } else {
                                req.capture_ui_gen
                            },
                        };
                    }
                    None
                }
            };
            let Some(mut cont) = continuation.take() else {
                break;
            };

            if !semantic_enabled || extensions_used >= max_extensions {
                cont.close().await;
                break;
            }

            let already_resumed = cont.has_resumed_speech();
            let current_text = current_asr.as_ref().map_or("", |(t, _, _)| t.as_str());
            let eval_text_owned;
            let eval_text = match (req.transcript_prefix, current_text.is_empty()) {
                (Some(prefix), false) => {
                    eval_text_owned = merge_transcript_segments(prefix, current_text);
                    eval_text_owned.as_str()
                }
                (Some(prefix), true) => prefix,
                (None, _) => current_text,
            };
            let completeness = if eval_text.is_empty() {
                TurnCompleteness::Complete
            } else {
                evaluator.evaluate(eval_text, total_speech_ms, extensions_used)
            };

            let wait_ms = if already_resumed {
                debug!(
                    extensions_used,
                    "Speaker already resumed during ASR; seamlessly extending utterance"
                );
                0
            } else {
                match completeness {
                    TurnCompleteness::Complete => {
                        // Case C: Complete & silent -> drop live mic immediately (0 ms added latency).
                        cont.close().await;
                        break;
                    }
                    TurnCompleteness::Incomplete {
                        extra_wait_ms,
                        reason,
                    } => {
                        debug!(
                            extensions_used,
                            extra_wait_ms,
                            reason,
                            transcript_chars = current_text.chars().count(),
                            "Semantic end-of-turn held mic open for incomplete utterance"
                        );
                        extra_wait_ms
                    }
                }
            };

            match cont.wait_or_finish(wait_ms).await {
                ContinuationOutcome::Resumed {
                    new_pcm,
                    extra_speech_ms,
                    can_continue_more,
                } => {
                    extensions_used = extensions_used.saturating_add(1);
                    combined_pcm.extend_from_slice(&new_pcm);
                    total_speech_ms = total_speech_ms.saturating_add(extra_speech_ms);
                    let next_wav = next_duplex_wav_path(&cfg.audio, "cont");
                    match write_wav_i16_0600(&next_wav, &combined_pcm, CAPTURE_SAMPLE_RATE_HZ) {
                        Ok(next_dur) => {
                            current_wav = next_wav;
                            current_dur_ms = next_dur;
                            if can_continue_more && extensions_used < max_extensions {
                                continuation = Some(cont);
                            } else {
                                cont.close().await;
                            }
                        }
                        Err(err) => {
                            warn!(error = %err, "Merged speech capture failed; discarding incomplete command");
                            cont.close().await;
                            return LiveTranscriptOutcome::Error {
                                err: AsrError::InvalidAudio(
                                    "Could not save complete recording".into(),
                                ),
                                last_ui_gen: if transcribing_gen != 0 {
                                    transcribing_gen
                                } else {
                                    req.capture_ui_gen
                                },
                            };
                        }
                    }
                }
                ContinuationOutcome::NoContinuation => {
                    cont.close().await;
                    break;
                }
                ContinuationOutcome::Cancelled => {
                    cont.close().await;
                    return LiveTranscriptOutcome::Cancelled {
                        last_ui_gen: if transcribing_gen != 0 {
                            transcribing_gen
                        } else {
                            req.capture_ui_gen
                        },
                    };
                }
            }
        }

        match current_asr {
            Some((transcript, latency_asr_ms, audio_duration_ms)) => {
                if transcribing_gen == 0 {
                    transcribing_gen = self.ui.publisher.set_transcribing(req.ui_trigger);
                }
                LiveTranscriptOutcome::Transcript {
                    transcript,
                    latency_asr_ms,
                    audio_duration_ms,
                    transcribing_gen,
                }
            }
            None => LiveTranscriptOutcome::EmptyOrNoSpeech {
                last_ui_gen: if transcribing_gen != 0 {
                    transcribing_gen
                } else {
                    req.capture_ui_gen
                },
            },
        }
    }

    /// Opens a seamless post-wake continuation window when an initial wake-word transcript looks
    /// semantically incomplete (e.g. dangling clause or partial code dictation), merging any
    /// resumed speech before dispatching to the Brain. Discards incomplete or cancelled recordings.
    async fn maybe_extend_wake_transcript(
        self: &Arc<Self>,
        pending: &VoiceTurn,
        initial_transcript: String,
        initial_asr_ms: i64,
        initial_dur_ms: Option<i64>,
        cancel_epoch: u64,
    ) -> Option<(String, i64, Option<i64>)> {
        let cfg = self.config_snapshot();
        if !cfg.duplex.semantic_endpointing_enabled {
            return Some((initial_transcript, initial_asr_ms, initial_dur_ms));
        }
        let max_extensions = cfg.duplex.effective_semantic_max_extensions();
        let evaluator = HeuristicTurnCompleteness::with_limits(
            cfg.duplex.effective_semantic_extra_wait_ms(),
            max_extensions,
        );
        let speech_ms = initial_dur_ms.unwrap_or(0).max(0) as u64;
        let TurnCompleteness::Incomplete {
            extra_wait_ms,
            reason,
        } = evaluator.evaluate(&initial_transcript, speech_ms, 0)
        else {
            return Some((initial_transcript, initial_asr_ms, initial_dur_ms));
        };

        if pending.cancel.is_cancelled() || self.should_abort_bare_wake(cancel_epoch) {
            return None;
        }

        // Serialize mic ownership against any winding-down cancelled turn before opening
        // a continuation PipeWire capture stream (mirroring `handle_bare_wake_with_lease`).
        let gate = self.brain.turn_mutex.lock().await;
        if pending.cancel.is_cancelled() || self.should_abort_bare_wake(cancel_epoch) {
            drop(gate);
            return None;
        }

        debug!(
            extra_wait_ms,
            reason,
            transcript_chars = initial_transcript.chars().count(),
            "Wake command looks semantically incomplete; opening continuation listening window"
        );

        let cont_cancel = pending.cancel.clone();
        let _capture =
            ConversationGuard::register(&self.voice.live_conversation, &cont_cancel, None)?;
        let wake_pause = WakeDuplexPauseGuard::new(self);
        let awaiting_guard = AwaitingFollowupGuard::new(
            &self.voice.awaiting_followup,
            Arc::clone(&self.ui.publisher),
        );
        let cont_submap = self.voice.submap.enter().await;

        if cont_cancel.is_cancelled() || self.should_abort_bare_wake(cancel_epoch) {
            cont_submap.release().await;
            drop(awaiting_guard);
            drop(wake_pause);
            return None;
        }

        let cont_gen = self
            .ui
            .publisher
            .set_followup_listening(UiTriggerMode::Wake);
        awaiting_guard.set_ui_gen(cont_gen);

        let mut cont_duplex = cfg.duplex.clone();
        cont_duplex.followup_listen_timeout_ms = extra_wait_ms;
        pending.timing.mark(Stage::CaptureStart);
        let wav_path = next_duplex_wav_path(&cfg.audio, "wake_cont");
        let capture_res = capture_followup_session(
            &cfg.audio,
            &cont_duplex,
            self.voice.vad_session.clone(),
            self.voice.audio.level_path().to_path_buf(),
            wav_path,
            cont_cancel.clone(),
        )
        .await;

        if !matches!(capture_res, Ok(FollowupSessionCapture::Speech(_))) {
            pending.timing.mark(Stage::CaptureStopped);
        }
        match capture_res {
            Ok(FollowupSessionCapture::Speech(cap)) => {
                let extra_abort = || self.should_abort_bare_wake(cancel_epoch);
                let resolved = self
                    .resolve_live_capture_transcript(LiveTranscriptResolveReq {
                        timing: pending.timing,
                        ui_trigger: UiTriggerMode::Wake,
                        capture_ui_gen: cont_gen,
                        initial_wav: cap.wav_path,
                        initial_duration_ms: cap.duration_ms,
                        initial_speech_ms: cap.speech_duration_ms,
                        initial_pcm: cap.pcm,
                        continuation: cap.continuation,
                        initial_extensions_used: 1,
                        transcript_prefix: Some(&initial_transcript),
                        cancel: &cont_cancel,
                        extra_abort: &extra_abort,
                    })
                    .await;
                cont_submap.release().await;
                awaiting_guard.disarm_idle_on_drop();
                drop(awaiting_guard);
                drop(wake_pause);

                match resolved {
                    LiveTranscriptOutcome::Transcript {
                        transcript,
                        latency_asr_ms,
                        audio_duration_ms,
                        ..
                    } => {
                        let merged = merge_transcript_segments(&initial_transcript, &transcript);
                        let merged_dur = match (initial_dur_ms, audio_duration_ms) {
                            (Some(a), Some(b)) => Some(a.saturating_add(b)),
                            (a, b) => a.or(b),
                        };
                        Some((
                            merged,
                            initial_asr_ms.saturating_add(latency_asr_ms),
                            merged_dur,
                        ))
                    }
                    LiveTranscriptOutcome::Cancelled { last_ui_gen } => {
                        if last_ui_gen != 0 {
                            self.ui.publisher.transition_to_idle_if_gen(last_ui_gen);
                        }
                        None
                    }
                    LiveTranscriptOutcome::EmptyOrNoSpeech { last_ui_gen }
                    | LiveTranscriptOutcome::Error { last_ui_gen, .. } => {
                        if last_ui_gen != 0 {
                            self.ui.publisher.transition_to_idle_if_gen(last_ui_gen);
                        }
                        None
                    }
                }
            }
            Ok(FollowupSessionCapture::TimedOut) => {
                cont_submap.release().await;
                awaiting_guard.disarm_idle_on_drop();
                drop(awaiting_guard);
                drop(wake_pause);
                Some((initial_transcript, initial_asr_ms, initial_dur_ms))
            }
            Ok(FollowupSessionCapture::Cancelled) => {
                cont_submap.release().await;
                drop(awaiting_guard);
                drop(wake_pause);
                None
            }
            Err(err) => {
                cont_submap.release().await;
                drop(awaiting_guard);
                drop(wake_pause);
                warn!(error = %err, "Wake continuation capture failed; discarding incomplete command");
                None
            }
        }
    }

    pub(crate) fn prepare_wake_reply(
        &self,
        pause: orca::wake::WakePause,
        epoch: u64,
    ) -> Option<orca::tts::SpeechPreview> {
        if self.should_abort_bare_wake(epoch)
            || !self.voice.wake.is_enabled()
            || pause.resumed.is_cancelled()
            || (self.voice.wake.full_assistant()
                && self.config_snapshot().runtime.mode == RuntimeMode::Cloud)
            || self.voice.tts.name() != "kokoro"
        {
            return None;
        }
        // The worker owns just the local recognizer and speech engine.
        // It cannot play audio, issue a command, consult a model provider
        // or write to the UI, conversation, ledger or memory.
        let recognizer = self.voice.asr.clone();
        Some(orca::tts::SpeechPreview::start(
            Arc::clone(&self.voice.tts),
            pause.resumed,
            async move {
                let heard = recognizer.local_preview(pause.samples).await?;
                possible_local_sentence(&heard)
            },
        ))
    }

    pub(crate) async fn handle_wake_event(self: Arc<Self>, event: WakeEvent, cancel_epoch: u64) {
        if self.voice.ptt.is_active()
            || self.shutdown.is_cancelled()
            || self.voice.wake.current_cancel_epoch() != cancel_epoch
        {
            self.release_wake_submap().await;
            if !self.voice.ptt.is_active() {
                self.voice.audio.reset_audio_level();
                self.ui.publisher.clear_wake_capture();
            }
            return;
        }
        // Carry the wake duck lease seamlessly across wake submap release -> ASR -> TTS -> follow-up!
        let mut duck_lease = Some(
            self.voice
                .wake_hold
                .take_duck_lease_and_release_submap(&self.voice.ducker)
                .await,
        );
        info!(
            score = event.wake_score,
            duration_ms = event.audio_duration_ms,
            model = %event.model_used,
            "Wake command segment ready"
        );
        if self.should_abort_bare_wake(cancel_epoch) {
            return;
        }
        let Some(pending) = self.begin_wake_turn(cancel_epoch) else {
            self.ui.publisher.clear_wake_capture();
            return;
        };
        pending.timing.mark(Stage::WakeSegmentReady);
        let focus = if self.voice.wake.full_assistant() {
            FocusTarget::capture().await
        } else {
            FocusTarget::default()
        };
        if self.voice.wake.full_assistant()
            && self.config_snapshot().runtime.mode == RuntimeMode::Cloud
        {
            if event.samples.len() > MAX_LIVE_SEED_WAV_SAMPLES
                || event.samples.iter().all(|&s| s == 0)
            {
                self.ui.publisher.clear_wake_capture();
                return;
            }
            let initial_pcm = event.samples.to_vec();
            if let CloudLiveAttempt::Handled(_) = self
                .try_run_cloud_live_session(
                    CloudLiveLaunchReq {
                        focus: focus.clone(),
                        pending: Arc::clone(&pending),
                        trigger_mode: TriggerMode::WakeWord,
                        ui_trigger: UiTriggerMode::Wake,
                        wake_score: Some(event.wake_score),
                        initial_pcm,
                        single_turn: !self.is_conversation_mode(),
                        cancel_epoch: Some(cancel_epoch),
                        on_setup_complete: None,
                    },
                    &mut duck_lease,
                )
                .await
            {
                drop(duck_lease);
                return;
            }
        }
        if pending.cancel.is_cancelled() || self.should_abort_bare_wake(cancel_epoch) {
            return;
        }
        self.ui.publisher.set_transcribing(UiTriggerMode::Wake);
        self.notify_status("Transcribing...");

        pending.timing.mark(Stage::AsrStart);
        let asr_res = tokio::select! {
            biased;
            _ = pending.cancel.cancelled() => None,
            _ = self.shutdown.cancelled() => None,
            result = async {
                if self.voice.wake.full_assistant() {
                    self.voice.asr.transcribe_pcm(Arc::clone(&event.samples), self.voice.audio.ptt_wav_path()).await
                } else {
                    self.voice.asr.local_command(Arc::clone(&event.samples)).await
                }
            } => Some(result),
        };
        pending.timing.mark(Stage::AsrEnd);
        if self.voice.ptt.is_active()
            || self.shutdown.is_cancelled()
            || self.voice.wake.current_cancel_epoch() != cancel_epoch
        {
            drop(duck_lease);
            if !self.voice.ptt.is_active() {
                self.voice.audio.reset_audio_level();
                self.ui.publisher.clear_wake_capture();
            }
            return;
        }
        let Some(asr_res) = asr_res.filter(|_| !pending.cancel.is_cancelled()) else {
            return;
        };
        match asr_res {
            Ok(AsrResult {
                transcript_raw,
                latency_asr_ms,
                audio_duration_ms,
            }) => {
                let dur = audio_duration_ms.or(Some(event.audio_duration_ms));
                if is_bare_wake_transcript(&transcript_raw) {
                    info!(
                        score = event.wake_score,
                        model = %event.model_used,
                        "Wake ASR transcribed bare wake phrase; routing to local bare-wake prompt"
                    );
                    drop(pending);
                    self.handle_bare_wake_with_lease(
                        event.wake_score,
                        event.model_used,
                        duck_lease,
                        cancel_epoch,
                    )
                    .await;
                } else if !transcript_raw.trim().is_empty() {
                    let Some((final_transcript, final_asr_ms, final_dur)) = self
                        .maybe_extend_wake_transcript(
                            &pending,
                            transcript_raw,
                            latency_asr_ms,
                            dur,
                            cancel_epoch,
                        )
                        .await
                    else {
                        drop(duck_lease);
                        return;
                    };
                    self.run_turn_and_duplex_followups(
                        TurnInput {
                            selected_routine: None,
                            focus,
                            trigger_mode: TriggerMode::WakeWord,
                            ui_trigger: UiTriggerMode::Wake,
                            wake_score: Some(event.wake_score),
                            transcript_raw: final_transcript,
                            latency_asr_ms: Some(final_asr_ms),
                            audio_duration_ms: final_dur,
                            speak: true,
                            duplex_enabled: self.voice.wake.full_assistant(),
                        },
                        None,
                        duck_lease,
                        pending,
                    )
                    .await;
                } else {
                    drop(duck_lease);
                    self.clear_local_offers();
                    self.ui.publisher.clear_wake_capture();
                    debug!("Wake-triggered audio had empty transcript");
                }
            }
            Err(err) if err.is_no_speech() => {
                drop(duck_lease);
                self.clear_local_offers();
                self.ui.publisher.clear_wake_capture();
                debug!(error = %err, "Wake-triggered audio had no speech; returning silently to Idle");
            }
            Err(err) => {
                drop(duck_lease);
                self.clear_local_offers();
                warn!(error = %err, "Wake-triggered ASR failed");
                self.ui
                    .publisher
                    .set_error(&format!("Transcription failed: {err}"));
                self.voice.audio.play_chime(ChimeKind::Error).await;
            }
        }
    }

    pub(crate) async fn run_turn_and_duplex_followups_returning_first(
        self: &Arc<Self>,
        input: TurnInput,
        duck_lease: Option<AudioDuckLease>,
        pending: Option<Arc<VoiceTurn>>,
    ) -> TurnRecord {
        // Reserve cancellation ownership before spawning or waiting on the
        // previous turn. Otherwise Stop can only see the outgoing request.
        let duplex = input.duplex_enabled;
        let pending = pending.unwrap_or_else(|| {
            let turn = self.begin_voice_turn(None, TurnTiming::default());
            self.voice.audio.cancel_playback();
            turn
        });
        let cancellation = pending.cancel.clone();
        let trigger_mode = input.trigger_mode;
        let wake_score = input.wake_score;
        let latency_asr_ms = input.latency_asr_ms;
        let audio_duration_ms = input.audio_duration_ms;

        let (tx, rx) = oneshot::channel();
        let state = Arc::clone(self);
        let execute = async move {
            let mut input = input;
            if input.trigger_mode == TriggerMode::CliText && !pending.cancel.is_cancelled() {
                input.focus = input.focus.capture_window().await;
            }
            state
                .run_turn_and_duplex_followups(input, Some(tx), duck_lease, pending)
                .await;
        };
        if duplex {
            tokio::spawn(execute);
        } else {
            execute.await;
        }

        rx.await.unwrap_or_else(|_| TurnRecord {
            id: Uuid::new_v4().to_string(),
            ts_utc: Utc::now().to_rfc3339(),
            session_id: self.session_id.clone(),
            trigger_mode,
            wake_score,
            transcript_raw: String::new(),
            audio_duration_ms,
            active_window_class: None,
            active_window_title: None,
            active_workspace: None,
            open_apps: Vec::new(),
            route: RouteKind::Cancelled,
            matched_rule: None,
            model_id: None,
            thinking_level: None,
            prompt_tokens: None,
            completion_tokens: None,
            tool_calls: Vec::new(),
            reply_text: None,
            error_text: (!cancellation.is_cancelled())
                .then(|| "turn task terminated unexpectedly".to_string()),
            latency_asr_ms,
            latency_route_ms: None,
            latency_exec_ms: None,
            latency_ttfa_ms: None,
            latency_total_ms: None,
            barge_in_interrupted: true,
            user_feedback: None,
            correction_note: None,
            thread_id: None,
            discourse_mode: None,
            decision_json: None,
            decision_ms: None,
        })
    }

    pub(crate) async fn run_turn_and_duplex_followups(
        self: &Arc<Self>,
        input: TurnInput,
        first_turn_tx: Option<oneshot::Sender<TurnRecord>>,
        mut duck_lease: Option<AudioDuckLease>,
        active: Arc<VoiceTurn>,
    ) {
        let trigger_mode = input.trigger_mode;
        let ui_trigger = input.ui_trigger;
        let speak = input.speak;
        let duplex_enabled = input.duplex_enabled;

        let prev_interrupted = active.interrupted;
        let _gate = tokio::select! {
            biased;
            _ = active.cancel.cancelled() => return,
            gate = self.brain.turn_mutex.lock() => gate,
        };
        if active.cancel.is_cancelled() {
            return;
        }
        let burst_cancel = active.cancel.clone();
        let off_epoch = self.voice.conversation_off_epoch.load(Ordering::SeqCst);
        let mut began_in_conversation = self.is_conversation_mode();

        let mut last_exec = self
            .process_single_turn_locked(input, &burst_cancel, prev_interrupted, active.timing)
            .await;

        if let Some(tx) = first_turn_tx {
            let _ = tx.send(last_exec.record.clone());
        }

        if !duplex_enabled || !speak {
            if let Some(cap) = last_exec.barge_in_capture.take() {
                close_stashed_barge_in_continuation(&cap.wav_path).await;
                let _ = std::fs::remove_file(&cap.wav_path);
            }
            return;
        }

        let cfg = self.config_snapshot();
        let max_turns = cfg.duplex.max_continuous_turns;
        let mut turn_streak: u32 = 0;
        let mut barge_in_streak: u32 = 0;

        loop {
            if burst_cancel.is_cancelled() || self.shutdown.is_cancelled() {
                if let Some(cap) = last_exec.barge_in_capture.take() {
                    close_stashed_barge_in_continuation(&cap.wav_path).await;
                    let _ = std::fs::remove_file(&cap.wav_path);
                    if cap.ui_gen != 0 {
                        self.ui.publisher.transition_to_idle_if_gen(cap.ui_gen);
                    }
                }
                break;
            }

            // Priority 1: Live speaking-time voice barge-in already captured the user's
            // interrupting sentence directly from the live `CaptureStream` (and kept the live mic
            // open in `StashedBargeInContinuation` when semantic endpointing is enabled)!
            // NEVER dispatch a hands-free turn over an active modal `ApprovalOverlay`.
            let timing = TurnTiming::default();
            let focus = FocusTarget::capture().await;
            let (resolved_outcome, is_from_barge_in) =
                if let Some(cap) = last_exec.barge_in_capture.take() {
                    if turn_streak >= max_turns || self.ui.registry.snapshot().0.is_some() {
                        close_stashed_barge_in_continuation(&cap.wav_path).await;
                        let _ = std::fs::remove_file(&cap.wav_path);
                        if cap.ui_gen != 0 {
                            self.ui.publisher.transition_to_idle_if_gen(cap.ui_gen);
                        }
                        break;
                    }
                    // Ensure live speaking-time voice barge-in holds a live duck lease even if
                    // the initial spoken turn started from `orca-ctl ask` (speak=true) or an
                    // earlier Escape invalidated a stale lease. (`--no-tts` never enters this loop.)
                    if !duck_lease.as_ref().is_some_and(AudioDuckLease::is_live) {
                        duck_lease = Some(self.voice.ducker.acquire());
                    }
                    active.guard.set_timing(timing);
                    let stashed = take_stashed_barge_in_continuation(&cap.wav_path);
                    let (initial_pcm, initial_speech_ms, continuation, _barge_in_wake_pause) =
                        match stashed {
                            Some(s) => (
                                s.pcm,
                                s.speech_duration_ms,
                                Some(s.continuation),
                                Some(s._wake_pause),
                            ),
                            None => (Vec::new(), cap.duration_ms.max(0) as u64, None, None),
                        };
                    let no_extra_abort = || false;
                    let resolved = self
                        .resolve_live_capture_transcript(LiveTranscriptResolveReq {
                            timing,
                            ui_trigger,
                            capture_ui_gen: cap.ui_gen,
                            initial_wav: cap.wav_path,
                            initial_duration_ms: cap.duration_ms,
                            initial_speech_ms,
                            initial_pcm,
                            continuation,
                            initial_extensions_used: 0,
                            transcript_prefix: None,
                            cancel: &burst_cancel,
                            extra_abort: &no_extra_abort,
                        })
                        .await;
                    drop(_barge_in_wake_pause);
                    (resolved, true)
                } else {
                    // Priority 2: Post-TTS hands-free follow-up listening (Layer 1).
                    if !last_exec.allow_followup || turn_streak >= max_turns {
                        break;
                    }

                    // A short answer to a question has its own setting.
                    // Never convert an interrupted Conversation into that path
                    // or let a stale "turn conversation on" override a newer off.
                    let question = !began_in_conversation
                        && !self.is_conversation_mode()
                        && !last_exec.force_followup
                        && last_exec.reply_asks_question
                        && !last_exec.turn_tainted;
                    let eligible = || {
                        self.voice.conversation_off_epoch.load(Ordering::SeqCst) == off_epoch
                            && self.ui.registry.snapshot().0.is_none()
                            && (self.is_conversation_mode()
                                || (question
                                    && self.config_snapshot().duplex.auto_followup_on_question))
                    };
                    if !eligible() {
                        break;
                    }
                    let Some(_capture) = ConversationGuard::register(
                        &self.voice.live_conversation,
                        &burst_cancel,
                        (!question).then_some(&self.voice.conversation_mode),
                    ) else {
                        break;
                    };
                    if !followup_after_decay(
                        Duration::from_millis(cfg.duplex.post_tts_decay_ms),
                        &burst_cancel,
                        &self.shutdown,
                        eligible,
                    )
                    .await
                    {
                        break;
                    }
                    let wake_pause = WakeDuplexPauseGuard::new(self);
                    let awaiting_guard = AwaitingFollowupGuard::new(
                        &self.voice.awaiting_followup,
                        Arc::clone(&self.ui.publisher),
                    );
                    let followup_submap = self.voice.submap.enter().await;

                    // Re-check cancellation & overlay right AFTER `submap.enter().await` so an
                    // Escape/Cancel arriving mid-submap-ack is NEVER overwritten by `Listening`!
                    if burst_cancel.is_cancelled() || self.shutdown.is_cancelled() || !eligible() {
                        followup_submap.release().await;
                        drop(awaiting_guard);
                        drop(wake_pause);
                        break;
                    }

                    // Ensure background playback is ducked for hands-free follow-up listening
                    // (reuses existing live PTT/wake lease with zero flapping; re-acquires if
                    // missing or invalidated by an earlier `force_restore`).
                    if !duck_lease.as_ref().is_some_and(AudioDuckLease::is_live) {
                        duck_lease = Some(self.voice.ducker.acquire());
                    }

                    let followup_gen = self.ui.publisher.set_followup_listening(ui_trigger);
                    awaiting_guard.set_ui_gen(followup_gen);

                    let wav_path = next_duplex_wav_path(&cfg.audio, "followup");
                    active.guard.set_timing(timing);
                    timing.mark(Stage::CaptureStart);
                    let capture_res = capture_followup_session(
                        &cfg.audio,
                        &cfg.duplex,
                        self.voice.vad_session.clone(),
                        self.voice.audio.level_path().to_path_buf(),
                        wav_path,
                        burst_cancel.clone(),
                    )
                    .await;

                    if !matches!(capture_res, Ok(FollowupSessionCapture::Speech(_))) {
                        timing.mark(Stage::CaptureStopped);
                    }
                    match capture_res {
                        Ok(FollowupSessionCapture::Speech(cap)) => {
                            let no_extra_abort = || false;
                            let resolved = self
                                .resolve_live_capture_transcript(LiveTranscriptResolveReq {
                                    timing,
                                    ui_trigger,
                                    capture_ui_gen: followup_gen,
                                    initial_wav: cap.wav_path,
                                    initial_duration_ms: cap.duration_ms,
                                    initial_speech_ms: cap.speech_duration_ms,
                                    initial_pcm: cap.pcm,
                                    continuation: cap.continuation,
                                    initial_extensions_used: 0,
                                    transcript_prefix: None,
                                    cancel: &burst_cancel,
                                    extra_abort: &no_extra_abort,
                                })
                                .await;
                            followup_submap.release().await;
                            awaiting_guard.disarm_idle_on_drop();
                            drop(awaiting_guard);
                            drop(wake_pause);
                            (resolved, false)
                        }
                        Ok(FollowupSessionCapture::TimedOut) => {
                            followup_submap.release().await;
                            drop(wake_pause);
                            // `awaiting_guard` transitions Listening -> Idle iff generation still matches `followup_gen`
                            // (never clobbering a newer PTT/Toggle/Cancel pill!).
                            drop(awaiting_guard);
                            break;
                        }
                        Ok(FollowupSessionCapture::Cancelled) => {
                            followup_submap.release().await;
                            drop(wake_pause);
                            // Also cleanly transitions `Listening` -> `Idle` when `duplex off`/`toggle`
                            // cancelled follow-up without bumping UI generation, while preserving any
                            // newer PTT/Cancel pill whose generation already advanced!
                            drop(awaiting_guard);
                            break;
                        }
                        Err(err) => {
                            followup_submap.release().await;
                            drop(wake_pause);
                            warn!(error = %err, "Follow-up audio capture failed");
                            drop(awaiting_guard);
                            break;
                        }
                    }
                };

            let (transcript, latency_asr_ms, audio_dur, transcribing_gen) = match resolved_outcome {
                LiveTranscriptOutcome::Transcript {
                    transcript,
                    latency_asr_ms,
                    audio_duration_ms,
                    transcribing_gen,
                } => (
                    transcript,
                    latency_asr_ms,
                    audio_duration_ms,
                    transcribing_gen,
                ),
                LiveTranscriptOutcome::EmptyOrNoSpeech { last_ui_gen } => {
                    debug!("Hands-free follow-up audio had no speech");
                    if last_ui_gen != 0 {
                        self.ui.publisher.transition_to_idle_if_gen(last_ui_gen);
                    }
                    break;
                }
                LiveTranscriptOutcome::Cancelled { last_ui_gen } => {
                    if last_ui_gen != 0 {
                        self.ui.publisher.transition_to_idle_if_gen(last_ui_gen);
                    }
                    break;
                }
                LiveTranscriptOutcome::Error { err, last_ui_gen } => {
                    warn!(error = %err, "Hands-free follow-up ASR failed");
                    if last_ui_gen != 0 {
                        self.ui.publisher.transition_to_idle_if_gen(last_ui_gen);
                    }
                    break;
                }
            };

            // Speaking-time self-echo filter (Priority 1 barge-in ONLY; NEVER applied to
            // Priority 2 post-TTS follow-up turns).
            if is_from_barge_in {
                if let Some(last_reply) = last_exec.record.reply_text.as_deref() {
                    if is_probable_self_echo(&transcript, last_reply) {
                        warn!(
                            barge_in_streak,
                            transcript_chars = transcript.chars().count(),
                            reply_chars = last_reply.chars().count(),
                            "Discarded probable speaking-time self-echo barge-in transcript"
                        );
                        self.ui
                            .publisher
                            .transition_to_idle_if_gen(transcribing_gen);
                        break;
                    }
                }
            }

            // Short polite wrap-up / exit phrases end the follow-up loop cleanly without a cloud call.
            if is_conversation_exit_phrase(&transcript) {
                let explicit_disable = is_explicit_disable_conversation_mode_phrase(&transcript);
                let ack = if explicit_disable {
                    self.voice.conversation_mode.store(false, Ordering::SeqCst);
                    self.ui
                        .publisher
                        .update_duplex_state(false, self.is_duplex_barge_in_armed());
                    "Conversation mode off."
                } else {
                    "Got it."
                };
                self.notify_status(ack);
                let speaking_guard = self.voice.submap.enter().await;
                let _ = self.speak_single(ack, burst_cancel.clone()).await;
                speaking_guard.release().await;
                self.ui
                    .publisher
                    .transition_to_idle_if_gen(transcribing_gen);
                break;
            }

            turn_streak = turn_streak.saturating_add(1);
            let followup_trigger = if trigger_mode == TriggerMode::CliText {
                TriggerMode::Ptt
            } else {
                trigger_mode
            };
            let (next_barge_in_streak, arm_barge_in_next) = advance_barge_in_circuit_breaker(
                is_from_barge_in,
                turn_streak,
                max_turns,
                barge_in_streak,
            );
            barge_in_streak = next_barge_in_streak;
            began_in_conversation = self.is_conversation_mode();
            last_exec = self
                .process_single_turn_locked(
                    TurnInput {
                        selected_routine: None,
                        focus,
                        trigger_mode: followup_trigger,
                        ui_trigger,
                        wake_score: None,
                        transcript_raw: transcript,
                        latency_asr_ms: Some(latency_asr_ms),
                        audio_duration_ms: audio_dur,
                        speak: true,
                        duplex_enabled: arm_barge_in_next,
                    },
                    &burst_cancel,
                    false,
                    timing,
                )
                .await;
        }
    }

    /// A user-initiated sound check must never start a conversation, consume
    /// a clarification, or interrupt existing work. Claim an idle slot only.
    pub(crate) async fn test_local_voice(self: &Arc<Self>) -> IpcResponse {
        let busy = || IpcResponse::Error {
            message: "Finish the current request first.".into(),
        };
        let Ok(_gate) = self.brain.turn_mutex.try_lock() else {
            return busy();
        };
        if self.voice.tts.name() == "noop" {
            return IpcResponse::Error {
                message: "Local voice output is unavailable.".into(),
            };
        }
        let cancel = self.shutdown.child_token();
        let _active = {
            let Ok(mut slot) = self.brain.active_turn.lock() else {
                return busy();
            };
            if slot.is_some()
                || self.voice.ptt.is_active()
                || self.voice.audio.is_speaking()
                || self.ui.registry.snapshot().0.is_some()
                || self.ui.publisher.current_state() != orca::ui_state::UiPresenceState::Idle
            {
                return busy();
            }
            let id = self.brain.next_turn_seq.fetch_add(1, Ordering::Relaxed) + 1;
            let pause = self.voice.wake.pause_detection();
            self.voice.wake.cancel_active_capture();
            *slot = Some(super::input::ActiveTurn {
                _wake: pause,
                id,
                cancel: cancel.clone(),
                timing: TurnTiming::default(),
            });
            ActiveTurnGuard {
                state: Arc::clone(self),
                id,
            }
        };
        let submap = self.voice.submap.enter().await;
        if cancel.is_cancelled() || self.voice.ptt.is_active() {
            submap.release().await;
            return busy();
        }
        let reply = format!("It's {}.", chrono::Local::now().format("%-I:%M %p"));
        let gen = self.ui.publisher.begin_turn(UiTriggerMode::Cli, "");
        self.ui.publisher.set_speaking(
            gen,
            SpeakingUpdate {
                route: Some(UiRoute::T0Fixed),
                reply: Some(&reply),
                ..Default::default()
            },
        );
        // Give the normal playback cancellation path time to reap even if
        // a device stalls. The CLI deadline is longer than this guard.
        let watchdog = cancel.clone();
        let timeout = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(10)).await;
            watchdog.cancel();
        });
        let result = self.speak_single(&reply, cancel.clone()).await;
        timeout.abort();
        submap.release().await;
        self.ui.publisher.transition_to_idle_if_gen(gen);
        if cancel.is_cancelled() {
            IpcResponse::Error {
                message: "Voice check cancelled.".into(),
            }
        } else if result.is_some_and(|r| !r.interrupted && r.sentences_spoken > 0) {
            IpcResponse::Ok { message: reply }
        } else {
            IpcResponse::Error {
                message: "No local speech played. Check your voice and audio output.".into(),
            }
        }
    }

    pub(crate) async fn speak_single(
        &self,
        text: &str,
        cancel: CancellationToken,
    ) -> Option<SpeakOutcome> {
        match speak_text(
            Arc::clone(&self.voice.tts),
            Arc::clone(&self.voice.audio),
            text,
            cancel,
        )
        .await
        {
            Ok(outcome) => Some(outcome),
            Err(err) => {
                warn!(error = %err, "TTS playback failed");
                None
            }
        }
    }
}

// No access to the daemon, tool executor, private data or speech player.
// Only a matching first sentence from the final, executed turn can use it.
fn possible_local_sentence(heard: &str) -> Option<String> {
    use orca::types::RouterDecision;
    if orca::endpointing::ends_in_withdrawal(heard)
        && orca::tool_policy::withholds_action(orca::router_t0::strip_wake_prefix(heard))
    {
        return Some("Okay, I won’t do that.".into());
    }
    match orca::router_t0::route(heard) {
        RouterDecision::DirectReply { reply, .. } => Some(reply),
        RouterDecision::Action { tool_call, .. } if tool_call.name == "timer_set" => {
            orca::actions::preview_timer_sentence(&tool_call.args)
        }
        _ => None,
    }
}

#[cfg(test)]
mod capture_file_tests {
    use super::*;

    #[test]
    fn local_speech_preparation_can_only_offer_a_sentence() {
        assert_eq!(
            possible_local_sentence("Set a timer for ten minutes. Actually five minutes.")
                .as_deref(),
            Some("Timer set for 5 minutes.")
        );
        assert_eq!(
            possible_local_sentence("Set a timer for 5 minutes, never mind.").as_deref(),
            Some("Okay, I won’t do that.")
        );
        for text in [
            "Set a timer for 5 minutes called medication",
            "Do not set a timer for five minutes.",
            "Close this window",
            "Read the clipboard",
            "Why is the sky blue?",
        ] {
            assert!(possible_local_sentence(text).is_none(), "{text}");
        }
    }

    #[test]
    fn live_seed_needs_complete_mono_16khz_audio() {
        let root = std::env::temp_dir().join(format!("orca-seed-{}", Uuid::new_v4()));
        let path = root.join("voice.wav");
        let audio = [300_i16; 1501];
        write_wav_i16_0600(&path, &audio, 16_000).unwrap();
        assert_eq!(read_wav_pcm_16k_bounded(&path), audio);
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_len(file.metadata().unwrap().len() - 2).unwrap();
        assert!(read_wav_pcm_16k_bounded(&path).is_empty());
        drop(file);
        write_wav_i16_0600(&path, &audio, 8_000).unwrap();
        assert!(read_wav_pcm_16k_bounded(&path).is_empty());
        write_wav_i16_0600(&path, &[0; 1000], 16_000).unwrap();
        assert!(read_wav_pcm_16k_bounded(&path).is_empty());
        write_wav_i16_0600(&path, &vec![42; MAX_LIVE_SEED_WAV_SAMPLES + 1], 16_000).unwrap();
        assert!(read_wav_pcm_16k_bounded(&path).is_empty());
        std::fs::remove_dir_all(&root).unwrap();
    }
}
