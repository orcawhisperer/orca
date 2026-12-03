//! Voice runtime: PTT, wake-word, bare-wake, duplex follow-ups, speaking-time barge-in, and speaker cache.

use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::Utc;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};
use uuid::Uuid;

use orca::audio::{AudioDuckLease, ChimeKind, PttRecording};
use orca::duplex::{
    advance_barge_in_circuit_breaker, capture_followup_utterance, is_conversation_exit_phrase,
    is_explicit_disable_conversation_mode_phrase, is_probable_self_echo, next_duplex_wav_path,
    probe_live_aec_active, BargeInMonitorConfig, BargeInOutcome, FollowupCapture,
    SpeakingBargeInMonitor,
};
use orca::ipc::IpcResponse;
use orca::os_tools::detect_builtin_speaker_output_for_target;
use orca::router_t0::is_bare_wake_transcript;
use orca::tts::{speak_text, SpeakOutcome};
use orca::types::{AsrResult, RouteKind, ToolResult, TriggerMode, TurnRecord};
use orca::ui_state::{SpeakingUpdate, UiRoute, UiStatePublisher, UiTriggerMode};
use orca::wake::WakeEvent;

use super::input::{
    AwaitingFollowupGuard, BargeInCapture, PttStartOutcome, PttStopAction, PttToggleAction,
    BARE_WAKE_PROMPT,
};
use super::state::{ActiveTurnGuard, DaemonState};
use super::turn::TurnInput;

pub(crate) struct WakeDuplexPauseGuard {
    state: Arc<DaemonState>,
}

impl WakeDuplexPauseGuard {
    pub(crate) fn new(state: &Arc<DaemonState>) -> Self {
        state.voice.wake.set_duplex_paused(true);
        Self {
            state: Arc::clone(state),
        }
    }
}

impl Drop for WakeDuplexPauseGuard {
    fn drop(&mut self) {
        self.state.voice.wake.set_duplex_paused(false);
    }
}

pub(crate) struct ActiveBargeIn {
    pub(crate) monitor: SpeakingBargeInMonitor,
    pub(crate) triggered_ui_gen: Arc<AtomicU64>,
    pub(crate) _wake_pause: WakeDuplexPauseGuard,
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

impl DaemonState {
    pub(crate) fn install_first_audio_hook(
        &self,
        turn_gen: u64,
        turn_start: Instant,
        fallback_reply: Option<String>,
    ) {
        let ui = Arc::clone(&self.ui.publisher);
        self.voice
            .audio
            .set_playback_start_hook(Some(Arc::new(move || {
                let ttfa_ms = turn_start.elapsed().as_millis() as i64;
                ui.record_first_audio(turn_gen, ttfa_ms, fallback_reply.as_deref());
            })));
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
        tts_cancel: CancellationToken,
        outer_cancel: CancellationToken,
    ) -> Option<ActiveBargeIn> {
        let cfg = self.config_snapshot();
        if !duplex_enabled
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
        if cfg.duplex.barge_in_require_aec && !self.voice.aec_active.load(Ordering::SeqCst) {
            return None;
        }
        let headset_only = cfg.duplex.barge_in_headset_only;
        if headset_only {
            // Refresh stale (>10s) speaker state in parallel with Gemini/TTS (0 ms turn-start delay).
            self.spawn_builtin_speaker_refresh_if_stale(false);
            if self.voice.builtin_speaker_active.load(Ordering::SeqCst) {
                debug!("Speaking-time voice barge-in skipped on built-in laptop speakers (barge_in_headset_only=true)");
                return None;
            }
        }

        let wake_pause = WakeDuplexPauseGuard::new(self);
        let ui = Arc::clone(&self.ui.publisher);
        let triggered_ui_gen = Arc::new(AtomicU64::new(0));
        let triggered_ui_gen_cb = Arc::clone(&triggered_ui_gen);
        let surfaces_for_block = Arc::clone(&self.ui.registry);
        let speaker_for_block = Arc::clone(&self.voice.builtin_speaker_active);
        let is_blocked = Arc::new(move || {
            surfaces_for_block.snapshot().0.is_some()
                || (headset_only && speaker_for_block.load(Ordering::SeqCst))
        });
        let wav_path = next_duplex_wav_path(&cfg.audio, "bargein");
        match SpeakingBargeInMonitor::spawn(
            &cfg.audio,
            Arc::clone(vad),
            BargeInMonitorConfig {
                duplex_cfg: cfg.duplex.clone(),
                speaking_flag: self.voice.audio.speaking_flag(),
                is_blocked,
                level_path: self.voice.audio.level_path().to_path_buf(),
                wav_path,
                tts_cancel,
                outer_cancel,
            },
            move || {
                let gen = ui.set_listening(ui_trigger);
                triggered_ui_gen_cb.store(gen, Ordering::SeqCst);
            },
        ) {
            Ok(monitor) => Some(ActiveBargeIn {
                monitor,
                triggered_ui_gen,
                _wake_pause: wake_pause,
            }),
            Err(err) => {
                warn!(error = %err, "Failed to arm speaking-time voice barge-in monitor");
                None
            }
        }
    }

    pub(crate) async fn finish_barge_in(
        active: Option<ActiveBargeIn>,
        ui: &UiStatePublisher,
    ) -> Option<BargeInCapture> {
        let active = active?;
        let ActiveBargeIn {
            monitor,
            triggered_ui_gen,
            _wake_pause,
        } = active;
        match monitor.finish().await {
            Ok(BargeInOutcome::Interrupted {
                wav_path,
                duration_ms,
            }) => Some(BargeInCapture {
                wav_path,
                duration_ms,
                ui_gen: triggered_ui_gen.load(Ordering::SeqCst),
            }),
            Ok(BargeInOutcome::CompletedNormally | BargeInOutcome::Cancelled) => {
                // If `on_triggered()` already flipped UI to `Listening` before Phase 2 ended on
                // EOF/cancel/stall, cleanly restore `Idle` iff no newer PTT/Cancel took over!
                let gen = triggered_ui_gen.load(Ordering::SeqCst);
                if gen != 0 {
                    ui.transition_to_idle_if_gen(gen);
                }
                None
            }
            Err(err) => {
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
        burst_cancel: &CancellationToken,
    ) -> (Option<SpeakOutcome>, Option<BargeInCapture>) {
        let tts_cancel = burst_cancel.child_token();
        let barge_in = self.maybe_arm_barge_in(
            duplex_enabled,
            ui_trigger,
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

    pub(crate) async fn handle_cancel(&self) -> IpcResponse {
        // Immediately abort any in-flight post-wake command capture so Escape stops wake
        // listening right away and prevents raced BareWake/SegmentReady dispatch.
        self.voice.wake.cancel_active_capture();
        let aborted_recording = self
            .voice
            .ptt
            .abort_for_cancel(self.voice.audio.as_ref())
            .await;
        if aborted_recording {
            self.voice.wake.set_paused(false);
        }
        let aborted_wake = self.voice.wake_hold.release_returning_was_active().await;
        let interrupted_turn = self.cancel_active_turn();
        let cancelled_browser = self.cancel_active_browser_ops();
        let dismissed_overlay = self.dismiss_active_overlay();
        self.voice.audio.reset_audio_level();
        self.ui.publisher.clear_awaiting_followup_if_set();
        self.voice.submap.force_reset().await;
        self.voice.ducker.force_restore().await;
        if aborted_recording
            || aborted_wake
            || interrupted_turn
            || cancelled_browser
            || dismissed_overlay
        {
            self.voice.audio.spawn_chime(ChimeKind::Cancel);
            self.ui.publisher.set_cancelled(Some("Cancelled."));
        } else {
            self.ui.publisher.set_idle_if_active();
        }
        self.notify_status("Cancelled");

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
                self.voice.audio.as_ref(),
                || {
                    self.cancel_active_turn();
                },
                |paused| self.voice.wake.set_paused(paused),
                move || {
                    notify_state.voice.audio.set_capture_level_armed(true);
                    notify_state.ui.publisher.set_listening(UiTriggerMode::Ptt);
                    notify_state.notify_status("Listening...");
                },
            )
            .await;

        match res {
            Ok(PttStartOutcome::StartedImmediate) => {
                self.spawn_tts_prewarm();
                // Release any lingering wake submap + duck lease AFTER PTT acquired its own duck
                // lease so ref-count transitions 1 -> 2 -> 1 (zero flapping, zero leaked ref-count).
                self.release_wake_submap().await;
                self.voice.audio.set_capture_level_armed(true);
                self.ui.publisher.set_listening(UiTriggerMode::Ptt);
                self.notify_status("Listening...");
                IpcResponse::Ok {
                    message: "Push-to-talk started.".to_string(),
                }
            }
            Ok(PttStartOutcome::StartedDeferred) => {
                self.spawn_tts_prewarm();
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
        match self.voice.ptt.stop_hold(self.voice.audio.as_ref()).await {
            Ok(PttStopAction::NotActive) => IpcResponse::Ok {
                message: "Push-to-talk is not active.".to_string(),
            },
            Ok(PttStopAction::IgnoredToggleActive) => IpcResponse::Ok {
                message: "Ignored ptt-stop during toggle-listen session.".to_string(),
            },
            Ok(PttStopAction::TooShort { duration_ms }) => {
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
            Ok(PttStopAction::Recorded(recording, duck_lease)) => {
                self.transcribe_and_run_ptt(recording, UiTriggerMode::Ptt, duck_lease)
                    .await
            }
            Err(err) => {
                self.voice.wake.set_paused(false);
                self.ui.publisher.set_idle_if_active();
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
                self.voice.audio.as_ref(),
                || {
                    self.cancel_active_turn();
                },
                |paused| self.voice.wake.set_paused(paused),
            )
            .await
        {
            Ok(PttToggleAction::Started) => {
                self.spawn_tts_prewarm();
                // Release any lingering wake submap + duck lease AFTER Toggle acquired its own
                // duck lease so ref-count transitions 1 -> 2 -> 1 (zero flapping, zero leak).
                self.release_wake_submap().await;
                self.voice.audio.set_capture_level_armed(true);
                self.ui.publisher.set_listening(UiTriggerMode::Toggle);
                self.notify_status("Listening...");
                IpcResponse::Ok {
                    message: "Listening started (toggle).".to_string(),
                }
            }
            Ok(PttToggleAction::TooShort { duration_ms }) => {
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
            Ok(PttToggleAction::Recorded(recording, duck_lease)) => {
                self.release_wake_submap().await;
                self.transcribe_and_run_ptt(recording, UiTriggerMode::Toggle, duck_lease)
                    .await
            }
            Err(err) => {
                self.release_wake_submap().await;
                self.voice.wake.set_paused(false);
                self.ui.publisher.set_idle_if_active();
                IpcResponse::Error {
                    message: format!("failed to toggle push-to-talk: {err}"),
                }
            }
        }
    }

    pub(crate) async fn transcribe_and_run_ptt(
        self: Arc<Self>,
        recording: PttRecording,
        ui_trigger: UiTriggerMode,
        duck_lease: Option<AudioDuckLease>,
    ) -> IpcResponse {
        self.ui.publisher.set_transcribing(ui_trigger);
        self.notify_status("Transcribing...");
        let asr_res = self.voice.asr.transcribe(&recording.wav_path).await;
        self.voice.wake.set_paused(false);

        match asr_res {
            Ok(AsrResult {
                transcript_raw,
                latency_asr_ms,
                audio_duration_ms,
            }) => {
                let dur = audio_duration_ms.or(Some(recording.duration_ms));
                if transcript_raw.trim().is_empty() {
                    drop(duck_lease);
                    self.ui.publisher.set_idle_if_active();
                    debug!("Push-to-talk audio produced an empty transcript; returning silently to Idle");
                    return IpcResponse::Ok {
                        message: "No speech detected.".to_string(),
                    };
                }
                let turn = self
                    .run_turn_and_duplex_followups_returning_first(
                        TurnInput {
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
                    )
                    .await;
                IpcResponse::Turn(Box::new(turn))
            }
            Err(err) if err.is_no_speech() => {
                drop(duck_lease);
                self.ui.publisher.set_idle_if_active();
                debug!(error = %err, "Push-to-talk audio had no speech; returning silently to Idle");
                IpcResponse::Ok {
                    message: "No speech detected.".to_string(),
                }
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
    ) {
        // Acquire duck lease + submap BEFORE cancelling any active speaking turn so barge-in never
        // flaps, re-checking `!ptt.is_active() && wake.is_enabled()` and `cancel_epoch` BOTH
        // before AND after `submap.enter().await` so racing PTT/cancel/disable can never leak a
        // wake duck lease.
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
                    !self.voice.ptt.is_active()
                        && self.voice.wake.is_enabled()
                        && self.voice.wake.current_cancel_epoch() == cancel_epoch
                },
                move || {
                    if !st_timeout.voice.ptt.is_active() {
                        st_timeout.voice.audio.reset_audio_level();
                        st_timeout.ui.publisher.set_idle_if_active();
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
            return;
        }
        self.spawn_tts_prewarm();
        let interrupted = self.cancel_active_turn();
        info!(
            score = wake_score,
            model = %model_used,
            barge_in = interrupted,
            "Wake word detected"
        );
        self.ui.publisher.set_listening(UiTriggerMode::Wake);
        self.notify_status("Listening...");
        let audio = Arc::clone(&self.voice.audio);
        tokio::spawn(async move {
            audio.play_chime(ChimeKind::WakeStart).await;
        });
    }

    /// Returns `true` when bare-wake prompt / follow-up capture must abort cleanly before ducking
    /// media or speaking `"Okay, I'm listening — what should I do?"` (PTT active, daemon shutting
    /// down, wake capture cancelled via Escape/epoch bump, or a blocking/approval overlay active).
    pub(crate) fn should_abort_bare_wake(&self, cancel_epoch: u64) -> bool {
        self.voice.ptt.is_active()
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
                self.ui.publisher.set_idle_if_active();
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
                self.ui.publisher.set_idle_if_active();
            }
            return;
        }
        self.spawn_tts_prewarm();

        self.cancel_active_turn();
        let gate = self.brain.turn_mutex.lock().await;
        if self.should_abort_bare_wake(cancel_epoch) {
            drop(duck_lease);
            if !self.voice.ptt.is_active() {
                self.voice.audio.reset_audio_level();
                self.ui.publisher.set_idle_if_active();
            }
            return;
        }

        let (bare_seq, bare_cancel) = self.install_turn_cancel();
        let active_turn_guard = ActiveTurnGuard {
            state: Arc::clone(&self),
            id: bare_seq,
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

        let wav_path = next_duplex_wav_path(&cfg.audio, "bare_wake");
        let capture_res = capture_followup_utterance(
            &cfg.audio,
            &cfg.duplex,
            self.voice.vad_session.clone(),
            self.voice.audio.level_path().to_path_buf(),
            wav_path,
            bare_cancel.clone(),
        )
        .await;

        followup_submap.release().await;

        match capture_res {
            Ok(FollowupCapture::Speech {
                wav_path,
                duration_ms,
            }) => {
                if bare_cancel.is_cancelled()
                    || self.shutdown.is_cancelled()
                    || self.voice.ptt.is_active()
                    || self.voice.wake.current_cancel_epoch() != cancel_epoch
                    || self.ui.registry.snapshot().0.is_some()
                {
                    let _ = std::fs::remove_file(&wav_path);
                    drop(awaiting_guard);
                    drop(wake_pause);
                    drop(duck_lease);
                    return;
                }
                awaiting_guard.disarm_idle_on_drop();
                drop(awaiting_guard);

                let transcribing_gen = self.ui.publisher.set_transcribing(UiTriggerMode::Wake);
                let asr_res = tokio::select! {
                    biased;
                    _ = bare_cancel.cancelled() => None,
                    _ = self.shutdown.cancelled() => None,
                    res = self.voice.asr.transcribe(&wav_path) => Some(res),
                };
                let _ = std::fs::remove_file(&wav_path);

                let Some(asr_res) = asr_res else {
                    drop(wake_pause);
                    drop(duck_lease);
                    self.ui
                        .publisher
                        .transition_to_idle_if_gen(transcribing_gen);
                    return;
                };

                if bare_cancel.is_cancelled()
                    || self.shutdown.is_cancelled()
                    || self.voice.ptt.is_active()
                    || self.voice.wake.current_cancel_epoch() != cancel_epoch
                    || self.ui.registry.snapshot().0.is_some()
                {
                    drop(wake_pause);
                    drop(duck_lease);
                    self.ui
                        .publisher
                        .transition_to_idle_if_gen(transcribing_gen);
                    return;
                }

                match asr_res {
                    Ok(asr)
                        if !asr.transcript_raw.trim().is_empty()
                            && !is_bare_wake_transcript(&asr.transcript_raw) =>
                    {
                        let audio_dur = asr.audio_duration_ms.or(Some(duration_ms));
                        drop(wake_pause);
                        drop(active_turn_guard);
                        drop(gate);
                        self.run_turn_and_duplex_followups(
                            TurnInput {
                                trigger_mode: TriggerMode::WakeWord,
                                ui_trigger: UiTriggerMode::Wake,
                                wake_score: Some(wake_score),
                                transcript_raw: asr.transcript_raw,
                                latency_asr_ms: Some(asr.latency_asr_ms),
                                audio_duration_ms: audio_dur,
                                speak: true,
                                duplex_enabled: true,
                            },
                            None,
                            duck_lease,
                        )
                        .await;
                    }
                    Ok(_) => {
                        debug!("Bare-wake follow-up produced empty or bare-wake transcript; returning to Idle");
                        drop(wake_pause);
                        drop(duck_lease);
                        self.ui
                            .publisher
                            .transition_to_idle_if_gen(transcribing_gen);
                    }
                    Err(err) if err.is_no_speech() => {
                        debug!(error = %err, "Bare-wake follow-up audio had no speech; returning to Idle");
                        drop(wake_pause);
                        drop(duck_lease);
                        self.ui
                            .publisher
                            .transition_to_idle_if_gen(transcribing_gen);
                    }
                    Err(err) => {
                        warn!(error = %err, "Bare-wake follow-up ASR failed");
                        drop(wake_pause);
                        drop(duck_lease);
                        self.ui
                            .publisher
                            .transition_to_idle_if_gen(transcribing_gen);
                    }
                }
            }
            Ok(FollowupCapture::TimedOut) => {
                debug!("Bare-wake follow-up listening timed out; returning to Idle");
                drop(awaiting_guard);
                drop(wake_pause);
                drop(duck_lease);
            }
            Ok(FollowupCapture::Cancelled) => {
                debug!("Bare-wake follow-up listening cancelled");
                drop(awaiting_guard);
                drop(wake_pause);
                drop(duck_lease);
            }
            Err(err) => {
                warn!(error = %err, "Bare-wake follow-up audio capture failed");
                drop(awaiting_guard);
                drop(wake_pause);
                drop(duck_lease);
            }
        }
    }

    pub(crate) async fn handle_wake_event(self: Arc<Self>, event: WakeEvent, cancel_epoch: u64) {
        if self.voice.ptt.is_active()
            || self.shutdown.is_cancelled()
            || self.voice.wake.current_cancel_epoch() != cancel_epoch
        {
            let _ = std::fs::remove_file(&event.wav_path);
            self.release_wake_submap().await;
            if !self.voice.ptt.is_active() {
                self.voice.audio.reset_audio_level();
                self.ui.publisher.set_idle_if_active();
            }
            return;
        }
        // Carry the wake duck lease seamlessly across wake submap release -> ASR -> TTS -> follow-up!
        let duck_lease = Some(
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
        self.cancel_active_turn();
        self.ui.publisher.set_transcribing(UiTriggerMode::Wake);
        self.notify_status("Transcribing...");

        let asr_res = self.voice.asr.transcribe(&event.wav_path).await;
        if self.voice.ptt.is_active()
            || self.shutdown.is_cancelled()
            || self.voice.wake.current_cancel_epoch() != cancel_epoch
        {
            let _ = std::fs::remove_file(&event.wav_path);
            drop(duck_lease);
            if !self.voice.ptt.is_active() {
                self.voice.audio.reset_audio_level();
                self.ui.publisher.set_idle_if_active();
            }
            return;
        }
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
                    self.handle_bare_wake_with_lease(
                        event.wake_score,
                        event.model_used,
                        duck_lease,
                        cancel_epoch,
                    )
                    .await;
                } else if !transcript_raw.trim().is_empty() {
                    self.run_turn_and_duplex_followups(
                        TurnInput {
                            trigger_mode: TriggerMode::WakeWord,
                            ui_trigger: UiTriggerMode::Wake,
                            wake_score: Some(event.wake_score),
                            transcript_raw,
                            latency_asr_ms: Some(latency_asr_ms),
                            audio_duration_ms: dur,
                            speak: true,
                            duplex_enabled: true,
                        },
                        None,
                        duck_lease,
                    )
                    .await;
                } else {
                    drop(duck_lease);
                    self.ui.publisher.set_idle_if_active();
                    debug!("Wake-triggered audio had empty transcript");
                }
            }
            Err(err) if err.is_no_speech() => {
                drop(duck_lease);
                self.ui.publisher.set_idle_if_active();
                debug!(error = %err, "Wake-triggered audio had no speech; returning silently to Idle");
            }
            Err(err) => {
                drop(duck_lease);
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
    ) -> TurnRecord {
        if !input.duplex_enabled {
            let (tx, rx) = oneshot::channel();
            self.run_turn_and_duplex_followups(input, Some(tx), duck_lease)
                .await;
            return rx.await.expect("single-shot turn must deliver TurnRecord");
        }

        let trigger_mode = input.trigger_mode;
        let wake_score = input.wake_score;
        let latency_asr_ms = input.latency_asr_ms;
        let audio_duration_ms = input.audio_duration_ms;

        let (tx, rx) = oneshot::channel();
        let state = Arc::clone(self);
        tokio::spawn(async move {
            state
                .run_turn_and_duplex_followups(input, Some(tx), duck_lease)
                .await;
        });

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
            error_text: Some("turn task terminated unexpectedly".to_string()),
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
    ) {
        let trigger_mode = input.trigger_mode;
        let ui_trigger = input.ui_trigger;
        let speak = input.speak;
        let duplex_enabled = input.duplex_enabled;

        let prev_interrupted = self.cancel_active_turn();
        let _gate = self.brain.turn_mutex.lock().await;
        let (burst_seq, burst_cancel) = self.install_turn_cancel();
        let _active_turn_guard = ActiveTurnGuard {
            state: Arc::clone(self),
            id: burst_seq,
        };

        let mut last_exec = self
            .process_single_turn_locked(input, &burst_cancel, prev_interrupted)
            .await;

        if let Some(tx) = first_turn_tx {
            let _ = tx.send(last_exec.record.clone());
        }

        if !duplex_enabled || !speak {
            return;
        }

        let cfg = self.config_snapshot();
        let max_turns = cfg.duplex.max_continuous_turns;
        let mut turn_streak: u32 = 0;
        let mut barge_in_streak: u32 = 0;

        loop {
            if burst_cancel.is_cancelled() || self.shutdown.is_cancelled() {
                if let Some(cap) = last_exec.barge_in_capture.take() {
                    let _ = std::fs::remove_file(&cap.wav_path);
                    if cap.ui_gen != 0 {
                        self.ui.publisher.transition_to_idle_if_gen(cap.ui_gen);
                    }
                }
                break;
            }

            // Priority 1: Live speaking-time voice barge-in already captured the user's
            // interrupting sentence directly from the live `CaptureStream`!
            // NEVER dispatch a hands-free turn over an active modal `ApprovalOverlay`.
            let (next_wav, next_dur_ms, capture_ui_gen, is_from_barge_in) =
                if let Some(cap) = last_exec.barge_in_capture.take() {
                    if turn_streak >= max_turns || self.ui.registry.snapshot().0.is_some() {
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
                    (cap.wav_path, cap.duration_ms, cap.ui_gen, true)
                } else {
                    // Priority 2: Post-TTS hands-free follow-up listening (Layer 1).
                    let overlay_active = self.ui.registry.snapshot().0.is_some();
                    let should_followup = last_exec.allow_followup
                        && !overlay_active
                        && turn_streak < max_turns
                        && (last_exec.force_followup
                            || self.is_conversation_mode()
                            || (cfg.duplex.auto_followup_on_question
                                && last_exec.reply_asks_question
                                && !last_exec.turn_tainted));

                    if !should_followup {
                        break;
                    }

                    // Always enforce `post_tts_decay_ms` after TTS finishes before opening
                    // follow-up capture so PipeWire playback buffers and room reverb drain
                    // even when PipeWire WebRTC AEC is active.
                    let decay_ms = cfg.duplex.post_tts_decay_ms;
                    if decay_ms > 0 {
                        tokio::select! {
                            biased;
                            _ = burst_cancel.cancelled() => break,
                            _ = self.shutdown.cancelled() => break,
                            _ = tokio::time::sleep(Duration::from_millis(decay_ms)) => {}
                        }
                    }

                    if burst_cancel.is_cancelled()
                        || self.shutdown.is_cancelled()
                        || self.ui.registry.snapshot().0.is_some()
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
                    if burst_cancel.is_cancelled()
                        || self.shutdown.is_cancelled()
                        || self.ui.registry.snapshot().0.is_some()
                    {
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
                    let capture_res = capture_followup_utterance(
                        &cfg.audio,
                        &cfg.duplex,
                        self.voice.vad_session.clone(),
                        self.voice.audio.level_path().to_path_buf(),
                        wav_path,
                        burst_cancel.clone(),
                    )
                    .await;

                    followup_submap.release().await;
                    drop(wake_pause);

                    match capture_res {
                        Ok(FollowupCapture::Speech {
                            wav_path,
                            duration_ms,
                        }) => {
                            if burst_cancel.is_cancelled()
                                || self.shutdown.is_cancelled()
                                || self.ui.registry.snapshot().0.is_some()
                            {
                                let _ = std::fs::remove_file(&wav_path);
                                drop(awaiting_guard);
                                break;
                            }
                            awaiting_guard.disarm_idle_on_drop();
                            drop(awaiting_guard);
                            (wav_path, duration_ms, followup_gen, false)
                        }
                        Ok(FollowupCapture::TimedOut) => {
                            // `awaiting_guard` transitions Listening -> Idle iff generation still matches `followup_gen`
                            // (never clobbering a newer PTT/Toggle/Cancel pill!).
                            drop(awaiting_guard);
                            break;
                        }
                        Ok(FollowupCapture::Cancelled) => {
                            // Also cleanly transitions `Listening` -> `Idle` when `duplex off`/`toggle`
                            // cancelled follow-up without bumping UI generation, while preserving any
                            // newer PTT/Cancel pill whose generation already advanced!
                            drop(awaiting_guard);
                            break;
                        }
                        Err(err) => {
                            warn!(error = %err, "Follow-up audio capture failed");
                            drop(awaiting_guard);
                            break;
                        }
                    }
                };

            if burst_cancel.is_cancelled()
                || self.shutdown.is_cancelled()
                || self.ui.registry.snapshot().0.is_some()
            {
                let _ = std::fs::remove_file(&next_wav);
                if capture_ui_gen != 0 {
                    self.ui.publisher.transition_to_idle_if_gen(capture_ui_gen);
                }
                break;
            }

            let transcribing_gen = self.ui.publisher.set_transcribing(ui_trigger);
            let asr_res = tokio::select! {
                biased;
                _ = burst_cancel.cancelled() => None,
                _ = self.shutdown.cancelled() => None,
                res = self.voice.asr.transcribe(&next_wav) => Some(res),
            };
            let _ = std::fs::remove_file(&next_wav);

            let Some(asr_res) = asr_res else {
                self.ui
                    .publisher
                    .transition_to_idle_if_gen(transcribing_gen);
                break;
            };

            if burst_cancel.is_cancelled()
                || self.shutdown.is_cancelled()
                || self.ui.registry.snapshot().0.is_some()
            {
                self.ui
                    .publisher
                    .transition_to_idle_if_gen(transcribing_gen);
                break;
            }

            let (transcript, latency_asr_ms, audio_dur) = match asr_res {
                Ok(AsrResult {
                    transcript_raw,
                    latency_asr_ms,
                    audio_duration_ms,
                }) => {
                    if transcript_raw.trim().is_empty() {
                        self.ui
                            .publisher
                            .transition_to_idle_if_gen(transcribing_gen);
                        break;
                    }
                    (
                        transcript_raw,
                        latency_asr_ms,
                        audio_duration_ms.or(Some(next_dur_ms)),
                    )
                }
                Err(err) if err.is_no_speech() => {
                    debug!(error = %err, "Hands-free follow-up audio had no speech");
                    self.ui
                        .publisher
                        .transition_to_idle_if_gen(transcribing_gen);
                    break;
                }
                Err(err) => {
                    warn!(error = %err, "Hands-free follow-up ASR failed");
                    self.ui
                        .publisher
                        .transition_to_idle_if_gen(transcribing_gen);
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
            last_exec = self
                .process_single_turn_locked(
                    TurnInput {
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
                )
                .await;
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
