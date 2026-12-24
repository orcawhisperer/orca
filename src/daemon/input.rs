//! Push-to-talk, wake-hold, Hyprland submap, and duplex input state machines.

use std::future::Future;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use tokio::sync::{mpsc, oneshot, Mutex as AsyncMutex};
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use orca::audio::{AudioDuckLease, AudioDucker, AudioError, PttRecording, PttStopResult};
use orca::context::{hyprland_escape_submap, FocusTarget};
use orca::timing::{Stage, TurnTiming};
use orca::ui_state::UiStatePublisher;

pub(crate) const BARE_WAKE_PROMPT: &str = "Okay, I'm listening — what should I do?";

pub(crate) struct ActiveTurn {
    pub(crate) _wake: orca::wake::DetectionPause,
    pub(crate) timing: TurnTiming,
    pub(crate) id: u64,
    pub(crate) cancel: CancellationToken,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SubmapCommand {
    Enter(String),
    Reset,
}

pub(crate) struct SubmapRequest {
    cmd: SubmapCommand,
    ack: Option<oneshot::Sender<()>>,
}

pub(crate) struct SubmapInner {
    active_count: usize,
    in_submap: bool,
}

/// Bounded capacity for serialized Hyprland submap transition commands.
pub(crate) const SUBMAP_CHANNEL_CAPACITY: usize = 32;

/// Ref-counted escape binding. Enter only from the default submap and
/// release only our own binding, including after a cancel or shutdown.
pub(crate) struct SubmapController {
    submap_name: Option<String>,
    inner: Mutex<SubmapInner>,
    tx: Option<mpsc::Sender<SubmapRequest>>,
    overflow: Arc<Mutex<Option<SubmapCommand>>>,
}

impl SubmapController {
    pub(crate) fn new(submap_name: Option<&str>) -> Arc<Self> {
        let owned = submap_name.unwrap_or_default().trim().to_owned();
        Self::with_dispatcher(submap_name, move |cmd| {
            let owned = owned.clone();
            async move {
                if let Err(err) =
                    hyprland_escape_submap(&owned, matches!(cmd, SubmapCommand::Enter(_))).await
                {
                    debug!(error = %err, "Hyprland submap dispatch skipped/failed");
                }
            }
        })
    }

    pub(crate) fn with_dispatcher<F, Fut>(submap_name: Option<&str>, dispatch: F) -> Arc<Self>
    where
        F: Fn(SubmapCommand) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        let cleaned = submap_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);

        let overflow = Arc::new(Mutex::new(None));
        let tx = if cleaned.is_some() {
            let pending = Arc::clone(&overflow);
            let (tx, mut rx) = mpsc::channel::<SubmapRequest>(SUBMAP_CHANNEL_CAPACITY);
            tokio::spawn(async move {
                while let Some(req) = rx.recv().await {
                    dispatch(req.cmd.clone()).await;
                    // Retain the final transition during back pressure. In
                    // particular, a dropped release must not strand Escape.
                    let final_state = {
                        let mut last = pending.lock().unwrap_or_else(|e| e.into_inner());
                        if rx.is_empty() {
                            last.take()
                        } else {
                            None
                        }
                    };
                    if let Some(cmd) = final_state.filter(|cmd| *cmd != req.cmd) {
                        dispatch(cmd).await;
                    }
                    if let Some(ack) = req.ack {
                        let _ = ack.send(());
                    }
                }
            });
            Some(tx)
        } else {
            None
        };

        Arc::new(Self {
            submap_name: cleaned,
            inner: Mutex::new(SubmapInner {
                active_count: 0,
                in_submap: false,
            }),
            tx,
            overflow,
        })
    }

    #[cfg(test)]
    pub(crate) fn active_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_count
    }

    pub(crate) fn is_active(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_count
            > 0
    }

    /// Must be called ONLY while holding `self.inner.lock()` so FIFO channel order matches
    /// state transitions strictly (eliminating any `enter` vs `force_reset` ordering race).
    pub(crate) fn enqueue_locked(
        &self,
        cmd: SubmapCommand,
        wait: bool,
    ) -> Option<oneshot::Receiver<()>> {
        let tx = self.tx.as_ref()?;
        let mut pending = self.overflow.lock().unwrap_or_else(|e| e.into_inner());
        let (ack, wait_for) = if wait {
            let (ack, rx) = oneshot::channel();
            (Some(ack), Some(rx))
        } else {
            (None, None)
        };
        match tx.try_send(SubmapRequest { cmd, ack }) {
            Ok(()) => {
                *pending = None;
                wait_for
            }
            Err(mpsc::error::TrySendError::Full(req)) => {
                if pending.is_none() {
                    warn!(
                        capacity = SUBMAP_CHANNEL_CAPACITY,
                        "Combining pending Hyprland submap changes"
                    );
                }
                *pending = Some(req.cmd);
                None
            }
            Err(mpsc::error::TrySendError::Closed(_)) => None,
        }
    }

    pub(crate) async fn wait_ack(ack_rx: Option<oneshot::Receiver<()>>) {
        if let Some(rx) = ack_rx {
            let _ = tokio::time::timeout(Duration::from_millis(600), rx).await;
        }
    }

    /// Acquires a ref-counted hold on the configured Hyprland escape submap.
    pub(crate) async fn enter(self: &Arc<Self>) -> SubmapGuard {
        let ack_rx = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.active_count += 1;
            if !inner.in_submap {
                if let Some(ref name) = self.submap_name {
                    inner.in_submap = true;
                    self.enqueue_locked(SubmapCommand::Enter(name.clone()), true)
                } else {
                    None
                }
            } else {
                None
            }
        };

        Self::wait_ack(ack_rx).await;

        SubmapGuard {
            controller: Arc::clone(self),
            released: false,
        }
    }

    pub(crate) fn release_guard_locked(&self, wait: bool) -> Option<oneshot::Receiver<()>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.active_count > 0 {
            inner.active_count -= 1;
        }
        if inner.active_count == 0 && inner.in_submap {
            inner.in_submap = false;
            self.enqueue_locked(SubmapCommand::Reset, wait)
        } else {
            None
        }
    }

    /// Request cleanup of our own submap on cancel and shutdown.
    pub(crate) async fn force_reset(&self) {
        let ack_rx = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if self.submap_name.is_some() {
                inner.in_submap = false;
                self.enqueue_locked(SubmapCommand::Reset, true)
            } else {
                None
            }
        };
        Self::wait_ack(ack_rx).await;
    }
}

/// RAII guard holding one reference to the active Hyprland escape submap.
pub(crate) struct SubmapGuard {
    controller: Arc<SubmapController>,
    released: bool,
}

impl SubmapGuard {
    /// Explicitly releases this hold and waits for `submap reset` if this was the final hold.
    pub(crate) async fn release(mut self) {
        self.released = true;
        let ack_rx = self.controller.release_guard_locked(true);
        SubmapController::wait_ack(ack_rx).await;
    }
}

impl Drop for SubmapGuard {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            let _ = self.controller.release_guard_locked(false);
        }
    }
}

/// Distinguishes hold-to-talk (`Right Command / Super_R`) from toggle-listen (`Super + Alt + Space`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PttSource {
    Hold,
    Toggle,
}

pub(crate) struct ActivePttSession {
    focus: FocusTarget,
    timing: TurnTiming,
    id: u64,
    source: PttSource,
    submap_guard: Option<SubmapGuard>,
    duck_lease: Option<AudioDuckLease>,
    deferred_submap_cancel: Option<CancellationToken>,
}

#[async_trait]
pub(crate) trait CaptureBackend: Send + Sync {
    async fn start(&self) -> Result<(), AudioError>;
    async fn stop(&self) -> Result<PttStopResult, AudioError>;
    async fn abort(&self);
    fn is_active(&self) -> bool;
}

#[async_trait]
impl CaptureBackend for super::state::DaemonState {
    async fn start(&self) -> Result<(), AudioError> {
        // The session lock already excludes provider changes here. Cloud
        // Live receives the full recording even when Moonshine is installed.
        let cfg = self.config_snapshot();
        if self.voice.asr.backend_status().active_backend == "onnx"
            && !(cfg.runtime.mode == orca::types::RuntimeMode::Cloud
                && self.resolve_cloud_live_api_key(&cfg).is_some())
        {
            self.voice
                .audio
                .ptt_start_with_limit(orca::asr::onnx::MAX_AUDIO_SECONDS)
                .await
        } else {
            self.voice.audio.ptt_start().await
        }
    }

    async fn stop(&self) -> Result<PttStopResult, AudioError> {
        self.voice.audio.ptt_stop().await
    }

    async fn abort(&self) {
        self.voice.audio.ptt_abort().await
    }

    fn is_active(&self) -> bool {
        self.voice.audio.is_ptt_active()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PttStartOutcome {
    /// Listening started and entered `orca_active` immediately (barge-in or `min_ptt_duration_ms == 0`).
    StartedImmediate,
    /// Listening started capturing audio at t=0ms; `orca_active` submap & UI pill are deferred
    /// by `min_ptt_duration_ms` so brief `Ctrl+Alt+<key>` chords keep working natively.
    StartedDeferred,
    AlreadyActive,
}

pub(crate) enum PttStopAction<T> {
    NotActive,
    IgnoredToggleActive,
    Discarded(String),
    TooShort { duration_ms: i64 },
    Recorded(PttRecording, Option<AudioDuckLease>, T),
}

pub(crate) enum PttToggleAction<T> {
    Started,
    Discarded(String),
    TooShort { duration_ms: i64 },
    Recorded(PttRecording, Option<AudioDuckLease>, T),
}

#[derive(Default)]
pub(crate) struct PttSlot {
    active: Option<ActivePttSession>,
    discarded_hold: Option<String>,
    discarded_toggle: Option<(Instant, String)>,
}

impl PttSlot {
    pub(crate) fn mark_discard(&mut self, message: &str) -> bool {
        let Some(active) = &self.active else {
            return false;
        };
        if active.source == PttSource::Toggle {
            self.discarded_toggle = Some((Instant::now(), message.into()));
        } else {
            self.discarded_hold = Some(message.into());
        }
        true
    }
}

/// Coordinates Push-to-Talk hold (`PttStart`/`PttStop`), Toggle-Listen (`PttToggle`),
/// clean `Cancel` abort, minimum duration filtering, PipeWire audio ducking, and Listening submap lifetime.
pub(crate) struct PttSessionManager {
    session: Arc<AsyncMutex<PttSlot>>,
    active_flag: AtomicBool,
    next_session_id: AtomicU64,
    submap: Arc<SubmapController>,
    ducker: Arc<AudioDucker>,
    min_ptt_duration_ms: u64,
}

impl PttSessionManager {
    #[cfg(test)]
    pub(crate) fn new(submap: Arc<SubmapController>, min_ptt_duration_ms: u64) -> Self {
        Self::with_ducker(submap, AudioDucker::disabled(), min_ptt_duration_ms)
    }

    pub(crate) fn with_ducker(
        submap: Arc<SubmapController>,
        ducker: Arc<AudioDucker>,
        min_ptt_duration_ms: u64,
    ) -> Self {
        Self {
            session: Arc::new(AsyncMutex::new(PttSlot::default())),
            active_flag: AtomicBool::new(false),
            next_session_id: AtomicU64::new(0),
            submap,
            ducker,
            min_ptt_duration_ms,
        }
    }

    pub(crate) fn is_active(&self) -> bool {
        self.active_flag.load(Ordering::SeqCst)
    }

    pub(crate) async fn start_hold<B, F1, F2, F3>(
        &self,
        backend: &B,
        on_barge_in: F1,
        on_wake_pause: F2,
        on_deferred_listening: F3,
    ) -> Result<PttStartOutcome, AudioError>
    where
        B: CaptureBackend + ?Sized,
        F1: FnOnce(),
        F2: Fn(bool),
        F3: FnOnce() + Send + 'static,
    {
        let mut guard = self.session.lock().await;
        guard.discarded_toggle = None;
        guard.discarded_hold = None;
        if guard.active.is_some() {
            return Ok(PttStartOutcome::AlreadyActive);
        }

        // On an idle hold with `min_ptt_duration_ms > 0`, start capturing immediately at t=0ms
        // (zero clipped speech!) but defer entering `orca_active` (and showing "Listening...")
        // by `min_ptt_duration_ms` so 3-key chords like Superwhisper's `Ctrl+Alt+Space` or
        // Omarchy's `Ctrl+Alt+Tab` / `Ctrl+Alt+Delete` pass through untouched.
        // During barge-in (`submap.is_active()` already true, e.g. while Speaking), acquire
        // immediately BEFORE cancelling so ref-count stays >= 1 with zero flicker.
        let defer_submap = self.min_ptt_duration_ms > 0 && !self.submap.is_active();
        let submap_guard = if defer_submap {
            None
        } else {
            Some(self.submap.enter().await)
        };

        // Acquire PipeWire duck lease BEFORE `on_barge_in()` so barge-in during Speaking keeps
        // ref-count >= 1 with zero mid-transition volume flapping (and drops cleanly on Err).
        let duck_lease = self.ducker.acquire();
        on_barge_in();
        on_wake_pause(true);

        let timing = TurnTiming::default();
        timing.mark(Stage::CaptureStart);
        let (started, focus) = tokio::join!(backend.start(), FocusTarget::capture());
        match started {
            Ok(()) => {
                self.active_flag.store(true, Ordering::SeqCst);
                let session_id = self.next_session_id.fetch_add(1, Ordering::Relaxed) + 1;
                if defer_submap {
                    let cancel = CancellationToken::new();
                    let session_arc = Arc::clone(&self.session);
                    let submap_arc = Arc::clone(&self.submap);
                    let delay = Duration::from_millis(self.min_ptt_duration_ms);
                    let task_cancel = cancel.clone();

                    guard.active = Some(ActivePttSession {
                        focus,
                        timing,
                        id: session_id,
                        source: PttSource::Hold,
                        submap_guard: None,
                        duck_lease: Some(duck_lease),
                        deferred_submap_cancel: Some(cancel),
                    });

                    tokio::spawn(async move {
                        tokio::select! {
                            biased;
                            _ = task_cancel.cancelled() => return,
                            _ = tokio::time::sleep(delay) => {}
                        }
                        {
                            let guard = session_arc.lock().await;
                            if task_cancel.is_cancelled()
                                || guard.active.as_ref().map(|s| s.id) != Some(session_id)
                            {
                                return;
                            }
                        }

                        // Enter submap outside session lock so stop_hold/cancel never blocks on IPC.
                        let mut maybe_guard = Some(submap_arc.enter().await);
                        let attached = {
                            let mut guard = session_arc.lock().await;
                            if !task_cancel.is_cancelled()
                                && guard.active.as_ref().map(|s| s.id) == Some(session_id)
                            {
                                if let Some(active) = guard.active.as_mut() {
                                    active.submap_guard = maybe_guard.take();
                                    active.deferred_submap_cancel = None;
                                    // Publish under the lock so a stop or reader failure
                                    // cannot be overwritten by a late listening state.
                                    on_deferred_listening();
                                    true
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        };

                        if !attached {
                            if let Some(stale_guard) = maybe_guard {
                                // Session ended while `submap.enter()` was in flight: release immediately.
                                stale_guard.release().await;
                            }
                        }
                    });

                    Ok(PttStartOutcome::StartedDeferred)
                } else {
                    guard.active = Some(ActivePttSession {
                        focus,
                        timing,
                        id: session_id,
                        source: PttSource::Hold,
                        submap_guard,
                        duck_lease: Some(duck_lease),
                        deferred_submap_cancel: None,
                    });
                    Ok(PttStartOutcome::StartedImmediate)
                }
            }
            Err(err) => {
                drop(duck_lease);
                on_wake_pause(false);
                drop(guard);
                if let Some(sg) = submap_guard {
                    sg.release().await;
                }
                Err(err)
            }
        }
    }

    // Transfer cancellation ownership before releasing the session lock. A new press
    // or Escape can then interrupt recognition even while the stop IPC is pending.
    async fn finish_capture<B: CaptureBackend + ?Sized, T>(
        &self,
        backend: &B,
        mut active: ActivePttSession,
        on_recorded: impl FnOnce(&mut Option<SubmapGuard>, TurnTiming, FocusTarget) -> T,
    ) -> Result<PttToggleAction<T>, AudioError> {
        self.active_flag.store(false, Ordering::SeqCst);
        if let Some(cancel) = active.deferred_submap_cancel.take() {
            cancel.cancel();
        }
        active.timing.mark(Stage::Release);
        let (stopped, released) = tokio::join!(backend.stop(), FocusTarget::capture());
        active.timing.mark(Stage::CaptureStopped);
        let result = match stopped {
            Ok(PttStopResult::Recorded(rec))
                if rec.duration_ms.max(0) as u64 >= self.min_ptt_duration_ms =>
            {
                let turn = on_recorded(
                    &mut active.submap_guard,
                    active.timing,
                    active.focus.through(released),
                );
                Ok(PttToggleAction::Recorded(
                    rec,
                    active.duck_lease.take(),
                    turn,
                ))
            }
            Ok(PttStopResult::Recorded(rec)) => Ok(PttToggleAction::TooShort {
                duration_ms: rec.duration_ms,
            }),
            Ok(PttStopResult::TooShort { duration_ms }) => {
                Ok(PttToggleAction::TooShort { duration_ms })
            }
            Err(err) => Err(err),
        };
        if let Some(sg) = active.submap_guard.take() {
            sg.release().await;
        }
        result
    }

    pub(crate) async fn stop_hold<B: CaptureBackend + ?Sized, T>(
        &self,
        backend: &B,
        on_recorded: impl FnOnce(&mut Option<SubmapGuard>, TurnTiming, FocusTarget) -> T,
    ) -> Result<PttStopAction<T>, AudioError> {
        let mut guard = self.session.lock().await;
        if guard
            .active
            .as_ref()
            .is_some_and(|active| active.source == PttSource::Toggle)
        {
            return Ok(PttStopAction::IgnoredToggleActive);
        }
        let Some(active) = guard.active.take() else {
            return Ok(match guard.discarded_hold.take() {
                Some(message) => PttStopAction::Discarded(message),
                None => PttStopAction::NotActive,
            });
        };
        match self.finish_capture(backend, active, on_recorded).await? {
            PttToggleAction::Recorded(rec, lease, turn) => {
                Ok(PttStopAction::Recorded(rec, lease, turn))
            }
            PttToggleAction::TooShort { duration_ms } => {
                Ok(PttStopAction::TooShort { duration_ms })
            }
            PttToggleAction::Started | PttToggleAction::Discarded(_) => {
                unreachable!("finish_capture cannot start a session")
            }
        }
    }

    pub(crate) async fn toggle<B, F1, F2, T>(
        &self,
        backend: &B,
        on_barge_in: F1,
        on_wake_pause: F2,
        on_recorded: impl FnOnce(&mut Option<SubmapGuard>, TurnTiming, FocusTarget) -> T,
    ) -> Result<PttToggleAction<T>, AudioError>
    where
        B: CaptureBackend + ?Sized,
        F1: FnOnce(),
        F2: Fn(bool),
    {
        let mut guard = self.session.lock().await;
        if let Some(active) = guard.active.take() {
            return self.finish_capture(backend, active, on_recorded).await;
        }
        // A stop toggle already in transit when the provider changed must
        // not silently reopen the microphone under the new provider.
        guard.discarded_hold = None;
        if let Some((_, message)) = guard
            .discarded_toggle
            .take()
            .filter(|(at, _)| at.elapsed() < Duration::from_secs(2))
        {
            return Ok(PttToggleAction::Discarded(message));
        }
        // Idle (or currently speaking): enter Listening immediately (0ms) with <2ms barge-in cancel.
        let submap_guard = self.submap.enter().await;
        let duck_lease = self.ducker.acquire();
        on_barge_in();
        on_wake_pause(true);

        let timing = TurnTiming::default();
        timing.mark(Stage::CaptureStart);
        let (started, focus) = tokio::join!(backend.start(), FocusTarget::capture());
        match started {
            Ok(()) => {
                self.active_flag.store(true, Ordering::SeqCst);
                let session_id = self.next_session_id.fetch_add(1, Ordering::Relaxed) + 1;
                guard.active = Some(ActivePttSession {
                    focus,
                    timing,
                    id: session_id,
                    source: PttSource::Toggle,
                    submap_guard: Some(submap_guard),
                    duck_lease: Some(duck_lease),
                    deferred_submap_cancel: None,
                });
                Ok(PttToggleAction::Started)
            }
            Err(err) => {
                drop(duck_lease);
                on_wake_pause(false);
                drop(guard);
                submap_guard.release().await;
                Err(err)
            }
        }
    }

    /// Aborts any active recording cleanly via `backend.abort()` (no WAV, no ASR) and
    /// releases its Listening submap hold (cancelling any pending deferred hold timer).
    /// Returns `true` if a recording was aborted.
    pub(crate) async fn abort_for_cancel<B>(&self, backend: &B) -> bool
    where
        B: CaptureBackend + ?Sized,
    {
        let mut guard = self.session.lock().await;
        self.abort_locked(backend, &mut guard).await
    }

    // PTT release transfers ownership to the active turn under this same
    // lock. A successful provider change must invalidate one or the other.
    pub(crate) async fn lock_for_change(&self) -> tokio::sync::MutexGuard<'_, PttSlot> {
        self.session.lock().await
    }

    pub(crate) async fn abort_locked<B: CaptureBackend + ?Sized>(
        &self,
        backend: &B,
        guard: &mut PttSlot,
    ) -> bool {
        let (active, had_capture) = {
            let mut active = guard.active.take();
            self.active_flag.store(false, Ordering::SeqCst);
            if let Some(ref mut sess) = active {
                sess.timing.mark(Stage::Cancel);
                if let Some(cancel) = sess.deferred_submap_cancel.take() {
                    cancel.cancel();
                }
            }
            let had_capture = active.is_some() || backend.is_active();
            if had_capture {
                backend.abort().await;
            }
            (active, had_capture)
        };

        if let Some(active) = active {
            active.timing.mark(Stage::CaptureStopped);
            if let Some(sg) = active.submap_guard {
                sg.release().await;
            }
        }
        had_capture
    }
}

#[derive(Default)]
pub(crate) struct WakeHoldInner {
    generation: u64,
    submap_guard: Option<SubmapGuard>,
    duck_lease: Option<AudioDuckLease>,
    watchdog_cancel: Option<CancellationToken>,
}

/// Manages the wake-word detection `SubmapGuard` + `AudioDuckLease` pair atomically under a single
/// lock with a monotonic `generation` counter and bounded failsafe watchdog so a wake detection
/// that races with PTT/cancel or never finishes can NEVER leak a PipeWire duck hold, prematurely
/// release a newer wake hold, or clobber a live PTT UI state.
pub(crate) struct WakeHoldState {
    inner: AsyncMutex<WakeHoldInner>,
    active: AtomicBool,
}

impl WakeHoldState {
    pub(crate) fn new() -> Self {
        Self {
            inner: AsyncMutex::new(WakeHoldInner::default()),
            active: AtomicBool::new(false),
        }
    }

    pub(crate) fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    /// Acquires fresh wake submap + duck holds ONLY if `still_valid()` remains true both before
    /// AND immediately after `submap.enter().await`, arming a generation-tagged bounded watchdog.
    /// Returns `true` if the hold was installed, or `false` if cancelled/raced (releasing any
    /// transiently entered submap immediately with zero leaked duck hold).
    pub(crate) async fn acquire_with_watchdog_if<C, F>(
        self: &Arc<Self>,
        submap: &Arc<SubmapController>,
        ducker: &Arc<AudioDucker>,
        watchdog_timeout: Duration,
        still_valid: C,
        on_timeout: F,
    ) -> bool
    where
        C: Fn() -> bool,
        F: FnOnce() + Send + 'static,
    {
        if !still_valid() {
            return false;
        }
        let submap_guard = submap.enter().await;

        let (gen, token, prev_submap) = {
            let mut inner = self.inner.lock().await;
            if !still_valid() {
                drop(inner);
                submap_guard.release().await;
                return false;
            }
            inner.generation = inner.generation.wrapping_add(1).max(1);
            let gen = inner.generation;
            // Acquire fresh duck lease BEFORE dropping any previous one so ref-count stays >= 1.
            let duck_lease = ducker.acquire();
            let _prev_duck = inner.duck_lease.replace(duck_lease);
            let prev_submap = inner.submap_guard.replace(submap_guard);
            let token = CancellationToken::new();
            if let Some(prev_tok) = inner.watchdog_cancel.replace(token.clone()) {
                prev_tok.cancel();
            }
            self.active.store(true, Ordering::Release);
            (gen, token, prev_submap)
        };

        if let Some(old) = prev_submap {
            old.release().await;
        }

        if !watchdog_timeout.is_zero() {
            let hold = Arc::clone(self);
            tokio::spawn(async move {
                tokio::select! {
                    biased;
                    _ = token.cancelled() => {}
                    _ = tokio::time::sleep(watchdog_timeout) => {
                        if hold.release_if_generation(gen).await {
                            warn!(
                                generation = gen,
                                timeout_ms = watchdog_timeout.as_millis() as u64,
                                "Wake hold watchdog fired; released lingering wake duck lease and submap"
                            );
                            on_timeout();
                        }
                    }
                }
            });
        }
        true
    }

    /// Releases the held wake submap + duck lease ONLY if the active generation still equals
    /// `expected_gen`, preventing a stale watchdog from ever tearing down a newer wake hold.
    pub(crate) async fn release_if_generation(&self, expected_gen: u64) -> bool {
        let guard = {
            let mut inner = self.inner.lock().await;
            if inner.generation != expected_gen
                || (inner.duck_lease.is_none() && inner.submap_guard.is_none())
            {
                return false;
            }
            inner.generation = inner.generation.wrapping_add(1).max(1);
            if let Some(tok) = inner.watchdog_cancel.take() {
                tok.cancel();
            }
            let _ = inner.duck_lease.take();
            self.active.store(false, Ordering::Release);
            inner.submap_guard.take()
        };
        if let Some(g) = guard {
            g.release().await;
        }
        true
    }

    /// Seamlessly hands off the wake `AudioDuckLease` to a completed wake command turn while
    /// advancing the generation, cancelling the watchdog, and releasing `SubmapGuard` (zero flap).
    pub(crate) async fn take_duck_lease_and_release_submap(
        &self,
        ducker: &Arc<AudioDucker>,
    ) -> AudioDuckLease {
        let (lease, guard) = {
            let mut inner = self.inner.lock().await;
            inner.generation = inner.generation.wrapping_add(1).max(1);
            if let Some(tok) = inner.watchdog_cancel.take() {
                tok.cancel();
            }
            let lease = inner.duck_lease.take().unwrap_or_else(|| ducker.acquire());
            let guard = inner.submap_guard.take();
            self.active.store(false, Ordering::Release);
            (lease, guard)
        };
        if let Some(g) = guard {
            g.release().await;
        }
        lease
    }

    /// Unconditionally advances generation, cancels any watchdog, drops any held wake
    /// `AudioDuckLease`, and releases `SubmapGuard`. Safe to call after a new PTT duck lease is
    /// acquired (ref-count `2 -> 1`, zero volume flapping).
    pub(crate) async fn release(&self) {
        let _ = self.release_returning_was_active().await;
    }

    /// Variant of [`Self::release`] returning `true` if a wake hold (duck lease, submap guard, or
    /// watchdog) was active when released.
    pub(crate) async fn release_returning_was_active(&self) -> bool {
        let (was_active, guard) = {
            let mut inner = self.inner.lock().await;
            let active = inner.watchdog_cancel.is_some()
                || inner.duck_lease.is_some()
                || inner.submap_guard.is_some();
            inner.generation = inner.generation.wrapping_add(1).max(1);
            if let Some(tok) = inner.watchdog_cancel.take() {
                tok.cancel();
            }
            let _ = inner.duck_lease.take();
            self.active.store(false, Ordering::Release);
            (active, inner.submap_guard.take())
        };
        if let Some(g) = guard {
            g.release().await;
        }
        was_active
    }
}

pub(crate) struct AwaitingFollowupGuard {
    flag: Arc<AtomicBool>,
    ui: Arc<UiStatePublisher>,
    ui_gen: AtomicU64,
}

impl AwaitingFollowupGuard {
    pub(crate) fn new(flag: &Arc<AtomicBool>, ui: Arc<UiStatePublisher>) -> Self {
        flag.store(true, Ordering::SeqCst);
        Self {
            flag: Arc::clone(flag),
            ui,
            ui_gen: AtomicU64::new(0),
        }
    }

    pub(crate) fn set_ui_gen(&self, gen: u64) {
        self.ui_gen.store(gen, Ordering::SeqCst);
    }

    pub(crate) fn disarm_idle_on_drop(&self) {
        self.ui_gen.store(0, Ordering::SeqCst);
    }
}

impl Drop for AwaitingFollowupGuard {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::SeqCst);
        self.ui.clear_awaiting_followup_if_set();
        let expected_gen = self.ui_gen.swap(0, Ordering::SeqCst);
        if expected_gen != 0 {
            self.ui.transition_to_idle_if_gen(expected_gen);
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct BargeInCapture {
    pub(crate) wav_path: PathBuf,
    pub(crate) duration_ms: i64,
    pub(crate) ui_gen: u64,
}
