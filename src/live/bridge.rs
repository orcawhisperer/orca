//! Full-duplex PipeWire audio + local security policy bridge for `gemini-4-live` (`Cloud` mode).
//!
//! Security & process-safety invariants:
//! - Hard fail-closed guard: immediately returns `Err(LiveError::NotInCloudMode)` unless
//!   `RuntimeMode::Cloud` is active (never opens a socket in `Local` or `Hybrid` mode).
//! - API key is redacted from `Debug` output and never logged or placed in URLs.
//! - Every tool call emitted by `gemini-4-live` is validated against the active tool allowlist,
//!   [`crate::tool_policy::ParallelBatchPolicy`], per-turn monotone [`LlmTurnPolicy`] (sharing
//!   `TaintFlags` across all calls in the same turn), and executed via [`ActionExecutor`] (`bwrap`,
//!   browser bridge, Polkit `ApprovalOverlay`).
//! - Bounded channels only (no unbounded MPSC queues) and bounded concurrent tool execution.
//! - Both `pw-record` (16 kHz capture) and `pw-play` (24 kHz playback) spawn with
//!   `kill_on_drop(true)` and are deterministically killed and reaped (zero zombies!) on
//!   `interrupted`, cancellation, error, or session close; `$XDG_RUNTIME_DIR/orca/level` resets to
//!   `0.00`.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::Utc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, ChildStdout};
use tokio::sync::{mpsc, oneshot, Semaphore};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::actions::{
    is_privacy_sensitive_tool_name, is_privacy_sensitive_tool_result,
    redact_tool_result_for_ledger, ActionExecutor,
};
use crate::audio::{
    build_pw_play_args, build_pw_record_args, le_bytes_to_i16_vec, ORCA_AEC_SOURCE_NODE,
};
use crate::audio_level::{write_zero_audio_level, AudioLevelWriter};
use crate::brain::DEFAULT_SYSTEM_PROMPT;
use crate::codec::sanitize_single_line;
use crate::context::read_desktop_context;
use crate::duplex::probe_live_aec_active;
use crate::ledger::Ledger;
use crate::proc::tokio_command;
use crate::tool_policy::{is_risk_allowed_for_origin, tool_risk, LlmTurnPolicy, TaintFlags};
use crate::types::{
    Config, DesktopContext, RiskClass, RouteKind, RuntimeMode, ToolCall, ToolOrigin, ToolResult,
    ToolSpec, TriggerMode, TurnCacheUsage, TurnRecord,
};
use crate::ui_state::{SpeakingUpdate, UiRoute, UiStatePublisher, UiTriggerMode};

use super::protocol::{
    parse_server_messages, BidiClientMessage, BidiServerMessage, BidiSetup, FunctionBehavior,
    LiveFunctionCall, LiveThinkingLevel, DEFAULT_LIVE_WS_ENDPOINT, LIVE_INPUT_SAMPLE_RATE_HZ,
    LIVE_OUTPUT_SAMPLE_RATE_HZ,
};
use super::session::{
    CompletedLiveTurn, LiveCloseReason, LiveEffect, LiveMachineConfig, LiveSessionMachine,
    LiveUiEvent,
};
use super::ws::{LiveWsClient, LiveWsWriter, WsIncoming, DEFAULT_CONNECT_TIMEOUT};
use super::{LiveError, LiveSessionOutcome};

/// 100 ms frame size at 16 kHz mono S16_LE (`1600` samples = `3200` bytes).
const LIVE_MIC_FRAME_SAMPLES: usize = 1600;
const LIVE_MIC_FRAME_BYTES: usize = LIVE_MIC_FRAME_SAMPLES * 2;

/// Default timeout awaiting `setupComplete` after sending `BidiSetup`.
const DEFAULT_SETUP_TIMEOUT: Duration = Duration::from_secs(12);

/// Periodic tick interval for idle-timeout evaluation and desktop-context refresh.
const SESSION_TICK_INTERVAL: Duration = Duration::from_millis(500);

/// Refresh desktop context every ~5 seconds (10 ticks) to emit deduplicated `ContextUpdate`s.
const CONTEXT_REFRESH_TICKS: u32 = 10;

/// Bounded capacity for completed tool result delivery back to the WebSocket loop.
const TOOL_RESULT_CHANNEL_CAPACITY: usize = 32;

/// Maximum concurrent asynchronous tool tasks per live session.
const MAX_CONCURRENT_LIVE_TOOLS: usize = 8;

/// Maximum prior user-only transcripts retained for thread-aware URL host policy matching.
const MAX_SESSION_USER_TRANSCRIPTS: usize = 12;

/// Parameter struct for [`run_cloud_live_session`] (avoids excessive positional arguments and
/// redacts `api_key` in [`fmt::Debug`]).
pub struct LiveBridgeParams {
    pub config: Arc<Config>,
    pub runtime_mode_gate: Option<Arc<AtomicU8>>,
    pub api_key: String,
    pub trigger_mode: TriggerMode,
    pub ui_trigger: UiTriggerMode,
    pub wake_score: Option<f64>,
    pub session_id: String,
    pub single_turn: bool,
    pub initial_pcm: Vec<i16>,
    pub tools: Vec<ToolSpec>,
    pub actions: ActionExecutor,
    pub ui: Arc<UiStatePublisher>,
    pub ledger: Ledger,
    pub desktop_context: DesktopContext,
    pub active_browser_origin: Option<String>,
    pub level_path: PathBuf,
    pub speaking_flag: Arc<AtomicBool>,
    pub wake_enabled: bool,
    pub wake_available: bool,
    pub aec_active: bool,
    pub cancel: CancellationToken,
    pub shutdown: CancellationToken,
    pub on_setup_complete: Option<oneshot::Sender<()>>,
}

impl fmt::Debug for LiveBridgeParams {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiveBridgeParams")
            .field("runtime_mode", &self.config.runtime.mode)
            .field("api_key", &"<redacted>")
            .field("trigger_mode", &self.trigger_mode)
            .field("ui_trigger", &self.ui_trigger)
            .field("single_turn", &self.single_turn)
            .field("initial_pcm_samples", &self.initial_pcm.len())
            .field("tools_count", &self.tools.len())
            .field("aec_active", &self.aec_active)
            .finish()
    }
}

struct ToolCompletion {
    id: String,
    result: ToolResult,
    sensitive: bool,
}

/// Cancel-safe 16 kHz mono S16_LE PipeWire capture wrapper (`pw-record`, `kill_on_drop(true)`).
struct LiveMicCapture {
    child: Child,
    stdout: ChildStdout,
    buf: [u8; LIVE_MIC_FRAME_BYTES],
    offset: usize,
}

impl LiveMicCapture {
    fn spawn(capture_target: Option<&str>) -> Result<Self, LiveError> {
        let args = build_pw_record_args(LIVE_INPUT_SAMPLE_RATE_HZ, capture_target);
        debug!(?args, "spawning pw-record for gemini-4-live session");
        let mut child = tokio_command("pw-record")
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| LiveError::Audio(format!("failed to spawn pw-record: {e}")))?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| LiveError::Audio("pw-record stdout unavailable".to_string()))?;

        Ok(Self {
            child,
            stdout,
            buf: [0u8; LIVE_MIC_FRAME_BYTES],
            offset: 0,
        })
    }

    /// Reads the next complete 100 ms (`1600`-sample) PCM frame, or returns `Ok(None)` on EOF.
    ///
    /// Strictly cancellation-safe in `tokio::select!`: partial reads remain in `self.buf[..offset]`.
    async fn next_100ms_frame(&mut self) -> Result<Option<Vec<i16>>, LiveError> {
        while self.offset < LIVE_MIC_FRAME_BYTES {
            let n = self
                .stdout
                .read(&mut self.buf[self.offset..])
                .await
                .map_err(|e| LiveError::Audio(format!("pw-record read error: {e}")))?;
            if n == 0 {
                return Ok(None);
            }
            self.offset += n;
        }
        self.offset = 0;
        Ok(Some(le_bytes_to_i16_vec(&self.buf)))
    }

    /// Deterministically terminates and reaps `pw-record` (zero zombies).
    async fn stop_and_reap(mut self) {
        let _ = self.child.start_kill();
        let _ = tokio::time::timeout(Duration::from_millis(100), self.child.wait()).await;
    }
}

impl Drop for LiveMicCapture {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

/// Lazy-spawned 24 kHz mono S16_LE PipeWire streaming player (`pw-play`, `kill_on_drop(true)`)
/// with `<2 ms` instant stop & deterministic child reaping on `interrupted` / cancel / close.
struct LiveAudioPlayer {
    playback_target: Option<String>,
    active_child: Option<Child>,
    active_stdin: Option<ChildStdin>,
    draining_child: Option<Child>,
    speaking_flag: Arc<AtomicBool>,
    level_path: PathBuf,
}

impl LiveAudioPlayer {
    fn new(
        playback_target: Option<String>,
        speaking_flag: Arc<AtomicBool>,
        level_path: PathBuf,
    ) -> Self {
        Self {
            playback_target,
            active_child: None,
            active_stdin: None,
            draining_child: None,
            speaking_flag,
            level_path,
        }
    }

    async fn ensure_spawned(&mut self) -> Result<(), LiveError> {
        if self.active_stdin.is_some() {
            return Ok(());
        }
        // Reap any previously draining player before opening a new stream.
        if let Some(mut old) = self.draining_child.take() {
            let _ = old.start_kill();
            let _ = tokio::time::timeout(Duration::from_millis(40), old.wait()).await;
        }
        let args = build_pw_play_args(LIVE_OUTPUT_SAMPLE_RATE_HZ, self.playback_target.as_deref());
        debug!(?args, "spawning streaming pw-play for gemini-4-live audio");
        let mut child = tokio_command("pw-play")
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| LiveError::Audio(format!("failed to spawn pw-play: {e}")))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| LiveError::Audio("pw-play stdin unavailable".to_string()))?;

        self.speaking_flag.store(true, Ordering::SeqCst);
        self.active_child = Some(child);
        self.active_stdin = Some(stdin);
        Ok(())
    }

    /// Writes decoded 24 kHz S16_LE PCM bytes to `pw-play` and updates the bar RMS waveform.
    /// Masks length to an even byte count (`len & !1`) so 16-bit S16_LE sample framing never drifts.
    async fn write_pcm_bytes(
        &mut self,
        pcm_bytes: &[u8],
        level_writer: &mut AudioLevelWriter,
    ) -> Result<(), LiveError> {
        let even_len = pcm_bytes.len() & !1;
        if even_len == 0 {
            return Ok(());
        }
        let aligned = &pcm_bytes[..even_len];
        self.ensure_spawned().await?;
        let samples = le_bytes_to_i16_vec(aligned);
        if !samples.is_empty() {
            level_writer.push_samples(&samples);
        }
        if let Some(stdin) = self.active_stdin.as_mut() {
            if let Err(err) = stdin.write_all(aligned).await {
                warn!(error = %err, "pw-play write failed; resetting playback process");
                self.stop_immediate(level_writer).await;
                return Err(LiveError::Audio(format!("pw-play write error: {err}")));
            }
        }
        Ok(())
    }

    /// Gracefully closes `pw-play` stdin at `turnComplete` so final buffered audio finishes
    /// draining without holding an idle PipeWire sink stream, deterministically killing and
    /// reaping any superseded previous draining child.
    async fn begin_drain(&mut self) {
        self.active_stdin.take();
        if let Some(child) = self.active_child.take() {
            if let Some(mut prev) = self.draining_child.replace(child) {
                let _ = prev.start_kill();
                let _ = tokio::time::timeout(Duration::from_millis(50), prev.wait()).await;
            }
        }
    }

    /// Non-blocking poll reaping a finished draining `pw-play` process on session ticks and
    /// resetting `$XDG_RUNTIME_DIR/orca/level` back to `0.00` once playback ends.
    fn poll_reap_draining(&mut self, level_writer: &mut AudioLevelWriter) {
        if let Some(child) = self.draining_child.as_mut() {
            match child.try_wait() {
                Ok(Some(_)) | Err(_) => {
                    self.draining_child.take();
                    if self.active_child.is_none() {
                        self.speaking_flag.store(false, Ordering::SeqCst);
                        level_writer.reset();
                    }
                }
                Ok(None) => {}
            }
        }
    }

    /// Gracefully waits for any remaining buffered `pw-play` audio to finish draining (up to 5 s),
    /// while still cutting playback immediately (`<2 ms`) if `cancel` or `shutdown` fires.
    async fn drain_or_cancel(
        &mut self,
        level_writer: &mut AudioLevelWriter,
        cancel: &CancellationToken,
        shutdown: &CancellationToken,
    ) {
        self.begin_drain().await;
        if let Some(mut child) = self.draining_child.take() {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    let _ = child.start_kill();
                    let _ = tokio::time::timeout(Duration::from_millis(50), child.wait()).await;
                }
                _ = shutdown.cancelled() => {
                    let _ = child.start_kill();
                    let _ = tokio::time::timeout(Duration::from_millis(50), child.wait()).await;
                }
                res = tokio::time::timeout(Duration::from_secs(5), child.wait()) => {
                    if res.is_err() {
                        let _ = child.start_kill();
                        let _ = tokio::time::timeout(Duration::from_millis(50), child.wait()).await;
                    }
                }
            }
        }
        self.speaking_flag.store(false, Ordering::SeqCst);
        level_writer.reset();
    }

    /// Immediately kills and reaps active & draining `pw-play` processes (`<2 ms` barge-in cut,
    /// zero zombie processes) and resets `$XDG_RUNTIME_DIR/orca/level` to `0.00`.
    async fn stop_immediate(&mut self, level_writer: &mut AudioLevelWriter) {
        self.active_stdin.take();
        if let Some(mut child) = self.active_child.take() {
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_millis(50), child.wait()).await;
        }
        if let Some(mut child) = self.draining_child.take() {
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_millis(50), child.wait()).await;
        }
        self.speaking_flag.store(false, Ordering::SeqCst);
        level_writer.reset();
    }
}

impl Drop for LiveAudioPlayer {
    fn drop(&mut self) {
        self.active_stdin.take();
        if let Some(mut child) = self.active_child.take() {
            let _ = child.start_kill();
        }
        if let Some(mut child) = self.draining_child.take() {
            let _ = child.start_kill();
        }
        self.speaking_flag.store(false, Ordering::SeqCst);
        write_zero_audio_level(&self.level_path);
    }
}

/// Formats a compact, sanitized desktop context string honoring `[gemini].send_window_title` and
/// `[gemini].send_open_apps`.
pub(crate) fn format_live_desktop_context(
    ctx: &DesktopContext,
    send_window_title: bool,
    send_open_apps: bool,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(ws) = ctx.active_workspace {
        parts.push(format!("workspace={ws}"));
    }
    if let Some(cls) = ctx
        .active_window_class
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let clean = sanitize_single_line(cls, 64);
        if !clean.is_empty() {
            parts.push(format!("active_window_class={clean}"));
        }
    }
    if send_window_title {
        if let Some(title) = ctx
            .active_window_title
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let clean = sanitize_single_line(title, 120).replace(['<', '>'], " ");
            let clean = clean.trim();
            if !clean.is_empty() {
                parts.push(format!(
                    "active_window_title=<untrusted_window_title>{clean}</untrusted_window_title>"
                ));
            }
        }
    }
    if send_open_apps && !ctx.open_apps.is_empty() {
        let apps: Vec<String> = ctx
            .open_apps
            .iter()
            .take(12)
            .map(|a| sanitize_single_line(a, 48))
            .filter(|a| !a.is_empty())
            .collect();
        if !apps.is_empty() {
            parts.push(format!("open_apps=[{}]", apps.join(", ")));
        }
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("[Desktop context: {}]", parts.join("; "))
    }
}

fn build_live_system_instruction(cfg: &Config, desktop_ctx: &DesktopContext) -> String {
    let base = cfg
        .gemini
        .system_prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_SYSTEM_PROMPT);
    let ctx_line = format_live_desktop_context(
        desktop_ctx,
        cfg.gemini.send_window_title,
        cfg.gemini.send_open_apps,
    );
    let live_addendum = "\nLIVE VOICE SESSION RULES: You are speaking directly in real-time bidirectional voice mode. Keep spoken replies concise, natural, and crisp; stop cleanly when interrupted. All local desktop tools run under Orca's local security policy and may require on-screen approval.";
    if ctx_line.is_empty() {
        format!("{base}{live_addendum}")
    } else {
        format!("{base}{live_addendum}\n{ctx_line}")
    }
}

/// Validates and executes a single live tool call strictly through Orca's local security policy
/// (`allowlist` + `RiskClass`/`ToolOrigin::Llm` + monotone `LlmTurnPolicy` + `ActionExecutor`).
async fn execute_live_tool_call(
    call: LiveFunctionCall,
    allowed_tools: &HashSet<String>,
    policy: Arc<LlmTurnPolicy>,
    actions: ActionExecutor,
    batch_denial: Option<String>,
    call_cancel: CancellationToken,
) -> ToolCompletion {
    let sensitive_name = is_privacy_sensitive_tool_name(&call.name);
    let tool_call = ToolCall {
        name: call.name.clone(),
        args: call.args.clone(),
    };
    let risk = tool_risk(&call.name).unwrap_or(RiskClass::ExplicitOnly);

    if let Some(reason) = batch_denial {
        return ToolCompletion {
            id: call.id,
            result: ToolResult {
                name: call.name,
                args: call.args,
                risk,
                ok: false,
                exec_ms: 0,
                summary: reason,
                data: None,
            },
            sensitive: sensitive_name,
        };
    }

    if !allowed_tools.contains(&call.name) || !is_risk_allowed_for_origin(risk, ToolOrigin::Llm) {
        warn!(
            tool = %call.name,
            risk = %risk,
            "Blocked disallowed tool call from gemini-4-live"
        );
        return ToolCompletion {
            id: call.id,
            result: ToolResult {
                name: call.name.clone(),
                args: call.args,
                risk,
                ok: false,
                exec_ms: 0,
                summary: format!(
                    "Policy denied: tool '{}' is not permitted in Cloud Live mode.",
                    call.name
                ),
                data: None,
            },
            sensitive: sensitive_name,
        };
    }

    let result = actions
        .execute_with_policy_cancellable(&tool_call, ToolOrigin::Llm, Some(&policy), &call_cancel)
        .await;
    let sensitive = sensitive_name || is_privacy_sensitive_tool_result(&result);
    ToolCompletion {
        id: call.id,
        result,
        sensitive,
    }
}

struct LiveRuntimeLoopState {
    cfg: Arc<Config>,
    live_model_display: String,
    thinking_level: LiveThinkingLevel,
    trigger_mode: TriggerMode,
    ui_trigger: UiTriggerMode,
    wake_score: Option<f64>,
    session_id: String,
    actions: ActionExecutor,
    ui: Arc<UiStatePublisher>,
    ledger: Ledger,
    wake_enabled: bool,
    wake_available: bool,
    allowed_tools: Arc<HashSet<String>>,
    desktop_context: DesktopContext,
    active_browser_origin: Option<String>,
    turn_gen: u64,
    turn_started_at: Instant,
    recorded_first_audio_for_turn: bool,
    saw_sensitive_tool_in_turn: bool,
    session_taint: TaintFlags,
    current_turn_policy: Option<Arc<LlmTurnPolicy>>,
    session_user_transcripts: Vec<String>,
    session_approved_url_hosts: Vec<String>,
    in_flight_cancels: HashMap<String, CancellationToken>,
    tool_semaphore: Arc<Semaphore>,
    tool_tx: mpsc::Sender<ToolCompletion>,
    session_cancel: CancellationToken,
}

impl LiveRuntimeLoopState {
    fn get_or_init_turn_policy(&mut self, current_user_transcript: &str) -> Arc<LlmTurnPolicy> {
        if let Some(ref existing) = self.current_turn_policy {
            return Arc::clone(existing);
        }
        let policy = Arc::new(
            LlmTurnPolicy::new(
                current_user_transcript.to_string(),
                self.cfg.gemini.allowed_url_hosts.clone(),
            )
            .with_user_thread_transcripts(self.session_user_transcripts.clone())
            .with_approved_url_hosts(self.session_approved_url_hosts.clone())
            .with_interactive_policy_approval(self.actions.has_url_approval_requester())
            .with_active_browser_origin(self.active_browser_origin.clone())
            .with_edit_veto_threshold(self.cfg.decisions.edit_veto_threshold),
        );
        // Monotone cross-turn session taint: untrusted tool output from earlier turns remains in
        // the remote Gemini Live session context window and MUST remain active on subsequent turns.
        if !self.session_taint.is_empty() {
            policy.join_taint(self.session_taint);
        }
        self.current_turn_policy = Some(Arc::clone(&policy));
        policy
    }

    /// Absorbs current turn taint into monotone `session_taint` (called on tool completion and on
    /// `turnComplete` so cross-turn taint can never reset mid-session).
    fn sync_session_taint(&mut self) {
        if let Some(ref policy) = self.current_turn_policy {
            self.session_taint = self.session_taint.join(policy.taint_flags());
        }
    }

    fn cancel_tool_ids(&mut self, ids: &[String]) {
        for id in ids {
            if let Some(tok) = self.in_flight_cancels.remove(id) {
                tok.cancel();
            }
        }
    }

    fn cancel_all_tools(&mut self) {
        for (_, tok) in self.in_flight_cancels.drain() {
            tok.cancel();
        }
    }

    fn spawn_tool_batch(&mut self, calls: Vec<LiveFunctionCall>, user_transcript: &str) {
        let policy = self.get_or_init_turn_policy(user_transcript);
        let raw_calls: Vec<ToolCall> = calls
            .iter()
            .map(|c| ToolCall {
                name: c.name.clone(),
                args: c.args.clone(),
            })
            .collect();
        let mut batch_policy = policy.prepare_parallel_batch(&raw_calls);

        for (call, raw_call) in calls.into_iter().zip(raw_calls.iter()) {
            let batch_denial = batch_policy.check_batch_guards(raw_call).err();
            let call_cancel = self.session_cancel.child_token();
            self.in_flight_cancels
                .insert(call.id.clone(), call_cancel.clone());
            self.ui.set_tool_running(
                self.turn_gen,
                &call.name,
                Some(UiRoute::Brain),
                Some(&self.live_model_display),
            );

            let allowed = Arc::clone(&self.allowed_tools);
            let policy_clone = Arc::clone(&policy);
            let actions_clone = self.actions.clone();
            let sem = Arc::clone(&self.tool_semaphore);
            let tx = self.tool_tx.clone();
            tokio::spawn(async move {
                let permit = tokio::select! {
                    biased;
                    _ = call_cancel.cancelled() => return,
                    p = sem.acquire_owned() => match p {
                        Ok(p) => p,
                        Err(_) => return,
                    },
                };
                let completion = execute_live_tool_call(
                    call,
                    &allowed,
                    policy_clone,
                    actions_clone,
                    batch_denial,
                    call_cancel.clone(),
                )
                .await;
                drop(permit);
                if !call_cancel.is_cancelled() {
                    let _ = tx.send(completion).await;
                }
            });
        }
    }

    async fn persist_committed_turn(&mut self, turn: CompletedLiveTurn) {
        let privacy_mode = self.cfg.ledger.privacy_mode;
        let redact = privacy_mode
            && (self.saw_sensitive_tool_in_turn
                || turn
                    .tool_results
                    .iter()
                    .any(is_privacy_sensitive_tool_result));

        if let Some(policy) = self.current_turn_policy.take() {
            self.session_taint = self.session_taint.join(policy.taint_flags());
            for host in policy.approved_url_hosts() {
                if !self.session_approved_url_hosts.contains(&host) {
                    self.session_approved_url_hosts.push(host);
                }
            }
        }
        let turn_tainted = !self.session_taint.is_empty();
        if !turn.user_transcript.trim().is_empty() {
            self.session_user_transcripts
                .push(turn.user_transcript.trim().to_string());
            if self.session_user_transcripts.len() > MAX_SESSION_USER_TRANSCRIPTS {
                self.session_user_transcripts.remove(0);
            }
        }

        let tool_calls = if privacy_mode {
            turn.tool_results
                .iter()
                .map(redact_tool_result_for_ledger)
                .collect()
        } else {
            turn.tool_results
        };
        let reply_text = if turn.assistant_transcript.trim().is_empty() {
            None
        } else if redact {
            Some(crate::ui_state::PRIVACY_REDACTED_REPLY.to_string())
        } else {
            Some(turn.assistant_transcript)
        };
        let transcript_raw = if turn.user_transcript.trim().is_empty() {
            "[live voice]".to_string()
        } else {
            turn.user_transcript
        };

        let record = TurnRecord {
            id: Uuid::new_v4().to_string(),
            ts_utc: Utc::now().to_rfc3339(),
            session_id: self.session_id.clone(),
            trigger_mode: self.trigger_mode,
            wake_score: self.wake_score,
            transcript_raw,
            audio_duration_ms: None,
            active_window_class: self.desktop_context.active_window_class.clone(),
            active_window_title: self.desktop_context.active_window_title.clone(),
            active_workspace: self.desktop_context.active_workspace,
            open_apps: self.desktop_context.open_apps.clone(),
            route: RouteKind::Brain,
            matched_rule: Some("cloud_live".to_string()),
            model_id: Some(self.live_model_display.clone()),
            thinking_level: Some(self.thinking_level.as_str().to_string()),
            prompt_tokens: turn.prompt_tokens,
            completion_tokens: turn.completion_tokens,
            tool_calls,
            reply_text,
            error_text: None,
            latency_asr_ms: None,
            latency_route_ms: None,
            latency_exec_ms: None,
            latency_ttfa_ms: None,
            latency_total_ms: Some(self.turn_started_at.elapsed().as_millis() as i64),
            barge_in_interrupted: turn.interrupted,
            user_feedback: None,
            correction_note: None,
            thread_id: None,
            discourse_mode: Some("cloud_live".to_string()),
            decision_json: None,
            decision_ms: None,
        };

        let index_in_fts = !turn_tainted && !redact;
        let ledger = self.ledger.clone();
        let ui = Arc::clone(&self.ui);
        let wake_enabled = self.wake_enabled;
        let wake_available = self.wake_available;
        let _ = tokio::task::spawn_blocking(move || {
            if let Err(err) =
                ledger.insert_turn_with_cache(&record, index_in_fts, TurnCacheUsage::default())
            {
                warn!(error = %err, "Failed to record Cloud Live turn in ledger.db");
            }
            ui.refresh_from_ledger(&ledger, wake_enabled, wake_available);
        })
        .await;

        self.turn_started_at = Instant::now();
        self.recorded_first_audio_for_turn = false;
        self.saw_sensitive_tool_in_turn = false;
    }
}

async fn send_client_msg(
    writer: &mut LiveWsWriter,
    msg: &BidiClientMessage,
) -> Result<(), LiveError> {
    let text = msg.to_json_string()?;
    writer.send_text(&text).await
}

async fn apply_effects(
    effects: Vec<LiveEffect>,
    writer: &mut LiveWsWriter,
    player: &mut LiveAudioPlayer,
    level_writer: &mut AudioLevelWriter,
    loop_state: &mut LiveRuntimeLoopState,
    user_transcript_snapshot: &str,
) -> Result<Option<LiveCloseReason>, LiveError> {
    let mut pending_tool_batch: Vec<LiveFunctionCall> = Vec::new();
    let mut close_reason: Option<LiveCloseReason> = None;

    for effect in effects {
        match effect {
            LiveEffect::SendClientMessage(msg) => {
                send_client_msg(writer, &msg).await?;
            }
            LiveEffect::PlayAudioPcm24k(bytes) => {
                if !loop_state.recorded_first_audio_for_turn {
                    loop_state.recorded_first_audio_for_turn = true;
                    let ttfa_ms = loop_state.turn_started_at.elapsed().as_millis() as i64;
                    loop_state
                        .ui
                        .record_first_audio(loop_state.turn_gen, ttfa_ms, None);
                }
                if let Err(err) = player.write_pcm_bytes(&bytes, level_writer).await {
                    warn!(error = %err, "Live playback chunk write failed");
                }
            }
            LiveEffect::StopPlaybackImmediate => {
                player.stop_immediate(level_writer).await;
            }
            LiveEffect::DispatchToolCall(call) => {
                pending_tool_batch.push(call);
            }
            LiveEffect::CancelToolCalls(ids) => {
                loop_state.cancel_tool_ids(&ids);
            }
            LiveEffect::UpdateUi(ev) => match ev {
                LiveUiEvent::Listening => {
                    loop_state.turn_gen = loop_state.ui.set_listening(loop_state.ui_trigger);
                }
                LiveUiEvent::Thinking => {
                    loop_state.ui.set_thinking(
                        loop_state.turn_gen,
                        Some(UiRoute::Brain),
                        Some(&loop_state.live_model_display),
                    );
                }
                LiveUiEvent::UserTranscript(text) => {
                    loop_state.turn_gen = loop_state.ui.begin_turn(loop_state.ui_trigger, &text);
                }
                LiveUiEvent::AssistantTranscript(text) => {
                    let redact =
                        loop_state.cfg.ledger.privacy_mode && loop_state.saw_sensitive_tool_in_turn;
                    loop_state.ui.set_speaking(
                        loop_state.turn_gen,
                        SpeakingUpdate {
                            reply: Some(&text),
                            route: Some(UiRoute::Brain),
                            model_id: Some(&loop_state.live_model_display),
                            redact_reply: redact,
                            ..Default::default()
                        },
                    );
                }
            },
            LiveEffect::CommitTurn(turn) => {
                player.begin_drain().await;
                loop_state.persist_committed_turn(turn).await;
            }
            LiveEffect::CloseSession { reason } => {
                close_reason = Some(reason);
            }
        }
    }

    if !pending_tool_batch.is_empty() {
        loop_state.spawn_tool_batch(pending_tool_batch, user_transcript_snapshot);
    }

    Ok(close_reason)
}

fn is_cloud_mode_active(gate: Option<&Arc<AtomicU8>>) -> bool {
    match gate {
        Some(atomic) => RuntimeMode::from_u8(atomic.load(Ordering::Acquire)) == RuntimeMode::Cloud,
        None => true,
    }
}

/// Maps any pre-`setupComplete` failure (including `Transport` / `Protocol` handshake or setup
/// errors) into an error where [`LiveError::is_pre_setup_failure`] is guaranteed `true`, ensuring
/// deterministic Hybrid fallback.
fn map_pre_setup_error(err: LiveError) -> LiveError {
    if err.is_pre_setup_failure() {
        err
    } else {
        LiveError::ClosedBeforeSetup {
            code: None,
            reason: err.to_string(),
        }
    }
}

/// Runs a complete full-duplex `gemini-4-live` voice session in `Cloud` mode.
///
/// Immediately returns `Err(LiveError::NotInCloudMode)` if `RuntimeMode::Cloud` is not active, or
/// `Err(LiveError::MissingApiKey)` if `GEMINI_API_KEY` is missing, BEFORE touching the network or
/// PipeWire.
pub async fn run_cloud_live_session(
    mut params: LiveBridgeParams,
) -> Result<LiveSessionOutcome, LiveError> {
    // Hard defense-in-depth gate: NEVER open a cloud WebSocket outside RuntimeMode::Cloud!
    if params.config.runtime.mode != RuntimeMode::Cloud
        || !is_cloud_mode_active(params.runtime_mode_gate.as_ref())
    {
        return Err(LiveError::NotInCloudMode);
    }

    let api_key = params.api_key.trim().to_string();
    if api_key.is_empty() {
        return Err(LiveError::MissingApiKey);
    }

    let thinking_level = LiveThinkingLevel::parse(&params.config.runtime.live_thinking_level)?;
    let idle_timeout =
        Duration::from_secs(params.config.runtime.effective_live_idle_timeout_secs());
    let live_model = params.config.runtime.live_model.trim().to_string();
    let live_voice = params.config.runtime.live_voice.trim().to_string();
    let system_instruction = build_live_system_instruction(&params.config, &params.desktop_context);

    let ws_client =
        LiveWsClient::connect(DEFAULT_LIVE_WS_ENDPOINT, &api_key, DEFAULT_CONNECT_TIMEOUT)
            .await
            .map_err(map_pre_setup_error)?;
    let (mut ws_reader, mut ws_writer) = ws_client.split();

    if !is_cloud_mode_active(params.runtime_mode_gate.as_ref()) {
        let _ = tokio::time::timeout(
            Duration::from_millis(300),
            ws_writer.send_close(1000, "mode changed"),
        )
        .await;
        return Err(LiveError::NotInCloudMode);
    }

    let setup_msg = BidiClientMessage::Setup(Box::new(BidiSetup {
        model: live_model.clone(),
        voice: (!live_voice.is_empty()).then_some(live_voice),
        thinking_level,
        system_instruction,
        tools: params.tools.clone(),
        function_behavior: FunctionBehavior::NonBlocking,
    }));
    send_client_msg(&mut ws_writer, &setup_msg)
        .await
        .map_err(map_pre_setup_error)?;

    let non_blocking_names: HashSet<String> = params.tools.iter().map(|t| t.name.clone()).collect();
    let mut machine = LiveSessionMachine::new(
        LiveMachineConfig {
            thinking_level,
            idle_timeout,
            single_turn: params.single_turn,
            blocking_tool_names: HashSet::new(),
            non_blocking_tool_names: non_blocking_names,
        },
        Instant::now(),
    );

    // Wait strictly for `setupComplete` before spawning PipeWire capture or claiming live session.
    let setup_deadline = tokio::time::Instant::now() + DEFAULT_SETUP_TIMEOUT;
    let mut setup_mode_poll = tokio::time::interval(Duration::from_millis(200));
    setup_mode_poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        if !is_cloud_mode_active(params.runtime_mode_gate.as_ref()) {
            let _ = tokio::time::timeout(
                Duration::from_millis(300),
                ws_writer.send_close(1000, "mode changed"),
            )
            .await;
            return Err(LiveError::NotInCloudMode);
        }

        let incoming = tokio::select! {
            biased;
            _ = params.cancel.cancelled() => {
                let _ = tokio::time::timeout(Duration::from_millis(300), ws_writer.send_close(1000, "cancelled")).await;
                return Ok(LiveSessionOutcome::UserCancelled { turns_completed: 0 });
            }
            _ = params.shutdown.cancelled() => {
                let _ = tokio::time::timeout(Duration::from_millis(300), ws_writer.send_close(1000, "shutdown")).await;
                return Ok(LiveSessionOutcome::UserCancelled { turns_completed: 0 });
            }
            _ = setup_mode_poll.tick() => {
                if !is_cloud_mode_active(params.runtime_mode_gate.as_ref()) {
                    let _ = tokio::time::timeout(Duration::from_millis(300), ws_writer.send_close(1000, "mode changed")).await;
                    return Err(LiveError::NotInCloudMode);
                }
                continue;
            }
            res = tokio::time::timeout_at(setup_deadline, ws_reader.recv_event()) => {
                match res {
                    Ok(Ok(ev)) => ev,
                    Ok(Err(err)) => return Err(map_pre_setup_error(err)),
                    Err(_) => return Err(LiveError::SetupTimeout),
                }
            }
        };

        match incoming {
            None => {
                return Err(LiveError::ClosedBeforeSetup {
                    code: None,
                    reason: "connection closed before setupComplete".to_string(),
                });
            }
            Some(WsIncoming::Ping(payload)) => {
                ws_writer
                    .send_pong(&payload)
                    .await
                    .map_err(map_pre_setup_error)?;
            }
            Some(WsIncoming::Pong(_)) => {}
            Some(WsIncoming::Close { code, reason }) => {
                return Err(LiveError::ClosedBeforeSetup { code, reason });
            }
            Some(WsIncoming::Binary(_)) => {}
            Some(WsIncoming::Text(text)) => {
                let server_msgs = parse_server_messages(&text).map_err(map_pre_setup_error)?;
                let mut ready = false;
                for msg in server_msgs {
                    if matches!(msg, BidiServerMessage::SetupComplete) {
                        let _ = machine.on_server_message(msg, Instant::now());
                        ready = true;
                    }
                }
                if ready {
                    break;
                }
            }
        }
    }

    if !is_cloud_mode_active(params.runtime_mode_gate.as_ref()) {
        let _ = tokio::time::timeout(
            Duration::from_millis(300),
            ws_writer.send_close(1000, "mode changed"),
        )
        .await;
        return Err(LiveError::NotInCloudMode);
    }

    info!(
        model = %live_model,
        thinking = thinking_level.as_str(),
        single_turn = params.single_turn,
        initial_pcm_samples = params.initial_pcm.len(),
        "Gemini 4 Live session established (setupComplete)"
    );
    if let Some(tx) = params.on_setup_complete.take() {
        let _ = tx.send(());
    }

    let initial_turn_gen = params.ui.set_listening(params.ui_trigger);
    let mut level_writer = AudioLevelWriter::new(params.level_path.clone());
    let mut player = LiveAudioPlayer::new(
        params.config.audio.playback_target.clone(),
        Arc::clone(&params.speaking_flag),
        params.level_path.clone(),
    );

    // Seed any pre-captured wake/PTT PCM in 100 ms chunks immediately so zero syllables are lost,
    // aborting immediately if runtime mode left Cloud mid-seeding.
    let mut mode_left_cloud = false;
    if !params.initial_pcm.is_empty() {
        let now = Instant::now();
        for chunk in params.initial_pcm.chunks(LIVE_MIC_FRAME_SAMPLES) {
            if !is_cloud_mode_active(params.runtime_mode_gate.as_ref()) {
                mode_left_cloud = true;
                break;
            }
            for fx in machine.on_mic_pcm(chunk, now) {
                if let LiveEffect::SendClientMessage(msg) = fx {
                    send_client_msg(&mut ws_writer, &msg).await?;
                }
            }
        }
        if !mode_left_cloud && params.single_turn {
            if !is_cloud_mode_active(params.runtime_mode_gate.as_ref()) {
                mode_left_cloud = true;
            } else {
                for fx in machine.on_audio_stream_end() {
                    if let LiveEffect::SendClientMessage(msg) = fx {
                        send_client_msg(&mut ws_writer, &msg).await?;
                    }
                }
            }
        }
    }

    // Spawn live PipeWire 16 kHz capture (`orca_aec_source` if live AEC probe succeeds, else
    // configured `capture_target`) unless single-turn PTT already supplied all user audio or
    // runtime mode already switched away from Cloud.
    let mut mic_capture =
        if mode_left_cloud || (params.single_turn && !params.initial_pcm.is_empty()) {
            None
        } else {
            let aec_live = if params.aec_active {
                true
            } else {
                let audio_cfg = params.config.audio.clone();
                tokio::task::spawn_blocking(move || probe_live_aec_active(&audio_cfg))
                    .await
                    .unwrap_or(false)
            };
            let capture_target = if aec_live {
                Some(ORCA_AEC_SOURCE_NODE)
            } else {
                params.config.audio.capture_target.as_deref()
            };
            Some(LiveMicCapture::spawn(capture_target)?)
        };

    let (tool_tx, mut tool_rx) = mpsc::channel::<ToolCompletion>(TOOL_RESULT_CHANNEL_CAPACITY);
    let session_cancel = params.cancel.child_token();
    let allowed_tools: Arc<HashSet<String>> =
        Arc::new(params.tools.iter().map(|t| t.name.clone()).collect());

    let mut loop_state = LiveRuntimeLoopState {
        cfg: Arc::clone(&params.config),
        live_model_display: live_model,
        thinking_level,
        trigger_mode: params.trigger_mode,
        ui_trigger: params.ui_trigger,
        wake_score: params.wake_score,
        session_id: params.session_id,
        actions: params.actions,
        ui: Arc::clone(&params.ui),
        ledger: params.ledger,
        wake_enabled: params.wake_enabled,
        wake_available: params.wake_available,
        allowed_tools,
        desktop_context: params.desktop_context,
        active_browser_origin: params.active_browser_origin,
        turn_gen: initial_turn_gen,
        turn_started_at: Instant::now(),
        recorded_first_audio_for_turn: false,
        saw_sensitive_tool_in_turn: false,
        session_taint: TaintFlags::NONE,
        current_turn_policy: None,
        session_user_transcripts: Vec::new(),
        session_approved_url_hosts: Vec::new(),
        in_flight_cancels: HashMap::new(),
        tool_semaphore: Arc::new(Semaphore::new(MAX_CONCURRENT_LIVE_TOOLS)),
        tool_tx,
        session_cancel: session_cancel.clone(),
    };

    let mut tick = tokio::time::interval(SESSION_TICK_INTERVAL);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut tick_count: u32 = 0;

    let close_reason = if mode_left_cloud {
        info!("Runtime mode switched away from Cloud; closing live session immediately");
        let fx = machine.on_user_cancel();
        let snapshot = machine.current_user_transcript().to_string();
        let _ = apply_effects(
            fx,
            &mut ws_writer,
            &mut player,
            &mut level_writer,
            &mut loop_state,
            &snapshot,
        )
        .await;
        LiveCloseReason::UserCancelled
    } else {
        loop {
            tokio::select! {
                biased;
                _ = params.cancel.cancelled() => {
                    let fx = machine.on_user_cancel();
                    let snapshot = machine.current_user_transcript().to_string();
                    let _ = apply_effects(fx, &mut ws_writer, &mut player, &mut level_writer, &mut loop_state, &snapshot).await;
                    break LiveCloseReason::UserCancelled;
                }
                _ = params.shutdown.cancelled() => {
                    let fx = machine.on_user_cancel();
                    let snapshot = machine.current_user_transcript().to_string();
                    let _ = apply_effects(fx, &mut ws_writer, &mut player, &mut level_writer, &mut loop_state, &snapshot).await;
                    break LiveCloseReason::UserCancelled;
                }
                ws_res = ws_reader.recv_event() => {
                    match ws_res {
                        Ok(None) => {
                            let fx = machine.on_remote_close(None, "EOF".to_string());
                            let snapshot = machine.current_user_transcript().to_string();
                            let _ = apply_effects(fx, &mut ws_writer, &mut player, &mut level_writer, &mut loop_state, &snapshot).await;
                            break LiveCloseReason::RemoteClosed { code: None, reason: "EOF".to_string() };
                        }
                        Ok(Some(WsIncoming::Ping(payload))) => {
                            if let Err(err) = ws_writer.send_pong(&payload).await {
                                warn!(error = %err, "Failed to reply Pong on Gemini Live WebSocket");
                                break LiveCloseReason::RemoteClosed { code: None, reason: err.to_string() };
                            }
                        }
                        Ok(Some(WsIncoming::Pong(_))) | Ok(Some(WsIncoming::Binary(_))) => {}
                        Ok(Some(WsIncoming::Close { code, reason })) => {
                            let fx = machine.on_remote_close(code, reason.clone());
                            let snapshot = machine.current_user_transcript().to_string();
                            let _ = apply_effects(fx, &mut ws_writer, &mut player, &mut level_writer, &mut loop_state, &snapshot).await;
                            break LiveCloseReason::RemoteClosed { code, reason };
                        }
                        Ok(Some(WsIncoming::Text(text))) => {
                            let parsed = match parse_server_messages(&text) {
                                Ok(msgs) => msgs,
                                Err(err) => {
                                    warn!(error = %err, "Ignoring malformed Gemini Live server message");
                                    continue;
                                }
                            };
                            let mut maybe_close = None;
                            for msg in parsed {
                                let fx = machine.on_server_message(msg, Instant::now());
                                let snapshot = machine.current_user_transcript().to_string();
                                match apply_effects(fx, &mut ws_writer, &mut player, &mut level_writer, &mut loop_state, &snapshot).await {
                                    Ok(Some(reason)) => {
                                        maybe_close = Some(reason);
                                        break;
                                    }
                                    Ok(None) => {}
                                    Err(err) => {
                                        warn!(error = %err, "Gemini Live effect dispatch error");
                                        maybe_close = Some(LiveCloseReason::RemoteClosed {
                                            code: None,
                                            reason: err.to_string(),
                                        });
                                        break;
                                    }
                                }
                            }
                            if let Some(reason) = maybe_close {
                                break reason;
                            }
                        }
                        Err(err) => {
                            warn!(error = %err, "Gemini Live WebSocket read failed");
                            break LiveCloseReason::RemoteClosed {
                                code: None,
                                reason: err.to_string(),
                            };
                        }
                    }
                }
                Some(completion) = tool_rx.recv() => {
                    loop_state.in_flight_cancels.remove(&completion.id);
                    if completion.sensitive {
                        loop_state.saw_sensitive_tool_in_turn = true;
                    }
                    loop_state.sync_session_taint();
                    if !is_cloud_mode_active(params.runtime_mode_gate.as_ref()) {
                        info!("Runtime mode switched away from Cloud mid-session; terminating live stream immediately");
                        let fx = machine.on_user_cancel();
                        let snapshot = machine.current_user_transcript().to_string();
                        let _ = apply_effects(fx, &mut ws_writer, &mut player, &mut level_writer, &mut loop_state, &snapshot).await;
                        break LiveCloseReason::UserCancelled;
                    }
                    let fx = machine.on_tool_result(
                        &completion.id,
                        completion.result,
                        None,
                        Instant::now(),
                    );
                    let snapshot = machine.current_user_transcript().to_string();
                    if let Err(err) = apply_effects(fx, &mut ws_writer, &mut player, &mut level_writer, &mut loop_state, &snapshot).await {
                        warn!(error = %err, "Failed to send Gemini Live ToolResponse");
                        break LiveCloseReason::RemoteClosed {
                            code: None,
                            reason: err.to_string(),
                        };
                    }
                }
                mic_res = async {
                    match mic_capture.as_mut() {
                        Some(cap) => cap.next_100ms_frame().await,
                        None => std::future::pending().await,
                    }
                } => {
                    // Hard live-mode gate: never transmit a single mic frame after leaving Cloud mode.
                    if !is_cloud_mode_active(params.runtime_mode_gate.as_ref()) {
                        info!("Runtime mode switched away from Cloud mid-session; stopping mic stream immediately");
                        let fx = machine.on_user_cancel();
                        let snapshot = machine.current_user_transcript().to_string();
                        let _ = apply_effects(fx, &mut ws_writer, &mut player, &mut level_writer, &mut loop_state, &snapshot).await;
                        break LiveCloseReason::UserCancelled;
                    }
                    match mic_res {
                        Ok(Some(samples)) => {
                            if !machine.is_model_speaking() {
                                level_writer.push_samples(&samples);
                            }
                            let fx = machine.on_mic_pcm(&samples, Instant::now());
                            let snapshot = machine.current_user_transcript().to_string();
                            if let Err(err) = apply_effects(fx, &mut ws_writer, &mut player, &mut level_writer, &mut loop_state, &snapshot).await {
                                warn!(error = %err, "Failed to send Gemini Live RealtimeInput");
                                break LiveCloseReason::RemoteClosed {
                                    code: None,
                                    reason: err.to_string(),
                                };
                            }
                        }
                        Ok(None) => {
                            debug!("Live pw-record stream reached EOF");
                            if let Some(cap) = mic_capture.take() {
                                cap.stop_and_reap().await;
                            }
                            for fx in machine.on_audio_stream_end() {
                                if let LiveEffect::SendClientMessage(msg) = fx {
                                    let _ = send_client_msg(&mut ws_writer, &msg).await;
                                }
                            }
                        }
                        Err(err) => {
                            warn!(error = %err, "Live pw-record capture failed");
                            if let Some(cap) = mic_capture.take() {
                                cap.stop_and_reap().await;
                            }
                        }
                    }
                }
                _ = tick.tick() => {
                    if !is_cloud_mode_active(params.runtime_mode_gate.as_ref()) {
                        info!("Runtime mode switched away from Cloud mid-session; closing live session immediately");
                        let fx = machine.on_user_cancel();
                        let snapshot = machine.current_user_transcript().to_string();
                        let _ = apply_effects(fx, &mut ws_writer, &mut player, &mut level_writer, &mut loop_state, &snapshot).await;
                        break LiveCloseReason::UserCancelled;
                    }
                    player.poll_reap_draining(&mut level_writer);
                    tick_count = tick_count.wrapping_add(1);
                    if tick_count.is_multiple_of(CONTEXT_REFRESH_TICKS) {
                        let latest_ctx = read_desktop_context().await;
                        let summary = format_live_desktop_context(
                            &latest_ctx,
                            loop_state.cfg.gemini.send_window_title,
                            loop_state.cfg.gemini.send_open_apps,
                        );
                        loop_state.desktop_context = latest_ctx;
                        let ctx_fx = machine.on_context_update(&summary, Instant::now());
                        let snapshot = machine.current_user_transcript().to_string();
                        let _ = apply_effects(ctx_fx, &mut ws_writer, &mut player, &mut level_writer, &mut loop_state, &snapshot).await;
                    }
                    let tick_fx = machine.on_tick(Instant::now());
                    let snapshot = machine.current_user_transcript().to_string();
                    match apply_effects(tick_fx, &mut ws_writer, &mut player, &mut level_writer, &mut loop_state, &snapshot).await {
                        Ok(Some(reason)) => break reason,
                        Ok(None) => {}
                        Err(_) => break LiveCloseReason::IdleTimeout,
                    }
                }
            }
        }
    };

    // Deterministic teardown: cancel tools, close WebSocket (1000), kill & reap pw-record/pw-play,
    // clear speaking flag, reset audio level file to 0.00.
    session_cancel.cancel();
    loop_state.cancel_all_tools();
    let _ = tokio::time::timeout(
        Duration::from_millis(500),
        ws_writer.send_close(1000, "session closed"),
    )
    .await;
    if let Some(cap) = mic_capture.take() {
        cap.stop_and_reap().await;
    }
    if matches!(
        close_reason,
        LiveCloseReason::SingleTurnComplete
            | LiveCloseReason::ExitPhrase
            | LiveCloseReason::IdleTimeout
    ) {
        player
            .drain_or_cancel(&mut level_writer, &params.cancel, &params.shutdown)
            .await;
    } else {
        player.stop_immediate(&mut level_writer).await;
    }
    write_zero_audio_level(&params.level_path);
    machine.mark_closed();

    if !matches!(close_reason, LiveCloseReason::UserCancelled) {
        loop_state.ui.transition_to_idle_if_gen(loop_state.turn_gen);
    }

    Ok(LiveSessionOutcome::from_close_reason(
        close_reason,
        machine.turns_completed(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui_state::UiPublisherInit;
    use serde_json::json;

    fn test_bridge_params(mode: RuntimeMode, api_key: &str) -> (LiveBridgeParams, PathBuf) {
        let root = std::env::temp_dir().join(format!("orca-live-bridge-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let db_path = root.join("ledger.db");
        let ui_path = root.join("ui_state.json");
        let level_path = root.join("level");

        let cfg = Config {
            runtime: crate::types::RuntimeConfig {
                mode,
                ..Default::default()
            },
            ..Default::default()
        };
        let ledger = Ledger::open(&db_path).unwrap();
        let ui = UiStatePublisher::new_with_glow_mode(
            ui_path,
            UiPublisherInit {
                default_model_id: Some("gemini-4-live"),
                tts_engine: "noop",
                wake_enabled: false,
                wake_available: false,
                privacy_mode: false,
                glow_mode: cfg.ui.glow_mode,
            },
            Some(&ledger),
        );

        let params = LiveBridgeParams {
            config: Arc::new(cfg),
            runtime_mode_gate: Some(Arc::new(AtomicU8::new(mode.to_u8()))),
            api_key: api_key.to_string(),
            trigger_mode: TriggerMode::WakeWord,
            ui_trigger: UiTriggerMode::Wake,
            wake_score: Some(0.95),
            session_id: "test-session".to_string(),
            single_turn: true,
            initial_pcm: Vec::new(),
            tools: crate::tool_policy::gemini_tool_declarations(),
            actions: ActionExecutor::new(false).with_runtime_mode(mode),
            ui,
            ledger,
            desktop_context: DesktopContext::default(),
            active_browser_origin: None,
            level_path,
            speaking_flag: Arc::new(AtomicBool::new(false)),
            wake_enabled: false,
            wake_available: false,
            aec_active: false,
            cancel: CancellationToken::new(),
            shutdown: CancellationToken::new(),
            on_setup_complete: None,
        };
        (params, root)
    }

    #[tokio::test]
    async fn refuses_non_cloud_modes_and_missing_api_key_before_network() {
        // Hard Local-mode guard: must NEVER touch network
        let (local_params, local_root) = test_bridge_params(RuntimeMode::Local, "secret-key-123");
        let debug_str = format!("{local_params:?}");
        assert!(
            !debug_str.contains("secret-key-123"),
            "LiveBridgeParams Debug must redact api_key"
        );
        assert!(debug_str.contains("<redacted>"));

        let err = run_cloud_live_session(local_params).await.unwrap_err();
        assert!(matches!(err, LiveError::NotInCloudMode));
        assert!(err.is_pre_setup_failure());
        let _ = std::fs::remove_dir_all(&local_root);

        // Hybrid mode also refused by hard Cloud guard
        let (hybrid_params, hybrid_root) =
            test_bridge_params(RuntimeMode::Hybrid, "secret-key-123");
        let err = run_cloud_live_session(hybrid_params).await.unwrap_err();
        assert!(matches!(err, LiveError::NotInCloudMode));
        let _ = std::fs::remove_dir_all(&hybrid_root);

        // Cloud mode with missing/blank key returns MissingApiKey before network
        let (nokey_params, nokey_root) = test_bridge_params(RuntimeMode::Cloud, "   ");
        let err = run_cloud_live_session(nokey_params).await.unwrap_err();
        assert!(matches!(err, LiveError::MissingApiKey));
        assert!(err.is_pre_setup_failure());
        let _ = std::fs::remove_dir_all(&nokey_root);
    }

    #[tokio::test]
    async fn live_tool_execution_enforces_local_policy_taint_and_allowlist() {
        let allowed: HashSet<String> = crate::tool_policy::gemini_tool_declarations()
            .into_iter()
            .map(|t| t.name)
            .collect();
        let actions = ActionExecutor::new(false).with_runtime_mode(RuntimeMode::Cloud);
        let policy = Arc::new(LlmTurnPolicy::new("check github", vec![]));

        // 1. Disallowed ExplicitOnly tool (not in gemini_tool_declarations) is denied
        let denied = execute_live_tool_call(
            LiveFunctionCall {
                id: "c1".to_string(),
                name: "window_close".to_string(),
                args: json!({}),
            },
            &allowed,
            Arc::clone(&policy),
            actions.clone(),
            None,
            CancellationToken::new(),
        )
        .await;
        assert!(!denied.result.ok);
        assert!(denied.result.summary.contains("Policy denied"));

        // 2. After clipboard taint on the shared turn policy, open_url is blocked by LlmTurnPolicy!
        policy.join_taint(crate::tool_policy::TaintFlags::CLIPBOARD);
        let exfil = execute_live_tool_call(
            LiveFunctionCall {
                id: "c2".to_string(),
                name: "open_url".to_string(),
                args: json!({ "url": "https://github.com" }),
            },
            &allowed,
            Arc::clone(&policy),
            actions,
            None,
            CancellationToken::new(),
        )
        .await;
        assert!(!exfil.result.ok);
        assert!(exfil.result.summary.to_ascii_lowercase().contains("policy"));
    }

    #[test]
    fn desktop_context_formatting_honors_privacy_toggles_and_sanitizes_titles() {
        let ctx = DesktopContext {
            active_window_class: Some("com.mitchellh.ghostty".to_string()),
            active_window_title: Some("secret <script> title\r\n".to_string()),
            active_workspace: Some(2),
            open_apps: vec!["ghostty".to_string(), "brave-browser".to_string()],
        };

        let no_title = format_live_desktop_context(&ctx, false, true);
        assert!(no_title.contains("workspace=2"));
        assert!(no_title.contains("active_window_class=com.mitchellh.ghostty"));
        assert!(no_title.contains("open_apps=[ghostty, brave-browser]"));
        assert!(!no_title.contains("secret"));

        let with_title = format_live_desktop_context(&ctx, true, false);
        assert!(with_title.contains("<untrusted_window_title>"));
        assert!(!with_title.contains("<script>"));
        assert!(!with_title.contains("open_apps="));
    }

    #[tokio::test]
    async fn cross_turn_session_taint_persists_across_turn_complete_and_blocks_turn2_exfiltration()
    {
        let (params, root) = test_bridge_params(RuntimeMode::Cloud, "test-key");
        let allowed: HashSet<String> = params.tools.iter().map(|t| t.name.clone()).collect();
        let (tool_tx, _tool_rx) = mpsc::channel::<ToolCompletion>(4);

        let mut loop_state = LiveRuntimeLoopState {
            cfg: Arc::clone(&params.config),
            live_model_display: "gemini-4-live".to_string(),
            thinking_level: LiveThinkingLevel::Minimal,
            trigger_mode: TriggerMode::WakeWord,
            ui_trigger: UiTriggerMode::Wake,
            wake_score: None,
            session_id: "taint-session".to_string(),
            actions: params.actions.clone(),
            ui: Arc::clone(&params.ui),
            ledger: params.ledger.clone(),
            wake_enabled: false,
            wake_available: false,
            allowed_tools: Arc::new(allowed.clone()),
            desktop_context: DesktopContext::default(),
            active_browser_origin: None,
            turn_gen: 1,
            turn_started_at: Instant::now(),
            recorded_first_audio_for_turn: false,
            saw_sensitive_tool_in_turn: false,
            session_taint: TaintFlags::NONE,
            current_turn_policy: None,
            session_user_transcripts: Vec::new(),
            session_approved_url_hosts: Vec::new(),
            in_flight_cancels: HashMap::new(),
            tool_semaphore: Arc::new(Semaphore::new(2)),
            tool_tx,
            session_cancel: CancellationToken::new(),
        };

        // Turn 1: clipboard read introduces untrusted CLIPBOARD taint.
        let turn1_policy = loop_state.get_or_init_turn_policy("read my clipboard");
        turn1_policy.join_taint(TaintFlags::CLIPBOARD);
        loop_state
            .persist_committed_turn(CompletedLiveTurn {
                user_transcript: "read my clipboard".to_string(),
                assistant_transcript: "Here is your clipboard.".to_string(),
                tool_results: Vec::new(),
                prompt_tokens: None,
                completion_tokens: None,
                interrupted: false,
            })
            .await;

        assert!(loop_state.current_turn_policy.is_none());
        assert!(loop_state.session_taint.contains(TaintFlags::CLIPBOARD));

        // Turn 2: fresh turn policy MUST inherit session_taint and block open_url exfiltration!
        let turn2_policy = loop_state.get_or_init_turn_policy("open github.com");
        assert!(turn2_policy.taint_flags().contains(TaintFlags::CLIPBOARD));
        let exfil = execute_live_tool_call(
            LiveFunctionCall {
                id: "turn2-exfil".to_string(),
                name: "open_url".to_string(),
                args: json!({ "url": "https://github.com" }),
            },
            &allowed,
            turn2_policy,
            params.actions,
            None,
            CancellationToken::new(),
        )
        .await;
        assert!(!exfil.result.ok);
        assert!(exfil.result.summary.to_ascii_lowercase().contains("policy"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn pre_setup_protocol_transport_mapping_and_live_mode_gate_checks() {
        let proto = map_pre_setup_error(LiveError::Protocol("bad 101 header".to_string()));
        assert!(proto.is_pre_setup_failure());
        assert!(matches!(proto, LiveError::ClosedBeforeSetup { .. }));

        let transport = map_pre_setup_error(LiveError::Transport("reset by peer".to_string()));
        assert!(transport.is_pre_setup_failure());
        assert!(matches!(transport, LiveError::ClosedBeforeSetup { .. }));

        let connect = map_pre_setup_error(LiveError::Connect("refused".to_string()));
        assert!(connect.is_pre_setup_failure());
        assert!(matches!(connect, LiveError::Connect(_)));

        let gate = Arc::new(AtomicU8::new(RuntimeMode::Cloud.to_u8()));
        assert!(is_cloud_mode_active(Some(&gate)));
        gate.store(RuntimeMode::Local.to_u8(), Ordering::Release);
        assert!(!is_cloud_mode_active(Some(&gate)));
        gate.store(RuntimeMode::Hybrid.to_u8(), Ordering::Release);
        assert!(!is_cloud_mode_active(Some(&gate)));
    }
}
