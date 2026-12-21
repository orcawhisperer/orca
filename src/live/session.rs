//! Pure Sans-IO `LiveSessionMachine` driving a full-duplex `gemini-4-live` conversation.
//!
//! Architectural invariants:
//! - Zero I/O, zero `tokio`, 100% deterministic (all timestamps passed explicitly as [`Instant`]).
//! - **Hard `1008`-safe invariant:** while any `BLOCKING` tool call is pending in
//!   `pending_blocking_calls`, [`LiveSessionMachine::on_mic_pcm`] strictly suppresses outbound
//!   `RealtimeInput` audio frames until all blocking tool responses have been sent (or cancelled).
//! - `NON_BLOCKING` tool calls allow uninterrupted full-duplex audio streaming concurrently.
//! - Late tool results for cancelled call IDs are silently dropped so stale `ToolResponse` frames
//!   are never emitted.
//! - `serverContent.interrupted` immediately emits [`LiveEffect::StopPlaybackImmediate`].
//! - Idle teardown pauses automatically while the model is speaking or tools are in flight.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use crate::audio_level::pcm_rms_level;
use crate::duplex::{is_conversation_exit_phrase, is_explicit_disable_conversation_mode_phrase};
use crate::types::{RuntimeMode, ToolResult};

use super::protocol::{
    BidiClientMessage, BidiContextUpdate, BidiFunctionResponse, BidiRealtimeInput,
    BidiServerContent, BidiServerMessage, BidiToolResponse, FunctionResponseScheduling,
    LiveFunctionCall, LiveThinkingLevel,
};

/// Lifecycle state of a [`LiveSessionMachine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveSessionState {
    WaitingSetup,
    Active,
    Closing,
    Closed,
}

/// Reason a live session transitioned into teardown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiveCloseReason {
    IdleTimeout,
    ExitPhrase,
    ConversationDisabled,
    SingleTurnComplete,
    ModeSwitch(RuntimeMode),
    UserCancelled,
    GoAway { time_left: Option<String> },
    RemoteClosed { code: Option<u16>, reason: String },
}

/// UI presence notification emitted by [`LiveSessionMachine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiveUiEvent {
    Listening,
    Followup,
    Thinking,
    UserTranscript(String),
    AssistantTranscript(String),
}

/// Completed turn snapshot flushed on `turnComplete` for `ledger.db` persistence.
#[derive(Debug, Clone, PartialEq)]
pub struct CompletedLiveTurn {
    pub user_transcript: String,
    pub assistant_transcript: String,
    pub tool_results: Vec<ToolResult>,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub interrupted: bool,
}

/// Declarative side-effect emitted by [`LiveSessionMachine`] for `bridge.rs` to execute.
#[derive(Debug, Clone, PartialEq)]
pub enum LiveEffect {
    SendClientMessage(BidiClientMessage),
    PlayAudioPcm24k(Vec<u8>),
    StopPlaybackImmediate,
    DispatchToolCall(LiveFunctionCall),
    CancelToolCalls(Vec<String>),
    UpdateUi(LiveUiEvent),
    /// The server finished hearing the user, but has not answered yet.
    InputBoundary,
    CommitTurn(CompletedLiveTurn),
    CloseSession {
        reason: LiveCloseReason,
    },
}

/// Configuration parameters for [`LiveSessionMachine`].
#[derive(Debug, Clone)]
pub struct LiveMachineConfig {
    pub thinking_level: LiveThinkingLevel,
    pub idle_timeout: Duration,
    pub single_turn: bool,
    /// Optional explicit set of tool names declared `BLOCKING` (always enforces `1008`-safe mic
    /// gating while pending).
    pub blocking_tool_names: HashSet<String>,
    /// Optional explicit set of tool names declared `NON_BLOCKING`. When non-empty, any tool name
    /// absent from this set is treated fail-safely as `BLOCKING`.
    pub non_blocking_tool_names: HashSet<String>,
}

impl Default for LiveMachineConfig {
    fn default() -> Self {
        Self {
            thinking_level: LiveThinkingLevel::Minimal,
            idle_timeout: Duration::from_secs(45),
            single_turn: false,
            blocking_tool_names: HashSet::new(),
            non_blocking_tool_names: HashSet::new(),
        }
    }
}

/// Deterministic Sans-IO state machine for a single `gemini-4-live` WebSocket session.
#[derive(Debug)]
pub struct LiveSessionMachine {
    config: LiveMachineConfig,
    state: LiveSessionState,
    pending_blocking_calls: HashSet<String>,
    in_flight_calls: HashMap<String, String>,
    dispatched_ids: HashSet<String>,
    model_speaking: bool,
    local_cut: bool,
    interrupted_turn: bool,
    /// Only automatic wake sessions may briefly extend single-turn capture.
    wake_followup: Option<(Duration, u32)>,
    awaiting_since: Option<Instant>,
    pending_request: String,
    pending_turn: Option<CompletedLiveTurn>,
    draft_context: super::continuity::DraftContext,
    used_tool: bool,
    interaction_status: Option<String>,
    user_transcript_buf: String,
    // Input can precede the interrupted reply's trailing turnComplete.
    // Keep the correction out of the earlier, partial transcript.
    interrupting_input: String,
    assistant_transcript_buf: String,
    model_text_fallback_buf: String,
    tools_used_this_turn: Vec<ToolResult>,
    turn_prompt_tokens: Option<i64>,
    turn_completion_tokens: Option<i64>,
    last_activity_at: Instant,
    last_context_summary: Option<String>,
    turns_completed: u32,
}

impl LiveSessionMachine {
    /// Creates a new session machine starting in [`LiveSessionState::WaitingSetup`].
    pub fn new(config: LiveMachineConfig, now: Instant) -> Self {
        Self {
            config,
            state: LiveSessionState::WaitingSetup,
            pending_blocking_calls: HashSet::new(),
            in_flight_calls: HashMap::new(),
            dispatched_ids: HashSet::new(),
            model_speaking: false,
            local_cut: false,
            interrupted_turn: false,
            wake_followup: None,
            awaiting_since: None,
            pending_request: String::new(),
            pending_turn: None,
            draft_context: super::continuity::DraftContext::default(),
            used_tool: false,
            interaction_status: None,
            user_transcript_buf: String::new(),
            interrupting_input: String::new(),
            assistant_transcript_buf: String::new(),
            model_text_fallback_buf: String::new(),
            tools_used_this_turn: Vec::new(),
            turn_prompt_tokens: None,
            turn_completion_tokens: None,
            last_activity_at: now,
            last_context_summary: None,
            turns_completed: 0,
        }
    }

    pub(super) fn enable_wake_followup(&mut self, timeout: Duration, limit: u32) {
        self.wake_followup = Some((timeout, limit));
    }

    pub(super) fn resume_draft(&mut self, context: super::continuity::DraftContext) {
        self.draft_context = context;
    }

    pub(super) fn awaiting_followup(&self) -> bool {
        self.awaiting_since.is_some()
    }

    pub(super) fn followup_ready(&mut self, now: Instant) {
        if self.awaiting_followup() {
            self.awaiting_since = Some(now);
        }
    }

    /// Cut the current response locally without muting mic frames or cancelling
    /// the session. Ignore buffered output until the provider acknowledges the cut.
    pub(super) fn interrupt_playback(&mut self) -> Vec<LiveEffect> {
        if self.state != LiveSessionState::Active || self.has_pending_blocking_calls() {
            return Vec::new();
        }
        self.local_cut = self.model_speaking;
        self.model_speaking = false;
        vec![
            LiveEffect::StopPlaybackImmediate,
            LiveEffect::UpdateUi(LiveUiEvent::Listening),
        ]
    }

    pub fn state(&self) -> LiveSessionState {
        self.state
    }

    pub fn is_model_speaking(&self) -> bool {
        self.model_speaking
    }

    pub fn interaction_status(&self) -> Option<&str> {
        self.interaction_status.as_deref()
    }

    pub fn current_user_transcript(&self) -> &str {
        if !self.interrupting_input.trim().is_empty() {
            self.interrupting_input.trim()
        } else if self.user_transcript_buf.trim().is_empty() {
            self.pending_request.trim()
        } else {
            self.user_transcript_buf.trim()
        }
    }

    pub fn current_assistant_transcript(&self) -> &str {
        if !self.assistant_transcript_buf.trim().is_empty() {
            self.assistant_transcript_buf.trim()
        } else {
            self.model_text_fallback_buf.trim()
        }
    }

    pub fn in_flight_call_count(&self) -> usize {
        self.in_flight_calls.len()
    }

    pub fn has_pending_blocking_calls(&self) -> bool {
        !self.pending_blocking_calls.is_empty()
    }

    pub fn turns_completed(&self) -> u32 {
        self.turns_completed
    }

    pub fn is_blocking_tool(&self, tool_name: &str) -> bool {
        if self.config.blocking_tool_names.contains(tool_name) {
            return true;
        }
        !self.config.non_blocking_tool_names.is_empty()
            && !self.config.non_blocking_tool_names.contains(tool_name)
    }

    /// Processes an inbound [`BidiServerMessage`] and returns deterministic [`LiveEffect`]s.
    pub fn on_server_message(&mut self, msg: BidiServerMessage, now: Instant) -> Vec<LiveEffect> {
        if matches!(
            self.state,
            LiveSessionState::Closing | LiveSessionState::Closed
        ) {
            return Vec::new();
        }

        match msg {
            BidiServerMessage::SetupComplete => {
                if self.state != LiveSessionState::WaitingSetup {
                    return Vec::new();
                }
                self.state = LiveSessionState::Active;
                self.last_activity_at = now;
                vec![LiveEffect::UpdateUi(LiveUiEvent::Listening)]
            }
            BidiServerMessage::ServerContent(content) => {
                if self.state != LiveSessionState::Active {
                    return Vec::new();
                }
                self.handle_server_content(content, now)
            }
            BidiServerMessage::ToolCall(calls) => {
                if self.state != LiveSessionState::Active {
                    return Vec::new();
                }
                self.last_activity_at = now;
                let mut effects = Vec::with_capacity(calls.len() + 1);
                for call in calls {
                    // A delayed duplicate must never repeat a side effect, even
                    // after the original call completed or was cancelled.
                    if !self.dispatched_ids.insert(call.id.clone()) {
                        continue;
                    }
                    if effects.is_empty() {
                        effects.push(LiveEffect::UpdateUi(LiveUiEvent::Thinking));
                    }
                    if self.is_blocking_tool(&call.name) {
                        self.pending_blocking_calls.insert(call.id.clone());
                    }
                    self.used_tool = true;
                    self.in_flight_calls
                        .insert(call.id.clone(), call.name.clone());
                    effects.push(LiveEffect::DispatchToolCall(call));
                }
                effects
            }
            BidiServerMessage::ToolCallCancellation(ids) => {
                self.last_activity_at = now;
                let mut cancelled = Vec::new();
                for id in ids {
                    let was_in_flight = self.in_flight_calls.remove(&id).is_some();
                    self.pending_blocking_calls.remove(&id);
                    if was_in_flight {
                        cancelled.push(id);
                    }
                }
                if cancelled.is_empty() {
                    Vec::new()
                } else {
                    vec![LiveEffect::CancelToolCalls(cancelled)]
                }
            }
            BidiServerMessage::GoAway { time_left } => {
                self.begin_close(LiveCloseReason::GoAway { time_left }, true)
            }
            BidiServerMessage::UsageMetadata(usage) => {
                if usage.prompt_tokens.is_some() {
                    self.turn_prompt_tokens = usage.prompt_tokens;
                }
                if usage.completion_tokens.is_some() {
                    self.turn_completion_tokens = usage.completion_tokens;
                }
                Vec::new()
            }
        }
    }

    fn handle_server_content(
        &mut self,
        content: BidiServerContent,
        now: Instant,
    ) -> Vec<LiveEffect> {
        self.last_activity_at = now;
        let mut effects = Vec::new();

        if let Some(status) = content.interaction_status {
            self.interaction_status = Some(status);
        }

        // The provider can acknowledge an interruption before turnComplete.
        // A partial reply must never be committed as finished copy.
        self.interrupted_turn |= content.interrupted || self.local_cut;
        let interrupted = self.interrupted_turn;
        if content.interrupted {
            self.local_cut = false;
            self.model_speaking = false;
            effects.push(LiveEffect::StopPlaybackImmediate);
            effects.push(LiveEffect::UpdateUi(LiveUiEvent::Listening));
        }

        if let Some(input_chunk) = content.input_transcription {
            let buf = if interrupted {
                &mut self.interrupting_input
            } else {
                &mut self.user_transcript_buf
            };
            append_transcript_chunk(buf, &input_chunk);
            let current = buf.trim().to_string();
            if !current.is_empty() {
                self.awaiting_since = None;
                effects.push(LiveEffect::UpdateUi(LiveUiEvent::UserTranscript(
                    current.clone(),
                )));
                // A partial "local mode" can still become "local mode is great".
                // Only interruption is safe to act on before turn completion.
                if is_immediate_live_exit_phrase(&current) {
                    effects.extend(self.begin_close(LiveCloseReason::ExitPhrase, true));
                    return effects;
                }
            }
        }

        if let Some(output_chunk) = content.output_transcription.filter(|_| !interrupted) {
            append_transcript_chunk(&mut self.assistant_transcript_buf, &output_chunk);
            let current = self.assistant_transcript_buf.trim().to_string();
            if !current.is_empty() {
                effects.push(LiveEffect::UpdateUi(LiveUiEvent::AssistantTranscript(
                    current,
                )));
            }
        }

        if !interrupted {
            for text in content.text_parts {
                append_transcript_chunk(&mut self.model_text_fallback_buf, &text);
            }
            for audio_chunk in content.audio_chunks {
                if !audio_chunk.is_empty() {
                    self.model_speaking = true;
                    effects.push(LiveEffect::PlayAudioPcm24k(audio_chunk));
                }
            }
        }

        if content.turn_complete {
            let interrupted = std::mem::take(&mut self.interrupted_turn);
            let had_audio = self.model_speaking;
            self.model_speaking = false;
            self.local_cut = false;
            let mut user_transcript = std::mem::take(&mut self.user_transcript_buf)
                .trim()
                .to_string();
            if interrupted {
                self.user_transcript_buf = std::mem::take(&mut self.interrupting_input);
            }
            let output_tx = std::mem::take(&mut self.assistant_transcript_buf)
                .trim()
                .to_string();
            let fallback_tx = std::mem::take(&mut self.model_text_fallback_buf)
                .trim()
                .to_string();
            let assistant_transcript = if !output_tx.is_empty() {
                output_tx
            } else {
                fallback_tx
            };
            let mut tool_results = std::mem::take(&mut self.tools_used_this_turn);
            let mut prompt_tokens = self.turn_prompt_tokens.take();
            let mut completion_tokens = self.turn_completion_tokens.take();

            // Live may report input, tool completions and the spoken answer
            // in separate turnComplete messages. Never close on the input alone.
            if let Some(mut previous) = self.pending_turn.take() {
                if !user_transcript.is_empty()
                    && !previous.user_transcript.is_empty()
                    && user_transcript != previous.user_transcript
                {
                    previous.interrupted = true;
                    self.turns_completed = self.turns_completed.saturating_add(1);
                    effects.push(LiveEffect::CommitTurn(previous));
                } else {
                    if user_transcript.is_empty() {
                        user_transcript = previous.user_transcript;
                    }
                    previous.tool_results.append(&mut tool_results);
                    tool_results = previous.tool_results;
                    prompt_tokens = prompt_tokens.or(previous.prompt_tokens);
                    completion_tokens = completion_tokens.or(previous.completion_tokens);
                }
            }
            if !user_transcript.is_empty() {
                self.pending_request.clone_from(&user_transcript);
            }
            let answered = had_audio || !assistant_transcript.is_empty();
            let offer_followup = self.config.single_turn
                && !self.used_tool
                && !interrupted
                && self
                    .wake_followup
                    .is_some_and(|(_, limit)| self.turns_completed + 1 < limit)
                && (self
                    .draft_context
                    .offer_followup(&self.pending_request, &assistant_transcript)
                    || crate::duplex::invites_dialogue(
                        &self.pending_request,
                        &assistant_transcript,
                    ));
            let has_turn_content = !user_transcript.is_empty()
                || !assistant_transcript.is_empty()
                || !tool_results.is_empty();
            let switch = parse_mode_switch_command(&user_transcript).filter(|_| !interrupted);
            let disable = !interrupted
                && is_explicit_disable_conversation_mode_phrase(&normalize_voice_command(
                    &user_transcript,
                ));
            let exit = !interrupted && is_conversation_exit_phrase(&user_transcript);
            if has_turn_content {
                let snapshot = CompletedLiveTurn {
                    user_transcript: user_transcript.clone(),
                    assistant_transcript,
                    tool_results,
                    prompt_tokens,
                    completion_tokens,
                    interrupted,
                };
                if !answered && !interrupted && switch.is_none() && !disable && !exit {
                    self.pending_turn = Some(snapshot);
                    effects.push(LiveEffect::InputBoundary);
                    return effects;
                }
                self.turns_completed = self.turns_completed.saturating_add(1);
                effects.push(LiveEffect::CommitTurn(snapshot));
            }

            if let Some(target_mode) = switch {
                if target_mode != RuntimeMode::Cloud {
                    effects
                        .extend(self.begin_close(LiveCloseReason::ModeSwitch(target_mode), true));
                    return effects;
                }
            }
            if disable {
                effects.extend(self.begin_close(LiveCloseReason::ConversationDisabled, true));
                return effects;
            }
            if exit {
                // Graceful turnComplete close: allow buffered audio to finish draining cleanly.
                effects.extend(self.begin_close(LiveCloseReason::ExitPhrase, false));
                return effects;
            }
            if interrupted {
                self.pending_request.clear();
                self.used_tool = !self.in_flight_calls.is_empty();
            }
            if answered && self.in_flight_calls.is_empty() && !interrupted {
                self.pending_request.clear();
                self.used_tool = false;
                if self.config.single_turn {
                    if offer_followup {
                        self.awaiting_since = Some(now);
                        effects.push(LiveEffect::UpdateUi(LiveUiEvent::Followup));
                    } else {
                        effects
                            .extend(self.begin_close(LiveCloseReason::SingleTurnComplete, false));
                    }
                    return effects;
                }
            }
            if !self.config.single_turn || interrupted {
                effects.push(LiveEffect::UpdateUi(LiveUiEvent::Listening));
            }
        }

        effects
    }

    /// Feeds a microphone 16 kHz mono S16_LE PCM frame.
    ///
    /// Enforces the hard `1008`-safe invariant: if any `BLOCKING` tool call is currently pending,
    /// outbound `RealtimeInput` frames are suppressed completely until all blocking tool responses
    /// have been sent.
    pub fn on_mic_pcm(&mut self, pcm_16k: &[i16], now: Instant) -> Vec<LiveEffect> {
        if self.state != LiveSessionState::Active || pcm_16k.is_empty() {
            return Vec::new();
        }
        if !self.pending_blocking_calls.is_empty() {
            return Vec::new();
        }
        // Only audible speech (above -38 dBFS noise gate) resets idle timeout so continuous silent
        // PipeWire frames never prevent idle session teardown.
        if pcm_rms_level(pcm_16k) > 0.0 {
            self.last_activity_at = now;
        }
        vec![LiveEffect::SendClientMessage(
            BidiClientMessage::RealtimeInput(BidiRealtimeInput::from_pcm_i16(pcm_16k)),
        )]
    }

    /// Emits `realtimeInput.audioStreamEnd` (used after seeding a single-turn PTT capture).
    pub fn on_audio_stream_end(&mut self) -> Vec<LiveEffect> {
        if self.state != LiveSessionState::Active || !self.pending_blocking_calls.is_empty() {
            return Vec::new();
        }
        vec![LiveEffect::SendClientMessage(
            BidiClientMessage::RealtimeInput(BidiRealtimeInput::audio_stream_end()),
        )]
    }

    /// Feeds the completion of a previously dispatched tool call.
    ///
    /// Late results for cancelled or unknown call IDs are ignored so stale `ToolResponse` messages
    /// are never sent to Gemini Live.
    pub fn on_tool_result(
        &mut self,
        call_id: &str,
        result: ToolResult,
        scheduling: Option<FunctionResponseScheduling>,
        now: Instant,
    ) -> Vec<LiveEffect> {
        if self.state != LiveSessionState::Active {
            return Vec::new();
        }
        if self.in_flight_calls.remove(call_id).is_none() {
            return Vec::new();
        }
        self.pending_blocking_calls.remove(call_id);
        self.last_activity_at = now;

        let fn_resp = BidiFunctionResponse::from_tool_result(
            call_id,
            &result,
            self.config.thinking_level,
            scheduling,
        );
        self.tools_used_this_turn.push(result);

        vec![LiveEffect::SendClientMessage(
            BidiClientMessage::ToolResponse(BidiToolResponse::single(
                fn_resp,
                self.config.thinking_level,
            )),
        )]
    }

    /// Evaluates idle teardown timeout at timestamp `now`.
    ///
    /// Idle timer is strictly paused while the model is speaking or any tool calls are in flight.
    pub fn on_tick(&mut self, now: Instant) -> Vec<LiveEffect> {
        if self.state != LiveSessionState::Active {
            return Vec::new();
        }
        if let (Some(start), Some((timeout, _))) = (self.awaiting_since, self.wake_followup) {
            // The reply window is bounded even when room noise keeps the RMS gate open.
            if now.saturating_duration_since(start) >= timeout {
                return self.begin_close(LiveCloseReason::IdleTimeout, true);
            }
        }
        if self.model_speaking
            || !self.in_flight_calls.is_empty()
            || !self.pending_blocking_calls.is_empty()
        {
            self.last_activity_at = now;
            return Vec::new();
        }
        if now.saturating_duration_since(self.last_activity_at) >= self.config.idle_timeout {
            return self.begin_close(LiveCloseReason::IdleTimeout, false);
        }
        Vec::new()
    }

    /// Emits a deduplicated [`BidiClientMessage::ContextUpdate`] whenever `context_summary`
    /// changes while the session is active.
    ///
    /// Enforces `1008` safety: suppressed without mutating `last_context_summary` while any
    /// `BLOCKING` tool call is pending so the pending update is delivered once blocking calls end.
    pub fn on_context_update(&mut self, context_summary: &str, _now: Instant) -> Vec<LiveEffect> {
        if self.state != LiveSessionState::Active || !self.pending_blocking_calls.is_empty() {
            return Vec::new();
        }
        let trimmed = context_summary.trim();
        if trimmed.is_empty() {
            return Vec::new();
        }
        if self.last_context_summary.as_deref() == Some(trimmed) {
            return Vec::new();
        }
        self.last_context_summary = Some(trimmed.to_string());
        vec![LiveEffect::SendClientMessage(
            BidiClientMessage::ContextUpdate(BidiContextUpdate::new(trimmed)),
        )]
    }

    /// Handles explicit user cancellation (Escape / `orca-ctl cancel` / shutdown).
    pub fn on_user_cancel(&mut self) -> Vec<LiveEffect> {
        self.begin_close(LiveCloseReason::UserCancelled, true)
    }

    /// Handles remote WebSocket closure.
    pub fn on_remote_close(&mut self, code: Option<u16>, reason: String) -> Vec<LiveEffect> {
        self.begin_close(LiveCloseReason::RemoteClosed { code, reason }, true)
    }

    /// Marks teardown complete (`Closing -> Closed`).
    pub fn mark_closed(&mut self) {
        self.state = LiveSessionState::Closed;
        self.model_speaking = false;
        self.in_flight_calls.clear();
        self.pending_blocking_calls.clear();
    }

    fn begin_close(
        &mut self,
        reason: LiveCloseReason,
        stop_playback_immediate: bool,
    ) -> Vec<LiveEffect> {
        if matches!(
            self.state,
            LiveSessionState::Closing | LiveSessionState::Closed
        ) {
            return Vec::new();
        }
        self.state = LiveSessionState::Closing;
        self.model_speaking = false;
        let mut effects = Vec::new();
        if stop_playback_immediate {
            effects.push(LiveEffect::StopPlaybackImmediate);
        }
        if let Some(mut partial) = self.pending_turn.take() {
            partial.interrupted = true;
            self.turns_completed = self.turns_completed.saturating_add(1);
            effects.push(LiveEffect::CommitTurn(partial));
        }
        if !self.in_flight_calls.is_empty() {
            let mut ids: Vec<String> = self.in_flight_calls.keys().cloned().collect();
            ids.sort();
            self.in_flight_calls.clear();
            self.pending_blocking_calls.clear();
            effects.push(LiveEffect::CancelToolCalls(ids));
        }
        effects.push(LiveEffect::CloseSession { reason });
        effects
    }
}

/// Parses explicit voice runtime-mode switch phrases (`"switch to local mode"`,
/// `"use hybrid mode"`, `"enable cloud mode"`, etc.) with optional `"hey orca"` prefix and
/// trailing `"please"`.
///
/// Strictly rejects unrelated phrases like `"switch to dark mode"` or `"local mode is fast"`.
pub fn parse_mode_switch_command(text: &str) -> Option<RuntimeMode> {
    let mut norm = normalize_voice_command(text);
    for prefix in ["hey orca ", "okay orca ", "ok orca ", "orca "] {
        if let Some(rest) = norm.strip_prefix(prefix) {
            norm = rest.trim().to_string();
            break;
        }
    }
    if let Some(rest) = norm.strip_suffix(" please") {
        norm = rest.trim().to_string();
    }
    if let Some(rest) = norm.strip_prefix("please ") {
        norm = rest.trim().to_string();
    }

    match norm.as_str() {
        "switch to local mode"
        | "use local mode"
        | "enable local mode"
        | "enter local mode"
        | "turn on local mode"
        | "go to local mode"
        | "local mode" => Some(RuntimeMode::Local),
        "switch to hybrid mode"
        | "use hybrid mode"
        | "enable hybrid mode"
        | "enter hybrid mode"
        | "turn on hybrid mode"
        | "go to hybrid mode"
        | "hybrid mode" => Some(RuntimeMode::Hybrid),
        "switch to cloud mode"
        | "use cloud mode"
        | "enable cloud mode"
        | "enter cloud mode"
        | "turn on cloud mode"
        | "go to cloud mode"
        | "cloud mode" => Some(RuntimeMode::Cloud),
        _ => None,
    }
}

/// The ASR may punctuate "Thanks." before "...now show me the flights."
/// Only stop capture immediately for an explicit request to stop listening.
fn is_immediate_live_exit_phrase(text: &str) -> bool {
    matches!(
        normalize_voice_command(text).as_str(),
        "stop listening" | "stop listening orca"
    )
}

fn normalize_voice_command(text: &str) -> String {
    let cleaned: String = text
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '\'' || c.is_whitespace() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn append_transcript_chunk(buf: &mut String, chunk: &str) {
    if chunk.is_empty() {
        return;
    }
    if buf.is_empty() {
        buf.push_str(chunk.trim_start());
        return;
    }
    let buf_ends_space = buf.chars().last().is_some_and(char::is_whitespace);
    let chunk_starts_space = chunk.chars().next().is_some_and(char::is_whitespace);
    if buf_ends_space && chunk_starts_space {
        buf.push_str(chunk.trim_start());
    } else if !buf_ends_space
        && !chunk_starts_space
        && buf.ends_with(['.', '!', '?'])
        && chunk.chars().next().is_some_and(char::is_alphanumeric)
    {
        buf.push(' ');
        buf.push_str(chunk);
    } else {
        buf.push_str(chunk);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::RiskClass;
    use serde_json::json;

    fn sample_tool_result(name: &str, ok: bool, summary: &str) -> ToolResult {
        ToolResult {
            name: name.to_string(),
            args: json!({}),
            risk: RiskClass::ReadOnly,
            ok,
            exec_ms: 10,
            summary: summary.to_string(),
            data: None,
        }
    }

    fn loud_pcm_chunk() -> Vec<i16> {
        (0..320)
            .map(|i| ((i as f32 * 0.2).sin() * 20_000.0) as i16)
            .collect()
    }

    #[test]
    fn wake_draft_followup_continues_after_details_and_a_reconnection() {
        use crate::live::LiveContinuity;
        use tokio_util::sync::CancellationToken;
        let now = Instant::now();
        let continuity = LiveContinuity::default();
        let mut thread = continuity.begin(&Default::default(), &CancellationToken::new(), now);
        for (request, answer, followup, expected) in [
            ("Let's draft a tweet.", "What should I say?", true, None),
            (
                "The beta is live.",
                "Here’s one: “Beta is live!”",
                true,
                Some("Beta is live!"),
            ),
            ("Could you make it shorter?", "“Live!”", true, Some("Live!")),
            ("Back to the tweet.", "Live!", true, Some("Live!")),
            (
                "Can you show me what we have?",
                "Here it is. Live!",
                true,
                Some("Live!"),
            ),
            (
                "Back to that draft. Mention Friday.",
                "“Live on Friday!”",
                true,
                Some("Live on Friday!"),
            ),
            (
                "Let's post it.",
                "Ready for review.",
                false,
                Some("Live on Friday!"),
            ),
        ] {
            let mut m = LiveSessionMachine::new(
                LiveMachineConfig {
                    single_turn: true,
                    ..Default::default()
                },
                now,
            );
            m.enable_wake_followup(Duration::from_secs(8), 12);
            m.resume_draft(thread.draft_context());
            m.on_server_message(BidiServerMessage::SetupComplete, now);
            let input = m.handle_server_content(
                BidiServerContent {
                    input_transcription: Some(request.into()),
                    turn_complete: true,
                    ..Default::default()
                },
                now,
            );
            assert!(input.contains(&LiveEffect::InputBoundary));
            let reply = m.handle_server_content(
                BidiServerContent {
                    output_transcription: Some(answer.into()),
                    turn_complete: true,
                    ..Default::default()
                },
                now,
            );
            let turn = reply
                .iter()
                .find_map(|effect| match effect {
                    LiveEffect::CommitTurn(turn) => Some(turn),
                    _ => None,
                })
                .unwrap();
            assert_eq!(turn.user_transcript, request);
            assert_eq!(turn.assistant_transcript, answer);
            assert!(!turn.interrupted);
            assert_eq!(m.awaiting_followup(), followup, "{request}");
            thread.observe(
                &turn.user_transcript,
                true,
                Some(&turn.assistant_transcript),
                now,
            );
            assert_eq!(thread.active_post_draft(), expected, "{request}");
        }
    }

    #[test]
    fn interruption_prefix_stays_with_the_correction_across_the_server_boundary() {
        for same_frame in [false, true] {
            let now = Instant::now();
            let mut machine = LiveSessionMachine::new(Default::default(), now);
            machine.on_server_message(BidiServerMessage::SetupComplete, now);
            machine.handle_server_content(
                BidiServerContent {
                    input_transcription: Some("Tell me about Boston".into()),
                    output_transcription: Some("The city".into()),
                    audio_chunks: vec![vec![1, 2]],
                    ..Default::default()
                },
                now,
            );
            machine.handle_server_content(
                BidiServerContent {
                    interrupted: true,
                    input_transcription: same_frame.then(|| "Make the video".into()),
                    ..Default::default()
                },
                now,
            );
            let events = machine.handle_server_content(
                BidiServerContent {
                    input_transcription: (!same_frame).then(|| "Make the video".into()),
                    output_transcription: Some(" stale ending".into()),
                    audio_chunks: vec![vec![1, 2]],
                    turn_complete: true,
                    ..Default::default()
                },
                now,
            );
            assert!(events
                .iter()
                .all(|e| !matches!(e, LiveEffect::PlayAudioPcm24k(_))));
            assert!(events.iter().any(|e| matches!(e,
                LiveEffect::CommitTurn(turn) if turn.interrupted
                    && turn.user_transcript == "Tell me about Boston"
                    && turn.assistant_transcript == "The city"
            )));
            assert_eq!(machine.current_user_transcript(), "Make the video");
            let events = machine.handle_server_content(
                BidiServerContent {
                    input_transcription: Some(" full screen.".into()),
                    output_transcription: Some("Done.".into()),
                    turn_complete: true,
                    ..Default::default()
                },
                now,
            );
            assert!(events.iter().any(|e| matches!(e,
                LiveEffect::CommitTurn(turn) if !turn.interrupted
                    && turn.user_transcript == "Make the video full screen."
            )));
        }
    }

    #[test]
    fn punctuation_alone_does_not_end_live_capture_mid_request() {
        let now = Instant::now();
        let mut machine = LiveSessionMachine::new(Default::default(), now);
        machine.on_server_message(BidiServerMessage::SetupComplete, now);
        for text in ["Thanks.", " Now show me the flights."] {
            machine.handle_server_content(
                BidiServerContent {
                    input_transcription: Some(text.into()),
                    ..Default::default()
                },
                now,
            );
            assert_eq!(machine.state(), LiveSessionState::Active);
        }
        assert_eq!(
            machine.current_user_transcript(),
            "Thanks. Now show me the flights."
        );
    }

    #[test]
    fn interrupted_then_completed_is_still_partial_and_the_next_turn_is_clean() {
        let now = Instant::now();
        let mut m = LiveSessionMachine::new(Default::default(), now);
        m.on_server_message(BidiServerMessage::SetupComplete, now);
        m.handle_server_content(
            BidiServerContent {
                input_transcription: Some("Draft a tweet".into()),
                output_transcription: Some("Today we are".into()),
                ..Default::default()
            },
            now,
        );
        m.handle_server_content(
            BidiServerContent {
                interrupted: true,
                ..Default::default()
            },
            now,
        );
        let partial = m.handle_server_content(
            BidiServerContent {
                turn_complete: true,
                ..Default::default()
            },
            now,
        );
        assert!(partial
            .iter()
            .any(|effect| matches!(effect, LiveEffect::CommitTurn(turn) if turn.interrupted)));
        let clean = m.handle_server_content(
            BidiServerContent {
                input_transcription: Some("Draft another tweet".into()),
                output_transcription: Some("Launch time!".into()),
                turn_complete: true,
                ..Default::default()
            },
            now,
        );
        assert!(clean
            .iter()
            .any(|effect| matches!(effect, LiveEffect::CommitTurn(turn) if !turn.interrupted)));
    }

    #[test]
    fn wake_followup_distinguishes_simple_requests_and_separate_input_boundaries() {
        let now = Instant::now();
        for (request, reply, offer) in [
            ("Turn the volume up", "Done.", false),
            (
                "Can you draft a post about the launch?",
                "The beta is open.",
                true,
            ),
            ("Please post that now.", "Done.", false),
            ("What's the time?", "It's noon. Anything else?", false),
            ("What is a lighthouse?", "A tower with a light.", false),
            (
                "Can you help me plan a trip?",
                "Let's start with travel dates.",
                true,
            ),
            ("I need a gift", "What's your budget?", true),
            ("Help me plan a trip", "Here's an option.", true),
            ("Can you help me plan a trip?", "", false),
        ] {
            let mut m = LiveSessionMachine::new(
                LiveMachineConfig {
                    single_turn: true,
                    ..Default::default()
                },
                now,
            );
            m.enable_wake_followup(Duration::from_secs(8), 12);
            m.on_server_message(BidiServerMessage::SetupComplete, now);
            m.handle_server_content(
                BidiServerContent {
                    input_transcription: Some(request.into()),
                    turn_complete: true,
                    ..Default::default()
                },
                now,
            );
            assert_eq!(m.state(), LiveSessionState::Active);
            let fx = m.handle_server_content(
                BidiServerContent {
                    output_transcription: Some(reply.into()),
                    turn_complete: true,
                    ..Default::default()
                },
                now,
            );
            assert_eq!(m.awaiting_followup(), offer, "{request} {reply}");
            assert_eq!(
                fx.contains(&LiveEffect::UpdateUi(LiveUiEvent::Followup)),
                offer
            );
            if offer {
                m.followup_ready(now + Duration::from_secs(3));
                assert!(m.on_tick(now + Duration::from_secs(10)).is_empty());
                m.on_mic_pcm(&loud_pcm_chunk(), now + Duration::from_secs(10));
                assert!(!m.on_tick(now + Duration::from_secs(11)).is_empty());
            } else if !reply.is_empty() {
                assert_eq!(m.state(), LiveSessionState::Closing);
            }
        }
    }

    #[test]
    fn wake_reply_can_continue_once_then_finish_and_escape_always_wins() {
        let now = Instant::now();
        for cancel in [false, true] {
            let mut m = LiveSessionMachine::new(
                LiveMachineConfig {
                    single_turn: true,
                    ..Default::default()
                },
                now,
            );
            m.enable_wake_followup(Duration::from_secs(8), 2);
            m.on_server_message(BidiServerMessage::SetupComplete, now);
            m.handle_server_content(
                BidiServerContent {
                    input_transcription: Some("Help me choose a monitor".into()),
                    output_transcription: Some("What's your budget?".into()),
                    turn_complete: true,
                    ..Default::default()
                },
                now,
            );
            assert!(m.awaiting_followup());
            if cancel {
                m.on_user_cancel();
                assert!(m.on_mic_pcm(&loud_pcm_chunk(), now).is_empty());
            } else {
                m.handle_server_content(
                    BidiServerContent {
                        input_transcription: Some("Under 300".into()),
                        ..Default::default()
                    },
                    now,
                );
                assert!(!m.awaiting_followup());
                m.handle_server_content(
                    BidiServerContent {
                        output_transcription: Some("Do you play games?".into()),
                        turn_complete: true,
                        ..Default::default()
                    },
                    now,
                );
            }
            assert_eq!(m.state(), LiveSessionState::Closing);
        }
    }

    #[test]
    fn local_speech_stops_buffered_audio_without_losing_mic_or_next_reply() {
        let now = Instant::now();
        let mut m = LiveSessionMachine::new(Default::default(), now);
        m.on_server_message(BidiServerMessage::SetupComplete, now);
        let audio = || BidiServerContent {
            audio_chunks: vec![vec![1, 2]],
            ..Default::default()
        };
        m.handle_server_content(audio(), now);
        assert!(m
            .interrupt_playback()
            .contains(&LiveEffect::StopPlaybackImmediate));
        assert!(m.handle_server_content(audio(), now).is_empty());
        assert!(matches!(
            m.on_mic_pcm(&loud_pcm_chunk(), now).as_slice(),
            [LiveEffect::SendClientMessage(_)]
        ));
        m.handle_server_content(
            BidiServerContent {
                interrupted: true,
                turn_complete: true,
                ..Default::default()
            },
            now,
        );
        assert!(m
            .handle_server_content(audio(), now)
            .contains(&LiveEffect::PlayAudioPcm24k(vec![1, 2])));
    }

    #[test]
    fn randomized_live_events_never_replay_a_call_or_resume_after_close() {
        // Fixed seeds make any failure reproducible without a scheduler or a network.
        for seed in 1..=1000_u64 {
            let mut random = seed;
            let mut next = || {
                random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
                random >> 32
            };
            let start = Instant::now();
            let mut machine = LiveSessionMachine::new(
                LiveMachineConfig {
                    blocking_tool_names: HashSet::from(["blocking".into()]),
                    ..Default::default()
                },
                start,
            );
            let mut dispatched = HashSet::new();
            let mut pending = HashSet::new();
            let mut ready = false;
            let stop_at = next() % 32;
            for step in 0..48 {
                let now = start + Duration::from_millis(step);
                let id = format!("call-{}", next() % 6);
                let event = next() % 9;
                let effects = if step == stop_at {
                    ready = false;
                    pending.clear();
                    if seed % 2 == 0 {
                        machine.on_user_cancel()
                    } else {
                        machine.on_remote_close(None, String::new())
                    }
                } else {
                    match event {
                        0 => {
                            ready = step < stop_at;
                            machine.on_server_message(BidiServerMessage::SetupComplete, now)
                        }
                        1 | 2 => {
                            let effects = machine.on_server_message(
                                BidiServerMessage::ToolCall(vec![LiveFunctionCall {
                                    id: id.clone(),
                                    name: "blocking".into(),
                                    args: json!({}),
                                }]),
                                now,
                            );
                            let first = ready && dispatched.insert(id.clone());
                            assert_eq!(
                                effects
                                    .iter()
                                    .filter(|e| matches!(e, LiveEffect::DispatchToolCall(_)))
                                    .count(),
                                usize::from(first),
                                "seed {seed}, step {step}"
                            );
                            if first {
                                pending.insert(id);
                            }
                            effects
                        }
                        3 => {
                            pending.remove(&id);
                            machine.on_server_message(
                                BidiServerMessage::ToolCallCancellation(vec![id]),
                                now,
                            )
                        }
                        4 => {
                            let expected = pending.remove(&id);
                            let effects = machine.on_tool_result(
                                &id,
                                sample_tool_result("blocking", true, "ok"),
                                None,
                                now,
                            );
                            assert_eq!(!effects.is_empty(), expected, "seed {seed}, step {step}");
                            effects
                        }
                        5 => machine.on_tick(now),
                        _ => {
                            let effects = match event {
                                6 => machine.on_mic_pcm(&[12; 320], now),
                                7 => machine.on_audio_stream_end(),
                                _ => machine.on_context_update(&step.to_string(), now),
                            };
                            assert_eq!(
                                !effects.is_empty(),
                                ready && pending.is_empty(),
                                "seed {seed}, step {step}"
                            );
                            effects
                        }
                    }
                };
                if step > stop_at {
                    assert!(effects.is_empty(), "seed {seed}, step {step}: {effects:?}");
                }
                assert_eq!(
                    machine.in_flight_call_count(),
                    pending.len(),
                    "seed {seed}, step {step}"
                );
                assert_eq!(machine.has_pending_blocking_calls(), !pending.is_empty());
                if step == stop_at + 3 {
                    machine.mark_closed();
                }
            }
        }
    }

    #[test]
    fn blocking_tool_call_enforces_1008_safe_mic_gating_while_non_blocking_streams() {
        let t0 = Instant::now();
        let mut blocking = HashSet::new();
        blocking.insert("slow_blocking_tool".to_string());
        let cfg = LiveMachineConfig {
            thinking_level: LiveThinkingLevel::Medium,
            idle_timeout: Duration::from_secs(30),
            single_turn: false,
            blocking_tool_names: blocking,
            non_blocking_tool_names: HashSet::new(),
        };
        let mut m = LiveSessionMachine::new(cfg, t0);
        assert_eq!(m.state(), LiveSessionState::WaitingSetup);

        // Before setupComplete, mic frames are suppressed
        assert!(m.on_mic_pcm(&loud_pcm_chunk(), t0).is_empty());

        let effects = m.on_server_message(BidiServerMessage::SetupComplete, t0);
        assert_eq!(m.state(), LiveSessionState::Active);
        assert_eq!(effects, vec![LiveEffect::UpdateUi(LiveUiEvent::Listening)]);

        // NON_BLOCKING tool call allows concurrent mic audio streaming
        let nb_effects = m.on_server_message(
            BidiServerMessage::ToolCall(vec![LiveFunctionCall {
                id: "nb-1".to_string(),
                name: "window_list".to_string(),
                args: json!({}),
            }]),
            t0 + Duration::from_secs(1),
        );
        assert!(nb_effects
            .iter()
            .any(|e| matches!(e, LiveEffect::DispatchToolCall(c) if c.id == "nb-1")));
        assert!(!m.has_pending_blocking_calls());
        let mic_during_nb = m.on_mic_pcm(&loud_pcm_chunk(), t0 + Duration::from_secs(2));
        assert_eq!(mic_during_nb.len(), 1);
        assert!(matches!(
            mic_during_nb[0],
            LiveEffect::SendClientMessage(BidiClientMessage::RealtimeInput(_))
        ));

        // BLOCKING tool call suppresses ALL outbound RealtimeInput AND ContextUpdate until response sent (1008-safe!)
        let b_effects = m.on_server_message(
            BidiServerMessage::ToolCall(vec![LiveFunctionCall {
                id: "blk-1".to_string(),
                name: "slow_blocking_tool".to_string(),
                args: json!({}),
            }]),
            t0 + Duration::from_secs(3),
        );
        assert!(b_effects
            .iter()
            .any(|e| matches!(e, LiveEffect::DispatchToolCall(c) if c.id == "blk-1")));
        assert!(m.has_pending_blocking_calls());
        assert!(
            m.on_mic_pcm(&loud_pcm_chunk(), t0 + Duration::from_secs(4))
                .is_empty(),
            "mic PCM MUST be suppressed while blocking tool call is pending"
        );
        assert!(
            m.on_context_update("workspace=9", t0 + Duration::from_secs(4))
                .is_empty(),
            "ContextUpdate MUST be suppressed while blocking tool call is pending"
        );

        // Once blocking tool completes, ToolResponse omits scheduling (MEDIUM thinking), mic & pending ContextUpdate resume!
        let resp_effects = m.on_tool_result(
            "blk-1",
            sample_tool_result("slow_blocking_tool", true, "done"),
            Some(FunctionResponseScheduling::Interrupt),
            t0 + Duration::from_secs(5),
        );
        assert_eq!(resp_effects.len(), 1);
        match &resp_effects[0] {
            LiveEffect::SendClientMessage(BidiClientMessage::ToolResponse(tr)) => {
                let wire = tr.to_wire_json();
                assert!(wire["toolResponse"]["functionResponses"][0]
                    .get("scheduling")
                    .is_none());
            }
            other => panic!("expected ToolResponse, got {other:?}"),
        }
        assert!(!m.has_pending_blocking_calls());
        assert_eq!(
            m.on_mic_pcm(&loud_pcm_chunk(), t0 + Duration::from_secs(6))
                .len(),
            1
        );
        assert_eq!(
            m.on_context_update("workspace=9", t0 + Duration::from_secs(6))
                .len(),
            1,
            "deferred ContextUpdate must emit once blocking call finishes"
        );
    }

    #[test]
    fn tool_call_cancellation_drops_late_results_and_unblocks_mic() {
        let t0 = Instant::now();
        let mut blocking = HashSet::new();
        blocking.insert("web_search".to_string());
        let mut m = LiveSessionMachine::new(
            LiveMachineConfig {
                blocking_tool_names: blocking,
                ..Default::default()
            },
            t0,
        );
        m.on_server_message(BidiServerMessage::SetupComplete, t0);
        m.on_server_message(
            BidiServerMessage::ToolCall(vec![LiveFunctionCall {
                id: "c-cancel".to_string(),
                name: "web_search".to_string(),
                args: json!({ "query": "rust" }),
            }]),
            t0,
        );
        assert!(m.has_pending_blocking_calls());

        let cancel_fx = m.on_server_message(
            BidiServerMessage::ToolCallCancellation(vec![
                "c-cancel".to_string(),
                "unknown".to_string(),
            ]),
            t0 + Duration::from_millis(100),
        );
        assert_eq!(
            cancel_fx,
            vec![LiveEffect::CancelToolCalls(vec!["c-cancel".to_string()])]
        );
        assert!(!m.has_pending_blocking_calls());
        assert_eq!(m.in_flight_call_count(), 0);

        // Late result for cancelled call MUST be ignored cleanly
        let late_fx = m.on_tool_result(
            "c-cancel",
            sample_tool_result("web_search", true, "late result"),
            None,
            t0 + Duration::from_millis(200),
        );
        assert!(late_fx.is_empty());
    }

    #[test]
    fn interrupted_cuts_playback_immediately_and_tracks_interaction_status() {
        let t0 = Instant::now();
        let mut m = LiveSessionMachine::new(LiveMachineConfig::default(), t0);
        m.on_server_message(BidiServerMessage::SetupComplete, t0);

        let play_fx = m.on_server_message(
            BidiServerMessage::ServerContent(BidiServerContent {
                audio_chunks: vec![vec![1, 2, 3, 4]],
                output_transcription: Some("Sure, I can help".to_string()),
                interaction_status: Some("INTERACTION_STATUS_SPEAKING".to_string()),
                ..Default::default()
            }),
            t0 + Duration::from_secs(1),
        );
        assert!(m.is_model_speaking());
        assert_eq!(m.interaction_status(), Some("INTERACTION_STATUS_SPEAKING"));
        assert!(play_fx
            .iter()
            .any(|e| matches!(e, LiveEffect::PlayAudioPcm24k(b) if b == &[1, 2, 3, 4])));

        // Barge-in interruption cuts audio immediately
        let intr_fx = m.on_server_message(
            BidiServerMessage::ServerContent(BidiServerContent {
                interrupted: true,
                interaction_status: Some("INTERACTION_STATUS_LISTENING".to_string()),
                ..Default::default()
            }),
            t0 + Duration::from_secs(2),
        );
        assert!(!m.is_model_speaking());
        assert_eq!(m.interaction_status(), Some("INTERACTION_STATUS_LISTENING"));
        assert!(intr_fx
            .iter()
            .any(|e| matches!(e, LiveEffect::StopPlaybackImmediate)));
        assert!(intr_fx
            .iter()
            .any(|e| matches!(e, LiveEffect::UpdateUi(LiveUiEvent::Listening))));
    }

    #[test]
    fn context_update_deduplicates_and_idle_timer_pauses_while_busy() {
        let t0 = Instant::now();
        let mut m = LiveSessionMachine::new(
            LiveMachineConfig {
                idle_timeout: Duration::from_secs(10),
                ..Default::default()
            },
            t0,
        );
        // Before setupComplete, context update is ignored
        assert!(m.on_context_update("workspace=1", t0).is_empty());

        m.on_server_message(BidiServerMessage::SetupComplete, t0);
        let fx1 = m.on_context_update("workspace=1; app=ghostty", t0 + Duration::from_secs(1));
        assert_eq!(fx1.len(), 1);
        assert!(matches!(
            fx1[0],
            LiveEffect::SendClientMessage(BidiClientMessage::ContextUpdate(_))
        ));
        // Duplicate context summary is deduplicated
        assert!(m
            .on_context_update("workspace=1; app=ghostty", t0 + Duration::from_secs(2))
            .is_empty());
        // Changed context emits update
        assert_eq!(
            m.on_context_update("workspace=2; app=brave", t0 + Duration::from_secs(3))
                .len(),
            1
        );

        // Model speaking pauses idle timer even after 15s
        m.on_server_message(
            BidiServerMessage::ServerContent(BidiServerContent {
                audio_chunks: vec![vec![0, 1]],
                ..Default::default()
            }),
            t0 + Duration::from_secs(3),
        );
        assert!(m.on_tick(t0 + Duration::from_secs(20)).is_empty());

        // Turn completes at t=21s, tool call starts at t=21s -> idle timer stays paused
        m.on_server_message(
            BidiServerMessage::ServerContent(BidiServerContent {
                turn_complete: true,
                ..Default::default()
            }),
            t0 + Duration::from_secs(21),
        );
        m.on_server_message(
            BidiServerMessage::ToolCall(vec![LiveFunctionCall {
                id: "t1".to_string(),
                name: "window_list".to_string(),
                args: json!({}),
            }]),
            t0 + Duration::from_secs(21),
        );
        assert!(m.on_tick(t0 + Duration::from_secs(40)).is_empty());

        // Tool finishes at t=41s; silent mic frames MUST NOT reset idle timer
        m.on_tool_result(
            "t1",
            sample_tool_result("window_list", true, "ok"),
            None,
            t0 + Duration::from_secs(41),
        );
        let silence = vec![0i16; 320];
        let _ = m.on_mic_pcm(&silence, t0 + Duration::from_secs(49));
        assert!(m.on_tick(t0 + Duration::from_secs(50)).is_empty());

        // At t=51s (10s after last real activity), idle timeout closes session
        let timeout_fx = m.on_tick(t0 + Duration::from_secs(51));
        assert_eq!(m.state(), LiveSessionState::Closing);
        assert!(timeout_fx.iter().any(|e| matches!(
            e,
            LiveEffect::CloseSession {
                reason: LiveCloseReason::IdleTimeout
            }
        )));
    }

    #[test]
    fn voice_mode_switch_and_exit_phrases_trigger_clean_close_without_false_positives() {
        assert_eq!(
            parse_mode_switch_command("Hey Orca, switch to local mode."),
            Some(RuntimeMode::Local)
        );
        assert_eq!(
            parse_mode_switch_command("use hybrid mode please"),
            Some(RuntimeMode::Hybrid)
        );
        assert_eq!(
            parse_mode_switch_command("switch to cloud mode"),
            Some(RuntimeMode::Cloud)
        );
        assert_eq!(parse_mode_switch_command("switch to dark mode"), None);
        assert_eq!(parse_mode_switch_command("local mode is great"), None);

        // Incremental "thanks" followed by ", now open YouTube" must NOT exit early
        let t0 = Instant::now();
        let mut m = LiveSessionMachine::new(LiveMachineConfig::default(), t0);
        m.on_server_message(BidiServerMessage::SetupComplete, t0);
        let fx1 = m.on_server_message(
            BidiServerMessage::ServerContent(BidiServerContent {
                input_transcription: Some("thanks".to_string()),
                ..Default::default()
            }),
            t0,
        );
        assert_eq!(m.state(), LiveSessionState::Active);
        assert!(!fx1
            .iter()
            .any(|e| matches!(e, LiveEffect::CloseSession { .. })));

        let fx2 = m.on_server_message(
            BidiServerMessage::ServerContent(BidiServerContent {
                input_transcription: Some(", now open YouTube".to_string()),
                turn_complete: true,
                ..Default::default()
            }),
            t0 + Duration::from_secs(1),
        );
        assert_eq!(m.state(), LiveSessionState::Active);
        assert!(fx2.contains(&LiveEffect::InputBoundary));

        // Clean turnComplete on "thanks" exits smoothly
        let fx3 = m.on_server_message(
            BidiServerMessage::ServerContent(BidiServerContent {
                input_transcription: Some("thanks".to_string()),
                turn_complete: true,
                ..Default::default()
            }),
            t0 + Duration::from_secs(2),
        );
        assert_eq!(m.state(), LiveSessionState::Closing);
        assert!(fx3.iter().any(|e| matches!(
            e,
            LiveEffect::CloseSession {
                reason: LiveCloseReason::ExitPhrase
            }
        )));

        // Voice mode switch out of Cloud mode triggers ModeSwitch close
        let mut m2 = LiveSessionMachine::new(LiveMachineConfig::default(), t0);
        m2.on_server_message(BidiServerMessage::SetupComplete, t0);
        let fx_switch = m2.on_server_message(
            BidiServerMessage::ServerContent(BidiServerContent {
                input_transcription: Some("Hey Orca, switch to hybrid mode".to_string()),
                turn_complete: true,
                ..Default::default()
            }),
            t0 + Duration::from_secs(1),
        );
        assert_eq!(m2.state(), LiveSessionState::Closing);
        assert!(fx_switch.iter().any(|e| matches!(
            e,
            LiveEffect::CloseSession {
                reason: LiveCloseReason::ModeSwitch(RuntimeMode::Hybrid)
            }
        )));
    }

    #[test]
    fn mode_description_does_not_switch_at_any_pair_of_chunk_boundaries() {
        let text = "Local mode is useful.";
        let now = Instant::now();
        for a in 0..=text.len() {
            for b in a..=text.len() {
                let mut machine = LiveSessionMachine::new(LiveMachineConfig::default(), now);
                machine.on_server_message(BidiServerMessage::SetupComplete, now);
                for (i, chunk) in [&text[..a], &text[a..b], &text[b..]]
                    .into_iter()
                    .enumerate()
                {
                    let events = machine.on_server_message(
                        BidiServerMessage::ServerContent(BidiServerContent {
                            input_transcription: Some(chunk.into()),
                            turn_complete: i == 2,
                            ..Default::default()
                        }),
                        now,
                    );
                    assert!(
                        !events
                            .iter()
                            .any(|fx| matches!(fx, LiveEffect::CloseSession { .. })),
                        "{a},{b}"
                    );
                    assert_eq!(machine.state(), LiveSessionState::Active);
                }
            }
        }
    }

    #[test]
    fn persistent_mode_changes_require_a_complete_utterance() {
        let now = Instant::now();
        for (tail, switch) in [(" is great", false), ("", true)] {
            let mut machine = LiveSessionMachine::new(LiveMachineConfig::default(), now);
            machine.on_server_message(BidiServerMessage::SetupComplete, now);
            for (text, complete) in [("local mode", false), (tail, true)] {
                let effects = machine.on_server_message(
                    BidiServerMessage::ServerContent(BidiServerContent {
                        input_transcription: Some(text.to_string()),
                        turn_complete: complete,
                        ..Default::default()
                    }),
                    now,
                );
                assert_eq!(
                    effects.iter().any(|fx| matches!(
                        fx,
                        LiveEffect::CloseSession {
                            reason: LiveCloseReason::ModeSwitch(RuntimeMode::Local)
                        }
                    )),
                    switch && complete
                );
            }
        }
    }

    #[test]
    fn explicit_disable_differs_from_ending_this_conversation() {
        let now = Instant::now();
        let mut machine = LiveSessionMachine::new(LiveMachineConfig::default(), now);
        machine.on_server_message(BidiServerMessage::SetupComplete, now);
        for complete in [false, true] {
            let effects = machine.on_server_message(
                BidiServerMessage::ServerContent(BidiServerContent {
                    input_transcription: (!complete)
                        .then(|| "turn off conversation mode".to_string()),
                    turn_complete: complete,
                    ..Default::default()
                }),
                now,
            );
            assert_eq!(
                effects.iter().any(|fx| matches!(
                    fx,
                    LiveEffect::CloseSession {
                        reason: LiveCloseReason::ConversationDisabled
                    }
                )),
                complete
            );
        }
    }

    #[test]
    fn graceful_drain_closes_omit_stop_playback_while_abrupt_closes_cut_immediately() {
        let t0 = Instant::now();

        // 1. SingleTurnComplete omits StopPlaybackImmediate so pw-play finishes draining reply audio
        let mut single = LiveSessionMachine::new(
            LiveMachineConfig {
                single_turn: true,
                ..Default::default()
            },
            t0,
        );
        single.on_server_message(BidiServerMessage::SetupComplete, t0);
        let fx_single = single.on_server_message(
            BidiServerMessage::ServerContent(BidiServerContent {
                audio_chunks: vec![vec![1, 2, 3, 4]],
                output_transcription: Some("All set.".to_string()),
                turn_complete: true,
                ..Default::default()
            }),
            t0 + Duration::from_secs(1),
        );
        assert!(fx_single.iter().any(|e| matches!(
            e,
            LiveEffect::CloseSession {
                reason: LiveCloseReason::SingleTurnComplete
            }
        )));
        assert!(
            !fx_single
                .iter()
                .any(|e| matches!(e, LiveEffect::StopPlaybackImmediate)),
            "SingleTurnComplete must NOT emit StopPlaybackImmediate before drain"
        );

        // 2. turnComplete-triggered ExitPhrase omits StopPlaybackImmediate
        let mut polite_exit = LiveSessionMachine::new(LiveMachineConfig::default(), t0);
        polite_exit.on_server_message(BidiServerMessage::SetupComplete, t0);
        let fx_exit = polite_exit.on_server_message(
            BidiServerMessage::ServerContent(BidiServerContent {
                input_transcription: Some("thanks".to_string()),
                output_transcription: Some("You're welcome.".to_string()),
                turn_complete: true,
                ..Default::default()
            }),
            t0 + Duration::from_secs(1),
        );
        assert!(fx_exit.iter().any(|e| matches!(
            e,
            LiveEffect::CloseSession {
                reason: LiveCloseReason::ExitPhrase
            }
        )));
        assert!(!fx_exit
            .iter()
            .any(|e| matches!(e, LiveEffect::StopPlaybackImmediate)));

        // 3. IdleTimeout omits StopPlaybackImmediate
        let mut idle = LiveSessionMachine::new(
            LiveMachineConfig {
                idle_timeout: Duration::from_secs(5),
                ..Default::default()
            },
            t0,
        );
        idle.on_server_message(BidiServerMessage::SetupComplete, t0);
        let fx_idle = idle.on_tick(t0 + Duration::from_secs(6));
        assert!(fx_idle.iter().any(|e| matches!(
            e,
            LiveEffect::CloseSession {
                reason: LiveCloseReason::IdleTimeout
            }
        )));
        assert!(!fx_idle
            .iter()
            .any(|e| matches!(e, LiveEffect::StopPlaybackImmediate)));

        // 4. Abrupt closes (UserCancelled, ModeSwitch, GoAway, RemoteClosed, mid-turn explicit stop)
        //    MUST emit StopPlaybackImmediate immediately.
        let mut cancel_m = LiveSessionMachine::new(LiveMachineConfig::default(), t0);
        cancel_m.on_server_message(BidiServerMessage::SetupComplete, t0);
        assert!(cancel_m
            .on_user_cancel()
            .iter()
            .any(|e| matches!(e, LiveEffect::StopPlaybackImmediate)));

        let mut goaway_m = LiveSessionMachine::new(LiveMachineConfig::default(), t0);
        goaway_m.on_server_message(BidiServerMessage::SetupComplete, t0);
        assert!(goaway_m
            .on_server_message(BidiServerMessage::GoAway { time_left: None }, t0)
            .iter()
            .any(|e| matches!(e, LiveEffect::StopPlaybackImmediate)));

        let mut remote_m = LiveSessionMachine::new(LiveMachineConfig::default(), t0);
        remote_m.on_server_message(BidiServerMessage::SetupComplete, t0);
        assert!(remote_m
            .on_remote_close(Some(1001), "going away".to_string())
            .iter()
            .any(|e| matches!(e, LiveEffect::StopPlaybackImmediate)));

        let mut mid_stop = LiveSessionMachine::new(LiveMachineConfig::default(), t0);
        mid_stop.on_server_message(BidiServerMessage::SetupComplete, t0);
        assert!(mid_stop
            .on_server_message(
                BidiServerMessage::ServerContent(BidiServerContent {
                    input_transcription: Some("stop listening".to_string()),
                    ..Default::default()
                }),
                t0,
            )
            .iter()
            .any(|e| matches!(e, LiveEffect::StopPlaybackImmediate)));
    }
}
