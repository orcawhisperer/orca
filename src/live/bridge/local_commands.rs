//! A Live function call is a proposal. Acknowledging it must not execute a
//! partial command. An input transcription can arrive after the proposal,
//! and a blocking function call needs a response before a turn can finish.
use super::*;
use crate::types::RouterDecision;

pub(super) fn local_command(name: &str) -> bool {
    matches!(
        name,
        "timer_set"
            | "timer_cancel"
            | "memory_save"
            | "memory_forget"
            | "memory_list"
            | "memory_recall"
            | "workspace_switch"
            | "window_move_workspace"
            | "window_focus_app"
            | "window_toggle_fullscreen"
            | "workspace_layout_toggle"
            | FOCUSED_CONTROL
            | "volume_adjust"
            | "volume_mute_toggle"
            | "mic_mute_toggle"
            | "brightness_adjust"
            | "media_control"
            | "nightlight_toggle"
            | "dnd_toggle"
            | "theme_set"
            | "reminder_set"
            | "launch_app"
            | "project_open"
    )
}

fn direct_request(input: &str) -> Option<ToolCall> {
    if input.trim().is_empty() || crate::tool_policy::withholds_action(input) {
        return None;
    }
    if let Some(decision) = crate::router_t0::personal_memory_request(input) {
        return match decision {
            RouterDecision::Action { tool_call, .. } if local_command(&tool_call.name) => {
                Some(tool_call)
            }
            _ => None,
        };
    }
    if let Some(mut exact) = crate::router_t0::focused_control(input) {
        exact.name = FOCUSED_CONTROL.into();
        return Some(exact);
    }
    crate::actions::expected_action(input).filter(|call| local_command(&call.name))
}

// A successful cloud message can arrive before a tool proposal, or in
// place of one. Only an executor has evidence for a local action.
const GUIDE_UNAVAILABLE: &str = "I couldn't verify the control. I didn't click anything.";

fn missing_receipt(input: &str) -> Option<&'static str> {
    let words = crate::router_t0::strip_wake_prefix(input).trim();
    if words.is_empty() {
        return None;
    }
    if crate::guide::request(words).is_some() {
        return Some(GUIDE_UNAVAILABLE);
    }
    if crate::activity::requested(words) {
        // Hold model text until the local recap replaces it.
        return Some(crate::activity::NO_RECENT);
    }
    if let Some(prompt) = crate::router_t0::spoken_clarification(words) {
        return Some(prompt);
    }
    if crate::router_t0::chat_note_request(words).is_some() {
        return Some("I can’t manage local chat notes over Live audio. Type that request in Now.");
    }
    if matches!(
        crate::router_t0::personal_memory_request(words),
        Some(RouterDecision::DirectReply { .. })
    ) {
        return Some(
            "I didn’t change any saved memories. You can review them in Now, under Memories.",
        );
    }
    if crate::tool_policy::withholds_action(words) {
        return crate::endpointing::ends_in_withdrawal(words)
            .then_some("I didn't act on that request.");
    }
    if let Some(expected) = crate::tool_policy::RequestScope::new(words, true).expected {
        return Some(expected.missing());
    }
    direct_request(words).map(|_| "I didn't run that command.")
}

#[derive(Default)]
pub(super) struct Proposals {
    first: Option<LiveFunctionCall>,
    ids: HashSet<String>,
    veto: bool,
    // Gemini may start speaking before the input transcription arrives.
    // Hold only the initial audio plus the most recent rolling caption.
    early_audio: Vec<u8>,
    early_caption: Option<String>,
}

impl Proposals {
    pub(super) fn cancelled(&mut self, message: &BidiServerMessage) {
        // Some peers retract the command after receiving the pending
        // response. The transport no longer regards that ID as in flight.
        if let BidiServerMessage::ToolCallCancellation(ids) = message {
            self.veto |= ids.iter().any(|id| self.ids.contains(id));
        }
    }

    fn guard_output(&mut self, fx: &mut Vec<LiveEffect>, machine: &LiveSessionMachine) {
        if fx.iter().any(|effect| {
            matches!(
                effect,
                LiveEffect::StopPlaybackImmediate
                    | LiveEffect::CommitTurn(CompletedLiveTurn {
                        interrupted: true,
                        ..
                    })
            )
        }) {
            self.early_audio.clear();
            self.early_caption = None;
            return;
        }
        let committed = fx.iter().find_map(|effect| match effect {
            LiveEffect::CommitTurn(turn) => Some(turn.user_transcript.as_str()),
            _ => None,
        });
        let input = committed.unwrap_or_else(|| machine.current_user_transcript());
        if input.is_empty() && committed.is_none() {
            fx.retain(|effect| match effect {
                LiveEffect::PlayAudioPcm24k(bytes) => {
                    // At most five seconds of signed 16-bit mono PCM.
                    if self.early_audio.len().saturating_add(bytes.len()) <= 5 * 24_000 * 2 {
                        self.early_audio.extend_from_slice(bytes);
                    }
                    false
                }
                LiveEffect::UpdateUi(LiveUiEvent::AssistantTranscript(text)) => {
                    self.early_caption = Some(text.clone());
                    false
                }
                _ => true,
            });
            return;
        }
        if missing_receipt(input).is_some() {
            self.early_audio.clear();
            self.early_caption = None;
            fx.retain(|effect| {
                !matches!(
                    effect,
                    LiveEffect::PlayAudioPcm24k(_)
                        | LiveEffect::UpdateUi(LiveUiEvent::AssistantTranscript(_))
                )
            });
            if !fx
                .iter()
                .any(|effect| matches!(effect, LiveEffect::StopPlaybackImmediate))
            {
                fx.insert(0, LiveEffect::StopPlaybackImmediate);
            }
            return;
        }
        if !self.early_audio.is_empty() {
            fx.insert(
                0,
                LiveEffect::PlayAudioPcm24k(std::mem::take(&mut self.early_audio)),
            );
        }
        if let Some(text) = self.early_caption.take() {
            fx.insert(
                0,
                LiveEffect::UpdateUi(LiveUiEvent::AssistantTranscript(text)),
            );
        }
    }

    pub(super) fn intercept(&mut self, fx: &mut Vec<LiveEffect>, machine: &mut LiveSessionMachine) {
        if self.first.is_none() {
            self.first = fx.iter().find_map(|effect| match effect {
                LiveEffect::DispatchToolCall(call) => Some(call.clone()),
                _ => None,
            });
            if self.first.is_some() {
                // Cut any streamed acknowledgement that arrived before the call.
                fx.insert(0, LiveEffect::StopPlaybackImmediate);
            }
        }
        let Some(first) = &self.first else {
            self.guard_output(fx, machine);
            return;
        };
        self.early_audio.clear();
        self.early_caption = None;
        let mut pending = Vec::new();
        for effect in std::mem::take(fx) {
            match effect {
                LiveEffect::DispatchToolCall(call) => {
                    // A second distinct proposal cannot widen the request.
                    // Even reads can send page text or an image off-device.
                    self.veto |= call.name != first.name
                        || call.args != first.args
                        || self.ids.len() >= 16
                        || (call.name == FOCUSED_CONTROL && call.args != serde_json::json!({}));
                    if !self.veto {
                        self.ids.insert(call.id.clone());
                    }
                    let result = ToolResult {
                        risk: tool_risk(&call.name).unwrap_or(RiskClass::ExplicitOnly),
                        name: call.name,
                        args: serde_json::json!({}),
                        ok: false,
                        exec_ms: 0,
                        summary: "Awaiting the complete voice instruction. Orca will report the outcome locally. Do not repeat the call or claim success.".into(),
                        data: None,
                    };
                    pending.extend(machine.on_tool_result(&call.id, result, None, Instant::now()));
                }
                // A spoken model confirmation would precede the local commit.
                LiveEffect::PlayAudioPcm24k(_)
                | LiveEffect::UpdateUi(LiveUiEvent::AssistantTranscript(_)) => {}
                other => fx.push(other),
            }
        }
        fx.extend(pending);
    }
}

impl LiveRuntimeLoopState {
    fn fresh_command(&self, turn: &CompletedLiveTurn) -> bool {
        !self.local_proposals.veto
            && !turn.interrupted
            && !turn.user_transcript.trim().is_empty()
            && !crate::activity::requested(&turn.user_transcript)
            && crate::router_t0::spoken_clarification(&turn.user_transcript).is_none()
            && !crate::tool_policy::withholds_action(&turn.user_transcript)
            && !self.reset_requested
            && !self.awaiting_fresh_input
            && self.current_turn_policy.is_none()
            && self.in_flight_cancels.is_empty()
            && self.session_taint.is_empty()
            && !self.session_cancel.is_cancelled()
            && !self.shutdown.is_cancelled()
            && is_cloud_mode_active(self.mode_gate.as_ref())
    }

    fn ready_to_commit(&self, turn: &CompletedLiveTurn, name: &str) -> bool {
        self.fresh_command(turn)
            && crate::guide::request(&turn.user_transcript).is_none()
            && (matches!(
                name,
                "memory_save" | "memory_forget" | "memory_list" | "memory_recall"
            ) || self.allowed_tools.contains(name))
            && turn.tool_results.iter().all(|r| !r.ok && r.name == name)
    }

    /// A generic voice turn must never cause a GetActiveTab request.
    /// Wait for a complete, scoped browser request, even on a warmed socket.
    pub(super) async fn prepare_browser_origin(&mut self, turn: &CompletedLiveTurn) {
        let input = crate::router_t0::strip_wake_prefix(&turn.user_transcript);
        if turn.interrupted
            || self.local_proposals.veto
            || self.awaiting_fresh_input
            || self.reset_requested
            || !self.session_taint.is_empty()
            || self.session_cancel.is_cancelled()
            || self.shutdown.is_cancelled()
            || !is_cloud_mode_active(self.mode_gate.as_ref())
            || self.active_browser_origin.is_some()
            || crate::router_t0::spoken_clarification(input).is_some()
            || !crate::tool_policy::RequestScope::new(input, true).uses_browser()
        {
            return;
        }
        self.active_browser_origin = self
            .actions
            .requested_browser_origin(&self.session_cancel)
            .await;
    }

    /// Longer operations (including approvals) use the existing cancellable
    /// worker. Keep processing the local review microphone while it runs.
    pub(super) fn start_deferred_tool(&mut self, turn: &CompletedLiveTurn) -> Option<String> {
        let first = self.local_proposals.first.as_ref()?;
        if !self.ready_to_commit(turn, &first.name) || turn.tool_results.is_empty() {
            return None;
        }
        let input = &turn.user_transcript;
        let player = first.name == "window_toggle_fullscreen"
            && (intent::video_followup(input, self.thread.last_request()).is_some()
                || LlmTurnPolicy::new(input, vec![])
                    .with_active_browser_origin(self.active_browser_origin.clone())
                    .with_user_thread_transcripts(self.session_user_transcripts.clone())
                    .requested_player_fullscreen()
                    .is_some());
        if local_command(&first.name) && !player {
            return None;
        }
        let first = std::mem::take(&mut self.local_proposals).first?;
        let id = first.id.clone();
        self.spawn_tool_batch(vec![first], input);
        Some(id)
    }

    /// Only report the actual local result. No tool output, clipboard text
    /// or browser state is appended to the Live provider's session.
    pub(super) fn outcome(&self, result: &ToolResult) -> String {
        if let Some(receipt) =
            self.ui
                .present_read(result, self.cfg.ledger.privacy_mode, &self.session_cancel)
        {
            return receipt;
        }
        if self.cfg.ledger.privacy_mode && is_privacy_sensitive_tool_result(result) {
            return if result.ok {
                "The command finished. Details are private."
            } else {
                "I couldn't verify that command."
            }
            .into();
        }
        match result.name.as_str() {
            "browser_act"
                if result.ok && matches!(self.post_outcome, Some(PostOutcome::Submitted)) =>
            {
                "X confirmed the post.".into()
            }
            "browser_act" if result.args == crate::tool_policy::x_review_call().args => {
                "Publication unconfirmed. Check X before retrying.".into()
            }
            "project_open" if result.ok => {
                "Asked the file manager to open the project folder.".into()
            }
            "project_open" => "I couldn't open that project. Can you spell the name?".into(),
            _ if result
                .data
                .as_ref()
                .is_some_and(|d| d["refused"].is_string())
                || result.summary.starts_with("Policy denied:") =>
            {
                "I need one clear request for that action.".into()
            }
            _ if result.summary.trim().is_empty() => "I couldn't verify the outcome.".into(),
            _ => sanitize_single_line(
                crate::tool_policy::outcomes::receipt(result).unwrap_or(&result.summary),
                500,
            ),
        }
    }

    /// Execute a deterministic control only from a complete request. Never
    /// repeat it after a deferred worker or another tool produced a receipt.
    pub(super) async fn finish_local_command(&mut self, turn: &mut CompletedLiveTurn) {
        let guide = crate::guide::request(&turn.user_transcript);
        if !matches!(guide, Some(crate::guide::Guide::Clear)) {
            crate::guide::cancel(&self.ui, self.guide.browser.as_ref());
        }
        if let Some(guide) = guide {
            let fresh = self.fresh_command(turn)
                && !self.guide.cancel.is_cancelled()
                && turn.tool_results.iter().all(|r| !r.ok);
            self.local_proposals = Proposals::default();
            turn.assistant_transcript.clear();
            if turn.interrupted
                || self.session_cancel.is_cancelled()
                || self.shutdown.is_cancelled()
            {
                return;
            }
            let reply = if fresh {
                tokio::select! {
                    biased;
                    _ = self.shutdown.cancelled() => return,
                    _ = self.session_cancel.cancelled() => return,
                    result = crate::guide::present(
                        guide, self.guide.focus.clone(), &self.ui, self.guide.browser.as_ref(), &self.guide.cancel,
                    ) => result,
                }
            } else {
                GUIDE_UNAVAILABLE
            };
            if !self.guide.cancel.is_cancelled() {
                turn.assistant_transcript = reply.into();
                if let Some(send) = &self.local_receipt {
                    send(reply, false);
                }
            }
            return;
        }
        if crate::activity::requested(&turn.user_transcript) {
            self.local_proposals = Proposals::default();
            if !turn.interrupted
                && !self.session_cancel.is_cancelled()
                && !self.shutdown.is_cancelled()
            {
                let summary = self
                    .ui
                    .recent_actions
                    .summary()
                    .unwrap_or_else(|| crate::activity::NO_RECENT.into());
                if let Some(send) = &self.local_receipt {
                    send(&summary, false);
                }
                turn.assistant_transcript = summary;
            }
            return;
        }
        if self.local_proposals.first.is_none() && !turn.tool_results.is_empty() {
            return;
        }
        let direct = direct_request(&turn.user_transcript);
        let Some(requested) = self
            .local_proposals
            .first
            .as_ref()
            .map(|call| call.name.clone())
            .or_else(|| {
                direct
                    .as_ref()
                    .filter(|c| {
                        matches!(
                            c.name.as_str(),
                            "timer_set"
                                | "timer_cancel"
                                | "memory_save"
                                | "memory_forget"
                                | "memory_list"
                                | "memory_recall"
                                | "volume_adjust"
                                | "volume_mute_toggle"
                        )
                    })
                    .map(|call| call.name.clone())
            })
        else {
            if !turn.interrupted
                && !self.session_cancel.is_cancelled()
                && !self.shutdown.is_cancelled()
            {
                if let Some(notice) = missing_receipt(&turn.user_transcript) {
                    turn.assistant_transcript = notice.into();
                    if let Some(send) = &self.local_receipt {
                        send(notice, false);
                    }
                }
            }
            return;
        };
        let requested = requested.as_str();
        let memory = requested.starts_with("memory_");
        let read_epoch =
            matches!(requested, "memory_list" | "memory_recall").then(|| self.ui.memory_epoch());
        let timers = requested.starts_with("timer_");
        // Remote speech or a model proposal must never unmute a device.
        // The local typed and push-to-talk routes accept explicit mic verbs.
        let safe = requested != "mic_mute_toggle" && self.ready_to_commit(turn, requested);
        self.local_proposals = Proposals::default();
        let result = match direct
            .as_ref()
            .filter(|call| safe && call.name == requested)
        {
            Some(exact) => {
                let focus = (requested == FOCUSED_CONTROL)
                    .then(|| crate::router_t0::focused_control(&turn.user_transcript))
                    .flatten();
                let mut result = self
                    .actions
                    .execute_with_policy_cancellable(
                        focus.as_ref().unwrap_or(exact),
                        ToolOrigin::T0Exact,
                        None,
                        &self.session_cancel,
                    )
                    .await;
                if focus.is_some() {
                    result.name = FOCUSED_CONTROL.into();
                    result.args = serde_json::json!({});
                    result.data = None;
                }
                result
            }
            None => ToolResult {
                name: requested.to_owned(),
                args: serde_json::json!({}),
                ok: false,
                risk: tool_risk(requested).unwrap_or(RiskClass::ExplicitOnly),
                exec_ms: 0,
                summary: if let Some(prompt) =
                    crate::router_t0::spoken_clarification(&turn.user_transcript)
                {
                    prompt
                } else if memory {
                    "I made no changes to saved memory."
                } else if timers {
                    "I made no timer changes."
                } else {
                    "I didn't run that. I need one complete request."
                }
                .into(),
                data: None,
            },
        };
        // Replace the provisional acknowledgements with the actual receipt.
        turn.tool_results.retain(|r| r.ok);
        let receipt = if let Some(epoch) = read_epoch {
            self.ui
                .present_memory_read(
                    &result,
                    epoch,
                    self.cfg.ledger.privacy_mode,
                    &self.session_cancel,
                )
                .to_owned()
        } else if memory {
            match (result.ok, requested) {
                (true, "memory_save") => "I saved that memory.",
                (true, "memory_forget") => "I removed that memory.",
                _ => "I made no changes to saved memory.",
            }
            .to_owned()
        } else if self.cfg.ledger.privacy_mode && timers && result.ok {
            "I updated the timer.".into()
        } else if self.cfg.ledger.privacy_mode && result.ok {
            "The desktop command completed.".into()
        } else {
            result.summary.clone()
        };
        self.saw_sensitive_tool_in_turn |= memory;
        if !turn.interrupted && !self.session_cancel.is_cancelled() && !self.shutdown.is_cancelled()
        {
            if let Some(send) = &self.local_receipt {
                send(&receipt, timers && result.ok);
            }
        }
        turn.assistant_transcript = receipt;
        turn.tool_results.push(result);
    }
}
