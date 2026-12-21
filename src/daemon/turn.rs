//! Single-turn execution pipeline (routine check, T0 fast path, T0.5 TurnGate reflex,
//! BrainOrchestrator tool loop, TTS/barge-in completion, and async SQLite ledger persistence).

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::Utc;
use orca::timing::{Stage, TurnTiming};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::{error, warn};

use orca::actions::{
    filter_tools_for_privacy_mode, filter_tools_for_runtime_mode, is_privacy_sensitive_tool_name,
    is_privacy_sensitive_tool_result, redact_tool_result_for_ledger, tool_risk, LlmTurnPolicy,
};
use orca::audio::ChimeKind;
use orca::brain::{
    guard_failed_browser_act_reply, guard_failed_file_open_reply, guard_unminted_approval_reply,
    join_heard_sentences, synthesize_fallback_reply, BrainError, BrainOrchestrator, BrainProvider,
    TurnExecutionInput, TurnOutput, TurnPromptContext,
};
use orca::context::read_desktop_context;
use orca::decisions::{
    DecisionError, OsReflexAction, SpeculativeRaceGate, TurnGateInput, TurnGateVerdict,
};
use orca::discourse::{
    extract_assistant_question, reply_ends_with_question, DiscourseMode, PriorJobHint, ThreadState,
};
use orca::ipc::IpcResponse;
use orca::jobs::format_workdirs_context_hint;
use orca::ledger::{
    API_USAGE_KIND_GEMINI_DECISION, API_USAGE_KIND_SCREEN_INSPECT, API_USAGE_KIND_WEB_SEARCH,
};
use orca::memory::{normalize_routine_phrase, VoiceRoutine};
use orca::router_t0::{route_with_context, strip_wake_prefix};
use orca::tts::{speak_stream, SpeakOutcome};
use orca::types::{
    Config, DesktopContext, RiskClass, RouteKind, RouterDecision, RuntimeMode, ToolOrigin,
    ToolResult, TriggerMode, TurnCacheUsage, TurnRecord,
};
use orca::ui_state::{SpeakingUpdate, UiRoute, UiTriggerMode, PRIVACY_REDACTED_REPLY};

use super::bridges::build_hybrid_user_memory_prompt;
use super::file_surfaces::{
    apply_recent_file_search_context_for_llm_turn, build_recent_file_search_context_at,
    gate_t0_file_decision, record_t0_file_find_context_at, take_file_pick_at,
    transcript_looks_like_file_results_followup, FileOffer, RecentFileFollowupInput,
};
use super::input::{BargeInCapture, SubmapGuard};
use super::state::{brain_provider_display_name, BrainRuntime, DaemonState};
use super::surfaces::{
    execute_routine_cancellable, refresh_usage_summary_for, tool_result_is_tainting,
};
use super::voice::ActiveBargeIn;

/// Returns `true` when the previous non-cancelled turn's `pinned_tab` refusal should unlock
/// short follow-up confirmations (`"sure"`, `"ok"`, `"close it"`) on the current LLM turn.
///
/// Strictly requires continuing the active thread without a history reset so `NewTopic`,
/// `new-topic`, idle expiry, and unrelated `JobFollowup` turns never inherit pinned-tab approval.
pub(crate) fn should_carry_prior_pinned_tab_refusal(
    clear_history: bool,
    mode: DiscourseMode,
    last_turn_refused_pinned_tab: bool,
) -> bool {
    !clear_history && mode == DiscourseMode::ContinueThread && last_turn_refused_pinned_tab
}

/// Returns `true` when a cancelled mid-stream turn should record TTS interruption context in
/// short-term history (voice barge-in capture, executed tools, or at least one heard sentence
/// from PTT/Escape cancellation).
pub(crate) fn should_record_cancelled_interruption(
    has_barge_in_capture: bool,
    has_executed_tools: bool,
    heard: &str,
) -> bool {
    has_barge_in_capture || has_executed_tools || !heard.is_empty()
}

/// Selects the assistant reply string committed to `SessionService` on a cancelled voice barge-in,
/// redacting sensitive replies consistently with normal `privacy_mode` turns.
pub(crate) fn cancelled_barge_in_session_reply(
    redact_sensitive_reply: bool,
    tts_outcome: Option<&SpeakOutcome>,
    streamed_reply: &Mutex<String>,
) -> String {
    if redact_sensitive_reply {
        return PRIVACY_REDACTED_REPLY.to_string();
    }
    match tts_outcome {
        Some(o) => join_heard_sentences(&o.spoken_sentences),
        None => streamed_reply
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone(),
    }
}

pub(crate) struct SingleTurnExecution {
    pub(crate) record: TurnRecord,
    pub(crate) barge_in_capture: Option<BargeInCapture>,
    pub(crate) reply_asks_question: bool,
    pub(crate) turn_tainted: bool,
    pub(crate) allow_followup: bool,
    pub(crate) force_followup: bool,
}

pub(crate) fn spoken_brain_error(err: &BrainError, provider_id: &str) -> String {
    let label = brain_provider_display_name(provider_id);
    match err {
        BrainError::MissingApiKey | BrainError::InvalidApiKeyFormat => {
            format!("{label} API key is not configured.")
        }
        BrainError::Timeout(_) => "Sorry, that request timed out.".to_string(),
        BrainError::ModelNotFound { .. } | BrainError::InvalidModelName { .. } => {
            format!("The configured {label} model is unavailable.")
        }
        BrainError::UnsupportedCapability(_) => {
            "That feature isn't supported by the active brain provider.".to_string()
        }
        BrainError::ApiError { status: 429, .. } => {
            format!("Sorry, {label} is rate limited right now.")
        }
        _ => "Sorry, I couldn't complete that request.".to_string(),
    }
}

struct TurnRunContext<'a> {
    timing: TurnTiming,
    cfg: &'a Config,
    turn_gen: u64,
    turn_start: Instant,
    ui_trigger: UiTriggerMode,
    transcript_raw: &'a str,
    speak: bool,
    duplex_enabled: bool,
    privacy_mode: bool,
    turn_cancel: &'a CancellationToken,
    prev_interrupted: bool,
}

struct TurnMutableState {
    record: TurnRecord,
    turn_cache_usage: TurnCacheUsage,
    barge_in_capture: Option<BargeInCapture>,
    reply_asks_question: bool,
    turn_tainted: bool,
    allow_followup: bool,
    force_followup: bool,
}

enum PathAOutcome {
    Handled,
    Proceed(Option<TurnGateVerdict>),
}

struct StreamingTtsSetup {
    speaking_guard: Option<SubmapGuard>,
    barge_in_handle: Option<ActiveBargeIn>,
    saw_sensitive_tool: Arc<AtomicBool>,
    streamed_reply: Arc<Mutex<String>>,
    sentence_tx: Option<mpsc::Sender<String>>,
    tts_handle: Option<JoinHandle<Result<SpeakOutcome, orca::tts::TtsError>>>,
}

pub(crate) struct TurnInput {
    pub(crate) trigger_mode: TriggerMode,
    pub(crate) ui_trigger: UiTriggerMode,
    pub(crate) wake_score: Option<f64>,
    pub(crate) transcript_raw: String,
    pub(crate) latency_asr_ms: Option<i64>,
    pub(crate) audio_duration_ms: Option<i64>,
    pub(crate) speak: bool,
    pub(crate) duplex_enabled: bool,
}

#[derive(Clone, Copy)]
struct SpokenReplyMeta<'a> {
    route: UiRoute,
    model_id: Option<&'a str>,
    tool_name: Option<&'a str>,
    redact_reply: bool,
}

struct BrainRaceCtx<'a> {
    turn_brain: &'a Arc<BrainOrchestrator>,
    configured_model: &'a str,
    desktop_ctx: &'a DesktopContext,
    prompt_extras: &'a TurnPromptContext,
    turn_tools: &'a [orca::types::ToolSpec],
    turn_policy: &'a Arc<LlmTurnPolicy>,
    sentence_tx: Option<mpsc::Sender<String>>,
    flash_cancel: &'a CancellationToken,
    race_gate: Option<&'a Arc<SpeculativeRaceGate>>,
    saw_sensitive_tool: &'a Arc<AtomicBool>,
}

struct BrainFinalizeCtx<'a> {
    turn_brain_provider: &'a Arc<dyn BrainProvider>,
    turn_brain: &'a Arc<BrainOrchestrator>,
    prepared: &'a orca::discourse::PreparedTurn,
    turn_policy: &'a LlmTurnPolicy,
    saw_sensitive_tool: &'a AtomicBool,
    streamed_reply: &'a Mutex<String>,
    direct_web_search_calls: &'a AtomicU32,
    overlay_before: Option<&'a str>,
    tts_outcome: Option<&'a SpeakOutcome>,
}

struct BrainRaceOutcome {
    gemini_res: Option<Result<TurnOutput, BrainError>>,
    winning_reflex: Option<(TurnGateVerdict, OsReflexAction)>,
    path_b_verdict: Option<TurnGateVerdict>,
    direct_web_search_calls: Arc<AtomicU32>,
}

async fn probe_volume_target() -> Option<String> {
    tokio::time::timeout(
        Duration::from_millis(250),
        orca::actions::current_output_sink(),
    )
    .await
    .ok()
    .flatten()
}

fn clarify_volume() -> RouterDecision {
    RouterDecision::DirectReply {
        rule_id: "volume_clarify".into(),
        reply: "Which volume should I change, and in which direction?".into(),
    }
}

impl DaemonState {
    pub(crate) async fn process_single_turn_locked(
        self: &Arc<Self>,
        input: TurnInput,
        turn_cancel: &CancellationToken,
        prev_interrupted: bool,
        timing: TurnTiming,
    ) -> SingleTurnExecution {
        let TurnInput {
            trigger_mode,
            ui_trigger,
            wake_score,
            transcript_raw,
            latency_asr_ms,
            audio_duration_ms,
            speak,
            duplex_enabled,
        } = input;
        let cfg = self.config_snapshot();
        let turn_start = Instant::now();
        let turn_gen = self.ui.publisher.begin_turn(ui_trigger, &transcript_raw);
        timing.mark(Stage::ContextStart);
        let desktop_ctx = read_desktop_context().await;

        timing.mark(Stage::RouteStart);
        let t0_start = Instant::now();
        // Any intervening turn consumes a previous invitation, including a
        // routine, a negation or an unrelated local command.
        let offered = self
            .brain
            .last_file_results
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .and_then(|recent| recent.offer.take());
        let ordinal = orca::router_t0::file_ordinal_reply(&transcript_raw);
        let volume = self
            .brain
            .last_volume
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let more = orca::router_t0::is_more_request(&transcript_raw);
        let browser =
            orca::router_t0::is_browser_window_class(desktop_ctx.active_window_class.as_deref());
        let withheld = orca::tool_policy::withholds_action(strip_wake_prefix(&transcript_raw));
        let timer_duration = self
            .brain
            .timer_prompt
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .filter(|prompt| prompt.recorded_at.elapsed() <= Duration::from_secs(20))
            .and_then(|prompt| {
                orca::router_t0::timer_duration_reply(&transcript_raw, prompt.number)
            });
        let matched_routine = if withheld || more || ordinal.is_some() || timer_duration.is_some() {
            None
        } else {
            self.match_local_routine(&transcript_raw)
        };
        let mut decision = if withheld {
            let reply = if transcript_raw
                .to_ascii_lowercase()
                .contains("close the tab")
            {
                "That command would close the active tab in a connected browser."
            } else {
                "Okay, I won’t do that."
            };
            RouterDecision::DirectReply {
                rule_id: "no_action".into(),
                reply: reply.into(),
            }
        } else if let Some(seconds) = timer_duration {
            RouterDecision::Action {
                rule_id: "timer_set".into(),
                tool_call: orca::types::ToolCall {
                    name: "timer_set".into(),
                    args: serde_json::json!({ "duration_secs": seconds }),
                },
                reply_override: None,
            }
        } else if more {
            if let Some(previous) = volume.as_ref().filter(|p| {
                !browser
                    && p.recorded_at.elapsed() <= Duration::from_secs(20)
                    && p.window_class == desktop_ctx.active_window_class
            }) {
                orca::router_t0::route(if previous.louder {
                    "volume up"
                } else {
                    "volume down"
                })
            } else {
                clarify_volume()
            }
        } else if let Some(text) = ordinal {
            let pick = self
                .pick_offered_file(&text, offered, cfg.ledger.privacy_mode)
                .await;
            gate_t0_file_decision(pick, cfg.files.enabled, self.storage.file_index.is_some())
        } else if matched_routine.is_some() {
            RouterDecision::EscalateToLlm
        } else {
            let mut route = route_with_context(&transcript_raw, &desktop_ctx);
            if matches!(route, RouterDecision::EscalateToLlm) && !turn_cancel.is_cancelled() {
                let session = self.brain.session.lock().unwrap_or_else(|e| e.into_inner());
                let mut cache = self
                    .brain
                    .last_file_results
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(selection) =
                    take_file_pick_at(&session, &mut cache, &transcript_raw, Instant::now())
                {
                    route = selection;
                }
            }
            gate_t0_file_decision(route, cfg.files.enabled, self.storage.file_index.is_some())
        };
        let mut volume_target = None;
        if let RouterDecision::Action { tool_call, .. } = &decision {
            if tool_call.name == "volume_adjust"
                && matches!(tool_call.args["delta"].as_str(), Some("raise" | "lower"))
            {
                if browser && !transcript_raw.to_ascii_lowercase().contains("volume") {
                    decision = clarify_volume();
                } else if !browser && !turn_cancel.is_cancelled() {
                    let louder = tool_call.args["delta"] == "raise";
                    let sink = probe_volume_target().await;
                    if more && sink.as_ref() != volume.as_ref().map(|p| &p.sink) {
                        decision = clarify_volume();
                    } else {
                        volume_target = sink.map(|s| (s, louder));
                    }
                }
            }
        }
        let t0_route_ms = t0_start.elapsed().as_millis() as i64;
        timing.mark(Stage::RouteEnd);

        let mut turn_state = TurnMutableState {
            record: TurnRecord {
                id: timing.id().to_string(),
                ts_utc: Utc::now().to_rfc3339(),
                session_id: self.session_id.clone(),
                trigger_mode,
                wake_score,
                transcript_raw: transcript_raw.clone(),
                audio_duration_ms,
                active_window_class: desktop_ctx.active_window_class.clone(),
                active_window_title: desktop_ctx.active_window_title.clone(),
                active_workspace: desktop_ctx.active_workspace,
                open_apps: desktop_ctx.open_apps.clone(),
                route: RouteKind::Error,
                matched_rule: None,
                model_id: None,
                thinking_level: None,
                prompt_tokens: None,
                completion_tokens: None,
                tool_calls: Vec::new(),
                reply_text: None,
                error_text: None,
                latency_asr_ms,
                latency_route_ms: Some(t0_route_ms),
                latency_exec_ms: None,
                latency_ttfa_ms: None,
                latency_total_ms: None,
                barge_in_interrupted: false,
                user_feedback: None,
                correction_note: None,
                thread_id: None,
                discourse_mode: None,
                decision_json: None,
                decision_ms: None,
            },
            turn_cache_usage: TurnCacheUsage::default(),
            barge_in_capture: None,
            reply_asks_question: false,
            turn_tainted: false,
            allow_followup: true,
            force_followup: false,
        };

        let ctx = TurnRunContext {
            timing,
            cfg: cfg.as_ref(),
            turn_gen,
            turn_start,
            ui_trigger,
            transcript_raw: &transcript_raw,
            speak,
            duplex_enabled,
            privacy_mode: cfg.ledger.privacy_mode,
            turn_cancel,
            prev_interrupted,
        };

        if turn_cancel.is_cancelled() || self.shutdown.is_cancelled() {
            turn_state.record.route = RouteKind::Cancelled;
            turn_state.allow_followup = false;
        } else if let Some(routine) = matched_routine {
            self.run_routine_turn(&ctx, &routine, &mut turn_state).await;
        } else {
            match decision {
                RouterDecision::EscalateToLlm => {
                    self.run_llm_turn(&ctx, &desktop_ctx, &mut turn_state).await;
                }
                other => {
                    self.run_t0_decision_turn(&ctx, other, &mut turn_state)
                        .await;
                }
            }
        }

        if let Some((sink, louder)) = volume_target {
            if turn_state.record.route == RouteKind::T0Fixed
                && turn_state
                    .record
                    .tool_calls
                    .iter()
                    .any(|r| r.name == "volume_adjust" && r.ok)
                && !turn_cancel.is_cancelled()
            {
                *self
                    .brain
                    .last_volume
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = Some(super::state::VolumeFollowup {
                    sink,
                    louder,
                    window_class: desktop_ctx.active_window_class,
                    recorded_at: Instant::now(),
                });
            }
        }

        self.persist_completed_turn(&ctx, latency_asr_ms, &mut turn_state)
            .await;

        timing.mark(Stage::Complete);
        SingleTurnExecution {
            record: turn_state.record,
            barge_in_capture: turn_state.barge_in_capture,
            reply_asks_question: turn_state.reply_asks_question,
            turn_tainted: turn_state.turn_tainted,
            allow_followup: turn_state.allow_followup,
            force_followup: turn_state.force_followup,
        }
    }

    fn current_file_card_nonce(&self) -> Option<String> {
        self.ui
            .registry
            .snapshot()
            .1
            .into_iter()
            .find(|card| card.surface_id.starts_with("file_results"))
            .map(|card| card.nonce)
    }

    async fn prepare_file_offer(&self, private: bool) -> Option<(String, FileOffer)> {
        let (thread, entries) = {
            let cache = self
                .brain
                .last_file_results
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let recent = cache.as_ref()?;
            (recent.thread_id.clone(), recent.entries.clone())
        };
        let nonce = if private {
            None
        } else {
            Some(self.current_file_card_nonce()?)
        };
        let index = self.storage.file_index.clone()?;
        let offer =
            tokio::task::spawn_blocking(move || FileOffer::capture(&entries, &index, nonce))
                .await
                .ok()??;
        Some((thread, offer))
    }

    async fn pick_offered_file(
        &self,
        text: &str,
        offer: Option<FileOffer>,
        private: bool,
    ) -> RouterDecision {
        let retry = || RouterDecision::DirectReply {
            rule_id: "file_pick_unavailable".into(),
            reply: "I need a current file list. What should I look for?".into(),
        };
        let (Some(offer), Some(index)) = (offer, self.storage.file_index.clone()) else {
            return retry();
        };
        let Some(recent) = self
            .brain
            .last_file_results
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        else {
            return retry();
        };
        let nonce = if private {
            None
        } else {
            self.current_file_card_nonce()
        };
        let embedder = self.active_embedder().cloned();
        let checked = tokio::task::spawn_blocking(move || {
            offer
                .still_current(&recent, &index, embedder.as_ref(), nonce)
                .then_some(recent)
        })
        .await;
        let Ok(Some(recent)) = checked else {
            return retry();
        };
        // Only this explicitly invited, revalidated reply may supply the verb.
        // The model's independent ordinal policy still requires an explicit verb.
        let session = self.brain.session.lock().unwrap_or_else(|e| e.into_inner());
        take_file_pick_at(
            &session,
            &mut Some(recent),
            &format!("open {text}"),
            Instant::now(),
        )
        .unwrap_or_else(retry)
    }

    fn match_local_routine(&self, transcript_raw: &str) -> Option<VoiceRoutine> {
        let norm_routine_phrase = normalize_routine_phrase(strip_wake_prefix(transcript_raw));
        if norm_routine_phrase.is_empty() {
            return None;
        }
        self.load_routines_cached()
            .match_trigger(&norm_routine_phrase)
            .cloned()
    }

    async fn speak_turn_reply_with_barge_in(
        self: &Arc<Self>,
        ctx: &TurnRunContext<'_>,
        spoken: &str,
        meta: SpokenReplyMeta<'_>,
        record: &mut TurnRecord,
    ) -> Option<BargeInCapture> {
        let SpokenReplyMeta {
            route,
            model_id,
            tool_name,
            redact_reply,
        } = meta;
        self.ui.publisher.set_speaking(
            ctx.turn_gen,
            SpeakingUpdate {
                reply: Some(spoken),
                route: Some(route),
                model_id,
                tool_name,
                ttfa_ms: None,
                redact_reply,
            },
        );
        self.install_first_audio_hook(
            ctx.turn_gen,
            ctx.turn_start,
            ctx.timing,
            if redact_reply {
                None
            } else {
                Some(spoken.to_string())
            },
        );
        let speaking_guard = self.voice.submap.enter().await;
        let (outcome, cap) = self
            .speak_with_barge_in(spoken, ctx.duplex_enabled, ctx.ui_trigger, ctx.turn_cancel)
            .await;
        if let Some(outcome) = outcome {
            record.latency_ttfa_ms = outcome.latency_ttfa_ms;
            record.barge_in_interrupted = outcome.interrupted;
        }
        let barge_in_capture = if cap.is_some() {
            record.barge_in_interrupted = true;
            cap
        } else {
            None
        };
        self.voice.audio.set_playback_start_hook(None);
        speaking_guard.release().await;
        barge_in_capture
    }

    async fn run_routine_turn(
        self: &Arc<Self>,
        ctx: &TurnRunContext<'_>,
        routine: &VoiceRoutine,
        state: &mut TurnMutableState,
    ) {
        state.record.route = RouteKind::T0Fixed;
        state.record.matched_rule = Some(format!("routine:{}", routine.name));
        state.record.discourse_mode = Some(DiscourseMode::EphemeralT0.as_str().to_string());
        let active_turns = self
            .brain
            .session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_thread_turns();
        self.ui
            .publisher
            .update_thread_state(active_turns, Some(DiscourseMode::EphemeralT0.as_str()));
        let routine_tool_label = format!("routine:{}", routine.name);
        self.ui.publisher.set_tool_running(
            ctx.turn_gen,
            &routine_tool_label,
            Some(UiRoute::T0Fixed),
            None,
        );
        let exec_started = Instant::now();
        match execute_routine_cancellable(routine, &self.brain.actions, ctx.turn_cancel).await {
            Ok((spoken, results)) => {
                state.record.latency_exec_ms = Some(exec_started.elapsed().as_millis() as i64);
                self.handle_speaker_cache_refresh_for_results(&results);
                let redact_reply =
                    ctx.privacy_mode && results.iter().any(is_privacy_sensitive_tool_result);
                if results.iter().any(|r| r.ok && tool_result_is_tainting(r)) {
                    state.turn_tainted = true;
                }
                if let Some(failed) = results.iter().find(|r| !r.ok) {
                    state.record.error_text = Some(if redact_reply {
                        PRIVACY_REDACTED_REPLY.to_string()
                    } else {
                        failed.summary.clone()
                    });
                }
                if !ctx.turn_cancel.is_cancelled() {
                    self.publish_cards_for_turn_tools(&results, &spoken).await;
                }
                state.record.tool_calls = if ctx.privacy_mode {
                    results.iter().map(redact_tool_result_for_ledger).collect()
                } else {
                    results
                };
                if ctx.turn_cancel.is_cancelled() {
                    state.record.route = RouteKind::Cancelled;
                    state.allow_followup = false;
                    return;
                }
                if redact_reply {
                    state.record.reply_text = Some(PRIVACY_REDACTED_REPLY.to_string());
                    self.notify_status(PRIVACY_REDACTED_REPLY);
                } else {
                    state.record.reply_text = Some(spoken.clone());
                    self.notify_status(&spoken);
                }
                if ctx.speak && !spoken.is_empty() {
                    state.barge_in_capture = self
                        .speak_turn_reply_with_barge_in(
                            ctx,
                            &spoken,
                            SpokenReplyMeta {
                                route: UiRoute::T0Fixed,
                                model_id: None,
                                tool_name: Some(&routine_tool_label),
                                redact_reply,
                            },
                            &mut state.record,
                        )
                        .await;
                }
            }
            Err(err) => {
                state.record.route = RouteKind::Error;
                state.record.error_text = Some(err.clone());
                state.record.reply_text = Some(err.clone());
                self.notify_status(&err);
            }
        }
    }

    async fn run_t0_decision_turn(
        self: &Arc<Self>,
        ctx: &TurnRunContext<'_>,
        decision: RouterDecision,
        state: &mut TurnMutableState,
    ) {
        match decision {
            RouterDecision::Cancel { rule_id } => {
                state.record.route = RouteKind::Cancelled;
                state.record.matched_rule = Some(rule_id);
                state.record.discourse_mode = Some(DiscourseMode::EphemeralT0.as_str().to_string());
                state.record.reply_text = Some("Cancelled.".to_string());
                state.record.barge_in_interrupted = ctx.prev_interrupted;
                state.allow_followup = false;
                if ctx.speak {
                    self.voice.audio.spawn_chime(ChimeKind::Cancel);
                }
                self.notify_status("Cancelled");
            }
            RouterDecision::ResetThread { rule_id } => {
                self.reset_conversation_thread().await;
                let reply = "Started a new conversation topic.".to_string();
                state.record.route = RouteKind::T0Fixed;
                state.record.matched_rule = Some(rule_id);
                state.record.discourse_mode = Some(DiscourseMode::NewTopic.as_str().to_string());
                state.record.latency_exec_ms = Some(0);
                state.record.reply_text = Some(reply.clone());
                self.notify_status(&reply);
                if ctx.speak && !reply.is_empty() {
                    state.barge_in_capture = self
                        .speak_turn_reply_with_barge_in(
                            ctx,
                            &reply,
                            SpokenReplyMeta {
                                route: UiRoute::T0Fixed,
                                model_id: None,
                                tool_name: None,
                                redact_reply: false,
                            },
                            &mut state.record,
                        )
                        .await;
                }
            }
            RouterDecision::SetConversationMode { rule_id, enabled } => {
                self.voice
                    .conversation_mode
                    .store(enabled, Ordering::SeqCst);
                let _ = self.refresh_duplex_status().await;
                let reply = if enabled {
                    "Conversation mode on."
                } else {
                    "Conversation mode off."
                }
                .to_string();
                state.record.route = RouteKind::T0Fixed;
                state.record.matched_rule = Some(rule_id);
                state.record.discourse_mode = Some(DiscourseMode::EphemeralT0.as_str().to_string());
                state.record.latency_exec_ms = Some(0);
                state.record.reply_text = Some(reply.clone());
                state.allow_followup = enabled;
                state.force_followup = enabled;
                self.notify_status(&reply);
                if ctx.speak && !reply.is_empty() {
                    state.barge_in_capture = self
                        .speak_turn_reply_with_barge_in(
                            ctx,
                            &reply,
                            SpokenReplyMeta {
                                route: UiRoute::T0Fixed,
                                model_id: None,
                                tool_name: None,
                                redact_reply: false,
                            },
                            &mut state.record,
                        )
                        .await;
                }
            }
            RouterDecision::SetRuntimeMode { rule_id, mode } => {
                let exec_started = Instant::now();
                let resp = self.switch_mode(mode, false).await;
                state.record.latency_exec_ms = Some(exec_started.elapsed().as_millis() as i64);
                state.record.matched_rule = Some(rule_id);
                state.record.discourse_mode = Some(DiscourseMode::EphemeralT0.as_str().to_string());
                let (reply, error_text) = match resp {
                    IpcResponse::ModeStatus { mode: active, .. } => {
                        state.record.route = RouteKind::T0Fixed;
                        let spoken = match active {
                            RuntimeMode::Local => "Switched to Local mode.",
                            RuntimeMode::Hybrid => "Switched to Hybrid mode.",
                            RuntimeMode::Cloud => "Switched to Cloud mode.",
                        };
                        (spoken.to_string(), None)
                    }
                    IpcResponse::Error { message } => {
                        state.record.route = RouteKind::Error;
                        (message.clone(), Some(message))
                    }
                    other => {
                        state.record.route = RouteKind::Error;
                        let msg = format!("Unexpected response switching runtime mode: {other:?}");
                        (msg.clone(), Some(msg))
                    }
                };
                state.record.error_text = error_text;
                state.record.reply_text = Some(reply.clone());
                self.notify_status(&reply);
                if ctx.speak && !reply.is_empty() {
                    state.barge_in_capture = self
                        .speak_turn_reply_with_barge_in(
                            ctx,
                            &reply,
                            SpokenReplyMeta {
                                route: UiRoute::T0Fixed,
                                model_id: None,
                                tool_name: None,
                                redact_reply: false,
                            },
                            &mut state.record,
                        )
                        .await;
                }
            }
            RouterDecision::DirectReply { rule_id, reply } => {
                // Store only the missing slot, never the transcript. Arm before
                // speaking so Escape or a mode change can invalidate the offer.
                if rule_id == "timer_clarify" {
                    let mut pending = self
                        .brain
                        .timer_prompt
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if !ctx.turn_cancel.is_cancelled() {
                        *pending = Some(super::state::TimerPrompt {
                            number: orca::router_t0::timer_prompt_number(ctx.transcript_raw),
                            recorded_at: Instant::now(),
                        });
                        state.reply_asks_question = true;
                    }
                }
                state.record.route = RouteKind::T0Fixed;
                state.record.matched_rule = Some(rule_id);
                state.record.discourse_mode = Some(DiscourseMode::EphemeralT0.as_str().to_string());
                state.record.latency_exec_ms = Some(0);
                state.record.reply_text = Some(reply.clone());
                let active_turns = self
                    .brain
                    .session
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .active_thread_turns();
                self.ui
                    .publisher
                    .update_thread_state(active_turns, Some(DiscourseMode::EphemeralT0.as_str()));
                self.notify_status(&reply);
                if ctx.speak && !reply.is_empty() {
                    state.barge_in_capture = self
                        .speak_turn_reply_with_barge_in(
                            ctx,
                            &reply,
                            SpokenReplyMeta {
                                route: UiRoute::T0Fixed,
                                model_id: None,
                                tool_name: None,
                                redact_reply: false,
                            },
                            &mut state.record,
                        )
                        .await;
                }
            }
            RouterDecision::Action {
                rule_id,
                tool_call,
                reply_override,
            } => {
                state.record.route = RouteKind::T0Fixed;
                state.record.matched_rule = Some(rule_id);
                state.record.discourse_mode = Some(DiscourseMode::EphemeralT0.as_str().to_string());
                let active_turns = self
                    .brain
                    .session
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .active_thread_turns();
                self.ui
                    .publisher
                    .update_thread_state(active_turns, Some(DiscourseMode::EphemeralT0.as_str()));
                self.ui.publisher.set_tool_running(
                    ctx.turn_gen,
                    &tool_call.name,
                    Some(UiRoute::T0Fixed),
                    None,
                );
                ctx.timing.mark(Stage::ToolStart);
                let result = self
                    .brain
                    .actions
                    .execute_with_policy_cancellable(
                        &tool_call,
                        ToolOrigin::T0Exact,
                        None,
                        ctx.turn_cancel,
                    )
                    .await;
                ctx.timing.mark(Stage::ToolEnd);
                self.handle_speaker_cache_refresh_for_results(std::slice::from_ref(&result));
                state.record.latency_exec_ms = Some(result.exec_ms);
                if ctx.turn_cancel.is_cancelled() {
                    state.record.route = RouteKind::Cancelled;
                    state.allow_followup = false;
                    state.record.tool_calls.push(if ctx.privacy_mode {
                        redact_tool_result_for_ledger(&result)
                    } else {
                        result
                    });
                    return;
                }

                let spoken = if result.ok {
                    reply_override.unwrap_or_else(|| result.summary.clone())
                } else {
                    result.summary.clone()
                };
                let redact_reply = ctx.privacy_mode && is_privacy_sensitive_tool_result(&result);
                if !result.ok {
                    state.record.error_text = Some(if redact_reply {
                        PRIVACY_REDACTED_REPLY.to_string()
                    } else {
                        result.summary.clone()
                    });
                }
                if result.ok && tool_result_is_tainting(&result) {
                    state.turn_tainted = true;
                }
                if tool_call.name == "file_find" {
                    let recorded_turns = {
                        let mut session_guard =
                            self.brain.session.lock().unwrap_or_else(|e| e.into_inner());
                        let mut cache_guard = self
                            .brain
                            .last_file_results
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        record_t0_file_find_context_at(
                            &mut session_guard,
                            &mut cache_guard,
                            ctx.transcript_raw,
                            &tool_call,
                            &result,
                            Instant::now(),
                        )
                    };
                    if let Some(turns) = recorded_turns {
                        state.reply_asks_question = spoken.ends_with('?');
                        self.current_brain_orchestrator().clear_history().await;
                        self.ui
                            .publisher
                            .update_thread_state(turns, Some(DiscourseMode::EphemeralT0.as_str()));
                        self.schedule_thread_expiry();
                    }
                }
                let offer = if tool_call.name == "file_find"
                    && result.ok
                    && spoken.ends_with("Which one should I open?")
                {
                    self.prepare_file_offer(ctx.privacy_mode).await
                } else {
                    None
                };
                self.publish_cards_for_turn_tools(std::slice::from_ref(&result), &spoken)
                    .await;
                let ledger_res = if ctx.privacy_mode {
                    redact_tool_result_for_ledger(&result)
                } else {
                    result
                };
                state.record.tool_calls.push(ledger_res);
                if redact_reply {
                    state.record.reply_text = Some(PRIVACY_REDACTED_REPLY.to_string());
                    self.notify_status(PRIVACY_REDACTED_REPLY);
                } else {
                    state.record.reply_text = Some(spoken.clone());
                    self.notify_status(&spoken);
                }

                if ctx.speak && !spoken.is_empty() {
                    state.barge_in_capture = self
                        .speak_turn_reply_with_barge_in(
                            ctx,
                            &spoken,
                            SpokenReplyMeta {
                                route: UiRoute::T0Fixed,
                                model_id: None,
                                tool_name: Some(&tool_call.name),
                                redact_reply,
                            },
                            &mut state.record,
                        )
                        .await;
                }
                if let Some((thread, offer)) = offer {
                    let delivered = (!redact_reply && ctx.ui_trigger == UiTriggerMode::Cli)
                        || (state.record.latency_ttfa_ms.is_some()
                            && !state.record.barge_in_interrupted);
                    if delivered && !ctx.turn_cancel.is_cancelled() {
                        let mut cache = self
                            .brain
                            .last_file_results
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if let Some(recent) = cache.as_mut().filter(|c| c.thread_id == thread) {
                            recent.offer = Some(offer);
                        }
                    }
                }
            }
            RouterDecision::EscalateToLlm => {}
        }
    }

    async fn run_llm_turn(
        self: &Arc<Self>,
        ctx: &TurnRunContext<'_>,
        desktop_ctx: &DesktopContext,
        state: &mut TurnMutableState,
    ) {
        let BrainRuntime {
            provider: turn_brain_provider,
            orchestrator: turn_brain,
        } = self.current_brain_runtime();
        if !turn_brain.is_configured() {
            self.handle_unconfigured_brain_turn(ctx, &turn_brain_provider, state)
                .await;
            return;
        }

        let configured_model = turn_brain.model_id().to_string();
        let recent_hints = self.recent_prior_job_hints_async().await;
        let active_thread_snapshot = self
            .brain
            .session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_thread()
            .cloned();
        let has_active_thread = active_thread_snapshot.is_some();
        // Hard zero-cloud enforcement: never invoke cloud Decisions API in Local mode.
        let decisions_available =
            ctx.cfg.runtime.mode != RuntimeMode::Local && self.brain.turn_gate.is_available();
        let recent_file_snapshot = self
            .brain
            .last_file_results
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let now_turn = Instant::now();
        let is_active_file_followup = match (&active_thread_snapshot, &recent_file_snapshot) {
            (Some(ref thread), Some(ref recent)) => {
                thread.thread_id == recent.thread_id
                    && now_turn
                        .saturating_duration_since(recent.recorded_at)
                        .as_secs()
                        <= ctx.cfg.gemini.thread_idle_secs
                    && transcript_looks_like_file_results_followup(ctx.transcript_raw)
            }
            _ => false,
        };

        // Path A — Active thread exists: single Decisions API call (include_discourse = true)
        // before Flash-Lite so safe reflexes bypass Flash-Lite without polluting the thread
        // and discourse boundaries can be refined cleanly. Skip Path A on deterministic
        // recent-file-results follow-ups (e.g. "play the first one") so OS reflexes like
        // `media_play_pause` or a false `NewTopic` never hijack ordinal file selection.
        let path_a_verdict = if has_active_thread && decisions_available && !is_active_file_followup
        {
            match self
                .evaluate_path_a_turn_gate(
                    ctx,
                    active_thread_snapshot.as_ref(),
                    &recent_hints,
                    state,
                )
                .await
            {
                PathAOutcome::Handled => return,
                PathAOutcome::Proceed(verdict) => verdict,
            }
        } else {
            None
        };

        let discourse_override = if is_active_file_followup {
            Some(DiscourseMode::ContinueThread)
        } else {
            path_a_verdict
                .as_ref()
                .and_then(|v| v.refined_discourse(&ctx.cfg.decisions))
        };
        let prepared = self
            .brain
            .session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prepare_llm_turn_with_override(ctx.transcript_raw, &recent_hints, discourse_override);
        if prepared.clear_history {
            turn_brain.clear_history().await;
            *self
                .brain
                .last_file_results
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = None;
        }
        state.record.thread_id = Some(prepared.thread_id.clone());
        state.record.discourse_mode = Some(prepared.mode.as_str().to_string());

        // Child token cancelled on voice barge-in WITHOUT cancelling `turn_cancel`
        // so the barge-in monitor can finish capturing the interrupting sentence!
        let tts_turn_cancel = ctx.turn_cancel.child_token();

        // Path B — No active thread: run Decisions API (include_discourse = false)
        // speculatively in parallel with Flash-Lite behind an atomic pre-side-effect
        // race gate (zero added latency on non-reflexes, zero double-exec/double-speak).
        let use_parallel_race = !has_active_thread && decisions_available;
        let race_gate = if use_parallel_race {
            Some(Arc::new(SpeculativeRaceGate::new(&tts_turn_cancel)))
        } else {
            None
        };
        let flash_cancel = race_gate
            .as_ref()
            .map(|g| g.flash_cancel())
            .unwrap_or_else(|| tts_turn_cancel.clone());

        let tts_setup = self
            .setup_streaming_tts_pipeline(
                ctx,
                &configured_model,
                &tts_turn_cancel,
                &flash_cancel,
                race_gate.clone(),
            )
            .await;

        let active_browser_origin = if let Some(ref browser) = self.delegation.browser {
            browser
                .active_tab_origin_fast(Duration::from_millis(120), &flash_cancel)
                .await
        } else {
            None
        };

        let user_memory = if ctx.privacy_mode {
            None
        } else {
            let mem_ledger = self.storage.ledger.clone();
            let mem_query = ctx.transcript_raw.to_string();
            let include_graph = ctx.cfg.jobs.enabled;
            let embedder = self.active_embedder().cloned();
            tokio::task::spawn_blocking(move || {
                build_hybrid_user_memory_prompt(
                    &mem_ledger,
                    &mem_query,
                    false,
                    include_graph,
                    embedder.as_ref(),
                )
            })
            .await
            .ok()
            .flatten()
        };

        let mut prior_context_hint = prepared.prior_context_hint.clone();
        let overlay_before = self.ui.registry.snapshot().0.map(|s| s.surface_id);

        let prior_turn_refused_pinned_tab = should_carry_prior_pinned_tab_refusal(
            prepared.clear_history,
            prepared.mode,
            turn_brain.last_turn_refused_pinned_tab(),
        );
        let turn_policy = Arc::new(
            LlmTurnPolicy::new(
                ctx.transcript_raw.to_string(),
                ctx.cfg.gemini.allowed_url_hosts.clone(),
            )
            .with_user_thread_transcripts(prepared.prior_user_transcripts.clone())
            .with_approved_url_hosts(prepared.approved_url_hosts.clone())
            .with_interactive_policy_approval(self.brain.actions.has_url_approval_requester())
            .with_active_browser_origin(active_browser_origin.clone())
            .with_prior_turn_refused_pinned_tab(prior_turn_refused_pinned_tab)
            .with_edit_veto_threshold(ctx.cfg.decisions.edit_veto_threshold),
        );
        if let Some(ref v) = path_a_verdict {
            turn_policy.set_decision_requests_file_edits(v.requests_file_edits);
        }
        if apply_recent_file_search_context_for_llm_turn(
            recent_file_snapshot.as_ref(),
            RecentFileFollowupInput {
                prepared_thread_id: &prepared.thread_id,
                prepared_mode: prepared.mode,
                transcript_raw: ctx.transcript_raw,
                thread_idle_secs: ctx.cfg.gemini.thread_idle_secs,
                now: now_turn,
            },
            &mut prior_context_hint,
            &turn_policy,
        ) {
            tts_setup.saw_sensitive_tool.store(true, Ordering::Relaxed);
        }
        let prompt_extras = TurnPromptContext {
            workdirs_hint: if ctx.cfg.jobs.enabled {
                format_workdirs_context_hint(&ctx.cfg.jobs)
            } else {
                None
            },
            prior_context_hint,
            user_thread_transcripts: prepared.prior_user_transcripts.clone(),
            active_browser_origin,
            user_memory,
        };
        let turn_tools = filter_tools_for_runtime_mode(
            filter_tools_for_privacy_mode(self.brain.tools.clone(), ctx.privacy_mode),
            ctx.cfg.runtime.mode,
        );

        // Cloud mode live-audio hook: when `ctx.cfg.runtime.mode == RuntimeMode::Cloud`, turns
        // continue cleanly through the active BrainOrchestrator until native `gemini-4-live`
        // WebSocket transport plugs in here.
        let race_outcome = self
            .execute_brain_or_parallel_race(
                ctx,
                BrainRaceCtx {
                    turn_brain: &turn_brain,
                    configured_model: &configured_model,
                    desktop_ctx,
                    prompt_extras: &prompt_extras,
                    turn_tools: &turn_tools,
                    turn_policy: &turn_policy,
                    sentence_tx: tts_setup.sentence_tx,
                    flash_cancel: &flash_cancel,
                    race_gate: race_gate.as_ref(),
                    saw_sensitive_tool: &tts_setup.saw_sensitive_tool,
                },
            )
            .await;

        if let Some((verdict, action)) = race_outcome.winning_reflex {
            // Wait for cancelled Flash-Lite TTS stream task & barge-in monitor to exit
            // (0 audio played) and release the Flash-Lite submap guard before running reflex.
            if let Some(handle) = tts_setup.tts_handle {
                let _ = handle.await;
            }
            if let Some(stale) =
                Self::finish_barge_in(tts_setup.barge_in_handle, &self.ui.publisher).await
            {
                let _ = std::fs::remove_file(&stale.wav_path);
            }
            self.voice.audio.set_playback_start_hook(None);
            if let Some(guard) = tts_setup.speaking_guard {
                guard.release().await;
            }
            // Active thread was empty before Path B; clear any partial Flash history.
            turn_brain.clear_history().await;
            state.record.thread_id = None;
            state.barge_in_capture = self
                .execute_decision_reflex(ctx, verdict, action, &mut state.record)
                .await;
            return;
        }

        if let Some(verdict) = race_outcome.path_b_verdict {
            state.record.decision_ms = Some(verdict.ms);
            state.record.decision_json = Some(verdict.to_ledger_json(false));
        }

        let tts_outcome = match tts_setup.tts_handle {
            Some(handle) => match handle.await {
                Ok(Ok(outcome)) => Some(outcome),
                Ok(Err(err)) => {
                    warn!(error = %err, "TTS streaming failed");
                    None
                }
                Err(err) => {
                    warn!(error = %err, "TTS task join failed");
                    None
                }
            },
            None => None,
        };
        let stream_barge =
            Self::finish_barge_in(tts_setup.barge_in_handle, &self.ui.publisher).await;
        self.voice.audio.set_playback_start_hook(None);

        if let Some(ref outcome) = tts_outcome {
            state.record.latency_ttfa_ms = outcome.latency_ttfa_ms;
            if outcome.interrupted {
                state.record.barge_in_interrupted = true;
            }
        }
        if stream_barge.is_some() {
            state.record.barge_in_interrupted = true;
            state.barge_in_capture = stream_barge;
        }

        let finalize_ctx = BrainFinalizeCtx {
            turn_brain_provider: &turn_brain_provider,
            turn_brain: &turn_brain,
            prepared: &prepared,
            turn_policy: &turn_policy,
            saw_sensitive_tool: &tts_setup.saw_sensitive_tool,
            streamed_reply: &tts_setup.streamed_reply,
            direct_web_search_calls: &race_outcome.direct_web_search_calls,
            overlay_before: overlay_before.as_deref(),
            tts_outcome: tts_outcome.as_ref(),
        };

        match race_outcome
            .gemini_res
            .unwrap_or(Err(BrainError::Cancelled))
        {
            Ok(out) => {
                self.finalize_brain_turn_ok(ctx, &finalize_ctx, out, state)
                    .await;
            }
            Err(BrainError::Cancelled) => {
                self.finalize_brain_turn_cancelled(ctx, &finalize_ctx, state)
                    .await;
            }
            Err(err) => {
                self.finalize_brain_turn_error(ctx, &finalize_ctx, err, state)
                    .await;
            }
        }

        if let Some(guard) = tts_setup.speaking_guard {
            guard.release().await;
        }
    }

    async fn handle_unconfigured_brain_turn(
        self: &Arc<Self>,
        ctx: &TurnRunContext<'_>,
        turn_brain_provider: &Arc<dyn BrainProvider>,
        state: &mut TurnMutableState,
    ) {
        let provider_label = brain_provider_display_name(turn_brain_provider.provider_id());
        let env_hint = ctx.cfg.effective_brain_api_key_env();
        let short_spoken = format!("I need an API key for {provider_label} to answer that. Timers and other local commands still work.");
        let msg = if turn_brain_provider.provider_id() == "gemini" {
            let env_name = env_hint.as_deref().unwrap_or("GEMINI_API_KEY");
            format!(
                "{short_spoken} Export {env_name} or set [brain].api_key / [gemini].api_key in ~/.config/orca/config.toml."
            )
        } else if let Some(env_name) = env_hint {
            format!(
                "{short_spoken} Export {env_name} or set [brain].api_key in ~/.config/orca/config.toml."
            )
        } else {
            format!(
                "{short_spoken} Set [brain].api_key or [brain].api_key_env in ~/.config/orca/config.toml."
            )
        };
        state.record.route = RouteKind::Error;
        state.record.error_text = Some(msg.clone());
        state.record.reply_text = Some(msg);
        state.allow_followup = false;
        self.notify_status(&format!("{provider_label} API key not configured"));
        if ctx.speak {
            self.ui.publisher.set_speaking(
                ctx.turn_gen,
                SpeakingUpdate {
                    reply: Some(&short_spoken),
                    ..Default::default()
                },
            );
            self.install_first_audio_hook(
                ctx.turn_gen,
                ctx.turn_start,
                ctx.timing,
                Some(short_spoken.clone()),
            );
            let speaking_guard = self.voice.submap.enter().await;
            if let Some(outcome) = self
                .speak_single(&short_spoken, ctx.turn_cancel.clone())
                .await
            {
                state.record.latency_ttfa_ms = outcome.latency_ttfa_ms;
                state.record.barge_in_interrupted = outcome.interrupted;
            }
            self.voice.audio.set_playback_start_hook(None);
            speaking_guard.release().await;
        }
    }

    async fn evaluate_path_a_turn_gate(
        self: &Arc<Self>,
        ctx: &TurnRunContext<'_>,
        active_thread_snapshot: Option<&ThreadState>,
        recent_hints: &[PriorJobHint],
        state: &mut TurnMutableState,
    ) -> PathAOutcome {
        self.ui.publisher.set_thinking(
            ctx.turn_gen,
            Some(UiRoute::Brain),
            Some(self.brain.turn_gate.model_id()),
        );
        let active_job_labels: Vec<String> = recent_hints
            .iter()
            .map(|h| format!("{} ({})", h.title, h.status.as_str()))
            .collect();
        let gate_input = TurnGateInput {
            utterance: ctx.transcript_raw.to_string(),
            include_discourse: true,
            prior_topic: active_thread_snapshot.and_then(|t| t.last_topic.clone()),
            prior_assistant_question: active_thread_snapshot
                .and_then(|t| t.last_assistant_question.clone()),
            active_jobs: active_job_labels,
        };
        match self
            .brain
            .turn_gate
            .evaluate_turn_cancellable(&gate_input, ctx.turn_cancel)
            .await
        {
            Ok(verdict) => {
                self.record_api_usage_async(
                    API_USAGE_KIND_GEMINI_DECISION,
                    &verdict.model,
                    verdict
                        .usage
                        .as_ref()
                        .map(|u| u.total_input_tokens as i64)
                        .unwrap_or(0),
                    verdict
                        .usage
                        .as_ref()
                        .map(|u| u.total_output_tokens as i64)
                        .unwrap_or(0),
                    Some(verdict.ms),
                )
                .await;
                if let Some(action) = verdict
                    .matched_safe_reflex_for_utterance(ctx.transcript_raw, &ctx.cfg.decisions)
                {
                    state.barge_in_capture = self
                        .execute_decision_reflex(ctx, verdict, action, &mut state.record)
                        .await;
                    PathAOutcome::Handled
                } else {
                    state.record.decision_ms = Some(verdict.ms);
                    state.record.decision_json = Some(verdict.to_ledger_json(false));
                    PathAOutcome::Proceed(Some(verdict))
                }
            }
            Err(DecisionError::Cancelled) => {
                state.record.route = RouteKind::Cancelled;
                state.record.barge_in_interrupted = true;
                state.allow_followup = false;
                PathAOutcome::Handled
            }
            Err(err) => {
                warn!(
                    error = %err,
                    "Decisions API failed open on active-thread turn"
                );
                PathAOutcome::Proceed(None)
            }
        }
    }

    async fn setup_streaming_tts_pipeline(
        self: &Arc<Self>,
        ctx: &TurnRunContext<'_>,
        configured_model: &str,
        tts_turn_cancel: &CancellationToken,
        flash_cancel: &CancellationToken,
        race_gate: Option<Arc<SpeculativeRaceGate>>,
    ) -> StreamingTtsSetup {
        self.ui
            .publisher
            .set_thinking(ctx.turn_gen, Some(UiRoute::Brain), Some(configured_model));
        self.notify_status("Thinking...");
        let speaking_guard = if ctx.speak {
            Some(self.voice.submap.enter().await)
        } else {
            None
        };
        let barge_in_handle = if ctx.speak {
            self.maybe_arm_barge_in(
                ctx.duplex_enabled,
                ctx.ui_trigger,
                tts_turn_cancel.clone(),
                ctx.turn_cancel.clone(),
            )
        } else {
            None
        };
        let saw_sensitive_tool = Arc::new(AtomicBool::new(false));
        let streamed_reply = Arc::new(Mutex::new(String::new()));

        let (sentence_tx, tts_handle) = if ctx.speak {
            let (gemini_tx, mut tee_rx) = mpsc::channel::<String>(32);
            let (tts_tx, tts_rx) = mpsc::channel::<String>(32);

            let ui_tee = Arc::clone(&self.ui.publisher);
            let model_tee = configured_model.to_string();
            let reply_buf_tee = Arc::clone(&streamed_reply);
            let sensitive_tee = Arc::clone(&saw_sensitive_tool);
            let gate_tee = race_gate;
            let turn_gen = ctx.turn_gen;
            let privacy_mode = ctx.privacy_mode;
            tokio::spawn(async move {
                while let Some(sentence) = tee_rx.recv().await {
                    if let Some(ref gate) = gate_tee {
                        if !gate.try_claim_flash() {
                            break;
                        }
                    }
                    let preview = {
                        let mut buf = reply_buf_tee.lock().unwrap_or_else(|e| e.into_inner());
                        if !buf.is_empty() {
                            buf.push(' ');
                        }
                        buf.push_str(sentence.trim());
                        buf.clone()
                    };
                    let redact = privacy_mode && sensitive_tee.load(Ordering::Relaxed);
                    ui_tee.set_speaking(
                        turn_gen,
                        SpeakingUpdate {
                            reply: Some(&preview),
                            route: Some(UiRoute::Brain),
                            model_id: Some(&model_tee),
                            redact_reply: redact,
                            ..Default::default()
                        },
                    );
                    if tts_tx.send(sentence).await.is_err() {
                        break;
                    }
                }
            });

            let ui_hook = Arc::clone(&self.ui.publisher);
            let reply_buf_hook = Arc::clone(&streamed_reply);
            let sensitive_hook = Arc::clone(&saw_sensitive_tool);
            let turn_start = ctx.turn_start;
            self.voice.audio.set_timed_playback_hook(
                ctx.timing,
                Arc::new(move || {
                    let ttfa_ms = turn_start.elapsed().as_millis() as i64;
                    let redact = privacy_mode && sensitive_hook.load(Ordering::Relaxed);
                    let preview = if redact {
                        None
                    } else {
                        let guard = reply_buf_hook.lock().unwrap_or_else(|e| e.into_inner());
                        if guard.is_empty() {
                            None
                        } else {
                            Some(guard.clone())
                        }
                    };
                    ui_hook.record_first_audio(turn_gen, ttfa_ms, preview.as_deref());
                }),
            );

            let engine = Arc::clone(&self.voice.tts);
            let audio = Arc::clone(&self.voice.audio);
            let cancel = flash_cancel.clone();
            let handle =
                tokio::spawn(async move { speak_stream(engine, audio, tts_rx, cancel).await });
            (Some(gemini_tx), Some(handle))
        } else {
            (None, None)
        };

        StreamingTtsSetup {
            speaking_guard,
            barge_in_handle,
            saw_sensitive_tool,
            streamed_reply,
            sentence_tx,
            tts_handle,
        }
    }

    async fn execute_brain_or_parallel_race(
        self: &Arc<Self>,
        ctx: &TurnRunContext<'_>,
        race: BrainRaceCtx<'_>,
    ) -> BrainRaceOutcome {
        let BrainRaceCtx {
            turn_brain,
            configured_model,
            desktop_ctx,
            prompt_extras,
            turn_tools,
            turn_policy,
            sentence_tx,
            flash_cancel,
            race_gate,
            saw_sensitive_tool,
        } = race;
        let executor = self.brain.actions.clone();
        let policy_for_exec = Arc::clone(turn_policy);
        let ui_tool = Arc::clone(&self.ui.publisher);
        let model_tool = configured_model.to_string();
        let sensitive_tool = Arc::clone(saw_sensitive_tool);
        let direct_web_search_calls = Arc::new(AtomicU32::new(0));
        let direct_web_search_tool = Arc::clone(&direct_web_search_calls);
        let gate_tool = race_gate.cloned();
        let state_for_audio_refresh = Arc::clone(self);
        let cancel_for_tools = flash_cancel.clone();
        let turn_gen = ctx.turn_gen;

        let timing = ctx.timing;
        let flash_fut = turn_brain.run_turn_with_policy(
            TurnExecutionInput {
                user_text: ctx.transcript_raw,
                desktop_context: desktop_ctx,
                prompt_extras,
                tools: turn_tools,
            },
            turn_policy,
            sentence_tx,
            flash_cancel.clone(),
            move |call| {
                let exec = executor.clone();
                let policy = Arc::clone(&policy_for_exec);
                let ui = Arc::clone(&ui_tool);
                let model = model_tool.clone();
                let sensitive = Arc::clone(&sensitive_tool);
                let direct_ws = Arc::clone(&direct_web_search_tool);
                let gate = gate_tool.clone();
                let audio_refresh_state = Arc::clone(&state_for_audio_refresh);
                let tool_cancel = cancel_for_tools.clone();
                async move {
                    if let Some(ref g) = gate {
                        if !g.try_claim_flash() {
                            return ToolResult {
                                name: call.name.clone(),
                                args: call.args.clone(),
                                risk: tool_risk(&call.name).unwrap_or(RiskClass::Safe),
                                ok: false,
                                exec_ms: 0,
                                summary: "Cancelled: superseded by instant desktop reflex."
                                    .to_string(),
                                data: None,
                            };
                        }
                    }
                    if is_privacy_sensitive_tool_name(&call.name) {
                        sensitive.store(true, Ordering::Relaxed);
                    }
                    ui.set_tool_running(turn_gen, &call.name, Some(UiRoute::Brain), Some(&model));
                    timing.mark(Stage::ToolStart);
                    let res = exec
                        .execute_with_policy_cancellable(
                            &call,
                            ToolOrigin::Llm,
                            Some(&policy),
                            &tool_cancel,
                        )
                        .await;
                    timing.mark(Stage::ToolEnd);
                    if is_privacy_sensitive_tool_result(&res) {
                        sensitive.store(true, Ordering::Relaxed);
                    }
                    if res.ok && call.name == "web_search" {
                        let ws_requests = res
                            .data
                            .as_ref()
                            .and_then(|d| d.get("web_search_requests"))
                            .and_then(|v| v.as_u64())
                            .map(|n| n.clamp(1, 20) as u32)
                            .unwrap_or(1);
                        direct_ws.fetch_add(ws_requests, Ordering::Relaxed);
                        let m = res
                            .data
                            .as_ref()
                            .and_then(|d| d.get("model"))
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or(&model);
                        audio_refresh_state
                            .record_api_usage_async(
                                API_USAGE_KIND_WEB_SEARCH,
                                m,
                                0,
                                0,
                                Some(res.exec_ms),
                            )
                            .await;
                    } else if res.ok && call.name == "screen_inspect" {
                        let m = res
                            .data
                            .as_ref()
                            .and_then(|d| d.get("model"))
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or(&model);
                        audio_refresh_state
                            .record_api_usage_async(
                                API_USAGE_KIND_SCREEN_INSPECT,
                                m,
                                0,
                                0,
                                Some(res.exec_ms),
                            )
                            .await;
                    }
                    audio_refresh_state
                        .handle_speaker_cache_refresh_for_results(std::slice::from_ref(&res));
                    ui.set_thinking(turn_gen, Some(UiRoute::Brain), Some(&model));
                    res
                }
            },
        );

        let mut winning_reflex: Option<(TurnGateVerdict, OsReflexAction)> = None;
        let mut path_b_verdict: Option<TurnGateVerdict> = None;

        let gemini_res = if let Some(gate) = race_gate {
            let decision_cancel = gate.decision_cancel();
            let gate_input = TurnGateInput {
                utterance: ctx.transcript_raw.to_string(),
                include_discourse: false,
                prior_topic: None,
                prior_assistant_question: None,
                active_jobs: Vec::new(),
            };
            let mut decision_fut = Box::pin(
                self.brain
                    .turn_gate
                    .evaluate_turn_cancellable(&gate_input, &decision_cancel),
            );
            let mut decision_done = false;
            let mut flash_fut = Box::pin(flash_fut);
            let mut flash_out = None;

            loop {
                tokio::select! {
                    biased;
                    res = &mut decision_fut, if !decision_done => {
                        decision_done = true;
                        match res {
                            Ok(verdict) => {
                                self.record_api_usage_async(
                                    API_USAGE_KIND_GEMINI_DECISION,
                                    &verdict.model,
                                    verdict
                                        .usage
                                        .as_ref()
                                        .map(|u| u.total_input_tokens as i64)
                                        .unwrap_or(0),
                                    verdict
                                        .usage
                                        .as_ref()
                                        .map(|u| u.total_output_tokens as i64)
                                        .unwrap_or(0),
                                    Some(verdict.ms),
                                )
                                .await;
                                turn_policy.set_decision_requests_file_edits(
                                    verdict.requests_file_edits,
                                );
                                if let Some(action) = verdict.matched_safe_reflex_for_utterance(
                                    ctx.transcript_raw,
                                    &ctx.cfg.decisions,
                                ) {
                                    if gate.try_claim_reflex() {
                                        winning_reflex = Some((verdict, action));
                                        break;
                                    }
                                }
                                gate.release_to_flash();
                                path_b_verdict = Some(verdict);
                            }
                            Err(err) => {
                                warn!(
                                    error = %err,
                                    "Decisions API failed open during parallel race"
                                );
                                gate.release_to_flash();
                            }
                        }
                    }
                    res = &mut flash_fut => {
                        if gate.try_claim_flash() {
                            decision_cancel.cancel();
                            flash_out = Some(res);
                        }
                        break;
                    }
                }
            }
            drop(flash_fut);
            flash_out
        } else {
            Some(flash_fut.await)
        };

        BrainRaceOutcome {
            gemini_res,
            winning_reflex,
            path_b_verdict,
            direct_web_search_calls,
        }
    }

    async fn finalize_brain_turn_ok(
        self: &Arc<Self>,
        ctx: &TurnRunContext<'_>,
        fin: &BrainFinalizeCtx<'_>,
        mut out: TurnOutput,
        state: &mut TurnMutableState,
    ) {
        let BrainFinalizeCtx {
            turn_brain,
            prepared,
            turn_policy,
            saw_sensitive_tool,
            streamed_reply,
            direct_web_search_calls,
            overlay_before,
            tts_outcome,
            ..
        } = *fin;
        let gemini_recorded_history = !out.cancelled && !out.reply_text.is_empty();
        let mut overrode_by_safety_guard = false;
        let overlay_after = self.ui.registry.snapshot().0.map(|s| s.surface_id);
        let overlay_minted_this_turn =
            overlay_after.is_some() && overlay_after.as_deref() != overlay_before;
        if !out.cancelled {
            if let Some(safe_reply) = guard_unminted_approval_reply(
                &out.reply_text,
                &out.tool_results,
                overlay_minted_this_turn,
            ) {
                warn!("Post-turn authoritative overlay guard overrode unminted approval claim");
                out.reply_text = safe_reply.clone();
                overrode_by_safety_guard = true;
                turn_brain.replace_last_assistant_reply(&safe_reply).await;
            }
            if let Some(safe_reply) =
                guard_failed_browser_act_reply(&out.reply_text, &out.tool_results)
            {
                warn!("Post-turn browser no-hallucination guard overrode fabricated success claim");
                out.reply_text = safe_reply.clone();
                overrode_by_safety_guard = true;
                turn_brain.replace_last_assistant_reply(&safe_reply).await;
            }
            if let Some(safe_reply) =
                guard_failed_file_open_reply(&out.reply_text, &out.tool_results)
            {
                warn!(
                    "Post-turn file_open no-hallucination guard overrode fabricated success claim"
                );
                out.reply_text = safe_reply.clone();
                overrode_by_safety_guard = true;
                turn_brain.replace_last_assistant_reply(&safe_reply).await;
            }
        }

        state.record.route = if out.cancelled {
            RouteKind::Cancelled
        } else if fin.turn_brain_provider.capabilities().is_local {
            RouteKind::LocalBrain
        } else {
            RouteKind::Brain
        };
        state.record.model_id = Some(out.model_id.clone());
        state.record.thinking_level = out.thinking_level;
        state.record.prompt_tokens = out.prompt_tokens;
        state.record.completion_tokens = out.completion_tokens;
        let direct_ws = direct_web_search_calls.load(Ordering::Relaxed);
        let total_web_searches = out.web_search_requests.saturating_add(direct_ws);
        state.turn_cache_usage = TurnCacheUsage {
            cache_read_tokens: out.cache_read_tokens,
            cache_creation_tokens: out.cache_creation_tokens,
            web_search_requests: (total_web_searches > 0).then_some(total_web_searches),
        };
        state.record.latency_route_ms = Some(out.latency_route_ms);
        state.record.latency_exec_ms = Some(out.latency_exec_ms);
        if out.cancelled {
            state.record.barge_in_interrupted = true;
            if state.barge_in_capture.is_none() {
                state.allow_followup = false;
            }
        }
        let last_tool = out.tool_results.last().map(|t| t.name.clone());
        let redact_sensitive_reply = ctx.privacy_mode
            && (saw_sensitive_tool.load(Ordering::Relaxed)
                || out
                    .tool_results
                    .iter()
                    .any(is_privacy_sensitive_tool_result));
        state.record.tool_calls = if ctx.privacy_mode {
            out.tool_results
                .iter()
                .map(redact_tool_result_for_ledger)
                .collect()
        } else {
            out.tool_results.clone()
        };
        // Synthesize fallback reply from already-redacted tool results when
        // `privacy_mode` is enabled so ledger/UI persistence never leaks raw
        // tool summaries or error payloads.
        let fallback_reply = if !out.cancelled && out.reply_text.trim().is_empty() {
            Some(synthesize_fallback_reply(&state.record.tool_calls))
        } else {
            None
        };
        if !out.cancelled {
            let card_reply = fallback_reply.as_deref().unwrap_or(out.reply_text.as_str());
            self.publish_cards_for_turn_tools(&out.tool_results, card_reply)
                .await;
        }
        let mut fallback_tts_outcome: Option<SpeakOutcome> = None;
        if let Some(fallback) = fallback_reply {
            if redact_sensitive_reply {
                self.notify_status(PRIVACY_REDACTED_REPLY);
                state.record.reply_text = Some(PRIVACY_REDACTED_REPLY.to_string());
            } else {
                self.notify_status(&fallback);
                state.record.reply_text = Some(fallback.clone());
            }
            if ctx.speak && !ctx.turn_cancel.is_cancelled() && state.barge_in_capture.is_none() {
                self.ui.publisher.set_speaking(
                    ctx.turn_gen,
                    SpeakingUpdate {
                        reply: Some(&fallback),
                        route: Some(UiRoute::Brain),
                        model_id: Some(&out.model_id),
                        tool_name: last_tool.as_deref(),
                        ttfa_ms: state.record.latency_ttfa_ms,
                        redact_reply: redact_sensitive_reply,
                    },
                );
                self.install_first_audio_hook(
                    ctx.turn_gen,
                    ctx.turn_start,
                    ctx.timing,
                    if redact_sensitive_reply {
                        None
                    } else {
                        Some(fallback.clone())
                    },
                );
                let (outcome, cap) = self
                    .speak_with_barge_in(
                        &fallback,
                        ctx.duplex_enabled,
                        ctx.ui_trigger,
                        ctx.turn_cancel,
                    )
                    .await;
                if let Some(ref outcome) = outcome {
                    if state.record.latency_ttfa_ms.is_none() {
                        state.record.latency_ttfa_ms = outcome.latency_ttfa_ms;
                    }
                    if outcome.interrupted {
                        state.record.barge_in_interrupted = true;
                    }
                }
                fallback_tts_outcome = outcome;
                if cap.is_some() {
                    state.record.barge_in_interrupted = true;
                    state.barge_in_capture = cap;
                }
                self.voice.audio.set_playback_start_hook(None);
            }
        } else if !out.reply_text.is_empty() {
            if redact_sensitive_reply {
                self.notify_status(PRIVACY_REDACTED_REPLY);
                state.record.reply_text = Some(PRIVACY_REDACTED_REPLY.to_string());
            } else {
                self.notify_status(&out.reply_text);
                state.record.reply_text = Some(out.reply_text);
            }
        }

        // Authoritative post-execution untrusted-content taint from
        // the unified LlmTurnPolicy (never false-tainted by refused
        // `pinned_tab` closes or failed `screen_inspect` calls).
        state.turn_tainted = turn_policy.is_any_untrusted_taint_active();
        let omit_sensitive = state.turn_tainted || redact_sensitive_reply;

        // Keep only what was actually heard when TTS was interrupted
        // by barge-in or cancel: preserve plain clean spoken narration
        // (zero `[interrupted]` tags), record executed tools, and queue
        // a one-shot `[CONTEXT]` interruption note for the next turn.
        let executed_tools: Vec<(String, bool)> = out
            .tool_results
            .iter()
            .map(|t| (t.name.clone(), t.ok))
            .collect();
        if !out.cancelled && !overrode_by_safety_guard {
            let interrupted_outcome = fallback_tts_outcome
                .as_ref()
                .filter(|o| o.interrupted)
                .or_else(|| tts_outcome.filter(|o| o.interrupted));
            if let Some(interrupted) = interrupted_outcome {
                let heard = join_heard_sentences(&interrupted.spoken_sentences);
                turn_brain
                    .record_tts_interruption_with_context(
                        gemini_recorded_history,
                        Some(ctx.transcript_raw),
                        &interrupted.spoken_sentences,
                        executed_tools,
                        omit_sensitive,
                    )
                    .await;
                if !redact_sensitive_reply {
                    state.record.reply_text = if heard.is_empty() { None } else { Some(heard) };
                }
            }
        } else if out.cancelled {
            if let Some(interrupted) = tts_outcome.filter(|o| o.interrupted) {
                let heard = join_heard_sentences(&interrupted.spoken_sentences);
                if should_record_cancelled_interruption(
                    state.barge_in_capture.is_some(),
                    !executed_tools.is_empty(),
                    &heard,
                ) {
                    turn_brain
                        .record_tts_interruption_with_context(
                            false,
                            Some(ctx.transcript_raw),
                            &interrupted.spoken_sentences,
                            executed_tools,
                            omit_sensitive,
                        )
                        .await;
                }
                if !redact_sensitive_reply && state.record.reply_text.is_some() {
                    state.record.reply_text = if heard.is_empty() { None } else { Some(heard) };
                }
            } else if !executed_tools.is_empty() {
                turn_brain
                    .record_tts_interruption_with_context(
                        false,
                        Some(ctx.transcript_raw),
                        &[],
                        executed_tools,
                        omit_sensitive,
                    )
                    .await;
            }
        }

        if !out.cancelled {
            if let Some(tr) = out
                .tool_results
                .iter()
                .rev()
                .find(|tr| tr.name == "file_find")
            {
                let recent_ctx = build_recent_file_search_context_at(
                    prepared.thread_id.clone(),
                    &tr.args,
                    tr,
                    Instant::now(),
                );
                *self
                    .brain
                    .last_file_results
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = recent_ctx;
            }
            let committed_reply = state.record.reply_text.as_deref().unwrap_or("");
            state.reply_asks_question = !omit_sensitive
                && (extract_assistant_question(committed_reply).is_some()
                    || reply_ends_with_question(committed_reply)
                    || orca::duplex::invites_dialogue(ctx.transcript_raw, committed_reply));
            let approved_hosts = turn_policy.approved_url_hosts();
            let active_turns = {
                let mut session = self.brain.session.lock().unwrap_or_else(|e| e.into_inner());
                let turns = session.commit_llm_turn_with_taint(
                    &prepared.thread_id,
                    ctx.transcript_raw,
                    committed_reply,
                    omit_sensitive,
                );
                session.record_approved_url_hosts(&prepared.thread_id, &approved_hosts);
                turns
            };
            self.ui
                .publisher
                .update_thread_state(active_turns, Some(prepared.mode.as_str()));
            self.schedule_thread_expiry();
        } else if state.barge_in_capture.is_some() {
            // Preserve thread continuity on mid-stream voice barge-in
            // using only clean spoken words (no `[interrupted]` tags),
            // while redacting sensitive replies consistently in privacy_mode.
            let partial = cancelled_barge_in_session_reply(
                redact_sensitive_reply,
                tts_outcome,
                streamed_reply,
            );
            let approved_hosts = turn_policy.approved_url_hosts();
            let active_turns = {
                let mut session = self.brain.session.lock().unwrap_or_else(|e| e.into_inner());
                let turns = session.commit_llm_turn_with_taint(
                    &prepared.thread_id,
                    ctx.transcript_raw,
                    &partial,
                    omit_sensitive,
                );
                session.record_approved_url_hosts(&prepared.thread_id, &approved_hosts);
                turns
            };
            self.ui
                .publisher
                .update_thread_state(active_turns, Some(prepared.mode.as_str()));
            self.schedule_thread_expiry();
        }
    }

    async fn finalize_brain_turn_cancelled(
        &self,
        ctx: &TurnRunContext<'_>,
        fin: &BrainFinalizeCtx<'_>,
        state: &mut TurnMutableState,
    ) {
        let BrainFinalizeCtx {
            turn_brain,
            prepared,
            turn_policy,
            saw_sensitive_tool,
            streamed_reply,
            direct_web_search_calls,
            tts_outcome,
            ..
        } = *fin;
        state.record.route = RouteKind::Cancelled;
        state.record.model_id = Some(turn_brain.model_id().to_string());
        let direct_ws = direct_web_search_calls.load(Ordering::Relaxed);
        if direct_ws > 0 {
            state.turn_cache_usage.web_search_requests = Some(direct_ws);
        }
        state.record.barge_in_interrupted = true;
        state.turn_tainted = turn_policy.is_any_untrusted_taint_active();
        let redact_sensitive_reply = ctx.privacy_mode && saw_sensitive_tool.load(Ordering::Relaxed);
        let omit_sensitive = state.turn_tainted || redact_sensitive_reply;
        if let Some(o) = tts_outcome {
            let heard = join_heard_sentences(&o.spoken_sentences);
            if should_record_cancelled_interruption(state.barge_in_capture.is_some(), false, &heard)
            {
                turn_brain
                    .record_tts_interruption_with_context(
                        false,
                        Some(ctx.transcript_raw),
                        &o.spoken_sentences,
                        Vec::new(),
                        omit_sensitive,
                    )
                    .await;
            }
        }
        if state.barge_in_capture.is_some() {
            let partial = cancelled_barge_in_session_reply(
                redact_sensitive_reply,
                tts_outcome,
                streamed_reply,
            );
            let approved_hosts = turn_policy.approved_url_hosts();
            let active_turns = {
                let mut session = self.brain.session.lock().unwrap_or_else(|e| e.into_inner());
                let turns = session.commit_llm_turn_with_taint(
                    &prepared.thread_id,
                    ctx.transcript_raw,
                    &partial,
                    omit_sensitive,
                );
                session.record_approved_url_hosts(&prepared.thread_id, &approved_hosts);
                turns
            };
            self.ui
                .publisher
                .update_thread_state(active_turns, Some(prepared.mode.as_str()));
            self.schedule_thread_expiry();
        } else {
            state.allow_followup = false;
        }
    }

    async fn finalize_brain_turn_error(
        &self,
        ctx: &TurnRunContext<'_>,
        fin: &BrainFinalizeCtx<'_>,
        err: BrainError,
        state: &mut TurnMutableState,
    ) {
        let BrainFinalizeCtx {
            turn_brain_provider,
            turn_brain,
            turn_policy,
            saw_sensitive_tool,
            direct_web_search_calls,
            ..
        } = *fin;
        let err_msg = err.to_string();
        warn!(
            provider = turn_brain_provider.provider_id(),
            error = %err_msg,
            "Brain turn failed"
        );
        let direct_ws = direct_web_search_calls.load(Ordering::Relaxed);
        if direct_ws > 0 {
            state.turn_cache_usage.web_search_requests = Some(direct_ws);
        }
        state.turn_tainted = turn_policy.is_any_untrusted_taint_active();
        let redact_sensitive =
            ctx.privacy_mode && (state.turn_tainted || saw_sensitive_tool.load(Ordering::Relaxed));
        state.record.route = RouteKind::Error;
        state.record.model_id = Some(turn_brain.model_id().to_string());
        state.record.error_text = Some(if redact_sensitive {
            PRIVACY_REDACTED_REPLY.to_string()
        } else {
            err_msg
        });
        state.allow_followup = false;
        let spoken = spoken_brain_error(&err, turn_brain_provider.provider_id());
        if redact_sensitive {
            state.record.reply_text = Some(PRIVACY_REDACTED_REPLY.to_string());
            self.notify_status(PRIVACY_REDACTED_REPLY);
        } else {
            state.record.reply_text = Some(spoken.clone());
            self.notify_status(&spoken);
        }
        if ctx.speak && !ctx.turn_cancel.is_cancelled() {
            self.ui.publisher.set_speaking(
                ctx.turn_gen,
                SpeakingUpdate {
                    reply: Some(&spoken),
                    model_id: Some(turn_brain.model_id()),
                    redact_reply: redact_sensitive,
                    ..Default::default()
                },
            );
            self.install_first_audio_hook(
                ctx.turn_gen,
                ctx.turn_start,
                ctx.timing,
                if redact_sensitive {
                    None
                } else {
                    Some(spoken.clone())
                },
            );
            if let Some(outcome) = self.speak_single(&spoken, ctx.turn_cancel.clone()).await {
                if state.record.latency_ttfa_ms.is_none() {
                    state.record.latency_ttfa_ms = outcome.latency_ttfa_ms;
                }
                if outcome.interrupted {
                    state.record.barge_in_interrupted = true;
                }
            }
            self.voice.audio.set_playback_start_hook(None);
        }
    }

    async fn execute_decision_reflex(
        self: &Arc<Self>,
        ctx: &TurnRunContext<'_>,
        verdict: TurnGateVerdict,
        action: OsReflexAction,
        record: &mut TurnRecord,
    ) -> Option<BargeInCapture> {
        let action_str = action.as_str().to_string();
        let tool_call = action.to_tool_call();
        record.route = RouteKind::T05Decision(action_str.clone());
        record.matched_rule = Some(action_str);
        record.model_id = Some(verdict.model.clone());
        record.prompt_tokens = verdict.usage.as_ref().map(|u| u.total_input_tokens as i64);
        record.completion_tokens = Some(0);
        record.discourse_mode = Some(DiscourseMode::EphemeralT0.as_str().to_string());
        record.latency_route_ms = Some(verdict.ms);
        record.decision_ms = Some(verdict.ms);
        record.decision_json = Some(verdict.to_ledger_json(true));

        let active_turns = self
            .brain
            .session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_thread_turns();
        self.ui
            .publisher
            .update_thread_state(active_turns, Some(DiscourseMode::EphemeralT0.as_str()));
        self.ui.publisher.set_tool_running(
            ctx.turn_gen,
            &tool_call.name,
            Some(UiRoute::Brain),
            Some(&verdict.model),
        );

        ctx.timing.mark(Stage::ToolStart);
        let result = self
            .brain
            .actions
            .execute_with_policy_cancellable(&tool_call, ToolOrigin::Llm, None, ctx.turn_cancel)
            .await;
        ctx.timing.mark(Stage::ToolEnd);
        record.latency_exec_ms = Some(result.exec_ms);

        let spoken = action.spoken_confirmation(&result);
        let redact_reply = ctx.privacy_mode && is_privacy_sensitive_tool_result(&result);
        if !result.ok {
            record.error_text = Some(if redact_reply {
                PRIVACY_REDACTED_REPLY.to_string()
            } else {
                result.summary.clone()
            });
        }
        let ledger_res = if ctx.privacy_mode {
            redact_tool_result_for_ledger(&result)
        } else {
            result
        };
        record.tool_calls.push(ledger_res);
        if redact_reply {
            record.reply_text = Some(PRIVACY_REDACTED_REPLY.to_string());
            self.notify_status(PRIVACY_REDACTED_REPLY);
        } else {
            record.reply_text = Some(spoken.clone());
            self.notify_status(&spoken);
        }

        if ctx.speak && !spoken.is_empty() && !ctx.turn_cancel.is_cancelled() {
            self.speak_turn_reply_with_barge_in(
                ctx,
                &spoken,
                SpokenReplyMeta {
                    route: UiRoute::Brain,
                    model_id: Some(&verdict.model),
                    tool_name: Some(&tool_call.name),
                    redact_reply,
                },
                record,
            )
            .await
        } else {
            None
        }
    }

    async fn persist_completed_turn(
        &self,
        ctx: &TurnRunContext<'_>,
        latency_asr_ms: Option<i64>,
        state: &mut TurnMutableState,
    ) {
        let pipeline_ms = ctx.turn_start.elapsed().as_millis() as i64;
        state.record.latency_total_ms = Some(pipeline_ms + latency_asr_ms.unwrap_or(0));

        self.brain
            .turns_this_session
            .fetch_add(1, Ordering::Relaxed);

        let index_in_fts = !state.turn_tainted
            && !(ctx.privacy_mode
                && state
                    .record
                    .tool_calls
                    .iter()
                    .any(is_privacy_sensitive_tool_result));
        let ledger_for_db = self.storage.ledger.clone();
        let record_for_db = state.record.clone();
        let ui_for_db = Arc::clone(&self.ui.publisher);
        let timers_for_db = self.ui.timers.clone();
        let pricing_for_db = ctx.cfg.usage.clone();
        let wake_enabled = self.voice.wake.is_enabled();
        let wake_available = self.voice.wake.is_available();
        let privacy_mode = ctx.privacy_mode;
        let turn_gen = ctx.turn_gen;
        let turn_cache_usage = state.turn_cache_usage;
        let persist_res = tokio::task::spawn_blocking(move || {
            let insert_res = ledger_for_db.insert_turn_with_cache(
                &record_for_db,
                index_in_fts,
                turn_cache_usage,
            );
            ui_for_db.finish_turn(
                turn_gen,
                &record_for_db,
                &ledger_for_db,
                wake_enabled,
                wake_available,
            );
            refresh_usage_summary_for(
                &ledger_for_db,
                &timers_for_db,
                &ui_for_db,
                &pricing_for_db,
                privacy_mode,
            );
            insert_res
        })
        .await;
        match persist_res {
            Ok(Ok(())) => {
                if !privacy_mode
                    && index_in_fts
                    && matches!(state.record.route, RouteKind::Brain | RouteKind::LocalBrain)
                    && state.record.error_text.is_none()
                {
                    self.spawn_ledger_embed_sync(8, false);
                }
            }
            Ok(Err(err)) => {
                error!(
                    error = %err,
                    turn_id = %state.record.id,
                    "Failed to write turn to SQLite ledger"
                );
            }
            Err(err) => {
                error!(
                    error = %err,
                    turn_id = %state.record.id,
                    "End-of-turn SQLite persistence task failed"
                );
            }
        }
    }
}
