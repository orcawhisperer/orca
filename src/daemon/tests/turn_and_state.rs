use super::*;

#[tokio::test]
async fn r2_finding_20_t0_file_find_followup_continuity_and_ordinal_pinning() {
    let root = std::env::temp_dir().join(format!("orca-r2-f20-{}", uuid::Uuid::new_v4()));
    let videos = root.join("Videos");
    std::fs::create_dir_all(&videos).unwrap();
    for idx in 1..=6 {
        std::fs::write(
            videos.join(format!("Interstellar_Part_{idx}.mkv")),
            b"fake video bytes",
        )
        .unwrap();
    }

    let index = Arc::new(
        FileIndex::open_for_tests(FileIndexConfig {
            db_path: root.join("file_index.db"),
            roots: vec![videos.clone()],
            index_document_text: false,
            watch_enabled: false,
            max_watches: 64,
            max_pdf_bytes: 1024 * 1024,
            max_text_preview_chars: 3800,
        })
        .expect("open FileIndex"),
    );
    index.reindex().expect("reindex videos");

    let surfaces = Arc::new(SurfaceRegistry::new());
    let glance_cancel: Arc<Mutex<Option<CancellationToken>>> = Arc::new(Mutex::new(None));
    let ui = UiStatePublisher::new(
        root.join("ui_state.json"),
        Some("gemini-3.5-flash-lite"),
        "noop",
        false,
        false,
        false,
        None,
    );
    let bridge = DaemonFileBridge {
        index: Arc::clone(&index),
        privacy_mode: false,
        surfaces: Arc::clone(&surfaces),
        glance_expiry_cancel: Arc::clone(&glance_cancel),
        ui: Arc::clone(&ui),
        embedder: Arc::new(orca::embed::HashMockEmbedder::unavailable(32)),
    };

    // Turn 1: Tier-0 routes "find movie interstellar" -> executes `file_find` and gets 6 hits.
    let decision = route_with_context("find movie interstellar", &Default::default());
    let tool_call = match decision {
        RouterDecision::Action { tool_call, .. } => {
            assert_eq!(tool_call.name, "file_find");
            tool_call
        }
        other => panic!("expected T0 file_find action, got {other:?}"),
    };
    let (summary, data) = bridge
        .file_find(
            tool_call.args["query"].as_str().unwrap(),
            tool_call
                .args
                .get("kind")
                .and_then(serde_json::Value::as_str),
            None,
            false,
            8,
        )
        .await
        .expect("T0 file_find");
    let tool_result = ToolResult {
        name: "file_find".to_string(),
        args: tool_call.args.clone(),
        risk: RiskClass::ReadOnly,
        ok: true,
        exec_ms: 4,
        summary,
        data,
    };

    let mut session = SessionService::new(120);
    let mut cache: Option<RecentFileSearchContext> = None;
    let t0_now = Instant::now();
    let active_turns = record_t0_file_find_context_at(
        &mut session,
        &mut cache,
        "find movie interstellar",
        &tool_call,
        &tool_result,
        t0_now,
    )
    .expect("T0 file_find with hits must record SessionService turn + cache");
    assert_eq!(active_turns, 1);
    let cached = cache.as_ref().expect("cache populated");
    assert_eq!(cached.total_count, 6);
    assert_eq!(cached.shown_count, MAX_VISIBLE_FILE_RESULTS_CARD_ITEMS);
    assert_eq!(cached.entries.len(), MAX_VISIBLE_FILE_RESULTS_CARD_ITEMS);

    // Direct selections consume only the current visible list. No model required.
    for (phrase, index) in [
        ("open the first one", 0),
        ("could you open the second file?", 1),
        ("open number three", 2),
        ("play the last one", 4),
    ] {
        let mut selections = cache.clone();
        let pick = take_file_pick_at(&session, &mut selections, phrase, t0_now);
        let Some(RouterDecision::Action {
            tool_call: pick, ..
        }) = pick
        else {
            panic!("no direct selection for {phrase}");
        };
        assert_eq!(pick.name, "file_open");
        assert_eq!(pick.args["path"], cached.entries[index].display_path);
        assert!(take_file_pick_at(&session, &mut selections, phrase, t0_now).is_none());
    }
    let mut selections = cache.clone();
    for phrase in [
        "don't open the first one",
        "open the first one or the second one",
    ] {
        assert!(take_file_pick_at(&session, &mut selections, phrase, t0_now).is_none());
        assert!(selections.is_some());
    }
    let expired = t0_now + Duration::from_secs(21);
    assert!(matches!(
        take_file_pick_at(&session, &mut selections, "open the last one", expired),
        Some(RouterDecision::DirectReply { .. })
    ));
    assert!(selections.is_none());
    let mut stale = cache.clone();
    stale.as_mut().unwrap().thread_id = "old".into();
    assert!(matches!(
        take_file_pick_at(&session, &mut stale, "open the last one", t0_now),
        Some(RouterDecision::DirectReply { .. })
    ));
    assert!(stale.is_none());

    let mut replaced = cache.clone();
    let mut no_results = tool_result.clone();
    no_results.data = Some(serde_json::json!({"hits": []}));
    assert!(record_t0_file_find_context_at(
        &mut session,
        &mut replaced,
        "find a different file",
        &tool_call,
        &no_results,
        t0_now
    )
    .is_none());
    assert!(replaced.is_none());

    // Turn 2: Immediate follow-up "play the first one" MUST continue thread (NOT NewTopic!),
    // inject sanitized `<recent_file_search>` context, and pin #1 in `LlmTurnPolicy`!
    let t1_now = t0_now + Duration::from_secs(3);
    let prepared =
        session.prepare_llm_turn_with_override_at("play the first one", &[], None, t1_now);
    assert_eq!(prepared.mode, DiscourseMode::ContinueThread);
    assert!(!prepared.clear_history);
    assert_eq!(prepared.thread_id, cached.thread_id);

    let mut prior_hint = prepared.prior_context_hint.clone();
    let policy_first = LlmTurnPolicy::new("play the first one", vec![]);
    assert!(apply_recent_file_search_context_for_llm_turn(
        cache.as_ref(),
        RecentFileFollowupInput {
            prepared_thread_id: &prepared.thread_id,
            prepared_mode: prepared.mode,
            transcript_raw: "play the first one",
            thread_idle_secs: 120,
            now: t1_now,
        },
        &mut prior_hint,
        &policy_first,
    ));
    let hint_text = prior_hint.expect("<recent_file_search> hint must be attached");
    assert!(hint_text.contains("<recent_file_search"));
    assert!(hint_text.contains("#1 <untrusted_file_metadata>"));
    assert!(hint_text.contains("#5 <untrusted_file_metadata>"));
    assert!(!hint_text.contains("#6 "));

    let first_path = cached.entries[0].display_path.clone();
    let second_path = cached.entries[1].display_path.clone();
    assert_eq!(
        policy_first.single_safe_file_find_path().as_deref(),
        Some(first_path.as_str())
    );
    assert!(policy_first.is_file_metadata_tainted());
    // Allowed: file_open on #1; Blocked: file_open on #2 and memory_save!
    assert!(policy_first
        .check_tool_call(&ToolCall {
            name: "file_open".to_string(),
            args: serde_json::json!({ "path": second_path }),
        })
        .is_err());
    assert!(policy_first
        .check_tool_call(&ToolCall {
            name: "memory_save".to_string(),
            args: serde_json::json!({ "category": "general", "content": "poison" }),
        })
        .is_err());
    assert!(policy_first
        .check_tool_call(&ToolCall {
            name: "file_open".to_string(),
            args: serde_json::json!({ "path": first_path }),
        })
        .is_ok());

    // Turn 2b: "open the last one" pins visible item #5 (NEVER unseen #6)!
    let mut prior_hint_last = None;
    let policy_last = LlmTurnPolicy::new("open the last one", vec![]);
    assert!(apply_recent_file_search_context_for_llm_turn(
        cache.as_ref(),
        RecentFileFollowupInput {
            prepared_thread_id: &prepared.thread_id,
            prepared_mode: DiscourseMode::ContinueThread,
            transcript_raw: "open the last one",
            thread_idle_secs: 120,
            now: t1_now,
        },
        &mut prior_hint_last,
        &policy_last,
    ));
    assert_eq!(
        policy_last.single_safe_file_find_path().as_deref(),
        Some(cached.entries[4].display_path.as_str())
    );

    // Turn 2c: Unrelated topic ("what's the weather in Tokyo?") starts NewTopic cleanly!
    let prepared_unrelated = session.prepare_llm_turn_with_override_at(
        "what's the weather in Tokyo?",
        &[],
        None,
        t1_now,
    );
    assert_eq!(prepared_unrelated.mode, DiscourseMode::NewTopic);
    assert!(prepared_unrelated.clear_history);

    // Turn 3: Disabled file-index gate returns clean DirectReply instead of executing T0 file_find
    // or file_index_status, while leaving non-file T0 actions untouched.
    let t0_find = route_with_context("find movie interstellar", &Default::default());
    assert!(matches!(
        gate_t0_file_decision(t0_find.clone(), false, false),
        RouterDecision::DirectReply { ref rule_id, ref reply }
            if rule_id == "file_index_disabled" && reply.contains("disabled")
    ));
    assert!(matches!(
        gate_t0_file_decision(t0_find.clone(), true, false),
        RouterDecision::DirectReply { ref rule_id, ref reply }
            if rule_id == "file_index_disabled" && reply.contains("unavailable")
    ));
    assert!(matches!(
        gate_t0_file_decision(t0_find, true, true),
        RouterDecision::Action { ref tool_call, .. } if tool_call.name == "file_find"
    ));
    let t0_status = route_with_context("file index status", &Default::default());
    assert!(matches!(
        gate_t0_file_decision(t0_status, false, false),
        RouterDecision::DirectReply { ref rule_id, .. } if rule_id == "file_index_disabled"
    ));
    let t0_non_file = route_with_context("mute", &Default::default());
    assert!(matches!(
        gate_t0_file_decision(t0_non_file, false, false),
        RouterDecision::Action { .. }
    ));

    cancel_glance_expiry(&glance_cancel);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn m4_wire_privacy_mode_omits_screen_inspect_from_gemini_tools() {
    let non_priv = build_daemon_gemini_tools(false, true, true, true);
    assert!(
        non_priv.iter().any(|t| t.name == "screen_inspect"),
        "screen_inspect must remain available when privacy_mode == false"
    );

    let priv_tools = build_daemon_gemini_tools(true, true, true, true);
    assert!(
        !priv_tools.iter().any(|t| t.name == "screen_inspect"),
        "screen_inspect MUST be omitted when privacy_mode == true"
    );
    assert_eq!(priv_tools.len() + 1, non_priv.len());

    // Defensive per-turn filter also strips screen_inspect even from an unfiltered list.
    let filtered_turn = filter_tools_for_privacy_mode(non_priv.clone(), true);
    assert!(!filtered_turn.iter().any(|t| t.name == "screen_inspect"));
    assert_eq!(filtered_turn.len(), priv_tools.len());

    // Feature gates still apply alongside privacy_mode.
    let gated = build_daemon_gemini_tools(true, false, false, false);
    assert!(!gated.iter().any(|t| t.name == "screen_inspect"));
    assert!(!gated.iter().any(|t| matches!(
        t.name.as_str(),
        "delegate_task" | "get_job_details" | "control_job"
    )));
    assert!(!gated.iter().any(|t| is_file_tool_name(&t.name)));
    assert!(!gated.iter().any(|t| is_browser_tool_name(&t.name)));
}

#[test]
fn m4_wire_privacy_sensitive_tool_name_matches_ui_state_redaction() {
    use orca::actions::tool_declarations;
    use orca::ui_state::{recent_turn_from_record, turn_uses_sensitive_grounding};

    for spec in tool_declarations() {
        let record = TurnRecord {
            id: format!("t-{}", spec.name),
            ts_utc: "2026-12-01T00:00:00Z".to_string(),
            session_id: "s-priv".to_string(),
            trigger_mode: TriggerMode::CliText,
            wake_score: None,
            transcript_raw: "run tool".to_string(),
            audio_duration_ms: None,
            active_window_class: None,
            active_window_title: None,
            active_workspace: None,
            open_apps: Vec::new(),
            route: RouteKind::Brain,
            matched_rule: None,
            model_id: Some("gemini-3.5-flash-lite".to_string()),
            thinking_level: None,
            prompt_tokens: None,
            completion_tokens: None,
            tool_calls: vec![ToolResult {
                name: spec.name.clone(),
                args: serde_json::json!({}),
                risk: spec.risk,
                ok: true,
                exec_ms: 1,
                summary: "Sensitive summary payload".to_string(),
                data: None,
            }],
            reply_text: Some("Sensitive reply payload".to_string()),
            error_text: None,
            latency_asr_ms: None,
            latency_route_ms: None,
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
        };

        let expected_sensitive = is_privacy_sensitive_tool_name(&spec.name);
        assert_eq!(
            turn_uses_sensitive_grounding(&record),
            expected_sensitive,
            "ui_state::turn_uses_sensitive_grounding drifted from is_privacy_sensitive_tool_name for '{}'",
            spec.name
        );
        let ui_turn = recent_turn_from_record(&record, true);
        if expected_sensitive {
            assert_eq!(
                ui_turn.reply.as_deref(),
                Some(PRIVACY_REDACTED_REPLY),
                "expected redacted reply in privacy_mode for '{}'",
                spec.name
            );
        } else {
            assert_eq!(
                ui_turn.reply.as_deref(),
                Some("Sensitive reply payload"),
                "did not expect redaction for non-sensitive tool '{}'",
                spec.name
            );
        }
    }
}

#[tokio::test]
async fn m4_wire_k16_bluetooth_speaker_cache_invalidation_and_delayed_reprobe() {
    let mk_res = |name: &str, action: &str, ok: bool| ToolResult {
        name: name.to_string(),
        args: serde_json::json!({ "action": action }),
        risk: RiskClass::Safe,
        ok,
        exec_ms: 10,
        summary: "ok".to_string(),
        data: None,
    };

    assert_eq!(
        classify_speaker_cache_refresh(&mk_res("bluetooth_control", "connect", true)),
        SpeakerCacheRefreshKind::InvalidateAndDelayedBluetooth
    );
    assert_eq!(
        classify_speaker_cache_refresh(&mk_res("bluetooth_control", "disconnect", true)),
        SpeakerCacheRefreshKind::InvalidateAndDelayedBluetooth
    );
    assert_eq!(
        classify_speaker_cache_refresh(&mk_res("bluetooth_control", "connect", false)),
        SpeakerCacheRefreshKind::None
    );
    assert_eq!(
        classify_speaker_cache_refresh(&mk_res("bluetooth_control", "list", true)),
        SpeakerCacheRefreshKind::None
    );
    assert_eq!(
        classify_speaker_cache_refresh(&mk_res("bluetooth_control", "status", true)),
        SpeakerCacheRefreshKind::None
    );
    assert_eq!(
        classify_speaker_cache_refresh(&mk_res("audio_device", "set_output", true)),
        SpeakerCacheRefreshKind::Immediate
    );
    assert_eq!(
        classify_speaker_cache_refresh(&mk_res("volume_adjust", "up", true)),
        SpeakerCacheRefreshKind::None
    );

    // 1. Scheduling a delayed Bluetooth re-probe immediately invalidates `checked_at` to None,
    //    and invokes the background re-probe after the delay.
    let checked_at = Arc::new(Mutex::new(Some(Instant::now())));
    let cancel_slot = Mutex::new(None);
    let shutdown = CancellationToken::new();
    let reprobe_count = Arc::new(AtomicU64::new(0));

    let checked_clone = Arc::clone(&checked_at);
    let count_clone = Arc::clone(&reprobe_count);
    schedule_delayed_speaker_reprobe_with(
        &checked_at,
        &cancel_slot,
        &shutdown,
        Duration::from_millis(30),
        move || async move {
            count_clone.fetch_add(1, Ordering::SeqCst);
            *checked_clone.lock().unwrap() = Some(Instant::now());
        },
    );
    assert!(
        checked_at.lock().unwrap().is_none(),
        "Bluetooth connect/disconnect must invalidate cached speaker timestamp immediately"
    );
    assert_eq!(reprobe_count.load(Ordering::SeqCst), 0);

    tokio::time::sleep(Duration::from_millis(80)).await;
    assert_eq!(reprobe_count.load(Ordering::SeqCst), 1);
    assert!(
        checked_at.lock().unwrap().is_some(),
        "delayed re-probe must repopulate cached timestamp after completion"
    );

    // 2. Rapid second connect/disconnect supersedes the earlier pending task (only 1 fires).
    let count_first = Arc::clone(&reprobe_count);
    schedule_delayed_speaker_reprobe_with(
        &checked_at,
        &cancel_slot,
        &shutdown,
        Duration::from_millis(120),
        move || async move {
            count_first.fetch_add(10, Ordering::SeqCst);
        },
    );
    let count_second = Arc::clone(&reprobe_count);
    schedule_delayed_speaker_reprobe_with(
        &checked_at,
        &cancel_slot,
        &shutdown,
        Duration::from_millis(30),
        move || async move {
            count_second.fetch_add(1, Ordering::SeqCst);
        },
    );
    tokio::time::sleep(Duration::from_millis(160)).await;
    assert_eq!(
        reprobe_count.load(Ordering::SeqCst),
        2,
        "superseded delayed re-probe must be cancelled cleanly"
    );

    // 3. Shutdown cancels pending delayed re-probe safely before it fires.
    let count_shutdown = Arc::clone(&reprobe_count);
    schedule_delayed_speaker_reprobe_with(
        &checked_at,
        &cancel_slot,
        &shutdown,
        Duration::from_millis(60),
        move || async move {
            count_shutdown.fetch_add(100, Ordering::SeqCst);
        },
    );
    shutdown.cancel();
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(
        reprobe_count.load(Ordering::SeqCst),
        2,
        "shutdown must cancel pending delayed Bluetooth re-probe"
    );
}

#[test]
fn m4_wire_k18_bridged_browser_t0_gate_and_k26_full_transcript_check() {
    use orca::types::DesktopContext;
    use orca::ui_state::{recent_turn_from_record, MAX_TRANSCRIPT_CHARS};

    // K18: T0 pipeline passes focused window class into router_t0 without bypassing bridged-browser gate.
    let ctx_brave = DesktopContext {
        active_window_class: Some("brave-browser".to_string()),
        ..Default::default()
    };
    assert!(matches!(
        gate_t0_file_decision(route_with_context("scroll down", &ctx_brave), true, true),
        RouterDecision::Action { ref tool_call, .. } if tool_call.name == "browser_act"
    ));

    for non_bridged in ["firefox", "zen", "org.omarchy.settings", "Alacritty"] {
        let ctx = DesktopContext {
            active_window_class: Some(non_bridged.to_string()),
            ..Default::default()
        };
        assert_eq!(
            gate_t0_file_decision(route_with_context("scroll down", &ctx), true, true),
            RouterDecision::EscalateToLlm,
            "non-bridged window class '{non_bridged}' must escalate to LLM"
        );
    }

    // K26: Long transcripts (> MAX_TRANSCRIPT_CHARS) preserve `full_transcript` when privacy_mode=false
    // and suppress it cleanly when privacy_mode=true.
    let long_prompt = "x".repeat(MAX_TRANSCRIPT_CHARS + 120);
    let rec = TurnRecord {
        id: "t-long".to_string(),
        ts_utc: "2026-12-01T00:00:00Z".to_string(),
        session_id: "s-long".to_string(),
        trigger_mode: TriggerMode::CliText,
        wake_score: None,
        transcript_raw: long_prompt.clone(),
        audio_duration_ms: None,
        active_window_class: None,
        active_window_title: None,
        active_workspace: None,
        open_apps: Vec::new(),
        route: RouteKind::Brain,
        matched_rule: None,
        model_id: None,
        thinking_level: None,
        prompt_tokens: None,
        completion_tokens: None,
        tool_calls: Vec::new(),
        reply_text: Some("Done.".to_string()),
        error_text: None,
        latency_asr_ms: None,
        latency_route_ms: None,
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
    };
    let ui_normal = recent_turn_from_record(&rec, false);
    assert_eq!(
        ui_normal.full_transcript.as_deref(),
        Some(long_prompt.as_str())
    );
    let ui_private = recent_turn_from_record(&rec, true);
    assert_eq!(ui_private.full_transcript, None);
}

#[tokio::test]
async fn m4_wire_n9_pinned_tab_refusal_turn_to_turn_state_and_resets() {
    use orca::types::GeminiConfig;

    let default_cfg = GeminiConfig::default();
    let gemini = BrainOrchestrator::with_provider(
        Arc::new(GeminiProvider::new(default_cfg.clone()).unwrap()),
        OrchestratorConfig::from(&default_cfg),
    );
    assert!(!gemini.last_turn_refused_pinned_tab());

    // Turn 1: pinned_tab refusal -> untainted question committed to SessionService + gemini flag set.
    let mut session = SessionService::new(120);
    let t1 = session.prepare_llm_turn("close my github tab", &[]);
    assert!(t1.clear_history);
    assert!(!should_carry_prior_pinned_tab_refusal(
        t1.clear_history,
        t1.mode,
        gemini.last_turn_refused_pinned_tab(),
    ));

    let t1_policy = LlmTurnPolicy::new("close my github tab", vec![]);
    let t1_call = ToolCall {
        name: "browser_tab_control".to_string(),
        args: serde_json::json!({ "action": "close_tab", "query": "github" }),
    };
    let t1_res = ToolResult {
        name: "browser_tab_control".to_string(),
        args: t1_call.args.clone(),
        risk: RiskClass::Safe,
        ok: false,
        exec_ms: 5,
        summary: "Refused to close pinned tab.".to_string(),
        data: Some(serde_json::json!({ "code": "pinned_tab" })),
    };
    t1_policy.observe_tool_result(&t1_call, &t1_res);
    assert!(t1_policy.saw_pinned_tab_refusal());
    assert!(
        !t1_policy.is_any_untrusted_taint_active(),
        "pinned_tab refusal must not false-taint the turn"
    );
    gemini.set_prior_turn_refused_pinned_tab(t1_policy.saw_pinned_tab_refusal());
    session.commit_llm_turn_with_taint(
        &t1.thread_id,
        "close my github tab",
        "That tab is pinned. Do you want me to close it anyway?",
        t1_policy.is_any_untrusted_taint_active(),
    );

    // Turn 2: Short confirmation ("sure" / "ok" / "close it") in the same thread unlocks force_pinned=true.
    for short in ["sure", "ok", "close it"] {
        let t2 = session.prepare_llm_turn(short, &[]);
        assert_eq!(t2.mode, DiscourseMode::ContinueThread);
        assert!(!t2.clear_history);
        let carry = should_carry_prior_pinned_tab_refusal(
            t2.clear_history,
            t2.mode,
            gemini.last_turn_refused_pinned_tab(),
        );
        assert!(
            carry,
            "expected prior_turn_refused_pinned_tab for {short:?}"
        );
        let t2_policy = LlmTurnPolicy::new(short, vec![]).with_prior_turn_refused_pinned_tab(carry);
        let force_call = ToolCall {
            name: "browser_tab_control".to_string(),
            args: serde_json::json!({
                "action": "close_tab",
                "query": "github",
                "force_pinned": true
            }),
        };
        assert!(
            t2_policy.check_tool_call(&force_call).is_ok(),
            "Turn 2 {short:?} must unlock force_pinned=true after Turn 1 pinned_tab refusal"
        );
    }

    // NewTopic / explicit reset clears `last_turn_refused_pinned_tab` cleanly.
    assert!(!should_carry_prior_pinned_tab_refusal(
        false,
        DiscourseMode::JobFollowup,
        gemini.last_turn_refused_pinned_tab(),
    ));
    assert!(!should_carry_prior_pinned_tab_refusal(
        true,
        DiscourseMode::NewTopic,
        gemini.last_turn_refused_pinned_tab(),
    ));
    gemini.clear_history().await;
    assert!(!gemini.last_turn_refused_pinned_tab());

    let t3_policy = LlmTurnPolicy::new("sure", vec![])
        .with_prior_turn_refused_pinned_tab(gemini.last_turn_refused_pinned_tab());
    let force_call = ToolCall {
        name: "browser_tab_control".to_string(),
        args: serde_json::json!({ "action": "close_tab", "force_pinned": true }),
    };
    assert!(
        t3_policy.check_tool_call(&force_call).is_err(),
        "after NewTopic / clear_history, bare 'sure' must NOT unlock force_pinned=true"
    );
}

#[test]
fn cancelled_interruption_gate_and_privacy_session_redaction() {
    // PTT/Escape mid-stream interruption (`has_barge_in_capture = false`, no tools) MUST
    // still record interruption context whenever at least one sentence was heard.
    assert!(should_record_cancelled_interruption(
        false,
        false,
        "I checked your schedule."
    ));
    assert!(should_record_cancelled_interruption(true, false, ""));
    assert!(should_record_cancelled_interruption(false, true, ""));
    assert!(!should_record_cancelled_interruption(false, false, ""));

    // When `redact_sensitive_reply` is true, `SessionService` MUST receive
    // `PRIVACY_REDACTED_REPLY` rather than raw spoken partial text.
    let outcome = SpeakOutcome {
        latency_ttfa_ms: Some(120),
        sentences_spoken: 1,
        spoken_sentences: vec!["Should I copy secret-key-123?".to_string()],
        interrupted: true,
    };
    let streamed = Mutex::new("Should I copy secret-key-123?".to_string());
    let redacted = cancelled_barge_in_session_reply(true, Some(&outcome), &streamed);
    assert_eq!(redacted, PRIVACY_REDACTED_REPLY);
    assert!(!redacted.contains("secret-key-123"));

    let redacted_streamed = cancelled_barge_in_session_reply(true, None, &streamed);
    assert_eq!(redacted_streamed, PRIVACY_REDACTED_REPLY);

    let clean = cancelled_barge_in_session_reply(false, Some(&outcome), &streamed);
    assert_eq!(clean, "Should I copy secret-key-123?");
}

#[test]
fn wave3_daemon_sandbox_config_scrubs_custom_brain_api_key_env() {
    use orca::harness::sandbox::{collect_scrubbed_env_keys_for_harness, HarnessKind};
    use orca::types::BrainProviderKind;
    use std::ffi::OsStr;

    let mut cfg = Config::default();
    cfg.brain.provider = Some(BrainProviderKind::Anthropic);
    cfg.brain.api_key_env = Some("MY_CUSTOM_BRAIN_SECRET_KEY".to_string());

    let sandbox_cfg = build_daemon_sandbox_config(&cfg);
    assert!(sandbox_cfg.validate().is_ok());
    assert!(sandbox_cfg
        .extra_scrub_env_vars
        .iter()
        .any(|v| v == "MY_CUSTOM_BRAIN_SECRET_KEY"));

    for target in [
        None,
        Some(HarnessKind::Agy),
        Some(HarnessKind::Claude),
        Some(HarnessKind::Codex),
    ] {
        let scrubbed = collect_scrubbed_env_keys_for_harness(target, &sandbox_cfg);
        assert!(
            scrubbed
                .iter()
                .any(|k| k.as_os_str() == OsStr::new("MY_CUSTOM_BRAIN_SECRET_KEY")),
            "custom brain api_key_env must be scrubbed for target={target:?}"
        );
    }
}

#[test]
fn wave3_daemon_brain_with_fallback_resilient_on_malformed_config() {
    use orca::types::BrainProviderKind;

    let mut bad_cfg = Config::default();
    bad_cfg.brain.provider = Some(BrainProviderKind::OpenaiCompatible);
    bad_cfg.brain.base_url = Some("http://untrusted-remote.example/v1".to_string());

    let (provider, brain, init_err) = build_daemon_brain_with_fallback(&bad_cfg);
    assert!(
        init_err.is_some(),
        "malformed non-loopback http base_url must surface init error"
    );
    assert_eq!(provider.provider_id(), "gemini");
    assert!(!provider.is_configured());
    assert!(!brain.is_configured());
}

#[test]
fn brain_provider_display_name_maps_all_providers_including_openai_compatible() {
    assert_eq!(brain_provider_display_name("gemini"), "Gemini");
    assert_eq!(brain_provider_display_name("anthropic"), "Anthropic");
    assert_eq!(brain_provider_display_name("openai"), "OpenAI");
    assert_eq!(
        brain_provider_display_name("openai_compatible"),
        "OpenAI-compatible"
    );
    assert_eq!(brain_provider_display_name("unknown"), "Brain");
}

#[test]
fn register_daemon_scrubbed_env_vars_registers_custom_brain_and_agy_keys() {
    use orca::types::BrainProviderKind;
    use std::ffi::OsStr;

    let mut cfg = Config::default();
    cfg.brain.provider = Some(BrainProviderKind::OpenaiCompatible);
    cfg.brain.api_key_env = Some("CUSTOM_MAIN_BRAIN_KEY_TEST".to_string());
    cfg.jobs.agy_gemini_api_key_env = Some("CUSTOM_MAIN_AGY_KEY_TEST".to_string());

    register_daemon_scrubbed_env_vars(&cfg);

    let keys = orca::proc::collect_orca_scrubbed_env_keys();
    assert!(
        keys.iter()
            .any(|k| k.as_os_str() == OsStr::new("CUSTOM_MAIN_BRAIN_KEY_TEST")),
        "custom [brain].api_key_env must be registered globally with orca::proc"
    );
    assert!(
        keys.iter()
            .any(|k| k.as_os_str() == OsStr::new("CUSTOM_MAIN_AGY_KEY_TEST")),
        "custom [jobs].agy_gemini_api_key_env must be registered globally with orca::proc"
    );
}

#[tokio::test]
async fn live_brain_and_glow_swap_updates_runtime_proxy_ui_state_and_config_atomically() {
    use orca::brain::BrainProvider;
    use orca::config::load_config_read_only;

    let dir = std::env::temp_dir().join(format!("orca-main-live-swap-{}", Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let config_path = dir.join("config.toml");
    let ui_path = dir.join("ui_state.json");

    std::fs::write(
        &config_path,
        "# keep user comment\n[brain]\nprovider = \"gemini\"\nmodel = \"gemini-3.5-flash-lite\"\neffort = \"low\"\n\n[ui]\nglow_mode = \"pill\"\n",
    )
    .unwrap();

    let env = HashMap::from([
        ("GEMINI_API_KEY", "test-gem-key-do-not-leak".to_string()),
        ("ANTHROPIC_API_KEY", "test-ant-key-do-not-leak".to_string()),
    ]);
    let mut init_cfg =
        toml::from_str::<Config>(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
    let startup_brain_cfg = init_cfg.brain.clone();
    orca::config::apply_env_overrides(&mut init_cfg, |k| env.get(k).cloned());

    let (init_provider, init_orch) = build_brain_from_config(&init_cfg).unwrap();
    let brain_runtime = Arc::new(RwLock::new(BrainRuntime {
        provider: Arc::clone(&init_provider),
        orchestrator: Arc::clone(&init_orch),
    }));
    let provider_proxy = RuntimeBrainProviderProxy::new(Arc::clone(&brain_runtime));
    assert_eq!(provider_proxy.provider_id(), "gemini");
    assert!(provider_proxy.is_configured());
    let live_config = Arc::new(RwLock::new(Arc::new(init_cfg)));
    let snapshot_before_swap = Arc::clone(&*live_config.read().unwrap());
    let ui = UiStatePublisher::new_with_glow_mode(
        ui_path.clone(),
        UiPublisherInit {
            default_model_id: Some("gemini-3.5-flash-lite"),
            tts_engine: "noop",
            wake_enabled: false,
            wake_available: false,
            privacy_mode: false,
            glow_mode: GlowMode::Pill,
        },
        None,
    );
    let expiry_token = CancellationToken::new();
    let thread_expiry_cancel = Arc::new(Mutex::new(Some(expiry_token.clone())));
    let session = Arc::new(Mutex::new(SessionService::new(120)));
    session
        .lock()
        .unwrap()
        .commit_llm_turn("thread-before-swap", "hello", "hi there");
    assert_eq!(session.lock().unwrap().active_thread_turns(), 1);
    let last_file_results = Arc::new(Mutex::new(Some(RecentFileSearchContext {
        offer: None,
        invited: false,
        thread_id: "thread-before-swap".to_string(),
        query: "notes".to_string(),
        kind: None,
        total_count: 1,
        shown_count: 1,
        entries: Vec::new(),
        tool_call: ToolCall {
            name: "search_files".to_string(),
            args: serde_json::json!({ "query": "notes" }),
        },
        tool_result: ToolResult {
            name: "search_files".to_string(),
            args: serde_json::json!({ "query": "notes" }),
            risk: RiskClass::ReadOnly,
            ok: true,
            exec_ms: 5,
            summary: "found 1 file".to_string(),
            data: None,
        },
        recorded_at: Instant::now(),
        offered_at: orca::boottime::BootInstant::now(),
    })));
    ui.update_thread_state(1, Some("continue_thread"));

    // 0. Failed swap MUST leave existing session thread, file results, and UI thread state untouched.
    let pre_err = swap_brain_live_with_env(
        SwapBrainLiveCtx {
            on_change: &|| {},
            brain_runtime: &brain_runtime,
            live_config: &live_config,
            startup_brain_cfg: &startup_brain_cfg,
            startup_gemini_api_key: None,
            custom_startup_brain: None,
            config_path: &config_path,
            thread_expiry_cancel: &thread_expiry_cancel,
            session: &session,
            last_file_results: &last_file_results,
            ui: &ui,
        },
        "openai",
        "gpt-6-luna",
        |k| env.get(k).cloned(),
    )
    .await;
    assert!(matches!(pre_err, IpcResponse::Error { .. }));
    assert_eq!(session.lock().unwrap().active_thread_turns(), 1);
    assert!(last_file_results.lock().unwrap().is_some());
    assert!(!expiry_token.is_cancelled());
    assert_eq!(ui.snapshot().active_thread_turns, 1);

    // 1. Live swap from Gemini -> Anthropic Haiku succeeds, persists, updates UI + single
    //    brain_runtime lock (observed live by RuntimeBrainProviderProxy), clears cross-provider
    //    effort, and resets in-memory thread/session state.
    let resp = swap_brain_live_with_env(
        SwapBrainLiveCtx {
            on_change: &|| {},
            brain_runtime: &brain_runtime,
            live_config: &live_config,
            startup_brain_cfg: &startup_brain_cfg,
            startup_gemini_api_key: None,
            custom_startup_brain: None,
            config_path: &config_path,
            thread_expiry_cancel: &thread_expiry_cancel,
            session: &session,
            last_file_results: &last_file_results,
            ui: &ui,
        },
        "anthropic",
        "claude-haiku-5-5",
        |k| env.get(k).cloned(),
    )
    .await;
    match resp {
        IpcResponse::BrainStatus {
            provider,
            model,
            label,
            configured,
            options,
        } => {
            assert_eq!(provider, "anthropic");
            assert_eq!(model, "claude-haiku-5-5");
            assert_eq!(label, "Claude Haiku 5.5");
            assert!(configured);
            assert_eq!(options.len(), 6);
            assert!(options[0].available); // Gemini
            assert!(options[1].available); // Haiku
            assert!(options[2].available); // Sonnet
            assert!(!options[3].available); // OpenAI key missing
        }
        other => panic!("expected BrainStatus, got {other:?}"),
    }

    // Single brain_runtime lock + RuntimeBrainProviderProxy (used by ActionExecutor), UI, and
    // copy-on-write live_config snapshot all updated atomically.
    assert_eq!(
        brain_runtime.read().unwrap().provider.provider_id(),
        "anthropic"
    );
    assert_eq!(
        brain_runtime.read().unwrap().provider.model_id(),
        "claude-haiku-5-5"
    );
    assert_eq!(provider_proxy.provider_id(), "anthropic");
    assert!(provider_proxy.is_configured());
    assert_eq!(live_config.read().unwrap().brain.effort, None);
    // Earlier Arc<Config> snapshot remains immutable for any in-flight turn.
    assert_eq!(
        snapshot_before_swap.effective_brain_provider(),
        BrainProviderKind::Gemini
    );

    // In-memory SessionService thread, expiry timer, cached file search context, and UI thread
    // state are all reset to stay in sync with the fresh BrainOrchestrator history.
    assert_eq!(session.lock().unwrap().active_thread_turns(), 0);
    assert!(last_file_results.lock().unwrap().is_none());
    assert!(expiry_token.is_cancelled());
    assert!(thread_expiry_cancel.lock().unwrap().is_none());

    let snap = ui.snapshot();
    assert_eq!(snap.brain_provider.as_deref(), Some("anthropic"));
    assert_eq!(snap.brain_model.as_deref(), Some("claude-haiku-5-5"));
    assert_eq!(snap.brain_label.as_deref(), Some("Claude Haiku 5.5"));
    assert_eq!(snap.runtime_mode_label, "Hybrid · Claude Haiku 5.5");
    assert_eq!(snap.model_id.as_deref(), Some("claude-haiku-5-5"));
    assert_eq!(snap.brain_options.len(), 6);
    assert_eq!(snap.active_thread_turns, 0);
    assert_eq!(snap.discourse_mode, None);

    let disk_cfg = load_config_read_only(Some(&config_path)).unwrap();
    assert_eq!(
        disk_cfg.effective_brain_provider(),
        BrainProviderKind::Anthropic
    );
    assert_eq!(disk_cfg.effective_brain_model(), "claude-haiku-5-5");
    assert_eq!(disk_cfg.brain.effort, None);

    // Zero API keys ever written to ui_state.json or config.toml!
    ui.flush();
    let ui_disk = std::fs::read_to_string(&ui_path).unwrap();
    let cfg_disk = std::fs::read_to_string(&config_path).unwrap();
    assert!(!ui_disk.contains("test-gem-key-do-not-leak"));
    assert!(!ui_disk.contains("test-ant-key-do-not-leak"));
    assert!(!cfg_disk.contains("test-gem-key-do-not-leak"));
    assert!(!cfg_disk.contains("test-ant-key-do-not-leak"));
    assert!(cfg_disk.contains("# keep user comment"));

    // 2. Switching to OpenAI (missing OPENAI_API_KEY) returns clean Error WITHOUT mutating active brain!
    let err_resp = swap_brain_live_with_env(
        SwapBrainLiveCtx {
            on_change: &|| {},
            brain_runtime: &brain_runtime,
            live_config: &live_config,
            startup_brain_cfg: &startup_brain_cfg,
            startup_gemini_api_key: None,
            custom_startup_brain: None,
            config_path: &config_path,
            thread_expiry_cancel: &thread_expiry_cancel,
            session: &session,
            last_file_results: &last_file_results,
            ui: &ui,
        },
        "openai",
        "gpt-6-luna",
        |k| env.get(k).cloned(),
    )
    .await;
    assert!(matches!(
        err_resp,
        IpcResponse::Error { ref message } if message.contains("OPENAI_API_KEY")
    ));
    assert_eq!(
        brain_runtime.read().unwrap().provider.provider_id(),
        "anthropic"
    );
    assert_eq!(provider_proxy.provider_id(), "anthropic");
    assert_eq!(
        load_config_read_only(Some(&config_path))
            .unwrap()
            .effective_brain_provider(),
        BrainProviderKind::Anthropic
    );

    // 3. Invalid provider / unsafe model fail closed.
    let bad_prov = swap_brain_live_with_env(
        SwapBrainLiveCtx {
            on_change: &|| {},
            brain_runtime: &brain_runtime,
            live_config: &live_config,
            startup_brain_cfg: &startup_brain_cfg,
            startup_gemini_api_key: None,
            custom_startup_brain: None,
            config_path: &config_path,
            thread_expiry_cancel: &thread_expiry_cancel,
            session: &session,
            last_file_results: &last_file_results,
            ui: &ui,
        },
        "bad_provider",
        "claude-haiku-5-5",
        |k| env.get(k).cloned(),
    )
    .await;
    assert!(matches!(bad_prov, IpcResponse::Error { .. }));

    let bad_model = swap_brain_live_with_env(
        SwapBrainLiveCtx {
            on_change: &|| {},
            brain_runtime: &brain_runtime,
            live_config: &live_config,
            startup_brain_cfg: &startup_brain_cfg,
            startup_gemini_api_key: None,
            custom_startup_brain: None,
            config_path: &config_path,
            thread_expiry_cancel: &thread_expiry_cancel,
            session: &session,
            last_file_results: &last_file_results,
            ui: &ui,
        },
        "anthropic",
        "bad model\nname",
        |k| env.get(k).cloned(),
    )
    .await;
    assert!(matches!(bad_model, IpcResponse::Error { .. }));

    // 4. Live glow mode swap updates UI, live_config, and config.toml cleanly.
    let glow_resp = swap_glow_mode_live(&live_config, &config_path, &ui, GlowMode::Edge).await;
    assert!(matches!(
        glow_resp,
        IpcResponse::GlowStatus {
            mode: GlowMode::Edge
        }
    ));
    assert_eq!(ui.snapshot().glow_mode, GlowMode::Edge);
    assert_eq!(live_config.read().unwrap().ui.glow_mode, GlowMode::Edge);
    assert_eq!(
        load_config_read_only(Some(&config_path))
            .unwrap()
            .ui
            .glow_mode,
        GlowMode::Edge
    );

    // 5. `build_brain_options` exposes all curated presets in stable order.
    let default_opts = build_brain_options(&Config::default());
    assert_eq!(default_opts.len(), 6);
    assert_eq!(
        default_opts
            .iter()
            .map(|o| (o.provider.as_str(), o.model.as_str()))
            .collect::<Vec<_>>(),
        vec![
            ("gemini", "gemini-3.5-flash-lite"),
            ("anthropic", "claude-haiku-5-5"),
            ("anthropic", "claude-sonnet-5-5"),
            ("openai", "gpt-6-luna"),
            ("gemini", "gemini-helium"),
            ("gemini", "gemini-3.8-flash"),
        ]
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn live_runtime_mode_swap_enforces_zero_cloud_in_local_mode_and_persists_atomically() {
    use std::sync::atomic::AtomicU8;

    use orca::brain::{build_brain_for_runtime_mode, BrainProvider};
    use orca::config::load_config_read_only;
    use orca::decisions::{
        AuxiliaryDecisionGate, BrowserStepDecisionInput, DecisionError, TurnGate, TurnGateInput,
    };
    use orca::types::RuntimeMode;

    let dir = std::env::temp_dir().join(format!("orca-main-rt-swap-{}", Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let config_path = dir.join("config.toml");
    let ui_path = dir.join("ui_state.json");

    std::fs::write(
        &config_path,
        "# preserve runtime swap comment\n[brain]\nprovider = \"anthropic\"\nmodel = \"claude-sonnet-5-5\"\n\n[runtime]\nmode = \"hybrid\"\nlocal_base_url = \"http://127.0.0.1:11434/v1\"\nlocal_model = \"ollama/qwen3:8b\"\n",
    )
    .unwrap();

    let env_with_gem = HashMap::from([
        ("GEMINI_API_KEY", "test-gem-secret-no-leak".to_string()),
        ("ANTHROPIC_API_KEY", "test-ant-secret-no-leak".to_string()),
    ]);
    let env_no_gem = HashMap::from([("ANTHROPIC_API_KEY", "test-ant-secret-no-leak".to_string())]);

    let mut init_cfg =
        toml::from_str::<Config>(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
    let startup_brain_cfg = init_cfg.brain.clone();
    orca::config::apply_env_overrides(&mut init_cfg, |k| env_with_gem.get(k).cloned());

    let (init_provider, init_orch) = build_brain_for_runtime_mode(&init_cfg).unwrap();
    assert_eq!(init_provider.provider_id(), "anthropic");
    let brain_runtime = Arc::new(RwLock::new(BrainRuntime {
        provider: Arc::clone(&init_provider),
        orchestrator: Arc::clone(&init_orch),
    }));
    let provider_proxy = RuntimeBrainProviderProxy::new(Arc::clone(&brain_runtime));
    let runtime_mode_atomic = Arc::new(AtomicU8::new(RuntimeMode::Hybrid.to_u8()));
    let live_config = Arc::new(RwLock::new(Arc::new(init_cfg)));

    // Wrap a configured DecisionClient behind RuntimeModeDecisionGate.
    let raw_decisions = Arc::new(
        DecisionClient::new(
            orca::types::DecisionsConfig {
                enabled: true,
                ..Default::default()
            },
            Some("test-gem-secret-no-leak".to_string()),
        )
        .unwrap(),
    );
    let gated_decisions =
        RuntimeModeDecisionGate::new(raw_decisions, Arc::clone(&runtime_mode_atomic));
    assert!(TurnGate::is_available(&gated_decisions));
    assert!(AuxiliaryDecisionGate::is_available(&gated_decisions));

    let ui = UiStatePublisher::new_with_glow_mode(
        ui_path.clone(),
        UiPublisherInit {
            default_model_id: Some("claude-sonnet-5-5"),
            tts_engine: "noop",
            wake_enabled: false,
            wake_available: false,
            privacy_mode: false,
            glow_mode: GlowMode::Pill,
        },
        None,
    );
    let thread_expiry_cancel = Arc::new(Mutex::new(None));
    let session = Arc::new(Mutex::new(SessionService::new(120)));
    session
        .lock()
        .unwrap()
        .commit_llm_turn("thread-hybrid", "hello", "hi");
    assert_eq!(session.lock().unwrap().active_thread_turns(), 1);
    let last_file_results = Arc::new(Mutex::new(None));

    // 1. Switch Hybrid -> Local: swaps BrainRuntime to loopback OpenAiCompatProvider, resets thread,
    //    disables RuntimeModeDecisionGate (TurnGate + AuxiliaryDecisionGate), persists [runtime].mode,
    //    and updates ui_state.json cleanly.
    let local_resp = swap_runtime_mode_live_with_env(
        SwapRuntimeModeLiveCtx {
            on_change: &|| {},
            brain_runtime: &brain_runtime,
            live_config: &live_config,
            runtime_mode: &runtime_mode_atomic,
            startup_brain_cfg: &startup_brain_cfg,
            startup_gemini_api_key: None,
            custom_startup_brain: None,
            config_path: &config_path,
            thread_expiry_cancel: &thread_expiry_cancel,
            session: &session,
            last_file_results: &last_file_results,
            ui: &ui,
        },
        RuntimeMode::Local,
        |k| env_with_gem.get(k).cloned(),
    )
    .await;
    match local_resp {
        IpcResponse::ModeStatus {
            mode,
            label,
            local_available,
            cloud_live_available,
            continuing_jobs,
        } => {
            assert!(continuing_jobs.is_empty());
            assert_eq!(mode, RuntimeMode::Local);
            assert_eq!(label, "Local · Ollama");
            assert!(local_available);
            assert!(cloud_live_available);
        }
        other => panic!("expected ModeStatus(Local), got {other:?}"),
    }

    assert_eq!(provider_proxy.provider_id(), "openai_compatible");
    assert!(provider_proxy.capabilities().is_local);
    assert!(!provider_proxy.capabilities().native_web_search);
    assert!(!provider_proxy.capabilities().vision);
    assert_eq!(session.lock().unwrap().active_thread_turns(), 0);
    assert_eq!(
        load_config_read_only(Some(&config_path))
            .unwrap()
            .runtime
            .mode,
        RuntimeMode::Local
    );
    let snap_local = ui.snapshot();
    assert_eq!(snap_local.runtime_mode, RuntimeMode::Local);
    assert_eq!(snap_local.runtime_mode_label, "Local · Ollama");
    assert!(snap_local.local_available);
    assert!(snap_local.cloud_live_available);

    // DecisionClient MUST be completely skipped/short-circuited in Local mode!
    assert!(!TurnGate::is_available(&gated_decisions));
    assert!(!AuxiliaryDecisionGate::is_available(&gated_decisions));
    let cancel = CancellationToken::new();
    let turn_err = gated_decisions
        .evaluate_turn_cancellable(
            &TurnGateInput {
                utterance: "turn volume up".to_string(),
                include_discourse: false,
                prior_topic: None,
                prior_assistant_question: None,
                active_jobs: Vec::new(),
            },
            &cancel,
        )
        .await
        .unwrap_err();
    assert!(matches!(turn_err, DecisionError::Disabled));
    let browser_err = gated_decisions
        .evaluate_browser_step(
            &BrowserStepDecisionInput {
                goal: "click login".to_string(),
                page_url: "https://example.com".to_string(),
                page_title: "Example".to_string(),
                page_text: "hello".to_string(),
                elements: Vec::new(),
                recent_actions: Vec::new(),
                click_targets: std::collections::BTreeMap::new(),
                type_text_targets: std::collections::BTreeMap::new(),
                select_targets: std::collections::BTreeMap::new(),
                can_scroll_up: false,
                can_scroll_down: false,
                can_scroll_top: false,
                can_scroll_bottom: false,
                viewport_scroll_pct: None,
                viewport_at_top: None,
                viewport_at_bottom: None,
                screenshot_b64: None,
                screenshot_mime_type: None,
            },
            &cancel,
        )
        .await
        .unwrap_err();
    assert!(matches!(browser_err, DecisionError::Disabled));
    let ss_err = gated_decisions
        .evaluate_screenshot_safety("AAAA", "image/png", "click", &cancel)
        .await
        .unwrap_err();
    assert!(matches!(ss_err, DecisionError::Disabled));
    let crash_err = gated_decisions
        .evaluate_crash("app", "/usr/bin/app", "SIGSEGV", "bt", &cancel)
        .await
        .unwrap_err();
    assert!(matches!(crash_err, DecisionError::Disabled));

    // Attempting to swap to a cloud brain while in Local mode MUST fail closed!
    let blocked_brain = swap_brain_live_with_env(
        SwapBrainLiveCtx {
            on_change: &|| {},
            brain_runtime: &brain_runtime,
            live_config: &live_config,
            startup_brain_cfg: &startup_brain_cfg,
            startup_gemini_api_key: None,
            custom_startup_brain: None,
            config_path: &config_path,
            thread_expiry_cancel: &thread_expiry_cancel,
            session: &session,
            last_file_results: &last_file_results,
            ui: &ui,
        },
        "anthropic",
        "claude-haiku-5-5",
        |k| env_with_gem.get(k).cloned(),
    )
    .await;
    assert!(
        matches!(blocked_brain, IpcResponse::Error { ref message } if message.contains("Local mode"))
    );
    assert_eq!(provider_proxy.provider_id(), "openai_compatible");

    // 2. Attempting Cloud mode when GEMINI_API_KEY is absent fails cleanly without mutating state.
    {
        let mut cfg_w = live_config.write().unwrap();
        let mut no_key_cfg = (**cfg_w).clone();
        no_key_cfg.gemini.api_key = None;
        *cfg_w = Arc::new(no_key_cfg);
    }
    let cloud_err = swap_runtime_mode_live_with_env(
        SwapRuntimeModeLiveCtx {
            on_change: &|| {},
            brain_runtime: &brain_runtime,
            live_config: &live_config,
            runtime_mode: &runtime_mode_atomic,
            startup_brain_cfg: &startup_brain_cfg,
            startup_gemini_api_key: None,
            custom_startup_brain: None,
            config_path: &config_path,
            thread_expiry_cancel: &thread_expiry_cancel,
            session: &session,
            last_file_results: &last_file_results,
            ui: &ui,
        },
        RuntimeMode::Cloud,
        |k| env_no_gem.get(k).cloned(),
    )
    .await;
    assert!(
        matches!(cloud_err, IpcResponse::Error { ref message } if message.contains("GEMINI_API_KEY"))
    );
    assert_eq!(live_config.read().unwrap().runtime.mode, RuntimeMode::Local);

    // 3. Switch Local -> Hybrid restores configured Anthropic brain and re-enables DecisionGate!
    let hybrid_resp = swap_runtime_mode_live_with_env(
        SwapRuntimeModeLiveCtx {
            on_change: &|| {},
            brain_runtime: &brain_runtime,
            live_config: &live_config,
            runtime_mode: &runtime_mode_atomic,
            startup_brain_cfg: &startup_brain_cfg,
            startup_gemini_api_key: None,
            custom_startup_brain: None,
            config_path: &config_path,
            thread_expiry_cancel: &thread_expiry_cancel,
            session: &session,
            last_file_results: &last_file_results,
            ui: &ui,
        },
        RuntimeMode::Hybrid,
        |k| env_with_gem.get(k).cloned(),
    )
    .await;
    match hybrid_resp {
        IpcResponse::ModeStatus { mode, label, .. } => {
            assert_eq!(mode, RuntimeMode::Hybrid);
            assert_eq!(label, "Hybrid · Claude Sonnet 5.5");
        }
        other => panic!("expected ModeStatus(Hybrid), got {other:?}"),
    }
    assert_eq!(provider_proxy.provider_id(), "anthropic");
    assert_eq!(
        brain_runtime.read().unwrap().provider.model_id(),
        "claude-sonnet-5-5"
    );
    assert!(TurnGate::is_available(&gated_decisions));
    assert!(AuxiliaryDecisionGate::is_available(&gated_decisions));

    // 4. Switch Hybrid -> Cloud with GEMINI_API_KEY succeeds and preserves active thread when brain didn't change.
    session
        .lock()
        .unwrap()
        .commit_llm_turn("thread-keep", "hi", "hello");
    let cloud_resp = swap_runtime_mode_live_with_env(
        SwapRuntimeModeLiveCtx {
            on_change: &|| {},
            brain_runtime: &brain_runtime,
            live_config: &live_config,
            runtime_mode: &runtime_mode_atomic,
            startup_brain_cfg: &startup_brain_cfg,
            startup_gemini_api_key: None,
            custom_startup_brain: None,
            config_path: &config_path,
            thread_expiry_cancel: &thread_expiry_cancel,
            session: &session,
            last_file_results: &last_file_results,
            ui: &ui,
        },
        RuntimeMode::Cloud,
        |k| env_with_gem.get(k).cloned(),
    )
    .await;
    match cloud_resp {
        IpcResponse::ModeStatus { mode, label, .. } => {
            assert_eq!(mode, RuntimeMode::Cloud);
            assert_eq!(label, "Cloud · Gemini 4 Live");
        }
        other => panic!("expected ModeStatus(Cloud), got {other:?}"),
    }
    assert_eq!(session.lock().unwrap().active_thread_turns(), 1);
    assert_eq!(ui.snapshot().runtime_mode, RuntimeMode::Cloud);
    assert_eq!(ui.snapshot().runtime_mode_label, "Cloud · Gemini 4 Live");
    assert_eq!(
        load_config_read_only(Some(&config_path))
            .unwrap()
            .runtime
            .mode,
        RuntimeMode::Cloud
    );
    let raw_cfg = std::fs::read_to_string(&config_path).unwrap();
    assert!(raw_cfg.contains("# preserve runtime swap comment"));
    assert!(!raw_cfg.contains("test-gem-secret-no-leak"));
    assert!(!raw_cfg.contains("test-ant-secret-no-leak"));

    let _ = std::fs::remove_dir_all(&dir);
}
