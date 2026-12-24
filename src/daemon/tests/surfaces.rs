use super::*;

#[test]
fn coalesced_job_announcement_formats_single_multi_and_suppresses_stale_tts() {
    let now = Instant::now();
    let fresh_done = PendingJobAnnouncement {
        job_id: "job-1".to_string(),
        title: "Count Rust files".to_string(),
        status: JobStatus::Completed,
        enqueued_at: now,
    };
    let single_done = format_coalesced_announcement(
        std::slice::from_ref(&fresh_done),
        now,
        STALE_ANNOUNCEMENT_WINDOW,
    )
    .unwrap();
    assert!(single_done.speak);
    assert_eq!(single_done.status, JobStatus::Completed);
    assert!(single_done.message.contains("Count Rust files"));
    assert!(single_done.message.contains("results are ready"));

    let fresh_fail = PendingJobAnnouncement {
        job_id: "job-2".to_string(),
        title: "Fix tests".to_string(),
        status: JobStatus::Failed,
        enqueued_at: now,
    };
    let single_fail = format_coalesced_announcement(
        std::slice::from_ref(&fresh_fail),
        now,
        STALE_ANNOUNCEMENT_WINDOW,
    )
    .unwrap();
    assert!(single_fail.speak);
    assert_eq!(single_fail.status, JobStatus::Failed);
    assert!(single_fail.message.contains("ran into an issue"));

    let multi_mixed = format_coalesced_announcement(
        &[fresh_done.clone(), fresh_fail.clone()],
        now,
        STALE_ANNOUNCEMENT_WINDOW,
    )
    .unwrap();
    assert!(multi_mixed.speak);
    assert_eq!(multi_mixed.job_id, "job-2");
    assert!(multi_mixed
        .message
        .contains("2 background tasks finished — one ran into an issue"));

    // Stale announcements (>120s queued) suppress spoken TTS while still returning pill payload.
    let stale = format_coalesced_announcement(
        &[fresh_done],
        now + Duration::from_secs(180),
        STALE_ANNOUNCEMENT_WINDOW,
    )
    .unwrap();
    assert!(!stale.speak);
}

#[tokio::test]
async fn announcement_queue_waits_for_active_turn_gate_and_coalesces_without_clobbering() {
    let turn_gate = Arc::new(AsyncMutex::new(()));
    let queue = AnnouncementQueue::new();
    let delivered = Arc::new(Mutex::new(Vec::<CoalescedAnnouncement>::new()));

    let gate_worker = Arc::clone(&turn_gate);
    let q_worker = Arc::clone(&queue);
    let d_worker = Arc::clone(&delivered);
    let shutdown = CancellationToken::new();
    let sd_worker = shutdown.clone();

    let worker = tokio::spawn(async move {
        loop {
            if !q_worker.has_pending() {
                tokio::select! {
                    _ = sd_worker.cancelled() => break,
                    _ = q_worker.notify.notified() => {}
                }
            }
            if sd_worker.is_cancelled() {
                break;
            }
            let _guard = tokio::select! {
                _ = sd_worker.cancelled() => break,
                g = gate_worker.lock() => g,
            };
            let items = q_worker.drain();
            if let Some(c) =
                format_coalesced_announcement(&items, Instant::now(), STALE_ANNOUNCEMENT_WINDOW)
            {
                d_worker.lock().unwrap().push(c);
            }
        }
    });

    // Hold turn_gate to simulate an active voice turn in flight.
    let active_turn_guard = turn_gate.lock().await;
    queue.push(PendingJobAnnouncement {
        job_id: "job-a".to_string(),
        title: "First task".to_string(),
        status: JobStatus::Completed,
        enqueued_at: Instant::now(),
    });
    queue.push(PendingJobAnnouncement {
        job_id: "job-b".to_string(),
        title: "Second task".to_string(),
        status: JobStatus::Completed,
        enqueued_at: Instant::now(),
    });

    tokio::time::sleep(Duration::from_millis(40)).await;
    // MUST NOT have announced while active turn holds turn_gate!
    assert!(delivered.lock().unwrap().is_empty());

    // Release active turn -> worker drains and coalesces both into 1 calm announcement.
    drop(active_turn_guard);
    tokio::time::sleep(Duration::from_millis(50)).await;
    shutdown.cancel();
    worker.await.unwrap();

    let got = delivered.lock().unwrap();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].job_id, "job-b");
    assert!(got[0].message.contains("2 background tasks finished"));
}

#[test]
fn m5_open_workdir_card_confinement_enforces_allowed_workdirs() {
    let root = std::env::temp_dir().join(format!("orca-m5-wd-{}", uuid::Uuid::new_v4()));
    let home = root.join("home");
    let work_root = home.join("Work");
    let project = work_root.join("demo_repo");
    let outside = home.join("Outside");
    let ssh_dir = home.join(".ssh");
    std::fs::create_dir_all(&project).unwrap();
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::create_dir_all(&ssh_dir).unwrap();

    let allowed = vec![work_root.clone()];

    // Allowed repo inside ~/Work succeeds and canonicalizes cleanly.
    let ok = validate_open_workdir_path(&project.display().to_string(), &allowed, &home)
        .expect("project inside allowed_workdirs should validate");
    assert_eq!(ok, std::fs::canonicalize(&project).unwrap());

    // Disallowed directories, hard-denied paths, and traversal attempts MUST fail closed!
    for bad in [
        "/etc".to_string(),
        ssh_dir.display().to_string(),
        outside.display().to_string(),
        format!("{}/../Outside", project.display()),
        "".to_string(),
    ] {
        assert!(
            validate_open_workdir_path(&bad, &allowed, &home).is_err(),
            "OpenWorkdirCard confinement MUST reject '{bad}'"
        );
    }

    #[cfg(unix)]
    {
        let escape_link = work_root.join("escape_link");
        std::os::unix::fs::symlink(&outside, &escape_link).unwrap();
        assert!(
            validate_open_workdir_path(&escape_link.display().to_string(), &allowed, &home)
                .is_err(),
            "OpenWorkdirCard confinement MUST reject symlink escaping allowed_workdirs"
        );
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn m5_a2ui_auto_card_generation_and_privacy_mode_suppression() {
    use serde_json::json;
    let home = PathBuf::from("/home/orca");

    // 1. Git status produces an OpenWorkdirCard confined under ~/Work/<project> (including nested repos via project_rel_path!).
    let git_res = ToolResult {
        name: "system_inspect".to_string(),
        args: json!({ "probe": "git_status", "project": "clients/acme" }),
        risk: RiskClass::ReadOnly,
        ok: true,
        exec_ms: 8,
        summary: "acme (main) has 1 modified path.".to_string(),
        data: Some(json!({
            "probe": "git_status",
            "project": "acme",
            "project_rel_path": "clients/acme",
            "output": "<untrusted_local_content probe=\"git_status\">## main\n M src/main.rs</untrusted_local_content>"
        })),
    };
    let (git_card, git_payload, _) =
        build_a2ui_card_for_tool_result(&git_res, "acme has 1 modified file.", false, &home)
            .expect("git_status card");
    assert_eq!(git_card.category, "info_card");
    assert_eq!(
        git_payload,
        SurfacePayload::OpenWorkdirCard {
            workdir: "/home/orca/Work/clients/acme".to_string()
        }
    );
    // Finding #2: ALL system_inspect probes MUST be suppressed in privacy_mode!
    assert!(
        build_a2ui_card_for_tool_result(&git_res, "acme has 1 modified file.", true, &home)
            .is_none(),
        "system_inspect git_status card MUST be suppressed in privacy_mode"
    );
    for probe in [
        "top_processes",
        "listening_ports",
        "git_log",
        "failed_services",
        "recent_files",
    ] {
        let probe_res = ToolResult {
            name: "system_inspect".to_string(),
            args: json!({ "probe": probe }),
            risk: RiskClass::ReadOnly,
            ok: true,
            exec_ms: 5,
            summary: "inspect".to_string(),
            data: Some(json!({ "probe": probe })),
        };
        assert!(
            build_a2ui_card_for_tool_result(&probe_res, "inspect", true, &home).is_none(),
            "system_inspect probe '{probe}' MUST be suppressed in privacy_mode"
        );
    }
    // Traversal in project_rel_path is rejected safely (falls back to InfoCard with no workdir).
    let bad_git_res = ToolResult {
        name: "system_inspect".to_string(),
        args: json!({ "probe": "git_status" }),
        risk: RiskClass::ReadOnly,
        ok: true,
        exec_ms: 4,
        summary: "ok".to_string(),
        data: Some(json!({
            "probe": "git_status",
            "project": "..",
            "project_rel_path": "../.ssh",
            "output": "## main"
        })),
    };
    let (_, bad_git_payload, _) =
        build_a2ui_card_for_tool_result(&bad_git_res, "ok", false, &home).unwrap();
    assert_eq!(bad_git_payload, SurfacePayload::InfoCard);

    // Finding #2: ui_state::turn_uses_sensitive_grounding covers system_inspect & get_job_details!
    for sensitive_tool in [
        "system_inspect",
        "get_job_details",
        "memory_save",
        "memory_list",
    ] {
        let turn = TurnRecord {
            id: "t-1".into(),
            ts_utc: "2026-11-30T00:00:00Z".into(),
            session_id: "s-1".into(),
            trigger_mode: TriggerMode::Ptt,
            wake_score: None,
            transcript_raw: "check".into(),
            audio_duration_ms: None,
            active_window_class: None,
            active_window_title: None,
            active_workspace: None,
            open_apps: vec![],
            route: RouteKind::Brain,
            matched_rule: None,
            model_id: None,
            thinking_level: None,
            prompt_tokens: None,
            completion_tokens: None,
            tool_calls: vec![ToolResult {
                name: sensitive_tool.into(),
                args: json!({}),
                risk: RiskClass::ReadOnly,
                ok: true,
                exec_ms: 1,
                summary: "ok".into(),
                data: None,
            }],
            reply_text: Some("SECRET".into()),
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
        assert!(
            orca::ui_state::turn_uses_sensitive_grounding(&turn),
            "{sensitive_tool} must be treated as sensitive grounding"
        );
    }

    // 2. Usage metrics produces UsageMetrics card.
    let usage_report = build_usage_report_with_privacy(
        &orca::ledger::RawUsageSnapshot::default(),
        "Today",
        Some(1),
        &UsagePricing::default(),
        false,
    );
    let usage_res = ToolResult {
        name: "get_usage_metrics".to_string(),
        args: json!({ "window": "today" }),
        risk: RiskClass::ReadOnly,
        ok: true,
        exec_ms: 3,
        summary: "0 turns today.".to_string(),
        data: Some(serde_json::to_value(&usage_report).unwrap()),
    };
    let (usage_card, usage_payload, _) =
        build_a2ui_card_for_tool_result(&usage_res, "0 turns today.", false, &home)
            .expect("usage card");
    assert_eq!(usage_card.category, "usage_metrics");
    assert_eq!(usage_payload, SurfacePayload::UsageMetrics);

    // 3. Monitor & Audio quick-control cards.
    let mon_res = ToolResult {
        name: "monitor_control".to_string(),
        args: json!({ "action": "list" }),
        risk: RiskClass::Safe,
        ok: true,
        exec_ms: 4,
        summary: "2 monitors".to_string(),
        data: Some(json!({
            "monitors": [
                { "name": "eDP-1", "width": 3024, "height": 1964, "x": 0, "y": 0, "scale": 2.0, "focused": true, "disabled": false, "mirror_of": null }
            ]
        })),
    };
    let (mon_card, mon_payload, _) =
        build_a2ui_card_for_tool_result(&mon_res, "1 monitor.", false, &home).unwrap();
    assert_eq!(mon_card.category, "quick_control");
    assert_eq!(mon_payload, SurfacePayload::MonitorQuickControl);

    let audio_res = ToolResult {
        name: "audio_device".to_string(),
        args: json!({ "action": "list" }),
        risk: RiskClass::Safe,
        ok: true,
        exec_ms: 4,
        summary: "2 outputs".to_string(),
        data: Some(json!({
            "outputs": [
                { "node_id": "42", "name": "alsa_output.speakers", "description": "Speakers", "is_default": true },
                { "node_id": "43", "name": "alsa_output.platform-sound.HiFi__RawSpeakers__sink", "description": "RawSpeakers", "is_default": false },
                { "node_id": "44", "name": "bad;sink$name", "description": "Injected", "is_default": false },
                { "node_id": "abc", "name": "alsa_output.valid", "description": "Non-numeric node", "is_default": false },
                { "node_id": "55", "name": "bluez_output.airpods", "description": "AirPods", "is_default": false }
            ]
        })),
    };
    let (audio_card, audio_payload, _) =
        build_a2ui_card_for_tool_result(&audio_res, "2 outputs.", false, &home).unwrap();
    assert_eq!(audio_card.category, "quick_control");
    assert!(
        matches!(audio_payload, SurfacePayload::AudioQuickControl { ref sinks } if sinks.len() == 2)
    );
    // Finding #5: RawSpeakers, unsafe PipeWire chars, and non-numeric node_id MUST be rejected!
    assert!(is_valid_audio_sink_target("42", "alsa_output.speakers"));
    assert!(!is_valid_audio_sink_target(
        "43",
        "alsa_output.platform-sound.HiFi__RawSpeakers__sink"
    ));
    assert!(!is_valid_audio_sink_target("44", "bad;sink name"));
    assert!(!is_valid_audio_sink_target("abc", "alsa_output.speakers"));

    // Finding #4: Timer Done info GlanceCard renders label + Dismiss cleanly (never empty timer list).
    let done_card = build_timer_done_surface("Boil pasta").expect("timer done card");
    assert_eq!(done_card.category, "info_card");
    assert_eq!(done_card.title, "Timer Done");
    assert!(serde_json::to_string(&done_card)
        .unwrap()
        .contains("Boil pasta"));
    assert!(serde_json::to_string(&done_card)
        .unwrap()
        .contains("\"dismiss\""));

    // Finding #10: "all" and "all timers" both match cancel-all helper.
    assert!(is_cancel_all_timers_target(Some("all")));
    assert!(is_cancel_all_timers_target(Some("ALL TIMERS")));
    assert!(is_cancel_all_timers_target(Some("  all timers  ")));
    assert!(!is_cancel_all_timers_target(Some("tea")));
    assert!(!is_cancel_all_timers_target(None));

    // 4. Sensitive cards (`web_search`, `screen_inspect`, `browser_read_page`, `write_clipboard`,
    //    etc.) require privacy mode off. Memory must never enter either snapshot.
    let sensitive_cases = [
        ToolResult {
            name: "web_search".into(),
            args: json!({ "query": "Rust 1.87" }),
            risk: RiskClass::ReadOnly,
            ok: true,
            exec_ms: 100,
            summary: "Rust 1.87".into(),
            data: Some(
                json!({ "query": "Rust 1.87", "result": "Rust 1.87 released.", "sources": [{ "domain": "rust-lang.org" }] }),
            ),
        },
        ToolResult {
            name: "screen_inspect".into(),
            args: json!({ "target": "active_window" }),
            risk: RiskClass::ReadOnly,
            ok: true,
            exec_ms: 200,
            summary: "Compile error".into(),
            data: Some(json!({ "target": "active_window", "analysis": "error[E0382]" })),
        },
        ToolResult {
            name: "browser_read_page".into(),
            args: json!({}),
            risk: RiskClass::ReadOnly,
            ok: true,
            exec_ms: 50,
            summary: "Read page".into(),
            data: Some(json!({ "origin": "https://example.com", "content": "Hello page" })),
        },
        ToolResult {
            name: "write_clipboard".into(),
            args: json!({ "text": "cargo test --offline" }),
            risk: RiskClass::Safe,
            ok: true,
            exec_ms: 5,
            summary: "Copied".into(),
            data: Some(json!({ "copied": true, "bytes": 20 })),
        },
        ToolResult {
            name: "memory_list".into(),
            args: json!({}),
            risk: RiskClass::ReadOnly,
            ok: true,
            exec_ms: 2,
            summary: "1 memory".into(),
            data: Some(json!({
                "items": [{
                    "id": "mem-1",
                    "ts_utc": "2026-11-30T00:00:00Z",
                    "updated_ts_utc": "2026-11-30T00:00:00Z",
                    "category": "preference",
                    "content": "Prefer Rust",
                    "pinned": true
                }]
            })),
        },
    ];

    for case in &sensitive_cases {
        if case.name == "memory_list" {
            for name in [
                "memory_list",
                "memory_save",
                "memory_forget",
                "memory_recall",
            ] {
                let mut result = case.clone();
                result.name = name.into();
                for privacy in [false, true] {
                    assert!(
                        build_a2ui_card_for_tool_result(&result, "private", privacy, &home)
                            .is_none()
                    );
                }
            }
            continue;
        }
        assert!(
            build_a2ui_card_for_tool_result(case, "Safe reply text", false, &home).is_some(),
            "expected card for '{}' when privacy_mode=false",
            case.name
        );
        assert!(
            build_a2ui_card_for_tool_result(case, "Safe reply text", true, &home).is_none(),
            "MUST suppress card for '{}' when privacy_mode=true",
            case.name
        );
    }
}

#[tokio::test]
async fn m5_local_routine_loader_and_dry_run_executor_and_timers() {
    let root = std::env::temp_dir().join(format!("orca-m5-rt-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let routines_file = root.join("routines.toml");
    std::fs::write(
        &routines_file,
        r#"
[[routines]]
name = "focus_mode"
triggers = ["focus mode", "deep work"]
reply = "Focus mode ready."

[[routines.steps]]
tool = "dnd_toggle"
args = {}

[[routines.steps]]
tool = "brightness_adjust"
args = { value = "70%" }
"#,
    )
    .unwrap();

    let cache: Mutex<(Option<SystemTime>, RoutineStore)> =
        Mutex::new((None, RoutineStore::empty()));
    let store = load_routines_from_disk(&routines_file, &cache);
    let norm = normalize_routine_phrase(strip_wake_prefix("Hey Orca, Focus Mode!"));
    let matched = store.match_trigger(&norm).expect("routine should match");
    assert_eq!(matched.name, "focus_mode");

    let dry = ActionExecutor::new(false).with_dry_run(true);
    let (reply, results) = execute_validated_routine(matched, &dry).await.unwrap();
    assert_eq!(reply, "Focus mode ready.");
    let cancel = CancellationToken::new();
    cancel.cancel();
    let (cancelled, steps) = execute_routine_cancellable(matched, &dry, &cancel)
        .await
        .unwrap();
    assert!(steps.is_empty());
    assert_eq!(cancelled, "Cancelled.");
    assert_eq!(results.len(), 2);
    assert!(results.iter().all(|r| r.ok));

    // Finding #7: Atomic pre-validation rejects malformed step 2 BEFORE running step 1!
    let bad_routine = VoiceRoutine {
        name: "bad_step_routine".to_string(),
        triggers: vec!["bad step".to_string()],
        steps: vec![
            orca::memory::RoutineStep {
                tool: "dnd_toggle".to_string(),
                args: serde_json::json!({}),
            },
            orca::memory::RoutineStep {
                tool: "brightness_adjust".to_string(),
                args: serde_json::json!({ "value": "not-a-percent" }),
            },
        ],
        reply: None,
    };
    let err = execute_validated_routine(&bad_routine, &dry)
        .await
        .expect_err("malformed routine step 2 MUST fail atomically before running step 1");
    assert!(err.contains("step 2"), "unexpected error: {err}");

    // Finding #7: Replacing routines.toml with a symlink MUST clear cached RoutineStore!
    #[cfg(unix)]
    {
        let target_file = root.join("external_routines.toml");
        std::fs::copy(&routines_file, &target_file).unwrap();
        std::fs::remove_file(&routines_file).unwrap();
        std::os::unix::fs::symlink(&target_file, &routines_file).unwrap();
        let after_symlink = load_routines_from_disk(&routines_file, &cache);
        assert!(
            after_symlink.routines().is_empty(),
            "symlink routines.toml MUST clear cached routines instead of serving stale cache"
        );
    }

    // Verify GlanceCard + usage_summary surface integration with timers & memories.
    let ui_path = root.join("ui_state.json");
    let ui = UiStatePublisher::new(
        ui_path,
        Some("gemini-3.5-flash-lite"),
        "noop",
        false,
        false,
        false,
        None,
    );
    let ledger = Ledger::open_in_memory().unwrap();
    let timers = TimerManager::new();
    let (tx, _rx) = mpsc::channel(64);
    let t = timers.start_timer(60, "tea", tx).unwrap();
    refresh_usage_summary_for(&ledger, &timers, &ui, &UsagePricing::default(), false);
    assert_eq!(ui.snapshot().usage_summary.unwrap().active_timers, 1);

    let surfaces = SurfaceRegistry::new();
    let rows = active_timers_to_surface_rows(&timers.list_timers());
    let card = build_timers_surface(&rows).unwrap();
    surfaces
        .register_response_surface_with_key(
            card.clone(),
            timer_list_payload(&rows),
            Some("category:timer".to_string()),
            true,
        )
        .unwrap();
    sync_surfaces_to_ui(&surfaces, &ui);
    assert_eq!(
        ui.snapshot()
            .active_glance
            .as_ref()
            .map(|g| g.surface_id.as_str()),
        Some(card.surface_id.as_str())
    );

    let consumed = surfaces
        .consume_action(&card.surface_id, "cancel_0", &card.nonce)
        .unwrap();
    match consumed.payload {
        SurfacePayload::TimerList { timer_ids } => {
            assert_eq!(timer_ids, vec![t.id.clone()]);
            assert!(timers.cancel_timer(Some(&timer_ids[0])).is_ok());
        }
        other => panic!("unexpected payload: {other:?}"),
    }
    refresh_usage_summary_for(&ledger, &timers, &ui, &UsagePricing::default(), false);
    assert_eq!(ui.snapshot().usage_summary.unwrap().active_timers, 0);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn v021_surface_row_helpers_preserve_counts_beyond_eight_and_timer_done_subtitle() {
    let timers: Vec<ActiveTimer> = (1..=10)
        .map(|i| ActiveTimer {
            id: format!("tmr-{i}"),
            label: format!("Timer {i}"),
            duration_secs: 300,
            remaining_secs: 120,
            progress_pct: 60,
            started_at_utc: "2026-12-01T12:00:00Z".to_string(),
            expires_at_utc: "2026-12-01T12:05:00Z".to_string(),
        })
        .collect();
    let timer_rows = active_timers_to_surface_rows(&timers);
    assert_eq!(timer_rows.len(), 10);
    let timer_surface = build_timers_surface(&timer_rows).expect("timers surface");
    let timer_json = serde_json::to_string(&timer_surface).unwrap();
    assert!(timer_json.contains("Showing 8 of 10 active timers."));
    assert_eq!(timer_surface.subtitle.as_deref(), Some("10 active timers"));
    assert!(matches!(
        timer_list_payload(&timer_rows),
        SurfacePayload::TimerList { timer_ids } if timer_ids.len() == 8
    ));

    // Retain compatibility checks for the standalone legacy renderer.
    let mem_rows: Vec<_> = (1..=11)
        .map(|i| orca::a2ui::MemorySurfaceRow {
            id: format!("mem-{i}"),
            category: "general".into(),
            content: format!("Sample {i}"),
            created_label: Some("2026-12-01".to_string()),
        })
        .collect();
    assert_eq!(mem_rows.len(), 11);
    let mem_surface = build_memory_list_surface(&mem_rows).expect("memory list surface");
    let mem_json = serde_json::to_string(&mem_surface).unwrap();
    assert!(mem_json.contains("Showing 8 of 11 saved memories."));
    assert_eq!(mem_surface.subtitle.as_deref(), Some("11 saved memories"));
    assert!(matches!(
        memory_list_payload(&mem_rows),
        SurfacePayload::MemoryList { memory_ids } if memory_ids.len() == 8
    ));

    let done_last = build_timer_done_surface_with_remaining("Tea", 0).unwrap();
    assert_eq!(done_last.title, "Timer Done");
    assert_eq!(done_last.subtitle.as_deref(), Some("Countdown finished"));

    let done_with_one = build_timer_done_surface_with_remaining("Tea", 1).unwrap();
    assert_eq!(
        done_with_one.subtitle.as_deref(),
        Some("Countdown finished · 1 timer still running")
    );

    let done_with_two = build_timer_done_surface_with_remaining("Tea", 2).unwrap();
    assert_eq!(
        done_with_two.subtitle.as_deref(),
        Some("Countdown finished · 2 timers still running")
    );
}

#[tokio::test]
async fn v021_routine_run_privacy_and_taint_propagation_end_to_end() {
    use serde_json::json;

    // 1. Safe routine stays untouched even in privacy_mode.
    let safe_step = ToolResult {
        name: "audio_volume".to_string(),
        args: json!({ "action": "set", "percent": 40 }),
        risk: RiskClass::Safe,
        ok: true,
        exec_ms: 4,
        summary: "Volume set to 40%.".to_string(),
        data: Some(json!({ "percent": 40 })),
    };
    let (safe_reply, safe_steps) = propagate_routine_privacy_and_taint(
        "focus",
        "Focus mode enabled.".to_string(),
        vec![safe_step],
        true,
    );
    assert_eq!(safe_reply, "Focus mode enabled.");
    assert!(!is_privacy_sensitive_tool_result(&safe_steps[0]));
    assert!(!tool_result_is_tainting(&safe_steps[0]));

    // 2. Sensitive + tainting failing step propagates taint_untrusted and redacts in privacy_mode.
    let bt_fail = ToolResult {
        name: "bluetooth_control".to_string(),
        args: json!({ "action": "status" }),
        risk: RiskClass::Safe,
        ok: false,
        exec_ms: 8,
        summary: "Failed to connect to SecretHeadset 11:22:33:44:55:66".to_string(),
        data: Some(json!({ "device": "SecretHeadset" })),
    };
    let (unredacted_reply, unredacted_steps) = propagate_routine_privacy_and_taint(
        "bt_check",
        "Ran bt_check, but bluetooth_control failed: SecretHeadset.".to_string(),
        vec![bt_fail.clone()],
        false,
    );
    assert!(unredacted_reply.contains("SecretHeadset"));
    assert_eq!(
        unredacted_steps[0]
            .data
            .as_ref()
            .and_then(|d| d.get("taint_untrusted")),
        Some(&json!(true))
    );
    assert_eq!(
        unredacted_steps[0]
            .data
            .as_ref()
            .and_then(|d| d.get("redacted")),
        None
    );

    let (redacted_reply, redacted_steps) = propagate_routine_privacy_and_taint(
        "bt_check",
        "Ran bt_check, but bluetooth_control failed: SecretHeadset.".to_string(),
        vec![bt_fail],
        true,
    );
    assert!(!redacted_reply.contains("SecretHeadset"));
    assert!(!redacted_reply.contains("11:22:33"));
    assert!(redacted_reply.contains("redacted in privacy mode"));
    assert_eq!(
        redacted_steps[0]
            .data
            .as_ref()
            .and_then(|d| d.get("taint_untrusted")),
        Some(&json!(true))
    );
    assert_eq!(
        redacted_steps[0]
            .data
            .as_ref()
            .and_then(|d| d.get("redacted")),
        Some(&json!(true))
    );
    assert!(is_privacy_sensitive_tool_result(&redacted_steps[0]));

    // 3. End-to-end DaemonAssistantBridge + ActionExecutor("routine_run") + LlmTurnPolicy.
    let tmp_dir = std::env::temp_dir().join(format!("orca-v021-routine-{}", Uuid::new_v4()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let routines_path = tmp_dir.join("routines.toml");
    std::fs::write(
        &routines_path,
        r#"
[[routines]]
name = "bt_status_check"
triggers = ["check bluetooth status"]
reply = "Checked headset SecretName."

[[routines.steps]]
tool = "bluetooth_control"
args = { action = "status" }
"#,
    )
    .unwrap();
    let ledger = Ledger::open(&tmp_dir.join("ledger.db")).unwrap();
    let (timer_fire_tx, _timer_fire_rx) = mpsc::channel(64);
    let ui = UiStatePublisher::new(
        tmp_dir.join("ui_state.json"),
        None,
        "noop",
        false,
        false,
        true,
        Some(&ledger),
    );
    let bridge = Arc::new(DaemonAssistantBridge {
        ledger,
        usage_pricing: UsagePricing::default(),
        privacy_mode: true,
        timers: TimerManager::new(),
        timer_fire_tx,
        routines_path,
        routines_cache: Arc::new(Mutex::new((None, RoutineStore::empty()))),
        routine_actions: ActionExecutor::new(false).with_dry_run(true),
        ui,
        embedder: Arc::new(orca::embed::HashMockEmbedder::unavailable(32)),
        max_embedded_memories: 100,
        embed_sync_queue: Arc::new(EmbedSyncQueue::default()),
        shutdown: CancellationToken::new(),
        shutdown_cancel: Arc::new(AtomicBool::new(false)),
    });
    let exec = ActionExecutor::new(false)
        .with_memory_privacy_mode(true)
        .with_assistant_backend(bridge);
    let policy = LlmTurnPolicy::new("run check bluetooth status", vec![]);
    let call = ToolCall {
        name: "routine_run".to_string(),
        args: json!({ "name": "bt_status_check" }),
    };
    let res = exec
        .execute_with_policy(&call, ToolOrigin::Llm, Some(&policy))
        .await;
    assert!(res.ok);
    assert!(!res.summary.contains("SecretName"));
    assert!(is_privacy_sensitive_tool_result(&res));
    assert_eq!(
        res.data.as_ref().and_then(|d| d.get("taint_untrusted")),
        Some(&json!(true))
    );
    assert_eq!(
        res.data.as_ref().and_then(|d| d.get("redacted")),
        Some(&json!(true))
    );
    assert!(policy.is_any_untrusted_taint_active());
    let ledger_res = redact_tool_result_for_ledger(&res);
    assert!(is_privacy_sensitive_tool_result(&ledger_res));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn wave3_refresh_usage_summary_uses_config_pricing_overrides_and_cache_telemetry() {
    use orca::metrics::ModelPricing;

    let root = std::env::temp_dir().join(format!("orca-w3-pricing-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let ui = UiStatePublisher::new(
        root.join("ui_state.json"),
        Some("claude-haiku-5-5"),
        "noop",
        false,
        false,
        false,
        None,
    );
    let ledger = Ledger::open_in_memory().unwrap();
    let timers = TimerManager::new();

    let rec = TurnRecord {
        id: "turn-cache-pricing-1".to_string(),
        ts_utc: Utc::now().to_rfc3339(),
        session_id: "sess-w3".to_string(),
        trigger_mode: TriggerMode::CliText,
        wake_score: None,
        transcript_raw: "what is the latest news".to_string(),
        audio_duration_ms: None,
        active_window_class: None,
        active_window_title: None,
        active_workspace: None,
        open_apps: Vec::new(),
        route: RouteKind::Brain,
        matched_rule: None,
        model_id: Some("custom-voice-model".to_string()),
        thinking_level: None,
        prompt_tokens: Some(1_000_000),
        completion_tokens: Some(0),
        tool_calls: Vec::new(),
        reply_text: Some("Here is a summary.".to_string()),
        error_text: None,
        latency_asr_ms: None,
        latency_route_ms: Some(100),
        latency_exec_ms: Some(10),
        latency_ttfa_ms: Some(150),
        latency_total_ms: Some(200),
        barge_in_interrupted: false,
        user_feedback: None,
        correction_note: None,
        thread_id: None,
        discourse_mode: None,
        decision_json: None,
        decision_ms: None,
    };
    ledger
        .insert_turn_with_cache(
            &rec,
            true,
            TurnCacheUsage {
                cache_read_tokens: Some(500_000),
                cache_creation_tokens: Some(100_000),
                web_search_requests: Some(2),
            },
        )
        .unwrap();

    let mut custom_pricing = UsagePricing::default();
    custom_pricing.pricing_overrides.insert(
        "custom-voice-model".to_string(),
        ModelPricing {
            input_per_1m: 10.0,
            output_per_1m: 20.0,
            cache_read_per_1m: 1.0,
            cache_write_per_1m: 12.0,
            input_excludes_cache: false,
            web_search_per_call_usd: 0.05,
        },
    );
    // Uncached input = 1_000_000 - 600_000 = 400_000 -> $4.00
    // Cache read     = 500_000 @ $1.00/1M             -> $0.50
    // Cache write    = 100_000 @ $12.00/1M            -> $1.20
    // Web searches   = 2 @ $0.05                      -> $0.10
    // Expected total = $5.80
    refresh_usage_summary_for(&ledger, &timers, &ui, &custom_pricing, false);
    let summary = ui
        .snapshot()
        .usage_summary
        .expect("usage_summary populated");
    assert!(
        (summary.today_est_cost_usd - 5.80).abs() < 1e-6,
        "expected config-overridden cost $5.80, got {}",
        summary.today_est_cost_usd
    );

    let _ = std::fs::remove_dir_all(&root);
}
