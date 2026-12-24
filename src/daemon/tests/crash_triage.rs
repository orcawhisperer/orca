use super::*;

async fn spawn_mock_crash_decisions_server(
    status_line: &'static str,
    body: String,
) -> (String, Arc<AtomicUsize>, CancellationToken) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_bg = Arc::clone(&hits);
    let stop = CancellationToken::new();
    let stop_bg = stop.clone();

    tokio::spawn(async move {
        loop {
            tokio::select! {
                biased;
                _ = stop_bg.cancelled() => break,
                accepted = listener.accept() => {
                    let Ok((mut stream, _)) = accepted else { break; };
                    hits_bg.fetch_add(1, Ordering::SeqCst);
                    let response = format!(
                        "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    tokio::spawn(async move {
                        let mut buf = [0u8; 4096];
                        let _ = tokio::time::timeout(
                            Duration::from_millis(200),
                            stream.read(&mut buf),
                        )
                        .await;
                        let _ = stream.write_all(response.as_bytes()).await;
                        let _ = stream.shutdown().await;
                    });
                }
            }
        }
    });

    (format!("http://{addr}/v1beta/decisions"), hits, stop)
}

fn collect_surface_badges(surface: &orca::a2ui::A2UiSurface) -> Vec<(String, Option<String>)> {
    fn walk(comp: &orca::a2ui::A2UiComponent, out: &mut Vec<(String, Option<String>)>) {
        match comp {
            orca::a2ui::A2UiComponent::Badge { label, tone } => {
                out.push((label.clone(), tone.clone()));
            }
            orca::a2ui::A2UiComponent::Card { children, .. }
            | orca::a2ui::A2UiComponent::Column { children, .. }
            | orca::a2ui::A2UiComponent::Row { children, .. } => {
                for ch in children {
                    walk(ch, out);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    for c in &surface.components {
        walk(c, &mut out);
    }
    out
}

#[tokio::test]
async fn crash_triage_decision_scoring_suppresses_noise_surfaces_high_severity_and_fails_open() {
    let root = std::env::temp_dir().join(format!("orca-crash-score-{}", uuid::Uuid::new_v4()));
    let ui_path = root.join("orca").join("ui_state.json");
    let ui = UiStatePublisher::new(
        ui_path,
        Some("gemini-3.5-flash-lite"),
        "noop",
        false,
        false,
        false,
        None,
    );
    let surfaces = Arc::new(SurfaceRegistry::new());
    let shutdown = CancellationToken::new();

    // (a) Noisy crash verdict (`should_suppress() == true`) -> suppressed with 0 drawer cards
    //     and cooldown recorded so repeating the same binary spends 0 extra API calls!
    let noise_body = serde_json::json!({
        "answers": {
            "is_user_actionable": { "noul": 0.08, "confidence": 0.90 },
            "should_interrupt": { "noul": 0.12, "confidence": 0.91 },
            "severity": {
                "score": 0.3,
                "legend": ["low", "medium", "high", "critical"],
                "probabilities": [0.80, 0.15, 0.04, 0.01],
                "confidence": 0.88
            },
            "likely_category": {
                "choice": "transient_signal",
                "probabilities": { "transient_signal": 0.90, "other": 0.10 },
                "confidence": 0.90
            }
        }
    })
    .to_string();
    let (noise_url, noise_hits, noise_stop) =
        spawn_mock_crash_decisions_server("HTTP/1.1 200 OK", noise_body).await;
    let noise_client = DecisionClient::with_base_url(
        orca::types::DecisionsConfig {
            enabled: true,
            ..Default::default()
        },
        Some("test-key-noise".to_string()),
        noise_url,
    )
    .unwrap();
    let tracker = CrashTriageTracker::with_limits(true, 300, 3);

    // Self-process gate spends 0 API calls.
    let (self_resp, _) = ingest_crash_notification_with_fetcher(
        CrashTriageEnv {
            crash_triage: &tracker,
            aux_decisions: &noise_client,
            surfaces: &surfaces,
            ui: &ui,
            shutdown: &shutdown,
            ledger: None,
        },
        CrashNoticeInput {
            pid: 100,
            comm: "orcad",
            exe: "/usr/bin/orcad",
            signal: "SIGSEGV",
        },
        |_| async { panic!("gated self-process must not fetch coredump excerpt") },
    )
    .await;
    assert!(matches!(self_resp, IpcResponse::Ok { .. }));
    assert_eq!(noise_hits.load(Ordering::SeqCst), 0);

    let (resp_noise, deferred_noise) = ingest_crash_notification_with_fetcher(
        CrashTriageEnv {
            crash_triage: &tracker,
            aux_decisions: &noise_client,
            surfaces: &surfaces,
            ui: &ui,
            shutdown: &shutdown,
            ledger: None,
        },
        CrashNoticeInput {
            pid: 4242,
            comm: "bg-helper",
            exe: "/usr/lib/bg-helper",
            signal: "SIGTERM",
        },
        |_| async { "PID: 4242 (bg-helper) normal shutdown".to_string() },
    )
    .await;
    assert!(!deferred_noise);
    match resp_noise {
        IpcResponse::Ok { message } => assert!(
            message.contains("Suppressed"),
            "expected suppression message, got: {message}"
        ),
        other => panic!("expected Ok suppression response, got {other:?}"),
    }
    assert_eq!(noise_hits.load(Ordering::SeqCst), 1);
    assert!(surfaces.snapshot().1.is_empty());
    assert!(ui.snapshot().drawer_surfaces.is_empty());

    // Repeat crash for same noisy binary hits cooldown -> 0 additional API calls!
    let (resp_cd, _) = ingest_crash_notification_with_fetcher(
        CrashTriageEnv {
            crash_triage: &tracker,
            aux_decisions: &noise_client,
            surfaces: &surfaces,
            ui: &ui,
            shutdown: &shutdown,
            ledger: None,
        },
        CrashNoticeInput {
            pid: 4243,
            comm: "bg-helper",
            exe: "/usr/lib/bg-helper",
            signal: "SIGTERM",
        },
        |_| async { panic!("cooldown-gated crash must not fetch excerpt or call API") },
    )
    .await;
    assert!(matches!(resp_cd, IpcResponse::Ok { ref message } if message.contains("cooldown")));
    assert_eq!(noise_hits.load(Ordering::SeqCst), 1);
    noise_stop.cancel();

    // (b) High-severity crash verdict -> surfaces drawer card with severity/category badges & risk="high".
    let high_body = serde_json::json!({
        "answers": {
            "is_user_actionable": { "noul": 0.95, "confidence": 0.93 },
            "should_interrupt": { "noul": 0.91, "confidence": 0.92 },
            "severity": {
                "score": 2.8,
                "legend": ["low", "medium", "high", "critical"],
                "probabilities": [0.01, 0.04, 0.15, 0.80],
                "confidence": 0.89
            },
            "likely_category": {
                "choice": "driver_or_kernel",
                "probabilities": { "driver_or_kernel": 0.84, "app_bug": 0.16 },
                "confidence": 0.84
            }
        }
    })
    .to_string();
    let (high_url, high_hits, high_stop) =
        spawn_mock_crash_decisions_server("HTTP/1.1 200 OK", high_body).await;
    let high_client = DecisionClient::with_base_url(
        orca::types::DecisionsConfig {
            enabled: true,
            ..Default::default()
        },
        Some("test-key-high".to_string()),
        high_url,
    )
    .unwrap();

    let (resp_high, deferred_high) = ingest_crash_notification_with_fetcher(
        CrashTriageEnv {
            crash_triage: &tracker,
            aux_decisions: &high_client,
            surfaces: &surfaces,
            ui: &ui,
            shutdown: &shutdown,
            ledger: None,
        },
        CrashNoticeInput {
            pid: 5150,
            comm: "Hyprland",
            exe: "/usr/bin/Hyprland",
            signal: "SIGSEGV",
        },
        |_| async { "#0 drm_atomic_commit() in libdrm.so".to_string() },
    )
    .await;
    assert!(!deferred_high);
    assert!(matches!(resp_high, IpcResponse::Ok { .. }));
    assert_eq!(high_hits.load(Ordering::SeqCst), 1);

    let drawer = ui.snapshot().drawer_surfaces;
    assert_eq!(drawer.len(), 1);
    let high_card = &drawer[0];
    assert_eq!(high_card.category, "crash_triage");
    assert_eq!(high_card.risk.as_deref(), Some("high"));
    let badges = collect_surface_badges(high_card);
    assert!(
        badges
            .iter()
            .any(|(l, t)| l == "critical" && t.as_deref() == Some("error")),
        "expected critical severity badge, got {badges:?}"
    );
    assert!(
        badges
            .iter()
            .any(|(l, t)| l == "driver_or_kernel" && t.as_deref() == Some("accent")),
        "expected category badge, got {badges:?}"
    );
    high_stop.cancel();

    // (c) Fail-open error (HTTP 500) -> still surfaces baseline crash card (`risk = "low"`).
    let (err_url, err_hits, err_stop) = spawn_mock_crash_decisions_server(
        "HTTP/1.1 500 Internal Server Error",
        r#"{"error":{"code":500,"message":"backend down"}}"#.to_string(),
    )
    .await;
    let err_client = DecisionClient::with_base_url(
        orca::types::DecisionsConfig {
            enabled: true,
            ..Default::default()
        },
        Some("test-key-err".to_string()),
        err_url,
    )
    .unwrap();

    let (resp_err, deferred_err) = ingest_crash_notification_with_fetcher(
        CrashTriageEnv {
            crash_triage: &tracker,
            aux_decisions: &err_client,
            surfaces: &surfaces,
            ui: &ui,
            shutdown: &shutdown,
            ledger: None,
        },
        CrashNoticeInput {
            pid: 6262,
            comm: "foot",
            exe: "/usr/bin/foot",
            signal: "SIGABRT",
        },
        |_| async { "assertion failed".to_string() },
    )
    .await;
    assert!(!deferred_err);
    assert!(matches!(resp_err, IpcResponse::Ok { .. }));
    assert_eq!(err_hits.load(Ordering::SeqCst), 1);

    let drawer_after = ui.snapshot().drawer_surfaces;
    assert_eq!(drawer_after.len(), 2);
    let baseline_card = drawer_after
        .iter()
        .find(|c| c.title.contains("foot"))
        .expect("baseline crash card must surface on fail-open error");
    assert_eq!(baseline_card.risk.as_deref(), Some("low"));
    let baseline_badges = collect_surface_badges(baseline_card);
    assert_eq!(baseline_badges.len(), 2);
    assert_eq!(baseline_badges[0].0, "SIGABRT");
    assert_eq!(baseline_badges[1].0, "PID 6262");
    err_stop.cancel();

    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn crash_triage_concurrent_in_flight_cap_and_drawer_full_rollback() {
    let root = std::env::temp_dir().join(format!("orca-crash-race-{}", uuid::Uuid::new_v4()));
    let ui_path = root.join("orca").join("ui_state.json");
    let ui = UiStatePublisher::new(
        ui_path,
        Some("gemini-3.5-flash-lite"),
        "noop",
        false,
        false,
        false,
        None,
    );
    let surfaces = Arc::new(SurfaceRegistry::new());
    let shutdown = CancellationToken::new();

    // 1. Saturated drawer (6 `job_diff` cards): MUST reject with deferred=true, spend 0 API calls,
    //    and NOT record a cooldown so the exact same binary surfaces once a slot frees up!
    for i in 0..A2UI_MAX_DRAWER_SURFACES {
        let diff = build_job_diff_surface(
            &format!("job-{i}"),
            &format!("Job {i}"),
            "agy",
            "1 file changed",
            None,
            None,
            Utc::now().timestamp_millis(),
        );
        surfaces
            .register(
                diff,
                SurfacePayload::JobDiff {
                    review_id: String::new(),
                    job_id: format!("job-{i}"),
                },
                Some(format!("job_diff:job-{i}")),
            )
            .unwrap();
    }

    let high_body = serde_json::json!({
        "answers": {
            "is_user_actionable": { "noul": 0.90, "confidence": 0.90 },
            "should_interrupt": { "noul": 0.85, "confidence": 0.88 },
            "severity": {
                "score": 2.2,
                "legend": ["low", "medium", "high", "critical"],
                "probabilities": [0.02, 0.08, 0.70, 0.20],
                "confidence": 0.85
            },
            "likely_category": {
                "choice": "app_bug",
                "probabilities": { "app_bug": 0.85, "other": 0.15 },
                "confidence": 0.85
            }
        }
    })
    .to_string();
    let (url, hits, stop) = spawn_mock_crash_decisions_server("HTTP/1.1 200 OK", high_body).await;
    let client = DecisionClient::with_base_url(
        orca::types::DecisionsConfig {
            enabled: true,
            ..Default::default()
        },
        Some("test-key-race".to_string()),
        url,
    )
    .unwrap();
    let tracker = Arc::new(CrashTriageTracker::with_limits(true, 300, 2));

    let (_resp_sat, deferred_sat) = ingest_crash_notification_with_fetcher(
        CrashTriageEnv {
            crash_triage: &tracker,
            aux_decisions: &client,
            surfaces: &surfaces,
            ui: &ui,
            shutdown: &shutdown,
            ledger: None,
        },
        CrashNoticeInput {
            pid: 7001,
            comm: "sat-app",
            exe: "/usr/bin/sat-app",
            signal: "SIGSEGV",
        },
        |_| async { panic!("drawer-saturated crash must spend 0 excerpt/API calls") },
    )
    .await;
    assert!(deferred_sat, "saturated drawer must return deferred=true");
    assert_eq!(hits.load(Ordering::SeqCst), 0);
    assert_eq!(tracker.in_flight(), 0);

    // Free 1 slot -> now simulate mid-flight DrawerFull race: while `sat-app` is awaiting
    // fetch_excerpt, a 6th `job_diff` card arrives so `surfaces.register` returns DrawerFull.
    assert!(surfaces.remove_by_dedup_key("job_diff:job-0"));
    let surfaces_for_race = Arc::clone(&surfaces);
    let (resp_race, deferred_race) = ingest_crash_notification_with_fetcher(
        CrashTriageEnv {
            crash_triage: &tracker,
            aux_decisions: &client,
            surfaces: &surfaces,
            ui: &ui,
            shutdown: &shutdown,
            ledger: None,
        },
        CrashNoticeInput {
            pid: 7001,
            comm: "sat-app",
            exe: "/usr/bin/sat-app",
            signal: "SIGSEGV",
        },
        move |_| {
            let s = Arc::clone(&surfaces_for_race);
            async move {
                let diff = build_job_diff_surface(
                    "job-0-readded",
                    "Job 0 readded",
                    "agy",
                    "1 file changed",
                    None,
                    None,
                    Utc::now().timestamp_millis(),
                );
                s.register(
                    diff,
                    SurfacePayload::JobDiff {
                        review_id: String::new(),
                        job_id: "job-0-readded".to_string(),
                    },
                    Some("job_diff:job-0-readded".to_string()),
                )
                .unwrap();
                "stack trace".to_string()
            }
        },
    )
    .await;
    assert!(deferred_race, "DrawerFull must return deferred=true");
    assert!(matches!(resp_race, IpcResponse::Error { .. }));
    assert_eq!(tracker.in_flight(), 0);

    // Now free a slot again and retry the EXACT SAME binary immediately: because `permit.rollback()`
    // restored cooldown on DrawerFull, it MUST NOT hit CooldownActive and MUST surface cleanly!
    assert!(surfaces.remove_by_dedup_key("job_diff:job-0-readded"));
    let (resp_retry, deferred_retry) = ingest_crash_notification_with_fetcher(
        CrashTriageEnv {
            crash_triage: &tracker,
            aux_decisions: &client,
            surfaces: &surfaces,
            ui: &ui,
            shutdown: &shutdown,
            ledger: None,
        },
        CrashNoticeInput {
            pid: 7001,
            comm: "sat-app",
            exe: "/usr/bin/sat-app",
            signal: "SIGSEGV",
        },
        |_| async { "stack trace".to_string() },
    )
    .await;
    assert!(!deferred_retry);
    assert!(matches!(resp_retry, IpcResponse::Ok { ref message } if message.contains("Surfaced")));
    assert_eq!(tracker.in_flight(), 0);
    assert_eq!(surfaces.pending_drawer_count_by_category("crash_triage"), 1);

    // 2. Concurrent distinct crashes capped by atomic `in_flight` permit reservation:
    //    Clear drawer, max_pending = 2; hold 2 evaluations in-flight simultaneously and verify
    //    a 3rd concurrent crash is immediately gated (`deferred = true`, 0 API calls).
    let surfaces2 = Arc::new(SurfaceRegistry::new());
    let tracker2 = Arc::new(CrashTriageTracker::with_limits(true, 300, 2));
    let entered = Arc::new(AtomicUsize::new(0));
    let release = Arc::new(Notify::new());
    let hits_before = hits.load(Ordering::SeqCst);

    let t1 = Arc::clone(&tracker2);
    let c1 = client.clone();
    let s1 = Arc::clone(&surfaces2);
    let u1 = Arc::clone(&ui);
    let sd1 = shutdown.clone();
    let e1 = Arc::clone(&entered);
    let r1 = Arc::clone(&release);
    let h1 = tokio::spawn(async move {
        ingest_crash_notification_with_fetcher(
            CrashTriageEnv {
                crash_triage: &t1,
                aux_decisions: &c1,
                surfaces: &s1,
                ui: &u1,
                shutdown: &sd1,
                ledger: None,
            },
            CrashNoticeInput {
                pid: 8001,
                comm: "conc-a",
                exe: "/usr/bin/conc-a",
                signal: "SIGSEGV",
            },
            move |_| async move {
                e1.fetch_add(1, Ordering::SeqCst);
                r1.notified().await;
                "trace a".to_string()
            },
        )
        .await
    });

    let t2 = Arc::clone(&tracker2);
    let c2 = client.clone();
    let s2 = Arc::clone(&surfaces2);
    let u2 = Arc::clone(&ui);
    let sd2 = shutdown.clone();
    let e2 = Arc::clone(&entered);
    let r2 = Arc::clone(&release);
    let h2 = tokio::spawn(async move {
        ingest_crash_notification_with_fetcher(
            CrashTriageEnv {
                crash_triage: &t2,
                aux_decisions: &c2,
                surfaces: &s2,
                ui: &u2,
                shutdown: &sd2,
                ledger: None,
            },
            CrashNoticeInput {
                pid: 8002,
                comm: "conc-b",
                exe: "/usr/bin/conc-b",
                signal: "SIGABRT",
            },
            move |_| async move {
                e2.fetch_add(1, Ordering::SeqCst);
                r2.notified().await;
                "trace b".to_string()
            },
        )
        .await
    });

    // Wait until both concurrent tasks hold their in-flight permits.
    for _ in 0..50 {
        if entered.load(Ordering::SeqCst) == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(tracker2.in_flight(), 2);

    // 3rd concurrent crash MUST be gated immediately without calling fetch_excerpt or Decisions API!
    let (_resp3, deferred3) = ingest_crash_notification_with_fetcher(
        CrashTriageEnv {
            crash_triage: &tracker2,
            aux_decisions: &client,
            surfaces: &surfaces2,
            ui: &ui,
            shutdown: &shutdown,
            ledger: None,
        },
        CrashNoticeInput {
            pid: 8003,
            comm: "conc-c",
            exe: "/usr/bin/conc-c",
            signal: "SIGSEGV",
        },
        |_| async { panic!("3rd concurrent crash beyond max_pending must not run") },
    )
    .await;
    assert!(deferred3);
    assert_eq!(tracker2.in_flight(), 2);

    release.notify_waiters();
    let (_, d1) = h1.await.unwrap();
    let (_, d2) = h2.await.unwrap();
    assert!(!d1 && !d2);
    assert_eq!(tracker2.in_flight(), 0);
    assert_eq!(hits.load(Ordering::SeqCst) - hits_before, 2);
    assert_eq!(
        surfaces2.pending_drawer_count_by_category("crash_triage"),
        2
    );

    // 3. Shutdown cancellation mid-flight rolls back permit & cooldown cleanly.
    let sd_cancel = CancellationToken::new();
    let sd_bg = sd_cancel.clone();
    let (_resp_sd, deferred_sd) = ingest_crash_notification_with_fetcher(
        CrashTriageEnv {
            crash_triage: &tracker2,
            aux_decisions: &client,
            surfaces: &surfaces2,
            ui: &ui,
            shutdown: &sd_cancel,
            ledger: None,
        },
        CrashNoticeInput {
            pid: 8004,
            comm: "conc-d",
            exe: "/usr/bin/conc-d",
            signal: "SIGSEGV",
        },
        move |_| async move {
            sd_bg.cancel();
            tokio::time::sleep(Duration::from_millis(50)).await;
            "never".to_string()
        },
    )
    .await;
    assert!(deferred_sd);
    assert_eq!(tracker2.in_flight(), 0);

    stop.cancel();
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn shared_validate_export_path_rejects_sensitive_files_and_parent_symlinks() {
    let root = std::env::temp_dir().join(format!("orca-export-path-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let db_path = root.join("ledger.db");
    let cfg_dir = root.join("custom_cfg");
    std::fs::create_dir_all(&cfg_dir).unwrap();
    let cfg_path = cfg_dir.join("config.toml");
    std::fs::write(&db_path, b"").unwrap();
    std::fs::write(&cfg_path, b"").unwrap();

    assert!(
        validate_export_path(std::path::Path::new(""), Some(&db_path), Some(&cfg_path)).is_err()
    );
    assert!(validate_export_path(
        std::path::Path::new("relative/out.jsonl"),
        Some(&db_path),
        Some(&cfg_path)
    )
    .is_err());
    assert!(validate_export_path(
        &root.join("sub/../out.jsonl"),
        Some(&db_path),
        Some(&cfg_path)
    )
    .is_err());
    assert!(validate_export_path(&root, Some(&db_path), Some(&cfg_path)).is_err());
    assert!(validate_export_path(&db_path, Some(&db_path), Some(&cfg_path)).is_err());
    assert!(validate_export_path(&cfg_path, Some(&db_path), Some(&cfg_path)).is_err());
    assert!(validate_export_path(&cfg_dir.join("env"), Some(&db_path), Some(&cfg_path)).is_err());

    // Sensitive $HOME targets (`~/.bashrc`, `~/.local/bin/orcad`) MUST be rejected.
    if let Ok(home) = std::env::var("HOME") {
        let home_p = PathBuf::from(home);
        assert!(
            validate_export_path(&home_p.join(".bashrc"), Some(&db_path), Some(&cfg_path)).is_err()
        );
        assert!(validate_export_path(
            &home_p.join(".local/bin/orcad"),
            Some(&db_path),
            Some(&cfg_path)
        )
        .is_err());
    }

    // Symlinked parent directory MUST be rejected.
    #[cfg(unix)]
    {
        let real_dir = root.join("real_dir");
        let sym_dir = root.join("sym_dir");
        std::fs::create_dir_all(&real_dir).unwrap();
        std::os::unix::fs::symlink(&real_dir, &sym_dir).unwrap();
        assert!(
            validate_export_path(&sym_dir.join("out.jsonl"), Some(&db_path), Some(&cfg_path))
                .is_err()
        );
    }

    let valid = root.join("exports").join("training.jsonl");
    let resolved = validate_export_path(&valid, Some(&db_path), Some(&cfg_path)).unwrap();
    assert_eq!(resolved.file_name().unwrap(), "training.jsonl");

    let _ = std::fs::remove_dir_all(&root);
}
