use super::*;

#[tokio::test]
async fn submap_raii_ref_counting_enter_nested_drop_and_disabled() {
    let (submap, events) = recording_submap(Some("orca_active"));

    let g1 = submap.enter().await;
    assert_eq!(submap.active_count(), 1);
    assert_eq!(
        *events.lock().unwrap(),
        vec![SubmapCommand::Enter("orca_active".into())]
    );

    // Nested enter (e.g. barge-in while speaking) keeps submap active without duplicate dispatch.
    let g2 = submap.enter().await;
    assert_eq!(submap.active_count(), 2);
    assert_eq!(events.lock().unwrap().len(), 1);

    // Releasing the first guard drops refcount to 1: MUST NOT reset submap yet!
    g1.release().await;
    assert_eq!(submap.active_count(), 1);
    assert_eq!(events.lock().unwrap().len(), 1);

    // Dropping the final guard (without awaiting explicit release) MUST auto-reset via Drop.
    drop(g2);
    assert_eq!(submap.active_count(), 0);
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(
        *events.lock().unwrap(),
        vec![
            SubmapCommand::Enter("orca_active".into()),
            SubmapCommand::Reset,
        ]
    );

    // Explicit force_reset (shutdown/cancel guarantee) always dispatches Reset.
    submap.force_reset().await;
    assert_eq!(events.lock().unwrap().len(), 3);
    assert_eq!(events.lock().unwrap()[2], SubmapCommand::Reset);

    // Empty or None disables submap dispatching completely.
    let (disabled_empty, events_empty) = recording_submap(Some("   "));
    let gd = disabled_empty.enter().await;
    gd.release().await;
    disabled_empty.force_reset().await;
    assert!(events_empty.lock().unwrap().is_empty());

    let (disabled_none, events_none) = recording_submap(None);
    let gn = disabled_none.enter().await;
    drop(gn);
    assert!(events_none.lock().unwrap().is_empty());
}

#[tokio::test]
async fn escape_and_private_wav_live_until_transcription_ends() {
    use std::os::unix::fs::PermissionsExt;
    let (submap, _) = recording_submap(Some("orca_active"));
    let ptt = PttSessionManager::new(Arc::clone(&submap), 0);
    let backend = MockCaptureBackend::new(600, 0);
    ptt.start_hold(&backend, || {}, |_| {}, || {})
        .await
        .unwrap();
    let PttStopAction::Recorded(first, _, Some(escape)) = ptt
        .stop_hold(&backend, |guard, _, _| guard.take())
        .await
        .unwrap()
    else {
        panic!("missing recording or Escape guard");
    };
    assert_eq!(submap.active_count(), 1);
    let first_path = first.wav_path().to_owned();
    assert_eq!(
        std::fs::metadata(&first_path).unwrap().permissions().mode() & 0o777,
        0o600
    );

    ptt.toggle(&backend, || {}, |_| {}, |guard, _, _| guard.take())
        .await
        .unwrap();
    let PttToggleAction::Recorded(second, _, Some(second_escape)) = ptt
        .toggle(&backend, || {}, |_| {}, |guard, _, _| guard.take())
        .await
        .unwrap()
    else {
        panic!("missing recording or Escape guard");
    };
    let second_path = second.wav_path().to_owned();
    assert_ne!(first_path, second_path);
    drop(first);
    escape.release().await;
    assert!(!first_path.exists());
    assert!(second_path.exists());
    assert_eq!(submap.active_count(), 1);
    drop(second);
    second_escape.release().await;
    assert!(!second_path.exists());
    assert_eq!(submap.active_count(), 0);
}

#[tokio::test]
async fn ptt_toggle_state_machine_and_hold_isolation() {
    let (submap, events) = recording_submap(Some("orca_active"));
    let ptt = PttSessionManager::new(Arc::clone(&submap), 250);
    let backend = MockCaptureBackend::new(600, 250);
    let barge_ins = AtomicUsize::new(0);
    let wake_paused = AtomicBool::new(false);

    // 1. Toggle from idle starts Toggle listening, enters submap, triggers barge-in, pauses wake.
    let started = ptt
        .toggle(
            &backend,
            || {
                barge_ins.fetch_add(1, Ordering::SeqCst);
            },
            |p| wake_paused.store(p, Ordering::SeqCst),
            |_, _, _| {},
        )
        .await
        .unwrap();
    assert!(matches!(started, PttToggleAction::Started));
    assert!(backend.is_active());
    assert_eq!(barge_ins.load(Ordering::SeqCst), 1);
    assert!(wake_paused.load(Ordering::SeqCst));
    assert_eq!(submap.active_count(), 1);
    assert_eq!(
        *events.lock().unwrap(),
        vec![SubmapCommand::Enter("orca_active".into())]
    );

    // 2. `ptt-stop` MUST NOT stop an active Toggle session!
    let ignored = ptt.stop_hold(&backend, |_, _, _| {}).await.unwrap();
    assert!(matches!(ignored, PttStopAction::IgnoredToggleActive));
    assert!(backend.is_active());
    assert_eq!(backend.stops.load(Ordering::SeqCst), 0);
    assert_eq!(submap.active_count(), 1);

    // 3. Second `ptt-toggle` stops recording, releases submap, and returns Recorded for ASR.
    let stopped = ptt
        .toggle(&backend, || {}, |_| {}, |_, _, _| {})
        .await
        .unwrap();
    match stopped {
        PttToggleAction::Recorded(rec, _, _) => assert_eq!(rec.duration_ms, 600),
        other => panic!(
            "expected Recorded, got {:?}",
            std::mem::discriminant(&other)
        ),
    }
    assert!(!backend.is_active());
    assert_eq!(backend.stops.load(Ordering::SeqCst), 1);
    assert_eq!(submap.active_count(), 0);
    assert_eq!(
        *events.lock().unwrap(),
        vec![
            SubmapCommand::Enter("orca_active".into()),
            SubmapCommand::Reset,
        ]
    );

    // 4. Hold start (with min_ptt_duration_ms = 0 here? No, min = 250 -> deferred when idle!)
    //    First test immediate barge-in hold while already active (speaking -> listening).
    let speaking_guard = submap.enter().await;
    assert_eq!(submap.active_count(), 1);
    let hold_barge_in = ptt
        .start_hold(&backend, || {}, |_| {}, || {})
        .await
        .unwrap();
    assert_eq!(hold_barge_in, PttStartOutcome::StartedImmediate);
    assert_eq!(submap.active_count(), 2);
    // Speaking finishes while Hold is active: submap MUST remain active without resetting!
    speaking_guard.release().await;
    assert_eq!(submap.active_count(), 1);
    let hold_stop = ptt.stop_hold(&backend, |_, _, _| {}).await.unwrap();
    assert!(matches!(hold_stop, PttStopAction::Recorded(ref r, _, _) if r.duration_ms == 600));
    assert_eq!(submap.active_count(), 0);
}

#[tokio::test]
async fn submap_enter_force_reset_and_guard_drop_never_traps_submap() {
    let (submap, events) = recording_submap(Some("orca_active"));

    // Enter -> force_reset (e.g. Escape/cancel) -> drop guard: final dispatched op MUST be Reset.
    let g1 = submap.enter().await;
    assert_eq!(submap.active_count(), 1);
    submap.force_reset().await;
    drop(g1);
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(submap.active_count(), 0);
    {
        let log = events.lock().unwrap();
        assert_eq!(
            log.first(),
            Some(&SubmapCommand::Enter("orca_active".into()))
        );
        assert_eq!(log.last(), Some(&SubmapCommand::Reset));
    }

    // Concurrent enter + force_reset + drop stress test: locked FIFO enqueue guarantees
    // the worker's final state can NEVER remain stuck in `Enter`.
    for _ in 0..32 {
        let s1 = Arc::clone(&submap);
        let s2 = Arc::clone(&submap);
        let (g, _) = tokio::join!(s1.enter(), s2.force_reset());
        g.release().await;
        assert_eq!(submap.active_count(), 0);
        assert_eq!(
            events.lock().unwrap().last(),
            Some(&SubmapCommand::Reset),
            "submap must never remain stuck in Enter after all guards release"
        );
    }
}

#[tokio::test]
async fn idle_hold_defers_submap_by_min_ptt_duration_to_preserve_ctrl_alt_chords() {
    let (submap, events) = recording_submap(Some("orca_active"));
    // Use a short 60ms threshold so the test runs fast and deterministically.
    let ptt = PttSessionManager::new(Arc::clone(&submap), 60);
    let backend = MockCaptureBackend::new(20, 60);
    let deferred_pills = Arc::new(AtomicUsize::new(0));

    // 1. Short idle hold (< 60ms, e.g. Ctrl+Alt+Space / Ctrl+Alt+Tab):
    //    MUST start capturing immediately, NEVER enter `orca_active`, NEVER fire Listening toast.
    let p1 = Arc::clone(&deferred_pills);
    let start1 = ptt
        .start_hold(
            &backend,
            || {},
            |_| {},
            move || {
                p1.fetch_add(1, Ordering::SeqCst);
            },
        )
        .await
        .unwrap();
    assert_eq!(start1, PttStartOutcome::StartedDeferred);
    assert!(
        backend.is_active(),
        "capture must start immediately at t=0ms"
    );
    assert_eq!(submap.active_count(), 0);
    assert!(events.lock().unwrap().is_empty());

    tokio::time::sleep(Duration::from_millis(15)).await;
    let stop1 = ptt.stop_hold(&backend, |_, _, _| {}).await.unwrap();
    assert!(matches!(stop1, PttStopAction::TooShort { duration_ms: 20 }));

    // Wait past the 60ms threshold to verify the cancelled timer NEVER fires late.
    tokio::time::sleep(Duration::from_millis(90)).await;
    assert_eq!(submap.active_count(), 0);
    assert_eq!(deferred_pills.load(Ordering::SeqCst), 0);
    assert!(
        events.lock().unwrap().is_empty(),
        "short idle Ctrl+Alt tap must NEVER switch Hyprland into orca_active"
    );

    // 2. Real idle hold (>= 60ms): enters `orca_active` + fires Listening toast after delay,
    //    and resets cleanly to `default` when released.
    backend.set_next_duration_ms(120);
    let p2 = Arc::clone(&deferred_pills);
    let start2 = ptt
        .start_hold(
            &backend,
            || {},
            |_| {},
            move || {
                p2.fetch_add(1, Ordering::SeqCst);
            },
        )
        .await
        .unwrap();
    assert_eq!(start2, PttStartOutcome::StartedDeferred);
    assert!(events.lock().unwrap().is_empty());

    tokio::time::sleep(Duration::from_millis(95)).await;
    assert_eq!(submap.active_count(), 1);
    assert_eq!(deferred_pills.load(Ordering::SeqCst), 1);
    assert_eq!(
        *events.lock().unwrap(),
        vec![SubmapCommand::Enter("orca_active".into())]
    );

    let stop2 = ptt.stop_hold(&backend, |_, _, _| {}).await.unwrap();
    assert!(matches!(stop2, PttStopAction::Recorded(ref r, _, _) if r.duration_ms == 120));
    assert_eq!(submap.active_count(), 0);
    assert_eq!(
        *events.lock().unwrap(),
        vec![
            SubmapCommand::Enter("orca_active".into()),
            SubmapCommand::Reset,
        ]
    );
}

#[tokio::test]
async fn cancel_aborts_active_recording_without_asr_and_resets_submap() {
    let (submap, events) = recording_submap(Some("orca_active"));
    let ptt = PttSessionManager::new(Arc::clone(&submap), 250);
    let backend = MockCaptureBackend::new(900, 250);
    let asr_calls = AtomicUsize::new(0);

    let started = ptt
        .toggle(&backend, || {}, |_| {}, |_, _, _| {})
        .await
        .unwrap();
    assert!(matches!(started, PttToggleAction::Started));
    assert!(backend.is_active());
    assert_eq!(submap.active_count(), 1);

    // Cancel aborts capture cleanly without stopping/writing WAV or invoking ASR.
    let aborted = ptt.abort_for_cancel(&backend).await;
    assert!(aborted);
    assert!(!backend.is_active());
    assert_eq!(backend.aborts.load(Ordering::SeqCst), 1);
    assert_eq!(backend.stops.load(Ordering::SeqCst), 0);
    assert_eq!(asr_calls.load(Ordering::SeqCst), 0);
    assert_eq!(submap.active_count(), 0);
    assert_eq!(
        *events.lock().unwrap(),
        vec![
            SubmapCommand::Enter("orca_active".into()),
            SubmapCommand::Reset,
        ]
    );
}

#[tokio::test]
async fn min_ptt_duration_silently_discards_short_accidental_taps() {
    let (submap, events) = recording_submap(Some("orca_active"));
    let ptt = PttSessionManager::new(Arc::clone(&submap), 250);
    let backend = MockCaptureBackend::new(120, 250);
    let asr_calls = AtomicUsize::new(0);

    // Ultra-short 120ms tap (< 250ms): silently discarded, zero ASR call, never enters submap.
    let _ = ptt
        .start_hold(&backend, || {}, |_| {}, || {})
        .await
        .unwrap();
    let res = ptt.stop_hold(&backend, |_, _, _| {}).await.unwrap();
    match res {
        PttStopAction::TooShort { duration_ms } => assert_eq!(duration_ms, 120),
        PttStopAction::Recorded(_, _, _) => {
            asr_calls.fetch_add(1, Ordering::SeqCst);
            panic!("120ms tap should not proceed to ASR");
        }
        _ => panic!("unexpected stop action"),
    }
    assert_eq!(asr_calls.load(Ordering::SeqCst), 0);
    assert_eq!(submap.active_count(), 0);
    assert!(events.lock().unwrap().is_empty());

    // Normal 300ms hold (>= 250ms): proceeds to ASR.
    backend.set_next_duration_ms(300);
    let _ = ptt
        .start_hold(&backend, || {}, |_| {}, || {})
        .await
        .unwrap();
    match ptt.stop_hold(&backend, |_, _, _| {}).await.unwrap() {
        PttStopAction::Recorded(rec, _, _) => {
            asr_calls.fetch_add(1, Ordering::SeqCst);
            assert_eq!(rec.duration_ms, 300);
        }
        _ => panic!("expected Recorded for 300ms hold"),
    }
    assert_eq!(asr_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn m27_ptt_session_transfers_duck_lease_without_flapping_and_restores_on_drop_or_cancel() {
    struct MockDuckBackend {
        calls: Mutex<Vec<(u32, u32)>>,
    }
    impl orca::audio::SinkInputVolumeBackend for MockDuckBackend {
        fn list_sink_inputs(&self) -> Option<String> {
            Some(
                "Sink Input #1408\n\tMute: no\n\tVolume: front-left: 65536 / 100% / 0.00 dB\n\tProperties:\n\t\tapplication.name = \"Brave\"\n\t\tapplication.process.binary = \"brave\"\n"
                    .to_string(),
            )
        }
        fn set_sink_input_volume(&self, id: u32, pct: u32) -> bool {
            self.calls.lock().unwrap().push((id, pct));
            true
        }
    }

    let mock = Arc::new(MockDuckBackend {
        calls: Mutex::new(Vec::new()),
    });
    let ducker = AudioDucker::with_backend(
        true,
        18,
        Arc::clone(&mock) as Arc<dyn orca::audio::SinkInputVolumeBackend>,
    );
    let (submap, _) = recording_submap(None);
    let ptt = PttSessionManager::with_ducker(submap, Arc::clone(&ducker), 120);
    let backend = MockCaptureBackend::new(400, 120);

    // 1. PTT start ducks Brave -> stop hands duck_lease to caller -> ZERO mid-turn restore!
    let _ = ptt
        .start_hold(&backend, || {}, |_| {}, || {})
        .await
        .unwrap();
    ducker.flush_sync();
    assert_eq!(ducker.active_count(), 1);
    assert_eq!(*mock.calls.lock().unwrap(), vec![(1408, 18)]);

    let duck_lease = match ptt.stop_hold(&backend, |_, _, _| {}).await.unwrap() {
        PttStopAction::Recorded(rec, lease, _) => {
            assert_eq!(rec.duration_ms, 400);
            lease.expect("Recorded must carry active AudioDuckLease")
        }
        _ => panic!("expected Recorded"),
    };
    // Still ducked across ASR -> Thinking -> Speaking!
    ducker.flush_sync();
    assert_eq!(ducker.active_count(), 1);
    assert_eq!(*mock.calls.lock().unwrap(), vec![(1408, 18)]);

    // Turn completes -> dropping duck_lease restores Brave back to 100% ONCE!
    drop(duck_lease);
    ducker.flush_sync();
    assert_eq!(ducker.active_count(), 0);
    assert_eq!(*mock.calls.lock().unwrap(), vec![(1408, 18), (1408, 100)]);

    // 2. Short tap (<120ms) or Cancel immediately drops lease and restores volume!
    backend.set_next_duration_ms(40);
    let _ = ptt
        .start_hold(&backend, || {}, |_| {}, || {})
        .await
        .unwrap();
    ducker.flush_sync();
    assert!(matches!(
        ptt.stop_hold(&backend, |_, _, _| {}).await.unwrap(),
        PttStopAction::TooShort { .. }
    ));
    ducker.flush_sync();
    assert_eq!(ducker.active_count(), 0);
    assert_eq!(
        *mock.calls.lock().unwrap(),
        vec![(1408, 18), (1408, 100), (1408, 18), (1408, 100)]
    );
}

#[tokio::test]
async fn conversation_off_before_or_during_echo_decay_prevents_followup_capture() {
    let slot = Arc::new(Mutex::new(None));
    let mode = AtomicBool::new(false);
    let cancel = CancellationToken::new();
    let shutdown = CancellationToken::new();
    // An old conversation request may not downgrade to a bare wake after
    // the mode switch wins the race to registration.
    assert!(ConversationGuard::register(&slot, &cancel, Some(&mode)).is_none());
    assert!(slot.lock().unwrap().is_none());

    mode.store(true, Ordering::SeqCst);
    let waiting = async {
        let _guard = ConversationGuard::register(&slot, &cancel, Some(&mode)).unwrap();
        followup_after_decay(Duration::from_secs(30), &cancel, &shutdown, || {
            mode.load(Ordering::SeqCst)
        })
        .await
    };
    let off = async {
        let current = slot.lock().unwrap().clone().unwrap();
        mode.store(false, Ordering::SeqCst);
        current.stop(Duration::from_secs(1)).await
    };
    let (can_listen, closed) = tokio::join!(biased; waiting, off);
    assert!(!can_listen);
    assert!(closed);
    assert!(slot.lock().unwrap().is_none());

    let fresh = CancellationToken::new();
    let _clarification = ConversationGuard::register(&slot, &fresh, None).unwrap();
    assert!(followup_after_decay(Duration::ZERO, &fresh, &shutdown, || true).await);
    assert!(!followup_after_decay(Duration::ZERO, &fresh, &shutdown, || false).await);
    shutdown.cancel();
    assert!(!followup_after_decay(Duration::ZERO, &fresh, &shutdown, || true).await);
}

#[tokio::test]
async fn both_off_requests_wait_for_the_same_recorder_and_aborts_release_waiters() {
    let slot = Arc::new(Mutex::new(None));
    let started = Arc::new(Notify::new());
    let task = {
        let slot = slot.clone();
        let started = started.clone();
        tokio::spawn(async move {
            let cancel = CancellationToken::new();
            let _guard = ConversationGuard::register(&slot, &cancel, None).unwrap();
            started.notify_one();
            // Simulate a stuck recorder during teardown.
            std::future::pending::<()>().await;
        })
    };
    started.notified().await;
    let current = slot.lock().unwrap().clone().unwrap();
    assert!(!current.stop(Duration::ZERO).await);
    assert!(current.cancel.is_cancelled());
    let timeout = Duration::from_secs(1);
    let (one, two, ()) = tokio::join!(biased;
        current.stop(timeout), current.stop(timeout),
        async {
            assert!(!current.closed.is_cancelled());
            assert!(slot.try_lock().unwrap().is_some());
            task.abort();
            assert!(task.await.unwrap_err().is_cancelled());
        }
    );
    assert!(one && two);
    assert!(slot.lock().unwrap().is_none());
}

#[tokio::test]
async fn delayed_off_or_stale_guard_never_cancels_the_next_capture() {
    let slot = Arc::new(Mutex::new(None));
    let old = ConversationGuard::register(&slot, &CancellationToken::new(), None).unwrap();
    let delayed = slot.lock().unwrap().take().unwrap();
    let next = CancellationToken::new();
    let new_guard = ConversationGuard::register(&slot, &next, None).unwrap();
    drop(old);
    assert!(delayed.stop(Duration::ZERO).await);
    assert!(!next.is_cancelled());
    assert!(slot.lock().unwrap().is_some());
    drop(new_guard);
    assert!(slot.lock().unwrap().is_none());
}

#[tokio::test]
async fn awaiting_followup_raii_guard_and_submap_never_stick_on_drop() {
    let root = std::env::temp_dir().join(format!("orca-duplex-guard-{}", uuid::Uuid::new_v4()));
    let ui_path = root.join("orca").join("ui_state.json");
    let ui = UiStatePublisher::new(
        ui_path.clone(),
        Some("gemini-3.5-flash-lite"),
        "noop",
        false,
        false,
        false,
        None,
    );
    let (submap, events) = recording_submap(Some("orca_active"));
    let awaiting_flag = Arc::new(AtomicBool::new(false));

    {
        let guard = AwaitingFollowupGuard::new(&awaiting_flag, Arc::clone(&ui));
        let _submap_guard = submap.enter().await;
        let followup_gen = ui.set_followup_listening(UiTriggerMode::Ptt);
        guard.set_ui_gen(followup_gen);

        assert!(awaiting_flag.load(Ordering::SeqCst));
        assert!(ui.snapshot().awaiting_followup);
        assert_eq!(
            ui.current_state(),
            orca::ui_state::UiPresenceState::Listening
        );
        assert_eq!(submap.active_count(), 1);
        // H3: Simulate `duplex off` cancelling follow-up without bumping UI generation:
        // guard drop MUST transition state back from `Listening` to `Idle`!
    }

    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(!awaiting_flag.load(Ordering::SeqCst));
    assert!(!ui.snapshot().awaiting_followup);
    assert_eq!(ui.current_state(), orca::ui_state::UiPresenceState::Idle);
    assert_eq!(submap.active_count(), 0);
    assert_eq!(events.lock().unwrap().last(), Some(&SubmapCommand::Reset));

    // H3 race test: If a newer PTT session bumps UI generation to `Listening` BEFORE the
    // unwinding follow-up guard drops, guard drop MUST NOT clobber the active PTT pill to `Idle`!
    {
        let guard = AwaitingFollowupGuard::new(&awaiting_flag, Arc::clone(&ui));
        let followup_gen = ui.set_followup_listening(UiTriggerMode::Wake);
        guard.set_ui_gen(followup_gen);

        // Newer PTT starts and claims a higher generation:
        let ptt_gen = ui.set_listening(UiTriggerMode::Ptt);
        assert!(ptt_gen > followup_gen);
    }
    assert!(!awaiting_flag.load(Ordering::SeqCst));
    assert!(!ui.snapshot().awaiting_followup);
    assert_eq!(
        ui.current_state(),
        orca::ui_state::UiPresenceState::Listening,
        "unwinding follow-up guard MUST NOT wipe a newer active PTT Listening pill"
    );
    assert_eq!(ui.snapshot().trigger_mode, Some(UiTriggerMode::Ptt));

    let _ = std::fs::remove_dir_all(&root);
}

#[tokio::test]
async fn m7a_wake_duck_lease_never_leaks_across_wake_ptt_cancel_and_timeout() {
    struct MockDuckBackend {
        calls: Mutex<Vec<(u32, u32)>>,
    }
    impl orca::audio::SinkInputVolumeBackend for MockDuckBackend {
        fn list_sink_inputs(&self) -> Option<String> {
            Some(
                "Sink Input #1408\n\tMute: no\n\tVolume: front-left: 65536 / 100% / 0.00 dB\n\tProperties:\n\t\tapplication.name = \"Brave\"\n\t\tapplication.process.binary = \"brave\"\n"
                    .to_string(),
            )
        }
        fn set_sink_input_volume(&self, id: u32, pct: u32) -> bool {
            self.calls.lock().unwrap().push((id, pct));
            true
        }
    }

    let mock = Arc::new(MockDuckBackend {
        calls: Mutex::new(Vec::new()),
    });
    let ducker = AudioDucker::with_backend(
        true,
        18,
        Arc::clone(&mock) as Arc<dyn orca::audio::SinkInputVolumeBackend>,
    );
    let (submap, _) = recording_submap(Some("orca_active"));
    let ptt = PttSessionManager::with_ducker(Arc::clone(&submap), Arc::clone(&ducker), 120);
    let backend = MockCaptureBackend::new(40, 120);
    let wake_hold = Arc::new(WakeHoldState::new());

    // 1. Wake detected -> PTT hold starts -> wake_hold releases -> PTT short-tap ends:
    //    ZERO mid-transition volume flapping and ZERO leaked ref-count!
    assert!(
        wake_hold
            .acquire_with_watchdog_if(&submap, &ducker, Duration::from_secs(10), || true, || {})
            .await
    );
    ducker.flush_sync();
    assert_eq!(ducker.active_count(), 1);
    assert_eq!(submap.active_count(), 1);
    assert_eq!(*mock.calls.lock().unwrap(), vec![(1408, 18)]);

    let _ = ptt
        .start_hold(&backend, || {}, |_| {}, || {})
        .await
        .unwrap();
    assert_eq!(ducker.active_count(), 2);
    // Mirrors `handle_ptt_start`: release wake hold AFTER PTT acquired its own duck lease.
    wake_hold.release().await;
    ducker.flush_sync();
    assert_eq!(ducker.active_count(), 1);
    assert_eq!(
        *mock.calls.lock().unwrap(),
        vec![(1408, 18)],
        "wake -> PTT handoff must not flap volume"
    );

    let _ = ptt.stop_hold(&backend, |_, _, _| {}).await.unwrap();
    ducker.flush_sync();
    assert_eq!(ducker.active_count(), 0);
    assert_eq!(submap.active_count(), 0);
    assert_eq!(*mock.calls.lock().unwrap(), vec![(1408, 18), (1408, 100)]);

    // 2. Wake detected -> PTT toggle starts -> wake_hold releases -> PTT toggle stops:
    //    ZERO flapping and ZERO leak!
    mock.calls.lock().unwrap().clear();
    assert!(
        wake_hold
            .acquire_with_watchdog_if(&submap, &ducker, Duration::from_secs(10), || true, || {})
            .await
    );
    ducker.flush_sync();
    assert_eq!(ducker.active_count(), 1);

    let started = ptt
        .toggle(&backend, || {}, |_| {}, |_, _, _| {})
        .await
        .unwrap();
    assert!(matches!(started, PttToggleAction::Started));
    assert_eq!(ducker.active_count(), 2);
    wake_hold.release().await;
    ducker.flush_sync();
    assert_eq!(ducker.active_count(), 1);
    assert_eq!(*mock.calls.lock().unwrap(), vec![(1408, 18)]);

    let stopped = ptt
        .toggle(&backend, || {}, |_| {}, |_, _, _| {})
        .await
        .unwrap();
    assert!(matches!(stopped, PttToggleAction::TooShort { .. }));
    ducker.flush_sync();
    assert_eq!(ducker.active_count(), 0);
    assert_eq!(submap.active_count(), 0);
    assert_eq!(*mock.calls.lock().unwrap(), vec![(1408, 18), (1408, 100)]);

    // 3. Wake detected -> cancel / CaptureAborted (`wake_hold.release()`) restores cleanly!
    mock.calls.lock().unwrap().clear();
    assert!(
        wake_hold
            .acquire_with_watchdog_if(&submap, &ducker, Duration::from_secs(10), || true, || {})
            .await
    );
    ducker.flush_sync();
    assert_eq!(ducker.active_count(), 1);
    wake_hold.release().await;
    ducker.flush_sync();
    assert_eq!(ducker.active_count(), 0);
    assert_eq!(submap.active_count(), 0);
    assert_eq!(*mock.calls.lock().unwrap(), vec![(1408, 18), (1408, 100)]);

    // 4. Wake detected -> SegmentReady handoff preserves lease with zero flap until turn ends!
    mock.calls.lock().unwrap().clear();
    assert!(
        wake_hold
            .acquire_with_watchdog_if(&submap, &ducker, Duration::from_secs(10), || true, || {})
            .await
    );
    ducker.flush_sync();
    assert_eq!(ducker.active_count(), 1);
    let handed_off = wake_hold.take_duck_lease_and_release_submap(&ducker).await;
    ducker.flush_sync();
    assert_eq!(ducker.active_count(), 1);
    assert_eq!(submap.active_count(), 0);
    assert_eq!(*mock.calls.lock().unwrap(), vec![(1408, 18)]);
    drop(handed_off);
    ducker.flush_sync();
    assert_eq!(ducker.active_count(), 0);
    assert_eq!(*mock.calls.lock().unwrap(), vec![(1408, 18), (1408, 100)]);

    // 5. Lingering wake hold without abort/segment automatically clears on watchdog timeout,
    //    and a stale generation NEVER releases a newer wake hold!
    mock.calls.lock().unwrap().clear();
    let timed_out = Arc::new(AtomicBool::new(false));
    let timed_out_cb = Arc::clone(&timed_out);
    assert!(
        wake_hold
            .acquire_with_watchdog_if(
                &submap,
                &ducker,
                Duration::from_millis(50),
                || true,
                move || {
                    timed_out_cb.store(true, Ordering::SeqCst);
                },
            )
            .await
    );
    ducker.flush_sync();
    assert_eq!(ducker.active_count(), 1);
    tokio::time::sleep(Duration::from_millis(120)).await;
    ducker.flush_sync();
    assert!(timed_out.load(Ordering::SeqCst));
    assert_eq!(ducker.active_count(), 0);
    assert_eq!(submap.active_count(), 0);
    assert_eq!(*mock.calls.lock().unwrap(), vec![(1408, 18), (1408, 100)]);

    // 6. Race A (PTT becomes active during `submap.enter().await`) releases submap immediately
    //    with ZERO leaked duck hold; Race B (`release_if_generation` for stale gen) is a no-op!
    mock.calls.lock().unwrap().clear();
    let calls_check = AtomicUsize::new(0);
    let raced = wake_hold
        .acquire_with_watchdog_if(
            &submap,
            &ducker,
            Duration::from_secs(10),
            || calls_check.fetch_add(1, Ordering::SeqCst) == 0,
            || {},
        )
        .await;
    assert!(
        !raced,
        "raced acquire after submap.enter() must abort cleanly"
    );
    ducker.flush_sync();
    assert_eq!(ducker.active_count(), 0);
    assert_eq!(submap.active_count(), 0);
    assert!(mock.calls.lock().unwrap().is_empty());

    assert!(
        wake_hold
            .acquire_with_watchdog_if(&submap, &ducker, Duration::from_secs(10), || true, || {})
            .await
    );
    ducker.flush_sync();
    assert!(
        !wake_hold.release_if_generation(1).await,
        "stale generation must not release newer hold"
    );
    assert_eq!(ducker.active_count(), 1);
    assert_eq!(submap.active_count(), 1);
    wake_hold.release().await;
    ducker.flush_sync();
    assert_eq!(ducker.active_count(), 0);
    assert_eq!(submap.active_count(), 0);
}

#[tokio::test]
async fn r2_finding_19_cancel_active_capture_epoch_and_wake_hold_release() {
    let wake = WakeController::new(Default::default(), Default::default());
    let epoch0 = wake.current_cancel_epoch();
    let epoch1 = wake.cancel_active_capture();
    assert_eq!(epoch1, epoch0 + 1);
    assert_eq!(wake.current_cancel_epoch(), epoch1);

    let (submap, _) = recording_submap(Some("orca_active"));
    let ducker = AudioDucker::new(false, 20);
    let wake_hold = Arc::new(WakeHoldState::new());
    assert!(
        !wake_hold.release_returning_was_active().await,
        "releasing an idle wake hold must return false"
    );
    assert!(
        wake_hold
            .acquire_with_watchdog_if(
                &submap,
                &ducker,
                Duration::from_secs(10),
                || wake.current_cancel_epoch() == epoch1,
                || {},
            )
            .await
    );
    assert!(
        wake_hold.release_returning_was_active().await,
        "releasing an active wake hold on Escape/cancel must return true"
    );
    assert!(!wake_hold.release_returning_was_active().await);

    // Stale epoch after cancel prevents re-acquiring a raced wake hold.
    let _epoch2 = wake.cancel_active_capture();
    assert!(
        !wake_hold
            .acquire_with_watchdog_if(
                &submap,
                &ducker,
                Duration::from_secs(10),
                || wake.current_cancel_epoch() == epoch1,
                || {},
            )
            .await
    );
}

#[tokio::test]
async fn v021_wake_hold_state_is_active_tracks_lifecycle() {
    struct NoopDuckBackend;
    impl orca::audio::SinkInputVolumeBackend for NoopDuckBackend {
        fn list_sink_inputs(&self) -> Option<String> {
            Some(String::new())
        }
        fn set_sink_input_volume(&self, _id: u32, _pct: u32) -> bool {
            true
        }
    }

    let ducker = AudioDucker::with_backend(
        true,
        18,
        Arc::new(NoopDuckBackend) as Arc<dyn orca::audio::SinkInputVolumeBackend>,
    );
    let (submap, _) = recording_submap(Some("orca_active"));
    let wake_hold = Arc::new(WakeHoldState::new());

    assert!(!wake_hold.is_active());

    // Rejected acquisition must never flip is_active.
    assert!(
        !wake_hold
            .acquire_with_watchdog_if(&submap, &ducker, Duration::from_secs(5), || false, || {})
            .await
    );
    assert!(!wake_hold.is_active());

    // Successful acquisition -> true; explicit release -> false.
    assert!(
        wake_hold
            .acquire_with_watchdog_if(&submap, &ducker, Duration::from_secs(5), || true, || {})
            .await
    );
    assert!(wake_hold.is_active());
    wake_hold.release().await;
    assert!(!wake_hold.is_active());

    // Handoff via take_duck_lease_and_release_submap -> false.
    assert!(
        wake_hold
            .acquire_with_watchdog_if(&submap, &ducker, Duration::from_secs(5), || true, || {})
            .await
    );
    assert!(wake_hold.is_active());
    let lease = wake_hold.take_duck_lease_and_release_submap(&ducker).await;
    assert!(!wake_hold.is_active());
    drop(lease);

    // Watchdog expiry -> false.
    let timed_out = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&timed_out);
    assert!(
        wake_hold
            .acquire_with_watchdog_if(
                &submap,
                &ducker,
                Duration::from_millis(25),
                || true,
                move || {
                    flag.store(true, Ordering::SeqCst);
                },
            )
            .await
    );
    assert!(wake_hold.is_active());
    for _ in 0..40 {
        if !wake_hold.is_active() && timed_out.load(Ordering::SeqCst) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(timed_out.load(Ordering::SeqCst));
    assert!(!wake_hold.is_active());
}

#[tokio::test]
async fn submap_bounded_queue_drops_overflow_without_panicking_and_recovers() {
    use tokio::sync::watch;

    let (release_tx, release_rx) = watch::channel(false);
    let processed = Arc::new(AtomicUsize::new(0));
    let processed_cb = Arc::clone(&processed);

    let submap = SubmapController::with_dispatcher(Some("orca_active"), move |_cmd| {
        let mut rx = release_rx.clone();
        let processed = Arc::clone(&processed_cb);
        async move {
            let _ = rx.wait_for(|&go| go).await;
            processed.fetch_add(1, Ordering::SeqCst);
        }
    });

    // Flood well past SUBMAP_CHANNEL_CAPACITY while dispatcher is stalled; must neither panic nor hang.
    let mut acks = Vec::new();
    for _ in 0..(SUBMAP_CHANNEL_CAPACITY + 16) {
        if let Some(rx) = submap.enqueue_locked(SubmapCommand::Reset, true) {
            acks.push(rx);
        }
    }
    // Bounded channel accepts at most capacity (+1 item actively parked inside dispatcher).
    assert!(
        acks.len() <= SUBMAP_CHANNEL_CAPACITY + 1,
        "expected bounded queue to cap enqueued requests, got {}",
        acks.len()
    );
    assert!(
        acks.len() >= SUBMAP_CHANNEL_CAPACITY,
        "expected at least full channel capacity accepted, got {}",
        acks.len()
    );

    // Unblock dispatcher and verify all accepted requests drain and subsequent force_reset succeeds.
    let _ = release_tx.send(true);
    for rx in acks {
        tokio::time::timeout(Duration::from_secs(1), rx)
            .await
            .expect("accepted submap ack should arrive once unblocked")
            .unwrap();
    }
    let before_reset = processed.load(Ordering::SeqCst);
    submap.force_reset().await;
    assert_eq!(processed.load(Ordering::SeqCst), before_reset + 1);
}

#[tokio::test]
async fn a_full_queue_preserves_the_final_release() {
    let (release_tx, release_rx) = tokio::sync::watch::channel(false);
    let (events, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let controller = SubmapController::with_dispatcher(Some("orca_active"), move |cmd| {
        let mut release = release_rx.clone();
        let events = events.clone();
        async move {
            let _ = release.wait_for(|&go| go).await;
            events.send(cmd).unwrap();
        }
    });
    for _ in 0..SUBMAP_CHANNEL_CAPACITY + 2 {
        controller.enqueue_locked(SubmapCommand::Enter("orca_active".into()), false);
    }
    controller.enqueue_locked(SubmapCommand::Reset, false);
    release_tx.send(true).unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while let Some(event) = rx.recv().await {
            if event == SubmapCommand::Reset {
                return;
            }
        }
        panic!("dispatcher stopped before the final reset");
    })
    .await
    .unwrap();
}
