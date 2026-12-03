//! Daemon A2UI surface publishing, timer/job delivery, and decomposed interactive UI action handlers.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use tracing::warn;

use orca::a2ui::{
    audio_quick_control_payload, build_audio_devices_surface, build_job_diff_surface,
    build_memory_list_surface, build_monitor_control_surface, build_timers_surface,
    build_usage_metrics_surface, memory_list_payload, timer_list_payload, A2UiPlacement,
    A2UiSurface, SurfacePayload, A2UI_GLANCE_TTL_MS,
};
use orca::audio::ChimeKind;
use orca::events::build_crash_diagnose_goal;
use orca::harness::open_plain_terminal_with_config;
use orca::ipc::IpcResponse;
use orca::memory::TimerCompletion;
use orca::metrics::UsageReport;
use orca::os_tools::{exec_audio_device, exec_monitor_control};
use orca::types::{JobDetail, JobEffort, JobMode, SubmitJobRequest, ToolResult};
use orca::ui_state::MAX_RECENT_JOBS;

use super::bridges::deny_all_pending_browser_approvals;
use super::file_surfaces::{
    execute_file_index_status_reindex_ui_action, execute_file_ui_action, FileSurfaceUiCtx,
    FileUiActionInput,
};
use super::state::DaemonState;
use super::surfaces::{
    active_timers_to_surface_rows, build_a2ui_card_for_tool_result,
    build_timer_done_surface_with_remaining, cancel_overlay_expiry, display_path_with_tilde,
    host_home_dir, memories_to_surface_rows, parse_audio_sink_surface_rows,
    parse_monitor_surface_rows, schedule_glance_expiry, set_audio_output_sink_direct,
    usage_report_to_surface_input, validate_open_workdir_path, CoalescedAnnouncement,
};
use super::voice::WakeDuplexPauseGuard;

impl DaemonState {
    pub(crate) fn publish_response_card(
        &self,
        surface: A2UiSurface,
        payload: SurfacePayload,
        dedup_key: Option<String>,
        show_glance: bool,
    ) {
        let glance_expires_at = surface.expires_at_ms.unwrap_or_else(|| {
            Utc::now()
                .timestamp_millis()
                .saturating_add(A2UI_GLANCE_TTL_MS)
        });
        if let Err(err) = self.ui.registry.register_response_surface_with_key(
            surface,
            payload,
            dedup_key,
            show_glance,
        ) {
            warn!(error = %err, "Failed to register A2UI v1.1 response surface");
            return;
        }
        self.sync_ui_surfaces();
        if show_glance {
            schedule_glance_expiry(
                &self.ui.glance_expiry_cancel,
                Arc::clone(&self.ui.registry),
                Arc::clone(&self.ui.publisher),
                glance_expires_at,
            );
        }
    }

    pub(crate) async fn publish_usage_card(
        &self,
        window_days: Option<u32>,
        show_glance: bool,
    ) -> Result<UsageReport, String> {
        let report = self.query_usage_report(window_days).await?;
        let input = usage_report_to_surface_input(&report);
        let surface = build_usage_metrics_surface(&input).map_err(|e| e.to_string())?;
        self.publish_response_card(
            surface,
            SurfacePayload::UsageMetrics,
            Some("category:usage_metrics".to_string()),
            show_glance,
        );
        self.refresh_usage_summary().await;
        Ok(report)
    }

    pub(crate) async fn publish_monitors_card(&self, show_glance: bool) -> Result<(), String> {
        let (_, data) = exec_monitor_control(&serde_json::json!({ "action": "list" })).await?;
        let Some(d) = data else {
            return Ok(());
        };
        let rows = parse_monitor_surface_rows(&d);
        if rows.is_empty() {
            return Ok(());
        }
        let surface = build_monitor_control_surface(&rows).map_err(|e| e.to_string())?;
        self.publish_response_card(
            surface,
            SurfacePayload::MonitorQuickControl,
            Some("quick_control:monitors".to_string()),
            show_glance,
        );
        Ok(())
    }

    pub(crate) async fn publish_audio_card(&self, show_glance: bool) -> Result<(), String> {
        let (_, data) = exec_audio_device(&serde_json::json!({ "action": "list" })).await?;
        let Some(d) = data else {
            return Ok(());
        };
        let rows = parse_audio_sink_surface_rows(&d);
        if rows.is_empty() {
            return Ok(());
        }
        let surface = build_audio_devices_surface(&rows).map_err(|e| e.to_string())?;
        let payload = audio_quick_control_payload(&rows);
        self.publish_response_card(
            surface,
            payload,
            Some("quick_control:audio".to_string()),
            show_glance,
        );
        Ok(())
    }

    pub(crate) async fn publish_memories_card(&self, show_glance: bool) -> Result<(), String> {
        if self.config_snapshot().ledger.privacy_mode {
            return Ok(());
        }
        let ledger = self.storage.ledger.clone();
        let items = tokio::task::spawn_blocking(move || ledger.list_memories(50))
            .await
            .map_err(|e| format!("publish_memories_card task failed: {e}"))?
            .map_err(|e| e.to_string())?;
        let rows = memories_to_surface_rows(&items);
        let surface = build_memory_list_surface(&rows).map_err(|e| e.to_string())?;
        let payload = memory_list_payload(&rows);
        self.publish_response_card(
            surface,
            payload,
            Some("category:memory".to_string()),
            show_glance,
        );
        Ok(())
    }

    pub(crate) fn publish_timers_card(&self, show_glance: bool) {
        let timers = self.ui.timers.list_timers();
        let rows = active_timers_to_surface_rows(&timers);
        if let Ok(surface) = build_timers_surface(&rows) {
            let payload = timer_list_payload(&rows);
            self.publish_response_card(
                surface,
                payload,
                Some("category:timer".to_string()),
                show_glance,
            );
        }
    }

    pub(crate) fn publish_timer_done_card(
        &self,
        label: &str,
        remaining_active: u32,
        show_glance: bool,
    ) {
        if let Ok(surface) = build_timer_done_surface_with_remaining(label, remaining_active) {
            self.publish_response_card(
                surface,
                SurfacePayload::InfoCard,
                Some("m5:timer_done".to_string()),
                show_glance,
            );
        }
    }

    pub(crate) fn clear_timers_card(&self) {
        if self.ui.registry.remove_by_dedup_key("category:timer") {
            self.sync_ui_surfaces();
        }
    }

    pub(crate) async fn publish_cards_for_turn_tools(
        &self,
        results: &[ToolResult],
        spoken_reply: &str,
    ) {
        let privacy_mode = self.config_snapshot().ledger.privacy_mode;
        let home = host_home_dir();

        // Pick the last successful card-worthy tool result in the turn so multi-tool turns
        // publish one focused, high-signal GlanceCard + Drawer card instead of spamming.
        let Some(tool_res) = results.iter().rev().find(|r| {
            r.ok && matches!(
                r.name.as_str(),
                "get_usage_metrics"
                    | "system_inspect"
                    | "monitor_control"
                    | "audio_device"
                    | "omarchy_utility"
                    | "get_desktop_status"
                    | "web_search"
                    | "screen_inspect"
                    | "browser_read_page"
                    | "write_clipboard"
                    | "memory_list"
                    | "memory_save"
                    | "memory_forget"
                    | "timer_set"
                    | "timer_list"
                    | "timer_cancel"
            )
        }) else {
            return;
        };

        match tool_res.name.as_str() {
            "memory_list" | "memory_save" | "memory_forget" => {
                if !privacy_mode {
                    let _ = self.publish_memories_card(true).await;
                }
                return;
            }
            "timer_set" | "timer_list" => {
                self.publish_timers_card(true);
                self.refresh_usage_summary().await;
                return;
            }
            "timer_cancel" => {
                self.refresh_usage_summary().await;
                if self.ui.timers.active_count() == 0 {
                    self.clear_timers_card();
                } else {
                    self.publish_timers_card(true);
                }
                return;
            }
            "monitor_control" => {
                if let Some((s, p, key)) =
                    build_a2ui_card_for_tool_result(tool_res, spoken_reply, privacy_mode, &home)
                {
                    self.publish_response_card(s, p, Some(key), true);
                } else {
                    let _ = self.publish_monitors_card(true).await;
                }
                return;
            }
            "audio_device" => {
                if let Some((s, p, key)) =
                    build_a2ui_card_for_tool_result(tool_res, spoken_reply, privacy_mode, &home)
                {
                    self.publish_response_card(s, p, Some(key), true);
                } else {
                    let _ = self.publish_audio_card(true).await;
                }
                return;
            }
            _ => {}
        }

        if let Some((surface, payload, dedup_key)) =
            build_a2ui_card_for_tool_result(tool_res, spoken_reply, privacy_mode, &home)
        {
            self.publish_response_card(surface, payload, Some(dedup_key), true);
        }
    }

    pub(crate) async fn deliver_timer_completion(self: &Arc<Self>, done: TimerCompletion) {
        let msg = format!("Timer done: {}.", done.label);
        self.notify_status(&msg);
        self.refresh_usage_summary().await;
        let remaining_active = self.ui.timers.active_count();
        let overlay_active = self.ui.registry.snapshot().0.is_some();
        if remaining_active == 0 {
            self.clear_timers_card();
        } else {
            // Keep the Drawer active-timers card synchronized without stealing GlanceCard or
            // colliding with a modal ApprovalOverlay.
            self.publish_timers_card(false);
        }
        // Always update the Drawer with a concise "Timer Done" cue (including remaining count when
        // 2+ timers were running). When a modal ApprovalOverlay is active, defer the GlanceCard
        // pop-up until the quiet slot so it never competes with the overlay.
        self.publish_timer_done_card(&done.label, remaining_active, !overlay_active);

        // Wait for a quiet slot (never chime or speak over active PTT recording, open wake-word
        // capture, follow-up listening, an active turn, or a modal ApprovalOverlay) and retry on
        // PTT/wake race.
        loop {
            while self.voice.ptt.is_active()
                || self.voice.audio.is_ptt_active()
                || self.voice.wake_hold.is_active()
                || self.is_awaiting_followup()
                || self.ui.registry.snapshot().0.is_some()
            {
                tokio::select! {
                    _ = self.shutdown.cancelled() => return,
                    _ = tokio::time::sleep(Duration::from_millis(50)) => {}
                }
            }

            let gate = tokio::select! {
                _ = self.shutdown.cancelled() => return,
                g = self.brain.turn_mutex.lock() => g,
            };

            if self.shutdown.is_cancelled() {
                drop(gate);
                return;
            }

            if self.voice.ptt.is_active()
                || self.voice.audio.is_ptt_active()
                || self.voice.wake_hold.is_active()
                || self.is_awaiting_followup()
                || self.ui.registry.snapshot().0.is_some()
            {
                drop(gate);
                tokio::select! {
                    _ = self.shutdown.cancelled() => return,
                    _ = tokio::time::sleep(Duration::from_millis(50)) => continue,
                }
            }

            if overlay_active {
                self.publish_timer_done_card(&done.label, self.ui.timers.active_count(), true);
            }

            let (turn_seq, turn_cancel) = self.install_turn_cancel();
            let speaking_guard = self.voice.submap.enter().await;
            let _wake_pause = WakeDuplexPauseGuard::new(self);
            self.spawn_tts_prewarm();
            let chime_cancelled = tokio::select! {
                biased;
                _ = self.shutdown.cancelled() => true,
                _ = turn_cancel.cancelled() => true,
                _ = self.voice.audio.play_chime(ChimeKind::WakeStart) => false,
            };
            if !chime_cancelled && !turn_cancel.is_cancelled() && !self.shutdown.is_cancelled() {
                let shutdown_tok = self.shutdown.clone();
                let speak_cancel = turn_cancel.clone();
                let bridge = tokio::spawn(async move {
                    shutdown_tok.cancelled().await;
                    speak_cancel.cancel();
                });
                tokio::select! {
                    _ = self.shutdown.cancelled() => {
                        turn_cancel.cancel();
                    }
                    _ = self.speak_single(&msg, turn_cancel.clone()) => {}
                }
                bridge.abort();
            }
            drop(_wake_pause);
            speaking_guard.release().await;
            self.clear_turn_cancel(turn_seq);
            drop(gate);
            break;
        }
    }

    pub(crate) async fn deliver_job_announcement(self: &Arc<Self>, ann: CoalescedAnnouncement) {
        self.set_last_announced_job(&ann.job_id);
        self.notify_status(&ann.message);

        if !ann.speak || !self.config_snapshot().jobs.announce_on_complete {
            self.ui
                .publisher
                .announce_job(&ann.job_id, &ann.title, ann.status, &ann.message);
            return;
        }

        let (turn_seq, turn_cancel) = self.install_turn_cancel();
        let ann_gen = self.ui.publisher.begin_job_announcement(
            &ann.job_id,
            &ann.title,
            ann.status,
            &ann.message,
        );
        let speaking_guard = self.voice.submap.enter().await;
        let _ = self.speak_single(&ann.message, turn_cancel).await;
        speaking_guard.release().await;
        self.clear_turn_cancel(turn_seq);
        self.ui.publisher.finish_job_announcement(ann_gen);
    }

    pub(crate) fn dismiss_active_overlay(&self) -> bool {
        cancel_overlay_expiry(&self.ui.overlay_expiry_cancel);
        deny_all_pending_browser_approvals(&self.delegation.pending_browser_approvals);
        let cleared = self.ui.registry.clear_overlay();
        if cleared {
            self.sync_ui_surfaces();
        }
        cleared
    }

    pub(crate) fn attach_job_diff_surface(&self, detail: &JobDetail, conflict_note: Option<&str>) {
        if detail.job.worktree_state.as_deref() != Some("pending_review") {
            return;
        }
        let diff_stat = detail
            .job
            .diff_stat
            .as_deref()
            .unwrap_or("Isolated worktree changes ready");
        let surface = build_job_diff_surface(
            &detail.job.id,
            &detail.job.title,
            &detail.job.harness,
            diff_stat,
            detail.diff_preview.as_deref(),
            conflict_note,
            Utc::now().timestamp_millis(),
        );
        let dedup_key = format!("job_diff:{}", detail.job.id);
        if let Err(err) = self.ui.registry.register(
            surface,
            SurfacePayload::JobDiff {
                job_id: detail.job.id.clone(),
            },
            Some(dedup_key),
        ) {
            warn!(job_id = %detail.job.id, error = %err, "Failed to register A2UI job diff surface");
            return;
        }
        self.sync_ui_surfaces();
    }

    pub(crate) async fn rehydrate_pending_worktree_diff_cards_async(&self) {
        let jobs = self.delegation.jobs.clone();
        let pending_details = tokio::task::spawn_blocking(move || {
            let recent = jobs
                .recent_terminal_jobs(MAX_RECENT_JOBS)
                .unwrap_or_default();
            let mut details = Vec::new();
            for summary in recent.into_iter().rev() {
                if summary.worktree_state.as_deref() == Some("pending_review") {
                    if let Ok(detail) = jobs.get_job(Some(&summary.id)) {
                        details.push(detail);
                    }
                }
            }
            details
        })
        .await
        .unwrap_or_default();
        for detail in pending_details {
            self.attach_job_diff_surface(&detail, None);
        }
    }

    pub(crate) async fn prune_stale_job_diff_surfaces_async(&self) {
        // Phase 1: Snapshot JobDiff IDs under a brief registry lock (no SQLite under lock).
        let mut candidate_job_ids: Vec<String> = Vec::new();
        let _ = self.ui.registry.retain_drawer(|_, payload| {
            if let SurfacePayload::JobDiff { job_id } = payload {
                candidate_job_ids.push(job_id.clone());
            }
            true
        });
        if candidate_job_ids.is_empty() {
            return;
        }
        // Phase 2: Query SQLite on a blocking thread with zero registry lock held.
        let jobs = self.delegation.jobs.clone();
        let stale_job_ids: HashSet<String> = tokio::task::spawn_blocking(move || {
            candidate_job_ids
                .into_iter()
                .filter(|job_id| {
                    !jobs
                        .get_job(Some(job_id))
                        .is_ok_and(|d| d.job.worktree_state.as_deref() == Some("pending_review"))
                })
                .collect()
        })
        .await
        .unwrap_or_default();
        if stale_job_ids.is_empty() {
            return;
        }
        // Phase 3: Remove only confirmed-stale IDs (preserving any concurrently-added fresh card).
        let removed = self.ui.registry.retain_drawer(|_, payload| match payload {
            SurfacePayload::JobDiff { job_id } => !stale_job_ids.contains(job_id),
            _ => true,
        });
        if removed {
            self.sync_ui_surfaces();
        }
    }

    pub(crate) async fn handle_ui_action(
        &self,
        surface_id: String,
        action_id: String,
        nonce: String,
    ) -> IpcResponse {
        let was_glance = self
            .ui
            .registry
            .active_glance()
            .is_some_and(|g| g.surface_id == surface_id);
        let consumed = match self
            .ui
            .registry
            .consume_action(&surface_id, &action_id, &nonce)
        {
            Ok(c) => c,
            Err(err) => {
                // Ensure any just-expired surface is flushed out of ui_state.json immediately.
                self.sync_ui_surfaces();
                return IpcResponse::Error {
                    message: err.to_string(),
                };
            }
        };

        // For Overlays, flush removal to ui_state.json IMMEDIATELY BEFORE running any slower
        // job submission so ApprovalOverlay releases WlrKeyboardFocus.Exclusive within <5ms.
        // For Drawer cards (e.g. open_terminal / apply / discard), the single-use nonce is already
        // atomically consumed in memory above (blocking replay/double-click), while delaying the
        // ui_state.json write until completion prevents QML Repeater from destroying the card and
        // its running Process before `onActionCompleted` fires.
        if consumed.placement == A2UiPlacement::Overlay {
            cancel_overlay_expiry(&self.ui.overlay_expiry_cancel);
            self.sync_ui_surfaces();
        }

        let resp = self
            .dispatch_consumed_ui_action(
                consumed.payload,
                &consumed.action_id,
                &consumed.surface,
                was_glance,
            )
            .await;

        if consumed.placement == A2UiPlacement::Drawer {
            self.sync_ui_surfaces();
        }
        resp
    }

    async fn dispatch_consumed_ui_action(
        &self,
        payload: SurfacePayload,
        action_id: &str,
        surface: &A2UiSurface,
        was_glance: bool,
    ) -> IpcResponse {
        match (payload, action_id) {
            (SurfacePayload::ExecuteApproval { request }, "approve_execute") => {
                self.handle_ui_execute_approval(request, false).await
            }
            (SurfacePayload::ExecuteApproval { request }, "run_plan_only") => {
                self.handle_ui_execute_approval(request, true).await
            }
            (SurfacePayload::ExecuteApproval { .. }, "deny") => IpcResponse::Ok {
                message: "Denied background execute request.".to_string(),
            },
            (SurfacePayload::ExecuteFollowupApproval { job_id, message }, "approve_execute") => {
                self.handle_ui_execute_followup_approval(&job_id, &message)
                    .await
            }
            (SurfacePayload::ExecuteFollowupApproval { .. }, "deny") => IpcResponse::Ok {
                message: "Denied background execute follow-up.".to_string(),
            },
            (
                SurfacePayload::BrowserActionApproval { pending_id, .. },
                "approve_browser" | "approve",
            ) => self.resolve_browser_approval(&pending_id, true),
            (SurfacePayload::BrowserActionApproval { pending_id, .. }, "deny") => {
                self.resolve_browser_approval(&pending_id, false)
            }
            (SurfacePayload::JobDiff { job_id }, act) => {
                self.handle_ui_job_diff_action(&job_id, act).await
            }
            (
                SurfacePayload::CrashTriage {
                    pid,
                    comm,
                    exe,
                    signal,
                },
                "diagnose_crash",
            ) => {
                self.handle_ui_diagnose_crash(pid, &comm, &exe, &signal)
                    .await
            }
            (SurfacePayload::CrashTriage { .. }, "dismiss")
            | (SurfacePayload::Info, "dismiss")
            | (SurfacePayload::InfoCard, "dismiss")
            | (SurfacePayload::UsageMetrics, "dismiss")
            | (SurfacePayload::MonitorQuickControl, "dismiss")
            | (SurfacePayload::AudioQuickControl { .. }, "dismiss")
            | (SurfacePayload::MemoryList { .. }, "dismiss")
            | (SurfacePayload::TimerList { .. }, "dismiss")
            | (SurfacePayload::OpenWorkdirCard { .. }, "dismiss")
            | (SurfacePayload::FileResults { .. }, "dismiss")
            | (SurfacePayload::FilePreview { .. }, "dismiss")
            | (SurfacePayload::FileIndexStatus, "dismiss") => IpcResponse::Ok {
                message: "Dismissed surface card.".to_string(),
            },
            (SurfacePayload::UsageMetrics, act) => {
                self.handle_ui_usage_action(act, was_glance).await
            }
            (SurfacePayload::MonitorQuickControl, act) => {
                self.handle_ui_monitor_action(act, was_glance).await
            }
            (SurfacePayload::AudioQuickControl { sinks }, act) => {
                self.handle_ui_audio_action(&sinks, act, was_glance).await
            }
            (SurfacePayload::MemoryList { memory_ids }, act) => {
                self.handle_ui_memory_action(&memory_ids, act, was_glance)
                    .await
            }
            (SurfacePayload::TimerList { timer_ids }, act) => {
                self.handle_ui_timer_action(&timer_ids, act, was_glance)
                    .await
            }
            (SurfacePayload::OpenWorkdirCard { workdir }, "open_workdir") => {
                self.handle_ui_open_workdir(&workdir)
            }
            (
                payload @ (SurfacePayload::FileResults { .. } | SurfacePayload::FilePreview { .. }),
                act,
            ) => {
                execute_file_ui_action(
                    FileUiActionInput {
                        payload: &payload,
                        action_id: act,
                        consumed_surface: Some(surface),
                        was_glance,
                    },
                    self.storage.file_index.as_ref(),
                    FileSurfaceUiCtx {
                        surfaces: &self.ui.registry,
                        glance_expiry_cancel: &self.ui.glance_expiry_cancel,
                        ui: &self.ui.publisher,
                    },
                    self.config_snapshot().ledger.privacy_mode,
                )
                .await
            }
            (SurfacePayload::FileIndexStatus, "reindex") => {
                let max_embedded_files = self.config_snapshot().embeddings.max_embedded_files;
                let embed_on_complete = self.storage.embedder.is_available().then(|| {
                    (
                        Arc::clone(&self.storage.embedder),
                        Arc::clone(&self.storage.embed_sync_busy),
                        self.shutdown.clone(),
                        Arc::clone(&self.shutdown_cancel),
                        max_embedded_files,
                    )
                });
                execute_file_index_status_reindex_ui_action(
                    self.storage.file_index.as_ref(),
                    &self.storage.reindex_in_flight,
                    FileSurfaceUiCtx {
                        surfaces: &self.ui.registry,
                        glance_expiry_cancel: &self.ui.glance_expiry_cancel,
                        ui: &self.ui.publisher,
                    },
                    was_glance,
                    embed_on_complete,
                )
            }
            (_, other) => IpcResponse::Error {
                message: format!("Unsupported action '{other}' for surface."),
            },
        }
    }

    async fn handle_ui_execute_approval(
        &self,
        mut request: SubmitJobRequest,
        plan_only: bool,
    ) -> IpcResponse {
        if !self.config_snapshot().jobs.enabled {
            return IpcResponse::Error {
                message: "Background job delegation is disabled in config.".to_string(),
            };
        }
        if plan_only {
            request.mode = JobMode::Plan;
        }
        match self.delegation.jobs.submit_job(request).await {
            Ok(job) => {
                self.refresh_ui_jobs_async().await;
                IpcResponse::JobSubmitted(Box::new(job))
            }
            Err(err) => IpcResponse::Error {
                message: err.to_string(),
            },
        }
    }

    async fn handle_ui_execute_followup_approval(
        &self,
        job_id: &str,
        message: &str,
    ) -> IpcResponse {
        if !self.config_snapshot().jobs.enabled {
            return IpcResponse::Error {
                message: "Background job delegation is disabled in config.".to_string(),
            };
        }
        match self
            .delegation
            .jobs
            .submit_followup(Some(job_id), message)
            .await
        {
            Ok(job) => {
                self.refresh_ui_jobs_async().await;
                IpcResponse::JobSubmitted(Box::new(job))
            }
            Err(err) => IpcResponse::Error {
                message: err.to_string(),
            },
        }
    }

    fn resolve_browser_approval(&self, pending_id: &str, approved: bool) -> IpcResponse {
        if let Some(tx) = self
            .delegation
            .pending_browser_approvals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(pending_id)
        {
            let _ = tx.send(approved);
        }
        IpcResponse::Ok {
            message: if approved {
                "Approved browser action.".to_string()
            } else {
                "Denied browser action.".to_string()
            },
        }
    }

    async fn handle_ui_job_diff_action(&self, job_id: &str, action_id: &str) -> IpcResponse {
        match action_id {
            "apply_changes" => match self.apply_worktree_job(Some(job_id)).await {
                Ok(job) => {
                    self.refresh_ui_jobs_async().await;
                    IpcResponse::Ok {
                        message: format!(
                            "Applied changes from job {} ({}).",
                            &job.id[..job.id.len().min(8)],
                            job.title
                        ),
                    }
                }
                Err(err) => {
                    self.refresh_ui_jobs_async().await;
                    if let Ok(detail) = self.get_job_async(Some(job_id.to_string())).await {
                        if detail.job.worktree_state.as_deref() == Some("pending_review") {
                            // Re-mint card with a fresh nonce & conflict note so user can Open or Discard.
                            self.attach_job_diff_surface(&detail, Some(&err));
                        }
                    }
                    IpcResponse::Error { message: err }
                }
            },
            "open_terminal" => {
                let res = self.delegation.jobs.open_job_terminal(Some(job_id)).await;
                self.refresh_ui_jobs_async().await;
                // Re-mint card with a fresh single-use nonce if worktree is still pending review
                // (old nonce remains consumed and unreplayable!).
                if let Ok(detail) = self.get_job_async(Some(job_id.to_string())).await {
                    if detail.job.worktree_state.as_deref() == Some("pending_review") {
                        self.attach_job_diff_surface(&detail, None);
                    }
                }
                match res {
                    Ok(job) => IpcResponse::Ok {
                        message: format!(
                            "Opened job {} ({}) in terminal.",
                            &job.id[..job.id.len().min(8)],
                            job.title
                        ),
                    },
                    Err(err) => IpcResponse::Error {
                        message: err.to_string(),
                    },
                }
            }
            "discard_worktree" => match self.discard_worktree_job(Some(job_id)).await {
                Ok(job) => {
                    self.refresh_ui_jobs_async().await;
                    IpcResponse::Ok {
                        message: format!(
                            "Discarded worktree changes from job {} ({}).",
                            &job.id[..job.id.len().min(8)],
                            job.title
                        ),
                    }
                }
                Err(err) => {
                    self.refresh_ui_jobs_async().await;
                    // If discard failed and the worktree is still pending_review, re-mint
                    // the card with the error note & a fresh nonce rather than stranding it.
                    if let Ok(detail) = self.get_job_async(Some(job_id.to_string())).await {
                        if detail.job.worktree_state.as_deref() == Some("pending_review") {
                            self.attach_job_diff_surface(&detail, Some(&err));
                        }
                    }
                    IpcResponse::Error { message: err }
                }
            },
            "dismiss" => IpcResponse::Ok {
                message: "Dismissed diff card (pending worktree can still be managed via `orca-ctl job-apply` / `job-discard`).".to_string(),
            },
            other => IpcResponse::Error {
                message: format!("Unsupported action '{other}' for surface."),
            },
        }
    }

    async fn handle_ui_diagnose_crash(
        &self,
        pid: u32,
        comm: &str,
        exe: &str,
        signal: &str,
    ) -> IpcResponse {
        if !self.config_snapshot().jobs.enabled {
            return IpcResponse::Error {
                message: "Background job delegation is disabled in config.".to_string(),
            };
        }
        let goal = build_crash_diagnose_goal(pid, comm, exe, signal);
        let req = SubmitJobRequest {
            goal,
            workdir: self.crash_diagnose_workdir(),
            mode: JobMode::Plan,
            effort: JobEffort::Medium,
            harness: Some("agy".to_string()),
        };
        match self.delegation.jobs.submit_job(req).await {
            Ok(job) => {
                self.refresh_ui_jobs_async().await;
                IpcResponse::JobSubmitted(Box::new(job))
            }
            Err(err) => IpcResponse::Error {
                message: err.to_string(),
            },
        }
    }

    async fn handle_ui_usage_action(&self, act: &str, was_glance: bool) -> IpcResponse {
        let window_days = match act {
            "window_1" => Some(Some(1)),
            "window_7" => Some(Some(7)),
            "window_30" => Some(Some(30)),
            "window_all" => Some(None),
            _ => None,
        };
        match window_days {
            Some(w) => match self.publish_usage_card(w, was_glance).await {
                Ok(report) => IpcResponse::Ok {
                    message: format!("Updated usage card ({}).", report.window_label),
                },
                Err(err) => IpcResponse::Error { message: err },
            },
            None => IpcResponse::Error {
                message: format!("Unsupported usage action '{act}'."),
            },
        }
    }

    async fn handle_ui_monitor_action(&self, act: &str, was_glance: bool) -> IpcResponse {
        let args = match act {
            "swap_sides" => serde_json::json!({ "action": "swap_sides" }),
            "mirror_toggle" => serde_json::json!({
                "action": "mirror",
                "state": "toggle"
            }),
            other => {
                return IpcResponse::Error {
                    message: format!("Unsupported action '{other}' for surface."),
                };
            }
        };
        match exec_monitor_control(&args).await {
            Ok((summary, _)) => {
                let _ = self.publish_monitors_card(was_glance).await;
                IpcResponse::Ok { message: summary }
            }
            Err(err) => {
                let _ = self.publish_monitors_card(was_glance).await;
                IpcResponse::Error { message: err }
            }
        }
    }

    async fn handle_ui_audio_action(
        &self,
        sinks: &[(String, String, String)],
        act: &str,
        was_glance: bool,
    ) -> IpcResponse {
        if let Some(idx) = SurfacePayload::parse_indexed_action(act, "switch_", sinks.len().min(6))
        {
            let (node_id, sink_name, label) = &sinks[idx];
            match set_audio_output_sink_direct(node_id, sink_name, &self.sandbox_config).await {
                Ok(()) => {
                    let _ = self.refresh_builtin_speaker_status(true).await;
                    let _ = self.publish_audio_card(was_glance).await;
                    IpcResponse::Ok {
                        message: format!("Switched audio output to {label}."),
                    }
                }
                Err(err) => {
                    let _ = self.publish_audio_card(was_glance).await;
                    IpcResponse::Error { message: err }
                }
            }
        } else {
            IpcResponse::Error {
                message: format!("Unsupported audio action '{act}'."),
            }
        }
    }

    async fn handle_ui_memory_action(
        &self,
        memory_ids: &[String],
        act: &str,
        was_glance: bool,
    ) -> IpcResponse {
        if let Some(idx) =
            SurfacePayload::parse_indexed_action(act, "forget_", memory_ids.len().min(8))
        {
            let target_id = memory_ids[idx].clone();
            let ledger = self.storage.ledger.clone();
            match tokio::task::spawn_blocking(move || ledger.forget_memory(&target_id)).await {
                Ok(Ok(Some(_))) => {
                    let _ = self.publish_memories_card(was_glance).await;
                    IpcResponse::Ok {
                        message: "Forgot personal memory.".to_string(),
                    }
                }
                Ok(Ok(None)) => {
                    let _ = self.publish_memories_card(was_glance).await;
                    IpcResponse::Error {
                        message: "Memory already removed.".to_string(),
                    }
                }
                Ok(Err(err)) => IpcResponse::Error {
                    message: err.to_string(),
                },
                Err(err) => IpcResponse::Error {
                    message: format!("memory forget task failed: {err}"),
                },
            }
        } else {
            IpcResponse::Error {
                message: format!("Unsupported memory action '{act}'."),
            }
        }
    }

    async fn handle_ui_timer_action(
        &self,
        timer_ids: &[String],
        act: &str,
        was_glance: bool,
    ) -> IpcResponse {
        if let Some(idx) =
            SurfacePayload::parse_indexed_action(act, "cancel_", timer_ids.len().min(8))
        {
            let target_id = &timer_ids[idx];
            match self.ui.timers.cancel_timer(Some(target_id)) {
                Ok(cancelled) => {
                    self.refresh_usage_summary().await;
                    if self.ui.timers.active_count() == 0 {
                        self.clear_timers_card();
                    } else {
                        self.publish_timers_card(was_glance);
                    }
                    IpcResponse::Ok {
                        message: format!("Cancelled {} timer.", cancelled.label),
                    }
                }
                Err(_) => {
                    self.refresh_usage_summary().await;
                    if self.ui.timers.active_count() == 0 {
                        self.clear_timers_card();
                    } else {
                        self.publish_timers_card(was_glance);
                    }
                    IpcResponse::Error {
                        message: "Timer already finished or cancelled.".to_string(),
                    }
                }
            }
        } else {
            IpcResponse::Error {
                message: format!("Unsupported timer action '{act}'."),
            }
        }
    }

    fn handle_ui_open_workdir(&self, workdir: &str) -> IpcResponse {
        let home = host_home_dir();
        let cfg = self.config_snapshot();
        match validate_open_workdir_path(workdir, &cfg.jobs.allowed_workdirs, &home) {
            Ok(validated) => {
                match open_plain_terminal_with_config(Some(&validated), &self.sandbox_config) {
                    Ok(()) => IpcResponse::Ok {
                        message: format!(
                            "Opened terminal in {}.",
                            display_path_with_tilde(&validated)
                        ),
                    },
                    Err(err) => IpcResponse::Error {
                        message: err.to_string(),
                    },
                }
            }
            Err(err) => IpcResponse::Error {
                message: format!("Refused to open workdir: {err}"),
            },
        }
    }
}
