//! IPC request dispatcher decomposed into cohesive per-domain handler methods.

use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use tracing::warn;

use orca::browser::{BrowserGoalOptions, DEFAULT_MAX_ELEMENTS, DEFAULT_MAX_TEXT_CHARS};
use orca::config::expand_tilde;
use orca::files::{expand_tilde_path, format_size_label, FileKind, FileSearchQuery};
use orca::ipc::{IpcRequest, IpcResponse};
use orca::ledger::{validate_export_path, ExportDatasetOptions, ExportFormat};
use orca::memory::normalize_routine_phrase;
use orca::types::{
    BrainProviderKind, BrowserBadgesAction, GlowMode, JobEffort, JobMode, RuntimeMode,
    SubmitJobRequest, TriggerMode, UsageTimeframe, WakeAction,
};
use orca::ui_state::UiTriggerMode;

use super::bridges::{format_memory_graph_ipc_text, format_memory_recall_ipc_text};
use super::file_surfaces::{
    execute_file_reindex_with_progress, execute_file_stats_ipc, format_file_open_spoken,
    format_files_find_ipc_output, publish_file_preview_surface_shared,
    publish_file_results_surface_shared, sanitize_terminal_single_line,
};
use super::state::DaemonState;
use super::surfaces::{
    execute_validated_routine, is_cancel_all_timers_target, propagate_routine_privacy_and_taint,
};
use super::turn::TurnInput;

enum StatusAndVoiceReq {
    PttStart,
    PttStop,
    PttToggle,
    Wake { action: WakeAction },
    Ask { text: String, speak: bool },
    Cancel,
    Status,
    ResetThread,
    SetConversationMode { enabled: Option<bool> },
    DuplexStatus,
}

enum JobsReq {
    List {
        limit: usize,
    },
    Run {
        goal: String,
        workdir: Option<PathBuf>,
        mode: JobMode,
        effort: JobEffort,
        harness: Option<String>,
    },
    Show {
        job_id: Option<String>,
    },
    Cancel {
        job_id: Option<String>,
    },
    Open {
        job_id: Option<String>,
    },
    Followup {
        job_id: Option<String>,
        message: String,
    },
    Apply {
        job_id: Option<String>,
    },
    Discard {
        job_id: Option<String>,
    },
}

enum FilesAndMemoryReq {
    MemoryList {
        query: Option<String>,
        limit: usize,
    },
    MemoryAdd {
        content: String,
        category: Option<String>,
        pinned: bool,
    },
    MemoryForget {
        id_or_query: String,
    },
    MemoryRecall {
        query: String,
        include_turns: bool,
        limit: Option<usize>,
    },
    MemoryGraph {
        query: Option<String>,
        limit: Option<usize>,
    },
    RoutineList,
    RoutineRun {
        name: String,
    },
    TimerList,
    TimerCancel {
        target: Option<String>,
    },
    FilesFind {
        query: String,
        kind: Option<FileKind>,
        folder: Option<String>,
        search_content: bool,
        limit: Option<usize>,
        card: bool,
    },
    FilesOpen {
        path: String,
        reveal: bool,
    },
    FilesPreview {
        path: String,
        card: bool,
    },
    FilesReindex,
    FilesStats {
        card: bool,
    },
}

enum BrowserAndUiReq {
    UiAction {
        surface_id: String,
        action_id: String,
        nonce: String,
    },
    NotifyCrash {
        pid: u32,
        comm: String,
        exe: String,
        signal: String,
    },
    BrowserStatus,
    BrowserTabs,
    BrowserSnapshot,
    BrowserRun {
        goal: String,
    },
    BrowserBadges {
        action: BrowserBadgesAction,
        num: Option<u32>,
    },
}

enum ConfigAndUsageReq {
    Stats,
    Tail {
        limit: usize,
    },
    MarkBad {
        id: String,
        reason: String,
    },
    ExportDataset {
        out_path: PathBuf,
        format: ExportFormat,
        since_days: Option<u32>,
        only_with_decisions: bool,
        exclude_errors: bool,
    },
    Purge {
        older_than_days: Option<u32>,
    },
    Usage {
        window_days: Option<u32>,
        timeframe: Option<UsageTimeframe>,
        publish_card: bool,
    },
    BrainStatus,
    SetBrain {
        provider: BrainProviderKind,
        model: String,
    },
    GlowStatus,
    SetGlowMode {
        mode: GlowMode,
    },
    ModeStatus,
    SetMode {
        mode: RuntimeMode,
    },
}

impl DaemonState {
    pub(crate) async fn handle_ipc(self: Arc<Self>, req: IpcRequest) -> IpcResponse {
        match req {
            // --- Voice, PTT, Wake, Duplex & Status ---
            IpcRequest::PttStart => {
                self.handle_ipc_status_and_voice(StatusAndVoiceReq::PttStart)
                    .await
            }
            IpcRequest::PttStop => {
                self.handle_ipc_status_and_voice(StatusAndVoiceReq::PttStop)
                    .await
            }
            IpcRequest::PttToggle => {
                self.handle_ipc_status_and_voice(StatusAndVoiceReq::PttToggle)
                    .await
            }
            IpcRequest::Wake { action } => {
                self.handle_ipc_status_and_voice(StatusAndVoiceReq::Wake { action })
                    .await
            }
            IpcRequest::Ask { text, speak } => {
                self.handle_ipc_status_and_voice(StatusAndVoiceReq::Ask { text, speak })
                    .await
            }
            IpcRequest::Cancel => {
                self.handle_ipc_status_and_voice(StatusAndVoiceReq::Cancel)
                    .await
            }
            IpcRequest::Status => {
                self.handle_ipc_status_and_voice(StatusAndVoiceReq::Status)
                    .await
            }
            IpcRequest::TestVoice => self.test_local_voice().await,
            IpcRequest::Thread => {
                let view = self.live_thread_view();
                IpcResponse::Thread {
                    turns: view.as_ref().map_or(0, |v| v.turns),
                    remaining_ms: view.as_ref().map_or(0, |v| v.remaining_ms),
                    post_draft: view.and_then(|v| v.post_draft),
                }
            }
            IpcRequest::ResetThread => {
                self.handle_ipc_status_and_voice(StatusAndVoiceReq::ResetThread)
                    .await
            }
            IpcRequest::SetConversationMode { enabled } => {
                self.handle_ipc_status_and_voice(StatusAndVoiceReq::SetConversationMode { enabled })
                    .await
            }
            IpcRequest::DuplexStatus => {
                self.handle_ipc_status_and_voice(StatusAndVoiceReq::DuplexStatus)
                    .await
            }

            // --- Delegated Background Jobs ---
            IpcRequest::JobList { limit } => self.handle_ipc_jobs(JobsReq::List { limit }).await,
            IpcRequest::JobRun {
                goal,
                workdir,
                mode,
                effort,
                harness,
            } => {
                self.handle_ipc_jobs(JobsReq::Run {
                    goal,
                    workdir,
                    mode,
                    effort,
                    harness,
                })
                .await
            }
            IpcRequest::JobShow { job_id } => self.handle_ipc_jobs(JobsReq::Show { job_id }).await,
            IpcRequest::JobCancel { job_id } => {
                self.handle_ipc_jobs(JobsReq::Cancel { job_id }).await
            }
            IpcRequest::JobOpen { job_id } => self.handle_ipc_jobs(JobsReq::Open { job_id }).await,
            IpcRequest::JobFollowup { job_id, message } => {
                self.handle_ipc_jobs(JobsReq::Followup { job_id, message })
                    .await
            }
            IpcRequest::JobApply { job_id } => {
                self.handle_ipc_jobs(JobsReq::Apply { job_id }).await
            }
            IpcRequest::JobDiscard { job_id } => {
                self.handle_ipc_jobs(JobsReq::Discard { job_id }).await
            }

            // --- Files, Memory, Routines & Timers ---
            IpcRequest::MemoryList { query, limit } => {
                self.handle_ipc_files_and_memory(FilesAndMemoryReq::MemoryList { query, limit })
                    .await
            }
            IpcRequest::MemoryAdd {
                content,
                category,
                pinned,
            } => {
                self.handle_ipc_files_and_memory(FilesAndMemoryReq::MemoryAdd {
                    content,
                    category,
                    pinned,
                })
                .await
            }
            IpcRequest::MemoryForget { id_or_query } => {
                self.handle_ipc_files_and_memory(FilesAndMemoryReq::MemoryForget { id_or_query })
                    .await
            }
            IpcRequest::MemoryRecall {
                query,
                include_turns,
                limit,
            } => {
                self.handle_ipc_files_and_memory(FilesAndMemoryReq::MemoryRecall {
                    query,
                    include_turns,
                    limit,
                })
                .await
            }
            IpcRequest::MemoryGraph { query, limit } => {
                self.handle_ipc_files_and_memory(FilesAndMemoryReq::MemoryGraph { query, limit })
                    .await
            }
            IpcRequest::RoutineList => {
                self.handle_ipc_files_and_memory(FilesAndMemoryReq::RoutineList)
                    .await
            }
            IpcRequest::RoutineRun { name } => {
                self.handle_ipc_files_and_memory(FilesAndMemoryReq::RoutineRun { name })
                    .await
            }
            IpcRequest::TimerList => {
                self.handle_ipc_files_and_memory(FilesAndMemoryReq::TimerList)
                    .await
            }
            IpcRequest::TimerCancel { target } => {
                self.handle_ipc_files_and_memory(FilesAndMemoryReq::TimerCancel { target })
                    .await
            }
            IpcRequest::FilesFind {
                query,
                kind,
                folder,
                search_content,
                limit,
                card,
            } => {
                self.handle_ipc_files_and_memory(FilesAndMemoryReq::FilesFind {
                    query,
                    kind,
                    folder,
                    search_content,
                    limit,
                    card,
                })
                .await
            }
            IpcRequest::FilesOpen { path, reveal } => {
                self.handle_ipc_files_and_memory(FilesAndMemoryReq::FilesOpen { path, reveal })
                    .await
            }
            IpcRequest::FilesPreview { path, card } => {
                self.handle_ipc_files_and_memory(FilesAndMemoryReq::FilesPreview { path, card })
                    .await
            }
            IpcRequest::FilesReindex => {
                self.handle_ipc_files_and_memory(FilesAndMemoryReq::FilesReindex)
                    .await
            }
            IpcRequest::FilesStats { card } => {
                self.handle_ipc_files_and_memory(FilesAndMemoryReq::FilesStats { card })
                    .await
            }

            // --- Browser Bridge, UI Actions & Crash Events ---
            IpcRequest::UiAction {
                surface_id,
                action_id,
                nonce,
            } => {
                self.handle_ipc_browser_and_ui(BrowserAndUiReq::UiAction {
                    surface_id,
                    action_id,
                    nonce,
                })
                .await
            }
            IpcRequest::NotifyCrash {
                pid,
                comm,
                exe,
                signal,
            } => {
                self.handle_ipc_browser_and_ui(BrowserAndUiReq::NotifyCrash {
                    pid,
                    comm,
                    exe,
                    signal,
                })
                .await
            }
            IpcRequest::BrowserStatus => {
                self.handle_ipc_browser_and_ui(BrowserAndUiReq::BrowserStatus)
                    .await
            }
            IpcRequest::BrowserTabs => {
                self.handle_ipc_browser_and_ui(BrowserAndUiReq::BrowserTabs)
                    .await
            }
            IpcRequest::BrowserSnapshot => {
                self.handle_ipc_browser_and_ui(BrowserAndUiReq::BrowserSnapshot)
                    .await
            }
            IpcRequest::BrowserRun { goal } => {
                self.handle_ipc_browser_and_ui(BrowserAndUiReq::BrowserRun { goal })
                    .await
            }
            IpcRequest::BrowserBadges { action, num } => {
                self.handle_ipc_browser_and_ui(BrowserAndUiReq::BrowserBadges { action, num })
                    .await
            }

            // --- Ledger, Usage & Live Brain/Glow Config ---
            IpcRequest::Stats => {
                self.handle_ipc_config_and_usage(ConfigAndUsageReq::Stats)
                    .await
            }
            IpcRequest::Tail { limit } => {
                self.handle_ipc_config_and_usage(ConfigAndUsageReq::Tail { limit })
                    .await
            }
            IpcRequest::MarkBad { id, reason } => {
                self.handle_ipc_config_and_usage(ConfigAndUsageReq::MarkBad { id, reason })
                    .await
            }
            IpcRequest::ExportDataset {
                out_path,
                format,
                since_days,
                only_with_decisions,
                exclude_errors,
            } => {
                self.handle_ipc_config_and_usage(ConfigAndUsageReq::ExportDataset {
                    out_path,
                    format,
                    since_days,
                    only_with_decisions,
                    exclude_errors,
                })
                .await
            }
            IpcRequest::Purge { older_than_days } => {
                self.handle_ipc_config_and_usage(ConfigAndUsageReq::Purge { older_than_days })
                    .await
            }
            IpcRequest::Usage {
                window_days,
                timeframe,
                publish_card,
            } => {
                self.handle_ipc_config_and_usage(ConfigAndUsageReq::Usage {
                    window_days,
                    timeframe,
                    publish_card,
                })
                .await
            }
            IpcRequest::BrainStatus => {
                self.handle_ipc_config_and_usage(ConfigAndUsageReq::BrainStatus)
                    .await
            }
            IpcRequest::SetBrain { provider, model } => {
                self.handle_ipc_config_and_usage(ConfigAndUsageReq::SetBrain { provider, model })
                    .await
            }
            IpcRequest::GlowStatus => {
                self.handle_ipc_config_and_usage(ConfigAndUsageReq::GlowStatus)
                    .await
            }
            IpcRequest::SetGlowMode { mode } => {
                self.handle_ipc_config_and_usage(ConfigAndUsageReq::SetGlowMode { mode })
                    .await
            }
            IpcRequest::ModeStatus => {
                self.handle_ipc_config_and_usage(ConfigAndUsageReq::ModeStatus)
                    .await
            }
            IpcRequest::SetMode { mode } => {
                self.handle_ipc_config_and_usage(ConfigAndUsageReq::SetMode { mode })
                    .await
            }
        }
    }

    async fn handle_ipc_status_and_voice(self: Arc<Self>, req: StatusAndVoiceReq) -> IpcResponse {
        match req {
            StatusAndVoiceReq::PttStart => self.handle_ptt_start().await,
            StatusAndVoiceReq::PttStop => self.handle_ptt_stop().await,
            StatusAndVoiceReq::PttToggle => self.handle_ptt_toggle().await,
            StatusAndVoiceReq::Wake { action } => match self.voice.wake.apply_action(action) {
                Ok(enabled) => {
                    if !enabled {
                        self.release_wake_submap().await;
                    }
                    self.refresh_ui_metadata_async().await;
                    let state_str = if enabled { "on" } else { "off" };
                    self.notify_status(&format!("Wake word {state_str}"));
                    IpcResponse::Ok {
                        message: format!("Wake word is now {state_str}."),
                    }
                }
                Err(err) => IpcResponse::Error {
                    message: err.to_string(),
                },
            },
            StatusAndVoiceReq::Ask { text, speak } => {
                let trimmed = text.trim();
                if trimmed.is_empty() {
                    return IpcResponse::Error {
                        message: "empty utterance".to_string(),
                    };
                }
                if speak {
                    self.spawn_tts_prewarm();
                }
                let turn = self
                    .run_turn_and_duplex_followups_returning_first(
                        TurnInput {
                            trigger_mode: TriggerMode::CliText,
                            ui_trigger: UiTriggerMode::Cli,
                            wake_score: None,
                            transcript_raw: trimmed.to_string(),
                            latency_asr_ms: None,
                            audio_duration_ms: None,
                            speak,
                            duplex_enabled: speak,
                        },
                        None,
                        None,
                    )
                    .await;
                IpcResponse::Turn(Box::new(turn))
            }
            StatusAndVoiceReq::Cancel => self.handle_cancel().await,
            StatusAndVoiceReq::Status => {
                let _ = self.refresh_builtin_speaker_status(false).await;
                IpcResponse::Status(self.status_async().await)
            }
            StatusAndVoiceReq::ResetThread => {
                self.reset_conversation_thread().await;
                IpcResponse::Ok {
                    message: "Started a new conversation topic.".to_string(),
                }
            }
            StatusAndVoiceReq::SetConversationMode { enabled } => {
                // Select the owner atomically with the switch. Never cancel
                // a new PTT or conversation that started after this request.
                let (new_mode, closing) = {
                    let live = self
                        .voice
                        .live_conversation
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    let mode = &self.voice.conversation_mode;
                    let new_mode = match enabled {
                        Some(value) => {
                            mode.store(value, Ordering::SeqCst);
                            value
                        }
                        None => !mode.fetch_xor(true, Ordering::SeqCst),
                    };
                    (new_mode, if new_mode { None } else { live.clone() })
                };
                if let Some(capture) = closing {
                    if !capture.stop(std::time::Duration::from_secs(2)).await {
                        self.ui.publisher.update_duplex_state(
                            self.is_conversation_mode(),
                            self.is_duplex_barge_in_armed(),
                        );
                        return IpcResponse::Error {
                            message: "Conversation off. Microphone shutdown is still pending."
                                .into(),
                        };
                    }
                }
                let (aec_active, builtin_speaker_active) = self.refresh_duplex_status().await;
                let vad_loaded = self.voice.vad_session.is_some();
                let duplex_barge_in_armed = self.is_duplex_barge_in_armed();
                let barge_in_paused_builtin_speaker = self
                    .config_snapshot()
                    .duplex
                    .is_barge_in_paused_for_builtin_speaker(
                        vad_loaded,
                        aec_active,
                        builtin_speaker_active,
                    );
                self.notify_status(if new_mode {
                    "Conversation mode on"
                } else {
                    "Conversation mode off"
                });
                IpcResponse::ConversationMode {
                    conversation_mode: new_mode,
                    duplex_barge_in_armed,
                    aec_active,
                    vad_loaded,
                    builtin_speaker_active,
                    barge_in_paused_builtin_speaker,
                }
            }
            StatusAndVoiceReq::DuplexStatus => {
                let (aec_active, builtin_speaker_active) = self.refresh_duplex_status().await;
                let vad_loaded = self.voice.vad_session.is_some();
                let barge_in_paused_builtin_speaker = self
                    .config_snapshot()
                    .duplex
                    .is_barge_in_paused_for_builtin_speaker(
                        vad_loaded,
                        aec_active,
                        builtin_speaker_active,
                    );
                IpcResponse::ConversationMode {
                    conversation_mode: self.is_conversation_mode(),
                    duplex_barge_in_armed: self.is_duplex_barge_in_armed(),
                    aec_active,
                    vad_loaded,
                    builtin_speaker_active,
                    barge_in_paused_builtin_speaker,
                }
            }
        }
    }

    async fn handle_ipc_jobs(&self, req: JobsReq) -> IpcResponse {
        match req {
            JobsReq::List { limit } => {
                let jobs = self.delegation.jobs.clone();
                let recent_limit = limit.max(1);
                match tokio::task::spawn_blocking(move || {
                    let active = jobs
                        .active_jobs()
                        .map_err(|err| format!("failed to list active jobs: {err}"))?;
                    let recent = jobs
                        .recent_terminal_jobs(recent_limit)
                        .map_err(|err| format!("failed to list recent jobs: {err}"))?;
                    Ok::<_, String>((active, recent))
                })
                .await
                {
                    Ok(Ok((active, recent))) => IpcResponse::Jobs { active, recent },
                    Ok(Err(message)) => IpcResponse::Error { message },
                    Err(err) => IpcResponse::Error {
                        message: format!("job list task failed: {err}"),
                    },
                }
            }
            JobsReq::Run {
                goal,
                workdir,
                mode,
                effort,
                harness,
            } => {
                if !self.config_snapshot().jobs.enabled {
                    return IpcResponse::Error {
                        message: "Background job delegation is disabled in config.".to_string(),
                    };
                }
                match self
                    .delegation
                    .jobs
                    .submit_job(SubmitJobRequest {
                        goal,
                        workdir,
                        mode,
                        effort,
                        harness,
                    })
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
            JobsReq::Show { job_id } => match self.get_job_async(job_id).await {
                Ok(detail) => IpcResponse::JobDetail(Box::new(detail)),
                Err(message) => IpcResponse::Error { message },
            },
            JobsReq::Cancel { job_id } => {
                let resolved_id = if let Some(id) =
                    job_id.as_deref().map(str::trim).filter(|s| !s.is_empty())
                {
                    Some(id.to_string())
                } else {
                    let jobs = self.delegation.jobs.clone();
                    match tokio::task::spawn_blocking(move || jobs.active_jobs()).await {
                        Ok(Ok(active)) if active.len() > 1 => {
                            let list = active
                                .iter()
                                .map(|j| format!("{} ({})", &j.id[..j.id.len().min(8)], j.title))
                                .collect::<Vec<_>>()
                                .join(", ");
                            return IpcResponse::Error {
                                message: format!(
                                    "Multiple active jobs ({list}); pass an explicit job_id."
                                ),
                            };
                        }
                        Ok(Ok(active)) if active.len() == 1 => Some(active[0].id.clone()),
                        Ok(Ok(_)) => {
                            return IpcResponse::Error {
                                message: "No active background jobs to cancel.".to_string(),
                            };
                        }
                        Ok(Err(err)) => {
                            return IpcResponse::Error {
                                message: err.to_string(),
                            };
                        }
                        Err(err) => {
                            return IpcResponse::Error {
                                message: format!("active jobs lookup task failed: {err}"),
                            };
                        }
                    }
                };
                match self
                    .delegation
                    .jobs
                    .cancel_job(resolved_id.as_deref())
                    .await
                {
                    Ok(job) => {
                        self.refresh_ui_jobs_async().await;
                        IpcResponse::Ok {
                            message: format!(
                                "Cancelled job {} ({}).",
                                &job.id[..job.id.len().min(8)],
                                job.title
                            ),
                        }
                    }
                    Err(err) => IpcResponse::Error {
                        message: err.to_string(),
                    },
                }
            }
            JobsReq::Open { job_id } => {
                match self
                    .delegation
                    .jobs
                    .open_job_terminal(job_id.as_deref())
                    .await
                {
                    Ok(job) => {
                        self.refresh_ui_jobs_async().await;
                        IpcResponse::Ok {
                            message: format!(
                                "Opened job {} ({}) in terminal.",
                                &job.id[..job.id.len().min(8)],
                                job.title
                            ),
                        }
                    }
                    Err(err) => IpcResponse::Error {
                        message: err.to_string(),
                    },
                }
            }
            JobsReq::Followup { job_id, message } => {
                if !self.config_snapshot().jobs.enabled {
                    return IpcResponse::Error {
                        message: "Background job delegation is disabled in config.".to_string(),
                    };
                }
                match self
                    .delegation
                    .jobs
                    .submit_followup(job_id.as_deref(), &message)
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
            JobsReq::Apply { job_id } => match self.apply_worktree_job(job_id.as_deref()).await {
                Ok(job) => {
                    let removed = self
                        .ui
                        .registry
                        .remove_by_dedup_key(&format!("job_diff:{}", job.id));
                    if removed {
                        self.sync_ui_surfaces();
                    }
                    self.refresh_ui_jobs_async().await;
                    IpcResponse::Ok {
                        message: format!(
                            "Applied changes from job {} ({}).",
                            &job.id[..job.id.len().min(8)],
                            job.title
                        ),
                    }
                }
                Err(err) => IpcResponse::Error { message: err },
            },
            JobsReq::Discard { job_id } => {
                match self.discard_worktree_job(job_id.as_deref()).await {
                    Ok(job) => {
                        let removed = self
                            .ui
                            .registry
                            .remove_by_dedup_key(&format!("job_diff:{}", job.id));
                        if removed {
                            self.sync_ui_surfaces();
                        }
                        self.refresh_ui_jobs_async().await;
                        IpcResponse::Ok {
                            message: format!(
                                "Discarded worktree changes from job {} ({}).",
                                &job.id[..job.id.len().min(8)],
                                job.title
                            ),
                        }
                    }
                    Err(err) => IpcResponse::Error { message: err },
                }
            }
        }
    }

    async fn handle_ipc_files_and_memory(&self, req: FilesAndMemoryReq) -> IpcResponse {
        match req {
            FilesAndMemoryReq::MemoryList { query, limit } => {
                let ledger = self.storage.ledger.clone();
                let query_owned = query
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned);
                let capped = limit.max(1);
                match tokio::task::spawn_blocking(move || match query_owned.as_deref() {
                    Some(q) => ledger.search_memories(q, capped),
                    None => ledger.list_memories(capped),
                })
                .await
                {
                    Ok(Ok(items)) => IpcResponse::Memories { items },
                    Ok(Err(err)) => IpcResponse::Error {
                        message: err.to_string(),
                    },
                    Err(err) => IpcResponse::Error {
                        message: format!("memory list task failed: {err}"),
                    },
                }
            }
            FilesAndMemoryReq::MemoryAdd {
                content,
                category,
                pinned,
            } => {
                let ledger = self.storage.ledger.clone();
                let cat = category.unwrap_or_else(|| "general".to_string());
                match tokio::task::spawn_blocking(move || {
                    ledger.save_memory(&cat, &content, pinned)
                })
                .await
                {
                    Ok(Ok(item)) => {
                        self.spawn_ledger_embed_sync(8, false);
                        IpcResponse::MemoryItem(item)
                    }
                    Ok(Err(err)) => IpcResponse::Error {
                        message: err.to_string(),
                    },
                    Err(err) => IpcResponse::Error {
                        message: format!("memory save task failed: {err}"),
                    },
                }
            }
            FilesAndMemoryReq::MemoryForget { id_or_query } => {
                let ledger = self.storage.ledger.clone();
                let query_for_err = id_or_query.clone();
                match tokio::task::spawn_blocking(move || ledger.forget_memory(&id_or_query)).await
                {
                    Ok(Ok(Some(removed))) => IpcResponse::Ok {
                        message: format!("Forgot memory: {}", removed.content),
                    },
                    Ok(Ok(None)) => IpcResponse::Error {
                        message: format!("No saved memory matched '{query_for_err}'."),
                    },
                    Ok(Err(err)) => IpcResponse::Error {
                        message: err.to_string(),
                    },
                    Err(err) => IpcResponse::Error {
                        message: format!("memory forget task failed: {err}"),
                    },
                }
            }
            FilesAndMemoryReq::MemoryRecall {
                query,
                include_turns,
                limit,
            } => {
                let ledger = self.storage.ledger.clone();
                let privacy_mode = self.config_snapshot().ledger.privacy_mode;
                let eff_limit = limit.unwrap_or(5);
                let embedder = self.active_embedder().cloned();
                match tokio::task::spawn_blocking(move || {
                    format_memory_recall_ipc_text(
                        &ledger,
                        &query,
                        include_turns,
                        eff_limit,
                        privacy_mode,
                        embedder.as_ref(),
                    )
                })
                .await
                {
                    Ok(Ok(message)) => IpcResponse::Ok { message },
                    Ok(Err(message)) => IpcResponse::Error { message },
                    Err(err) => IpcResponse::Error {
                        message: format!("memory recall task failed: {err}"),
                    },
                }
            }
            FilesAndMemoryReq::MemoryGraph { query, limit } => {
                let ledger = self.storage.ledger.clone();
                let eff_limit = limit.unwrap_or(20);
                match tokio::task::spawn_blocking(move || {
                    format_memory_graph_ipc_text(&ledger, query.as_deref(), eff_limit)
                })
                .await
                {
                    Ok(Ok(message)) => IpcResponse::Ok { message },
                    Ok(Err(message)) => IpcResponse::Error { message },
                    Err(err) => IpcResponse::Error {
                        message: format!("memory graph task failed: {err}"),
                    },
                }
            }
            FilesAndMemoryReq::RoutineList => IpcResponse::Routines {
                routines: self.load_routines_cached().routines().to_vec(),
            },
            FilesAndMemoryReq::RoutineRun { name } => {
                let store = self.load_routines_cached();
                let trimmed = name.trim();
                let norm = normalize_routine_phrase(trimmed);
                let Some(routine) = store
                    .routines()
                    .iter()
                    .find(|r| r.name.eq_ignore_ascii_case(trimmed))
                    .or_else(|| store.match_trigger(&norm))
                    .cloned()
                else {
                    return IpcResponse::Error {
                        message: format!("No saved voice routine named '{trimmed}' found."),
                    };
                };
                match execute_validated_routine(&routine, &self.brain.actions).await {
                    Ok((reply, results)) => {
                        let (safe_reply, safe_results) = propagate_routine_privacy_and_taint(
                            &routine.name,
                            reply,
                            results,
                            self.config_snapshot().ledger.privacy_mode,
                        );
                        self.publish_cards_for_turn_tools(&safe_results, &safe_reply)
                            .await;
                        IpcResponse::Ok {
                            message: safe_reply,
                        }
                    }
                    Err(message) => IpcResponse::Error { message },
                }
            }
            FilesAndMemoryReq::TimerList => IpcResponse::Timers {
                timers: self.ui.timers.list_timers(),
            },
            FilesAndMemoryReq::TimerCancel { target } => {
                if is_cancel_all_timers_target(target.as_deref()) {
                    let cancelled = self.ui.timers.cancel_all_timers();
                    self.refresh_usage_summary().await;
                    if cancelled.is_empty() {
                        IpcResponse::Ok {
                            message: "No active timers to cancel.".to_string(),
                        }
                    } else {
                        self.clear_timers_card();
                        IpcResponse::Ok {
                            message: format!("Cancelled {} timer(s).", cancelled.len()),
                        }
                    }
                } else {
                    match self.ui.timers.cancel_timer(target.as_deref()) {
                        Ok(t) => {
                            self.refresh_usage_summary().await;
                            if self.ui.timers.active_count() == 0 {
                                self.clear_timers_card();
                            } else {
                                self.publish_timers_card(false);
                            }
                            IpcResponse::Ok {
                                message: format!("Cancelled timer '{}'.", t.label),
                            }
                        }
                        Err(message) => IpcResponse::Error { message },
                    }
                }
            }
            FilesAndMemoryReq::FilesFind {
                query,
                kind,
                folder,
                search_content,
                limit,
                card,
            } => {
                let Some(ref file_index) = self.storage.file_index else {
                    return IpcResponse::Error {
                        message: "Local file index is disabled or unavailable.".to_string(),
                    };
                };
                let trimmed_q = query.trim().to_string();
                if trimmed_q.is_empty() {
                    return IpcResponse::Error {
                        message: "File search query cannot be empty.".to_string(),
                    };
                }
                let search_query = FileSearchQuery {
                    query: trimmed_q.clone(),
                    kind,
                    folder: folder
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string),
                    search_content,
                    limit: limit.unwrap_or(10).clamp(1, 50),
                };
                let idx = Arc::clone(file_index);
                let embedder = self.active_embedder().cloned();
                match tokio::task::spawn_blocking(move || {
                    idx.search_hybrid(&search_query, embedder.as_ref())
                })
                .await
                {
                    Ok(Ok(hits)) => {
                        let privacy_mode = self.config_snapshot().ledger.privacy_mode;
                        if card && !privacy_mode {
                            if let Err(err) = publish_file_results_surface_shared(
                                &self.ui.registry,
                                &self.ui.glance_expiry_cancel,
                                &self.ui.publisher,
                                &trimmed_q,
                                &hits,
                                false,
                                true,
                            ) {
                                warn!(error = %err, "Failed to publish FileResults card from IPC");
                            }
                        }
                        IpcResponse::Ok {
                            message: format_files_find_ipc_output(&trimmed_q, &hits, privacy_mode),
                        }
                    }
                    Ok(Err(err)) => IpcResponse::Error {
                        message: err.to_string(),
                    },
                    Err(err) => IpcResponse::Error {
                        message: format!("file search task failed: {err}"),
                    },
                }
            }
            FilesAndMemoryReq::FilesOpen { path, reveal } => {
                let Some(ref file_index) = self.storage.file_index else {
                    return IpcResponse::Error {
                        message: "Local file index is disabled or unavailable.".to_string(),
                    };
                };
                let expanded = expand_tilde_path(&path);
                let orig = expanded.clone();
                let idx = Arc::clone(file_index);
                match tokio::task::spawn_blocking(move || {
                    if reveal {
                        idx.reveal_path(&expanded)
                    } else {
                        idx.open_path(&expanded)
                    }
                })
                .await
                {
                    Ok(Ok(outcome)) => IpcResponse::Ok {
                        message: format!(
                            "{} ({})",
                            format_file_open_spoken(&orig, &outcome.display_path, reveal),
                            outcome.launcher
                        ),
                    },
                    Ok(Err(err)) => IpcResponse::Error {
                        message: err.to_string(),
                    },
                    Err(err) => IpcResponse::Error {
                        message: format!("file open task failed: {err}"),
                    },
                }
            }
            FilesAndMemoryReq::FilesPreview { path, card } => {
                let Some(ref file_index) = self.storage.file_index else {
                    return IpcResponse::Error {
                        message: "Local file index is disabled or unavailable.".to_string(),
                    };
                };
                let expanded = expand_tilde_path(&path);
                let idx = Arc::clone(file_index);
                match tokio::task::spawn_blocking(move || idx.preview_path(&expanded)).await {
                    Ok(Ok(preview)) => {
                        if card && !self.config_snapshot().ledger.privacy_mode {
                            if let Err(err) = publish_file_preview_surface_shared(
                                &self.ui.registry,
                                &self.ui.glance_expiry_cancel,
                                &self.ui.publisher,
                                &preview,
                                true,
                            ) {
                                warn!(error = %err, "Failed to publish FilePreview card from IPC");
                            }
                        }
                        let suffix = if preview.truncated {
                            "\n\n... (preview truncated)"
                        } else {
                            ""
                        };
                        IpcResponse::Ok {
                            message: format!(
                                "{} ({}, {})\n\n{}{}",
                                sanitize_terminal_single_line(&preview.display_path),
                                preview.kind,
                                format_size_label(preview.size_bytes),
                                preview.content,
                                suffix
                            ),
                        }
                    }
                    Ok(Err(err)) => IpcResponse::Error {
                        message: err.to_string(),
                    },
                    Err(err) => IpcResponse::Error {
                        message: format!("file preview task failed: {err}"),
                    },
                }
            }
            FilesAndMemoryReq::FilesReindex => {
                let Some(ref file_index) = self.storage.file_index else {
                    return IpcResponse::Error {
                        message: "Local file index is disabled or unavailable.".to_string(),
                    };
                };
                match execute_file_reindex_with_progress(
                    file_index,
                    &self.ui.registry,
                    &self.ui.glance_expiry_cancel,
                    &self.ui.publisher,
                    false,
                )
                .await
                {
                    Ok(status) => {
                        self.spawn_file_embed_sync(200, true);
                        IpcResponse::Ok {
                            message: format!(
                                "Reindexed {} files, {} folders, {} snippets (watched={}, degraded={}, db={}).",
                                status.total_files,
                                status.total_folders,
                                status.total_snippets,
                                status.watched_dirs,
                                status.degraded_dirs,
                                format_size_label(status.db_size_bytes),
                            ),
                        }
                    }
                    Err(message) => IpcResponse::Error { message },
                }
            }
            FilesAndMemoryReq::FilesStats { card } => {
                execute_file_stats_ipc(
                    self.storage.file_index.as_ref(),
                    &self.ui.registry,
                    &self.ui.glance_expiry_cancel,
                    &self.ui.publisher,
                    card,
                )
                .await
            }
        }
    }

    async fn handle_ipc_browser_and_ui(&self, req: BrowserAndUiReq) -> IpcResponse {
        match req {
            BrowserAndUiReq::UiAction {
                surface_id,
                action_id,
                nonce,
            } => self.handle_ui_action(surface_id, action_id, nonce).await,
            BrowserAndUiReq::NotifyCrash {
                pid,
                comm,
                exe,
                signal,
            } => {
                self.ingest_crash_notification(pid, &comm, &exe, &signal)
                    .await
                    .0
            }
            BrowserAndUiReq::BrowserStatus => {
                if let Some(ref browser) = self.delegation.browser {
                    let st = browser.status();
                    IpcResponse::BrowserStatus {
                        enabled: st.enabled,
                        connected: st.connected,
                        socket_path: st.socket_path,
                        extension_id: st.hello.as_ref().map(|h| h.extension_id.clone()),
                        extension_version: st.hello.as_ref().map(|h| h.extension_version.clone()),
                        browser_user_agent: st.hello.as_ref().map(|h| h.browser_user_agent.clone()),
                        capabilities: st.hello.map(|h| h.capabilities).unwrap_or_default(),
                        cached_badges_count: st.cached_badges_count,
                    }
                } else {
                    let cfg = self.config_snapshot();
                    IpcResponse::BrowserStatus {
                        enabled: cfg.browser.enabled,
                        connected: false,
                        socket_path: cfg.browser.effective_socket_path().display().to_string(),
                        extension_id: None,
                        extension_version: None,
                        browser_user_agent: None,
                        capabilities: Vec::new(),
                        cached_badges_count: 0,
                    }
                }
            }
            BrowserAndUiReq::BrowserTabs => {
                let Some(ref browser) = self.delegation.browser else {
                    return IpcResponse::Error {
                        message: "Browser control is disabled or unavailable.".to_string(),
                    };
                };
                let (cancel, _cancel_guard) = self.register_ipc_browser_cancel();
                match browser.list_tabs(true, &cancel).await {
                    Ok(tabs) => IpcResponse::BrowserTabs {
                        tabs: tabs
                            .into_iter()
                            .filter_map(|t| serde_json::to_value(t).ok())
                            .collect(),
                    },
                    Err(err) => IpcResponse::Error {
                        message: err.to_string(),
                    },
                }
            }
            BrowserAndUiReq::BrowserSnapshot => {
                let Some(ref browser) = self.delegation.browser else {
                    return IpcResponse::Error {
                        message: "Browser control is disabled or unavailable.".to_string(),
                    };
                };
                let (cancel, _cancel_guard) = self.register_ipc_browser_cancel();
                match browser
                    .snapshot(
                        None,
                        DEFAULT_MAX_ELEMENTS,
                        DEFAULT_MAX_TEXT_CHARS,
                        false,
                        &cancel,
                    )
                    .await
                {
                    Ok(snap) => IpcResponse::BrowserSnapshot {
                        snapshot: serde_json::to_value(snap).unwrap_or(serde_json::Value::Null),
                    },
                    Err(err) => IpcResponse::Error {
                        message: err.to_string(),
                    },
                }
            }
            BrowserAndUiReq::BrowserRun { goal } => {
                let Some(ref browser) = self.delegation.browser else {
                    return IpcResponse::Error {
                        message: "Browser control is disabled or unavailable.".to_string(),
                    };
                };
                let (cancel, _cancel_guard) = self.register_ipc_browser_cancel();
                let brain_provider = self.current_brain_provider();
                let is_local_mode = RuntimeMode::from_u8(self.runtime_mode.load(Ordering::Acquire))
                    == RuntimeMode::Local;
                match browser
                    .run_goal_with_options(
                        &goal,
                        BrowserGoalOptions {
                            tab_id: None,
                            start_url: None,
                            new_tab: None,
                            privacy_mode: browser.privacy_mode() || is_local_mode,
                        },
                        self.brain.aux_decisions.as_ref(),
                        brain_provider.as_ref(),
                        &self.delegation.browser_approver,
                        &cancel,
                    )
                    .await
                {
                    Ok(out) => IpcResponse::BrowserRun {
                        status: out.status,
                        summary: out.summary,
                        steps: out.steps,
                        final_url: out.final_url,
                        approval_requested: out.approval_requested,
                        aborted_injection: out.aborted_injection,
                    },
                    Err(err) => IpcResponse::Error {
                        message: err.to_string(),
                    },
                }
            }
            BrowserAndUiReq::BrowserBadges { action, num } => {
                let Some(ref browser) = self.delegation.browser else {
                    return IpcResponse::Error {
                        message: "Browser control is disabled or unavailable.".to_string(),
                    };
                };
                let (cancel, _cancel_guard) = self.register_ipc_browser_cancel();
                match action {
                    BrowserBadgesAction::Show => {
                        match browser
                            .show_badges(None, DEFAULT_MAX_ELEMENTS, &cancel)
                            .await
                        {
                            Ok(res) => IpcResponse::BrowserBadges {
                                message: format!("Showing {} numbered badges.", res.count),
                                data: serde_json::to_value(res).unwrap_or(serde_json::Value::Null),
                            },
                            Err(err) => IpcResponse::Error {
                                message: err.to_string(),
                            },
                        }
                    }
                    BrowserBadgesAction::Hide => match browser.hide_badges(None, &cancel).await {
                        Ok(res) => IpcResponse::BrowserBadges {
                            message: "Hid browser numbers.".to_string(),
                            data: serde_json::to_value(res).unwrap_or(serde_json::Value::Null),
                        },
                        Err(err) => IpcResponse::Error {
                            message: err.to_string(),
                        },
                    },
                    BrowserBadgesAction::Click => match num {
                        Some(n) => {
                            match browser
                                .click_badge(
                                    None,
                                    n,
                                    Some(&self.delegation.browser_approver),
                                    &cancel,
                                )
                                .await
                            {
                                Ok(res) => IpcResponse::BrowserBadges {
                                    message: if res.label.trim().is_empty() {
                                        format!("Clicked badge #{}.", res.num)
                                    } else {
                                        format!(
                                            "Clicked badge #{} ({}).",
                                            res.num,
                                            res.label.trim()
                                        )
                                    },
                                    data: serde_json::to_value(res)
                                        .unwrap_or(serde_json::Value::Null),
                                },
                                Err(err) => IpcResponse::Error {
                                    message: err.to_string(),
                                },
                            }
                        }
                        None => IpcResponse::Error {
                            message: "badge number is required for 'click'".to_string(),
                        },
                    },
                }
            }
        }
    }

    async fn handle_ipc_config_and_usage(&self, req: ConfigAndUsageReq) -> IpcResponse {
        match req {
            ConfigAndUsageReq::Stats => {
                let ledger = self.storage.ledger.clone();
                match tokio::task::spawn_blocking(move || ledger.stats()).await {
                    Ok(Ok(stats)) => IpcResponse::Stats(stats),
                    Ok(Err(err)) => IpcResponse::Error {
                        message: format!("failed to compute stats: {err}"),
                    },
                    Err(err) => IpcResponse::Error {
                        message: format!("stats task failed: {err}"),
                    },
                }
            }
            ConfigAndUsageReq::Tail { limit } => {
                let ledger = self.storage.ledger.clone();
                let capped = limit.max(1);
                match tokio::task::spawn_blocking(move || ledger.tail(capped)).await {
                    Ok(Ok(turns)) => IpcResponse::Tail { turns },
                    Ok(Err(err)) => IpcResponse::Error {
                        message: format!("failed to read ledger tail: {err}"),
                    },
                    Err(err) => IpcResponse::Error {
                        message: format!("tail task failed: {err}"),
                    },
                }
            }
            ConfigAndUsageReq::MarkBad { id, reason } => {
                let ledger = self.storage.ledger.clone();
                let id_for_db = id.clone();
                match tokio::task::spawn_blocking(move || {
                    ledger.mark_feedback(&id_for_db, "bad", Some(&reason))
                })
                .await
                {
                    Ok(Ok(true)) => {
                        self.refresh_ui_metadata_async().await;
                        IpcResponse::Ok {
                            message: format!("Marked turn {id} as bad."),
                        }
                    }
                    Ok(Ok(false)) => IpcResponse::Error {
                        message: format!("Turn '{id}' not found."),
                    },
                    Ok(Err(err)) => IpcResponse::Error {
                        message: format!("failed to mark feedback: {err}"),
                    },
                    Err(err) => IpcResponse::Error {
                        message: format!("mark feedback task failed: {err}"),
                    },
                }
            }
            ConfigAndUsageReq::ExportDataset {
                out_path,
                format,
                since_days,
                only_with_decisions,
                exclude_errors,
            } => {
                let cfg = self.config_snapshot();
                let expanded = expand_tilde(&out_path);
                let validated = match validate_export_path(
                    &expanded,
                    Some(&cfg.ledger.db_path),
                    Some(&self.active_config_path),
                ) {
                    Ok(p) => p,
                    Err(err) => {
                        return IpcResponse::Error {
                            message: format!("invalid export path: {err}"),
                        };
                    }
                };
                let opts = ExportDatasetOptions {
                    format,
                    since_days,
                    only_with_decisions,
                    exclude_errors,
                };
                let ledger = self.storage.ledger.clone();
                let target = validated.clone();
                match tokio::task::spawn_blocking(move || ledger.export_dataset(&target, &opts))
                    .await
                {
                    Ok(Ok(stats)) => IpcResponse::Exported {
                        path: validated,
                        count: stats.rows_exported,
                        rows_skipped: stats.rows_skipped,
                        redactions_applied: stats.redactions_applied,
                        format,
                    },
                    Ok(Err(err)) => IpcResponse::Error {
                        message: format!("failed to export dataset: {err}"),
                    },
                    Err(err) => IpcResponse::Error {
                        message: format!("dataset export task failed: {err}"),
                    },
                }
            }
            ConfigAndUsageReq::Purge { older_than_days } => {
                let ledger_for_purge = self.storage.ledger.clone();
                match tokio::task::spawn_blocking(move || ledger_for_purge.purge(older_than_days))
                    .await
                {
                    Ok(Ok(deleted)) => {
                        // Run job purge (which may discard git worktrees) inside spawn_blocking.
                        let jobs_for_purge = self.delegation.jobs.clone();
                        let deleted_jobs = match tokio::task::spawn_blocking(move || {
                            jobs_for_purge.purge(older_than_days)
                        })
                        .await
                        {
                            Ok(Ok(n)) => n,
                            Ok(Err(err)) => {
                                warn!(error = %err, "failed to purge jobs table during purge");
                                0
                            }
                            Err(err) => {
                                warn!(error = %err, "jobs purge task panicked");
                                0
                            }
                        };
                        self.refresh_ui_metadata_async().await;
                        self.refresh_ui_jobs_async().await;
                        self.refresh_usage_summary().await;
                        // Prune stale job_diff drawer cards for purged/discarded jobs.
                        self.prune_stale_job_diff_surfaces_async().await;
                        IpcResponse::Purged {
                            deleted,
                            deleted_jobs,
                        }
                    }
                    Ok(Err(err)) => IpcResponse::Error {
                        message: format!("failed to purge ledger: {err}"),
                    },
                    Err(err) => IpcResponse::Error {
                        message: format!("ledger purge task failed: {err}"),
                    },
                }
            }
            ConfigAndUsageReq::Usage {
                window_days,
                timeframe,
                publish_card,
            } => {
                let resolved_days = UsageTimeframe::resolve_window_days(window_days, timeframe);
                let res = if publish_card {
                    self.publish_usage_card(resolved_days, false).await
                } else {
                    self.refresh_usage_summary().await;
                    self.query_usage_report(resolved_days).await
                };
                match res {
                    Ok(report) => IpcResponse::Usage(Box::new(report)),
                    Err(message) => IpcResponse::Error { message },
                }
            }
            ConfigAndUsageReq::BrainStatus => self.handle_brain_status(),
            ConfigAndUsageReq::SetBrain { provider, model } => {
                self.handle_set_brain(provider, model).await
            }
            ConfigAndUsageReq::GlowStatus => self.handle_glow_status(),
            ConfigAndUsageReq::SetGlowMode { mode } => self.handle_set_glow_mode(mode).await,
            ConfigAndUsageReq::ModeStatus => self.handle_mode_status(),
            ConfigAndUsageReq::SetMode { mode } => self.handle_set_mode(mode).await,
        }
    }
}
