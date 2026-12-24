//! Daemon-side tool backend bridges (assistant, files, browser, jobs) and background embeddings.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, SystemTime};

use async_trait::async_trait;
use chrono::Utc;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};
use uuid::Uuid;

use orca::a2ui::{
    build_browser_approval_surface, build_execute_approval_surface,
    build_execute_followup_approval_surface, build_post_review_surface, build_url_approval_surface,
    A2UiSurface, ApprovalAccess, SurfacePayload, SurfaceRegistry, UrlApprovalSurfaceKind,
    A2UI_APPROVAL_TTL_MS,
};
use orca::actions::{
    origin_from_url, resolve_focus_app_alias, validate_app_name, wrap_untrusted_file_content,
    wrap_untrusted_file_metadata, wrap_untrusted_recalled_turn, ActionExecutor, ActionOutcome,
    AssistantMoatBackend, BrowserToolBackend, FileToolBackend, JobToolBackend, SubmitJobOutcome,
    UrlApprovalRequest, UrlApprovalRequester, MAX_VISIBLE_FILE_RESULTS_CARD_ITEMS,
};
use orca::audio::{AudioManager, ChimeKind};
use orca::browser::{
    BrowserApprovalRequest, BrowserApprovalRequester, BrowserError, BrowserGoalOptions,
    BrowserGoalOutcome, BrowserManager, BrowserMediaResult, BrowserSnapshot, BrowserTab,
    BrowserTabControlResult, ClickBadgeResult, CopyPageResult, HideBadgesResult, NavigateResult,
    ShowBadgesResult, SwitchTabResult, DEFAULT_MAX_ELEMENTS, DEFAULT_MAX_TEXT_CHARS,
    DEFAULT_NAVIGATE_WAIT_MS,
};
use orca::config::expand_tilde;
use orca::context::read_desktop_context;
use orca::decisions::AuxiliaryDecisionGate;
use orca::embed::{
    EmbeddingBackend, OnnxEmbedderConfig, DEFAULT_BGE_QUERY_PREFIX, DEFAULT_EMBED_MODEL_VER,
};
use orca::files::{
    expand_tilde_path, format_modified_label, format_size_label, FileError, FileIndex, FileKind,
    FileSearchQuery,
};
use orca::harness::sandbox::scrub_child_env_for_harness;
use orca::harness::SandboxConfig;
use orca::jobs::{resolve_delegate_workdir_with_home, validate_workdir_with_home, JobManager};
use orca::ledger::{Ledger, MemoryItem};
use orca::memory::{
    format_query_conditioned_memory_for_prompt, ActiveTimer, RoutineStore, TimerCompletion,
    TimerManager, VoiceRoutine, MAX_HYBRID_MEMORY_PROMPT_CHARS,
};
use orca::metrics::{
    build_usage_report_with_privacy, window_label_for_days, window_since_utc, UsagePricing,
    UsageReport,
};
use orca::proc::tokio_command;
use orca::types::{
    EmbeddingsConfig, JobDetail, JobMode, JobSummary, JobsConfig, RuntimeMode, SubmitJobRequest,
    ToolResult,
};
use orca::ui_state::UiStatePublisher;

use super::file_surfaces::{
    format_file_index_status_spoken, format_file_open_spoken,
    publish_file_index_status_surface_shared, publish_file_preview_surface_shared,
    publish_file_results_surface_shared_with_total, sanitize_file_spoken_label, FileSurfaceUiCtx,
};
use super::input::ActiveTurn;
use super::state::BrainRuntime;
use super::surfaces::{
    cancel_overlay_expiry, execute_validated_routine, is_cancel_all_timers_target,
    load_routines_from_disk, propagate_routine_privacy_and_taint, refresh_usage_summary_for,
    review_workspace, schedule_overlay_expiry, shorten_home_for_display, sync_surfaces_to_ui,
};

pub(crate) fn build_onnx_embedder_config(cfg: &EmbeddingsConfig) -> OnnxEmbedderConfig {
    let models_dir = expand_tilde(&cfg.models_dir);
    let ort_dylib_path = if cfg.ort_dylib_path.as_os_str().is_empty() {
        PathBuf::new()
    } else {
        expand_tilde(&cfg.ort_dylib_path)
    };
    OnnxEmbedderConfig {
        enabled: cfg.enabled,
        model_path: models_dir.join(&cfg.model_filename),
        vocab_path: models_dir.join(&cfg.vocab_filename),
        ort_dylib_path,
        intra_threads: cfg.intra_threads.max(1),
        max_seq_len: cfg.max_seq_len,
        idle_unload_secs: cfg.idle_unload_secs,
        model_version: DEFAULT_EMBED_MODEL_VER.to_string(),
        query_prefix: DEFAULT_BGE_QUERY_PREFIX.to_string(),
    }
}

pub(crate) struct EmbedSyncBusyGuard {
    flag: Arc<AtomicBool>,
}

impl EmbedSyncBusyGuard {
    pub(crate) fn try_acquire(flag: &Arc<AtomicBool>) -> Option<Self> {
        flag.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| Self {
                flag: Arc::clone(flag),
            })
    }
}

impl Drop for EmbedSyncBusyGuard {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

pub(crate) struct EmbedSyncRequest {
    pub(crate) embedder: Arc<dyn EmbeddingBackend>,
    pub(crate) shutdown: CancellationToken,
    pub(crate) shutdown_cancel: Arc<AtomicBool>,
    pub(crate) file_index: Option<Arc<FileIndex>>,
    pub(crate) max_embedded_files: usize,
    pub(crate) file_batch_limit: usize,
    pub(crate) ledger: Option<Ledger>,
    pub(crate) max_embedded_memories: usize,
    pub(crate) ledger_batch_limit: usize,
    pub(crate) log_unchanged_as_info: bool,
}

pub(crate) async fn drain_background_embeddings(req: EmbedSyncRequest) -> (usize, usize) {
    let EmbedSyncRequest {
        embedder,
        shutdown,
        shutdown_cancel,
        file_index,
        max_embedded_files,
        file_batch_limit,
        ledger,
        max_embedded_memories,
        ledger_batch_limit,
        log_unchanged_as_info,
    } = req;
    let mut total_files_embedded = 0usize;
    let mut total_ledger_embedded = 0usize;

    if let Some(idx) = file_index {
        let batch_size = file_batch_limit.max(1);
        let max_batches = (max_embedded_files / batch_size).saturating_add(4);
        let mut total_pruned = 0usize;
        let mut last_skipped = 0usize;
        let mut last_vectors = 0usize;
        let mut last_remaining = 0usize;
        let mut failed = false;

        for _ in 0..max_batches {
            if shutdown.is_cancelled()
                || shutdown_cancel.load(Ordering::Acquire)
                || !embedder.is_available()
            {
                break;
            }
            let idx_c = Arc::clone(&idx);
            let emb_c = Arc::clone(&embedder);
            let cancel_c = Arc::clone(&shutdown_cancel);
            let res = tokio::task::spawn_blocking(move || {
                idx_c.sync_embeddings_cancellable(&emb_c, max_embedded_files, batch_size, &cancel_c)
            })
            .await;
            match res {
                Ok(Ok(report)) => {
                    total_files_embedded += report.embedded;
                    total_pruned += report.pruned;
                    last_skipped = report.skipped_unchanged;
                    last_vectors = report.total_vectors;
                    last_remaining = report.remaining;
                    if report.remaining == 0 || report.embedded == 0 {
                        break;
                    }
                    tokio::select! {
                        biased;
                        _ = shutdown.cancelled() => break,
                        _ = tokio::time::sleep(Duration::from_millis(100)) => {}
                    }
                }
                Ok(Err(FileError::Cancelled)) => {
                    info!("Local file index embedding sync cancelled on shutdown");
                    failed = true;
                    break;
                }
                Ok(Err(err)) => {
                    warn!(error = %err, "Local file index embedding sync failed");
                    failed = true;
                    break;
                }
                Err(err) => {
                    warn!(error = %err, "Local file index embedding sync task failed");
                    failed = true;
                    break;
                }
            }
        }
        if !failed {
            if log_unchanged_as_info || total_files_embedded > 0 || total_pruned > 0 {
                info!(
                    embedded = total_files_embedded,
                    skipped_unchanged = last_skipped,
                    pruned = total_pruned,
                    total_vectors = last_vectors,
                    remaining = last_remaining,
                    "Local file index embedding sync complete"
                );
            } else {
                debug!(
                    skipped_unchanged = last_skipped,
                    total_vectors = last_vectors,
                    "Local file index embedding sync up to date"
                );
            }
        }
    }

    if let Some(ledger) = ledger {
        let batch_size = ledger_batch_limit.max(1);
        let max_batches = (max_embedded_memories / batch_size).saturating_add(4);
        let mut total_mem_embedded = 0usize;
        let mut total_turn_embedded = 0usize;
        let mut total_pruned = 0usize;
        let mut last_skipped = 0usize;
        let mut last_vectors = 0usize;
        let mut failed = false;

        for _ in 0..max_batches {
            if shutdown.is_cancelled()
                || shutdown_cancel.load(Ordering::Acquire)
                || !embedder.is_available()
            {
                break;
            }
            let ledger_c = ledger.clone();
            let emb_c = Arc::clone(&embedder);
            let res = tokio::task::spawn_blocking(move || {
                ledger_c.sync_embeddings(&emb_c, max_embedded_memories, batch_size)
            })
            .await;
            match res {
                Ok(Ok(report)) => {
                    let newly_embedded = report.memories_embedded + report.turns_embedded;
                    total_mem_embedded += report.memories_embedded;
                    total_turn_embedded += report.turns_embedded;
                    total_ledger_embedded += newly_embedded;
                    total_pruned += report.pruned;
                    last_skipped = report.skipped_unchanged;
                    last_vectors = report.total_vectors;
                    if newly_embedded == 0 || newly_embedded < batch_size {
                        break;
                    }
                    tokio::select! {
                        biased;
                        _ = shutdown.cancelled() => break,
                        _ = tokio::time::sleep(Duration::from_millis(100)) => {}
                    }
                }
                Ok(Err(err)) => {
                    warn!(error = %err, "Local ledger embedding sync failed");
                    failed = true;
                    break;
                }
                Err(err) => {
                    warn!(error = %err, "Local ledger embedding sync task failed");
                    failed = true;
                    break;
                }
            }
        }
        if !failed {
            if log_unchanged_as_info || total_ledger_embedded > 0 || total_pruned > 0 {
                info!(
                    memories_embedded = total_mem_embedded,
                    turns_embedded = total_turn_embedded,
                    skipped_unchanged = last_skipped,
                    pruned = total_pruned,
                    total_vectors = last_vectors,
                    "Local ledger embedding sync complete"
                );
            } else {
                debug!(
                    skipped_unchanged = last_skipped,
                    total_vectors = last_vectors,
                    "Local ledger embedding sync up to date"
                );
            }
        }
    }

    (total_files_embedded, total_ledger_embedded)
}

/// One active embedding worker, with at most one pending pass. A request
/// triggers a rescan of the underlying store, so file and memory updates
/// can be merged without retaining content or spawning a task per change.
#[derive(Default)]
pub(crate) struct EmbedSyncQueue {
    running: Arc<AtomicBool>,
    pending: Mutex<Option<EmbedSyncRequest>>,
}

impl EmbedSyncQueue {
    pub(crate) fn is_busy(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    fn enqueue(&self, req: EmbedSyncRequest) -> Option<EmbedSyncBusyGuard> {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pass) = pending.as_mut() {
            if req.file_index.is_some() {
                pass.file_index = req.file_index;
                pass.file_batch_limit = req.file_batch_limit;
                pass.max_embedded_files = req.max_embedded_files;
            }
            if req.ledger.is_some() {
                pass.ledger = req.ledger;
                pass.ledger_batch_limit = req.ledger_batch_limit;
                pass.max_embedded_memories = req.max_embedded_memories;
            }
            pass.log_unchanged_as_info |= req.log_unchanged_as_info;
        } else {
            *pending = Some(req);
        }
        EmbedSyncBusyGuard::try_acquire(&self.running)
    }

    async fn run(&self, guard: EmbedSyncBusyGuard) {
        loop {
            let next = {
                let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
                let Some(request) = pending.take() else {
                    // Release under the same lock as enqueue. A writer either
                    // joins this pass or observes that it owns the next one.
                    drop(guard);
                    return;
                };
                request
            };
            drain_background_embeddings(next).await;
        }
    }
}

pub(crate) fn spawn_background_embed_sync(
    queue: Arc<EmbedSyncQueue>,
    req: EmbedSyncRequest,
) -> bool {
    if req.shutdown.is_cancelled()
        || req.shutdown_cancel.load(Ordering::Acquire)
        || !req.embedder.is_available()
    {
        return false;
    }
    if let Some(worker) = queue.enqueue(req) {
        tokio::spawn(async move {
            queue.run(worker).await;
        });
    }
    true
}

pub(crate) struct DaemonAssistantBridge {
    pub(crate) ledger: Ledger,
    pub(crate) usage_pricing: UsagePricing,
    pub(crate) privacy_mode: bool,
    pub(crate) timers: TimerManager,
    pub(crate) timer_fire_tx: mpsc::Sender<TimerCompletion>,
    pub(crate) routines_path: PathBuf,
    pub(crate) routines_cache: Arc<Mutex<(Option<SystemTime>, RoutineStore)>>,
    pub(crate) routine_actions: ActionExecutor,
    pub(crate) ui: Arc<UiStatePublisher>,
    pub(crate) embedder: Arc<dyn EmbeddingBackend>,
    pub(crate) max_embedded_memories: usize,
    pub(crate) embed_sync_queue: Arc<EmbedSyncQueue>,
    pub(crate) shutdown: CancellationToken,
    pub(crate) shutdown_cancel: Arc<AtomicBool>,
}

impl DaemonAssistantBridge {
    pub(crate) fn active_embedder(&self) -> Option<&Arc<dyn EmbeddingBackend>> {
        self.embedder.is_available().then_some(&self.embedder)
    }
}

#[async_trait]
impl AssistantMoatBackend for DaemonAssistantBridge {
    async fn get_usage_metrics(&self, window_days: Option<u32>) -> Result<UsageReport, String> {
        let ledger = self.ledger.clone();
        let pricing = self.usage_pricing.clone();
        let privacy_mode = self.privacy_mode;
        tokio::task::spawn_blocking(move || {
            let since = window_since_utc(window_days, Utc::now());
            let raw = ledger
                .query_usage_snapshot_with_privacy(since.as_deref(), privacy_mode)
                .map_err(|e| e.to_string())?;
            let label = window_label_for_days(window_days);
            Ok(build_usage_report_with_privacy(
                &raw,
                &label,
                window_days,
                &pricing,
                privacy_mode,
            ))
        })
        .await
        .map_err(|e| format!("usage metrics task failed: {e}"))?
    }

    async fn memory_save(
        &self,
        category: &str,
        content: &str,
        pinned: bool,
    ) -> Result<MemoryItem, String> {
        let ledger = self.ledger.clone();
        let category_owned = category.to_string();
        let content_owned = content.to_string();
        let item = tokio::task::spawn_blocking(move || {
            ledger.save_memory(&category_owned, &content_owned, pinned)
        })
        .await
        .map_err(|e| format!("memory_save task failed: {e}"))?
        .map_err(|e| e.to_string())?;
        self.ui.invalidate_memories();
        if self.embedder.is_available() {
            let _ = spawn_background_embed_sync(
                Arc::clone(&self.embed_sync_queue),
                EmbedSyncRequest {
                    embedder: Arc::clone(&self.embedder),
                    shutdown: self.shutdown.clone(),
                    shutdown_cancel: Arc::clone(&self.shutdown_cancel),
                    file_index: None,
                    max_embedded_files: 0,
                    file_batch_limit: 0,
                    ledger: Some(self.ledger.clone()),
                    max_embedded_memories: self.max_embedded_memories,
                    ledger_batch_limit: 8,
                    log_unchanged_as_info: false,
                },
            );
        }
        Ok(item)
    }

    async fn memory_list(
        &self,
        query: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MemoryItem>, String> {
        let ledger = self.ledger.clone();
        let query_owned = query
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        tokio::task::spawn_blocking(move || match query_owned.as_deref() {
            Some(q) => ledger.search_memories(q, limit),
            None => ledger.list_memories(limit),
        })
        .await
        .map_err(|e| format!("memory_list task failed: {e}"))?
        .map_err(|e| e.to_string())
    }

    async fn memory_recall(&self, query: &str, include_turns: bool, limit: usize) -> ActionOutcome {
        let ledger = self.ledger.clone();
        let query_owned = query.to_string();
        let privacy_mode = self.privacy_mode;
        let eff_limit = limit.clamp(1, 8);
        let embedder = self.active_embedder().cloned();
        tokio::task::spawn_blocking(move || {
            run_hybrid_memory_recall(
                &ledger,
                &query_owned,
                include_turns,
                eff_limit,
                privacy_mode,
                embedder.as_ref(),
            )
        })
        .await
        .map_err(|e| format!("memory_recall task failed: {e}"))?
    }

    async fn memory_forget(&self, query: &str) -> Result<Option<MemoryItem>, String> {
        let ledger = self.ledger.clone();
        let query_owned = query.to_string();
        let removed = tokio::task::spawn_blocking(move || ledger.forget_exact_fact(&query_owned))
            .await
            .map_err(|e| format!("memory_forget task failed: {e}"))?
            .map_err(|e| e.to_string())?;
        if removed.is_some() {
            self.ui.invalidate_memories();
        }
        Ok(removed)
    }

    async fn timer_set(
        &self,
        duration_secs: u64,
        label: Option<&str>,
    ) -> Result<ActiveTimer, String> {
        let timer = self.timers.start_timer(
            duration_secs,
            label.unwrap_or("Timer"),
            self.timer_fire_tx.clone(),
        )?;
        let ledger = self.ledger.clone();
        let timers = self.timers.clone();
        let ui = Arc::clone(&self.ui);
        let pricing = self.usage_pricing.clone();
        let privacy_mode = self.privacy_mode;
        let _ = tokio::task::spawn_blocking(move || {
            refresh_usage_summary_for(&ledger, &timers, &ui, &pricing, privacy_mode);
        })
        .await;
        Ok(timer)
    }

    async fn timer_list(&self) -> Result<Vec<ActiveTimer>, String> {
        self.timers.try_list_timers()
    }

    async fn timer_cancel(&self, target: Option<&str>) -> Result<Vec<ActiveTimer>, String> {
        let cancelled = if is_cancel_all_timers_target(target) {
            self.timers.try_cancel_all_timers()?
        } else {
            let t = self.timers.cancel_timer(target)?;
            vec![t]
        };
        let ledger = self.ledger.clone();
        let timers = self.timers.clone();
        let ui = Arc::clone(&self.ui);
        let pricing = self.usage_pricing.clone();
        let privacy_mode = self.privacy_mode;
        let _ = tokio::task::spawn_blocking(move || {
            refresh_usage_summary_for(&ledger, &timers, &ui, &pricing, privacy_mode);
        })
        .await;
        Ok(cancelled)
    }

    async fn routine_list(&self) -> Result<Vec<VoiceRoutine>, String> {
        let store = load_routines_from_disk(&self.routines_path, &self.routines_cache);
        Ok(store.routines().to_vec())
    }

    async fn routine_run(&self, name: &str) -> Result<(String, Vec<ToolResult>), String> {
        let store = load_routines_from_disk(&self.routines_path, &self.routines_cache);
        let routine = store.select(name)?.clone();
        let (reply, step_results) =
            execute_validated_routine(&routine, &self.routine_actions).await?;
        Ok(propagate_routine_privacy_and_taint(
            &routine.name,
            reply,
            step_results,
            self.privacy_mode,
        ))
    }
}

pub(crate) fn build_local_memory_prompt(
    ledger: &Ledger,
    query: &str,
    scope: orca::types::LocalMemoryScope,
    include_graph: bool,
    embedder: Option<&Arc<dyn EmbeddingBackend>>,
) -> Option<String> {
    use orca::types::LocalMemoryScope;
    if scope == LocalMemoryScope::Off || orca::router_t0::excludes_saved_context(query) {
        return None;
    }
    let pinned: Vec<_> = ledger
        .list_memories(50)
        .ok()?
        .into_iter()
        .filter(|m| m.pinned)
        .collect();
    if scope == LocalMemoryScope::Pinned {
        return format_query_conditioned_memory_for_prompt(
            &pinned,
            &[],
            &[],
            MAX_HYBRID_MEMORY_PROMPT_CHARS,
            false,
        );
    }
    let relevant: Vec<MemoryItem> = ledger
        .search_memories_hybrid(query, 8, embedder)
        .unwrap_or_default()
        .into_iter()
        .filter(|item| orca::ledger::memory_matches_prompt(query, &item.content))
        .collect();
    let graph_lines: Vec<String> = if include_graph {
        ledger
            .query_graph_facts(Some(query), 4)
            .unwrap_or_default()
            .into_iter()
            .map(|f| format!("{} {} {}", f.subject, f.relation, f.object))
            .filter(|fact| orca::ledger::memory_matches_prompt(query, fact))
            .collect()
    } else {
        Vec::new()
    };
    format_query_conditioned_memory_for_prompt(
        &pinned,
        &relevant,
        &graph_lines,
        MAX_HYBRID_MEMORY_PROMPT_CHARS,
        false,
    )
}

pub(crate) fn run_hybrid_memory_recall(
    ledger: &Ledger,
    query: &str,
    include_turns: bool,
    limit: usize,
    privacy_mode: bool,
    embedder: Option<&Arc<dyn EmbeddingBackend>>,
) -> ActionOutcome {
    let clean_query = sanitize_file_spoken_label(query);
    if clean_query.is_empty() {
        return Err("Memory recall query cannot be empty.".to_string());
    }
    let eff_limit = limit.clamp(1, 20);
    let memories = ledger
        .search_memory_answers(&clean_query, eff_limit, embedder)
        .map_err(|e| e.to_string())?;
    let personal = orca::ledger::personal_subject(&clean_query);
    let turns = if include_turns && !privacy_mode && !personal {
        ledger
            .search_past_turns_hybrid(&clean_query, eff_limit, embedder)
            .map_err(|e| e.to_string())?
    } else {
        Vec::new()
    };
    let graph_facts = if personal {
        Vec::new()
    } else {
        ledger
            .query_graph_facts(Some(&clean_query), eff_limit)
            .map_err(|e| e.to_string())?
    };

    let summary = if memories.is_empty() && turns.is_empty() && graph_facts.is_empty() {
        if personal {
            "I couldn’t find a match in your saved memories.".into()
        } else if include_turns && !privacy_mode {
            "I couldn’t find a match in your saved memories, project details or past turns."
                .to_owned()
        } else {
            "I couldn’t find a match in your saved memories or project details.".to_owned()
        }
    } else {
        let mut parts: Vec<String> = Vec::new();
        if !memories.is_empty() {
            let top: Vec<String> = memories
                .iter()
                .take(2)
                .map(|m| format!("“{}”", sanitize_file_spoken_label(&m.content)))
                .collect();
            let lead = if personal && top.len() == 1 {
                "You saved this."
            } else if personal && clean_query == "my preferences" {
                "Here are two preferences you saved."
            } else if personal {
                "More than one saved note matches. Here are two."
            } else if top.len() == 1 {
                "I found a possible match in your saved memories."
            } else {
                "Here are two possible matches from your saved memories."
            };
            parts.push(format!("{lead} {}", top.join(" ")));
        }
        if !graph_facts.is_empty() {
            let top: Vec<String> = graph_facts
                .iter()
                .take(2)
                .map(|f| {
                    sanitize_file_spoken_label(&format!(
                        "{} {} {}",
                        f.subject,
                        f.relation.replace('_', " "),
                        f.object
                    ))
                })
                .collect();
            parts.push(format!(
                "Related project details include {}.",
                top.join(" and ")
            ));
        }
        if !turns.is_empty() {
            let noun = if turns.len() == 1 {
                "past turn"
            } else {
                "past turns"
            };
            if memories.is_empty() {
                parts.push(format!(
                    "I found {} {noun}. The latest was {}.",
                    turns.len(),
                    wrap_untrusted_recalled_turn(&turns[0].reply, 240)
                ));
            } else {
                parts.push(format!("I also found {} {noun}.", turns.len()));
            }
        }
        parts.join(" ")
    };

    let memories_json: Vec<serde_json::Value> = memories
        .iter()
        .map(|m| {
            serde_json::json!({
                "id": m.id,
                "category": sanitize_file_spoken_label(&m.category),
                "content": sanitize_file_spoken_label(&m.content),
                "pinned": m.pinned,
                "updated_ts_utc": m.updated_ts_utc,
            })
        })
        .collect();
    let turns_json: Vec<serde_json::Value> = turns
        .iter()
        .map(|t| {
            serde_json::json!({
                "id": t.id,
                "ts_utc": t.ts_utc,
                "route": t.route,
                "transcript": wrap_untrusted_recalled_turn(&t.transcript, 320),
                "reply": wrap_untrusted_recalled_turn(&t.reply, 512),
            })
        })
        .collect();
    let graph_json: Vec<serde_json::Value> = graph_facts
        .iter()
        .map(|f| {
            serde_json::json!({
                "subject": sanitize_file_spoken_label(&f.subject),
                "relation": sanitize_file_spoken_label(&f.relation),
                "object": sanitize_file_spoken_label(&f.object),
                "source": sanitize_file_spoken_label(&f.source),
                "valid_from": f.valid_from,
            })
        })
        .collect();

    Ok((
        summary,
        Some(serde_json::json!({
            "query": clean_query,
            "memories_count": memories.len(),
            "turns_count": turns.len(),
            "graph_facts_count": graph_facts.len(),
            "memories": memories_json,
            "turns": turns_json,
            "past_turns": turns_json,
            "graph_facts": graph_json,
        })),
    ))
}

pub(crate) fn format_memory_recall_ipc_text(
    ledger: &Ledger,
    query: &str,
    include_turns: bool,
    limit: usize,
    privacy_mode: bool,
    embedder: Option<&Arc<dyn EmbeddingBackend>>,
) -> Result<String, String> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Err("Memory recall query cannot be empty.".to_string());
    }
    let eff_limit = limit.clamp(1, 20);
    let memories = ledger
        .search_requested_memories(trimmed, eff_limit, embedder)
        .map_err(|e| e.to_string())?;
    let turns = if include_turns && !privacy_mode {
        ledger
            .search_past_turns_hybrid(trimmed, eff_limit, embedder)
            .map_err(|e| e.to_string())?
    } else {
        Vec::new()
    };
    let facts = ledger
        .query_graph_facts(Some(trimmed), eff_limit)
        .map_err(|e| e.to_string())?;
    let turns_skipped_privacy = include_turns && privacy_mode;

    if memories.is_empty() && turns.is_empty() && facts.is_empty() {
        if turns_skipped_privacy {
            return Ok(format!(
                "No matching saved memories or graph facts for '{trimmed}' (past-turn recall skipped in privacy mode)."
            ));
        }
        return Ok(format!(
            "No matching memories, past turns, or graph facts for '{trimmed}'."
        ));
    }

    let mut sections = Vec::new();
    if !memories.is_empty() {
        let mut lines = vec![format!("Memories ({}):", memories.len())];
        for m in &memories {
            let short = &m.id[..m.id.len().min(8)];
            let pin = if m.pinned { " *" } else { "" };
            lines.push(format!("  {short}{pin} [{}] {}", m.category, m.content));
        }
        sections.push(lines.join("\n"));
    }
    if !turns.is_empty() {
        let mut lines = vec![format!("Past turns ({}):", turns.len())];
        for t in &turns {
            lines.push(format!(
                "  [{}] Q: {} -> A: {}",
                t.ts_utc, t.transcript, t.reply
            ));
        }
        sections.push(lines.join("\n"));
    } else if turns_skipped_privacy {
        sections.push("Past turns: (skipped in privacy mode)".to_string());
    }
    if !facts.is_empty() {
        let mut lines = vec![format!("Graph facts ({}):", facts.len())];
        for f in &facts {
            lines.push(format!(
                "  {} —[{}]→ {} ({})",
                f.subject, f.relation, f.object, f.source
            ));
        }
        sections.push(lines.join("\n"));
    }
    Ok(sections.join("\n"))
}

pub(crate) fn format_memory_graph_ipc_text(
    ledger: &Ledger,
    query: Option<&str>,
    limit: usize,
) -> Result<String, String> {
    let clean_q = query.map(str::trim).filter(|s| !s.is_empty());
    let eff_limit = limit.clamp(1, 100);
    let facts = ledger
        .query_graph_facts(clean_q, eff_limit)
        .map_err(|e| e.to_string())?;
    if facts.is_empty() {
        return Ok(match clean_q {
            Some(q) => format!("No active OS entity graph facts matched '{q}'."),
            None => "(no active OS entity graph facts)".to_string(),
        });
    }
    let lines: Vec<String> = facts
        .iter()
        .map(|f| {
            format!(
                "  {} —[{}]→ {} (source={})",
                f.subject, f.relation, f.object, f.source
            )
        })
        .collect();
    Ok(lines.join("\n"))
}

pub(crate) struct DaemonFileBridge {
    pub(crate) index: Arc<FileIndex>,
    pub(crate) privacy_mode: bool,
    pub(crate) surfaces: Arc<SurfaceRegistry>,
    pub(crate) glance_expiry_cancel: Arc<Mutex<Option<CancellationToken>>>,
    pub(crate) ui: Arc<UiStatePublisher>,
    pub(crate) embedder: Arc<dyn EmbeddingBackend>,
}

impl DaemonFileBridge {
    pub(crate) fn active_embedder(&self) -> Option<&Arc<dyn EmbeddingBackend>> {
        self.embedder.is_available().then_some(&self.embedder)
    }
}

#[async_trait]
impl FileToolBackend for DaemonFileBridge {
    async fn file_find(
        &self,
        query: &str,
        kind: Option<&str>,
        folder: Option<&str>,
        search_content: bool,
        limit: usize,
    ) -> ActionOutcome {
        let parsed_kind = match kind {
            Some(k) => {
                Some(FileKind::parse_str(k).ok_or_else(|| format!("unknown file kind '{k}'"))?)
            }
            None => None,
        };
        // Query past the requested limit (up to 20) so we ALWAYS know the true untruncated match
        // count even if Gemini passes `limit = 1` — preventing 1-of-N from masquerading as a
        // unique `single_openable_path` and keeping card subtitles ("Showing top 5 of N") exact.
        const FILE_FIND_UNTRUNCATED_PROBE_LIMIT: usize = 20;
        let _ = limit;
        let search_query = FileSearchQuery {
            query: query.to_string(),
            kind: parsed_kind,
            folder: folder.map(str::to_string),
            search_content,
            limit: FILE_FIND_UNTRUNCATED_PROBE_LIMIT,
        };
        let idx = Arc::clone(&self.index);
        let embedder = self.active_embedder().cloned();
        let (all_hits, single_openable_path) = tokio::task::spawn_blocking(move || {
            let hits = idx
                .search_hybrid(&search_query, embedder.as_ref())
                .map_err(|e| e.to_string())?;
            let single_openable =
                if hits.len() == 1 && !search_query.search_content && !hits[0].is_dir {
                    idx.validate_open_path(&hits[0].path)
                        .ok()
                        .map(|canon| canon.to_string_lossy().to_string())
                } else {
                    None
                };
            Ok::<_, String>((hits, single_openable))
        })
        .await
        .map_err(|e| format!("file_find task failed: {e}"))??;

        let total_count = all_hits.len();
        let shown_count = total_count.min(MAX_VISIBLE_FILE_RESULTS_CARD_ITEMS);
        let visible_hits = &all_hits[..shown_count];

        // Suppress FileResults A2UI card writes to `ui_state.json` completely when `privacy_mode`
        // is active so sensitive filenames/paths never persist to disk.
        if !self.privacy_mode {
            if let Err(err) = publish_file_results_surface_shared_with_total(
                FileSurfaceUiCtx {
                    surfaces: &self.surfaces,
                    glance_expiry_cancel: &self.glance_expiry_cancel,
                    ui: &self.ui,
                },
                query,
                visible_hits,
                total_count,
                false,
                true,
            ) {
                warn!(error = %err, "Failed to publish FileResults A2UI card");
            }
        }

        // Only ship extracted file snippets (and escalate `has_snippets`) when content search was
        // explicitly requested AND `privacy_mode` is off, so metadata-only "find and open my X"
        // preserves `single_openable_path` and never leaks unrequested document body text to Gemini.
        let include_snippets = search_content && !self.privacy_mode;
        let has_snippets = include_snippets
            && visible_hits
                .iter()
                .any(|h| h.snippet.as_deref().is_some_and(|s| !s.trim().is_empty()));

        let clean_query = sanitize_file_spoken_label(query);
        let summary = if all_hits.is_empty() {
            format!("I didn't find any local files matching '{clean_query}'.")
        } else if total_count == 1 {
            format!(
                "Found {} in {}.",
                sanitize_file_spoken_label(&visible_hits[0].name),
                sanitize_file_spoken_label(&visible_hits[0].parent_display)
            )
        } else {
            let names = visible_hits
                .iter()
                .map(|hit| sanitize_file_spoken_label(&hit.name))
                .collect::<Vec<_>>()
                .join(", ");
            let found = if total_count > shown_count {
                format!("I found {total_count} matches. The first {shown_count} are {names}.")
            } else {
                format!("I found {total_count} matches. {names}.")
            };
            if !search_content && visible_hits.iter().all(|hit| !hit.is_dir) {
                format!("{found} Which one should I open?")
            } else {
                found
            }
        };

        let hits_json: Vec<serde_json::Value> = visible_hits
            .iter()
            .map(|h| {
                let snippet = if include_snippets {
                    h.snippet
                        .as_deref()
                        .filter(|s| !s.trim().is_empty())
                        .map(|s| wrap_untrusted_file_content(s, 1024).0)
                } else {
                    None
                };
                let mut entry = serde_json::json!({
                    "name": wrap_untrusted_file_metadata(&h.name, 256),
                    "display_path": wrap_untrusted_file_metadata(&h.display_path, 512),
                    "parent_display": wrap_untrusted_file_metadata(&h.parent_display, 256),
                    "kind": h.kind.as_str(),
                    "size": format_size_label(h.size_bytes),
                    "modified": format_modified_label(h.mtime_unix),
                    "is_dir": h.is_dir,
                    "previewable": h.previewable,
                    "snippet": snippet,
                });
                // Omit raw unwrapped `path` on non-openable / multi-hit items; only expose raw
                // `path` on the single unambiguous safe hit matching `single_openable_path`.
                let hit_path_str = h.path.to_string_lossy();
                if single_openable_path.as_deref() == Some(hit_path_str.as_ref()) {
                    if let Some(obj) = entry.as_object_mut() {
                        obj.insert(
                            "path".to_string(),
                            serde_json::Value::String(hit_path_str.into_owned()),
                        );
                    }
                }
                entry
            })
            .collect();

        Ok((
            summary,
            Some(serde_json::json!({
                "query": query,
                "count": total_count,
                "total_count": total_count,
                "shown_count": shown_count,
                "has_snippets": has_snippets,
                "single_openable_path": single_openable_path,
                "hits": hits_json,
            })),
        ))
    }

    async fn file_open(&self, path: &str, reveal: bool) -> ActionOutcome {
        let expanded = expand_tilde_path(path);
        let original_for_label = expanded.clone();
        let idx = Arc::clone(&self.index);
        let outcome = tokio::task::spawn_blocking(move || {
            if reveal {
                idx.reveal_path(&expanded)
            } else {
                idx.open_path(&expanded)
            }
            .map_err(|e| e.to_string())
        })
        .await
        .map_err(|e| format!("file_open task failed: {e}"))??;

        let summary = format_file_open_spoken(&original_for_label, &outcome.display_path, reveal);
        Ok((
            summary,
            Some(serde_json::json!({
                "path": outcome.path.to_string_lossy(),
                "display_path": outcome.display_path,
                "launcher": outcome.launcher,
                "mode": outcome.mode,
                "reveal": reveal,
            })),
        ))
    }

    async fn file_preview(&self, path: &str) -> ActionOutcome {
        let expanded = expand_tilde_path(path);
        let idx = Arc::clone(&self.index);
        let preview = tokio::task::spawn_blocking(move || {
            idx.preview_path(&expanded).map_err(|e| e.to_string())
        })
        .await
        .map_err(|e| format!("file_preview task failed: {e}"))??;

        if !self.privacy_mode {
            if let Err(err) = publish_file_preview_surface_shared(
                &self.surfaces,
                &self.glance_expiry_cancel,
                &self.ui,
                &preview,
                true,
            ) {
                warn!(error = %err, "Failed to publish FilePreview A2UI card");
            }
        }

        let (wrapped_content, _) = wrap_untrusted_file_content(&preview.content, 8192);
        let summary = format!(
            "Loaded preview of {} ({}).",
            preview.name,
            format_size_label(preview.size_bytes)
        );
        Ok((
            summary,
            Some(serde_json::json!({
                "path": preview.path.to_string_lossy(),
                "name": wrap_untrusted_file_metadata(&preview.name, 256),
                "display_path": wrap_untrusted_file_metadata(&preview.display_path, 512),
                "kind": preview.kind.as_str(),
                "size_bytes": preview.size_bytes,
                "truncated": preview.truncated,
                "content": wrapped_content,
            })),
        ))
    }

    async fn file_index_status(&self) -> ActionOutcome {
        let idx = Arc::clone(&self.index);
        let status = tokio::task::spawn_blocking(move || idx.status())
            .await
            .map_err(|e| format!("file_index_status task failed: {e}"))?;

        // Strictly aggregate counts & per-root totals (zero filenames) — safe in privacy_mode too.
        if let Err(err) = publish_file_index_status_surface_shared(
            &self.surfaces,
            &self.glance_expiry_cancel,
            &self.ui,
            &status,
            true,
        ) {
            warn!(error = %err, "Failed to publish FileIndexStatus A2UI card");
        }

        let last_scan_label = status
            .last_scan_unix
            .map(format_modified_label)
            .unwrap_or_else(|| "never".to_string());
        let per_root_json: Vec<serde_json::Value> = status
            .per_root_counts
            .iter()
            .map(|(root, count)| serde_json::json!({ "root": root, "count": count }))
            .collect();
        let summary = format_file_index_status_spoken(&status);
        Ok((
            summary,
            Some(serde_json::json!({
                "state": status.state,
                "roots_done": status.roots_done,
                "roots_total": status.roots_total,
                "total_files": status.total_files,
                "total_folders": status.total_folders,
                "total_snippets": status.total_snippets,
                "embedded_files": status.embedded_files,
                "watched_dirs": status.watched_dirs,
                "degraded_dirs": status.degraded_dirs,
                "db_size_bytes": status.db_size_bytes,
                "db_size_label": format_size_label(status.db_size_bytes),
                "last_scan_unix": status.last_scan_unix,
                "last_scan_label": last_scan_label,
                "per_root_counts": per_root_json,
            })),
        ))
    }
}

pub(crate) type PendingBrowserApprovals = Arc<Mutex<HashMap<String, oneshot::Sender<bool>>>>;

pub(crate) fn deny_all_pending_browser_approvals(pending: &PendingBrowserApprovals) {
    let drained: Vec<oneshot::Sender<bool>> = {
        let mut guard = pending.lock().unwrap_or_else(|e| e.into_inner());
        guard.drain().map(|(_, tx)| tx).collect()
    };
    for tx in drained {
        let _ = tx.send(false);
    }
}

/// RAII drop guard ensuring an active browser `ApprovalOverlay` and its `pending` oneshot waiter
/// are ALWAYS cleaned up even if `request_approval`'s future is dropped/aborted mid-await
/// (e.g. `tokio::select!` barge-in inside `gemini.rs`).
pub(crate) struct BrowserApprovalDropGuard {
    surfaces: Arc<SurfaceRegistry>,
    overlay_expiry_cancel: Arc<Mutex<Option<CancellationToken>>>,
    ui: Arc<UiStatePublisher>,
    pending: PendingBrowserApprovals,
    pending_id: String,
    surface_id: String,
    armed: bool,
}

impl BrowserApprovalDropGuard {
    pub(crate) fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for BrowserApprovalDropGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.pending_id);
        if self
            .surfaces
            .snapshot()
            .0
            .as_ref()
            .is_some_and(|s| s.surface_id == self.surface_id)
        {
            cancel_overlay_expiry(&self.overlay_expiry_cancel);
            self.surfaces.clear_overlay();
            sync_surfaces_to_ui(&self.surfaces, &self.ui);
        }
    }
}

/// Mints a Polkit-style A2UI `ApprovalOverlay` for a high-risk browser action and awaits
/// user Approve (`Enter`) / Deny (`Escape`) / expiry / barge-in cancellation.
#[derive(Clone)]
pub(crate) struct DaemonBrowserApprovalRequester {
    pub(crate) surfaces: Arc<SurfaceRegistry>,
    pub(crate) overlay_expiry_cancel: Arc<Mutex<Option<CancellationToken>>>,
    pub(crate) ui: Arc<UiStatePublisher>,
    pub(crate) pending: PendingBrowserApprovals,
    pub(crate) audio: Option<Arc<AudioManager>>,
}

impl DaemonBrowserApprovalRequester {
    async fn await_registered_overlay(
        &self,
        pending_id: String,
        surface: A2UiSurface,
        payload: SurfacePayload,
        listener: Option<orca::live::PostListener>,
        cancel: &CancellationToken,
    ) -> Result<bool, String> {
        if cancel.is_cancelled() {
            return Ok(false);
        }

        let (tx, rx) = oneshot::channel::<bool>();
        let surface_id = surface.surface_id.clone();
        let nonce = surface.nonce.clone();
        let expires_at_ms = surface.expires_at_ms.unwrap_or_else(|| {
            Utc::now()
                .timestamp_millis()
                .saturating_add(A2UI_APPROVAL_TTL_MS)
        });

        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(pending_id.clone(), tx);

        if let Err(err) = self.surfaces.register(surface, payload, None) {
            self.pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&pending_id);
            return Err(err.to_string());
        }

        let mut drop_guard = BrowserApprovalDropGuard {
            surfaces: Arc::clone(&self.surfaces),
            overlay_expiry_cancel: Arc::clone(&self.overlay_expiry_cancel),
            ui: Arc::clone(&self.ui),
            pending: Arc::clone(&self.pending),
            pending_id,
            surface_id,
            armed: true,
        };

        sync_surfaces_to_ui(&self.surfaces, &self.ui);
        if let Some(ref audio) = self.audio {
            audio.spawn_chime(ChimeKind::ApprovalPrompt);
        }
        schedule_overlay_expiry(
            &self.overlay_expiry_cancel,
            Arc::clone(&self.surfaces),
            Arc::clone(&self.ui),
            expires_at_ms,
        );

        // Voice and clicks compete for exactly the same registered nonce.
        // If the listener times out, the keyboard and pointer remain available.
        // The overlay owns local mic isolation even after a failed answer.
        let mut listener = listener;
        let answer = async {
            if let Some(listener) = listener.as_mut() {
                if let Some(allow) = listener.listen().await {
                    let action = if allow { "approve_browser" } else { "deny" };
                    if self
                        .surfaces
                        .consume_action(&drop_guard.surface_id, action, &nonce)
                        .is_ok()
                    {
                        sync_surfaces_to_ui(&self.surfaces, &self.ui);
                        if let Some(tx) = self
                            .pending
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .remove(&drop_guard.pending_id)
                        {
                            let _ = tx.send(allow && !cancel.is_cancelled());
                        }
                    }
                } else if self
                    .surfaces
                    .end_post_voice_review(&drop_guard.surface_id, &nonce)
                {
                    sync_surfaces_to_ui(&self.surfaces, &self.ui);
                }
            }
            std::future::pending::<()>().await
        };
        let wait_ms = (A2UI_APPROVAL_TTL_MS.max(1_000) as u64) + 250;
        let decision = tokio::select! {
            biased;
            _ = cancel.cancelled() => false,
            _ = tokio::time::sleep(Duration::from_millis(wait_ms)) => false,
            _ = answer => unreachable!(),
            res = rx => {
                if let Ok(approved) = res {
                    drop_guard.disarm();
                    approved && !cancel.is_cancelled()
                } else {
                    false
                }
            }
        };

        Ok(decision)
    }
}

#[async_trait]
impl BrowserApprovalRequester for DaemonBrowserApprovalRequester {
    async fn request_approval(
        &self,
        req: BrowserApprovalRequest,
        cancel: &CancellationToken,
    ) -> Result<bool, String> {
        if cancel.is_cancelled() {
            return Ok(false);
        }

        let pending_id = Uuid::new_v4().to_string();
        let now_ms = Utc::now().timestamp_millis();
        let (surface, listener) = if let Some(post) = &req.post_review {
            if !matches!(
                req.origin.as_str(),
                "https://x.com"
                    | "https://www.x.com"
                    | "https://twitter.com"
                    | "https://www.twitter.com"
            ) || post.account.trim().is_empty()
                || post.text.trim().is_empty()
            {
                return Ok(false);
            }
            let listener = post
                .audience
                .as_deref()
                .filter(|v| !v.trim().is_empty())
                .and_then(|_| orca::live::PostListener::begin());
            (
                build_post_review_surface(post, listener.is_some(), now_ms),
                listener,
            )
        } else {
            (
                build_browser_approval_surface(
                    &req.origin,
                    &req.action_summary,
                    &req.risk_reason,
                    now_ms,
                ),
                None,
            )
        };
        let payload = SurfacePayload::BrowserActionApproval {
            pending_id: pending_id.clone(),
            tab_id: req.tab_id,
            origin: req.origin,
            action_summary: req.action_summary,
            risk_reason: req.risk_reason,
        };
        self.await_registered_overlay(pending_id, surface, payload, listener, cancel)
            .await
    }
}

#[async_trait]
impl UrlApprovalRequester for DaemonBrowserApprovalRequester {
    async fn request_url_approval(
        &self,
        req: UrlApprovalRequest,
        cancel: &CancellationToken,
    ) -> Result<bool, String> {
        if cancel.is_cancelled() {
            return Ok(false);
        }

        let pending_id = Uuid::new_v4().to_string();
        let now_ms = Utc::now().timestamp_millis();
        let (surface_kind, tab_id, origin, action_summary, risk_reason) = match req {
            UrlApprovalRequest::UnmentionedUrl {
                tool_name,
                url,
                host,
                goal,
                ..
            } => {
                let parsed_origin = origin_from_url(&url);
                let summary = format!("{tool_name}: {url}");
                (
                    UrlApprovalSurfaceKind::UnmentionedUrl {
                        tool_name,
                        host: host.clone(),
                        url,
                        goal,
                    },
                    0,
                    if parsed_origin.is_empty() {
                        host
                    } else {
                        parsed_origin
                    },
                    summary,
                    "Unmentioned external website requested by LLM".to_string(),
                )
            }
            UrlApprovalRequest::PostReadBrowserAct {
                origin,
                domain,
                goal,
                tab_id,
            } => (
                UrlApprovalSurfaceKind::PostReadBrowserAct {
                    domain,
                    origin: origin.clone(),
                    goal: goal.clone(),
                },
                tab_id.unwrap_or(0),
                origin,
                goal,
                "Browser action requested after reading untrusted page content".to_string(),
            ),
            UrlApprovalRequest::PostReadBrowserBadgeClick {
                origin,
                domain,
                badge_num,
                tab_id,
            } => (
                UrlApprovalSurfaceKind::PostReadBrowserBadgeClick {
                    domain,
                    origin: origin.clone(),
                    badge_num,
                },
                tab_id.unwrap_or(0),
                origin,
                format!("Click browser badge #{badge_num}"),
                "Browser badge click requested after accessing untrusted page content".to_string(),
            ),
        };

        let surface = build_url_approval_surface(&surface_kind, now_ms);
        let payload = SurfacePayload::BrowserActionApproval {
            pending_id: pending_id.clone(),
            tab_id,
            origin,
            action_summary,
            risk_reason,
        };
        self.await_registered_overlay(pending_id, surface, payload, None, cancel)
            .await
    }
}

/// Bridges `ActionExecutor`'s `BrowserToolBackend` trait to `BrowserManager`,
/// `AuxiliaryDecisionGate`, `BrainRuntime`, A2UI `ApprovalOverlay`, and the active turn's
/// `CancellationToken`.
#[derive(Clone)]
pub(crate) struct DaemonBrowserBridge {
    pub(crate) input_cancel: Option<CancellationToken>,
    pub(crate) browser: BrowserManager,
    pub(crate) aux_decisions: Arc<dyn AuxiliaryDecisionGate>,
    pub(crate) brain_runtime: Arc<RwLock<BrainRuntime>>,
    pub(crate) runtime_mode: Arc<AtomicU8>,
    pub(crate) approver: DaemonBrowserApprovalRequester,
    pub(crate) active_turn: Arc<Mutex<Option<ActiveTurn>>>,
    pub(crate) sandbox_config: SandboxConfig,
}

impl DaemonBrowserBridge {
    pub(crate) fn current_cancel(&self) -> CancellationToken {
        if let Some(cancel) = &self.input_cancel {
            return cancel.clone();
        }
        self.active_turn
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|t| t.cancel.clone())
            .unwrap_or_default()
    }
}

#[async_trait]
impl BrowserToolBackend for DaemonBrowserBridge {
    fn for_input(
        &self,
        active_since_ms: Option<i64>,
        cancel: &CancellationToken,
    ) -> Option<Arc<dyn BrowserToolBackend>> {
        let mut scoped = self.clone();
        if let Some(started_ms) = active_since_ms {
            scoped.browser = self.browser.for_active_input(started_ms);
        }
        scoped.input_cancel = Some(cancel.clone());
        Some(Arc::new(scoped))
    }

    async fn active_origin(&self) -> Option<String> {
        self.browser
            .active_tab_origin_fast(Duration::from_millis(120), &self.current_cancel())
            .await
    }

    async fn list_tabs(&self) -> Result<Vec<BrowserTab>, String> {
        let cancel = self.current_cancel();
        self.browser
            .list_tabs(true, &cancel)
            .await
            .map_err(browser_error_for_user)
    }

    async fn read_page(&self, tab_id: Option<i64>) -> Result<BrowserSnapshot, String> {
        let cancel = self.current_cancel();
        self.browser
            .snapshot(
                tab_id,
                DEFAULT_MAX_ELEMENTS,
                DEFAULT_MAX_TEXT_CHARS,
                false,
                &cancel,
            )
            .await
            .map_err(browser_error_for_user)
    }

    async fn navigate(&self, url: &str, tab_id: Option<i64>) -> Result<NavigateResult, String> {
        let cancel = self.current_cancel();
        self.browser
            .navigate(tab_id, url, DEFAULT_NAVIGATE_WAIT_MS, &cancel)
            .await
            .map_err(browser_error_for_user)
    }

    async fn run_goal(
        &self,
        goal: &str,
        tab_id: Option<i64>,
        start_url: Option<&str>,
        new_tab: bool,
    ) -> Result<BrowserGoalOutcome, String> {
        let cancel = self.current_cancel();
        let norm = goal.trim().to_ascii_lowercase();
        let has_start_url = start_url.map(str::trim).is_some_and(|s| !s.is_empty());

        // Zero-LLM fast path for direct Tier-0 smooth browser scrolling
        // ("scroll down" / "scroll up" / "scroll to top" / "scroll to bottom").
        if !has_start_url && !new_tab {
            let quick_scroll = match norm.as_str() {
                "scroll down" => Some(("scroll_down", "Scrolled down.")),
                "scroll up" => Some(("scroll_up", "Scrolled up.")),
                "scroll to top" | "scroll to the top" | "scroll top" => {
                    Some(("scroll_top", "Scrolled to the top."))
                }
                "scroll to bottom"
                | "scroll to the bottom"
                | "scroll to the end"
                | "scroll to end"
                | "scroll bottom" => Some(("scroll_bottom", "Scrolled to the bottom.")),
                _ => None,
            };
            if let Some((kind, summary)) = quick_scroll {
                let res = self
                    .browser
                    .scroll_quick_kind(tab_id, kind, &cancel)
                    .await
                    .map_err(browser_error_for_user)?;
                return Ok(BrowserGoalOutcome {
                    status: "done".to_string(),
                    summary: summary.to_string(),
                    steps: 1,
                    confirmed_actions: vec![orca::browser::ConfirmedBrowserAction::Scroll],
                    decisions_made: 0,
                    final_url: (!res.url.is_empty()).then_some(res.url),
                    final_title: (!res.title.is_empty()).then_some(res.title),
                    approval_requested: false,
                    aborted_injection: false,
                    action_log: vec![res.executed_kind],
                });
            }
        }

        if has_start_url {
            focus_browser_window_best_effort(&self.sandbox_config).await;
        }

        let active_brain = Arc::clone(
            &self
                .brain_runtime
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .provider,
        );
        let is_local_mode =
            RuntimeMode::from_u8(self.runtime_mode.load(Ordering::Acquire)) == RuntimeMode::Local;
        self.browser
            .run_goal_with_options(
                goal,
                BrowserGoalOptions {
                    tab_id,
                    start_url: start_url
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string),
                    new_tab: Some(new_tab),
                    privacy_mode: self.browser.privacy_mode() || is_local_mode,
                },
                self.aux_decisions.as_ref(),
                active_brain.as_ref(),
                &self.approver,
                &cancel,
            )
            .await
            .map_err(browser_error_for_user)
    }

    async fn show_badges(&self, tab_id: Option<i64>) -> Result<ShowBadgesResult, String> {
        let cancel = self.current_cancel();
        self.browser
            .show_badges(tab_id, DEFAULT_MAX_ELEMENTS, &cancel)
            .await
            .map_err(browser_error_for_user)
    }

    async fn hide_badges(&self, tab_id: Option<i64>) -> Result<HideBadgesResult, String> {
        let cancel = self.current_cancel();
        self.browser
            .hide_badges(tab_id, &cancel)
            .await
            .map_err(browser_error_for_user)
    }

    async fn click_badge(&self, num: u32, tab_id: Option<i64>) -> Result<ClickBadgeResult, String> {
        let cancel = self.current_cancel();
        self.browser
            .click_badge(tab_id, num, Some(&self.approver), &cancel)
            .await
            .map_err(browser_error_for_user)
    }

    async fn copy_page(&self, tab_id: Option<i64>) -> Result<CopyPageResult, String> {
        let cancel = self.current_cancel();
        self.browser
            .copy_page_to_clipboard(tab_id, &cancel)
            .await
            .map_err(browser_error_for_user)
    }

    async fn switch_tab(
        &self,
        tab_id: Option<i64>,
        query: Option<&str>,
    ) -> Result<SwitchTabResult, String> {
        let cancel = self.current_cancel();
        let switched = self
            .browser
            .switch_tab(tab_id, query, &cancel)
            .await
            .map_err(browser_error_for_user)?;
        focus_browser_window_best_effort(&self.sandbox_config).await;
        Ok(switched)
    }

    async fn media_control(
        &self,
        tab_id: Option<i64>,
        tab_query: Option<&str>,
        action: &str,
        value: Option<f64>,
    ) -> Result<BrowserMediaResult, String> {
        let cancel = self.current_cancel();
        self.browser
            .media_control(tab_id, tab_query, action, value, &cancel)
            .await
            .map_err(browser_error_for_user)
    }

    async fn tab_control(
        &self,
        action: &str,
        tab_id: Option<i64>,
        tab_query: Option<&str>,
        force_pinned: bool,
        bypass_cache: bool,
    ) -> Result<BrowserTabControlResult, String> {
        let cancel = self.current_cancel();
        self.browser
            .tab_control(action, tab_id, tab_query, force_pinned, bypass_cache, &cancel)
            .await
            .map_err(|e| match e {
                BrowserError::Rpc { ref code, .. } if code == "pinned_tab" => {
                    "Tab is pinned (pinned_tab): ask the user for confirmation before closing a pinned tab with force_pinned=true.".to_string()
                }
                other => browser_error_for_user(other),
            })
    }
}

fn browser_error_for_user(err: BrowserError) -> String {
    match err {
        BrowserError::Rpc { code, message, .. }
            if matches!(code.as_str(), "user_takeover" | "ambiguous_tab") =>
        {
            message
        }
        other => other.to_string(),
    }
}

/// Formats live `BrowserManager` activity for `ui_state.json`, redacting DOM button labels
/// and hostnames to generic `"Controlling browser…"` when `privacy_mode` is enabled (L6).
pub(crate) fn format_browser_activity_for_ui(
    activity: Option<&str>,
    privacy_mode: bool,
) -> Option<String> {
    let raw = activity.map(str::trim).filter(|s| !s.is_empty())?;
    if privacy_mode {
        Some("Controlling browser…".to_string())
    } else {
        Some(raw.to_string())
    }
}

/// Best-effort raises the active browser window in Hyprland so tab switches and visual browser
/// actions are immediately visible on screen (strictly argv-only, scrubbed env, short timeout).
pub(crate) async fn focus_browser_window_best_effort(sandbox_cfg: &SandboxConfig) {
    let ctx = read_desktop_context().await;
    let (resolved, _) = resolve_focus_app_alias("browser", &ctx.open_apps);
    let Ok(target) = validate_app_name(&resolved) else {
        return;
    };
    let mut cmd = tokio_command("omarchy");
    scrub_child_env_for_harness(&mut cmd, None, sandbox_cfg);
    cmd.args(["hyprland", "focus", "app", &target])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);
    let _ = tokio::time::timeout(Duration::from_secs(2), cmd.status()).await;
}

/// Bridges `ActionExecutor`'s `JobToolBackend` trait to `JobManager` while preferring the
/// most recently announced job when voice follow-ups omit `job_id`, and gating voice-triggered
/// `JobMode::Execute` requests behind a trusted A2UI `ApprovalOverlay` when configured.
pub(crate) struct DaemonJobBridge {
    pub(crate) jobs: JobManager,
    pub(crate) jobs_cfg: JobsConfig,
    pub(crate) last_announced_job_id: Arc<Mutex<Option<String>>>,
    pub(crate) surfaces: Arc<SurfaceRegistry>,
    pub(crate) overlay_expiry_cancel: Arc<Mutex<Option<CancellationToken>>>,
    pub(crate) ui: Arc<UiStatePublisher>,
    pub(crate) audio: Option<Arc<AudioManager>>,
}

impl DaemonJobBridge {
    pub(crate) fn preferred_job_id(&self, explicit: Option<&str>) -> Option<String> {
        if let Some(id) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
            return Some(id.to_string());
        }
        let guard = self
            .last_announced_job_id
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.clone()
    }

    pub(crate) fn resolve_effective_harness(
        &self,
        requested: Option<&str>,
    ) -> Result<(String, Option<String>), String> {
        self.jobs
            .select_harness_preview(requested)
            .map_err(|e| e.to_string())
    }
}

#[async_trait]
impl JobToolBackend for DaemonJobBridge {
    async fn submit_job(&self, mut req: SubmitJobRequest) -> Result<SubmitJobOutcome, String> {
        self.jobs
            .check_delegation_mode()
            .map_err(|err| err.to_string())?;
        if req.mode == JobMode::Execute && self.jobs_cfg.require_execute_approval {
            // Smartly resolve `~`, `~/`, `<project>`, `~/<project>` against `allowed_workdirs`,
            // then validate and canonicalize BEFORE minting an approval overlay so missing or
            // forbidden paths (e.g. ~/.ssh, /etc, ~/missing) are rejected with zero overlay shown.
            let home = self.jobs.effective_home_dir();
            let resolved_workdir = resolve_delegate_workdir_with_home(
                req.workdir.as_deref().and_then(std::path::Path::to_str),
                self.jobs_cfg.default_workdir.as_deref(),
                &self.jobs_cfg.allowed_workdirs,
                &home,
            );
            let validated_workdir = validate_workdir_with_home(
                resolved_workdir.as_deref().or(req.workdir.as_deref()),
                self.jobs_cfg.default_workdir.as_deref(),
                &self.jobs_cfg.allowed_workdirs,
                JobMode::Execute,
                &home,
            )
            .map_err(|e| e.to_string())?;
            req.workdir = Some(validated_workdir.clone());

            // M3: Resolve effective harness via quota::select_harness BEFORE minting the approval
            // overlay and pin it on the pending request so the user approves the exact harness
            // that will actually run.
            let (selected_harness, fallback_note) =
                self.resolve_effective_harness(req.harness.as_deref())?;
            req.harness = Some(selected_harness.clone());
            let harness_display = match fallback_note {
                Some(_) => format!("{selected_harness} (quota fallback)"),
                None => selected_harness,
            };

            let workdir_display = shorten_home_for_display(&validated_workdir, &home);
            let workspace =
                review_workspace(validated_workdir, self.jobs_cfg.isolate_git_worktree, None)
                    .await?;
            let isolation = ApprovalAccess {
                isolation: workspace.isolation(),
                sandbox: self.jobs.worker_sandbox(),
            };
            let now_ms = Utc::now().timestamp_millis();
            let surface = build_execute_approval_surface(
                &req.goal,
                &workdir_display,
                &harness_display,
                req.effort,
                isolation,
                now_ms,
            );
            let surface_id = surface.surface_id.clone();
            let expires_at_ms = surface
                .expires_at_ms
                .unwrap_or_else(|| now_ms.saturating_add(A2UI_APPROVAL_TTL_MS));
            self.surfaces
                .register(
                    surface,
                    SurfacePayload::ExecuteApproval {
                        request: req,
                        workspace,
                    },
                    None,
                )
                .map_err(|e| e.to_string())?;
            sync_surfaces_to_ui(&self.surfaces, &self.ui);
            if let Some(ref audio) = self.audio {
                audio.spawn_chime(ChimeKind::ApprovalPrompt);
            }
            schedule_overlay_expiry(
                &self.overlay_expiry_cancel,
                Arc::clone(&self.surfaces),
                Arc::clone(&self.ui),
                expires_at_ms,
            );
            return Ok(SubmitJobOutcome::AwaitingApproval {
                surface_id,
                harness: harness_display,
                workdir: workdir_display,
                expires_in_secs: (A2UI_APPROVAL_TTL_MS / 1000) as u64,
            });
        }

        let job = self.jobs.submit_job(req).await.map_err(|e| e.to_string())?;
        Ok(SubmitJobOutcome::Started(Box::new(job)))
    }

    async fn get_job(&self, job_id: Option<&str>) -> Result<JobDetail, String> {
        let explicit = job_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let preferred = if explicit.is_none() {
            self.preferred_job_id(None)
        } else {
            None
        };
        let jobs = self.jobs.clone();
        tokio::task::spawn_blocking(move || {
            if let Some(id) = explicit {
                return jobs.get_job(Some(&id));
            }
            if let Some(pref) = preferred {
                if let Ok(detail) = jobs.get_job(Some(&pref)) {
                    return Ok(detail);
                }
            }
            jobs.get_job(None)
        })
        .await
        .map_err(|e| format!("get_job task failed: {e}"))?
        .map_err(|e| e.to_string())
    }

    async fn active_jobs(&self) -> Result<Vec<JobSummary>, String> {
        let jobs = self.jobs.clone();
        tokio::task::spawn_blocking(move || jobs.active_jobs())
            .await
            .map_err(|e| format!("active_jobs task failed: {e}"))?
            .map_err(|e| e.to_string())
    }

    async fn cancel_job(&self, job_id: Option<&str>) -> Result<JobSummary, String> {
        self.jobs
            .cancel_job(job_id)
            .await
            .map_err(|e| e.to_string())
    }

    async fn open_job_terminal(&self, job_id: Option<&str>) -> Result<JobSummary, String> {
        if let Some(explicit) = job_id.map(str::trim).filter(|s| !s.is_empty()) {
            return self
                .jobs
                .open_job_terminal(Some(explicit))
                .await
                .map_err(|e| e.to_string());
        }
        if let Some(preferred) = self.preferred_job_id(None) {
            let jobs = self.jobs.clone();
            let pref_check = preferred.clone();
            let exists =
                tokio::task::spawn_blocking(move || jobs.get_job(Some(&pref_check)).is_ok())
                    .await
                    .unwrap_or(false);
            if exists {
                return self
                    .jobs
                    .open_job_terminal(Some(&preferred))
                    .await
                    .map_err(|e| e.to_string());
            }
        }
        self.jobs
            .open_job_terminal(None)
            .await
            .map_err(|e| e.to_string())
    }

    async fn submit_followup(
        &self,
        job_id: Option<&str>,
        message: &str,
        allow_execute: bool,
    ) -> Result<SubmitJobOutcome, String> {
        self.jobs
            .check_delegation_mode()
            .map_err(|err| err.to_string())?;
        let target = self.get_job(job_id).await?;

        // H1: Follow-ups targeting a write-enabled `JobMode::Execute` job MUST honor both the
        // deterministic raw-transcript edit-intent check AND the trusted A2UI ApprovalOverlay.
        if target.job.mode == JobMode::Execute {
            if !allow_execute {
                return Err(
                    "Refused follow-up: target job is in write-enabled execute mode, but your request did not explicitly ask to edit, fix, build, or change files."
                        .to_string(),
                );
            }
            if self.jobs_cfg.require_execute_approval {
                let home = self.jobs.effective_home_dir();
                let validated_workdir = validate_workdir_with_home(
                    Some(std::path::Path::new(&target.job.workdir)),
                    self.jobs_cfg.default_workdir.as_deref(),
                    &self.jobs_cfg.allowed_workdirs,
                    JobMode::Execute,
                    &home,
                )
                .map_err(|e| e.to_string())?;
                let workdir_display = shorten_home_for_display(&validated_workdir, &home);
                let pending = if target.job.worktree_state.as_deref() == Some("pending_review") {
                    Some(std::path::PathBuf::from(
                        target
                            .worktree_path
                            .as_deref()
                            .ok_or("The previous edit is missing its worktree.")?,
                    ))
                } else {
                    None
                };
                let workspace = review_workspace(
                    validated_workdir,
                    self.jobs_cfg.isolate_git_worktree,
                    pending,
                )
                .await?;
                let isolation = ApprovalAccess {
                    isolation: workspace.isolation(),
                    sandbox: self.jobs.worker_sandbox(),
                };
                let now_ms = Utc::now().timestamp_millis();
                let surface = build_execute_followup_approval_surface(
                    &target.job.id,
                    &target.job.title,
                    message,
                    &workdir_display,
                    &target.job.harness,
                    isolation,
                    now_ms,
                );
                let surface_id = surface.surface_id.clone();
                let expires_at_ms = surface
                    .expires_at_ms
                    .unwrap_or_else(|| now_ms.saturating_add(A2UI_APPROVAL_TTL_MS));
                self.surfaces
                    .register(
                        surface,
                        SurfacePayload::ExecuteFollowupApproval {
                            workspace,
                            job_id: target.job.id.clone(),
                            message: message.to_string(),
                        },
                        None,
                    )
                    .map_err(|e| e.to_string())?;
                sync_surfaces_to_ui(&self.surfaces, &self.ui);
                if let Some(ref audio) = self.audio {
                    audio.spawn_chime(ChimeKind::ApprovalPrompt);
                }
                schedule_overlay_expiry(
                    &self.overlay_expiry_cancel,
                    Arc::clone(&self.surfaces),
                    Arc::clone(&self.ui),
                    expires_at_ms,
                );
                return Ok(SubmitJobOutcome::AwaitingApproval {
                    surface_id,
                    harness: target.job.harness,
                    workdir: workdir_display,
                    expires_in_secs: (A2UI_APPROVAL_TTL_MS / 1000) as u64,
                });
            }
        }

        let job = self
            .jobs
            .submit_followup(Some(&target.job.id), message)
            .await
            .map_err(|e| e.to_string())?;
        Ok(SubmitJobOutcome::Started(Box::new(job)))
    }
}

#[cfg(test)]
mod embed_queue_tests {
    use super::*;

    #[tokio::test]
    async fn a_save_during_indexing_runs_in_a_bounded_follow_up_pass() {
        let root = std::env::temp_dir().join(format!("orca-queue-{}", Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let ledger = Ledger::open(&root.join("ledger.db")).unwrap();
        let queue = Arc::new(EmbedSyncQueue::default());
        let embedder: Arc<dyn EmbeddingBackend> = Arc::new(orca::embed::HashMockEmbedder::new(32));
        let stop = CancellationToken::new();
        let request = |with_ledger: bool| EmbedSyncRequest {
            embedder: embedder.clone(),
            shutdown: stop.clone(),
            shutdown_cancel: Arc::new(AtomicBool::new(false)),
            file_index: None,
            max_embedded_files: 0,
            file_batch_limit: 0,
            ledger: with_ledger.then(|| ledger.clone()),
            max_embedded_memories: 64,
            ledger_batch_limit: 8,
            log_unchanged_as_info: false,
        };
        // Freeze the first worker between dequeuing and finishing its pass.
        let worker = queue.enqueue(request(false)).unwrap();
        assert!(queue.pending.lock().unwrap().take().is_some());
        for i in 0..20 {
            ledger
                .save_memory("preference", &format!("Local preference number {i}"), false)
                .unwrap();
            assert!(spawn_background_embed_sync(queue.clone(), request(true)));
        }
        // A subsequent file-only update cannot drop the pending ledger.
        assert!(queue.enqueue(request(false)).is_none());
        assert!(queue
            .pending
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .ledger
            .is_some());
        assert!(queue.is_busy());
        queue.run(worker).await;
        assert!(!queue.is_busy());
        assert_eq!(ledger.embedded_memory_count().unwrap(), 20);
        stop.cancel();
        assert!(!spawn_background_embed_sync(queue, request(true)));
        drop(ledger);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
