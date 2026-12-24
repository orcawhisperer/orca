//! Local file index A2UI surface builders, progress/stats executors, and file UI actions.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use chrono::Utc;
use tokio_util::sync::CancellationToken;
use tracing::warn;
use uuid::Uuid;

use orca::a2ui::{
    build_file_index_status_surface, build_file_preview_surface,
    build_file_results_surface_with_total, file_results_payload, generate_nonce, A2UiSurface,
    FileIndexStatusCardInput, FileResultCardItem, SurfacePayload, SurfaceRegistry,
    A2UI_FILE_RESULTS_TTL_MS, A2UI_GLANCE_TTL_MS,
};
use orca::actions::{
    is_file_tool_name, wrap_untrusted_file_metadata, LlmTurnPolicy,
    MAX_VISIBLE_FILE_RESULTS_CARD_ITEMS,
};
use orca::config::expand_tilde;
use orca::discourse::{has_explicit_reset_phrase, DiscourseMode, SessionService};
use orca::embed::EmbeddingBackend;
use orca::files::{
    expand_tilde_path, format_modified_label, format_size_label, sanitize_text_output, FileHit,
    FileIndex, FileIndexConfig, FileIndexStatus, FilePreview,
};
use orca::ipc::IpcResponse;
use orca::router_t0::strip_wake_prefix;
use orca::types::{FilesConfig, RouterDecision, ToolCall, ToolResult};
use orca::ui_state::{UiFileIndexSummary, UiStatePublisher};

use super::bridges::{spawn_background_embed_sync, EmbedSyncQueue, EmbedSyncRequest};
use super::surfaces::{schedule_glance_expiry, sync_surfaces_to_ui};

pub(crate) fn to_ui_file_index_summary(st: &FileIndexStatus) -> UiFileIndexSummary {
    let last_scan_label = st
        .last_scan_unix
        .map(format_modified_label)
        .unwrap_or_else(|| "never".to_string());
    UiFileIndexSummary {
        state: st.state.clone(),
        roots_done: st.roots_done,
        roots_total: st.roots_total,
        total_files: st.total_files,
        total_folders: st.total_folders,
        total_snippets: st.total_snippets,
        watched_dirs: st.watched_dirs,
        degraded_dirs: st.degraded_dirs,
        last_scan_label,
    }
}

pub(crate) fn to_file_index_status_card_input(st: &FileIndexStatus) -> FileIndexStatusCardInput {
    let last_scan_label = st
        .last_scan_unix
        .map(format_modified_label)
        .unwrap_or_else(|| "never".to_string());
    FileIndexStatusCardInput {
        state: st.state.clone(),
        roots_done: st.roots_done,
        roots_total: st.roots_total,
        total_files: st.total_files,
        total_folders: st.total_folders,
        total_snippets: st.total_snippets,
        watched_dirs: st.watched_dirs,
        degraded_dirs: st.degraded_dirs,
        db_size_label: format_size_label(st.db_size_bytes),
        last_scan_label,
        per_root_counts: st.per_root_counts.clone(),
    }
}

pub(crate) fn publish_file_index_status_surface_shared(
    surfaces: &Arc<SurfaceRegistry>,
    glance_expiry_cancel: &Arc<Mutex<Option<CancellationToken>>>,
    ui: &Arc<UiStatePublisher>,
    status: &FileIndexStatus,
    show_glance: bool,
) -> Result<(), String> {
    ui.set_file_index_summary(Some(to_ui_file_index_summary(status)));
    let input = to_file_index_status_card_input(status);
    let nonce = generate_nonce();
    let surface = build_file_index_status_surface(&input, &nonce).map_err(|e| e.to_string())?;
    let payload = SurfacePayload::FileIndexStatus;
    let glance_expires_at = surface.expires_at_ms.unwrap_or_else(|| {
        Utc::now()
            .timestamp_millis()
            .saturating_add(A2UI_GLANCE_TTL_MS)
    });
    surfaces
        .register_response_surface_with_key(
            surface,
            payload,
            Some("category:file_index_status".to_string()),
            show_glance,
        )
        .map_err(|e| e.to_string())?;
    sync_surfaces_to_ui(surfaces, ui);
    if show_glance {
        schedule_glance_expiry(
            glance_expiry_cancel,
            Arc::clone(surfaces),
            Arc::clone(ui),
            glance_expires_at,
        );
    }
    Ok(())
}

/// Refreshes `ui_state.json`'s `file_index_summary` and, when a `FileIndexStatus` A2UI surface is
/// currently active in the Drawer or Glance Card, republishes it with final stats and a fresh nonce.
pub(crate) fn refresh_file_index_status_surface_if_active(
    surfaces: &Arc<SurfaceRegistry>,
    glance_expiry_cancel: &Arc<Mutex<Option<CancellationToken>>>,
    ui: &Arc<UiStatePublisher>,
    status: &FileIndexStatus,
) {
    ui.set_file_index_summary(Some(to_ui_file_index_summary(status)));
    if surfaces.has_active_dedup_key("category:file_index_status") {
        let show_glance = surfaces.active_glance_has_dedup_key("category:file_index_status");
        if let Err(err) = publish_file_index_status_surface_shared(
            surfaces,
            glance_expiry_cancel,
            ui,
            status,
            show_glance,
        ) {
            warn!(error = %err, "Failed to refresh active FileIndexStatus card");
        }
    }
}

pub(crate) fn format_file_index_status_spoken(st: &FileIndexStatus) -> String {
    match st.state.trim().to_ascii_lowercase().as_str() {
        "scanning" => format!(
            "File index is scanning ({} of {} folders done; {} files, {} folders, {} watched directories).",
            st.roots_done.min(st.roots_total),
            st.roots_total,
            st.total_files,
            st.total_folders,
            st.watched_dirs,
        ),
        "ready" => format!(
            "File index is ready with {} files, {} folders, and {} searchable documents across {} watched directories.",
            st.total_files, st.total_folders, st.total_snippets, st.watched_dirs,
        ),
        _ => format!(
            "File index is idle with {} files and {} folders indexed.",
            st.total_files, st.total_folders,
        ),
    }
}

pub(crate) fn format_file_index_status_ipc_text(st: &FileIndexStatus) -> String {
    let last_scan = st
        .last_scan_unix
        .map(format_modified_label)
        .unwrap_or_else(|| "never".to_string());
    let vectors_part = if st.embedded_files > 0 {
        format!(", {} vectors", st.embedded_files)
    } else {
        String::new()
    };
    let mut text = format!(
        "File index ({}, {}/{} roots): {} files, {} folders, {} snippets{}, {} watched dirs, {} degraded dirs, db {}, last scan {}.",
        st.state,
        st.roots_done.min(st.roots_total),
        st.roots_total,
        st.total_files,
        st.total_folders,
        st.total_snippets,
        vectors_part,
        st.watched_dirs,
        st.degraded_dirs,
        format_size_label(st.db_size_bytes),
        last_scan,
    );
    if !st.per_root_counts.is_empty() {
        let roots: Vec<String> = st
            .per_root_counts
            .iter()
            .map(|(root, count)| format!("{root}: {count}"))
            .collect();
        text.push_str(&format!("\n  roots: {}", roots.join(", ")));
    }
    text
}

pub(crate) async fn execute_file_reindex_with_progress(
    index: &Arc<FileIndex>,
    surfaces: &Arc<SurfaceRegistry>,
    glance_expiry_cancel: &Arc<Mutex<Option<CancellationToken>>>,
    ui: &Arc<UiStatePublisher>,
    show_glance: bool,
) -> Result<FileIndexStatus, String> {
    let idx = Arc::clone(index);
    let ui_progress = Arc::clone(ui);
    let join_res = tokio::task::spawn_blocking(move || {
        idx.reindex_with_progress(|st| {
            ui_progress.set_file_index_summary(Some(to_ui_file_index_summary(&st)));
        })
        .map_err(|e| e.to_string())?;
        Ok::<FileIndexStatus, String>(idx.status())
    })
    .await;

    let status = match join_res {
        Ok(Ok(status)) => status,
        Ok(Err(err)) => {
            ui.set_file_index_summary(Some(to_ui_file_index_summary(&index.status())));
            return Err(err);
        }
        Err(join_err) => {
            ui.set_file_index_summary(Some(to_ui_file_index_summary(&index.status())));
            return Err(format!("file reindex task failed: {join_err}"));
        }
    };

    if let Err(err) = publish_file_index_status_surface_shared(
        surfaces,
        glance_expiry_cancel,
        ui,
        &status,
        show_glance,
    ) {
        warn!(error = %err, "Failed to refresh FileIndexStatus A2UI card after reindex");
    }
    Ok(status)
}

pub(crate) async fn execute_file_stats_ipc(
    file_index: Option<&Arc<FileIndex>>,
    surfaces: &Arc<SurfaceRegistry>,
    glance_expiry_cancel: &Arc<Mutex<Option<CancellationToken>>>,
    ui: &Arc<UiStatePublisher>,
    card: bool,
) -> IpcResponse {
    let Some(file_index) = file_index else {
        return IpcResponse::Error {
            message: "Local file index is disabled or unavailable.".to_string(),
        };
    };
    let idx = Arc::clone(file_index);
    match tokio::task::spawn_blocking(move || idx.status()).await {
        Ok(status) => {
            ui.set_file_index_summary(Some(to_ui_file_index_summary(&status)));
            if card {
                if let Err(err) = publish_file_index_status_surface_shared(
                    surfaces,
                    glance_expiry_cancel,
                    ui,
                    &status,
                    true,
                ) {
                    warn!(error = %err, "Failed to publish FileIndexStatus card from IPC");
                }
            }
            IpcResponse::Ok {
                message: format_file_index_status_ipc_text(&status),
            }
        }
        Err(err) => IpcResponse::Error {
            message: format!("file stats task failed: {err}"),
        },
    }
}

pub(crate) fn build_file_index_config(cfg: &FilesConfig) -> FileIndexConfig {
    FileIndexConfig {
        db_path: expand_tilde(&cfg.db_path),
        roots: cfg.roots.iter().map(|r| expand_tilde_path(r)).collect(),
        index_document_text: cfg.index_document_text,
        watch_enabled: cfg.watch_enabled,
        max_watches: cfg.max_watches,
        max_pdf_bytes: cfg.max_pdf_bytes,
        max_text_preview_chars: cfg.max_text_preview_chars,
    }
}

pub(crate) fn file_hits_to_card_items(
    hits: &[FileHit],
    privacy_mode: bool,
) -> Vec<FileResultCardItem> {
    hits.iter()
        .take(MAX_VISIBLE_FILE_RESULTS_CARD_ITEMS)
        .map(|h| FileResultCardItem {
            path: h.path.to_string_lossy().to_string(),
            display_path: h.display_path.clone(),
            name: h.name.clone(),
            parent_display: h.parent_display.clone(),
            kind: h.kind.as_str().to_string(),
            size_label: format_size_label(h.size_bytes),
            modified_label: format_modified_label(h.mtime_unix),
            previewable: h.previewable,
            snippet: if privacy_mode {
                None
            } else {
                h.snippet.clone()
            },
        })
        .collect()
}

#[derive(Clone, Copy)]
pub(crate) struct FileSurfaceUiCtx<'a> {
    pub(crate) surfaces: &'a Arc<SurfaceRegistry>,
    pub(crate) glance_expiry_cancel: &'a Arc<Mutex<Option<CancellationToken>>>,
    pub(crate) ui: &'a Arc<UiStatePublisher>,
}

pub(crate) struct FileUiActionInput<'a> {
    pub(crate) payload: &'a SurfacePayload,
    pub(crate) action_id: &'a str,
    pub(crate) consumed_surface: Option<&'a A2UiSurface>,
    pub(crate) was_glance: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct RecentFileFollowupInput<'a> {
    pub(crate) prepared_thread_id: &'a str,
    pub(crate) prepared_mode: DiscourseMode,
    pub(crate) transcript_raw: &'a str,
    pub(crate) thread_idle_secs: u64,
    pub(crate) now: Instant,
}

pub(crate) fn publish_file_results_surface_shared(
    surfaces: &Arc<SurfaceRegistry>,
    glance_expiry_cancel: &Arc<Mutex<Option<CancellationToken>>>,
    ui: &Arc<UiStatePublisher>,
    query: &str,
    hits: &[FileHit],
    privacy_mode: bool,
    show_glance: bool,
) -> Result<(), String> {
    publish_file_results_surface_shared_with_total(
        FileSurfaceUiCtx {
            surfaces,
            glance_expiry_cancel,
            ui,
        },
        query,
        hits,
        hits.len(),
        privacy_mode,
        show_glance,
    )
}

pub(crate) fn publish_file_results_surface_shared_with_total(
    ui_ctx: FileSurfaceUiCtx<'_>,
    query: &str,
    hits: &[FileHit],
    total_count: usize,
    privacy_mode: bool,
    show_glance: bool,
) -> Result<(), String> {
    let FileSurfaceUiCtx {
        surfaces,
        glance_expiry_cancel,
        ui,
    } = ui_ctx;
    let items = file_hits_to_card_items(hits, privacy_mode);
    let nonce = generate_nonce();
    let surface =
        build_file_results_surface_with_total(query, &items, total_count.max(hits.len()), &nonce)
            .map_err(|e| e.to_string())?;
    let payload = file_results_payload(&items);
    let glance_expires_at = surface.expires_at_ms.unwrap_or_else(|| {
        Utc::now()
            .timestamp_millis()
            .saturating_add(A2UI_FILE_RESULTS_TTL_MS)
    });
    surfaces
        .register_response_surface_with_key(
            surface,
            payload,
            Some("category:file_results".to_string()),
            show_glance,
        )
        .map_err(|e| e.to_string())?;
    sync_surfaces_to_ui(surfaces, ui);
    if show_glance {
        schedule_glance_expiry(
            glance_expiry_cancel,
            Arc::clone(surfaces),
            Arc::clone(ui),
            glance_expires_at,
        );
    }
    Ok(())
}

pub(crate) fn publish_file_preview_surface_shared(
    surfaces: &Arc<SurfaceRegistry>,
    glance_expiry_cancel: &Arc<Mutex<Option<CancellationToken>>>,
    ui: &Arc<UiStatePublisher>,
    preview: &FilePreview,
    show_glance: bool,
) -> Result<(), String> {
    let nonce = generate_nonce();
    let surface = build_file_preview_surface(
        &preview.name,
        &preview.display_path,
        preview.kind.as_str(),
        &preview.content,
        preview.truncated,
        &nonce,
    )
    .map_err(|e| e.to_string())?;
    let payload = SurfacePayload::FilePreview {
        path: preview.path.to_string_lossy().to_string(),
    };
    let glance_expires_at = surface.expires_at_ms.unwrap_or_else(|| {
        Utc::now()
            .timestamp_millis()
            .saturating_add(A2UI_GLANCE_TTL_MS)
    });
    surfaces
        .register_response_surface_with_key(
            surface,
            payload,
            Some("category:file_preview".to_string()),
            show_glance,
        )
        .map_err(|e| e.to_string())?;
    sync_surfaces_to_ui(surfaces, ui);
    if show_glance {
        schedule_glance_expiry(
            glance_expiry_cancel,
            Arc::clone(surfaces),
            Arc::clone(ui),
            glance_expires_at,
        );
    }
    Ok(())
}

pub(crate) fn format_file_open_spoken(
    original_path: &Path,
    display_path: &str,
    reveal: bool,
) -> String {
    let label = original_path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(display_path);
    if reveal {
        format!("Asked the file manager to show {label}.")
    } else {
        format!("Requested opening {label}.")
    }
}

/// Strips ANSI CSI (`\x1b[...`), OSC (`\x1b]...(\x07|\x1b\\)`), and standalone ESC sequences as
/// well as unsafe control/bidi characters, collapsing whitespace into a clean single line safe for
/// terminal / IPC output.
pub(crate) fn sanitize_terminal_single_line(raw: &str) -> String {
    let mut stripped = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                // CSI sequence: ESC [ <param/intermediate>* <final 0x40..=0x7E>
                Some('[') => {
                    chars.next();
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                // OSC sequence: ESC ] ... (BEL or ST = ESC \)
                Some(']') => {
                    chars.next();
                    while let Some(c) = chars.next() {
                        if c == '\x07' {
                            break;
                        }
                        if c == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                // Multi-byte ESC intermediate sequence (e.g. ESC ( B) or 2-byte ESC sequence (ESC c, ESC 7)
                Some(c) if (' '..='/').contains(&c) => {
                    chars.next();
                    for n in chars.by_ref() {
                        if ('0'..='~').contains(&n) {
                            break;
                        }
                    }
                }
                Some(_) => {
                    chars.next();
                }
                None => {}
            }
            continue;
        }
        // 8-bit C1 CSI (U+009B) / OSC (U+009D)
        if ch == '\u{009B}' {
            for c in chars.by_ref() {
                if ('@'..='~').contains(&c) {
                    break;
                }
            }
            continue;
        }
        if ch == '\u{009D}' {
            for c in chars.by_ref() {
                if c == '\x07' || c == '\u{009C}' {
                    break;
                }
            }
            continue;
        }
        stripped.push(ch);
    }
    sanitize_text_output(&stripped)
        .chars()
        .map(|c| if matches!(c, '\n' | '\t') { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

pub(crate) fn sanitize_file_spoken_label(raw: &str) -> String {
    sanitize_terminal_single_line(raw)
}

pub(crate) fn format_files_find_ipc_output(
    query: &str,
    hits: &[FileHit],
    privacy_mode: bool,
) -> String {
    let clean_query = sanitize_terminal_single_line(query);
    if hits.is_empty() {
        return format!("No matching local files found for '{clean_query}'.");
    }
    let mut lines = Vec::with_capacity(hits.len());
    for (idx_pos, hit) in hits.iter().enumerate() {
        let num = idx_pos + 1;
        let clean_name = sanitize_terminal_single_line(&hit.name);
        let clean_parent = sanitize_terminal_single_line(&hit.parent_display);
        let clean_path = sanitize_terminal_single_line(&hit.display_path);
        let mut row = format!(
            "{num}. [{}] {} — {} ({}, {})\n   {}",
            hit.kind,
            clean_name,
            clean_parent,
            format_size_label(hit.size_bytes),
            format_modified_label(hit.mtime_unix),
            clean_path,
        );
        if !privacy_mode {
            if let Some(ref snip) = hit.snippet {
                let clean_snip = sanitize_terminal_single_line(snip);
                if !clean_snip.is_empty() {
                    row.push_str(&format!("\n   snippet: {clean_snip}"));
                }
            }
        }
        lines.push(row);
    }
    lines.join("\n")
}

pub(crate) struct ReindexInFlightGuard {
    flag: Arc<AtomicBool>,
}

impl ReindexInFlightGuard {
    pub(crate) fn try_acquire(flag: &Arc<AtomicBool>) -> Option<Self> {
        flag.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| Self {
                flag: Arc::clone(flag),
            })
    }
}

impl Drop for ReindexInFlightGuard {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

pub(crate) type ReindexEmbedOnComplete = (
    Arc<dyn EmbeddingBackend>,
    Arc<EmbedSyncQueue>,
    CancellationToken,
    Arc<AtomicBool>,
    usize,
);

/// Executes a nonce-verified interactive A2UI `ui-action` for [`SurfacePayload::FileIndexStatus`]
/// (`"reindex"`) asynchronously so IPC returns immediately (well within Quickshell's 8s
/// `uiActionProcess` timeout) while `ui_state.json` updates live and any active
/// `FileIndexStatus` card refreshes with final stats upon completion.
pub(crate) fn execute_file_index_status_reindex_ui_action(
    file_index: Option<&Arc<FileIndex>>,
    reindex_in_flight: &Arc<AtomicBool>,
    ui_ctx: FileSurfaceUiCtx<'_>,
    show_glance: bool,
    embed_on_complete: Option<ReindexEmbedOnComplete>,
) -> IpcResponse {
    let FileSurfaceUiCtx {
        surfaces,
        glance_expiry_cancel,
        ui,
    } = ui_ctx;
    let Some(index) = file_index else {
        return IpcResponse::Error {
            message: "Local file index is disabled or unavailable.".to_string(),
        };
    };

    let Some(in_flight_guard) = ReindexInFlightGuard::try_acquire(reindex_in_flight) else {
        let mut status = index.status();
        status.state = "scanning".to_string();
        if let Err(err) = publish_file_index_status_surface_shared(
            surfaces,
            glance_expiry_cancel,
            ui,
            &status,
            show_glance,
        ) {
            warn!(error = %err, "Failed to refresh in-progress FileIndexStatus card");
        }
        return IpcResponse::Ok {
            message: "Local file reindex is already running in the background.".to_string(),
        };
    };

    // Publish an immediate `"scanning"` card so the surface stays visible with a fresh nonce
    // while the background scan runs asynchronously.
    let mut scanning_status = index.status();
    scanning_status.state = "scanning".to_string();
    if let Err(err) = publish_file_index_status_surface_shared(
        surfaces,
        glance_expiry_cancel,
        ui,
        &scanning_status,
        show_glance,
    ) {
        warn!(error = %err, "Failed to publish scanning FileIndexStatus card");
    }

    let idx = Arc::clone(index);
    let surfaces_bg = Arc::clone(surfaces);
    let glance_bg = Arc::clone(glance_expiry_cancel);
    let ui_bg = Arc::clone(ui);
    tokio::spawn(async move {
        let _guard = in_flight_guard;
        let idx_scan = Arc::clone(&idx);
        let ui_progress = Arc::clone(&ui_bg);
        let join_res = tokio::task::spawn_blocking(move || {
            idx_scan
                .reindex_with_progress(|st| {
                    ui_progress.set_file_index_summary(Some(to_ui_file_index_summary(&st)));
                })
                .map_err(|e| e.to_string())?;
            Ok::<FileIndexStatus, String>(idx_scan.status())
        })
        .await;

        match join_res {
            Ok(Ok(final_status)) => {
                refresh_file_index_status_surface_if_active(
                    &surfaces_bg,
                    &glance_bg,
                    &ui_bg,
                    &final_status,
                );
                if let Some((embedder, busy, shutdown, shutdown_cancel, max_embedded_files)) =
                    embed_on_complete
                {
                    if embedder.is_available() {
                        let _ = spawn_background_embed_sync(
                            busy,
                            EmbedSyncRequest {
                                embedder,
                                shutdown,
                                shutdown_cancel,
                                file_index: Some(Arc::clone(&idx)),
                                max_embedded_files,
                                file_batch_limit: 200,
                                ledger: None,
                                max_embedded_memories: 0,
                                ledger_batch_limit: 0,
                                log_unchanged_as_info: true,
                            },
                        );
                    }
                }
            }
            Ok(Err(err)) => {
                warn!(error = %err, "Background UI-triggered local file reindex failed");
                let final_status = idx.status();
                refresh_file_index_status_surface_if_active(
                    &surfaces_bg,
                    &glance_bg,
                    &ui_bg,
                    &final_status,
                );
            }
            Err(join_err) => {
                warn!(error = %join_err, "Background UI-triggered local file reindex task failed");
                let final_status = idx.status();
                refresh_file_index_status_surface_if_active(
                    &surfaces_bg,
                    &glance_bg,
                    &ui_bg,
                    &final_status,
                );
            }
        }
    });

    IpcResponse::Ok {
        message: "Started local file reindex in the background.".to_string(),
    }
}

pub(crate) fn preserve_file_results_card_if_applicable(
    payload: &SurfacePayload,
    consumed_surface: Option<&A2UiSurface>,
    surfaces: &Arc<SurfaceRegistry>,
    glance_expiry_cancel: &Arc<Mutex<Option<CancellationToken>>>,
    ui: &Arc<UiStatePublisher>,
    privacy_mode: bool,
    show_glance: bool,
) {
    if privacy_mode || !matches!(payload, SurfacePayload::FileResults { .. }) {
        return;
    }
    let Some(surface) = consumed_surface else {
        return;
    };
    match surfaces.preserve_drawer_surface_with_fresh_nonce(
        surface.clone(),
        payload.clone(),
        Some("category:file_results".to_string()),
        show_glance,
    ) {
        Ok(preserved) => {
            sync_surfaces_to_ui(surfaces, ui);
            if show_glance {
                let glance_expires_at = preserved.expires_at_ms.unwrap_or_else(|| {
                    Utc::now()
                        .timestamp_millis()
                        .saturating_add(A2UI_FILE_RESULTS_TTL_MS)
                });
                schedule_glance_expiry(
                    glance_expiry_cancel,
                    Arc::clone(surfaces),
                    Arc::clone(ui),
                    glance_expires_at,
                );
            }
        }
        Err(err) => {
            warn!(error = %err, "Failed to preserve FileResults card with fresh nonce");
        }
    }
}

/// Executes a nonce-verified interactive A2UI `ui-action` for [`SurfacePayload::FileResults`]
/// (`open_N`, `reveal_N`, `preview_N`) or [`SurfacePayload::FilePreview`] (`open_editor`, `reveal`).
///
/// Preserves the `FileResults` card (re-minted with a fresh single-use nonce) on `preview_N`,
/// `reveal_N`, and whenever `open_N` fails (e.g. blocked archive or executable).
pub(crate) async fn execute_file_ui_action(
    action: FileUiActionInput<'_>,
    file_index: Option<&Arc<FileIndex>>,
    ui_ctx: FileSurfaceUiCtx<'_>,
    privacy_mode: bool,
) -> IpcResponse {
    let FileUiActionInput {
        payload,
        action_id,
        consumed_surface,
        was_glance,
    } = action;
    let FileSurfaceUiCtx {
        surfaces,
        glance_expiry_cancel,
        ui,
    } = ui_ctx;
    let Some(index) = file_index else {
        preserve_file_results_card_if_applicable(
            payload,
            consumed_surface,
            surfaces,
            glance_expiry_cancel,
            ui,
            privacy_mode,
            was_glance,
        );
        return IpcResponse::Error {
            message: "Local file index is disabled or unavailable.".to_string(),
        };
    };

    let (verb, target_path) = match payload {
        SurfacePayload::FileResults { .. } => {
            let Some((v, p)) = payload.resolve_file_results_action(action_id) else {
                preserve_file_results_card_if_applicable(
                    payload,
                    consumed_surface,
                    surfaces,
                    glance_expiry_cancel,
                    ui,
                    privacy_mode,
                    was_glance,
                );
                return IpcResponse::Error {
                    message: format!("Unsupported file results action '{action_id}'."),
                };
            };
            (v, p.to_string())
        }
        SurfacePayload::FilePreview { path } => match action_id {
            "open_editor" => ("open", path.clone()),
            "reveal" => ("reveal", path.clone()),
            other => {
                return IpcResponse::Error {
                    message: format!("Unsupported file preview action '{other}'."),
                };
            }
        },
        _ => {
            return IpcResponse::Error {
                message: format!("Unsupported action '{action_id}' for file surface."),
            };
        }
    };

    let expanded = expand_tilde_path(&target_path);
    let orig = expanded.clone();
    let idx = Arc::clone(index);
    match verb {
        "open" => match tokio::task::spawn_blocking(move || idx.open_path(&expanded)).await {
            Ok(Ok(outcome)) => IpcResponse::Ok {
                message: format_file_open_spoken(&orig, &outcome.display_path, false),
            },
            Ok(Err(err)) => {
                preserve_file_results_card_if_applicable(
                    payload,
                    consumed_surface,
                    surfaces,
                    glance_expiry_cancel,
                    ui,
                    privacy_mode,
                    was_glance,
                );
                IpcResponse::Error {
                    message: err.to_string(),
                }
            }
            Err(err) => {
                preserve_file_results_card_if_applicable(
                    payload,
                    consumed_surface,
                    surfaces,
                    glance_expiry_cancel,
                    ui,
                    privacy_mode,
                    was_glance,
                );
                IpcResponse::Error {
                    message: format!("file open action failed: {err}"),
                }
            }
        },
        "reveal" => {
            let res = tokio::task::spawn_blocking(move || idx.reveal_path(&expanded)).await;
            preserve_file_results_card_if_applicable(
                payload,
                consumed_surface,
                surfaces,
                glance_expiry_cancel,
                ui,
                privacy_mode,
                was_glance,
            );
            match res {
                Ok(Ok(outcome)) => IpcResponse::Ok {
                    message: format_file_open_spoken(&orig, &outcome.display_path, true),
                },
                Ok(Err(err)) => IpcResponse::Error {
                    message: err.to_string(),
                },
                Err(err) => IpcResponse::Error {
                    message: format!("file reveal action failed: {err}"),
                },
            }
        }
        "preview" => {
            if privacy_mode {
                return IpcResponse::Error {
                    message: "File preview cards are suppressed while privacy mode is enabled."
                        .to_string(),
                };
            }
            match tokio::task::spawn_blocking(move || idx.preview_path(&expanded)).await {
                Ok(Ok(preview)) => {
                    // Keep the originating FileResults card available in the Drawer with a fresh
                    // nonce BEFORE publishing FilePreview as the foreground Glance Card.
                    preserve_file_results_card_if_applicable(
                        payload,
                        consumed_surface,
                        surfaces,
                        glance_expiry_cancel,
                        ui,
                        privacy_mode,
                        false,
                    );
                    match publish_file_preview_surface_shared(
                        surfaces,
                        glance_expiry_cancel,
                        ui,
                        &preview,
                        true,
                    ) {
                        Ok(()) => IpcResponse::Ok {
                            message: format!("Previewing {}.", preview.name),
                        },
                        Err(err) => IpcResponse::Error { message: err },
                    }
                }
                Ok(Err(err)) => {
                    preserve_file_results_card_if_applicable(
                        payload,
                        consumed_surface,
                        surfaces,
                        glance_expiry_cancel,
                        ui,
                        privacy_mode,
                        was_glance,
                    );
                    IpcResponse::Error {
                        message: err.to_string(),
                    }
                }
                Err(err) => {
                    preserve_file_results_card_if_applicable(
                        payload,
                        consumed_surface,
                        surfaces,
                        glance_expiry_cancel,
                        ui,
                        privacy_mode,
                        was_glance,
                    );
                    IpcResponse::Error {
                        message: format!("file preview action failed: {err}"),
                    }
                }
            }
        }
        other => IpcResponse::Error {
            message: format!("Unsupported file action '{other}'."),
        },
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RecentFileSearchEntry {
    pub(crate) name: String,
    pub(crate) display_path: String,
    pub(crate) is_dir: bool,
}

/// Sanitized, metadata-only snapshot of the most recent Tier-0 `file_find` results (`<= 5` visible
/// card items, ZERO raw file snippets) so immediate follow-ups like `"play the first one"` or
/// `"open the last one"` retain thread context and deterministic `LlmTurnPolicy` ordinal pinning.
#[derive(Debug, Clone)]
pub(crate) struct RecentFileSearchContext {
    pub(crate) offer: Option<FileOffer>,
    pub(crate) invited: bool,
    pub(crate) thread_id: String,
    pub(crate) query: String,
    pub(crate) kind: Option<String>,
    pub(crate) total_count: usize,
    pub(crate) shown_count: usize,
    pub(crate) entries: Vec<RecentFileSearchEntry>,
    pub(crate) tool_call: ToolCall,
    pub(crate) tool_result: ToolResult,
    pub(crate) recorded_at: Instant,
    pub(crate) offered_at: orca::boottime::BootInstant,
}

impl RecentFileSearchContext {
    /// Preserve the session's monotonic ordering while also expiring old
    /// offers across system sleep. Reject out-of-order observations.
    pub(crate) fn age(&self, now: Instant) -> Option<std::time::Duration> {
        Some(
            now.checked_duration_since(self.recorded_at)?
                .max(self.offered_at.elapsed()),
        )
    }
}

pub(crate) fn unwrap_file_metadata_tag(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed
        .strip_prefix("<untrusted_file_metadata>")
        .and_then(|s| s.strip_suffix("</untrusted_file_metadata>"))
        .map(str::trim)
        .unwrap_or(trimmed)
}

pub(crate) fn build_recent_file_search_context_at(
    thread_id: String,
    tool_args: &serde_json::Value,
    result: &ToolResult,
    now: Instant,
) -> Option<RecentFileSearchContext> {
    if result.name != "file_find" || !result.ok {
        return None;
    }
    let data = result.data.as_ref()?;
    if data["has_snippets"] == true || tool_args["search_content"] == true {
        return None;
    }
    let raw_hits = data.get("hits").and_then(serde_json::Value::as_array)?;
    if raw_hits.is_empty() {
        return None;
    }
    let shown_count = data
        .get("shown_count")
        .and_then(serde_json::Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .map(|n| n.min(MAX_VISIBLE_FILE_RESULTS_CARD_ITEMS))
        .unwrap_or_else(|| raw_hits.len().min(MAX_VISIBLE_FILE_RESULTS_CARD_ITEMS))
        .min(raw_hits.len());
    if shown_count == 0 {
        return None;
    }
    let total_count = data
        .get("total_count")
        .or_else(|| data.get("count"))
        .and_then(serde_json::Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(raw_hits.len())
        .max(shown_count);

    let query = data
        .get("query")
        .and_then(serde_json::Value::as_str)
        .or_else(|| tool_args.get("query").and_then(serde_json::Value::as_str))
        .map(sanitize_terminal_single_line)
        .unwrap_or_default();
    let kind = tool_args
        .get("kind")
        .and_then(serde_json::Value::as_str)
        .map(sanitize_terminal_single_line)
        .filter(|s| !s.is_empty());

    let mut entries = Vec::with_capacity(shown_count);
    let mut sanitized_hits = Vec::with_capacity(shown_count);
    for hit in raw_hits.iter().take(shown_count) {
        let raw_name = hit
            .get("name")
            .and_then(serde_json::Value::as_str)
            .map(unwrap_file_metadata_tag)
            .unwrap_or("");
        let raw_display = hit
            .get("display_path")
            .and_then(serde_json::Value::as_str)
            .map(unwrap_file_metadata_tag)
            .unwrap_or("");
        let clean_name = sanitize_terminal_single_line(raw_name);
        let clean_display = sanitize_terminal_single_line(raw_display);
        let is_dir = hit
            .get("is_dir")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true);
        entries.push(RecentFileSearchEntry {
            name: clean_name.clone(),
            display_path: clean_display.clone(),
            is_dir,
        });

        let mut cloned = hit.clone();
        if let Some(obj) = cloned.as_object_mut() {
            // Strictly strip any extracted content snippets from cached file-search context.
            obj.insert("snippet".to_string(), serde_json::Value::Null);
            obj.insert(
                "name".to_string(),
                serde_json::Value::String(wrap_untrusted_file_metadata(&clean_name, 256)),
            );
            obj.insert(
                "display_path".to_string(),
                serde_json::Value::String(wrap_untrusted_file_metadata(&clean_display, 512)),
            );
        }
        sanitized_hits.push(cloned);
    }

    let single_openable_path = if total_count == 1 {
        data.get("single_openable_path")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    } else {
        None
    };

    let mut clean_args = serde_json::Map::new();
    clean_args.insert(
        "query".to_string(),
        serde_json::Value::String(query.clone()),
    );
    if let Some(ref k) = kind {
        clean_args.insert("kind".to_string(), serde_json::Value::String(k.clone()));
    }
    clean_args.insert("search_content".to_string(), serde_json::Value::Bool(false));
    let sanitized_tool_call = ToolCall {
        name: "file_find".to_string(),
        args: serde_json::Value::Object(clean_args),
    };
    let sanitized_tool_result = ToolResult {
        name: "file_find".to_string(),
        args: sanitized_tool_call.args.clone(),
        risk: result.risk,
        ok: true,
        exec_ms: result.exec_ms,
        summary: sanitize_terminal_single_line(&result.summary),
        data: Some(serde_json::json!({
            "query": query,
            "count": total_count,
            "total_count": total_count,
            "shown_count": shown_count,
            "has_snippets": false,
            "single_openable_path": single_openable_path,
            "hits": sanitized_hits,
        })),
    };

    Some(RecentFileSearchContext {
        offer: None,
        invited: false,
        thread_id,
        query,
        kind,
        total_count,
        shown_count,
        entries,
        tool_call: sanitized_tool_call,
        tool_result: sanitized_tool_result,
        recorded_at: now,
        offered_at: orca::boottime::BootInstant::now(),
    })
}

pub(crate) fn record_t0_file_find_context_at(
    session: &mut SessionService,
    cache: &mut Option<RecentFileSearchContext>,
    transcript_raw: &str,
    tool_call: &ToolCall,
    result: &ToolResult,
    now: Instant,
) -> Option<usize> {
    if tool_call.name != "file_find" {
        return None;
    }
    *cache = None;
    let thread_id = Uuid::new_v4().to_string();
    let ctx = build_recent_file_search_context_at(thread_id.clone(), &tool_call.args, result, now)?;

    let numbered_names: Vec<String> = ctx
        .entries
        .iter()
        .enumerate()
        .map(|(idx, e)| format!("#{} {}", idx + 1, e.name))
        .collect();
    let kind_label = ctx
        .kind
        .as_deref()
        .map(|k| format!(" {k}"))
        .unwrap_or_default();
    let compact_summary = format!(
        "Found {}{} file matches for '{}' (showing {}): {}.",
        ctx.total_count,
        kind_label,
        ctx.query,
        ctx.shown_count,
        numbered_names.join(", ")
    );

    let active_turns = session.commit_llm_turn_with_taint_at(
        &thread_id,
        transcript_raw,
        &compact_summary,
        true,
        now,
    );

    *cache = Some(ctx);

    Some(active_turns)
}

/// Explicit and bare ordinals share the same identity checks. The separate
/// invitation flag permits a bare answer only after a delivered question.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FileOffer {
    card_nonce: Option<String>,
    identities: Vec<(u64, u64, i64, i64)>,
}

impl FileOffer {
    pub(crate) fn capture(
        entries: &[RecentFileSearchEntry],
        index: &FileIndex,
        card_nonce: Option<String>,
    ) -> Option<Self> {
        use std::os::unix::fs::MetadataExt;
        if entries.is_empty() {
            return None;
        }
        let mut identities = Vec::new();
        for entry in entries {
            let path = expand_tilde_path(&entry.display_path);
            if entry.is_dir || index.validate_open_path(&path).ok()? != path {
                return None;
            }
            let m = std::fs::symlink_metadata(path).ok()?;
            if !m.is_file() {
                return None;
            }
            identities.push((m.dev(), m.ino(), m.ctime(), m.ctime_nsec()));
        }
        Some(Self {
            card_nonce,
            identities,
        })
    }

    pub(crate) fn still_current(
        &self,
        recent: &RecentFileSearchContext,
        index: &FileIndex,
        embedder: Option<&Arc<dyn EmbeddingBackend>>,
        card_nonce: Option<String>,
    ) -> bool {
        self.card_nonce == card_nonce && self.matches_list(recent, index, embedder)
    }

    /// Reuse identity evidence for a locally reviewed excerpt. This check
    /// never authorizes opening a file or interacting with an expired card.
    pub(super) fn matches_files(
        &self,
        recent: &RecentFileSearchContext,
        index: &FileIndex,
    ) -> bool {
        Self::capture(&recent.entries, index, self.card_nonce.clone()).as_ref() == Some(self)
    }

    pub(super) fn matches_list(
        &self,
        recent: &RecentFileSearchContext,
        index: &FileIndex,
        embedder: Option<&Arc<dyn EmbeddingBackend>>,
    ) -> bool {
        use orca::files::{FileKind, FileSearchQuery};
        let kind = match recent.kind.as_deref() {
            None => None,
            Some(raw) => match FileKind::parse_str(raw) {
                Some(kind) => Some(kind),
                None => return false,
            },
        };
        let query = FileSearchQuery {
            query: recent.query.clone(),
            kind,
            limit: 20,
            ..Default::default()
        };
        let Ok(hits) = index.search_hybrid(&query, embedder) else {
            return false;
        };
        hits.len() == recent.total_count
            && hits.iter().zip(&recent.entries).all(|(hit, entry)| {
                !hit.is_dir && hit.path == expand_tilde_path(&entry.display_path)
            })
            && self.matches_files(recent, index)
    }
}

/// Resolve only against the same short-lived list the user has just seen or
/// heard. Never give a model an opportunity to guess an expired or missing path.
pub(crate) fn take_file_pick_at(
    session: &SessionService,
    cache: &mut Option<RecentFileSearchContext>,
    transcript: &str,
    now: Instant,
) -> Option<RouterDecision> {
    let recent = cache.as_ref()?;
    if !orca::router_t0::is_direct_file_pick(transcript) {
        return None;
    }
    let current = session
        .active_thread_at(now)
        .is_some_and(|thread| thread.thread_id == recent.thread_id);
    let age = recent.age(now);
    if !current
        || !age.is_some_and(|elapsed| elapsed.as_millis() <= A2UI_FILE_RESULTS_TTL_MS as u128)
    {
        *cache = None;
        return Some(RouterDecision::DirectReply {
            rule_id: "file_pick_expired".into(),
            reply: "That file list has expired. What should I search for again?".into(),
        });
    }
    let path = recent
        .tool_result
        .data
        .as_ref()
        .and_then(|data| orca::tool_policy::resolve_ordinal_pinned_path(transcript, data));
    let Some(path) = path else {
        return Some(RouterDecision::DirectReply {
            rule_id: "file_pick_unavailable".into(),
            reply: "I can’t open that selection. Which file from the list do you want?".into(),
        });
    };
    *cache = None;
    Some(RouterDecision::Action {
        rule_id: "file_pick".into(),
        tool_call: ToolCall {
            name: "file_open".into(),
            args: serde_json::json!({"path": path}),
        },
        reply_override: None,
    })
}

pub(crate) fn transcript_looks_like_file_results_followup(transcript: &str) -> bool {
    if has_explicit_reset_phrase(transcript) {
        return false;
    }
    let stripped = strip_wake_prefix(transcript);
    let lowered: String = stripped
        .chars()
        .map(|c| match c {
            '\u{2018}' | '\u{2019}' => '\'',
            c if c.is_ascii_alphanumeric() || matches!(c, '#' | '\'') => c.to_ascii_lowercase(),
            _ => ' ',
        })
        .collect();
    let norm = lowered.split_whitespace().collect::<Vec<_>>().join(" ");
    if norm.is_empty() {
        return false;
    }

    const FILE_FOLLOWUP_PHRASES: &[&str] = &[
        "the first",
        "first one",
        "the 1st",
        "1st one",
        "the second",
        "second one",
        "the 2nd",
        "2nd one",
        "the third",
        "third one",
        "the 3rd",
        "3rd one",
        "the fourth",
        "fourth one",
        "the 4th",
        "4th one",
        "the fifth",
        "fifth one",
        "the 5th",
        "5th one",
        "the last",
        "last one",
        "final one",
        "number 1",
        "number 2",
        "number 3",
        "number 4",
        "number 5",
        "number one",
        "number two",
        "number three",
        "number four",
        "number five",
        "item 1",
        "item 2",
        "item 3",
        "item 4",
        "item 5",
        "option 1",
        "option 2",
        "option 3",
        "option 4",
        "option 5",
        "open it",
        "play it",
        "watch it",
        "launch it",
        "preview it",
        "read it",
        "reveal it",
        "show it",
        "open that",
        "play that",
        "watch that",
        "preview that",
        "reveal that",
        "show that",
        "open this",
        "play this",
        "that one",
        "this one",
        "which one",
        "those files",
        "the files",
        "the movie",
        "the video",
        "the document",
        "the pdf",
    ];
    let padded = format!(" {norm} ");
    if FILE_FOLLOWUP_PHRASES
        .iter()
        .any(|p| padded.contains(&format!(" {p} ")))
    {
        return true;
    }

    // Also recognize `#1`..`#5` (and `#6`+ so policy cleanly enforces the 5-item cap!) or standalone
    // ordinal words paired with a file verb (`play first`, `open #2`, `preview 3rd`).
    let tokens: Vec<&str> = norm.split_whitespace().collect();
    let has_hash_num = tokens
        .iter()
        .any(|t| t.starts_with('#') && t.len() >= 2 && t[1..].bytes().all(|b| b.is_ascii_digit()));
    if has_hash_num {
        return true;
    }
    let has_file_verb = tokens.iter().any(|t| {
        matches!(
            *t,
            "open" | "play" | "watch" | "launch" | "preview" | "read" | "reveal" | "show" | "pick"
        )
    });
    let has_ordinal_tok = tokens.iter().any(|t| {
        matches!(
            *t,
            "first"
                | "1st"
                | "second"
                | "2nd"
                | "third"
                | "3rd"
                | "fourth"
                | "4th"
                | "fifth"
                | "5th"
                | "sixth"
                | "6th"
                | "last"
                | "one"
        )
    });
    has_file_verb && has_ordinal_tok
}

pub(crate) fn format_recent_file_search_prompt_hint(ctx: &RecentFileSearchContext) -> String {
    let clean_query = sanitize_terminal_single_line(&ctx.query);
    let kind_part = ctx
        .kind
        .as_deref()
        .map(sanitize_terminal_single_line)
        .filter(|k| !k.is_empty())
        .map(|k| format!(" (kind={k})"))
        .unwrap_or_default();
    let mut lines = vec![format!(
        "<recent_file_search query=\"{}\" total=\"{}\" shown=\"{}\">",
        clean_query.replace('"', "'"),
        ctx.total_count,
        ctx.shown_count,
    )];
    lines.push(format!(
        "Previous local file search for \"{clean_query}\"{kind_part} displayed {} of {} matches (call file_open directly with the matching display_path for ordinal or single-match follow-ups):",
        ctx.shown_count, ctx.total_count
    ));
    for (idx, item) in ctx
        .entries
        .iter()
        .take(MAX_VISIBLE_FILE_RESULTS_CARD_ITEMS)
        .enumerate()
    {
        let dir_tag = if item.is_dir { " [folder]" } else { "" };
        lines.push(format!(
            "#{} {} ({}){}",
            idx + 1,
            wrap_untrusted_file_metadata(&item.name, 160),
            wrap_untrusted_file_metadata(&item.display_path, 320),
            dir_tag,
        ));
    }
    lines.push("</recent_file_search>".to_string());
    lines.join("\n")
}

/// Applies matching recent Tier-0 `file_find` context to an escalated follow-up LLM turn:
/// merges a compact sanitized `<recent_file_search>` block into `prior_context_hint` and seeds
/// `turn_policy.observe_tool_result` so `LlmTurnPolicy` enforces metadata taint & deterministic
/// ordinal pinning against the exact `<= 5` visible results.
pub(crate) fn apply_recent_file_search_context_for_llm_turn(
    recent: Option<&RecentFileSearchContext>,
    input: RecentFileFollowupInput<'_>,
    prior_context_hint: &mut Option<String>,
    turn_policy: &LlmTurnPolicy,
) -> bool {
    let RecentFileFollowupInput {
        prepared_thread_id,
        prepared_mode,
        transcript_raw,
        thread_idle_secs,
        now,
    } = input;
    if prepared_mode != DiscourseMode::ContinueThread {
        return false;
    }
    let Some(ctx) = recent else {
        return false;
    };
    if ctx.thread_id != prepared_thread_id {
        return false;
    }
    if ctx
        .age(now)
        .is_none_or(|age| age.as_secs() > thread_idle_secs)
    {
        return false;
    }
    if !transcript_looks_like_file_results_followup(transcript_raw) {
        return false;
    }

    let hint = format_recent_file_search_prompt_hint(ctx);
    match prior_context_hint {
        Some(existing) if !existing.trim().is_empty() => {
            existing.push('\n');
            existing.push_str(&hint);
        }
        slot => {
            *slot = Some(hint);
        }
    }
    turn_policy.observe_tool_result(&ctx.tool_call, &ctx.tool_result);
    true
}

/// Gates Tier-0 local file routes on `[files].enabled` and an initialized `FileIndex` so disabled
/// setups return a clean notice instead of executing `file_find` and recording an internal error.
pub(crate) fn gate_t0_file_decision(
    decision: RouterDecision,
    files_enabled: bool,
    file_index_ready: bool,
) -> RouterDecision {
    match decision {
        RouterDecision::Action { ref tool_call, .. }
            if is_file_tool_name(&tool_call.name) && (!files_enabled || !file_index_ready) =>
        {
            let reply = if !files_enabled {
                "Local file search is disabled in config.".to_string()
            } else {
                "Local file index is unavailable right now.".to_string()
            };
            RouterDecision::DirectReply {
                rule_id: "file_index_disabled".to_string(),
                reply,
            }
        }
        other => other,
    }
}
