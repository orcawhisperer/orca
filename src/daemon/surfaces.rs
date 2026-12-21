//! A2UI surface card builders, announcement queue, routines, and row formatting helpers.

use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use chrono::Utc;
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;
use tracing::warn;

use orca::a2ui::{
    audio_quick_control_payload, build_audio_devices_surface, build_code_snippet_surface,
    build_grounded_answer_surface, build_memory_list_surface, build_monitor_control_surface,
    build_system_inspect_surface, build_timers_surface, build_usage_metrics_surface,
    build_weather_status_surface, memory_list_payload, timer_list_payload, A2UiSurface, A2UiTone,
    ApprovalIsolation, AudioSinkSurfaceRow, ListRowInput, MemorySurfaceRow, MetricTileInput,
    MonitorSurfaceRow, ProgressBarInput, SurfacePayload, SurfaceRegistry, TimerSurfaceRow,
    UsageSurfaceInput,
};
use orca::actions::{redact_tool_result_for_ledger, ActionExecutor};
use orca::harness::sandbox::scrub_child_env_for_harness;
use orca::harness::SandboxConfig;
use orca::jobs::validate_workdir_with_home;
use orca::ledger::{Ledger, MemoryItem};
use orca::memory::{
    validate_routine, ActiveTimer, RoutineError, RoutineStore, TimerManager, VoiceRoutine,
};
use orca::metrics::{
    build_usage_report_with_privacy, format_usage_cli_table, window_label_for_days,
    window_since_utc, UiUsageSummary, UsagePricing, UsageReport,
};
use orca::os_tools::is_safe_pipewire_name;
use orca::proc::{std_command, tokio_command};
use orca::tool_policy::{
    classify_tool_call_taint, is_privacy_sensitive_tool_result, is_routine_tool_allowed,
    validate_tool_call,
};
use orca::types::{JobMode, JobStatus, ToolCall, ToolOrigin, ToolResult};
use orca::ui_state::UiStatePublisher;

/// Maximum age of a queued background job completion announcement before TTS is suppressed
/// (older announcements still appear in the floating pill without interrupting via speech).
pub(crate) const STALE_ANNOUNCEMENT_WINDOW: Duration = Duration::from_secs(120);

/// Pending background job completion/failure waiting for a quiet slot between voice turns.
#[derive(Debug, Clone)]
pub(crate) struct PendingJobAnnouncement {
    pub(crate) job_id: String,
    pub(crate) title: String,
    pub(crate) status: JobStatus,
    pub(crate) enqueued_at: Instant,
}

/// Coalesced spoken & visual announcement emitted when the voice pipeline is idle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CoalescedAnnouncement {
    pub(crate) job_id: String,
    pub(crate) title: String,
    pub(crate) status: JobStatus,
    pub(crate) message: String,
    pub(crate) speak: bool,
}

pub(crate) struct AnnouncementQueue {
    pub(crate) pending: Mutex<Vec<PendingJobAnnouncement>>,
    pub(crate) notify: Notify,
}

impl AnnouncementQueue {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            pending: Mutex::new(Vec::new()),
            notify: Notify::new(),
        })
    }

    pub(crate) fn push(&self, item: PendingJobAnnouncement) {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(item);
        self.notify.notify_one();
    }

    pub(crate) fn has_pending(&self) -> bool {
        !self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
    }

    pub(crate) fn drain(&self) -> Vec<PendingJobAnnouncement> {
        let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    }
}

pub(crate) fn short_spoken_job_title(title: &str) -> String {
    let cleaned: String = title
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let mut out: String = cleaned.chars().take(64).collect();
    if cleaned.chars().count() > 64 {
        while out.ends_with(' ') {
            out.pop();
        }
    }
    if out.is_empty() {
        "background task".to_string()
    } else {
        out
    }
}

/// Coalesces one or more pending job completions into a single calm announcement.
/// Suppresses spoken TTS (`speak = false`) when all queued announcements have aged past
/// `stale_after` so delayed completions don't startle the user out of nowhere.
pub(crate) fn format_coalesced_announcement(
    items: &[PendingJobAnnouncement],
    now: Instant,
    stale_after: Duration,
) -> Option<CoalescedAnnouncement> {
    let last = items.last()?;
    let speak = items
        .iter()
        .any(|item| now.saturating_duration_since(item.enqueued_at) <= stale_after);

    if items.len() == 1 {
        let title = short_spoken_job_title(&last.title);
        let message = match last.status {
            JobStatus::Failed => format!(
                "Your task {title} ran into an issue — ask me for details or open it in a terminal."
            ),
            _ => format!("Your task {title} is done — results are ready."),
        };
        return Some(CoalescedAnnouncement {
            job_id: last.job_id.clone(),
            title,
            status: last.status,
            message,
            speak,
        });
    }

    let total = items.len();
    let failed_count = items
        .iter()
        .filter(|i| i.status == JobStatus::Failed)
        .count();
    let (status, message) = if failed_count == 0 {
        (
            JobStatus::Completed,
            format!("{total} background tasks finished — results are ready."),
        )
    } else if failed_count == total {
        (
            JobStatus::Failed,
            format!("{total} background tasks ran into issues — ask me for details."),
        )
    } else if failed_count == 1 {
        (
            JobStatus::Failed,
            format!("{total} background tasks finished — one ran into an issue."),
        )
    } else {
        (
            JobStatus::Failed,
            format!("{total} background tasks finished — {failed_count} ran into issues."),
        )
    };

    Some(CoalescedAnnouncement {
        job_id: last.job_id.clone(),
        title: format!("{total} tasks finished"),
        status,
        message,
        speak,
    })
}

/// Inspects whether `dir` is inside a git repository WITH a valid `HEAD` commit (so
/// `create_worktree` can actually isolate edits) vs. an unborn git repo (no `HEAD`) or non-git
/// directory. Runs synchronously inside `spawn_blocking` with hooks/fsmonitor disabled.
pub(crate) async fn inspect_approval_isolation(
    dir: PathBuf,
    isolate_git_worktree: bool,
) -> ApprovalIsolation {
    if !isolate_git_worktree {
        return ApprovalIsolation::DirectWorkspace;
    }
    tokio::task::spawn_blocking(move || {
        let in_wt = std_command("git")
            .args([
                "-c",
                "core.fsmonitor=false",
                "-c",
                "core.hooksPath=/dev/null",
                "-C",
            ])
            .arg(&dir)
            .args(["rev-parse", "--is-inside-work-tree"])
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .output();
        let Ok(out) = in_wt else {
            return ApprovalIsolation::DirectWorkspace;
        };
        if !out.status.success() || String::from_utf8_lossy(&out.stdout).trim() != "true" {
            return ApprovalIsolation::DirectWorkspace;
        }
        let has_head = std_command("git")
            .args([
                "-c",
                "core.fsmonitor=false",
                "-c",
                "core.hooksPath=/dev/null",
                "-C",
            ])
            .arg(&dir)
            .args(["rev-parse", "--verify", "HEAD"])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if has_head {
            ApprovalIsolation::GitWorktree
        } else {
            ApprovalIsolation::DirectUnbornRepo
        }
    })
    .await
    .unwrap_or(ApprovalIsolation::DirectWorkspace)
}

pub(crate) fn shorten_home_for_display(
    path: &std::path::Path,
    home_path: &std::path::Path,
) -> String {
    if let Ok(rel) = path.strip_prefix(home_path) {
        if rel.as_os_str().is_empty() {
            return "~".to_string();
        }
        return format!("~/{}", rel.display());
    }
    if let Ok(canon_home) = std::fs::canonicalize(home_path) {
        if let Ok(rel) = path.strip_prefix(&canon_home) {
            if rel.as_os_str().is_empty() {
                return "~".to_string();
            }
            return format!("~/{}", rel.display());
        }
    }
    path.display().to_string()
}

pub(crate) fn sync_surfaces_to_ui(surfaces: &SurfaceRegistry, ui: &UiStatePublisher) {
    let (overlay, drawer, glance) = surfaces.snapshot_with_glance();
    ui.set_surfaces_with_glance(overlay, drawer, glance);
}

pub(crate) fn schedule_glance_expiry(
    timer_slot: &Arc<Mutex<Option<CancellationToken>>>,
    surfaces: Arc<SurfaceRegistry>,
    ui: Arc<UiStatePublisher>,
    expires_at_ms: i64,
) {
    schedule_overlay_expiry(timer_slot, surfaces, ui, expires_at_ms);
}

pub(crate) fn cancel_glance_expiry(timer_slot: &Arc<Mutex<Option<CancellationToken>>>) {
    cancel_overlay_expiry(timer_slot);
}

pub(crate) fn host_home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"))
}

pub(crate) fn display_path_with_tilde(path: &Path) -> String {
    let home = host_home_dir();
    if let Ok(rel) = path.strip_prefix(&home) {
        if rel.as_os_str().is_empty() {
            return "~".to_string();
        }
        return format!("~/{}", rel.display());
    }
    path.display().to_string()
}

pub(crate) fn path_has_symlink_component(path: &Path) -> bool {
    let mut prefix = PathBuf::new();
    for comp in path.components() {
        prefix.push(comp.as_os_str());
        match std::fs::symlink_metadata(&prefix) {
            Ok(meta) if meta.file_type().is_symlink() => return true,
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => break,
            Err(_) => break,
        }
    }
    false
}

pub(crate) fn load_routines_from_disk(
    path: &Path,
    cache: &Mutex<(Option<SystemTime>, RoutineStore)>,
) -> RoutineStore {
    if path_has_symlink_component(path) {
        warn!(path = %path.display(), "Refusing routines.toml symlink; clearing cached routines");
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        *guard = (None, RoutineStore::empty());
        return RoutineStore::empty();
    }

    let mtime = match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                warn!(path = %path.display(), "Refusing routines.toml symlink; clearing cached routines");
                let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
                *guard = (None, RoutineStore::empty());
                return RoutineStore::empty();
            }
            meta.modified().ok()
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            *guard = (None, RoutineStore::empty());
            return RoutineStore::empty();
        }
        Err(err) => {
            warn!(path = %path.display(), error = %err, "Unable to stat routines.toml; keeping cached routines");
            return cache.lock().unwrap_or_else(|e| e.into_inner()).1.clone();
        }
    };

    {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if guard.0.is_some() && guard.0 == mtime {
            return guard.1.clone();
        }
    }

    match RoutineStore::load(path) {
        Ok(store) => {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            *guard = (mtime, store.clone());
            store
        }
        Err(RoutineError::SymlinkRejected(sym)) => {
            warn!(path = %sym.display(), "Refusing routines.toml symlink on reload; clearing cached routines");
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            *guard = (None, RoutineStore::empty());
            RoutineStore::empty()
        }
        Err(err) => {
            warn!(path = %path.display(), error = %err, "Failed to reload routines.toml; keeping last validated routines");
            cache.lock().unwrap_or_else(|e| e.into_inner()).1.clone()
        }
    }
}

pub(crate) async fn execute_validated_routine(
    routine: &VoiceRoutine,
    actions: &ActionExecutor,
) -> Result<(String, Vec<ToolResult>), String> {
    execute_routine_cancellable(routine, actions, &CancellationToken::new()).await
}

pub(crate) async fn execute_routine_cancellable(
    routine: &VoiceRoutine,
    actions: &ActionExecutor,
    cancel: &CancellationToken,
) -> Result<(String, Vec<ToolResult>), String> {
    validate_routine(routine).map_err(|e| e.to_string())?;

    // Atomically pre-validate ALL step tools & arguments before executing any step so a malformed
    // later step can never leave earlier steps partially applied.
    let mut validated_calls = Vec::with_capacity(routine.steps.len());
    for (idx, step) in routine.steps.iter().enumerate() {
        let tool = step.tool.trim();
        if !is_routine_tool_allowed(tool) {
            return Err(format!(
                "Policy denied: routine step {} tool '{}' is not in ROUTINE_ALLOWED_TOOLS.",
                idx + 1,
                tool
            ));
        }
        let call = ToolCall {
            name: tool.to_string(),
            args: step.args.clone(),
        };
        if let Err(err) = validate_tool_call(&call) {
            return Err(format!(
                "Invalid routine '{}' step {} ({}): {}",
                routine.name,
                idx + 1,
                tool,
                err
            ));
        }
        validated_calls.push(call);
    }

    let mut results = Vec::with_capacity(validated_calls.len());
    for call in &validated_calls {
        if cancel.is_cancelled() {
            return Ok(("Cancelled.".into(), results));
        }
        let res = actions
            .execute_with_policy_cancellable(call, ToolOrigin::T0Exact, None, cancel)
            .await;
        results.push(res);
    }

    if let Some(failed) = results.iter().find(|r| !r.ok) {
        let clean = failed.summary.trim().trim_end_matches('.');
        Ok((
            format!("Ran {}, but {} failed: {clean}.", routine.name, failed.name),
            results,
        ))
    } else if let Some(reply) = routine
        .reply
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Ok((reply.to_string(), results))
    } else {
        Ok((format!("Done running {}.", routine.name), results))
    }
}

pub(crate) fn tool_result_is_tainting(result: &ToolResult) -> bool {
    !classify_tool_call_taint(&result.name, &result.args, result.data.as_ref(), true).is_empty()
}

pub(crate) fn propagate_routine_privacy_and_taint(
    routine_name: &str,
    reply: String,
    mut step_results: Vec<ToolResult>,
    privacy_mode: bool,
) -> (String, Vec<ToolResult>) {
    let all_ok = step_results.iter().all(|r| r.ok);
    let has_sensitive = step_results.iter().any(is_privacy_sensitive_tool_result);
    let has_tainting = step_results.iter().any(tool_result_is_tainting);
    let redacted = privacy_mode && has_sensitive;

    if has_tainting || redacted {
        for r in &mut step_results {
            let step_tainting = tool_result_is_tainting(r);
            let step_sensitive = is_privacy_sensitive_tool_result(r);
            if redacted && step_sensitive {
                *r = redact_tool_result_for_ledger(r);
            }
            if step_tainting || (redacted && step_sensitive) {
                let mut data = r
                    .data
                    .take()
                    .filter(serde_json::Value::is_object)
                    .unwrap_or_else(|| serde_json::json!({}));
                if let Some(obj) = data.as_object_mut() {
                    if step_tainting {
                        obj.insert("taint_untrusted".to_string(), serde_json::json!(true));
                    }
                    if redacted && step_sensitive {
                        obj.insert("redacted".to_string(), serde_json::json!(true));
                    }
                }
                r.data = Some(data);
            }
        }
    }

    let safe_reply = if redacted {
        if all_ok {
            format!(
                "Ran routine '{routine_name}' (sensitive step details redacted in privacy mode)."
            )
        } else {
            format!(
                "Ran routine '{routine_name}', but a step failed (details redacted in privacy mode)."
            )
        }
    } else {
        reply
    };
    (safe_reply, step_results)
}

pub(crate) fn refresh_usage_summary_for(
    ledger: &Ledger,
    timers: &TimerManager,
    ui: &UiStatePublisher,
    pricing: &UsagePricing,
    privacy_mode: bool,
) {
    let since = window_since_utc(Some(1), Utc::now());
    let Ok(raw) = ledger.query_usage_snapshot_with_privacy(since.as_deref(), privacy_mode) else {
        return;
    };
    let label = window_label_for_days(Some(1));
    let report = build_usage_report_with_privacy(&raw, &label, Some(1), pricing, privacy_mode);
    let summary = UiUsageSummary::from_today_report(&report, timers.active_count());
    ui.set_usage_summary(summary);
}

pub(crate) fn usage_report_to_surface_input(report: &UsageReport) -> UsageSurfaceInput {
    let fmt_stage = |label: &str, p50: Option<i64>, p95: Option<i64>| -> Option<ListRowInput> {
        let p50_ms = p50?;
        let val = match p95 {
            Some(p95_ms) => format!("p50 {p50_ms}ms · p95 {p95_ms}ms"),
            None => format!("p50 {p50_ms}ms"),
        };
        Some(ListRowInput {
            label: label.to_string(),
            sublabel: None,
            value: Some(val),
            badge: None,
            tone: Some(A2UiTone::Default),
        })
    };

    let mut stage_latencies = Vec::new();
    for row in [
        fmt_stage("ASR", report.stage_asr.p50_ms, report.stage_asr.p95_ms),
        fmt_stage(
            "Route",
            report.stage_route.p50_ms,
            report.stage_route.p95_ms,
        ),
        fmt_stage("Exec", report.stage_exec.p50_ms, report.stage_exec.p95_ms),
        fmt_stage("TTFA", report.stage_ttfa.p50_ms, report.stage_ttfa.p95_ms),
        fmt_stage(
            "Total",
            report.stage_total.p50_ms,
            report.stage_total.p95_ms,
        ),
    ]
    .into_iter()
    .flatten()
    {
        stage_latencies.push(row);
    }

    let reflex_tip = report.reflex_candidates.first().map(|c| {
        format!(
            "Tip: '{}' hit cloud {}x (avg {}ms) — add a local $0 routine in routines.toml.",
            c.phrase, c.count, c.avg_latency_ms
        )
    });

    UsageSurfaceInput {
        window_label: report.window_label.clone(),
        window_days: report.window_days,
        total_turns: report.total_turns,
        local_turns: report.local_turns,
        cloud_turns: report.cloud_turns.saturating_add(report.decision_turns),
        local_pct: report.local_pct,
        total_tokens: report
            .prompt_tokens
            .saturating_add(report.completion_tokens),
        est_cost_usd: report.est_cost_usd,
        p50_ttfa_ms: report.stage_ttfa.p50_ms,
        stage_latencies,
        top_tools: report.top_tools.iter().take(4).cloned().collect(),
        reflex_tip,
        copy_summary: Some(format_usage_cli_table(report)),
        now_ms: Some(Utc::now().timestamp_millis()),
    }
}

pub(crate) fn format_timer_mmss(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}

pub(crate) fn active_timers_to_surface_rows(timers: &[ActiveTimer]) -> Vec<TimerSurfaceRow> {
    timers
        .iter()
        .map(|t| {
            let elapsed = t.duration_secs.saturating_sub(t.remaining_secs);
            let progress_pct = if t.duration_secs == 0 {
                100
            } else {
                ((elapsed as f64 / t.duration_secs as f64) * 100.0)
                    .round()
                    .clamp(0.0, 100.0) as u8
            };
            TimerSurfaceRow {
                id: t.id.clone(),
                label: t.label.clone(),
                remaining_text: format!("{} left", format_timer_mmss(t.remaining_secs)),
                progress_pct,
                total_text: Some(format!("Total {}", format_timer_mmss(t.duration_secs))),
            }
        })
        .collect()
}

pub(crate) fn memories_to_surface_rows(items: &[MemoryItem]) -> Vec<MemorySurfaceRow> {
    items
        .iter()
        .map(|m| MemorySurfaceRow {
            id: m.id.clone(),
            category: if m.pinned {
                format!("{} ★", m.category)
            } else {
                m.category.clone()
            },
            content: m.content.clone(),
            created_label: m.updated_ts_utc.get(..10).map(str::to_string),
        })
        .collect()
}

pub(crate) fn parse_monitor_surface_rows(data: &serde_json::Value) -> Vec<MonitorSurfaceRow> {
    let Some(arr) = data.get("monitors").and_then(serde_json::Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .take(6)
        .filter_map(|m| {
            let name = m
                .get("name")
                .and_then(serde_json::Value::as_str)?
                .to_string();
            let w = m
                .get("width")
                .and_then(serde_json::Value::as_i64)
                .unwrap_or(0);
            let h = m
                .get("height")
                .and_then(serde_json::Value::as_i64)
                .unwrap_or(0);
            let x = m.get("x").and_then(serde_json::Value::as_i64).unwrap_or(0);
            let y = m.get("y").and_then(serde_json::Value::as_i64).unwrap_or(0);
            let scale = m.get("scale").and_then(serde_json::Value::as_f64).map(|s| {
                format!("{s:.2}x")
                    .trim_end_matches('0')
                    .trim_end_matches('.')
                    .to_string()
            });
            let focused = m
                .get("focused")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            let disabled = m
                .get("disabled")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            let mirrored = m
                .get("mirror_of")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .is_some_and(|s| !s.is_empty() && s != "none");
            Some(MonitorSurfaceRow {
                name,
                description: if disabled {
                    Some("Disabled".to_string())
                } else {
                    None
                },
                resolution: if w > 0 && h > 0 {
                    format!("{w}x{h}")
                } else {
                    "Unknown".to_string()
                },
                scale,
                position: Some(format!("{x},{y}")),
                focused,
                mirrored,
            })
        })
        .collect()
}

pub(crate) fn is_valid_audio_sink_target(node_id: &str, sink_name: &str) -> bool {
    let nid = node_id.trim();
    let sname = sink_name.trim();
    !nid.is_empty()
        && nid.len() <= 24
        && nid.bytes().all(|b| b.is_ascii_digit())
        && is_safe_pipewire_name(sname)
        && !sname.to_ascii_lowercase().contains("rawspeakers")
}

pub(crate) fn parse_audio_sink_surface_rows(data: &serde_json::Value) -> Vec<AudioSinkSurfaceRow> {
    let Some(arr) = data.get("outputs").and_then(serde_json::Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|s| {
            let node_id = s
                .get("node_id")
                .and_then(serde_json::Value::as_str)?
                .trim()
                .to_string();
            let sink_name = s
                .get("name")
                .and_then(serde_json::Value::as_str)?
                .trim()
                .to_string();
            if !is_valid_audio_sink_target(&node_id, &sink_name) {
                return None;
            }
            let label = s
                .get("description")
                .and_then(serde_json::Value::as_str)
                .filter(|d| !d.trim().is_empty())
                .unwrap_or(&sink_name)
                .to_string();
            let active = s
                .get("is_default")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            Some(AudioSinkSurfaceRow {
                node_id,
                sink_name,
                label,
                active,
                volume_pct: None,
                muted: false,
            })
        })
        .take(6)
        .collect()
}

/// Strips Orca's `<untrusted_* ...>...</untrusted_*>` wrapper tags and unescapes `&lt;`/`&gt;`
/// strictly for plain-text A2UI surface rendering (QML enforces `Text.PlainText` everywhere).
pub(crate) fn strip_untrusted_xml_tags(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find('<') {
        out.push_str(&rest[..start]);
        let after = &rest[start..];
        let is_untrusted_tag =
            after.starts_with("<untrusted_") || after.starts_with("</untrusted_");
        if is_untrusted_tag {
            if let Some(end) = after.find('>') {
                rest = &after[end + 1..];
                continue;
            }
        }
        out.push('<');
        rest = &after[1..];
    }
    out.push_str(rest);
    out.replace("&lt;", "<")
        .replace("&gt;", ">")
        .trim()
        .to_string()
}

/// Validates a workdir from [`SurfacePayload::OpenWorkdirCard`] strictly against
/// `jobs.allowed_workdirs` (canonicalized, symlink-checked, hard-denying `~/.ssh`, `/etc`, etc.).
pub(crate) fn validate_open_workdir_path(
    raw: &str,
    allowed_workdirs: &[PathBuf],
    home: &Path,
) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err("invalid workdir path".to_string());
    }
    validate_workdir_with_home(
        Some(Path::new(trimmed)),
        None,
        allowed_workdirs,
        JobMode::Execute,
        home,
    )
    .map_err(|e| e.to_string())
}

/// Executes `omarchy audio output set default <node_id> <sink_name>` via argv-only spawning
/// after validating both identifiers strictly (zero `sh -c`, no `rawspeakers`, scrubbed env).
pub(crate) async fn set_audio_output_sink_direct(
    node_id: &str,
    sink_name: &str,
    sandbox_cfg: &SandboxConfig,
) -> Result<(), String> {
    let nid = node_id.trim();
    let sname = sink_name.trim();
    if nid.is_empty() || nid.len() > 24 || !nid.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("invalid PipeWire node_id '{node_id}'"));
    }
    if !is_safe_pipewire_name(sname) {
        return Err(format!("invalid PipeWire sink_name '{sink_name}'"));
    }
    if sname.to_ascii_lowercase().contains("rawspeakers") {
        return Err(
            "refusing direct switch to RawSpeakers sink (speaker-protection DSP required)"
                .to_string(),
        );
    }

    let mut cmd = tokio_command("omarchy");
    scrub_child_env_for_harness(&mut cmd, None, sandbox_cfg);
    cmd.args(["audio", "output", "set", "default", nid, sname])
        .kill_on_drop(true)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let out = tokio::time::timeout(Duration::from_secs(5), cmd.output())
        .await
        .map_err(|_| "omarchy audio output set timed out".to_string())?
        .map_err(|e| format!("failed to run omarchy audio output set: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            format!("omarchy audio output set failed ({})", out.status)
        } else {
            stderr
        });
    }
    Ok(())
}

pub(crate) fn validated_work_rel_path(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim().trim_matches('/');
    if trimmed.is_empty()
        || trimmed.contains('\0')
        || trimmed.contains('\\')
        || trimmed
            .chars()
            .any(|c| c.is_control() || matches!(c, '<' | '>'))
    {
        return None;
    }
    let rel = Path::new(trimmed);
    let mut out = PathBuf::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) if !seg.is_empty() => out.push(seg),
            _ => return None,
        }
    }
    if out.as_os_str().is_empty() {
        None
    } else {
        Some(out)
    }
}

/// Pure A2UI v1.1 auto-card builder for everyday Orca tool results.
/// Strictly honors `privacy_mode`: never returns private `system_inspect`, `web_search`,
/// `screen_inspect`, `browser_read_page`, `write_clipboard`, or `memory_*` cards when
/// `privacy_mode == true`.
pub(crate) fn build_a2ui_card_for_tool_result(
    tool_result: &ToolResult,
    spoken_reply: &str,
    privacy_mode: bool,
    home_dir: &Path,
) -> Option<(A2UiSurface, SurfacePayload, String)> {
    if !tool_result.ok {
        return None;
    }
    let data = tool_result.data.as_ref();

    match tool_result.name.as_str() {
        "get_usage_metrics" => {
            let report: UsageReport = serde_json::from_value(data?.clone()).ok()?;
            let input = usage_report_to_surface_input(&report);
            let surface = build_usage_metrics_surface(&input).ok()?;
            Some((
                surface,
                SurfacePayload::UsageMetrics,
                "category:usage_metrics".to_string(),
            ))
        }
        "system_inspect" => {
            if privacy_mode {
                return None;
            }
            let d = data?;
            let probe = d
                .get("probe")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("inspect");
            let mut rows = Vec::new();
            let mut bars = Vec::new();
            let mut copy_text: Option<String> = None;
            let mut workdir_for_payload: Option<String> = None;
            let title: String;

            match probe {
                "top_processes" => {
                    title = "Top Processes".to_string();
                    if let Some(procs) = d.get("processes").and_then(serde_json::Value::as_array) {
                        for (idx, p) in procs.iter().take(6).enumerate() {
                            let cmd = p
                                .get("command")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or("proc");
                            let pid = p
                                .get("pid")
                                .and_then(serde_json::Value::as_u64)
                                .unwrap_or(0);
                            let cpu = p
                                .get("cpu_pct")
                                .and_then(serde_json::Value::as_f64)
                                .unwrap_or(0.0);
                            let mem = p
                                .get("mem_pct")
                                .and_then(serde_json::Value::as_f64)
                                .unwrap_or(0.0);
                            if idx < 3 {
                                bars.push(ProgressBarInput {
                                    label: cmd.to_string(),
                                    value: cpu.round().clamp(0.0, 100.0) as u8,
                                    value_text: Some(format!("{cpu:.1}% CPU")),
                                    tone: Some(if cpu >= 75.0 {
                                        A2UiTone::Medium
                                    } else {
                                        A2UiTone::Accent
                                    }),
                                });
                            }
                            rows.push(ListRowInput {
                                label: cmd.to_string(),
                                sublabel: Some(format!("PID {pid}")),
                                value: Some(format!("{cpu:.1}% CPU · {mem:.1}% MEM")),
                                badge: None,
                                tone: Some(A2UiTone::Default),
                            });
                        }
                    }
                }
                "listening_ports" => {
                    title = "Listening Ports".to_string();
                    if let Some(ports) = d.get("ports").and_then(serde_json::Value::as_array) {
                        for p in ports.iter().take(10) {
                            let addr = p
                                .get("local_addr")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or("?");
                            let proto = p
                                .get("proto")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or("tcp");
                            let proc_name = p
                                .get("process")
                                .and_then(serde_json::Value::as_str)
                                .filter(|s| !s.is_empty())
                                .unwrap_or("unknown");
                            rows.push(ListRowInput {
                                label: addr.to_string(),
                                sublabel: Some(proc_name.to_string()),
                                value: None,
                                badge: Some(proto.to_ascii_uppercase()),
                                tone: Some(A2UiTone::Accent),
                            });
                        }
                    }
                }
                "git_status" | "git_log" => {
                    let project = d
                        .get("project")
                        .and_then(serde_json::Value::as_str)
                        .map(str::trim)
                        .unwrap_or("repo");
                    title = if probe == "git_status" {
                        format!("Git Status · {project}")
                    } else {
                        format!("Git Log · {project}")
                    };
                    let rel_workdir = d
                        .get("project_rel_path")
                        .and_then(serde_json::Value::as_str)
                        .and_then(validated_work_rel_path)
                        .or_else(|| {
                            if !project.contains('/') {
                                validated_work_rel_path(project)
                            } else {
                                None
                            }
                        });
                    if let Some(rel) = rel_workdir {
                        workdir_for_payload =
                            Some(home_dir.join("Work").join(rel).display().to_string());
                    }
                    let raw_out = d
                        .get("output")
                        .and_then(serde_json::Value::as_str)
                        .map(strip_untrusted_xml_tags)
                        .unwrap_or_default();
                    if !raw_out.is_empty() {
                        for line in raw_out.lines().take(10) {
                            let l = line.trim();
                            if !l.is_empty() {
                                rows.push(ListRowInput {
                                    label: l.to_string(),
                                    sublabel: None,
                                    value: None,
                                    badge: None,
                                    tone: Some(A2UiTone::Default),
                                });
                            }
                        }
                        copy_text = Some(raw_out);
                    }
                }
                "failed_services" => {
                    title = "Failed Services".to_string();
                    if let Some(svcs) = d.get("services").and_then(serde_json::Value::as_array) {
                        for s in svcs.iter().take(10) {
                            let unit = s
                                .get("unit")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or("unit");
                            let scope = s
                                .get("scope")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or("system");
                            rows.push(ListRowInput {
                                label: unit.to_string(),
                                sublabel: None,
                                value: None,
                                badge: Some(scope.to_string()),
                                tone: Some(A2UiTone::Error),
                            });
                        }
                    }
                }
                "recent_files" => {
                    title = "Recent Files".to_string();
                    if let Some(files) = d.get("files").and_then(serde_json::Value::as_array) {
                        for f in files.iter().take(10) {
                            let rel = f
                                .get("relative_path")
                                .and_then(serde_json::Value::as_str)
                                .map(strip_untrusted_xml_tags)
                                .unwrap_or_default();
                            let bytes = f
                                .get("size_bytes")
                                .and_then(serde_json::Value::as_u64)
                                .unwrap_or(0);
                            if !rel.is_empty() {
                                rows.push(ListRowInput {
                                    label: rel,
                                    sublabel: None,
                                    value: Some(if bytes >= 1024 * 1024 {
                                        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
                                    } else if bytes >= 1024 {
                                        format!("{:.1} KB", bytes as f64 / 1024.0)
                                    } else {
                                        format!("{bytes} B")
                                    }),
                                    badge: None,
                                    tone: Some(A2UiTone::Default),
                                });
                            }
                        }
                    }
                }
                _ => {
                    title = format!("System Inspection · {probe}");
                }
            }

            let workdir_display = workdir_for_payload
                .as_deref()
                .map(|p| display_path_with_tilde(Path::new(p)));
            let surface = build_system_inspect_surface(
                probe,
                &title,
                &rows,
                &bars,
                copy_text.as_deref(),
                workdir_display.as_deref(),
            )
            .ok()?;
            let payload = match workdir_for_payload {
                Some(workdir) => SurfacePayload::OpenWorkdirCard { workdir },
                None => SurfacePayload::InfoCard,
            };
            Some((surface, payload, format!("m5:system_inspect:{probe}")))
        }
        "monitor_control" => {
            let rows = parse_monitor_surface_rows(data?);
            if rows.is_empty() {
                return None;
            }
            let surface = build_monitor_control_surface(&rows).ok()?;
            Some((
                surface,
                SurfacePayload::MonitorQuickControl,
                "quick_control:monitors".to_string(),
            ))
        }
        "audio_device" => {
            let rows = parse_audio_sink_surface_rows(data?);
            if rows.is_empty() {
                return None;
            }
            let surface = build_audio_devices_surface(&rows).ok()?;
            let payload = audio_quick_control_payload(&rows);
            Some((surface, payload, "quick_control:audio".to_string()))
        }
        "omarchy_utility" => {
            let is_weather = tool_result
                .args
                .get("action")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|a| a.eq_ignore_ascii_case("weather"));
            if !is_weather {
                return None;
            }
            let weather_raw = data
                .and_then(|d| d.get("weather"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or(&tool_result.summary);
            let clean_weather = weather_raw.trim();
            let tiles = vec![MetricTileInput {
                label: "Current Weather".to_string(),
                value: clean_weather.to_string(),
                sublabel: Some("Local".to_string()),
                tone: Some(A2UiTone::Accent),
            }];
            let surface =
                build_weather_status_surface("Local Weather", "omarchy weather", &tiles, None)
                    .ok()?;
            Some((surface, SurfacePayload::InfoCard, "m5:weather".to_string()))
        }
        "get_desktop_status" => {
            let d = data?;
            let mut tiles = Vec::new();
            if let Some(cpu) = d.get("cpu").and_then(serde_json::Value::as_str) {
                tiles.push(MetricTileInput {
                    label: "CPU".to_string(),
                    value: cpu.to_string(),
                    sublabel: None,
                    tone: Some(A2UiTone::Default),
                });
            }
            if let Some(mem) = d.get("memory").and_then(serde_json::Value::as_str) {
                tiles.push(MetricTileInput {
                    label: "Memory".to_string(),
                    value: mem.to_string(),
                    sublabel: None,
                    tone: Some(A2UiTone::Default),
                });
            }
            if let Some(net) = d
                .get("network")
                .and_then(serde_json::Value::as_str)
                .filter(|s| *s != "unknown")
            {
                tiles.push(MetricTileInput {
                    label: "Network".to_string(),
                    value: net.to_string(),
                    sublabel: None,
                    tone: Some(A2UiTone::Accent),
                });
            }
            if let Some(ws) = d
                .get("desktop")
                .and_then(|desk| desk.get("active_workspace"))
                .and_then(serde_json::Value::as_i64)
            {
                tiles.push(MetricTileInput {
                    label: "Workspace".to_string(),
                    value: ws.to_string(),
                    sublabel: d
                        .get("desktop")
                        .and_then(|desk| desk.get("active_window_class"))
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_string),
                    tone: Some(A2UiTone::Default),
                });
            }
            let battery_pct = d
                .get("battery_percent")
                .and_then(serde_json::Value::as_u64)
                .map(|v| v.min(100) as u8);
            let subtitle = d
                .get("battery")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("Live desktop telemetry");
            let surface =
                build_weather_status_surface("Desktop Status", subtitle, &tiles, battery_pct)
                    .ok()?;
            Some((
                surface,
                SurfacePayload::InfoCard,
                "m5:desktop_status".to_string(),
            ))
        }
        "web_search" => {
            if privacy_mode {
                return None;
            }
            let d = data?;
            let query = d
                .get("query")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("Web Search");
            let domains: Vec<String> = d
                .get("sources")
                .and_then(serde_json::Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|s| {
                            s.get("domain")
                                .and_then(serde_json::Value::as_str)
                                .or_else(|| s.get("title").and_then(serde_json::Value::as_str))
                                .map(str::to_string)
                        })
                        .collect()
                })
                .unwrap_or_default();
            let raw_body = if !spoken_reply.trim().is_empty() {
                spoken_reply.trim().to_string()
            } else {
                d.get("result")
                    .and_then(serde_json::Value::as_str)
                    .map(strip_untrusted_xml_tags)
                    .unwrap_or_default()
            };
            let surface = build_grounded_answer_surface(
                query,
                "Web search · Google grounding",
                &raw_body,
                &domains,
                &raw_body,
            )
            .ok()?;
            Some((
                surface,
                SurfacePayload::InfoCard,
                "m5:web_search".to_string(),
            ))
        }
        "screen_inspect" => {
            if privacy_mode {
                return None;
            }
            let d = data?;
            let target = d
                .get("target")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("active_window");
            let raw_body = if !spoken_reply.trim().is_empty() {
                spoken_reply.trim().to_string()
            } else {
                d.get("analysis")
                    .and_then(serde_json::Value::as_str)
                    .map(strip_untrusted_xml_tags)
                    .unwrap_or_default()
            };
            let surface = build_grounded_answer_surface(
                "Screen Inspection",
                &format!("Vision · {target}"),
                &raw_body,
                &[],
                &raw_body,
            )
            .ok()?;
            Some((
                surface,
                SurfacePayload::InfoCard,
                "m5:screen_inspect".to_string(),
            ))
        }
        "browser_read_page" => {
            if privacy_mode {
                return None;
            }
            let d = data?;
            let origin = d
                .get("origin")
                .and_then(serde_json::Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("browser page");
            let domains = if origin.starts_with("http") {
                url::Url::parse(origin)
                    .ok()
                    .and_then(|u| u.host_str().map(str::to_string))
                    .map(|h| vec![h])
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let raw_body = if !spoken_reply.trim().is_empty() {
                spoken_reply.trim().to_string()
            } else {
                d.get("content")
                    .and_then(serde_json::Value::as_str)
                    .map(strip_untrusted_xml_tags)
                    .unwrap_or_default()
            };
            let surface = build_grounded_answer_surface(
                "Browser Page",
                origin,
                &raw_body,
                &domains,
                &raw_body,
            )
            .ok()?;
            Some((
                surface,
                SurfacePayload::InfoCard,
                "m5:browser_read_page".to_string(),
            ))
        }
        "write_clipboard" => {
            if privacy_mode {
                return None;
            }
            let copied_text = tool_result
                .args
                .get("text")
                .and_then(serde_json::Value::as_str)?;
            let bytes = data
                .and_then(|d| d.get("bytes"))
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(copied_text.len() as u64);
            let surface = build_code_snippet_surface(
                "Copied to Clipboard",
                &format!("{bytes} bytes"),
                copied_text,
            )
            .ok()?;
            Some((
                surface,
                SurfacePayload::InfoCard,
                "m5:clipboard".to_string(),
            ))
        }
        "memory_list" | "memory_save" | "memory_forget" => {
            if privacy_mode {
                return None;
            }
            let items: Vec<MemoryItem> = data
                .and_then(|d| d.get("items"))
                .and_then(|v| serde_json::from_value(v.clone()).ok())?;
            let rows = memories_to_surface_rows(&items);
            let surface = build_memory_list_surface(&rows).ok()?;
            let payload = memory_list_payload(&rows);
            Some((surface, payload, "category:memory".to_string()))
        }
        "timer_set" | "timer_list" | "timer_cancel" => {
            let timers: Vec<ActiveTimer> = data
                .and_then(|d| d.get("timers"))
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .or_else(|| {
                    data.and_then(|d| d.get("timer"))
                        .and_then(|v| serde_json::from_value::<ActiveTimer>(v.clone()).ok())
                        .map(|t| vec![t])
                })?;
            let rows = active_timers_to_surface_rows(&timers);
            let surface = build_timers_surface(&rows).ok()?;
            let payload = timer_list_payload(&rows);
            Some((surface, payload, "category:timer".to_string()))
        }
        _ => None,
    }
}

pub(crate) fn is_cancel_all_timers_target(target: Option<&str>) -> bool {
    target
        .map(str::trim)
        .is_some_and(|t| t.eq_ignore_ascii_case("all") || t.eq_ignore_ascii_case("all timers"))
}

#[cfg(test)]
pub(crate) fn build_timer_done_surface(label: &str) -> Result<A2UiSurface, orca::a2ui::A2UiError> {
    build_timer_done_surface_with_remaining(label, 0)
}

pub(crate) fn build_timer_done_surface_with_remaining(
    label: &str,
    remaining_active: u32,
) -> Result<A2UiSurface, orca::a2ui::A2UiError> {
    let clean_label = label.trim();
    let body = if clean_label.is_empty() {
        "Timer done.".to_string()
    } else {
        format!("Timer done: {clean_label}.")
    };
    let subtitle = match remaining_active {
        0 => "Countdown finished".to_string(),
        1 => "Countdown finished · 1 timer still running".to_string(),
        n => format!("Countdown finished · {n} timers still running"),
    };
    build_grounded_answer_surface("Timer Done", &subtitle, &body, &[], "")
}

pub(crate) fn schedule_overlay_expiry(
    timer_slot: &Arc<Mutex<Option<CancellationToken>>>,
    surfaces: Arc<SurfaceRegistry>,
    ui: Arc<UiStatePublisher>,
    expires_at_ms: i64,
) {
    let cancel = CancellationToken::new();
    {
        let mut guard = timer_slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev) = guard.replace(cancel.clone()) {
            prev.cancel();
        }
    }
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        return;
    };
    let delay_ms = expires_at_ms
        .saturating_sub(Utc::now().timestamp_millis())
        .max(0) as u64
        + 50;
    handle.spawn(async move {
        tokio::select! {
            biased;
            _ = cancel.cancelled() => {}
            _ = tokio::time::sleep(Duration::from_millis(delay_ms)) => {
                if !cancel.is_cancelled() && surfaces.prune_expired(Utc::now().timestamp_millis()) {
                    sync_surfaces_to_ui(&surfaces, &ui);
                }
            }
        }
    });
}

pub(crate) fn cancel_overlay_expiry(timer_slot: &Arc<Mutex<Option<CancellationToken>>>) {
    if let Some(prev) = timer_slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
        prev.cancel();
    }
}
