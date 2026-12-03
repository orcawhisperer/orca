//! Crash triage ingestion, Decisions API scoring, concurrent cap handling, and periodic coredumpctl polling.

use std::future::Future;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use orca::a2ui::{
    build_crash_triage_surface_with_assessment, SurfacePayload, SurfaceRegistry,
    A2UI_MAX_DRAWER_SURFACES,
};
use orca::decisions::{AuxiliaryDecisionGate, DecisionError};
use orca::events::{
    fetch_coredump_excerpt, parse_coredumpctl_list_json, sanitize_crash_event,
    CrashTriageBeginOutcome, CrashTriageTracker,
};
use orca::harness::sandbox::scrub_child_env_for_harness;
use orca::ipc::IpcResponse;
use orca::ledger::{Ledger, API_USAGE_KIND_CRASH_TRIAGE};
use orca::proc::tokio_command;
use orca::ui_state::UiStatePublisher;

use super::state::DaemonState;
use super::surfaces::sync_surfaces_to_ui;

impl DaemonState {
    pub(crate) fn crash_diagnose_workdir(&self) -> Option<PathBuf> {
        let cfg = self.config_snapshot();
        cfg.jobs.default_workdir.clone().or_else(|| {
            cfg.jobs
                .allowed_workdirs
                .iter()
                .find(|p| p.is_dir())
                .cloned()
        })
    }

    pub(crate) async fn ingest_crash_notification(
        &self,
        pid: u32,
        comm: &str,
        exe: &str,
        signal: &str,
    ) -> (IpcResponse, bool) {
        ingest_crash_notification_inner(
            CrashTriageEnv {
                crash_triage: &self.ui.crash_triage,
                aux_decisions: self.brain.aux_decisions.as_ref(),
                surfaces: &self.ui.registry,
                ui: &self.ui.publisher,
                shutdown: &self.shutdown,
                ledger: Some(&self.storage.ledger),
            },
            CrashNoticeInput {
                pid,
                comm,
                exe,
                signal,
            },
            fetch_coredump_excerpt,
        )
        .await
    }

    /// Spawns the lightweight periodic `coredumpctl` poller (never auto-runs paid jobs;
    /// only surfaces A2UI cards for NEW user-owned crashes strictly after daemon startup,
    /// gated by `CrashTriageTracker`).
    pub(crate) fn spawn_coredump_poller(
        self: &Arc<Self>,
        shutdown: CancellationToken,
    ) -> Option<JoinHandle<()>> {
        if !self.config_snapshot().events.crash_triage_enabled {
            return None;
        }
        let poll_state = Arc::clone(self);
        Some(tokio::spawn(async move {
            #[cfg(unix)]
            let current_uid: u32 = {
                use std::os::unix::fs::MetadataExt;
                std::fs::metadata("/proc/self")
                    .map(|m| m.uid())
                    .unwrap_or(1000)
            };
            #[cfg(not(unix))]
            let current_uid: u32 = 1000;

            let mut watermark_usec = Utc::now().timestamp_micros();
            let mut interval = tokio::time::interval(Duration::from_secs(30));
            interval.tick().await; // skip immediate startup tick
            loop {
                tokio::select! {
                    _ = shutdown.cancelled() => break,
                    _ = interval.tick() => {
                        // Bound query with `--since` and ensure child is killed on timeout drop.
                        let since_secs = (watermark_usec / 1_000_000).saturating_sub(1).max(0);
                        let since_arg = format!("@{since_secs}");
                        let mut cmd = tokio_command("coredumpctl");
                        scrub_child_env_for_harness(&mut cmd, None, &poll_state.sandbox_config);
                        cmd.args(["list", "--no-pager", "--json=short", "--since", &since_arg])
                            .kill_on_drop(true)
                            .stdin(std::process::Stdio::null())
                            .stderr(std::process::Stdio::null());
                        let out = tokio::time::timeout(Duration::from_secs(5), cmd.output()).await;
                        if let Ok(Ok(output)) = out {
                            if output.status.success() {
                                let raw = String::from_utf8_lossy(&output.stdout);
                                let events = parse_coredumpctl_list_json(
                                    &raw,
                                    current_uid,
                                    watermark_usec,
                                );
                                for (ts_usec, ev) in events {
                                    let (_resp, deferred) = poll_state
                                        .ingest_crash_notification(
                                            ev.pid,
                                            &ev.comm,
                                            &ev.exe,
                                            &ev.signal,
                                        )
                                        .await;
                                    if deferred {
                                        // Do NOT advance watermark past cap-rejected crashes so
                                        // they surface once the user dismisses an existing card.
                                        break;
                                    }
                                    if ts_usec > watermark_usec {
                                        watermark_usec = ts_usec;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }))
    }
}

pub(crate) struct CrashTriageEnv<'a> {
    pub(crate) crash_triage: &'a CrashTriageTracker,
    pub(crate) aux_decisions: &'a dyn AuxiliaryDecisionGate,
    pub(crate) surfaces: &'a SurfaceRegistry,
    pub(crate) ui: &'a UiStatePublisher,
    pub(crate) shutdown: &'a CancellationToken,
    pub(crate) ledger: Option<&'a Ledger>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CrashNoticeInput<'a> {
    pub(crate) pid: u32,
    pub(crate) comm: &'a str,
    pub(crate) exe: &'a str,
    pub(crate) signal: &'a str,
}

/// Async crash triage ingestion shared by `IpcRequest::NotifyCrash` and `coredump_poll_handle`.
///
/// Order of operations:
/// 1. Validate/sanitize fields, check drawer saturation (accounting for `job_diff` cards), and
///    atomically reserve an in-flight `CrashTriagePermit` via `CrashTriageTracker::begin` -> spends
///    0 `coredumpctl` or Decisions API calls when gated or saturated.
/// 2. With zero mutexes held across `.await`, optionally fetch a bounded `coredumpctl info`
///    excerpt and score the crash with `AuxiliaryDecisionGate::evaluate_crash`.
/// 3. Commit the permit ONLY when low-severity noise is intentionally suppressed OR `surfaces.register`
///    succeeds; roll back the permit (restoring prior cooldown & releasing the in-flight slot) on
///    `DrawerFull` or daemon shutdown cancellation so unsurfaced crashes are never permanently dropped.
#[cfg(test)]
pub(crate) async fn ingest_crash_notification_with_fetcher<F, Fut>(
    env: CrashTriageEnv<'_>,
    notice: CrashNoticeInput<'_>,
    fetch_excerpt: F,
) -> (IpcResponse, bool)
where
    F: FnOnce(u32) -> Fut,
    Fut: Future<Output = String>,
{
    ingest_crash_notification_inner(env, notice, fetch_excerpt).await
}

pub(crate) async fn ingest_crash_notification_inner<F, Fut>(
    env: CrashTriageEnv<'_>,
    notice: CrashNoticeInput<'_>,
    fetch_excerpt: F,
) -> (IpcResponse, bool)
where
    F: FnOnce(u32) -> Fut,
    Fut: Future<Output = String>,
{
    let CrashTriageEnv {
        crash_triage,
        aux_decisions,
        surfaces,
        ui,
        shutdown,
        ledger,
    } = env;
    let CrashNoticeInput {
        pid,
        comm,
        exe,
        signal,
    } = notice;
    let event = match sanitize_crash_event(pid, comm, exe, signal) {
        Ok(ev) => ev,
        Err(message) => return (IpcResponse::Error { message }, false),
    };
    let pending = surfaces.pending_drawer_count_by_category("crash_triage");
    let job_diff_count = surfaces.pending_drawer_count_by_category("job_diff");
    let remaining_drawer_slots = A2UI_MAX_DRAWER_SURFACES.saturating_sub(job_diff_count);
    let drawer_saturated = remaining_drawer_slots == 0
        || pending.saturating_add(crash_triage.in_flight()) >= remaining_drawer_slots;

    let permit = match crash_triage.begin(event, pending, drawer_saturated) {
        CrashTriageBeginOutcome::Accepted(permit) => permit,
        CrashTriageBeginOutcome::Disabled => {
            return (
                IpcResponse::Ok {
                    message: "Crash triage is disabled in config.".to_string(),
                },
                false,
            );
        }
        CrashTriageBeginOutcome::IgnoredSelf { comm } => {
            return (
                IpcResponse::Ok {
                    message: format!("Ignored internal crash notification for {comm}."),
                },
                false,
            );
        }
        CrashTriageBeginOutcome::CooldownActive {
            binary,
            retry_after_secs,
        } => {
            return (
                IpcResponse::Ok {
                    message: format!(
                        "Crash triage cooldown active for {binary} ({retry_after_secs}s remaining)."
                    ),
                },
                false,
            );
        }
        CrashTriageBeginOutcome::PendingLimitReached { max } => {
            return (
                IpcResponse::Ok {
                    message: format!(
                        "Crash triage drawer limit reached ({max} pending cards); dismiss one first."
                    ),
                },
                true,
            );
        }
    };

    // RAII `permit` holds an in-flight slot with ZERO mutex held across `.await`.
    let event = permit.event().clone();
    let dedup_key = permit.dedup_key().to_string();

    let assessment = if aux_decisions.is_available() {
        let cancel = shutdown.child_token();
        let excerpt_res = tokio::select! {
            biased;
            _ = cancel.cancelled() => None,
            ex = fetch_excerpt(event.pid) => Some(ex),
        };
        let Some(excerpt) = excerpt_res else {
            permit.rollback();
            return (
                IpcResponse::Ok {
                    message: "Cancelled crash triage during daemon shutdown.".to_string(),
                },
                true,
            );
        };
        match aux_decisions
            .evaluate_crash(&event.comm, &event.exe, &event.signal, &excerpt, &cancel)
            .await
        {
            Ok(verdict) => {
                if let Some(l) = ledger {
                    let ledger_owned = l.clone();
                    let model_owned = aux_decisions.model_id().to_string();
                    let decision_ms = verdict.decision_ms.min(i64::MAX as u64) as i64;
                    let _ = tokio::task::spawn_blocking(move || {
                        let _ = ledger_owned.record_api_usage(
                            API_USAGE_KIND_CRASH_TRIAGE,
                            &model_owned,
                            0,
                            0,
                            Some(decision_ms),
                        );
                    })
                    .await;
                }
                if verdict.should_suppress() {
                    info!(
                        pid = event.pid,
                        comm = %event.comm,
                        signal = %event.signal,
                        severity = %verdict.severity_label,
                        severity_score = verdict.severity_score,
                        should_interrupt = verdict.should_interrupt,
                        category = %verdict.likely_category,
                        decision_ms = verdict.decision_ms,
                        "Suppressed low-severity crash notification via Decisions API"
                    );
                    permit.commit();
                    return (
                        IpcResponse::Ok {
                            message: format!(
                                "Suppressed low-severity crash for {} (PID {}, {}, severity={}, category={}).",
                                event.comm,
                                event.pid,
                                event.signal,
                                verdict.severity_label,
                                verdict.likely_category,
                            ),
                        },
                        false,
                    );
                }
                Some(verdict.to_assessment())
            }
            Err(DecisionError::Cancelled) if cancel.is_cancelled() => {
                permit.rollback();
                return (
                    IpcResponse::Ok {
                        message: "Cancelled crash triage during daemon shutdown.".to_string(),
                    },
                    true,
                );
            }
            Err(err) => {
                warn!(
                    pid = event.pid,
                    comm = %event.comm,
                    signal = %event.signal,
                    error = %err,
                    "Crash triage Decisions API evaluation failed; failing open with baseline card"
                );
                None
            }
        }
    } else {
        None
    };

    if shutdown.is_cancelled() {
        permit.rollback();
        return (
            IpcResponse::Ok {
                message: "Cancelled crash triage during daemon shutdown.".to_string(),
            },
            true,
        );
    }

    let surface = build_crash_triage_surface_with_assessment(
        event.pid,
        &event.comm,
        &event.exe,
        &event.signal,
        Utc::now().timestamp_millis(),
        assessment.as_ref(),
    );
    if let Err(err) = surfaces.register(
        surface,
        SurfacePayload::CrashTriage {
            pid: event.pid,
            comm: event.comm.clone(),
            exe: event.exe.clone(),
            signal: event.signal.clone(),
        },
        Some(dedup_key),
    ) {
        let deferred = matches!(err, orca::a2ui::A2UiError::DrawerFull { .. });
        permit.rollback();
        return (
            IpcResponse::Error {
                message: format!("failed to register crash triage card: {err}"),
            },
            deferred,
        );
    }
    permit.commit();
    sync_surfaces_to_ui(surfaces, ui);
    let message = match assessment {
        Some(ref a) => format!(
            "Surfaced crash triage card for {} (PID {}, {}, severity={}, category={}).",
            event.comm, event.pid, event.signal, a.severity_label, a.likely_category
        ),
        None => format!(
            "Surfaced crash triage card for {} (PID {}, {}).",
            event.comm, event.pid, event.signal
        ),
    };
    (IpcResponse::Ok { message }, false)
}
