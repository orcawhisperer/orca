//! Unit tests for `orcad` daemon modules (all 45 tests preserved across domain submodules).

pub(super) use std::collections::HashMap;
pub(super) use std::path::PathBuf;
pub(super) use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
pub(super) use std::sync::{Arc, Mutex, RwLock};
pub(super) use std::time::{Duration, Instant, SystemTime};

pub(super) use async_trait::async_trait;
pub(super) use chrono::Utc;
pub(super) use tokio::sync::{mpsc, Mutex as AsyncMutex, Notify};
pub(super) use tokio_util::sync::CancellationToken;
pub(super) use uuid::Uuid;

pub(super) use orca::a2ui::{
    build_execute_approval_surface, build_job_diff_surface, build_memory_list_surface,
    build_timers_surface, memory_list_payload, timer_list_payload, ApprovalIsolation,
    SurfacePayload, SurfaceRegistry, A2UI_MAX_DRAWER_SURFACES,
};
pub(super) use orca::actions::{
    filter_tools_for_privacy_mode, is_browser_tool_name, is_file_tool_name,
    is_privacy_sensitive_tool_name, is_privacy_sensitive_tool_result,
    redact_tool_result_for_ledger, ActionExecutor, FileToolBackend, JobToolBackend, LlmTurnPolicy,
    SubmitJobOutcome, MAX_VISIBLE_FILE_RESULTS_CARD_ITEMS,
};
pub(super) use orca::audio::{AudioDucker, AudioError, PttRecording, PttStopResult};
pub(super) use orca::brain::{
    build_brain_from_config, BrainOrchestrator, GeminiProvider, OrchestratorConfig,
};
pub(super) use orca::browser::{BrowserApprovalRequest, BrowserApprovalRequester};
pub(super) use orca::decisions::DecisionClient;
pub(super) use orca::discourse::{DiscourseMode, SessionService};
pub(super) use orca::embed::{EmbeddingBackend, OnnxEmbedder};
pub(super) use orca::events::CrashTriageTracker;
pub(super) use orca::files::{
    FileError, FileHit, FileIndex, FileIndexConfig, FileKind, FileSearchQuery,
};
pub(super) use orca::ipc::IpcResponse;
pub(super) use orca::jobs::JobManager;
pub(super) use orca::ledger::{validate_export_path, Ledger, MemoryItem};
pub(super) use orca::memory::{
    normalize_routine_phrase, ActiveTimer, RoutineStore, TimerManager, VoiceRoutine,
    MAX_HYBRID_MEMORY_PROMPT_CHARS,
};
pub(super) use orca::metrics::{build_usage_report_with_privacy, UsagePricing};
pub(super) use orca::router_t0::{is_bare_wake_transcript, route_with_context, strip_wake_prefix};
pub(super) use orca::tts::SpeakOutcome;
pub(super) use orca::types::{
    BrainProviderKind, Config, EmbeddingsConfig, GlowMode, JobEffort, JobMode, JobStatus,
    JobsConfig, RiskClass, RouteKind, RouterDecision, SubmitJobRequest, ToolCall, ToolOrigin,
    ToolResult, TriggerMode, TurnCacheUsage, TurnRecord,
};
pub(super) use orca::ui_state::{
    UiPublisherInit, UiStatePublisher, UiTriggerMode, PRIVACY_REDACTED_REPLY,
};
pub(super) use orca::wake::WakeController;

pub(super) use crate::daemon::bridges::*;
pub(super) use crate::daemon::crash_triage::*;
pub(super) use crate::daemon::file_surfaces::*;
pub(super) use crate::daemon::input::*;
pub(super) use crate::daemon::state::*;
pub(super) use crate::daemon::surfaces::*;
pub(super) use crate::daemon::turn::*;
pub(super) use crate::daemon::voice::*;

mod bridges;
mod crash_triage;
mod input;
mod surfaces;
mod turn_and_state;

pub(super) struct MockCaptureBackend {
    active: AtomicBool,
    starts: AtomicUsize,
    stops: AtomicUsize,
    aborts: AtomicUsize,
    next_duration_ms: Mutex<i64>,
    min_duration_ms: u64,
}

impl MockCaptureBackend {
    pub(super) fn new(next_duration_ms: i64, min_duration_ms: u64) -> Self {
        Self {
            active: AtomicBool::new(false),
            starts: AtomicUsize::new(0),
            stops: AtomicUsize::new(0),
            aborts: AtomicUsize::new(0),
            next_duration_ms: Mutex::new(next_duration_ms),
            min_duration_ms,
        }
    }

    fn set_next_duration_ms(&self, ms: i64) {
        *self.next_duration_ms.lock().unwrap() = ms;
    }
}

#[async_trait]
impl CaptureBackend for MockCaptureBackend {
    async fn start(&self) -> Result<(), AudioError> {
        if self.active.swap(true, Ordering::SeqCst) {
            return Err(AudioError::PttAlreadyActive);
        }
        self.starts.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    async fn stop(&self) -> Result<PttStopResult, AudioError> {
        if !self.active.swap(false, Ordering::SeqCst) {
            return Err(AudioError::PttNotActive);
        }
        self.stops.fetch_add(1, Ordering::SeqCst);
        let dur = *self.next_duration_ms.lock().unwrap();
        if self.min_duration_ms > 0 && (dur.max(0) as u64) < self.min_duration_ms {
            return Ok(PttStopResult::TooShort { duration_ms: dur });
        }
        let samples = vec![0; ((dur.max(0) as usize) * 16).max(1)];
        Ok(PttStopResult::Recorded(PttRecording::write(
            &std::env::temp_dir().join("mock-ptt.wav"),
            &samples,
            16000,
        )?))
    }

    async fn abort(&self) {
        self.active.store(false, Ordering::SeqCst);
        self.aborts.fetch_add(1, Ordering::SeqCst);
    }

    fn is_active(&self) -> bool {
        self.active.load(Ordering::SeqCst)
    }
}

pub(super) fn recording_submap(
    name: Option<&str>,
) -> (Arc<SubmapController>, Arc<Mutex<Vec<SubmapCommand>>>) {
    let log = Arc::new(Mutex::new(Vec::new()));
    let log_clone = Arc::clone(&log);
    let ctrl = SubmapController::with_dispatcher(name, move |cmd| {
        let log = Arc::clone(&log_clone);
        async move {
            log.lock().unwrap().push(cmd);
        }
    });
    (ctrl, log)
}
