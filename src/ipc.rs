use std::future::Future;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::Semaphore;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use crate::types::{
    BrainProviderKind, BrowserBadgesAction, GlowMode, JobDetail, JobEffort, JobMode, JobSummary,
    LedgerStats, RuntimeMode, TurnRecord, UsageTimeframe, WakeAction,
};

/// Current wire protocol version for Unix-socket IPC between `orca-ctl` and `orcad`.
pub const IPC_PROTOCOL_VERSION: u32 = 1;

fn default_ipc_protocol_version() -> u32 {
    IPC_PROTOCOL_VERSION
}

fn default_true() -> bool {
    true
}

fn default_tail_limit() -> usize {
    10
}

fn default_jobs_limit() -> usize {
    20
}

fn default_memory_limit() -> usize {
    50
}

fn deserialize_browser_badges_action<'de, D>(
    deserializer: D,
) -> Result<BrowserBadgesAction, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = String::deserialize(deserializer)?;
    BrowserBadgesAction::from_str(&raw).map_err(serde::de::Error::custom)
}

fn deserialize_brain_provider_kind<'de, D>(deserializer: D) -> Result<BrainProviderKind, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = String::deserialize(deserializer)?;
    BrainProviderKind::from_str(&raw).map_err(serde::de::Error::custom)
}

fn deserialize_optional_file_kind<'de, D>(
    deserializer: D,
) -> Result<Option<crate::files::FileKind>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = Option::<String>::deserialize(deserializer)?;
    let Some(raw) = opt else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    crate::files::FileKind::parse_str(trimmed)
        .map(Some)
        .ok_or_else(|| {
            serde::de::Error::custom(format!(
                "Invalid file kind '{trimmed}': expected document, video, audio, image, archive, or folder."
            ))
        })
}

/// Only the dedicated draft endpoint uses this text. It is never an action request.
pub const MAX_DRAFT_BYTES: usize = 8192;
pub const MAX_DRAFT_LINES: u8 = 12;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum DraftAction {
    /// Metadata only. Opening the drawer must not reveal private text.
    Status,
    /// Read an item from the last delivered file list on this device.
    Select {
        item: u8,
        lines: u8,
    },
    /// Match an exact display path in the same numbered list, locally.
    SelectNamed {
        path: String,
        lines: u8,
    },
    /// Return the exact excerpt and destination for a local review surface.
    Preview,
    /// Only a reference to an existing one-use approval. No replacement data.
    Approve {
        approval: String,
    },
    Dismiss {
        approval: String,
    },
    Receipt,
    Create {
        source: String,
        lines: u8,
    },
    Revise {
        instruction: String,
        lines: Option<u8>,
    },
    Replace {
        text: String,
    },
    Show,
    /// Restore the version immediately preceding the latest model edit.
    Undo,
    Clear,
}

/// Unix domain socket request protocol (`orca-ctl` -> `orcad`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum IpcRequest {
    PttStart,
    PttStop,
    PttToggle,
    Wake {
        action: WakeAction,
    },
    /// Read or dismiss a transient local result. The revision prevents
    /// an old view from opening a different result after a race.
    Result {
        if_revision: Option<String>,
        #[serde(default)]
        discard: bool,
    },
    Draft {
        request: DraftAction,
        if_revision: Option<String>,
    },
    Ask {
        text: String,
        #[serde(default = "default_true")]
        speak: bool,
    },
    Cancel,
    Status,
    Stats,
    Tail {
        #[serde(default = "default_tail_limit")]
        limit: usize,
    },
    MarkBad {
        id: String,
        reason: String,
    },
    ExportDataset {
        out_path: PathBuf,
        #[serde(default)]
        format: crate::ledger::ExportFormat,
        #[serde(default)]
        since_days: Option<u32>,
        #[serde(default)]
        only_with_decisions: bool,
        #[serde(default)]
        exclude_errors: bool,
    },
    Purge {
        /// Delete turns & jobs older than this many days; `None` deletes all rows.
        older_than_days: Option<u32>,
    },
    JobList {
        #[serde(default = "default_jobs_limit")]
        limit: usize,
    },
    JobRun {
        goal: String,
        #[serde(default)]
        workdir: Option<PathBuf>,
        #[serde(default)]
        mode: JobMode,
        #[serde(default)]
        effort: JobEffort,
        #[serde(default)]
        harness: Option<String>,
    },
    JobShow {
        #[serde(default)]
        job_id: Option<String>,
    },
    JobCancel {
        #[serde(default)]
        job_id: Option<String>,
    },
    JobOpen {
        #[serde(default)]
        job_id: Option<String>,
    },
    JobFollowup {
        #[serde(default)]
        job_id: Option<String>,
        message: String,
    },
    /// Execute a single-use nonce-authenticated A2UI surface button action.
    UiAction {
        surface_id: String,
        action_id: String,
        nonce: String,
    },
    /// Snapshot the selected job's current changes for a new review.
    JobReview {
        job_id: String,
    },
    /// Apply pending isolated git worktree changes from a completed `execute` job.
    JobApply {
        #[serde(default)]
        job_id: Option<String>,
    },
    /// Discard pending isolated git worktree changes from a completed `execute` job.
    JobDiscard {
        #[serde(default)]
        job_id: Option<String>,
    },
    /// Surface a non-intrusive A2UI crash triage drawer card (never auto-spends tokens).
    NotifyCrash {
        pid: u32,
        comm: String,
        exe: String,
        signal: String,
    },
    /// Explicitly reset the active discourse thread and clear short-term conversation history.
    ResetThread,
    /// On-demand view of the temporary Cloud conversation. Never part of Status or Tail.
    Thread,
    /// Play the local time once without capturing a user turn.
    TestVoice,
    /// Return live browser bridge connection status and capabilities.
    BrowserStatus,
    /// List open tabs from the connected browser extension.
    BrowserTabs,
    /// Capture a sanitized interactive DOM snapshot of the active browser tab.
    BrowserSnapshot,
    /// Run a `jev-ultrafast` autonomous browser goal in the active tab.
    BrowserRun {
        goal: String,
    },
    /// Show, hide, or click numbered voice badges in the active browser tab.
    BrowserBadges {
        #[serde(deserialize_with = "deserialize_browser_badges_action")]
        action: BrowserBadgesAction,
        #[serde(default)]
        num: Option<u32>,
    },
    /// Enable, disable, or toggle Full-Duplex Conversation Mode (`None` = toggle).
    SetConversationMode {
        #[serde(default)]
        enabled: Option<bool>,
    },
    /// Query live Full-Duplex Conversation Mode, AEC, and Silero VAD readiness without toggling.
    DuplexStatus,
    /// Query usage & cost metrics over `window_days` (`Some(1|7|30)` or `None` for all-time)
    /// and/or typed [`UsageTimeframe`], optionally publishing a fresh interactive
    /// `UsageMetrics` A2UI card to the drawer.
    Usage {
        #[serde(default)]
        window_days: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        timeframe: Option<UsageTimeframe>,
        #[serde(default)]
        publish_card: bool,
    },
    /// List or search private personal memories stored in `ledger.db`.
    MemoryList {
        #[serde(default)]
        query: Option<String>,
        #[serde(default = "default_memory_limit")]
        limit: usize,
    },
    /// Explicit local search across saved facts. No past chat or graph.
    MemorySearch {
        query: String,
    },
    /// Save or update a private personal memory.
    MemoryAdd {
        content: String,
        #[serde(default)]
        category: Option<String>,
        #[serde(default)]
        pinned: bool,
    },
    /// Show exactly one saved fact and the active inference destination.
    MemoryReview {
        id: String,
        #[serde(default)]
        if_updated: Option<String>,
    },
    /// Ask a single tool-free question about the reviewed fact.
    MemoryAsk {
        approval: String,
        question: String,
    },
    /// Dismiss a specific private preview without invalidating a newer one.
    MemoryDismiss {
        approval: String,
    },
    /// Correct a memory by ID, optionally checking the version shown in the editor.
    MemoryEdit {
        id: String,
        #[serde(default)]
        content: Option<String>,
        #[serde(default)]
        pinned: Option<bool>,
        #[serde(default)]
        if_updated: Option<String>,
    },
    /// Delete exactly the reviewed memory version. Never match a content substring.
    MemoryDelete {
        id: String,
        if_updated: String,
    },
    /// Forget a personal memory by ID prefix or substring query.
    MemoryForget {
        id_or_query: String,
    },
    /// Run hybrid recall across saved personal memories and optionally past turns (`orca-ctl memory recall`).
    MemoryRecall {
        query: String,
        #[serde(default)]
        include_turns: bool,
        #[serde(default)]
        limit: Option<usize>,
    },
    /// Query the local OS entity graph (`orca-ctl memory graph`).
    MemoryGraph {
        #[serde(default)]
        query: Option<String>,
        #[serde(default)]
        limit: Option<usize>,
    },
    /// List loaded validated local voice routines from `~/.config/orca/routines.toml`.
    RoutineList,
    /// Execute a named validated voice routine locally at $0.
    RoutineRun {
        name: String,
    },
    /// List currently running countdown timers.
    TimerList,
    /// Cancel a specific timer (by ID/label), `"all"`, or the soonest active timer (`None`).
    TimerCancel {
        #[serde(default)]
        target: Option<String>,
    },
    /// Search the local allowlist-first file & document index (`orca-ctl files find`).
    FilesFind {
        query: String,
        #[serde(default, deserialize_with = "deserialize_optional_file_kind")]
        kind: Option<crate::files::FileKind>,
        #[serde(default)]
        folder: Option<String>,
        #[serde(default)]
        search_content: bool,
        #[serde(default)]
        limit: Option<usize>,
        #[serde(default)]
        card: bool,
    },
    /// Open a local file or reveal its parent directory in the file manager (`orca-ctl files open`).
    FilesOpen {
        path: String,
        #[serde(default)]
        reveal: bool,
    },
    /// Preview metadata and bounded extracted text for a local file (`orca-ctl files preview`).
    FilesPreview {
        path: String,
        #[serde(default)]
        card: bool,
    },
    /// Trigger an incremental rescan of configured file index roots (`orca-ctl files reindex`).
    FilesReindex,
    /// Query local file index counts, watched directory totals, and database stats (`orca-ctl files stats`),
    /// optionally publishing a summary A2UI card to the drawer.
    FilesStats {
        #[serde(default)]
        card: bool,
    },
    /// Query active LLM brain provider, model, label, configured state, and selectable presets (`orca-ctl brain status|list`).
    BrainStatus,
    /// Swap the active LLM brain live without restarting `orcad` and persist to `config.toml` (`orca-ctl brain set`).
    SetBrain {
        #[serde(deserialize_with = "deserialize_brain_provider_kind")]
        provider: BrainProviderKind,
        model: String,
    },
    /// Query the live presence glow mode (`pill`, `edge`, or `off`) (`orca-ctl glow status`).
    GlowStatus,
    /// Update the live presence glow mode without restarting `orcad` and persist to `config.toml` (`orca-ctl glow set|cycle`).
    SetGlowMode {
        mode: GlowMode,
    },
    /// Query the live runtime execution mode (`local`, `hybrid`, or `cloud`) and readiness (`orca-ctl mode status`).
    ModeStatus,
    /// Switch the live runtime execution mode without restarting `orcad` and persist to `config.toml` (`orca-ctl mode set|cycle`).
    SetMode {
        mode: RuntimeMode,
    },
}

/// Snapshot of live `orcad` state returned by `orca-ctl status`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DaemonStatus {
    #[serde(default = "default_ipc_protocol_version")]
    pub protocol_version: u32,
    pub running: bool,
    pub pid: u32,
    pub uptime_secs: u64,
    pub session_id: String,
    pub ptt_active: bool,
    /// An active turn, browser operation or approval would be lost on restart.
    #[serde(default)]
    pub request_active: bool,
    pub speaking: bool,
    pub wake_enabled: bool,
    pub wake_available: bool,
    pub wake_status_note: Option<String>,
    pub tts_engine: String,
    #[serde(default)]
    pub brain_provider: Option<String>,
    #[serde(default)]
    pub brain_model: Option<String>,
    #[serde(default)]
    pub brain_configured: Option<bool>,
    #[serde(default)]
    pub gemini_model: String,
    #[serde(default)]
    pub gemini_configured: bool,
    pub turns_this_session: u64,
    #[serde(default)]
    pub active_jobs: usize,
    #[serde(default)]
    pub active_thread_turns: usize,
    #[serde(default)]
    pub browser_connected: bool,
    #[serde(default)]
    pub conversation_mode: bool,
    #[serde(default)]
    pub duplex_barge_in_armed: bool,
    #[serde(default)]
    pub awaiting_followup: bool,
    #[serde(default)]
    pub embeddings_available: bool,
    #[serde(default)]
    pub embeddings_loaded: bool,
    #[serde(default)]
    pub embeddings_vectors_total: usize,
    #[serde(default)]
    pub runtime_mode: RuntimeMode,
    /// Absent on older daemons. No stored memory content or identifiers.
    #[serde(default)]
    pub automatic_memory: Option<crate::types::LocalMemoryScope>,
    #[serde(default)]
    pub asr_backend: Option<String>,
    #[serde(default)]
    pub asr_onnx_installed: bool,
    #[serde(default)]
    pub asr_onnx_loaded: bool,
}

impl DaemonStatus {
    /// Returns the active brain model identifier, preferring `brain_model` and falling back
    /// to legacy `gemini_model` for older daemons.
    pub fn effective_brain_model(&self) -> &str {
        self.brain_model
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .unwrap_or(&self.gemini_model)
    }

    /// Returns whether the active brain provider is configured, preferring `brain_configured`
    /// and falling back to legacy `gemini_configured` for older daemons.
    pub fn effective_brain_configured(&self) -> bool {
        self.brain_configured.unwrap_or(self.gemini_configured)
    }
}

/// Unix domain socket response protocol (`orcad` -> `orca-ctl`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum IpcResponse {
    MemoryReview {
        item: crate::ledger::MemoryItem,
        approval: String,
        provider: String,
        model: String,
        origin: String,
        local: bool,
        remaining_ms: u64,
    },
    MemoryAnswer {
        text: String,
        provider: String,
        model: String,
        prompt_tokens: Option<i64>,
        completion_tokens: Option<i64>,
    },
    LocalResult {
        revision: String,
        label: String,
        text: String,
        remaining_ms: u64,
    },
    DraftStatus {
        #[serde(default)]
        chat_revision: Option<String>,
        #[serde(default)]
        chat_note_ms: u64,
        #[serde(default)]
        automatic_memory: Option<crate::types::LocalMemoryScope>,
        #[serde(default)]
        result_id: Option<String>,
        #[serde(default)]
        result_ms: u64,
        #[serde(default)]
        origin: Option<String>,
        review_id: Option<String>,
        #[serde(default)]
        review_edit: bool,
        revision: String,
        draft_ms: u64,
        #[serde(default)]
        undo_ms: u64,
        review_ms: u64,
        model: String,
        provider: String,
        local: bool,
        configured: bool,
    },
    DraftPreview {
        #[serde(default)]
        origin: Option<String>,
        review_id: String,
        approval: String,
        item: Option<u8>,
        path: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        edit_instruction: Option<String>,
        excerpt: String,
        truncated: bool,
        provider: String,
        model: String,
        local: bool,
        lines: u8,
        remaining_ms: u64,
    },
    Draft {
        revision: String,
        text: Option<String>,
        model: Option<String>,
        prompt_tokens: Option<i64>,
        completion_tokens: Option<i64>,
    },
    Ok {
        message: String,
    },
    Error {
        message: String,
    },
    Status(DaemonStatus),
    Thread {
        turns: usize,
        remaining_ms: u64,
        post_draft: Option<String>,
    },
    Turn(Box<TurnRecord>),
    Stats(LedgerStats),
    Tail {
        turns: Vec<TurnRecord>,
    },
    Exported {
        path: PathBuf,
        count: usize,
        #[serde(default)]
        rows_skipped: usize,
        #[serde(default)]
        redactions_applied: usize,
        #[serde(default)]
        format: crate::ledger::ExportFormat,
    },
    Purged {
        deleted: usize,
        #[serde(default)]
        deleted_jobs: usize,
    },
    Jobs {
        active: Vec<JobSummary>,
        recent: Vec<JobSummary>,
    },
    JobSubmitted(Box<JobSummary>),
    JobDetail(Box<JobDetail>),
    BrowserStatus {
        enabled: bool,
        connected: bool,
        socket_path: String,
        #[serde(default)]
        extension_id: Option<String>,
        #[serde(default)]
        extension_version: Option<String>,
        #[serde(default)]
        browser_user_agent: Option<String>,
        #[serde(default)]
        capabilities: Vec<String>,
        #[serde(default)]
        cached_badges_count: usize,
    },
    BrowserTabs {
        tabs: Vec<serde_json::Value>,
    },
    BrowserSnapshot {
        snapshot: serde_json::Value,
    },
    BrowserRun {
        status: String,
        summary: String,
        steps: usize,
        #[serde(default)]
        final_url: Option<String>,
        #[serde(default)]
        approval_requested: bool,
        #[serde(default)]
        aborted_injection: bool,
    },
    BrowserBadges {
        message: String,
        #[serde(default)]
        data: serde_json::Value,
    },
    ConversationMode {
        conversation_mode: bool,
        duplex_barge_in_armed: bool,
        aec_active: bool,
        vad_loaded: bool,
        #[serde(default)]
        builtin_speaker_active: bool,
        #[serde(default)]
        barge_in_paused_builtin_speaker: bool,
    },
    Usage(Box<crate::metrics::UsageReport>),
    Memories {
        items: Vec<crate::ledger::MemoryItem>,
    },
    MemoryItem(crate::ledger::MemoryItem),
    Routines {
        routines: Vec<crate::memory::VoiceRoutine>,
    },
    Timers {
        timers: Vec<crate::memory::ActiveTimer>,
    },
    BrainStatus {
        provider: String,
        model: String,
        label: String,
        configured: bool,
        #[serde(default)]
        options: Vec<crate::ui_state::UiBrainOption>,
    },
    GlowStatus {
        mode: GlowMode,
    },
    ModeStatus {
        mode: RuntimeMode,
        label: String,
        local_available: bool,
        cloud_live_available: bool,
        /// Work started before switching to Local may still use a remote service.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        continuing_jobs: Vec<String>,
    },
}

/// Maximum single IPC frame size (4 MiB) to defend against unbounded reads.
const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum number of concurrent in-flight IPC client connections handled by [`IpcServer`].
pub const MAX_CONCURRENT_IPC_CONNECTIONS: usize = 64;

/// Server-side deadline for reading a single newline-delimited IPC request frame.
const SERVER_READ_TIMEOUT: Duration = Duration::from_secs(10);

/// Server-side deadline for writing and flushing a single IPC response frame.
const SERVER_WRITE_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Debug, Clone, Copy)]
struct ServerLimits {
    max_concurrent_connections: usize,
    read_timeout: Duration,
    write_timeout: Duration,
}

impl Default for ServerLimits {
    fn default() -> Self {
        Self {
            max_concurrent_connections: MAX_CONCURRENT_IPC_CONNECTIONS,
            read_timeout: SERVER_READ_TIMEOUT,
            write_timeout: SERVER_WRITE_TIMEOUT,
        }
    }
}

#[derive(Debug, Error)]
pub enum IpcError {
    #[error("orcad is already listening on {0}")]
    AlreadyRunning(PathBuf),
    #[error("failed to connect to orcad at {path}: {source}")]
    Connect {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("IPC timed out after {0:?}")]
    Timeout(Duration),
    #[error("IPC connection closed before response")]
    Closed,
    #[error("IPC message exceeded maximum frame size")]
    FrameTooLarge,
    #[error("IPC JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("IPC I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Typed Unix domain socket IPC client for communicating with `orcad`.
#[derive(Debug, Clone)]
pub struct IpcClient {
    socket_path: PathBuf,
    default_timeout: Duration,
}

impl IpcClient {
    /// Default per-request I/O timeout used by [`Self::new`].
    pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(5);

    /// Creates a new IPC client targeting `socket_path` with [`Self::DEFAULT_TIMEOUT`].
    pub fn new(socket_path: impl Into<PathBuf>) -> Self {
        Self {
            socket_path: socket_path.into(),
            default_timeout: Self::DEFAULT_TIMEOUT,
        }
    }

    /// Overrides the default per-request I/O timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.default_timeout = timeout;
        self
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Sends `req` using the client's default timeout, automatically injecting
    /// `"protocol_version": IPC_PROTOCOL_VERSION` on the wire.
    pub async fn send(&self, req: &IpcRequest) -> Result<IpcResponse, IpcError> {
        send_request(&self.socket_path, req, self.default_timeout).await
    }

    /// Sends `req` with an explicit per-request timeout, automatically injecting
    /// `"protocol_version": IPC_PROTOCOL_VERSION` on the wire.
    pub async fn send_with_timeout(
        &self,
        req: &IpcRequest,
        io_timeout: Duration,
    ) -> Result<IpcResponse, IpcError> {
        send_request(&self.socket_path, req, io_timeout).await
    }
}

/// Serializes an [`IpcRequest`] into a newline-delimited wire frame with
/// `"protocol_version": IPC_PROTOCOL_VERSION` injected into the JSON object,
/// preserving the exact `"cmd": "..."` wire shape.
fn encode_wire_request(req: &IpcRequest) -> Result<Vec<u8>, IpcError> {
    let mut value = serde_json::to_value(req)?;
    if let Some(obj) = value.as_object_mut() {
        obj.insert(
            "protocol_version".to_string(),
            serde_json::Value::from(IPC_PROTOCOL_VERSION),
        );
    }
    let mut payload = serde_json::to_vec(&value)?;
    payload.push(b'\n');
    Ok(payload)
}

/// Validates optional `"protocol_version"` on an incoming JSON request line and
/// deserializes it into [`IpcRequest`].
///
/// - Omitting `"protocol_version"` defaults to version `1` for backward compatibility.
/// - Version `0` or any version `> IPC_PROTOCOL_VERSION` is rejected before invoking
///   the handler or deserializing command fields.
fn decode_wire_request(line: &str) -> Result<IpcRequest, String> {
    let mut value: serde_json::Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(err) => {
            return Err(format!("invalid IPC request: {err}"));
        }
    };

    if let Some(obj) = value.as_object_mut() {
        if let Some(raw_ver) = obj.remove("protocol_version") {
            match raw_ver.as_u64() {
                Some(v) if v == 0 || v > u64::from(IPC_PROTOCOL_VERSION) => {
                    return Err(format!(
                        "unsupported IPC protocol_version {v} (daemon supports <= {IPC_PROTOCOL_VERSION})"
                    ));
                }
                Some(_) => {}
                None => {
                    return Err(format!(
                        "invalid IPC request: protocol_version must be an integer in 1..={IPC_PROTOCOL_VERSION}"
                    ));
                }
            }
        }
    }

    serde_json::from_value::<IpcRequest>(value).map_err(|err| format!("invalid IPC request: {err}"))
}

/// Sends a single newline-delimited JSON request to `orcad` over its Unix domain socket,
/// automatically injecting `"protocol_version": IPC_PROTOCOL_VERSION` on the wire.
pub async fn send_request(
    socket_path: &Path,
    req: &IpcRequest,
    io_timeout: Duration,
) -> Result<IpcResponse, IpcError> {
    let mut stream = timeout(Duration::from_secs(2), UnixStream::connect(socket_path))
        .await
        .map_err(|_| IpcError::Timeout(Duration::from_secs(2)))?
        .map_err(|source| IpcError::Connect {
            path: socket_path.to_path_buf(),
            source,
        })?;

    let payload = encode_wire_request(req)?;

    timeout(io_timeout, async {
        stream.write_all(&payload).await?;
        stream.flush().await?;

        let mut reader = BufReader::new(stream);
        let line = read_bounded_line(&mut reader, MAX_LINE_BYTES).await?;
        let resp: IpcResponse = serde_json::from_str(&line)?;
        Ok(resp)
    })
    .await
    .map_err(|_| IpcError::Timeout(io_timeout))?
}

/// Unix domain socket IPC server for `orcad`.
pub struct IpcServer {
    listener: UnixListener,
    socket_path: PathBuf,
    owner_uid: u32,
}

impl IpcServer {
    /// Binds a Unix domain socket at `socket_path` with `0600` owner-only permissions.
    /// Safely removes a stale socket file if no daemon is listening on it.
    pub async fn bind(socket_path: &Path) -> Result<Self, IpcError> {
        if let Some(parent) = socket_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        if socket_path.exists() {
            match UnixStream::connect(socket_path).await {
                Ok(_) => return Err(IpcError::AlreadyRunning(socket_path.to_path_buf())),
                Err(_) => {
                    let _ = std::fs::remove_file(socket_path);
                }
            }
        }

        let listener = UnixListener::bind(socket_path)?;
        std::fs::set_permissions(socket_path, std::fs::Permissions::from_mode(0o600))?;
        let owner_uid = std::fs::metadata(socket_path)?.uid();

        Ok(Self {
            listener,
            socket_path: socket_path.to_path_buf(),
            owner_uid,
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Runs the accept loop until `shutdown` is cancelled, dispatching each client request
    /// concurrently via `handler` with bounded concurrency ([`MAX_CONCURRENT_IPC_CONNECTIONS`])
    /// and per-connection read/write deadlines.
    pub async fn serve<F, Fut>(
        self,
        shutdown: CancellationToken,
        handler: F,
    ) -> Result<(), IpcError>
    where
        F: Fn(IpcRequest) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = IpcResponse> + Send + 'static,
    {
        let limits = ServerLimits::default();
        let semaphore = Arc::new(Semaphore::new(limits.max_concurrent_connections));
        self.serve_with_semaphore(
            shutdown,
            limits.read_timeout,
            limits.write_timeout,
            semaphore,
            handler,
        )
        .await
    }

    async fn serve_with_semaphore<F, Fut>(
        self,
        shutdown: CancellationToken,
        read_timeout: Duration,
        write_timeout: Duration,
        semaphore: Arc<Semaphore>,
        handler: F,
    ) -> Result<(), IpcError>
    where
        F: Fn(IpcRequest) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = IpcResponse> + Send + 'static,
    {
        let handler = Arc::new(handler);
        let expected_uid = self.owner_uid;

        loop {
            let permit = tokio::select! {
                biased;
                _ = shutdown.cancelled() => {
                    debug!(socket = %self.socket_path.display(), "IPC server shutting down");
                    break;
                }
                permit = Arc::clone(&semaphore).acquire_owned() => match permit {
                    Ok(p) => p,
                    Err(_) => break,
                },
            };

            tokio::select! {
                biased;
                _ = shutdown.cancelled() => {
                    drop(permit);
                    debug!(socket = %self.socket_path.display(), "IPC server shutting down");
                    break;
                }
                accept_res = self.listener.accept() => {
                    match accept_res {
                        Ok((stream, _addr)) => {
                            let h = Arc::clone(&handler);
                            let conn_shutdown = shutdown.clone();
                            tokio::spawn(async move {
                                let _permit = permit;
                                if let Err(err) = handle_connection(
                                    stream,
                                    expected_uid,
                                    h,
                                    conn_shutdown,
                                    read_timeout,
                                    write_timeout,
                                )
                                .await
                                {
                                    warn!(error = %err, "IPC client connection failed");
                                }
                            });
                        }
                        Err(err) => {
                            drop(permit);
                            warn!(error = %err, "IPC accept error");
                        }
                    }
                }
            }
        }

        let _ = std::fs::remove_file(&self.socket_path);
        Ok(())
    }
}

impl Drop for IpcServer {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

async fn handle_connection<F, Fut>(
    mut stream: UnixStream,
    expected_uid: u32,
    handler: Arc<F>,
    shutdown: CancellationToken,
    read_timeout: Duration,
    write_timeout: Duration,
) -> Result<(), IpcError>
where
    F: Fn(IpcRequest) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = IpcResponse> + Send + 'static,
{
    let peer = stream.peer_cred()?;
    if peer.uid() != expected_uid {
        warn!(
            peer_uid = peer.uid(),
            expected_uid, "Rejected IPC client with mismatched SO_PEERCRED UID"
        );
        return Ok(());
    }
    let (read_half, mut write_half) = stream.split();
    let mut reader = BufReader::new(read_half);

    let line = tokio::select! {
        biased;
        _ = shutdown.cancelled() => return Ok(()),
        res = timeout(read_timeout, read_bounded_line(&mut reader, MAX_LINE_BYTES)) => {
            match res {
                Ok(Ok(line)) => line,
                Ok(Err(IpcError::Closed)) => return Ok(()),
                Ok(Err(err)) => return Err(err),
                Err(_) => return Err(IpcError::Timeout(read_timeout)),
            }
        }
    };

    let response = match decode_wire_request(&line) {
        Ok(req) => handler(req).await,
        Err(message) => IpcResponse::Error { message },
    };

    let mut out = serde_json::to_vec(&response)?;
    out.push(b'\n');
    tokio::select! {
        biased;
        _ = shutdown.cancelled() => Ok(()),
        res = timeout(write_timeout, async {
            write_half.write_all(&out).await?;
            write_half.flush().await
        }) => match res {
            Ok(Ok(())) => Ok(()),
            Ok(Err(err)) => Err(IpcError::Io(err)),
            Err(_) => Err(IpcError::Timeout(write_timeout)),
        },
    }
}

async fn read_bounded_line<R: AsyncBufReadExt + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<String, IpcError> {
    let mut buf = Vec::with_capacity(256);
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            if buf.is_empty() {
                return Err(IpcError::Closed);
            }
            break;
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            if buf.len() + pos > max_bytes {
                return Err(IpcError::FrameTooLarge);
            }
            buf.extend_from_slice(&available[..pos]);
            reader.consume(pos + 1);
            break;
        } else {
            if buf.len() + available.len() > max_bytes {
                return Err(IpcError::FrameTooLarge);
            }
            buf.extend_from_slice(available);
            let len = available.len();
            reader.consume(len);
        }
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    String::from_utf8(buf)
        .map_err(|e| IpcError::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, e)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::FileKind;
    use crate::ledger::{HarnessUsageRow, ModelTokenUsage, ReflexCandidate};
    use crate::metrics::{StagePercentiles, UsageReport};
    use crate::types::{
        BrainProviderKind, BrowserBadgesAction, JobEffort, JobMode, JobStatus, JobSummary,
        UsageTimeframe, WakeAction,
    };
    use std::io::Cursor;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant;

    fn temp_socket_path(label: &str) -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("orca-ipc-{label}-{}", uuid::Uuid::new_v4()));
        let sock = dir.join("orca.sock");
        (dir, sock)
    }

    fn sample_daemon_status(brain_provider: Option<&str>) -> DaemonStatus {
        DaemonStatus {
            protocol_version: IPC_PROTOCOL_VERSION,
            running: true,
            pid: 4242,
            uptime_secs: 360,
            session_id: "sess-test-01".to_string(),
            ptt_active: false,
            request_active: false,
            speaking: false,
            wake_enabled: true,
            wake_available: true,
            wake_status_note: Some("ready".to_string()),
            tts_engine: "kokoro".to_string(),
            brain_provider: brain_provider.map(ToString::to_string),
            brain_model: Some("claude-haiku-5-5".to_string()),
            brain_configured: Some(true),
            gemini_model: "claude-haiku-5-5".to_string(),
            gemini_configured: true,
            turns_this_session: 7,
            active_jobs: 1,
            active_thread_turns: 3,
            browser_connected: true,
            conversation_mode: false,
            duplex_barge_in_armed: false,
            awaiting_followup: false,
            embeddings_available: true,
            embeddings_loaded: false,
            embeddings_vectors_total: 128,
            runtime_mode: RuntimeMode::Hybrid,
            automatic_memory: Some(crate::types::LocalMemoryScope::Off),
            asr_backend: Some("onnx".to_string()),
            asr_onnx_installed: true,
            asr_onnx_loaded: false,
        }
    }

    fn sample_job_summary(id: &str, status: JobStatus) -> JobSummary {
        JobSummary {
            id: id.to_string(),
            harness: "claude".to_string(),
            conversation_id: Some("conv-01".to_string()),
            title: "Audit IPC tests".to_string(),
            goal: "Expand IPC test coverage".to_string(),
            workdir: "~/Work/orca".to_string(),
            mode: JobMode::Plan,
            effort: JobEffort::Medium,
            status,
            current_step: Some("Running unit tests".to_string()),
            summary: Some("All checks passed".to_string()),
            error_text: None,
            created_at_utc: "2026-12-01T10:00:00Z".to_string(),
            started_at_utc: Some("2026-12-01T10:00:01Z".to_string()),
            finished_at_utc: (status == JobStatus::Completed)
                .then(|| "2026-12-01T10:00:12Z".to_string()),
            duration_ms: (status == JobStatus::Completed).then_some(11_000),
            worktree_state: Some("none".to_string()),
            diff_stat: None,
        }
    }

    fn sample_usage_report(window_days: Option<u32>) -> UsageReport {
        UsageReport {
            window_label: match window_days {
                Some(7) => "Last 7 days".to_string(),
                Some(30) => "Last 30 days".to_string(),
                Some(d) => format!("Last {d} days"),
                None => "All time".to_string(),
            },
            window_days,
            total_turns: 20,
            local_turns: 12,
            decision_turns: 3,
            cloud_turns: 5,
            error_turns: 0,
            cancelled_turns: 1,
            bad_feedback_turns: 0,
            barge_in_interrupted_turns: 1,
            local_pct: 60,
            prompt_tokens: 12_500,
            completion_tokens: 940,
            decision_calls: 3,
            web_search_calls: 1,
            screen_inspect_calls: 0,
            crash_triage_calls: 0,
            est_cost_usd: 0.0042,
            cost_note: None,
            stage_asr: StagePercentiles {
                count: 20,
                p50_ms: Some(180),
                p95_ms: Some(310),
            },
            stage_route: StagePercentiles {
                count: 20,
                p50_ms: Some(12),
                p95_ms: Some(420),
            },
            stage_exec: StagePercentiles {
                count: 18,
                p50_ms: Some(15),
                p95_ms: Some(55),
            },
            stage_ttfa: StagePercentiles {
                count: 20,
                p50_ms: Some(260),
                p95_ms: Some(680),
            },
            stage_total: StagePercentiles {
                count: 20,
                p50_ms: Some(410),
                p95_ms: Some(920),
            },
            stage_decision: StagePercentiles {
                count: 3,
                p50_ms: Some(95),
                p95_ms: Some(140),
            },
            top_tools: vec![
                ("volume_adjust".to_string(), 6),
                ("file_find".to_string(), 4),
            ],
            tokens_by_model: vec![ModelTokenUsage {
                model_id: "claude-haiku-5-5".to_string(),
                prompt_tokens: 12_500,
                completion_tokens: 940,
                cache_read_tokens: 8_000,
                cache_creation_tokens: 1_200,
                web_search_requests: 1,
            }],
            jobs_by_harness: vec![HarnessUsageRow {
                harness: "claude".to_string(),
                total_jobs: 2,
                completed_jobs: 2,
                failed_jobs: 0,
                cancelled_jobs: 0,
                active_jobs: 0,
                total_duration_ms: 14_500,
            }],
            reflex_candidates: vec![ReflexCandidate {
                phrase: "dim the display".to_string(),
                count: 4,
                avg_latency_ms: 510,
                top_tool: Some("brightness_adjust".to_string()),
            }],
        }
    }

    #[tokio::test]
    async fn round_trip_ipc_and_permissions() {
        let dir = std::env::temp_dir().join(format!("orca-ipc-{}", uuid::Uuid::new_v4()));
        let sock = dir.join("orca.sock");

        let server = IpcServer::bind(&sock).await.unwrap();
        let mode = std::fs::metadata(&sock).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        let shutdown = CancellationToken::new();
        let shutdown_srv = shutdown.clone();
        let task = tokio::spawn(async move {
            server
                .serve(shutdown_srv, |req| async move {
                    match req {
                        IpcRequest::PttStart => IpcResponse::Ok {
                            message: "recording".to_string(),
                        },
                        IpcRequest::PttToggle => IpcResponse::Ok {
                            message: "toggled".to_string(),
                        },
                        IpcRequest::Wake { action } => IpcResponse::Ok {
                            message: format!("wake:{action:?}"),
                        },
                        IpcRequest::JobList { .. } => IpcResponse::Jobs {
                            active: Vec::new(),
                            recent: Vec::new(),
                        },
                        IpcRequest::JobRun {
                            goal, mode, effort, ..
                        } => IpcResponse::Ok {
                            message: format!("job:{}:{}:{}", mode.as_str(), effort.as_str(), goal),
                        },
                        IpcRequest::UiAction {
                            surface_id,
                            action_id,
                            nonce,
                        } => IpcResponse::Ok {
                            message: format!("ui:{surface_id}:{action_id}:{}", nonce.len()),
                        },
                        IpcRequest::JobApply { job_id } => IpcResponse::Ok {
                            message: format!("apply:{}", job_id.unwrap_or_default()),
                        },
                        IpcRequest::JobDiscard { job_id } => IpcResponse::Ok {
                            message: format!("discard:{}", job_id.unwrap_or_default()),
                        },
                        IpcRequest::NotifyCrash {
                            pid, comm, signal, ..
                        } => IpcResponse::Ok {
                            message: format!("crash:{pid}:{comm}:{signal}"),
                        },
                        IpcRequest::ResetThread => IpcResponse::Ok {
                            message: "thread-reset".to_string(),
                        },
                        IpcRequest::SetConversationMode { enabled } => {
                            IpcResponse::ConversationMode {
                                conversation_mode: enabled.unwrap_or(true),
                                duplex_barge_in_armed: true,
                                aec_active: true,
                                vad_loaded: true,
                                builtin_speaker_active: false,
                                barge_in_paused_builtin_speaker: false,
                            }
                        }
                        IpcRequest::DuplexStatus => IpcResponse::ConversationMode {
                            conversation_mode: false,
                            duplex_barge_in_armed: false,
                            aec_active: false,
                            vad_loaded: true,
                            builtin_speaker_active: true,
                            barge_in_paused_builtin_speaker: true,
                        },
                        IpcRequest::Usage {
                            window_days,
                            timeframe,
                            publish_card,
                        } => IpcResponse::Ok {
                            message: format!(
                                "usage:{:?}:{publish_card}",
                                UsageTimeframe::resolve_window_days(window_days, timeframe)
                            ),
                        },
                        IpcRequest::MemoryList { query, limit } => IpcResponse::Ok {
                            message: format!("memlist:{query:?}:{limit}"),
                        },
                        IpcRequest::MemoryAdd {
                            content,
                            category,
                            pinned,
                        } => IpcResponse::Ok {
                            message: format!("memadd:{category:?}:{pinned}:{content}"),
                        },
                        IpcRequest::MemoryForget { id_or_query } => IpcResponse::Ok {
                            message: format!("memforget:{id_or_query}"),
                        },
                        IpcRequest::RoutineList => IpcResponse::Routines {
                            routines: Vec::new(),
                        },
                        IpcRequest::RoutineRun { name } => IpcResponse::Ok {
                            message: format!("routinerun:{name}"),
                        },
                        IpcRequest::TimerList => IpcResponse::Timers { timers: Vec::new() },
                        IpcRequest::TimerCancel { target } => IpcResponse::Ok {
                            message: format!("timercancel:{target:?}"),
                        },
                        _ => IpcResponse::Error {
                            message: "unhandled".to_string(),
                        },
                    }
                })
                .await
                .unwrap();
        });

        let start = Instant::now();
        let resp = send_request(&sock, &IpcRequest::PttStart, Duration::from_secs(2))
            .await
            .unwrap();
        let elapsed = start.elapsed();
        assert!(
            matches!(resp, IpcResponse::Ok { ref message } if message == "recording"),
            "unexpected resp: {resp:?}"
        );
        assert!(
            elapsed < Duration::from_millis(500),
            "IPC too slow: {elapsed:?}"
        );

        let resp2 = send_request(
            &sock,
            &IpcRequest::Wake {
                action: WakeAction::Toggle,
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(resp2, IpcResponse::Ok { ref message } if message == "wake:Toggle"));

        let resp3 = send_request(&sock, &IpcRequest::PttToggle, Duration::from_secs(2))
            .await
            .unwrap();
        assert!(matches!(resp3, IpcResponse::Ok { ref message } if message == "toggled"));

        let resp4 = send_request(
            &sock,
            &IpcRequest::JobRun {
                goal: "count rs files".to_string(),
                workdir: None,
                mode: JobMode::Plan,
                effort: JobEffort::Low,
                harness: None,
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(
            matches!(resp4, IpcResponse::Ok { ref message } if message == "job:plan:low:count rs files")
        );

        let resp5 = send_request(
            &sock,
            &IpcRequest::JobList { limit: 10 },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(
            matches!(resp5, IpcResponse::Jobs { ref active, ref recent } if active.is_empty() && recent.is_empty())
        );

        let resp6 = send_request(
            &sock,
            &IpcRequest::UiAction {
                surface_id: "approval_0123456789ab".to_string(),
                action_id: "deny".to_string(),
                nonce: "a".repeat(32),
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(
            matches!(resp6, IpcResponse::Ok { ref message } if message == "ui:approval_0123456789ab:deny:32")
        );

        let resp7 = send_request(
            &sock,
            &IpcRequest::JobApply {
                job_id: Some("job-1".to_string()),
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(resp7, IpcResponse::Ok { ref message } if message == "apply:job-1"));

        let resp8 = send_request(
            &sock,
            &IpcRequest::JobDiscard { job_id: None },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(resp8, IpcResponse::Ok { ref message } if message == "discard:"));

        let resp9 = send_request(
            &sock,
            &IpcRequest::NotifyCrash {
                pid: 4242,
                comm: "demo-app".to_string(),
                exe: "/usr/bin/demo-app".to_string(),
                signal: "SIGSEGV".to_string(),
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(
            matches!(resp9, IpcResponse::Ok { ref message } if message == "crash:4242:demo-app:SIGSEGV")
        );

        let resp10 = send_request(&sock, &IpcRequest::ResetThread, Duration::from_secs(2))
            .await
            .unwrap();
        assert!(matches!(resp10, IpcResponse::Ok { ref message } if message == "thread-reset"));

        let resp11 = send_request(
            &sock,
            &IpcRequest::SetConversationMode { enabled: None },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(
            resp11,
            IpcResponse::ConversationMode {
                conversation_mode: true,
                duplex_barge_in_armed: true,
                aec_active: true,
                vad_loaded: true,
                builtin_speaker_active: false,
                barge_in_paused_builtin_speaker: false,
            }
        ));

        let resp12 = send_request(&sock, &IpcRequest::DuplexStatus, Duration::from_secs(2))
            .await
            .unwrap();
        assert!(matches!(
            resp12,
            IpcResponse::ConversationMode {
                conversation_mode: false,
                duplex_barge_in_armed: false,
                aec_active: false,
                vad_loaded: true,
                builtin_speaker_active: true,
                barge_in_paused_builtin_speaker: true,
            }
        ));

        let resp_usage = send_request(
            &sock,
            &IpcRequest::Usage {
                window_days: Some(7),
                timeframe: Some(UsageTimeframe::Week),
                publish_card: true,
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(
            matches!(resp_usage, IpcResponse::Ok { ref message } if message == "usage:Some(7):true")
        );

        let resp_mem_add = send_request(
            &sock,
            &IpcRequest::MemoryAdd {
                content: "Prefer Rust over Python".to_string(),
                category: Some("preference".to_string()),
                pinned: true,
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(
            resp_mem_add,
            IpcResponse::Ok { ref message } if message == "memadd:Some(\"preference\"):true:Prefer Rust over Python"
        ));

        let resp_mem_list = send_request(
            &sock,
            &IpcRequest::MemoryList {
                query: Some("Rust".to_string()),
                limit: 20,
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(
            resp_mem_list,
            IpcResponse::Ok { ref message } if message == "memlist:Some(\"Rust\"):20"
        ));

        let resp_mem_forget = send_request(
            &sock,
            &IpcRequest::MemoryForget {
                id_or_query: "Rust".to_string(),
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(
            resp_mem_forget,
            IpcResponse::Ok { ref message } if message == "memforget:Rust"
        ));

        let resp_routines = send_request(&sock, &IpcRequest::RoutineList, Duration::from_secs(2))
            .await
            .unwrap();
        assert!(
            matches!(resp_routines, IpcResponse::Routines { ref routines } if routines.is_empty())
        );

        let resp_routine_run = send_request(
            &sock,
            &IpcRequest::RoutineRun {
                name: "focus_mode".to_string(),
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(
            resp_routine_run,
            IpcResponse::Ok { ref message } if message == "routinerun:focus_mode"
        ));

        let resp_timers = send_request(&sock, &IpcRequest::TimerList, Duration::from_secs(2))
            .await
            .unwrap();
        assert!(matches!(resp_timers, IpcResponse::Timers { ref timers } if timers.is_empty()));

        let resp_timer_cancel = send_request(
            &sock,
            &IpcRequest::TimerCancel {
                target: Some("all".to_string()),
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(
            resp_timer_cancel,
            IpcResponse::Ok { ref message } if message == "timercancel:Some(\"all\")"
        ));

        let dup = IpcServer::bind(&sock).await;
        assert!(matches!(dup, Err(IpcError::AlreadyRunning(_))));

        shutdown.cancel();
        task.await.unwrap();
        assert!(!sock.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn malformed_json_returns_clean_error_and_keeps_listener_healthy() {
        let (dir, sock) = temp_socket_path("malformed");
        let server = IpcServer::bind(&sock).await.unwrap();
        let handled = Arc::new(AtomicUsize::new(0));
        let handled_srv = Arc::clone(&handled);

        let shutdown = CancellationToken::new();
        let shutdown_srv = shutdown.clone();
        let task = tokio::spawn(async move {
            server
                .serve(shutdown_srv, move |req| {
                    let handled = Arc::clone(&handled_srv);
                    async move {
                        handled.fetch_add(1, Ordering::SeqCst);
                        match req {
                            IpcRequest::Status => {
                                IpcResponse::Status(sample_daemon_status(Some("anthropic")))
                            }
                            _ => IpcResponse::Ok {
                                message: "ok".to_string(),
                            },
                        }
                    }
                })
                .await
                .unwrap();
        });

        // 1. Syntactically invalid JSON, unknown command tag, and wrong top-level type
        //    must each receive a clean `IpcResponse::Error` without invoking the handler.
        let malformed_payloads: [&[u8]; 3] = [
            b"{not valid json\n",
            br#"{"cmd":"nonexistent_command"}"#,
            b"[]\n",
        ];
        for raw in malformed_payloads {
            let mut stream = UnixStream::connect(&sock).await.unwrap();
            stream.write_all(raw).await.unwrap();
            if !raw.ends_with(b"\n") {
                stream.write_all(b"\n").await.unwrap();
            }
            stream.flush().await.unwrap();

            let mut reader = BufReader::new(stream);
            let line = timeout(
                Duration::from_secs(2),
                read_bounded_line(&mut reader, MAX_LINE_BYTES),
            )
            .await
            .expect("server must respond promptly to malformed JSON")
            .expect("server must return an error JSON line");
            let resp: IpcResponse =
                serde_json::from_str(&line).expect("error response must be valid JSON");
            assert!(
                matches!(resp, IpcResponse::Error { ref message } if message.contains("invalid IPC request")),
                "expected clean invalid IPC request error, got: {resp:?}"
            );
        }

        // 2. Client connecting and closing immediately with 0 bytes must not crash or hang server.
        {
            let stream = UnixStream::connect(&sock).await.unwrap();
            drop(stream);
        }
        assert_eq!(
            handled.load(Ordering::SeqCst),
            0,
            "handler must never run for malformed or empty requests"
        );

        // 3. Listener remains completely healthy for subsequent valid requests.
        let status_resp = send_request(&sock, &IpcRequest::Status, Duration::from_secs(2))
            .await
            .expect("listener must still serve valid requests after malformed inputs");
        assert!(matches!(
            status_resp,
            IpcResponse::Status(ref st) if st.brain_provider.as_deref() == Some("anthropic")
        ));
        assert_eq!(handled.load(Ordering::SeqCst), 1);

        shutdown.cancel();
        task.await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn read_bounded_line_enforces_frame_limit_and_edge_cases() {
        // Exact boundary (with LF and with CRLF) succeeds.
        let exact = format!("{}\n", "a".repeat(64));
        let mut r_exact = BufReader::with_capacity(16, Cursor::new(exact.into_bytes()));
        let got = read_bounded_line(&mut r_exact, 64).await.unwrap();
        assert_eq!(got.len(), 64);

        let crlf = format!("{}\r\n", "b".repeat(31));
        let mut r_crlf = BufReader::with_capacity(8, Cursor::new(crlf.into_bytes()));
        let got_crlf = read_bounded_line(&mut r_crlf, 32).await.unwrap();
        assert_eq!(got_crlf, "b".repeat(31));

        // 1 byte over limit with trailing newline -> FrameTooLarge.
        let over_lf = format!("{}\n", "c".repeat(65));
        let mut r_over_lf = BufReader::with_capacity(16, Cursor::new(over_lf.into_bytes()));
        assert!(matches!(
            read_bounded_line(&mut r_over_lf, 64).await,
            Err(IpcError::FrameTooLarge)
        ));

        // Over limit without newline across multiple buffer fills -> FrameTooLarge.
        let over_no_lf = "d".repeat(128).into_bytes();
        let mut r_over_no_lf = BufReader::with_capacity(16, Cursor::new(over_no_lf));
        assert!(matches!(
            read_bounded_line(&mut r_over_no_lf, 64).await,
            Err(IpcError::FrameTooLarge)
        ));

        // Empty EOF -> Closed.
        let mut r_empty = BufReader::new(Cursor::new(Vec::<u8>::new()));
        assert!(matches!(
            read_bounded_line(&mut r_empty, 64).await,
            Err(IpcError::Closed)
        ));

        // Invalid UTF-8 -> Io(InvalidData).
        let mut r_utf8 = BufReader::new(Cursor::new(vec![0xff, 0xfe, b'\n']));
        assert!(matches!(
            read_bounded_line(&mut r_utf8, 64).await,
            Err(IpcError::Io(ref err)) if err.kind() == std::io::ErrorKind::InvalidData
        ));
    }

    #[tokio::test]
    async fn oversized_frames_rejected_cleanly_in_both_directions() {
        let (dir, sock) = temp_socket_path("oversized");
        let server = IpcServer::bind(&sock).await.unwrap();
        let handled = Arc::new(AtomicUsize::new(0));
        let handled_srv = Arc::clone(&handled);

        let shutdown = CancellationToken::new();
        let shutdown_srv = shutdown.clone();
        let task = tokio::spawn(async move {
            server
                .serve(shutdown_srv, move |req| {
                    let handled = Arc::clone(&handled_srv);
                    async move {
                        handled.fetch_add(1, Ordering::SeqCst);
                        match req {
                            IpcRequest::Ask { text, .. } if text == "send_oversized" => {
                                IpcResponse::Ok {
                                    message: "x".repeat(MAX_LINE_BYTES + 1024),
                                }
                            }
                            IpcRequest::Cancel => IpcResponse::Ok {
                                message: "cancelled".to_string(),
                            },
                            _ => IpcResponse::Ok {
                                message: "ok".to_string(),
                            },
                        }
                    }
                })
                .await
                .unwrap();
        });

        // 1. Oversized client request (> MAX_LINE_BYTES) is rejected before invoking handler.
        let sock_writer = sock.clone();
        let oversized_res = timeout(Duration::from_secs(3), async move {
            let mut stream = UnixStream::connect(&sock_writer).await.unwrap();
            let (read_half, mut write_half) = stream.split();
            let mut payload = vec![b'a'; MAX_LINE_BYTES + 1024];
            payload.push(b'\n');

            // Server drops the connection immediately once MAX_LINE_BYTES is exceeded, so
            // writing the remaining bytes may observe BrokenPipe/ConnectionReset; reading
            // must observe clean EOF with zero response bytes.
            let write_fut = async {
                let _ = write_half.write_all(&payload).await;
                let _ = write_half.shutdown().await;
            };
            let read_fut = async {
                let mut reader = BufReader::new(read_half);
                read_bounded_line(&mut reader, MAX_LINE_BYTES).await
            };
            let (_, read_res) = tokio::join!(write_fut, read_fut);
            read_res
        })
        .await
        .expect("oversized client frame test must not hang");
        assert!(
            matches!(oversized_res, Err(IpcError::Closed | IpcError::Io(_))),
            "expected server to close connection cleanly on oversized request, got: {oversized_res:?}"
        );
        assert_eq!(
            handled.load(Ordering::SeqCst),
            0,
            "handler must not be invoked for oversized request frames"
        );

        // Listener remains healthy immediately after rejecting the oversized client request.
        let healthy = send_request(&sock, &IpcRequest::Cancel, Duration::from_secs(2))
            .await
            .expect("server must accept requests after rejecting an oversized frame");
        assert!(matches!(healthy, IpcResponse::Ok { ref message } if message == "cancelled"));
        assert_eq!(handled.load(Ordering::SeqCst), 1);

        // 2. Oversized server response (> MAX_LINE_BYTES) is rejected by client with FrameTooLarge.
        let resp_err = send_request(
            &sock,
            &IpcRequest::Ask {
                text: "send_oversized".to_string(),
                speak: false,
            },
            Duration::from_secs(3),
        )
        .await
        .expect_err("oversized response frame must be rejected by send_request");
        assert!(
            matches!(resp_err, IpcError::FrameTooLarge),
            "expected IpcError::FrameTooLarge, got: {resp_err:?}"
        );

        // Listener still serves subsequent normal requests cleanly.
        let healthy2 = send_request(&sock, &IpcRequest::Cancel, Duration::from_secs(2))
            .await
            .unwrap();
        assert!(matches!(healthy2, IpcResponse::Ok { ref message } if message == "cancelled"));

        shutdown.cancel();
        task.await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn concurrent_client_requests_complete_without_interleaving() {
        let (dir, sock) = temp_socket_path("concurrent");
        let server = IpcServer::bind(&sock).await.unwrap();

        let shutdown = CancellationToken::new();
        let shutdown_srv = shutdown.clone();
        let task = tokio::spawn(async move {
            server
                .serve(shutdown_srv, |req| async move {
                    match req {
                        IpcRequest::Ask { text, speak } => {
                            let delay_ms = (text.len() % 5) as u64 * 3;
                            if delay_ms > 0 {
                                tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                            }
                            IpcResponse::Ok {
                                message: format!("echo:{speak}:{text}"),
                            }
                        }
                        IpcRequest::JobOpen { job_id } => {
                            tokio::time::sleep(Duration::from_millis(4)).await;
                            IpcResponse::Ok {
                                message: format!("open:{}", job_id.unwrap_or_default()),
                            }
                        }
                        IpcRequest::BrowserRun { goal } => {
                            tokio::time::sleep(Duration::from_millis(2)).await;
                            IpcResponse::BrowserRun {
                                status: "ok".to_string(),
                                summary: format!("ran:{goal}"),
                                steps: 2,
                                final_url: Some("https://example.com".to_string()),
                                approval_requested: false,
                                aborted_injection: false,
                            }
                        }
                        IpcRequest::UiAction {
                            surface_id,
                            action_id,
                            nonce,
                        } => IpcResponse::Ok {
                            message: format!("ui:{surface_id}:{action_id}:{nonce}"),
                        },
                        _ => IpcResponse::Error {
                            message: "unexpected".to_string(),
                        },
                    }
                })
                .await
                .unwrap();
        });

        const CLIENT_COUNT: usize = 32;
        let mut handles = Vec::with_capacity(CLIENT_COUNT);
        for idx in 0..CLIENT_COUNT {
            let sock_c = sock.clone();
            handles.push(tokio::spawn(async move {
                match idx % 4 {
                    0 => {
                        let text = format!("client-{idx}-{}", "z".repeat(16 + idx * 7));
                        let speak = idx % 8 == 0;
                        let resp = send_request(
                            &sock_c,
                            &IpcRequest::Ask {
                                text: text.clone(),
                                speak,
                            },
                            Duration::from_secs(3),
                        )
                        .await
                        .expect("concurrent Ask should succeed");
                        let expected = format!("echo:{speak}:{text}");
                        assert!(
                            matches!(resp, IpcResponse::Ok { ref message } if message == &expected),
                            "client {idx} saw interleaved/wrong Ask response: {resp:?}"
                        );
                    }
                    1 => {
                        let job_id = format!("job-conc-{idx}");
                        let resp = send_request(
                            &sock_c,
                            &IpcRequest::JobOpen {
                                job_id: Some(job_id.clone()),
                            },
                            Duration::from_secs(3),
                        )
                        .await
                        .expect("concurrent JobOpen should succeed");
                        let expected = format!("open:{job_id}");
                        assert!(
                            matches!(resp, IpcResponse::Ok { ref message } if message == &expected),
                            "client {idx} saw interleaved/wrong JobOpen response: {resp:?}"
                        );
                    }
                    2 => {
                        let goal = format!("inspect-tab-{idx}");
                        let resp = send_request(
                            &sock_c,
                            &IpcRequest::BrowserRun { goal: goal.clone() },
                            Duration::from_secs(3),
                        )
                        .await
                        .expect("concurrent BrowserRun should succeed");
                        let expected = format!("ran:{goal}");
                        assert!(
                            matches!(
                                resp,
                                IpcResponse::BrowserRun { ref status, ref summary, steps: 2, .. }
                                if status == "ok" && summary == &expected
                            ),
                            "client {idx} saw interleaved/wrong BrowserRun response: {resp:?}"
                        );
                    }
                    _ => {
                        let surface_id = format!("surf_{idx:02}");
                        let nonce = format!("nonce_{idx:02}_abcdef0123456789");
                        let resp = send_request(
                            &sock_c,
                            &IpcRequest::UiAction {
                                surface_id: surface_id.clone(),
                                action_id: "approve".to_string(),
                                nonce: nonce.clone(),
                            },
                            Duration::from_secs(3),
                        )
                        .await
                        .expect("concurrent UiAction should succeed");
                        let expected = format!("ui:{surface_id}:approve:{nonce}");
                        assert!(
                            matches!(resp, IpcResponse::Ok { ref message } if message == &expected),
                            "client {idx} saw interleaved/wrong UiAction response: {resp:?}"
                        );
                    }
                }
            }));
        }

        for handle in handles {
            handle.await.unwrap();
        }

        shutdown.cancel();
        task.await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn daemon_status_deserialization_backward_compatibility() {
        // Legacy DaemonStatus JSON emitted before `brain_provider` and newer optional fields existed.
        let legacy_json = r#"{
            "running": true,
            "pid": 12345,
            "uptime_secs": 90,
            "session_id": "sess-legacy",
            "ptt_active": false,
            "speaking": true,
            "wake_enabled": false,
            "wake_available": false,
            "wake_status_note": null,
            "tts_engine": "kokoro",
            "gemini_model": "gemini-3.5-flash-lite",
            "gemini_configured": true,
            "turns_this_session": 4
        }"#;

        let legacy: DaemonStatus =
            serde_json::from_str(legacy_json).expect("legacy DaemonStatus JSON must deserialize");
        assert_eq!(legacy.protocol_version, IPC_PROTOCOL_VERSION);
        assert!(legacy.running);
        assert_eq!(legacy.pid, 12345);
        assert_eq!(legacy.uptime_secs, 90);
        assert_eq!(legacy.session_id, "sess-legacy");
        assert!(legacy.speaking);
        assert_eq!(legacy.brain_provider, None);
        assert_eq!(legacy.brain_model, None);
        assert_eq!(legacy.brain_configured, None);
        assert_eq!(legacy.gemini_model, "gemini-3.5-flash-lite");
        assert!(legacy.gemini_configured);
        assert_eq!(legacy.effective_brain_model(), "gemini-3.5-flash-lite");
        assert!(legacy.effective_brain_configured());
        assert_eq!(legacy.turns_this_session, 4);
        assert_eq!(legacy.active_jobs, 0);
        assert_eq!(legacy.active_thread_turns, 0);
        assert!(!legacy.browser_connected);
        assert!(!legacy.conversation_mode);
        assert!(!legacy.duplex_barge_in_armed);
        assert!(!legacy.awaiting_followup);
        assert!(!legacy.embeddings_available);
        assert!(!legacy.embeddings_loaded);
        assert_eq!(legacy.embeddings_vectors_total, 0);

        // Legacy IPC Status envelope without `brain_provider` also deserializes cleanly.
        let legacy_envelope = r#"{
            "kind": "status",
            "running": true,
            "pid": 12345,
            "uptime_secs": 90,
            "session_id": "sess-legacy",
            "ptt_active": false,
            "speaking": false,
            "wake_enabled": false,
            "wake_available": false,
            "wake_status_note": null,
            "tts_engine": "kokoro",
            "gemini_model": "gemini-3.5-flash-lite",
            "gemini_configured": true,
            "turns_this_session": 4
        }"#;
        let parsed_resp: IpcResponse = serde_json::from_str(legacy_envelope)
            .expect("legacy IpcResponse::Status without brain_provider must deserialize");
        assert!(matches!(
            parsed_resp,
            IpcResponse::Status(ref st) if st.brain_provider.is_none() && st.pid == 12345
        ));

        // Explicit null `brain_provider` maps to `None`; populated value round-trips cleanly.
        let explicit_null = sample_daemon_status(None);
        let null_json = serde_json::to_string(&explicit_null).unwrap();
        let null_back: DaemonStatus = serde_json::from_str(&null_json).unwrap();
        assert_eq!(null_back, explicit_null);
        assert_eq!(null_back.brain_provider, None);

        let modern = sample_daemon_status(Some("openai_compatible"));
        let modern_json = serde_json::to_string(&modern).unwrap();
        let modern_back: DaemonStatus = serde_json::from_str(&modern_json).unwrap();
        assert_eq!(modern_back, modern);
        assert_eq!(
            modern_back.brain_provider.as_deref(),
            Some("openai_compatible")
        );
        assert_eq!(modern_back.brain_model.as_deref(), Some("claude-haiku-5-5"));
        assert_eq!(modern_back.brain_configured, Some(true));
        assert_eq!(modern_back.effective_brain_model(), "claude-haiku-5-5");
        assert!(modern_back.effective_brain_configured());
    }

    #[tokio::test]
    async fn ipc_request_and_response_variants_round_trip_serde_and_socket() {
        // 1. Direct JSON serde round-trips & wire defaults for key IpcRequest variants.
        let requests = [
            IpcRequest::Status,
            IpcRequest::Cancel,
            IpcRequest::JobOpen {
                job_id: Some("job-42".to_string()),
            },
            IpcRequest::JobOpen { job_id: None },
            IpcRequest::JobList { limit: 15 },
            IpcRequest::BrowserRun {
                goal: "open docs and read section one".to_string(),
            },
            IpcRequest::Usage {
                window_days: Some(30),
                timeframe: Some(UsageTimeframe::Month),
                publish_card: true,
            },
            IpcRequest::Usage {
                window_days: None,
                timeframe: None,
                publish_card: false,
            },
            IpcRequest::Usage {
                window_days: None,
                timeframe: Some(UsageTimeframe::Today),
                publish_card: false,
            },
            IpcRequest::UiAction {
                surface_id: "approval_a1b2c3d4e5f6".to_string(),
                action_id: "approve".to_string(),
                nonce: "0123456789abcdef0123456789abcdef".to_string(),
            },
        ];
        for req in &requests {
            let encoded = serde_json::to_string(req).expect("serialize IpcRequest");
            let decoded: IpcRequest =
                serde_json::from_str(&encoded).expect("deserialize IpcRequest");
            assert_eq!(&decoded, req, "IpcRequest serde mismatch for {encoded}");
        }

        // Verify omitted optional/default fields in minimal JSON frames.
        assert_eq!(
            serde_json::from_str::<IpcRequest>(r#"{"cmd":"job_open"}"#).unwrap(),
            IpcRequest::JobOpen { job_id: None }
        );
        assert_eq!(
            serde_json::from_str::<IpcRequest>(r#"{"cmd":"job_list"}"#).unwrap(),
            IpcRequest::JobList { limit: 20 }
        );
        assert_eq!(
            serde_json::from_str::<IpcRequest>(r#"{"cmd":"usage"}"#).unwrap(),
            IpcRequest::Usage {
                window_days: None,
                timeframe: None,
                publish_card: false,
            }
        );

        // 2. End-to-end Unix socket round-trips covering all 7 key request/response variants.
        let (dir, sock) = temp_socket_path("variants");
        let server = IpcServer::bind(&sock).await.unwrap();

        let expected_status = sample_daemon_status(Some("openai"));
        let expected_active_job = sample_job_summary("job-active-1", JobStatus::Running);
        let expected_recent_job = sample_job_summary("job-done-2", JobStatus::Completed);
        let expected_usage = sample_usage_report(Some(30));

        let status_srv = expected_status.clone();
        let active_srv = expected_active_job.clone();
        let recent_srv = expected_recent_job.clone();
        let usage_srv = expected_usage.clone();

        let shutdown = CancellationToken::new();
        let shutdown_srv = shutdown.clone();
        let task = tokio::spawn(async move {
            server
                .serve(shutdown_srv, move |req| {
                    let status_srv = status_srv.clone();
                    let active_srv = active_srv.clone();
                    let recent_srv = recent_srv.clone();
                    let usage_srv = usage_srv.clone();
                    async move {
                        match req {
                            IpcRequest::Status => IpcResponse::Status(status_srv),
                            IpcRequest::Cancel => IpcResponse::Ok {
                                message: "turn cancelled".to_string(),
                            },
                            IpcRequest::JobOpen { job_id } => IpcResponse::Ok {
                                message: format!(
                                    "opened:{}",
                                    job_id.as_deref().unwrap_or("latest")
                                ),
                            },
                            IpcRequest::JobList { limit } => {
                                assert_eq!(limit, 15);
                                IpcResponse::Jobs {
                                    active: vec![active_srv],
                                    recent: vec![recent_srv],
                                }
                            }
                            IpcRequest::BrowserRun { goal } => IpcResponse::BrowserRun {
                                status: "completed".to_string(),
                                summary: format!("finished: {goal}"),
                                steps: 3,
                                final_url: Some("https://docs.rs/tokio".to_string()),
                                approval_requested: false,
                                aborted_injection: false,
                            },
                            IpcRequest::Usage {
                                window_days,
                                timeframe,
                                publish_card,
                            } => {
                                assert_eq!(
                                    UsageTimeframe::resolve_window_days(window_days, timeframe),
                                    Some(30)
                                );
                                assert!(publish_card);
                                IpcResponse::Usage(Box::new(usage_srv))
                            }
                            IpcRequest::UiAction {
                                surface_id,
                                action_id,
                                nonce,
                            } => IpcResponse::Ok {
                                message: format!("action:{surface_id}:{action_id}:{nonce}"),
                            },
                            other => IpcResponse::Error {
                                message: format!("unexpected request: {other:?}"),
                            },
                        }
                    }
                })
                .await
                .unwrap();
        });

        let r_status = send_request(&sock, &IpcRequest::Status, Duration::from_secs(2))
            .await
            .unwrap();
        assert!(matches!(r_status, IpcResponse::Status(ref st) if st == &expected_status));

        let r_cancel = send_request(&sock, &IpcRequest::Cancel, Duration::from_secs(2))
            .await
            .unwrap();
        assert!(matches!(r_cancel, IpcResponse::Ok { ref message } if message == "turn cancelled"));

        let r_job_open = send_request(
            &sock,
            &IpcRequest::JobOpen {
                job_id: Some("job-42".to_string()),
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(
            matches!(r_job_open, IpcResponse::Ok { ref message } if message == "opened:job-42")
        );

        let r_job_open_latest = send_request(
            &sock,
            &IpcRequest::JobOpen { job_id: None },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(
            matches!(r_job_open_latest, IpcResponse::Ok { ref message } if message == "opened:latest")
        );

        let r_job_list = send_request(
            &sock,
            &IpcRequest::JobList { limit: 15 },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        match r_job_list {
            IpcResponse::Jobs { active, recent } => {
                assert_eq!(active, vec![expected_active_job]);
                assert_eq!(recent, vec![expected_recent_job]);
            }
            other => panic!("expected IpcResponse::Jobs, got {other:?}"),
        }

        let r_browser = send_request(
            &sock,
            &IpcRequest::BrowserRun {
                goal: "read tokio docs".to_string(),
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(
            r_browser,
            IpcResponse::BrowserRun {
                ref status,
                ref summary,
                steps: 3,
                ref final_url,
                approval_requested: false,
                aborted_injection: false,
            } if status == "completed"
                && summary == "finished: read tokio docs"
                && final_url.as_deref() == Some("https://docs.rs/tokio")
        ));

        let r_usage = send_request(
            &sock,
            &IpcRequest::Usage {
                window_days: Some(30),
                timeframe: Some(UsageTimeframe::Month),
                publish_card: true,
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        match r_usage {
            IpcResponse::Usage(report) => assert_eq!(*report, expected_usage),
            other => panic!("expected IpcResponse::Usage, got {other:?}"),
        }

        let r_ui = send_request(
            &sock,
            &IpcRequest::UiAction {
                surface_id: "approval_a1b2c3d4e5f6".to_string(),
                action_id: "approve".to_string(),
                nonce: "0123456789abcdef0123456789abcdef".to_string(),
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(
            r_ui,
            IpcResponse::Ok { ref message }
            if message == "action:approval_a1b2c3d4e5f6:approve:0123456789abcdef0123456789abcdef"
        ));

        shutdown.cancel();
        task.await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn stale_socket_recovered_and_missing_socket_returns_connect_error() {
        let (dir, sock) = temp_socket_path("stale");

        // Connecting to a missing socket returns IpcError::Connect cleanly.
        let missing_err = send_request(&sock, &IpcRequest::Status, Duration::from_secs(1))
            .await
            .expect_err("missing socket must return connect error");
        assert!(
            matches!(missing_err, IpcError::Connect { ref path, .. } if path == &sock),
            "expected IpcError::Connect for missing socket, got: {missing_err:?}"
        );

        // Leave a stale unbound Unix socket file on disk and confirm IpcServer::bind recovers it.
        std::fs::create_dir_all(&dir).unwrap();
        {
            let stale_listener = UnixListener::bind(&sock).unwrap();
            drop(stale_listener);
        }
        assert!(sock.exists(), "stale socket file should exist before bind");

        let server = IpcServer::bind(&sock)
            .await
            .expect("IpcServer::bind must cleanly replace a stale socket");
        assert_eq!(server.socket_path(), sock.as_path());
        let mode = std::fs::metadata(&sock).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        let shutdown = CancellationToken::new();
        let shutdown_srv = shutdown.clone();
        let task = tokio::spawn(async move {
            server
                .serve(shutdown_srv, |_| async {
                    IpcResponse::Ok {
                        message: "recovered".to_string(),
                    }
                })
                .await
                .unwrap();
        });

        let resp = send_request(&sock, &IpcRequest::Cancel, Duration::from_secs(2))
            .await
            .unwrap();
        assert!(matches!(resp, IpcResponse::Ok { ref message } if message == "recovered"));

        shutdown.cancel();
        task.await.unwrap();
        assert!(!sock.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn brain_and_glow_ipc_serde_and_socket_round_trip() {
        use crate::types::GlowMode;
        use crate::ui_state::UiBrainOption;

        // 1. Exact wire JSON format and serde round-trip for requests & responses.
        let reqs = [
            (IpcRequest::BrainStatus, r#"{"cmd":"brain_status"}"#),
            (
                IpcRequest::SetBrain {
                    provider: BrainProviderKind::Anthropic,
                    model: "claude-haiku-5-5".to_string(),
                },
                r#"{"cmd":"set_brain","provider":"anthropic","model":"claude-haiku-5-5"}"#,
            ),
            (IpcRequest::GlowStatus, r#"{"cmd":"glow_status"}"#),
            (
                IpcRequest::SetGlowMode {
                    mode: GlowMode::Edge,
                },
                r#"{"cmd":"set_glow_mode","mode":"edge"}"#,
            ),
        ];
        for (req, expected_json) in reqs {
            let encoded = serde_json::to_string(&req).unwrap();
            assert_eq!(encoded, expected_json);
            let decoded: IpcRequest = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, req);
        }

        let sample_opts = vec![
            UiBrainOption {
                provider: "gemini".to_string(),
                model: "gemini-3.5-flash-lite".to_string(),
                label: "Gemini 3.5 Flash-Lite".to_string(),
                short_label: "Gemini".to_string(),
                available: true,
            },
            UiBrainOption {
                provider: "anthropic".to_string(),
                model: "claude-haiku-5-5".to_string(),
                label: "Claude Haiku 5.5".to_string(),
                short_label: "Haiku 5.5".to_string(),
                available: true,
            },
        ];

        let brain_resp = IpcResponse::BrainStatus {
            provider: "anthropic".to_string(),
            model: "claude-haiku-5-5".to_string(),
            label: "Claude Haiku 5.5".to_string(),
            configured: true,
            options: sample_opts.clone(),
        };
        let brain_json = serde_json::to_string(&brain_resp).unwrap();
        let brain_decoded: IpcResponse = serde_json::from_str(&brain_json).unwrap();
        assert!(matches!(
            brain_decoded,
            IpcResponse::BrainStatus {
                ref provider,
                ref model,
                ref label,
                configured: true,
                ref options,
            } if provider == "anthropic"
                && model == "claude-haiku-5-5"
                && label == "Claude Haiku 5.5"
                && options == &sample_opts
        ));

        let glow_resp = IpcResponse::GlowStatus {
            mode: GlowMode::Off,
        };
        let glow_json = serde_json::to_string(&glow_resp).unwrap();
        assert_eq!(glow_json, r#"{"kind":"glow_status","mode":"off"}"#);
        let glow_decoded: IpcResponse = serde_json::from_str(&glow_json).unwrap();
        assert!(matches!(
            glow_decoded,
            IpcResponse::GlowStatus {
                mode: GlowMode::Off
            }
        ));

        // 2. Live Unix domain socket round-trip for BrainStatus, SetBrain, GlowStatus, SetGlowMode.
        let (dir, sock) = temp_socket_path("brain-glow");
        let server = IpcServer::bind(&sock).await.unwrap();
        let shutdown = CancellationToken::new();
        let shutdown_srv = shutdown.clone();
        let opts_srv = sample_opts.clone();
        let task = tokio::spawn(async move {
            server
                .serve(shutdown_srv, move |req| {
                    let opts = opts_srv.clone();
                    async move {
                        match req {
                            IpcRequest::BrainStatus => IpcResponse::BrainStatus {
                                provider: "gemini".to_string(),
                                model: "gemini-3.5-flash-lite".to_string(),
                                label: "Gemini 3.5 Flash-Lite".to_string(),
                                configured: true,
                                options: opts,
                            },
                            IpcRequest::SetBrain { provider, model } => {
                                if provider == BrainProviderKind::Openai {
                                    IpcResponse::Error {
                                        message: "OpenAI API key missing".to_string(),
                                    }
                                } else {
                                    IpcResponse::BrainStatus {
                                        provider: provider.as_str().to_string(),
                                        model,
                                        label: "Claude Haiku 5.5".to_string(),
                                        configured: true,
                                        options: opts,
                                    }
                                }
                            }
                            IpcRequest::GlowStatus => IpcResponse::GlowStatus {
                                mode: GlowMode::Pill,
                            },
                            IpcRequest::SetGlowMode { mode } => IpcResponse::GlowStatus { mode },
                            _ => IpcResponse::Error {
                                message: "unexpected".to_string(),
                            },
                        }
                    }
                })
                .await
                .unwrap();
        });

        let r1 = send_request(&sock, &IpcRequest::BrainStatus, Duration::from_secs(2))
            .await
            .unwrap();
        assert!(matches!(
            r1,
            IpcResponse::BrainStatus {
                ref provider,
                ref model,
                configured: true,
                ref options,
                ..
            } if provider == "gemini" && model == "gemini-3.5-flash-lite" && options.len() == 2
        ));

        let r2 = send_request(
            &sock,
            &IpcRequest::SetBrain {
                provider: BrainProviderKind::Anthropic,
                model: "claude-haiku-5-5".to_string(),
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(
            r2,
            IpcResponse::BrainStatus {
                ref provider,
                ref model,
                ref label,
                configured: true,
                ..
            } if provider == "anthropic"
                && model == "claude-haiku-5-5"
                && label == "Claude Haiku 5.5"
        ));

        let r_err = send_request(
            &sock,
            &IpcRequest::SetBrain {
                provider: BrainProviderKind::Openai,
                model: "gpt-6-luna".to_string(),
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(
            r_err,
            IpcResponse::Error { ref message } if message.contains("API key")
        ));

        let r3 = send_request(&sock, &IpcRequest::GlowStatus, Duration::from_secs(2))
            .await
            .unwrap();
        assert!(matches!(
            r3,
            IpcResponse::GlowStatus {
                mode: GlowMode::Pill
            }
        ));

        let r4 = send_request(
            &sock,
            &IpcRequest::SetGlowMode {
                mode: GlowMode::Edge,
            },
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert!(matches!(
            r4,
            IpcResponse::GlowStatus {
                mode: GlowMode::Edge
            }
        ));

        shutdown.cancel();
        task.await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    async fn send_raw_line(sock: &Path, raw: &str) -> IpcResponse {
        let mut stream = UnixStream::connect(sock).await.unwrap();
        stream.write_all(raw.as_bytes()).await.unwrap();
        if !raw.ends_with('\n') {
            stream.write_all(b"\n").await.unwrap();
        }
        stream.flush().await.unwrap();

        let mut reader = BufReader::new(stream);
        let line = timeout(
            Duration::from_secs(2),
            read_bounded_line(&mut reader, MAX_LINE_BYTES),
        )
        .await
        .expect("server must respond promptly")
        .expect("server must return a JSON response line");
        serde_json::from_str(&line).expect("response must be valid IpcResponse JSON")
    }

    #[tokio::test]
    async fn protocol_version_negotiation_and_rejection_keeps_listener_healthy() {
        // 1. Outgoing wire encoding injects `protocol_version: IPC_PROTOCOL_VERSION` while
        //    preserving the exact `"cmd": "..."` shape and compatibility with raw serde decode.
        let encoded_unit = encode_wire_request(&IpcRequest::Status).unwrap();
        assert_eq!(encoded_unit.last(), Some(&b'\n'));
        let unit_str = std::str::from_utf8(&encoded_unit).unwrap().trim();
        let unit_val: serde_json::Value = serde_json::from_str(unit_str).unwrap();
        assert_eq!(unit_val["cmd"], "status");
        assert_eq!(unit_val["protocol_version"], IPC_PROTOCOL_VERSION);
        assert_eq!(
            serde_json::from_str::<IpcRequest>(unit_str)
                .expect("raw serde_json must still accept wire payload with protocol_version"),
            IpcRequest::Status
        );

        let encoded_struct = encode_wire_request(&IpcRequest::Usage {
            window_days: None,
            timeframe: Some(UsageTimeframe::Week),
            publish_card: true,
        })
        .unwrap();
        let struct_str = std::str::from_utf8(&encoded_struct).unwrap().trim();
        let struct_val: serde_json::Value = serde_json::from_str(struct_str).unwrap();
        assert_eq!(struct_val["cmd"], "usage");
        assert_eq!(struct_val["timeframe"], "week");
        assert_eq!(struct_val["protocol_version"], IPC_PROTOCOL_VERSION);
        assert_eq!(
            serde_json::from_str::<IpcRequest>(struct_str).unwrap(),
            IpcRequest::Usage {
                window_days: None,
                timeframe: Some(UsageTimeframe::Week),
                publish_card: true,
            }
        );

        // 2. Live server protocol version checks over Unix domain socket.
        let (dir, sock) = temp_socket_path("proto-version");
        let server = IpcServer::bind(&sock).await.unwrap();
        let handled = Arc::new(AtomicUsize::new(0));
        let handled_srv = Arc::clone(&handled);

        let shutdown = CancellationToken::new();
        let shutdown_srv = shutdown.clone();
        let task = tokio::spawn(async move {
            server
                .serve(shutdown_srv, move |req| {
                    let handled = Arc::clone(&handled_srv);
                    async move {
                        handled.fetch_add(1, Ordering::SeqCst);
                        match req {
                            IpcRequest::Status => {
                                IpcResponse::Status(sample_daemon_status(Some("gemini")))
                            }
                            IpcRequest::Cancel => IpcResponse::Ok {
                                message: "cancelled".to_string(),
                            },
                            _ => IpcResponse::Ok {
                                message: "ok".to_string(),
                            },
                        }
                    }
                })
                .await
                .unwrap();
        });

        // Legacy client omitting `protocol_version` succeeds (v1 default).
        let r_legacy = send_raw_line(&sock, r#"{"cmd":"status"}"#).await;
        assert!(matches!(
            r_legacy,
            IpcResponse::Status(ref st) if st.protocol_version == IPC_PROTOCOL_VERSION
        ));
        assert_eq!(handled.load(Ordering::SeqCst), 1);

        // Explicit `protocol_version: 1` succeeds.
        let r_v1 = send_raw_line(&sock, r#"{"cmd":"cancel","protocol_version":1}"#).await;
        assert!(matches!(r_v1, IpcResponse::Ok { ref message } if message == "cancelled"));
        assert_eq!(handled.load(Ordering::SeqCst), 2);

        // Unsupported `protocol_version: 99`, `0`, and future `2` (even with unknown future cmd)
        // are rejected cleanly BEFORE invoking handler.
        let r_v99 = send_raw_line(&sock, r#"{"cmd":"status","protocol_version":99}"#).await;
        assert!(
            matches!(
                r_v99,
                IpcResponse::Error { ref message }
                if message == "unsupported IPC protocol_version 99 (daemon supports <= 1)"
            ),
            "unexpected v99 response: {r_v99:?}"
        );

        let r_v0 = send_raw_line(&sock, r#"{"cmd":"status","protocol_version":0}"#).await;
        assert!(
            matches!(
                r_v0,
                IpcResponse::Error { ref message }
                if message == "unsupported IPC protocol_version 0 (daemon supports <= 1)"
            ),
            "unexpected v0 response: {r_v0:?}"
        );

        let r_future_cmd =
            send_raw_line(&sock, r#"{"cmd":"future_v2_command","protocol_version":2}"#).await;
        assert!(
            matches!(
                r_future_cmd,
                IpcResponse::Error { ref message }
                if message == "unsupported IPC protocol_version 2 (daemon supports <= 1)"
            ),
            "expected version mismatch before command deserialization, got: {r_future_cmd:?}"
        );

        // Non-integer `protocol_version` values are also rejected cleanly before handler.
        for bad_raw in [
            r#"{"cmd":"status","protocol_version":"1"}"#,
            r#"{"cmd":"status","protocol_version":-1}"#,
            r#"{"cmd":"status","protocol_version":null}"#,
            r#"{"cmd":"status","protocol_version":true}"#,
        ] {
            let resp = send_raw_line(&sock, bad_raw).await;
            assert!(
                matches!(resp, IpcResponse::Error { ref message } if message.contains("invalid IPC request")),
                "expected invalid IPC request for {bad_raw}, got: {resp:?}"
            );
        }

        // Handler count must remain 2 — zero rejected frames reached the handler.
        assert_eq!(handled.load(Ordering::SeqCst), 2);

        // Listener remains completely healthy for typed `IpcClient` requests.
        let client = IpcClient::new(&sock).with_timeout(Duration::from_secs(2));
        assert_eq!(client.socket_path(), sock.as_path());
        let r_client = client.send(&IpcRequest::Status).await.unwrap();
        assert!(matches!(
            r_client,
            IpcResponse::Status(ref st) if st.protocol_version == IPC_PROTOCOL_VERSION
        ));
        assert_eq!(handled.load(Ordering::SeqCst), 3);

        shutdown.cancel();
        task.await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn typed_ipc_enums_round_trip_over_serde_and_live_socket() {
        // 1. Direct serde round-trips for all upgraded typed IPC enum variants.
        let typed_requests = [
            IpcRequest::Usage {
                window_days: None,
                timeframe: Some(UsageTimeframe::Today),
                publish_card: false,
            },
            IpcRequest::Usage {
                window_days: None,
                timeframe: Some(UsageTimeframe::Week),
                publish_card: true,
            },
            IpcRequest::Usage {
                window_days: None,
                timeframe: Some(UsageTimeframe::Month),
                publish_card: false,
            },
            IpcRequest::Usage {
                window_days: None,
                timeframe: Some(UsageTimeframe::All),
                publish_card: true,
            },
            IpcRequest::BrowserBadges {
                action: BrowserBadgesAction::Show,
                num: None,
            },
            IpcRequest::BrowserBadges {
                action: BrowserBadgesAction::Hide,
                num: None,
            },
            IpcRequest::BrowserBadges {
                action: BrowserBadgesAction::Click,
                num: Some(7),
            },
            IpcRequest::FilesFind {
                query: "budget".to_string(),
                kind: Some(FileKind::Document),
                folder: Some("Documents".to_string()),
                search_content: true,
                limit: Some(5),
                card: false,
            },
            IpcRequest::SetBrain {
                provider: BrainProviderKind::OpenaiCompatible,
                model: "local/qwen3:8b".to_string(),
            },
        ];

        for req in &typed_requests {
            let json = serde_json::to_string(req).expect("serialize typed IpcRequest");
            let decoded: IpcRequest =
                serde_json::from_str(&json).expect("deserialize typed IpcRequest");
            assert_eq!(&decoded, req, "round-trip mismatch for {json}");
        }

        // 2. Live Unix socket round-trips via `IpcClient` + legacy raw wire strings.
        let (dir, sock) = temp_socket_path("typed-enums");
        let server = IpcServer::bind(&sock).await.unwrap();
        let handled = Arc::new(AtomicUsize::new(0));
        let handled_srv = Arc::clone(&handled);

        let shutdown = CancellationToken::new();
        let shutdown_srv = shutdown.clone();
        let task = tokio::spawn(async move {
            server
                .serve(shutdown_srv, move |req| {
                    let handled = Arc::clone(&handled_srv);
                    async move {
                        handled.fetch_add(1, Ordering::SeqCst);
                        match req {
                            IpcRequest::Usage {
                                window_days,
                                timeframe,
                                publish_card,
                            } => {
                                let resolved =
                                    UsageTimeframe::resolve_window_days(window_days, timeframe);
                                IpcResponse::Ok {
                                    message: format!(
                                        "usage:tf={:?}:days={:?}:card={publish_card}",
                                        timeframe.map(UsageTimeframe::as_str),
                                        resolved
                                    ),
                                }
                            }
                            IpcRequest::BrowserBadges { action, num } => IpcResponse::Ok {
                                message: format!("badges:{}:{:?}", action.as_str(), num),
                            },
                            IpcRequest::FilesFind { query, kind, .. } => IpcResponse::Ok {
                                message: format!("files:{query}:{:?}", kind.map(FileKind::as_str)),
                            },
                            IpcRequest::SetBrain { provider, model } => IpcResponse::Ok {
                                message: format!("brain:{}:{model}", provider.as_str()),
                            },
                            other => IpcResponse::Error {
                                message: format!("unexpected: {other:?}"),
                            },
                        }
                    }
                })
                .await
                .unwrap();
        });

        let client = IpcClient::new(&sock);

        let r_today = client
            .send(&IpcRequest::Usage {
                window_days: None,
                timeframe: Some(UsageTimeframe::Today),
                publish_card: false,
            })
            .await
            .unwrap();
        assert!(matches!(
            r_today,
            IpcResponse::Ok { ref message } if message == "usage:tf=Some(\"today\"):days=Some(1):card=false"
        ));

        let r_week_raw = send_raw_line(
            &sock,
            r#"{"cmd":"usage","timeframe":"week","publish_card":true}"#,
        )
        .await;
        assert!(matches!(
            r_week_raw,
            IpcResponse::Ok { ref message } if message == "usage:tf=Some(\"week\"):days=Some(7):card=true"
        ));

        let r_legacy_usage = send_raw_line(
            &sock,
            r#"{"cmd":"usage","window_days":30,"publish_card":false}"#,
        )
        .await;
        assert!(matches!(
            r_legacy_usage,
            IpcResponse::Ok { ref message } if message == "usage:tf=None:days=Some(30):card=false"
        ));

        let r_badges = client
            .send(&IpcRequest::BrowserBadges {
                action: BrowserBadgesAction::Click,
                num: Some(12),
            })
            .await
            .unwrap();
        assert!(matches!(
            r_badges,
            IpcResponse::Ok { ref message } if message == "badges:click:Some(12)"
        ));

        let r_files = client
            .send(&IpcRequest::FilesFind {
                query: "notes".to_string(),
                kind: Some(FileKind::Document),
                folder: None,
                search_content: false,
                limit: None,
                card: false,
            })
            .await
            .unwrap();
        assert!(matches!(
            r_files,
            IpcResponse::Ok { ref message } if message == "files:notes:Some(\"document\")"
        ));

        let r_brain = client
            .send(&IpcRequest::SetBrain {
                provider: BrainProviderKind::Anthropic,
                model: "claude-haiku-5-5".to_string(),
            })
            .await
            .unwrap();
        assert!(matches!(
            r_brain,
            IpcResponse::Ok { ref message } if message == "brain:anthropic:claude-haiku-5-5"
        ));

        let count_before_invalid = handled.load(Ordering::SeqCst);
        assert_eq!(count_before_invalid, 6);

        // Invalid enum variants on wire are rejected cleanly before handler runs.
        let bad_cases = [
            (
                r#"{"cmd":"usage","timeframe":"century"}"#,
                "invalid IPC request",
            ),
            (
                r#"{"cmd":"browser_badges","action":"hover"}"#,
                "unknown badges action 'hover'",
            ),
            (
                r#"{"cmd":"set_brain","provider":"mystery","model":"x"}"#,
                "invalid brain provider 'mystery'",
            ),
            (
                r#"{"cmd":"files_find","query":"a","kind":"spreadsheet"}"#,
                "Invalid file kind 'spreadsheet'",
            ),
        ];
        for (raw, expected_substr) in bad_cases {
            let resp = send_raw_line(&sock, raw).await;
            assert!(
                matches!(resp, IpcResponse::Error { ref message } if message.contains(expected_substr)),
                "expected '{expected_substr}' for {raw}, got: {resp:?}"
            );
        }
        assert_eq!(
            handled.load(Ordering::SeqCst),
            count_before_invalid,
            "invalid typed enum frames must not invoke handler"
        );

        shutdown.cancel();
        task.await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn stalled_client_read_timeout_closes_cleanly_without_hanging_server() {
        use tokio::io::AsyncReadExt;

        let (dir, sock) = temp_socket_path("read-timeout");
        let server = IpcServer::bind(&sock).await.unwrap();
        let semaphore = Arc::new(Semaphore::new(4));
        let handled = Arc::new(AtomicUsize::new(0));
        let handled_srv = Arc::clone(&handled);
        let shutdown = CancellationToken::new();
        let shutdown_srv = shutdown.clone();
        let sem_srv = Arc::clone(&semaphore);

        let task = tokio::spawn(async move {
            server
                .serve_with_semaphore(
                    shutdown_srv,
                    Duration::from_millis(80),
                    Duration::from_millis(200),
                    sem_srv,
                    move |_req| {
                        let handled = Arc::clone(&handled_srv);
                        async move {
                            handled.fetch_add(1, Ordering::SeqCst);
                            IpcResponse::Ok {
                                message: "ok".to_string(),
                            }
                        }
                    },
                )
                .await
                .unwrap();
        });

        // Slowloris peer connects and writes an incomplete line with no '\n'.
        let mut stalled = UnixStream::connect(&sock).await.unwrap();
        stalled.write_all(b"{\"cmd\":\"status\"").await.unwrap();
        stalled.flush().await.unwrap();

        let start = Instant::now();
        let mut buf = [0u8; 64];
        let n = timeout(Duration::from_secs(1), stalled.read(&mut buf))
            .await
            .expect("stalled peer should be closed by server read timeout")
            .expect("read should return clean EOF");
        assert_eq!(n, 0, "expected clean EOF after server read timeout");
        assert!(
            start.elapsed() < Duration::from_millis(600),
            "read timeout took too long: {:?}",
            start.elapsed()
        );
        assert_eq!(handled.load(Ordering::SeqCst), 0);

        // Server remains healthy and serves normal requests immediately afterwards.
        let resp = IpcClient::new(&sock)
            .send(&IpcRequest::Status)
            .await
            .unwrap();
        assert!(matches!(resp, IpcResponse::Ok { ref message } if message == "ok"));
        assert_eq!(handled.load(Ordering::SeqCst), 1);

        shutdown.cancel();
        task.await.unwrap();
        let permit_deadline = Instant::now() + Duration::from_secs(1);
        while semaphore.available_permits() < 4 && Instant::now() < permit_deadline {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(semaphore.available_permits(), 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn shutdown_cancel_aborts_idle_connected_peer_promptly() {
        use tokio::io::AsyncReadExt;

        let (dir, sock) = temp_socket_path("shutdown-idle");
        let server = IpcServer::bind(&sock).await.unwrap();
        let semaphore = Arc::new(Semaphore::new(4));
        let shutdown = CancellationToken::new();
        let shutdown_srv = shutdown.clone();
        let sem_srv = Arc::clone(&semaphore);

        let task = tokio::spawn(async move {
            server
                .serve_with_semaphore(
                    shutdown_srv,
                    Duration::from_secs(30),
                    Duration::from_secs(30),
                    sem_srv,
                    |_req| async {
                        IpcResponse::Ok {
                            message: "ok".to_string(),
                        }
                    },
                )
                .await
                .unwrap();
        });

        let mut idle_peer = UnixStream::connect(&sock).await.unwrap();
        // Wait until the server has accepted `idle_peer` (holding 1 permit) and pre-acquired the
        // next accept-loop permit (`available_permits <= 2`).
        let deadline = Instant::now() + Duration::from_secs(1);
        while semaphore.available_permits() > 2 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(
            semaphore.available_permits() <= 2,
            "idle peer should be accepted before shutdown"
        );
        tokio::task::yield_now().await;

        let start = Instant::now();
        shutdown.cancel();

        let mut buf = [0u8; 64];
        let n = timeout(Duration::from_secs(1), idle_peer.read(&mut buf))
            .await
            .expect("shutdown should abort idle connected peer promptly")
            .expect("read should observe clean EOF");
        assert_eq!(n, 0, "expected EOF on shutdown cancellation");
        timeout(Duration::from_secs(1), task)
            .await
            .expect("IPC server accept loop should stop promptly")
            .unwrap();

        let permit_deadline = Instant::now() + Duration::from_secs(1);
        while semaphore.available_permits() < 4 && Instant::now() < permit_deadline {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(semaphore.available_permits(), 4);
        assert!(
            start.elapsed() < Duration::from_millis(600),
            "shutdown took too long: {:?}",
            start.elapsed()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn concurrency_semaphore_bounds_simultaneous_in_flight_connections() {
        use tokio::sync::watch;

        let (dir, sock) = temp_socket_path("concurrency-cap");
        let server = IpcServer::bind(&sock).await.unwrap();
        let semaphore = Arc::new(Semaphore::new(2));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_observed = Arc::new(AtomicUsize::new(0));
        let (release_tx, release_rx) = watch::channel(false);
        let shutdown = CancellationToken::new();

        let shutdown_srv = shutdown.clone();
        let sem_srv = Arc::clone(&semaphore);
        let in_flight_srv = Arc::clone(&in_flight);
        let max_obs_srv = Arc::clone(&max_observed);

        let task = tokio::spawn(async move {
            server
                .serve_with_semaphore(
                    shutdown_srv,
                    Duration::from_secs(5),
                    Duration::from_secs(5),
                    sem_srv,
                    move |_req| {
                        let in_flight = Arc::clone(&in_flight_srv);
                        let max_obs = Arc::clone(&max_obs_srv);
                        let mut rx = release_rx.clone();
                        async move {
                            let cur = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                            max_obs.fetch_max(cur, Ordering::SeqCst);
                            let _ = rx.wait_for(|&go| go).await;
                            in_flight.fetch_sub(1, Ordering::SeqCst);
                            IpcResponse::Ok {
                                message: "done".to_string(),
                            }
                        }
                    },
                )
                .await
                .unwrap();
        });

        let mut clients = Vec::new();
        for _ in 0..5 {
            let sock_c = sock.clone();
            clients.push(tokio::spawn(async move {
                IpcClient::new(&sock_c)
                    .with_timeout(Duration::from_secs(5))
                    .send(&IpcRequest::Status)
                    .await
            }));
        }

        let wait_deadline = Instant::now() + Duration::from_secs(2);
        while in_flight.load(Ordering::SeqCst) < 2 && Instant::now() < wait_deadline {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        // Let any excess connections attempt to enter the handler if unbounded.
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(in_flight.load(Ordering::SeqCst), 2);
        assert_eq!(max_observed.load(Ordering::SeqCst), 2);
        assert_eq!(semaphore.available_permits(), 0);

        let _ = release_tx.send(true);

        for h in clients {
            let resp = h.await.unwrap().expect("client request should succeed");
            assert!(matches!(resp, IpcResponse::Ok { ref message } if message == "done"));
        }
        assert_eq!(max_observed.load(Ordering::SeqCst), 2);
        assert_eq!(in_flight.load(Ordering::SeqCst), 0);

        shutdown.cancel();
        task.await.unwrap();
        let permit_deadline = Instant::now() + Duration::from_secs(1);
        while semaphore.available_permits() < 2 && Instant::now() < permit_deadline {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(semaphore.available_permits(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ipc_request_files_variants_json_roundtrip() {
        let cases = [
            IpcRequest::FilesFind {
                query: "tax return 2025".to_string(),
                kind: Some(crate::files::FileKind::Document),
                folder: Some("Documents".to_string()),
                search_content: true,
                limit: Some(15),
                card: true,
            },
            IpcRequest::FilesOpen {
                path: "/tmp/demo.pdf".to_string(),
                reveal: true,
            },
            IpcRequest::FilesPreview {
                path: "/tmp/notes.md".to_string(),
                card: true,
            },
            IpcRequest::FilesReindex,
            IpcRequest::FilesStats { card: false },
            IpcRequest::FilesStats { card: true },
        ];

        for req in cases {
            let encoded = serde_json::to_string(&req).expect("serialize IpcRequest");
            let decoded: IpcRequest =
                serde_json::from_str(&encoded).expect("deserialize IpcRequest");
            assert_eq!(decoded, req);
        }

        // Verify serde(default) optional fields deserialize cleanly when omitted.
        let minimal_find: IpcRequest =
            serde_json::from_str(r#"{"cmd":"files_find","query":"invoice"}"#)
                .expect("minimal files_find should deserialize");
        assert_eq!(
            minimal_find,
            IpcRequest::FilesFind {
                query: "invoice".to_string(),
                kind: None,
                folder: None,
                search_content: false,
                limit: None,
                card: false,
            }
        );

        let minimal_open: IpcRequest =
            serde_json::from_str(r#"{"cmd":"files_open","path":"/tmp/a.pdf"}"#)
                .expect("minimal files_open should deserialize");
        assert_eq!(
            minimal_open,
            IpcRequest::FilesOpen {
                path: "/tmp/a.pdf".to_string(),
                reveal: false,
            }
        );

        let minimal_preview: IpcRequest =
            serde_json::from_str(r#"{"cmd":"files_preview","path":"/tmp/a.pdf"}"#)
                .expect("minimal files_preview should deserialize");
        assert_eq!(
            minimal_preview,
            IpcRequest::FilesPreview {
                path: "/tmp/a.pdf".to_string(),
                card: false,
            }
        );

        let reindex: IpcRequest =
            serde_json::from_str(r#"{"cmd":"files_reindex"}"#).expect("files_reindex");
        assert_eq!(reindex, IpcRequest::FilesReindex);

        let stats_default: IpcRequest =
            serde_json::from_str(r#"{"cmd":"files_stats"}"#).expect("legacy files_stats");
        assert_eq!(stats_default, IpcRequest::FilesStats { card: false });

        let stats_card: IpcRequest = serde_json::from_str(r#"{"cmd":"files_stats","card":true}"#)
            .expect("files_stats with card");
        assert_eq!(stats_card, IpcRequest::FilesStats { card: true });
    }

    #[test]
    fn ipc_request_memory_recall_and_graph_json_roundtrip() {
        let cases = [
            IpcRequest::MemoryRecall {
                query: "pipewire echo cancellation".to_string(),
                include_turns: true,
                limit: Some(12),
            },
            IpcRequest::MemoryRecall {
                query: "tax return".to_string(),
                include_turns: false,
                limit: None,
            },
            IpcRequest::MemoryGraph {
                query: Some("orca".to_string()),
                limit: Some(25),
            },
            IpcRequest::MemoryGraph {
                query: None,
                limit: None,
            },
        ];

        for req in cases {
            let encoded = serde_json::to_string(&req).expect("serialize memory IpcRequest");
            let decoded: IpcRequest =
                serde_json::from_str(&encoded).expect("deserialize memory IpcRequest");
            assert_eq!(decoded, req);
        }

        // Verify serde(default) fields default cleanly when omitted.
        let minimal_recall: IpcRequest =
            serde_json::from_str(r#"{"cmd":"memory_recall","query":"hyprland"}"#)
                .expect("minimal memory_recall should deserialize");
        assert_eq!(
            minimal_recall,
            IpcRequest::MemoryRecall {
                query: "hyprland".to_string(),
                include_turns: false,
                limit: None,
            }
        );

        let minimal_graph: IpcRequest = serde_json::from_str(r#"{"cmd":"memory_graph"}"#)
            .expect("minimal memory_graph should deserialize");
        assert_eq!(
            minimal_graph,
            IpcRequest::MemoryGraph {
                query: None,
                limit: None,
            }
        );
    }

    #[test]
    fn ipc_request_wire_deserializers_and_protocol_version() {
        assert_eq!(IPC_PROTOCOL_VERSION, 1);

        // BrowserBadgesAction case-insensitive IPC decode.
        for act in [
            BrowserBadgesAction::Show,
            BrowserBadgesAction::Hide,
            BrowserBadgesAction::Click,
        ] {
            let req = IpcRequest::BrowserBadges {
                action: act,
                num: (act == BrowserBadgesAction::Click).then_some(4),
            };
            let json = serde_json::to_string(&req).unwrap();
            let decoded: IpcRequest = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, req);
        }
        let upper_badges: IpcRequest =
            serde_json::from_str(r#"{"cmd":"browser_badges","action":" SHOW "}"#).unwrap();
        assert_eq!(
            upper_badges,
            IpcRequest::BrowserBadges {
                action: BrowserBadgesAction::Show,
                num: None,
            }
        );
        let bad_badges =
            serde_json::from_str::<IpcRequest>(r#"{"cmd":"browser_badges","action":"hover"}"#);
        assert!(bad_badges
            .unwrap_err()
            .to_string()
            .contains("unknown badges action 'hover'"));

        // SetBrain uses typed BrainProviderKind while preserving exact wire JSON & friendly error.
        let set_brain: IpcRequest = serde_json::from_str(
            r#"{"cmd":"set_brain","provider":" ANTHROPIC ","model":"claude-haiku-5-5"}"#,
        )
        .unwrap();
        assert_eq!(
            set_brain,
            IpcRequest::SetBrain {
                provider: BrainProviderKind::Anthropic,
                model: "claude-haiku-5-5".to_string(),
            }
        );
        let bad_brain = serde_json::from_str::<IpcRequest>(
            r#"{"cmd":"set_brain","provider":"bogus","model":"x"}"#,
        );
        assert!(bad_brain
            .unwrap_err()
            .to_string()
            .contains("invalid brain provider 'bogus'"));

        // FilesFind kind accepts canonical names, aliases, blank -> None, and rejects invalid values cleanly.
        let alias_find: IpcRequest =
            serde_json::from_str(r#"{"cmd":"files_find","query":"q","kind":"docs"}"#).unwrap();
        assert_eq!(
            alias_find,
            IpcRequest::FilesFind {
                query: "q".to_string(),
                kind: Some(crate::files::FileKind::Document),
                folder: None,
                search_content: false,
                limit: None,
                card: false,
            }
        );
        let blank_find: IpcRequest =
            serde_json::from_str(r#"{"cmd":"files_find","query":"q","kind":"   "}"#).unwrap();
        assert_eq!(
            blank_find,
            IpcRequest::FilesFind {
                query: "q".to_string(),
                kind: None,
                folder: None,
                search_content: false,
                limit: None,
                card: false,
            }
        );
        let bad_find = serde_json::from_str::<IpcRequest>(
            r#"{"cmd":"files_find","query":"q","kind":"spreadsheet"}"#,
        );
        assert!(bad_find
            .unwrap_err()
            .to_string()
            .contains("Invalid file kind 'spreadsheet'"));
    }

    #[test]
    fn adversarial_decode_wire_request_rejects_malformed_json_and_trailing_garbage() {
        let malformed_corpus = [
            "",
            "   \t  ",
            "null",
            "true",
            "false",
            "42",
            r#""status""#,
            "[]",
            "{}",
            "{",
            r#"{"cmd":"status""#,
            r#"{"cmd":"status",}"#,
            r#"{"cmd":"unknown_privileged_op"}"#,
            r#"{"cmd":123}"#,
            r#"{"cmd":"status"} trailing"#,
            r#"{"cmd":"status"}{"cmd":"status"}"#,
            "{\"cmd\":\"status\"}\0",
            r#"{"cmd":"ask","text":"\uD800"}"#,
            r#"{"cmd":"status","protocol_version":1} extra"#,
        ];

        for raw in malformed_corpus {
            let err = match decode_wire_request(raw) {
                Err(e) => e,
                Ok(parsed) => {
                    panic!("expected malformed IPC frame rejection for {raw:?}, got {parsed:?}")
                }
            };
            assert!(
                !err.is_empty(),
                "error message must be non-empty for {raw:?}"
            );
        }
    }

    #[test]
    fn adversarial_protocol_version_boundary_values_are_strictly_validated() {
        // Legacy omitted version and current version 1 are accepted.
        assert_eq!(
            decode_wire_request(r#"{"cmd":"status"}"#).unwrap(),
            IpcRequest::Status
        );
        assert_eq!(
            decode_wire_request(r#"{"cmd":"status","protocol_version":1}"#).unwrap(),
            IpcRequest::Status
        );

        // Out-of-range integer versions (0, 2, u64::MAX) fail with explicit unsupported error.
        for bad_ver in [0u64, 2u64, u64::MAX] {
            let line = format!(r#"{{"cmd":"status","protocol_version":{bad_ver}}}"#);
            let err = decode_wire_request(&line).unwrap_err();
            assert!(
                err.contains(&format!("unsupported IPC protocol_version {bad_ver}")),
                "unexpected error for version {bad_ver}: {err}"
            );
        }

        // Non-integer / negative / overflow / typed-confusion protocol_version values.
        let non_int_versions = [
            "-1",
            "1.5",
            "1.0",
            r#""1""#,
            "true",
            "false",
            "null",
            "[1]",
            r#"{"v":1}"#,
            "99999999999999999999999999999999",
        ];
        for raw_ver in non_int_versions {
            let line = format!(r#"{{"cmd":"status","protocol_version":{raw_ver}}}"#);
            let err = decode_wire_request(&line).unwrap_err();
            assert!(
                err.contains("protocol_version must be an integer"),
                "unexpected error for protocol_version={raw_ver}: {err}"
            );
        }
    }

    #[tokio::test]
    async fn adversarial_read_bounded_line_enforces_frame_limits_crlf_and_utf8() {
        // 1. Empty stream -> IpcError::Closed.
        let mut empty = BufReader::new(Cursor::new(Vec::<u8>::new()));
        assert!(matches!(
            read_bounded_line(&mut empty, 64).await,
            Err(IpcError::Closed)
        ));

        // 2. Exact cap accepted; cap + 1 rejected (both with and without newline).
        let exact = format!("{}\n", "a".repeat(32));
        let mut exact_r = BufReader::new(Cursor::new(exact.into_bytes()));
        assert_eq!(read_bounded_line(&mut exact_r, 32).await.unwrap().len(), 32);

        let over_nl = format!("{}\n", "a".repeat(33));
        let mut over_nl_r = BufReader::new(Cursor::new(over_nl.into_bytes()));
        assert!(matches!(
            read_bounded_line(&mut over_nl_r, 32).await,
            Err(IpcError::FrameTooLarge)
        ));

        let over_eof = "a".repeat(33);
        let mut over_eof_r = BufReader::new(Cursor::new(over_eof.into_bytes()));
        assert!(matches!(
            read_bounded_line(&mut over_eof_r, 32).await,
            Err(IpcError::FrameTooLarge)
        ));

        // 3. CRLF edge cases: standard CRLF decodes cleanly; bare CRLF becomes empty;
        //    CRLF right over the byte limit fails closed; multi-frame CRLF stream reads one frame at a time.
        let mut crlf_valid = BufReader::new(Cursor::new(b"{\"cmd\":\"status\"}\r\n".to_vec()));
        let line = read_bounded_line(&mut crlf_valid, 64).await.unwrap();
        assert_eq!(decode_wire_request(&line).unwrap(), IpcRequest::Status);

        let mut bare_crlf = BufReader::new(Cursor::new(b"\r\n".to_vec()));
        let empty_line = read_bounded_line(&mut bare_crlf, 64).await.unwrap();
        assert_eq!(empty_line, "");
        assert!(decode_wire_request(&empty_line).is_err());

        let mut crlf_over = BufReader::new(Cursor::new(b"abcde\r\n".to_vec()));
        assert!(matches!(
            read_bounded_line(&mut crlf_over, 5).await,
            Err(IpcError::FrameTooLarge)
        ));

        let mut multi = BufReader::new(Cursor::new(
            b"{\"cmd\":\"status\"}\r\n{\"cmd\":\"status\"} trailing\r\n".to_vec(),
        ));
        let f1 = read_bounded_line(&mut multi, 64).await.unwrap();
        let f2 = read_bounded_line(&mut multi, 64).await.unwrap();
        assert_eq!(decode_wire_request(&f1).unwrap(), IpcRequest::Status);
        assert!(decode_wire_request(&f2).is_err());

        // 4. EOF without trailing newline still decodes cleanly; invalid UTF-8 fails cleanly.
        let mut no_nl = BufReader::new(Cursor::new(b"{\"cmd\":\"status\"}".to_vec()));
        let eof_line = read_bounded_line(&mut no_nl, 64).await.unwrap();
        assert_eq!(decode_wire_request(&eof_line).unwrap(), IpcRequest::Status);

        let mut bad_utf8 = BufReader::new(Cursor::new(vec![0xFF, 0xFE, b'\n']));
        match read_bounded_line(&mut bad_utf8, 64).await {
            Err(IpcError::Io(e)) => assert_eq!(e.kind(), std::io::ErrorKind::InvalidData),
            other => panic!("expected InvalidData for non-UTF-8 frame, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn runtime_mode_ipc_requests_responses_and_daemon_status_round_trip() {
        // 1. Wire JSON tags for ModeStatus and SetMode match contract exactly.
        let req_status_json = serde_json::to_value(&IpcRequest::ModeStatus).unwrap();
        assert_eq!(req_status_json["cmd"], "mode_status");
        assert_eq!(
            decode_wire_request(r#"{"cmd":"mode_status"}"#).unwrap(),
            IpcRequest::ModeStatus
        );

        for (mode, wire) in [
            (RuntimeMode::Local, "local"),
            (RuntimeMode::Hybrid, "hybrid"),
            (RuntimeMode::Cloud, "cloud"),
        ] {
            let req = IpcRequest::SetMode { mode };
            let val = serde_json::to_value(&req).unwrap();
            assert_eq!(val["cmd"], "set_mode");
            assert_eq!(val["mode"], wire);
            let encoded = String::from_utf8(encode_wire_request(&req).unwrap()).unwrap();
            assert_eq!(decode_wire_request(encoded.trim()).unwrap(), req);
        }
        assert!(decode_wire_request(r#"{"cmd":"set_mode","mode":"invalid"}"#).is_err());

        // 2. DaemonStatus defaults runtime_mode to Hybrid on legacy payloads missing the field.
        let mut legacy_status = serde_json::to_value(sample_daemon_status(Some("gemini"))).unwrap();
        legacy_status
            .as_object_mut()
            .unwrap()
            .remove("runtime_mode");
        let parsed_legacy: DaemonStatus = serde_json::from_value(legacy_status).unwrap();
        assert_eq!(parsed_legacy.runtime_mode, RuntimeMode::Hybrid);

        // 3. Full live Unix socket round-trip for ModeStatus & SetMode.
        let (dir, sock) = temp_socket_path("runtime-mode");
        let server = IpcServer::bind(&sock).await.unwrap();
        let shutdown = CancellationToken::new();
        let srv_shutdown = shutdown.clone();
        let handle = tokio::spawn(async move {
            server
                .serve(srv_shutdown, |req| async move {
                    match req {
                        IpcRequest::ModeStatus => IpcResponse::ModeStatus {
                            mode: RuntimeMode::Hybrid,
                            label: "Hybrid · Claude Haiku 5.5".to_string(),
                            local_available: true,
                            cloud_live_available: true,
                            continuing_jobs: Vec::new(),
                        },
                        IpcRequest::SetMode { mode } => IpcResponse::ModeStatus {
                            mode,
                            label: format!("{} · Test", mode.display_label()),
                            local_available: true,
                            cloud_live_available: false,
                            continuing_jobs: Vec::new(),
                        },
                        other => IpcResponse::Error {
                            message: format!("unexpected: {other:?}"),
                        },
                    }
                })
                .await
                .unwrap();
        });

        let client = IpcClient::new(&sock);
        match client.send(&IpcRequest::ModeStatus).await.unwrap() {
            IpcResponse::ModeStatus {
                mode,
                label,
                local_available,
                cloud_live_available,
                ..
            } => {
                assert_eq!(mode, RuntimeMode::Hybrid);
                assert_eq!(label, "Hybrid · Claude Haiku 5.5");
                assert!(local_available);
                assert!(cloud_live_available);
            }
            other => panic!("expected ModeStatus, got {other:?}"),
        }

        match client
            .send(&IpcRequest::SetMode {
                mode: RuntimeMode::Local,
            })
            .await
            .unwrap()
        {
            IpcResponse::ModeStatus {
                mode,
                label,
                local_available,
                cloud_live_available,
                ..
            } => {
                assert_eq!(mode, RuntimeMode::Local);
                assert_eq!(label, "Local · Test");
                assert!(local_available);
                assert!(!cloud_live_available);
            }
            other => panic!("expected ModeStatus, got {other:?}"),
        }

        shutdown.cancel();
        handle.await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
