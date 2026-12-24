//! Async background job engine (`JobManager`) backed by Orca's SQLite WAL database
//! (`~/.local/state/orca/ledger.db`, `jobs` table, `0o600` permissions).
//!
//! Coordinates pluggable [`HarnessAdapter`] workers (default: Antigravity `agy`),
//! enforces strict canonicalized `workdir` jailing, concurrency limits, per-`conversation_id`
//! exclusive leases, follow-up mode inheritance, startup orphan recovery, and live
//! [`JobEvent`] streaming for `ui_state.json` and spoken completion announcements.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use thiserror::Error;
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::harness::{
    truncate_chars, truncate_utf8_bytes, validate_conversation_id, AgyAdapter, ClaudeAdapter,
    CodexAdapter, HarnessAdapter, HarnessError, HarnessProgress, HarnessRunRequest, SandboxConfig,
    WorkerSandboxMode, MAX_FULL_RESPONSE_BYTES, MAX_STEPS, MAX_SUMMARY_CHARS,
};
use crate::quota;
use crate::types::{
    default_agent_usage_dir, default_worktrees_dir, JobDetail, JobEffort, JobEvent, JobMode,
    JobStatus, JobStep, JobSummary, JobsConfig, RuntimeMode, SubmitJobRequest,
};
use crate::worktree::{self, WorktreeError, WorktreeHandle};

/// Minimum interval between opportunistic retention prunes during `submit_job`.
const AUTO_PRUNE_INTERVAL: Duration = Duration::from_secs(3600);

/// Maximum character length for a user-derived short job title.
const MAX_TITLE_CHARS: usize = 64;

/// Maximum time `cancel_job` / `open_job_terminal` waits for a cancelling headless worker to exit.
const CANCEL_WAIT_TIMEOUT: Duration = Duration::from_secs(5);

/// Bounded capacity of the daemon [`JobEvent`] channel connecting [`JobManager`] to `orcad`.
pub const JOB_EVENT_CHANNEL_CAPACITY: usize = 256;

/// Bounded timeout for delivering a terminal [`JobEvent`] (`Completed`/`Failed`/`Cancelled`)
/// when the bounded channel is temporarily full of intermediate progress updates.
const TERMINAL_JOB_EVENT_SEND_TIMEOUT: Duration = Duration::from_secs(2);

/// Sensitive directories under `$HOME` that are UNCONDITIONALLY denied as job workdirs,
/// even in `plan` mode or if accidentally added to `allowed_workdirs`.
const HARD_DENIED_HOME_SUBPATHS: &[&str] = &[
    ".ssh",
    ".gnupg",
    ".aws",
    ".config/orca",
    ".local/state/orca",
    ".config/systemd",
    ".local/bin",
    ".kube",
    ".docker",
    ".pki",
    ".password-store",
    ".local/share/keyrings",
    ".config/gh",
    ".config/gcloud",
];

const JOBS_SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS jobs (
  id                TEXT PRIMARY KEY,
  harness           TEXT NOT NULL,
  conversation_id   TEXT,
  title             TEXT NOT NULL,
  goal              TEXT NOT NULL,
  workdir           TEXT NOT NULL,
  mode              TEXT NOT NULL,
  effort            TEXT NOT NULL,
  status            TEXT NOT NULL,
  current_step      TEXT,
  steps_json        TEXT NOT NULL,
  summary           TEXT,
  full_response     TEXT,
  error_text        TEXT,
  created_at_utc    TEXT NOT NULL,
  started_at_utc    TEXT,
  finished_at_utc   TEXT,
  duration_ms       INTEGER,
  worktree_path     TEXT,
  worktree_branch   TEXT,
  repo_root         TEXT,
  diff_stat         TEXT,
  diff_preview      TEXT,
  worktree_state    TEXT DEFAULT 'none',
  diff_tree_sha     TEXT,
  review_id         TEXT
);

CREATE INDEX IF NOT EXISTS idx_jobs_created_at_utc ON jobs(created_at_utc);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
"#;

/// Nullable Slice 1B worktree columns safely added to existing `ledger.db` tables via `ALTER TABLE`.
const WORKTREE_MIGRATION_COLUMNS: &[(&str, &str)] = &[
    (
        "worktree_path",
        "ALTER TABLE jobs ADD COLUMN worktree_path TEXT",
    ),
    (
        "worktree_branch",
        "ALTER TABLE jobs ADD COLUMN worktree_branch TEXT",
    ),
    ("repo_root", "ALTER TABLE jobs ADD COLUMN repo_root TEXT"),
    ("diff_stat", "ALTER TABLE jobs ADD COLUMN diff_stat TEXT"),
    (
        "diff_preview",
        "ALTER TABLE jobs ADD COLUMN diff_preview TEXT",
    ),
    (
        "worktree_state",
        "ALTER TABLE jobs ADD COLUMN worktree_state TEXT DEFAULT 'none'",
    ),
    (
        "diff_tree_sha",
        "ALTER TABLE jobs ADD COLUMN diff_tree_sha TEXT",
    ),
    ("review_id", "ALTER TABLE jobs ADD COLUMN review_id TEXT"),
];

#[derive(Debug, Error)]
pub enum JobError {
    #[error("background job delegation is disabled in config")]
    Disabled,
    #[error("Job cancelled before launch.")]
    LaunchCancelled,
    #[error("invalid job request: {0}")]
    InvalidRequest(String),
    #[error("invalid workdir: {0}")]
    InvalidWorkdir(String),
    #[error("harness '{0}' is not registered or unavailable")]
    HarnessUnavailable(String),
    #[error("maximum concurrent jobs ({0}) already running — wait or cancel an active job")]
    MaxConcurrentReached(usize),
    #[error("job not found: {0}")]
    NotFound(String),
    #[error("ambiguous job id prefix '{0}': matches {1} jobs")]
    AmbiguousId(String, usize),
    #[error("no active background job to cancel")]
    NoActiveJob,
    #[error(
        "multiple jobs ({count}) are currently running ({summary}) — specify which job to cancel"
    )]
    AmbiguousActiveJobs { count: usize, summary: String },
    #[error("job '{0}' is not currently running")]
    NotActive(String),
    #[error("job '{0}' has no conversation_id yet — wait a moment or check job status")]
    NoConversationId(String),
    #[error("conversation '{conversation_id}' is currently busy with active job '{job_id}' — wait for it to finish or cancel it first")]
    ConversationBusy {
        job_id: String,
        conversation_id: String,
    },
    #[error("worktree error: {0}")]
    Worktree(#[from] WorktreeError),
    #[error("harness error: {0}")]
    Harness(#[from] HarnessError),
    #[error("SQLite error: {0}")]
    Sql(#[from] rusqlite::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("internal lock poisoned")]
    LockPoisoned,
}

struct RunningJobHandle {
    cancel: CancellationToken,
    done_rx: watch::Receiver<bool>,
    conversation_id: Option<String>,
    /// Set by `open_job_terminal` before cancelling a live isolated execute worker so its
    /// temporary worktree is preserved even if no files were modified yet.
    preserve_worktree_for_terminal: Arc<AtomicBool>,
}

#[derive(Default)]
struct ActiveState {
    running: HashMap<String, RunningJobHandle>,
    conversation_leases: HashMap<String, String>,
}

struct JobManagerInner {
    conn: Mutex<Connection>,
    db_path: Option<PathBuf>,
    cfg: JobsConfig,
    worker_sandbox: AtomicU8,
    retention_days: u32,
    home_dir_override: Option<PathBuf>,
    worktrees_root_override: Option<PathBuf>,
    cancel_wait_timeout: Duration,
    adapters: HashMap<String, Arc<dyn HarnessAdapter>>,
    active: Mutex<ActiveState>,
    /// Serializes transactional `apply_job_changes` / `discard_job_changes` operations so
    /// concurrent IPC calls cannot double-apply or race on the same worktree.
    worktree_op_lock: Mutex<()>,
    event_tx: mpsc::Sender<JobEvent>,
    last_pruned: Mutex<Option<Instant>>,
}

/// RAII guard ensuring active concurrency slot and `conversation_id` lease are always freed
/// and `done_tx` watchers are always notified when a background job task exits or panics.
struct ActiveJobGuard {
    inner: Arc<JobManagerInner>,
    job_id: String,
    done_tx: watch::Sender<bool>,
    released: bool,
}

impl ActiveJobGuard {
    fn release_now(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        match self.inner.active.lock() {
            Ok(mut active) => {
                let removed = active.running.remove(&self.job_id);
                if let Some(handle) = removed {
                    if let Some(cid) = handle.conversation_id {
                        if active.conversation_leases.get(&cid).map(String::as_str)
                            == Some(self.job_id.as_str())
                        {
                            active.conversation_leases.remove(&cid);
                        }
                    }
                }
                active
                    .conversation_leases
                    .retain(|_, owner| owner != &self.job_id);
            }
            Err(_) => {
                warn!(
                    job_id = %self.job_id,
                    "active job state mutex poisoned during ActiveJobGuard release"
                );
            }
        }
        let _ = self.done_tx.send(true);
    }
}

impl Drop for ActiveJobGuard {
    fn drop(&mut self) {
        self.release_now();
    }
}

/// Builds the default [`AgyAdapter`], [`ClaudeAdapter`], and [`CodexAdapter`] instances
/// configured with idle timeout and `orcad`-owned [`SandboxConfig`] from [`JobsConfig`].
fn build_default_adapters(cfg: &JobsConfig) -> (AgyAdapter, ClaudeAdapter, CodexAdapter) {
    let idle = Duration::from_secs(cfg.idle_timeout_secs);
    let sandbox_cfg = SandboxConfig::from_jobs_config(cfg);
    (
        AgyAdapter::new()
            .with_idle_timeout(idle)
            .with_sandbox_config(sandbox_cfg.clone()),
        ClaudeAdapter::new()
            .with_idle_timeout(idle)
            .with_sandbox_config(sandbox_cfg.clone()),
        CodexAdapter::new()
            .with_idle_timeout(idle)
            .with_sandbox_config(sandbox_cfg),
    )
}

/// Launches a detached plain interactive shell terminal in `workdir` while enforcing the
/// daemon's [`SandboxConfig`] environment scrubbing policy (stripping all provider API keys,
/// `ORCA_*`, any configured `agy_gemini_api_key_env`, and any `extra_scrub_env_vars`).
fn open_plain_terminal_with_sandbox_config(
    workdir: Option<&Path>,
    cfg: &JobsConfig,
) -> Result<(), HarnessError> {
    crate::harness::open_plain_terminal_with_config(workdir, &SandboxConfig::from_jobs_config(cfg))
}

/// Thread-safe, cloneable async background job manager.
#[derive(Clone)]
pub struct JobManager {
    runtime_mode: Option<Arc<AtomicU8>>,
    inner: Arc<JobManagerInner>,
}

impl JobManager {
    pub fn with_shared_runtime_mode(mut self, mode: Arc<AtomicU8>) -> Self {
        self.runtime_mode = Some(mode);
        self
    }

    /// Includes reservations in setup. Never disclose task text to the mode picker.
    pub fn active_ids(&self) -> Vec<String> {
        let active = self.inner.active.lock().unwrap_or_else(|e| e.into_inner());
        let mut ids: Vec<_> = active.running.keys().cloned().collect();
        ids.sort_unstable();
        ids
    }

    /// Current harnesses can contact remote providers. Keep status and cancellation
    /// available in Local, but do not start new runs or resume conversations.
    pub fn check_delegation_mode(&self) -> Result<(), JobError> {
        if self.runtime_mode.as_ref().is_some_and(|mode| {
            RuntimeMode::from_u8(mode.load(Ordering::Acquire)) == RuntimeMode::Local
        }) {
            return Err(JobError::InvalidRequest("Background agents may use remote models. Switch to Hybrid or Cloud to start a job.".into()));
        }
        Ok(())
    }

    /// Opens (or creates) the SQLite WAL `jobs` table at `db_path` with [`AgyAdapter`],
    /// [`ClaudeAdapter`], and [`CodexAdapter`] registered, recovering any stale
    /// `queued`/`running` rows from prior daemon runs.
    pub fn open(
        db_path: &Path,
        cfg: JobsConfig,
        retention_days: u32,
    ) -> Result<(Self, mpsc::Receiver<JobEvent>), JobError> {
        let (agy, claude, codex) = build_default_adapters(&cfg);
        let adapters: Vec<Arc<dyn HarnessAdapter>> =
            vec![Arc::new(agy), Arc::new(claude), Arc::new(codex)];
        Self::open_with_adapters(db_path, cfg, retention_days, adapters)
    }

    /// Opens (or creates) the SQLite WAL `jobs` table at `db_path` with custom [`HarnessAdapter`]s
    /// and recovers any stale `queued`/`running` rows from prior daemon runs.
    pub fn open_with_adapters(
        db_path: &Path,
        cfg: JobsConfig,
        retention_days: u32,
        adapters: Vec<Arc<dyn HarnessAdapter>>,
    ) -> Result<(Self, mpsc::Receiver<JobEvent>), JobError> {
        Self::open_sqlite_file(db_path, cfg, retention_days, adapters, true)
    }

    /// Opens the SQLite WAL `jobs` table WITHOUT recovering `queued`/`running` rows and WITHOUT
    /// registering harness adapters or running automatic retention pruning.
    ///
    /// Intended for offline CLI inspection/purge fallbacks (`orca-ctl`) so they can NEVER clobber
    /// active jobs belonging to a live `orcad` daemon.
    pub fn open_without_recovery(db_path: &Path, cfg: JobsConfig) -> Result<Self, JobError> {
        let (mgr, _rx) = Self::open_sqlite_file(db_path, cfg, 0, Vec::new(), false)?;
        Ok(mgr)
    }

    fn open_sqlite_file(
        db_path: &Path,
        cfg: JobsConfig,
        retention_days: u32,
        adapters: Vec<Arc<dyn HarnessAdapter>>,
        recover_orphans: bool,
    ) -> Result<(Self, mpsc::Receiver<JobEvent>), JobError> {
        crate::ledger::prepare_private_sqlite_path(db_path)?;

        let mut conn = Connection::open(db_path)?;
        configure_and_migrate(&mut conn, true)?;
        #[cfg(unix)]
        crate::ledger::set_db_permissions_0600(db_path)?;

        Self::from_connection(
            conn,
            JobManagerOptions {
                db_path: Some(db_path.to_path_buf()),
                cfg,
                retention_days,
                adapters,
                home_dir_override: None,
                worktrees_root_override: None,
                recover_orphans,
                cancel_wait_timeout: CANCEL_WAIT_TIMEOUT,
            },
        )
    }

    /// Opens an in-memory SQLite `JobManager` for unit tests.
    pub fn open_in_memory(
        cfg: JobsConfig,
        adapters: Vec<Arc<dyn HarnessAdapter>>,
    ) -> Result<(Self, mpsc::Receiver<JobEvent>), JobError> {
        let mut conn = Connection::open_in_memory()?;
        configure_and_migrate(&mut conn, false)?;
        Self::from_connection(
            conn,
            JobManagerOptions {
                db_path: None,
                cfg,
                retention_days: 0,
                adapters,
                home_dir_override: None,
                worktrees_root_override: None,
                recover_orphans: true,
                cancel_wait_timeout: CANCEL_WAIT_TIMEOUT,
            },
        )
    }

    /// Opens an in-memory SQLite `JobManager` with an explicit fake `$HOME` root for deterministic
    /// workdir-jail tests without touching the real user home directory.
    pub fn open_in_memory_with_home(
        cfg: JobsConfig,
        adapters: Vec<Arc<dyn HarnessAdapter>>,
        home_dir: PathBuf,
    ) -> Result<(Self, mpsc::Receiver<JobEvent>), JobError> {
        let mut conn = Connection::open_in_memory()?;
        configure_and_migrate(&mut conn, false)?;
        Self::from_connection(
            conn,
            JobManagerOptions {
                db_path: None,
                cfg,
                retention_days: 0,
                adapters,
                home_dir_override: Some(home_dir),
                worktrees_root_override: None,
                recover_orphans: true,
                cancel_wait_timeout: CANCEL_WAIT_TIMEOUT,
            },
        )
    }

    /// Opens an in-memory SQLite `JobManager` with explicit fake `$HOME` and worktrees roots
    /// for deterministic worktree isolation/apply/discard unit tests.
    pub fn open_in_memory_with_roots(
        cfg: JobsConfig,
        adapters: Vec<Arc<dyn HarnessAdapter>>,
        home_dir: PathBuf,
        worktrees_root: PathBuf,
    ) -> Result<(Self, mpsc::Receiver<JobEvent>), JobError> {
        let mut conn = Connection::open_in_memory()?;
        configure_and_migrate(&mut conn, false)?;
        Self::from_connection(
            conn,
            JobManagerOptions {
                db_path: None,
                cfg,
                retention_days: 0,
                adapters,
                home_dir_override: Some(home_dir),
                worktrees_root_override: Some(worktrees_root),
                recover_orphans: true,
                cancel_wait_timeout: CANCEL_WAIT_TIMEOUT,
            },
        )
    }

    fn from_connection(
        conn: Connection,
        opts: JobManagerOptions,
    ) -> Result<(Self, mpsc::Receiver<JobEvent>), JobError> {
        let JobManagerOptions {
            db_path,
            cfg,
            retention_days,
            adapters,
            home_dir_override,
            worktrees_root_override,
            recover_orphans,
            cancel_wait_timeout,
        } = opts;
        if recover_orphans {
            let wt_root = worktrees_root_override
                .clone()
                .unwrap_or_else(default_worktrees_dir);
            // Recover any orphaned `queued`/`running` rows from a previous crashed or restarted daemon.
            let recovered = recover_orphaned_jobs(&conn, &wt_root)?;
            if recovered > 0 {
                warn!("recovered {recovered} orphaned background job(s) from prior daemon run");
            }
        }

        let mut adapter_map = HashMap::new();
        for adapter in adapters {
            adapter_map.insert(adapter.name().to_ascii_lowercase(), adapter);
        }

        let initial_sandbox = cfg.worker_sandbox;
        let (event_tx, event_rx) = mpsc::channel(JOB_EVENT_CHANNEL_CAPACITY);
        let manager = Self {
            runtime_mode: None,
            inner: Arc::new(JobManagerInner {
                conn: Mutex::new(conn),
                db_path,
                cfg,
                worker_sandbox: AtomicU8::new(initial_sandbox.to_u8()),
                retention_days,
                home_dir_override,
                worktrees_root_override,
                cancel_wait_timeout,
                adapters: adapter_map,
                active: Mutex::new(ActiveState::default()),
                worktree_op_lock: Mutex::new(()),
                event_tx,
                last_pruned: Mutex::new(None),
            }),
        };

        if retention_days > 0 {
            let _ = manager.prune_older_than(retention_days)?;
            let mut guard = manager
                .inner
                .last_pruned
                .lock()
                .map_err(|_| JobError::LockPoisoned)?;
            *guard = Some(Instant::now());
        }

        Ok((manager, event_rx))
    }

    /// Returns a reference to the manager's [`JobsConfig`].
    pub fn config(&self) -> &JobsConfig {
        &self.inner.cfg
    }

    /// Configures the kernel worker sandbox mode (`auto`, `bwrap`, or `off`) for spawned
    /// harness runs (default: [`WorkerSandboxMode::Bwrap`]).
    pub fn with_worker_sandbox(self, mode: WorkerSandboxMode) -> Self {
        self.set_worker_sandbox(mode);
        self
    }

    /// Updates the kernel worker sandbox mode (`auto`, `bwrap`, or `off`) for future harness runs.
    pub fn set_worker_sandbox(&self, mode: WorkerSandboxMode) {
        self.inner
            .worker_sandbox
            .store(mode.to_u8(), Ordering::SeqCst);
    }

    /// Returns the currently configured [`WorkerSandboxMode`].
    pub fn worker_sandbox(&self) -> WorkerSandboxMode {
        WorkerSandboxMode::from_u8(self.inner.worker_sandbox.load(Ordering::SeqCst))
    }

    /// Returns `true` if a registered harness adapter with `name` (or `"auto"` / `default_harness`) is available.
    pub fn is_harness_available(&self, harness_name: Option<&str>) -> bool {
        let key = harness_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.inner.cfg.default_harness)
            .to_ascii_lowercase();
        if key == "auto" {
            return self.inner.adapters.values().any(|a| a.is_available());
        }
        self.inner
            .adapters
            .get(&key)
            .is_some_and(|a| a.is_available())
    }

    /// Returns the sorted list of currently installed/available execution harness names.
    pub fn available_harnesses(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .inner
            .adapters
            .values()
            .filter(|a| a.is_available())
            .map(|a| a.name().to_string())
            .collect();
        names.sort_unstable();
        names
    }

    /// Resolves which harness `submit_job` would select via Omarchy live quota telemetry
    /// (without spawning a job), allowing callers such as `ApprovalOverlay` to display and pin
    /// the exact harness before user approval.
    pub fn select_harness_preview(
        &self,
        requested: Option<&str>,
    ) -> Result<(String, Option<String>), JobError> {
        let available = self.available_harnesses();
        let avail_refs: Vec<&str> = available.iter().map(String::as_str).collect();
        let usage_dir = self.effective_usage_dir();
        quota::select_harness(
            requested,
            &self.inner.cfg.default_harness,
            &avail_refs,
            &usage_dir,
        )
        .map_err(JobError::HarnessUnavailable)
    }

    /// Submits a new async delegated job, persists it in SQLite, spawns the harness worker,
    /// and returns its initial [`JobSummary`] immediately (`<50ms`).
    pub async fn submit_job(&self, req: SubmitJobRequest) -> Result<JobSummary, JobError> {
        self.submit_reviewed_job(req, None).await
    }

    /// Submit after an approval overlay, preserving the identity shown to the user.
    pub async fn submit_reviewed_job(
        &self,
        req: SubmitJobRequest,
        reviewed: Option<Arc<worktree::ReviewedWorkspace>>,
    ) -> Result<JobSummary, JobError> {
        self.check_delegation_mode()?;
        if !self.inner.cfg.enabled {
            return Err(JobError::Disabled);
        }
        let goal = req.goal.trim();
        if goal.is_empty() {
            return Err(JobError::InvalidRequest("goal cannot be empty".to_string()));
        }

        let (selected_harness, fallback_note) =
            self.select_harness_preview(req.harness.as_deref())?;
        if reviewed.is_some() && req.harness.as_deref() != Some(selected_harness.as_str()) {
            return Err(JobError::InvalidRequest(
                "The approved agent changed. Request a fresh review.".into(),
            ));
        }
        if let Some(ref note) = fallback_note {
            info!(harness = %selected_harness, reason = %note, "quota-aware harness selection fallback");
        }
        let adapter = self.resolve_adapter(&selected_harness)?;

        let home = self.effective_home_dir();
        let resolved_workdir = resolve_delegate_workdir_with_home(
            req.workdir.as_deref().and_then(Path::to_str),
            self.inner.cfg.default_workdir.as_deref(),
            &self.inner.cfg.allowed_workdirs,
            &home,
        );
        let workdir = validate_workdir_with_home(
            resolved_workdir.as_deref().or(req.workdir.as_deref()),
            self.inner.cfg.default_workdir.as_deref(),
            &self.inner.cfg.allowed_workdirs,
            req.mode,
            &home,
        )?;

        let title = derive_job_title(goal);
        self.start_job_execution(JobExecutionSpec {
            reviewed,
            adapter,
            title,
            goal: goal.to_string(),
            workdir,
            mode: req.mode,
            effort: req.effort,
            resume_conversation_id: None,
            fallback_note,
            parent_worktree_transfer: None,
        })
        .await
    }

    /// Sends a follow-up instruction to an existing job's persisted `conversation_id`.
    ///
    /// Security & concurrency invariants:
    /// - Strictly inherits the target job's original `mode` (NEVER escalates `plan` -> `execute`).
    /// - Rejects follow-ups while the target job or its `conversation_id` is still running.
    /// - For isolated `execute` jobs with an unapplied `pending_review` worktree, transfers
    ///   single-owner custody of that existing worktree to the follow-up job so Turn N+1 runs in
    ///   the exact same CWD and builds on Turn N's edits (never stranding edits in an orphaned
    ///   worktree or breaking CWD-scoped resume).
    pub async fn submit_followup(
        &self,
        job_id: Option<&str>,
        message: &str,
    ) -> Result<JobSummary, JobError> {
        self.submit_reviewed_followup(job_id, message, None).await
    }

    /// A pending follow-up cannot outlive the reviewed parent workspace.
    pub async fn submit_reviewed_followup(
        &self,
        job_id: Option<&str>,
        message: &str,
        reviewed: Option<Arc<worktree::ReviewedWorkspace>>,
    ) -> Result<JobSummary, JobError> {
        self.check_delegation_mode()?;
        if !self.inner.cfg.enabled {
            return Err(JobError::Disabled);
        }
        let msg = message.trim();
        if msg.is_empty() {
            return Err(JobError::InvalidRequest(
                "follow-up message cannot be empty".to_string(),
            ));
        }

        let target = self.get_job(job_id)?;
        let conv_id = target
            .job
            .conversation_id
            .as_deref()
            .ok_or_else(|| JobError::NoConversationId(target.job.id.clone()))?;
        let valid_conv_id = validate_conversation_id(conv_id)?.to_string();

        // Check active status before doing any work.
        if target.job.status.is_active() {
            return Err(JobError::ConversationBusy {
                job_id: target.job.id.clone(),
                conversation_id: valid_conv_id,
            });
        }

        let adapter = self.resolve_adapter(&target.job.harness)?;

        // Re-validate the target job's workdir under the strictly inherited original mode.
        let home = self.effective_home_dir();
        let workdir = validate_workdir_with_home(
            Some(Path::new(&target.job.workdir)),
            self.inner.cfg.default_workdir.as_deref(),
            &self.inner.cfg.allowed_workdirs,
            target.job.mode,
            &home,
        )?;

        // H3: If the parent execute job owns a live `pending_review` worktree, prepare to
        // transfer single-owner custody of that worktree to this follow-up turn.
        let parent_wt_transfer = if target.job.mode == JobMode::Execute {
            let wt_row = self.load_worktree_row(&target.job.id)?;
            if wt_row.worktree_state.as_deref() == Some("pending_review") {
                let (repo_root, wt_path, branch) = wt_row.require_paths(&target.job.id)?;
                let wt_root = self.effective_worktrees_root();
                let canon_wt = worktree::verify_worktree_path_confined(&wt_path, &wt_root)?;
                worktree::validate_worktree_branch(&branch)?;
                if !canon_wt.is_dir() {
                    return Err(JobError::InvalidRequest(format!(
                        "parent job '{}' pending worktree '{}' no longer exists on disk — discard it before starting a new run",
                        target.job.id,
                        canon_wt.display()
                    )));
                }
                let exec_workdir = worktree::resolve_exec_workdir(&repo_root, &workdir, &canon_wt);
                Some(ParentWorktreeTransfer {
                    parent_job_id: target.job.id.clone(),
                    handle: WorktreeHandle {
                        repo_root,
                        worktree_path: canon_wt,
                        exec_workdir,
                        branch,
                        base_commit: String::new(),
                        repo_was_dirty: false,
                    },
                })
            } else {
                None
            }
        } else {
            None
        };

        let title = derive_followup_title(&target.job.title, msg);
        self.start_job_execution(JobExecutionSpec {
            reviewed,
            adapter,
            title,
            goal: msg.to_string(),
            workdir,
            mode: target.job.mode,
            effort: target.job.effort,
            resume_conversation_id: Some(valid_conv_id),
            fallback_note: None,
            parent_worktree_transfer: parent_wt_transfer,
        })
        .await
    }

    async fn start_job_execution(&self, spec: JobExecutionSpec) -> Result<JobSummary, JobError> {
        let JobExecutionSpec {
            reviewed,
            adapter,
            title,
            goal,
            workdir,
            mode,
            effort,
            resume_conversation_id,
            fallback_note,
            parent_worktree_transfer,
        } = spec;

        if let Some(workspace) = reviewed.clone() {
            let dir = workdir.clone();
            let isolate = self.inner.cfg.isolate_git_worktree;
            let pending = parent_worktree_transfer
                .as_ref()
                .map(|t| t.handle.worktree_path.clone());
            tokio::task::spawn_blocking(move || {
                workspace.validate(&dir, isolate, pending.as_deref())
            })
            .await
            .map_err(|_| {
                JobError::InvalidRequest("Could not recheck the approved project.".into())
            })??;
            self.check_delegation_mode()?;
        }

        let max_concurrent = self.inner.cfg.max_concurrent.max(1);
        let job_id = uuid::Uuid::new_v4().to_string();
        let cancel = reviewed
            .as_ref()
            .map(|w| w.launch.clone())
            .unwrap_or_default();
        if cancel.is_cancelled() {
            return Err(JobError::LaunchCancelled);
        }
        let (done_tx, done_rx) = watch::channel(false);
        let preserve_worktree_for_terminal = Arc::new(AtomicBool::new(false));

        // Atomically check concurrency cap + per-conversation lease and reserve slots.
        {
            let mut active = self
                .inner
                .active
                .lock()
                .map_err(|_| JobError::LockPoisoned)?;

            if let Some(ref cid) = resume_conversation_id {
                if let Some(owner) = active.conversation_leases.get(cid) {
                    return Err(JobError::ConversationBusy {
                        job_id: owner.clone(),
                        conversation_id: cid.clone(),
                    });
                }
            }

            if active.running.len() >= max_concurrent {
                return Err(JobError::MaxConcurrentReached(max_concurrent));
            }

            active.running.insert(
                job_id.clone(),
                RunningJobHandle {
                    cancel: cancel.clone(),
                    done_rx,
                    conversation_id: resume_conversation_id.clone(),
                    preserve_worktree_for_terminal: preserve_worktree_for_terminal.clone(),
                },
            );
            if let Some(ref cid) = resume_conversation_id {
                active
                    .conversation_leases
                    .insert(cid.clone(), job_id.clone());
            }
        }

        let release_slot = || {
            match self.inner.active.lock() {
                Ok(mut active) => {
                    active.running.remove(&job_id);
                    if let Some(ref cid) = resume_conversation_id {
                        if active.conversation_leases.get(cid).map(String::as_str)
                            == Some(job_id.as_str())
                        {
                            active.conversation_leases.remove(cid);
                        }
                    }
                }
                Err(_) => {
                    warn!(
                        job_id = %job_id,
                        "active job state mutex poisoned while rolling back reserved job slot"
                    );
                }
            }
            let _ = done_tx.send(true);
        };

        // Optionally isolate `execute` jobs inside a clean temporary git worktree (or reuse the
        // parent's pending_review worktree on follow-up). Offloaded to `spawn_blocking` (M6).
        let worktrees_root = self.effective_worktrees_root();
        let (worktree_handle, transfer_parent_id, newly_created_wt) = if let Some(transfer) =
            parent_worktree_transfer
        {
            (Some(transfer.handle), Some(transfer.parent_job_id), false)
        } else if mode == JobMode::Execute && self.inner.cfg.isolate_git_worktree {
            let wd_clone = workdir.clone();
            let jid_clone = job_id.clone();
            let wt_root_clone = worktrees_root.clone();
            let allowed = self.inner.cfg.allowed_workdirs.clone();
            let home = self.effective_home_dir();
            let create_res = tokio::task::spawn_blocking(move || {
                // A subdirectory may be allowed even though its parent repo is
                // not. Never copy a larger checkout into the worker by accident.
                if let Some(root) = worktree::detect_repo_root(&wd_clone) {
                    validate_workdir_with_home(
                        Some(&root),
                        None,
                        &allowed,
                        JobMode::Execute,
                        &home,
                    )
                    .map_err(|_| {
                        WorktreeError::UnsafePath(
                            "The repository root is outside the allowed work folders.".into(),
                        )
                    })?;
                }
                worktree::create_worktree_in_root(&wd_clone, &jid_clone, &wt_root_clone)
            })
            .await
            .map_err(|e| WorktreeError::GitFailed(format!("worktree creation task panicked: {e}")));
            match create_res {
                Ok(Ok(handle)) => {
                    let created = handle.is_some();
                    (handle, None, created)
                }
                Ok(Err(err)) | Err(err) => {
                    release_slot();
                    return Err(JobError::Worktree(err));
                }
            }
        } else {
            (None, None, false)
        };

        let exec_workdir = worktree_handle
            .as_ref()
            .map(|wt| wt.exec_workdir.clone())
            .unwrap_or_else(|| workdir.clone());

        let initial_step = match fallback_note {
            Some(note) => truncate_chars(&note, 120),
            None => "Queued...".to_string(),
        };

        let now_utc = Utc::now().to_rfc3339();
        let summary = JobSummary {
            id: job_id.clone(),
            harness: adapter.name().to_string(),
            conversation_id: resume_conversation_id.clone(),
            title,
            goal: goal.clone(),
            workdir: workdir.to_string_lossy().to_string(),
            mode,
            effort,
            status: JobStatus::Queued,
            current_step: Some(initial_step),
            summary: None,
            error_text: None,
            created_at_utc: now_utc,
            started_at_utc: None,
            finished_at_utc: None,
            duration_ms: None,
            worktree_state: Some("none".to_string()),
            diff_stat: None,
        };

        // Recheck after asynchronous setup. In particular, a reviewed
        // worktree must never degrade to direct edits if HEAD vanished.
        let readiness = self.check_delegation_mode().and_then(|()| {
            if cancel.is_cancelled() {
                return Err(JobError::LaunchCancelled);
            }
            if let Some(workspace) = &reviewed {
                if mode == JobMode::Execute {
                    workspace.check_execution(worktree_handle.as_ref())?;
                } else {
                    workspace.check_directory()?;
                }
            }
            Ok(())
        });
        let insert_res = if let Err(err) = readiness {
            Err(err)
        } else if let Some(ref parent_id) = transfer_parent_id {
            self.insert_job_row_with_worktree_transfer(
                &summary,
                worktree_handle.as_ref(),
                parent_id,
            )
        } else {
            self.insert_job_row(&summary, worktree_handle.as_ref())
                .map(|()| None)
        };

        let transferred_parent_summary = match insert_res {
            Ok(parent_opt) => parent_opt,
            Err(err) => {
                if newly_created_wt {
                    if let Some(wt) = worktree_handle {
                        let wt_root_clone = worktrees_root.clone();
                        let _ = tokio::task::spawn_blocking(move || {
                            let _ = worktree::discard_worktree_in_root(
                                &wt.repo_root,
                                &wt.worktree_path,
                                &wt.branch,
                                &wt_root_clone,
                            );
                        })
                        .await;
                    }
                }
                release_slot();
                return Err(err);
            }
        };

        if let Some(parent_summary) = transferred_parent_summary {
            self.emit_progress_event(JobEvent::Updated(parent_summary));
        }

        self.maybe_opportunistic_prune_async();
        self.emit_progress_event(JobEvent::Updated(summary.clone()));

        let (worktree_path, worktree_git_admin_dir) = if let Some(ref wt) = worktree_handle {
            let repo_root = wt.repo_root.clone();
            let wt_path = wt.worktree_path.clone();
            let admin_dir = tokio::task::spawn_blocking(move || {
                resolve_trusted_worktree_git_admin_dir(&repo_root, &wt_path)
            })
            .await
            .ok()
            .flatten();
            if admin_dir.is_none() {
                warn!(
                    worktree = %wt.worktree_path.display(),
                    "could not authoritatively resolve git worktree admin dir; sandbox will keep .git read-only"
                );
            }
            (Some(wt.worktree_path.clone()), admin_dir)
        } else {
            (None, None)
        };

        let timeout = Duration::from_secs(self.inner.cfg.job_timeout_secs.max(1));
        let run_req = HarnessRunRequest {
            job_id: job_id.clone(),
            goal,
            workdir: exec_workdir,
            mode,
            effort,
            resume_conversation_id,
            timeout,
            // "Run Plan Only" promises a read-only directory. Auto can
            // normally fall back to a direct process for non-reviewed plans.
            worker_sandbox: match self.worker_sandbox() {
                WorkerSandboxMode::Auto if reviewed.is_some() => WorkerSandboxMode::Bwrap,
                policy => policy,
            },
            worktree_path,
            worktree_git_admin_dir,
        };

        let manager = self.clone();
        tokio::spawn(async move {
            manager
                .run_job_task(
                    adapter,
                    run_req,
                    worktree_handle,
                    preserve_worktree_for_terminal,
                    cancel,
                    done_tx,
                )
                .await;
        });

        Ok(summary)
    }

    async fn finalize_worktree_after_run(
        &self,
        wt: WorktreeHandle,
        preserve_even_if_empty: bool,
    ) -> Result<WorktreeFinalization, String> {
        let wt_root = self.effective_worktrees_root();
        tokio::task::spawn_blocking(move || {
            inspect_or_discard_worktree(
                &wt.repo_root,
                &wt.worktree_path,
                &wt.branch,
                &wt_root,
                preserve_even_if_empty,
            )
        })
        .await
        .unwrap_or_else(|_| Ok(WorktreeFinalization::unavailable()))
    }

    async fn run_job_task(
        self,
        adapter: Arc<dyn HarnessAdapter>,
        req: HarnessRunRequest,
        worktree_handle: Option<WorktreeHandle>,
        preserve_worktree_for_terminal: Arc<AtomicBool>,
        cancel: CancellationToken,
        done_tx: watch::Sender<bool>,
    ) {
        let job_id = req.job_id.clone();
        let mut guard = ActiveJobGuard {
            inner: self.inner.clone(),
            job_id: job_id.clone(),
            done_tx,
            released: false,
        };

        let started_instant = Instant::now();
        let started_utc = Utc::now().to_rfc3339();
        if let Ok(running_summary) = self.mark_job_running(&job_id, &started_utc, "Starting...") {
            self.emit_progress_event(JobEvent::Updated(running_summary));
        }

        let (progress_tx, mut progress_rx) = mpsc::channel::<HarnessProgress>(32);
        let progress_mgr = self.clone();
        let progress_job_id = job_id.clone();
        let progress_task = tokio::spawn(async move {
            let mut steps: Vec<JobStep> = Vec::new();
            let mut latest_conv_id: Option<String> = None;

            while let Some(prog) = progress_rx.recv().await {
                if let Some(ref cid) = prog.conversation_id {
                    if latest_conv_id.as_deref() != Some(cid.as_str()) {
                        latest_conv_id = Some(cid.clone());
                        progress_mgr.register_conversation_lease(&progress_job_id, cid);
                    }
                }
                if let Some(step) = prog.step {
                    if steps.last().is_none_or(|prev| prev.label != step.label) {
                        if steps.len() >= MAX_STEPS {
                            let excess = steps.len() + 1 - MAX_STEPS;
                            steps.drain(0..excess);
                        }
                        steps.push(step);
                    }
                }

                if let Ok(updated) = progress_mgr.update_job_progress(
                    &progress_job_id,
                    latest_conv_id.as_deref(),
                    &prog.current_step,
                    &steps,
                ) {
                    progress_mgr.emit_progress_event(JobEvent::Updated(updated));
                }
            }
            (steps, latest_conv_id)
        });

        let run_result = if cancel.is_cancelled() {
            drop(progress_tx);
            Err(HarnessError::Cancelled)
        } else if let Err(err) = self.check_delegation_mode() {
            drop(progress_tx);
            Err(HarnessError::SpawnFailed(err.to_string()))
        } else {
            adapter.run_job(req, progress_tx, cancel).await
        };

        // Wait for the progress task to finish draining all queued progress updates BEFORE writing
        // the terminal row and emitting the terminal event (prevents stale `Updated` after `Completed`).
        let (streamed_steps, streamed_conv_id) = progress_task.await.unwrap_or_default();
        let finished_utc = Utc::now().to_rfc3339();
        let elapsed_ms = started_instant.elapsed().as_millis() as i64;

        match run_result {
            Ok(output) => {
                let conv_id = output.conversation_id.or(streamed_conv_id);
                let steps = if output.steps.is_empty() {
                    streamed_steps
                } else {
                    output.steps
                };
                let summary_text = truncate_chars(&output.summary, MAX_SUMMARY_CHARS);
                let full_resp = truncate_utf8_bytes(&output.full_response, MAX_FULL_RESPONSE_BYTES);
                let duration_ms = if output.duration_ms > 0 {
                    output.duration_ms
                } else {
                    elapsed_ms
                };

                let wt_res = if let Some(wt) = worktree_handle {
                    self.finalize_worktree_after_run(wt, false).await
                } else {
                    Ok(WorktreeFinalization::none(false))
                };

                match wt_res {
                    Ok(wt_outcome) => {
                        let detail_res = self.finalize_job_row(
                            &job_id,
                            JobFinalization {
                                status: JobStatus::Completed,
                                conversation_id: conv_id.as_deref(),
                                steps: &steps,
                                summary: Some(&summary_text),
                                full_response: Some(&full_resp),
                                error_text: None,
                                finished_at_utc: &finished_utc,
                                duration_ms,
                                wt: &wt_outcome,
                            },
                        );
                        guard.release_now();
                        if let Ok(detail) = detail_res {
                            info!(job_id = %job_id, duration_ms, "delegated job completed");
                            self.emit_terminal_event(JobEvent::Completed(detail)).await;
                        }
                    }
                    Err(tamper_err) => {
                        let err_text = truncate_chars(&tamper_err, 512);
                        let wt_none = WorktreeFinalization::none(true);
                        let detail_res = self.finalize_job_row(
                            &job_id,
                            JobFinalization {
                                status: JobStatus::Failed,
                                conversation_id: conv_id.as_deref(),
                                steps: &steps,
                                summary: None,
                                full_response: None,
                                error_text: Some(&err_text),
                                finished_at_utc: &finished_utc,
                                duration_ms,
                                wt: &wt_none,
                            },
                        );
                        guard.release_now();
                        if let Ok(detail) = detail_res {
                            warn!(job_id = %job_id, error = %err_text, "delegated job failed security check");
                            self.emit_terminal_event(JobEvent::Failed(detail)).await;
                        }
                    }
                }
            }
            Err(HarnessError::Cancelled) => {
                // H2: Preserve partial worktree changes on cancel (and always preserve when
                // cancelled by `open_job_terminal` so interactive resume opens inside the
                // confined worktree, never live `repo_root`).
                let preserve_empty = preserve_worktree_for_terminal.load(Ordering::SeqCst);
                let wt_outcome = if let Some(wt) = worktree_handle {
                    match self.finalize_worktree_after_run(wt, preserve_empty).await {
                        Ok(outcome) => outcome,
                        Err(_) => WorktreeFinalization::none(true),
                    }
                } else {
                    WorktreeFinalization::none(false)
                };

                let detail_res = self.finalize_job_row(
                    &job_id,
                    JobFinalization {
                        status: JobStatus::Cancelled,
                        conversation_id: streamed_conv_id.as_deref(),
                        steps: &streamed_steps,
                        summary: None,
                        full_response: None,
                        error_text: Some("Cancelled by user"),
                        finished_at_utc: &finished_utc,
                        duration_ms: elapsed_ms,
                        wt: &wt_outcome,
                    },
                );
                guard.release_now();
                if let Ok(detail) = detail_res {
                    info!(job_id = %job_id, "delegated job cancelled");
                    self.emit_terminal_event(JobEvent::Cancelled(detail.job))
                        .await;
                }
            }
            Err(err) => {
                // H2: Preserve partial worktree changes on stall/timeout/failure (never destroy
                // partial work), and preserve empty worktree on `Stalled` / terminal handoff.
                let preserve_empty = preserve_worktree_for_terminal.load(Ordering::SeqCst)
                    || matches!(err, HarnessError::Stalled { .. });
                let (wt_outcome, extra_err) = if let Some(wt) = worktree_handle {
                    match self.finalize_worktree_after_run(wt, preserve_empty).await {
                        Ok(outcome) => (outcome, None),
                        Err(tamper_msg) => (WorktreeFinalization::none(true), Some(tamper_msg)),
                    }
                } else {
                    (WorktreeFinalization::none(false), None)
                };

                let err_text = truncate_chars(&extra_err.unwrap_or_else(|| err.to_string()), 512);
                let detail_res = self.finalize_job_row(
                    &job_id,
                    JobFinalization {
                        status: JobStatus::Failed,
                        conversation_id: streamed_conv_id.as_deref(),
                        steps: &streamed_steps,
                        summary: None,
                        full_response: None,
                        error_text: Some(&err_text),
                        finished_at_utc: &finished_utc,
                        duration_ms: elapsed_ms,
                        wt: &wt_outcome,
                    },
                );
                guard.release_now();
                if let Ok(detail) = detail_res {
                    warn!(job_id = %job_id, error = %err_text, "delegated job failed");
                    self.emit_terminal_event(JobEvent::Failed(detail)).await;
                }
            }
        }
    }

    /// Emits a non-terminal [`JobEvent::Updated`] tick using non-blocking `try_send`.
    /// Drops noisy intermediate progress updates with a warning if the bounded channel is full,
    /// and never panics or blocks if the receiver is slow or closed.
    fn emit_progress_event(&self, event: JobEvent) {
        if let Err(mpsc::error::TrySendError::Full(_)) = self.inner.event_tx.try_send(event) {
            warn!(
                capacity = JOB_EVENT_CHANNEL_CAPACITY,
                "JobEvent channel full; dropping intermediate job progress update"
            );
        }
    }

    /// Emits a terminal [`JobEvent`] (`Completed`, `Failed`, or `Cancelled`), preferring
    /// zero-wait `try_send` and falling back to a bounded async send when the channel is
    /// temporarily saturated so completion announcements are not lost under progress bursts.
    async fn emit_terminal_event(&self, event: JobEvent) {
        match self.inner.event_tx.try_send(event) {
            Ok(()) | Err(mpsc::error::TrySendError::Closed(_)) => {}
            Err(mpsc::error::TrySendError::Full(ev)) => {
                warn!(
                    capacity = JOB_EVENT_CHANNEL_CAPACITY,
                    "JobEvent channel full on terminal event; waiting with bounded timeout"
                );
                if tokio::time::timeout(
                    TERMINAL_JOB_EVENT_SEND_TIMEOUT,
                    self.inner.event_tx.send(ev),
                )
                .await
                .is_err()
                {
                    warn!(
                        capacity = JOB_EVENT_CHANNEL_CAPACITY,
                        timeout_secs = TERMINAL_JOB_EVENT_SEND_TIMEOUT.as_secs(),
                        "Timed out delivering terminal JobEvent; consumer stalled"
                    );
                }
            }
        }
    }

    fn register_conversation_lease(&self, job_id: &str, conv_id: &str) {
        match self.inner.active.lock() {
            Ok(mut active) => {
                if let Some(handle) = active.running.get_mut(job_id) {
                    handle.conversation_id = Some(conv_id.to_string());
                }
                active
                    .conversation_leases
                    .insert(conv_id.to_string(), job_id.to_string());
            }
            Err(_) => {
                warn!(
                    job_id = %job_id,
                    "active job state mutex poisoned while registering conversation lease"
                );
            }
        }
    }

    /// Cancels a running background job.
    ///
    /// When `job_id` is `None`:
    /// - If 0 jobs are active -> returns [`JobError::NoActiveJob`].
    /// - If 1 job is active -> cancels it cleanly.
    /// - If >1 jobs are active -> returns [`JobError::AmbiguousActiveJobs`] rather than killing
    ///   the wrong job silently.
    pub async fn cancel_job(&self, job_id: Option<&str>) -> Result<JobSummary, JobError> {
        let target_id = match job_id.map(str::trim).filter(|s| !s.is_empty()) {
            Some(id) => self.resolve_job_id(id)?,
            None => {
                let active = self.active_jobs()?;
                match active.len() {
                    0 => return Err(JobError::NoActiveJob),
                    1 => active[0].id.clone(),
                    count => {
                        let summary = active
                            .iter()
                            .map(|j| format!("{} '{}'", &j.id[..j.id.len().min(8)], j.title))
                            .collect::<Vec<_>>()
                            .join(", ");
                        return Err(JobError::AmbiguousActiveJobs { count, summary });
                    }
                }
            }
        };

        let (cancel_token, mut done_rx) = {
            let active = self
                .inner
                .active
                .lock()
                .map_err(|_| JobError::LockPoisoned)?;
            let handle = active
                .running
                .get(&target_id)
                .ok_or_else(|| JobError::NotActive(target_id.clone()))?;
            (handle.cancel.clone(), handle.done_rx.clone())
        };

        cancel_token.cancel();
        let _ = tokio::time::timeout(
            self.inner.cancel_wait_timeout,
            done_rx.wait_for(|&done| done),
        )
        .await;

        let job = self.get_job(Some(&target_id))?.job;
        match job.status {
            JobStatus::Cancelled => Ok(job),
            JobStatus::Queued | JobStatus::Running => Err(JobError::InvalidRequest(
                "I requested a stop. The job hasn't confirmed cancellation yet. Check Activity."
                    .into(),
            )),
            JobStatus::Completed => Err(JobError::InvalidRequest(
                "The job finished before it could be stopped. Check Activity for the result."
                    .into(),
            )),
            JobStatus::Failed => Err(JobError::InvalidRequest(
                "The job failed before it confirmed cancellation. Check Activity for details."
                    .into(),
            )),
        }
    }

    /// Opens an interactive terminal for a job in its target directory (confined `pending_review`
    /// worktree when present, otherwise `workdir`).
    ///
    /// When the job has a valid `conversation_id`, its harness adapter is available, and its
    /// persisted session artifact has not gone missing on disk, resumes the interactive harness
    /// session (`agy`/`claude`/`codex --resume`). If the job has no `conversation_id` yet OR its
    /// harness session cannot be resumed (including stale/deleted session files), gracefully falls
    /// back to opening an interactive shell terminal in `target_dir`.
    ///
    /// If the target job (or another job sharing the same `conversation_id`) is currently running
    /// headlessly AND already has a valid `conversation_id`, cleanly cancels and waits for the
    /// headless worker to flush & exit BEFORE spawning the interactive terminal. Re-checks the
    /// lease after waiting and returns [`JobError::ConversationBusy`] if the headless worker is
    /// still alive. If the target job is still starting without a `conversation_id`, opens its
    /// folder in a plain shell WITHOUT cancelling or interrupting the running worker.
    pub async fn open_job_terminal(&self, job_id: Option<&str>) -> Result<JobSummary, JobError> {
        let detail = self.get_job(job_id)?;
        let db_valid_conv_id = detail
            .job
            .conversation_id
            .as_deref()
            .and_then(|raw| validate_conversation_id(raw).ok())
            .map(ToOwned::to_owned);

        // Check if any live worker currently holds this conversation lease (or this job once a
        // valid `conversation_id` exists).
        //
        // K22: NEVER cancel/interrupt a live starting worker that does NOT have a valid
        // `conversation_id` yet — there is no session to resume, so open the project folder
        // safely without touching the running worker.
        let (initial_valid_conv_id, live_wait, worker_running_without_session) = {
            let active = self
                .inner
                .active
                .lock()
                .map_err(|_| JobError::LockPoisoned)?;
            let effective_conv_id = db_valid_conv_id.or_else(|| {
                active
                    .running
                    .get(&detail.job.id)
                    .and_then(|h| h.conversation_id.as_deref())
                    .and_then(|raw| validate_conversation_id(raw).ok())
                    .map(ToOwned::to_owned)
            });

            if let Some(ref cid) = effective_conv_id {
                let owner_id = active.conversation_leases.get(cid).cloned().or_else(|| {
                    active
                        .running
                        .contains_key(&detail.job.id)
                        .then(|| detail.job.id.clone())
                });
                let wait = owner_id.and_then(|oid| {
                    active.running.get(&oid).map(|h| {
                        (
                            oid,
                            h.cancel.clone(),
                            h.done_rx.clone(),
                            h.preserve_worktree_for_terminal.clone(),
                        )
                    })
                });
                (effective_conv_id, wait, false)
            } else {
                let still_starting = active.running.contains_key(&detail.job.id);
                (None, None, still_starting)
            }
        };

        if let Some((owner_id, cancel_token, mut done_rx, preserve_wt)) = live_wait {
            // H2: Signal worker to preserve its isolated worktree so interactive takeover
            // launches inside the confined worktree instead of live `repo_root`.
            preserve_wt.store(true, Ordering::SeqCst);
            cancel_token.cancel();
            let wait_res = tokio::time::timeout(
                self.inner.cancel_wait_timeout,
                done_rx.wait_for(|&done| done),
            )
            .await;

            // Re-verify the lease is actually released before spawning an interactive terminal.
            let still_active_owner = {
                let active = self
                    .inner
                    .active
                    .lock()
                    .map_err(|_| JobError::LockPoisoned)?;
                initial_valid_conv_id
                    .as_deref()
                    .and_then(|cid| active.conversation_leases.get(cid).cloned())
                    .or_else(|| {
                        active
                            .running
                            .contains_key(&owner_id)
                            .then(|| owner_id.clone())
                    })
                    .or_else(|| {
                        active
                            .running
                            .contains_key(&detail.job.id)
                            .then(|| detail.job.id.clone())
                    })
            };

            if wait_res.is_err() || still_active_owner.is_some() {
                return Err(JobError::ConversationBusy {
                    job_id: still_active_owner.unwrap_or(owner_id),
                    conversation_id: initial_valid_conv_id.unwrap_or_else(|| detail.job.id.clone()),
                });
            }
        }

        // H2: Re-read `detail` AFTER any active worker exited so we observe the fresh
        // post-cancel `conversation_id`, `worktree_state`, and `worktree_path`!
        let detail = self.get_job(Some(&detail.job.id))?;
        let valid_conv_id = if worker_running_without_session {
            // K22: The starting worker was deliberately left running — never race a concurrent
            // harness resume against it even if a conversation_id arrived right after our check.
            None
        } else {
            detail
                .job
                .conversation_id
                .as_deref()
                .and_then(|raw| validate_conversation_id(raw).ok())
                .map(ToOwned::to_owned)
                .or(initial_valid_conv_id)
        };

        let home = self.effective_home_dir();
        let has_custom_home = self.inner.home_dir_override.is_some();
        let wt_root = self.effective_worktrees_root();
        let confined_wt = if detail.job.worktree_state.as_deref() == Some("pending_review") {
            detail
                .worktree_path
                .as_deref()
                .map(Path::new)
                .filter(|p| p.is_dir())
                .and_then(|p| worktree::verify_worktree_path_confined(p, &wt_root).ok())
        } else {
            None
        };
        let target_dir = if let Some(wt_dir) = confined_wt {
            wt_dir
        } else {
            validate_workdir_with_home(
                Some(Path::new(&detail.job.workdir)),
                self.inner.cfg.default_workdir.as_deref(),
                &self.inner.cfg.allowed_workdirs,
                detail.job.mode,
                &home,
            )?
        };
        let workdir_opt = target_dir.is_dir().then_some(target_dir.as_path());

        let harness_key = detail.job.harness.trim().to_ascii_lowercase();
        let registered_adapter = self.inner.adapters.get(&harness_key).cloned();

        if worker_running_without_session {
            info!(
                job_id = %detail.job.id,
                harness = %detail.job.harness,
                dir = %target_dir.display(),
                "job is still starting without conversation_id; opening folder without cancelling worker"
            );
        } else if let Some(ref cid) = valid_conv_id {
            if let Some(ref adapter) = registered_adapter {
                if adapter.is_available() {
                    let harness_for_check = harness_key.clone();
                    let cid_for_check = cid.clone();
                    let home_for_check = home.clone();
                    let session_likely_exists = tokio::task::spawn_blocking(move || {
                        harness_session_artifact_likely_exists(
                            &harness_for_check,
                            &cid_for_check,
                            &home_for_check,
                            has_custom_home,
                        )
                    })
                    .await
                    .unwrap_or(true);

                    if !session_likely_exists {
                        warn!(
                            job_id = %detail.job.id,
                            harness = %detail.job.harness,
                            conversation_id = %cid,
                            dir = %target_dir.display(),
                            "persisted harness session artifact missing on disk; falling back to project directory"
                        );
                    } else {
                        match adapter.open_in_terminal(cid, workdir_opt, detail.job.mode) {
                            Ok(()) => {
                                info!(
                                    job_id = %detail.job.id,
                                    harness = %detail.job.harness,
                                    dir = %target_dir.display(),
                                    "opened harness session in interactive terminal"
                                );
                                return Ok(detail.job);
                            }
                            Err(err) => {
                                warn!(
                                    job_id = %detail.job.id,
                                    harness = %detail.job.harness,
                                    dir = %target_dir.display(),
                                    error = %err,
                                    "failed to resume harness session in terminal; falling back to project directory"
                                );
                            }
                        }
                    }
                } else {
                    warn!(
                        job_id = %detail.job.id,
                        harness = %detail.job.harness,
                        dir = %target_dir.display(),
                        "harness unavailable for session resume; falling back to project directory"
                    );
                }
            } else {
                warn!(
                    job_id = %detail.job.id,
                    harness = %detail.job.harness,
                    dir = %target_dir.display(),
                    "harness adapter not registered for session resume; falling back to project directory"
                );
            }
        } else {
            info!(
                job_id = %detail.job.id,
                harness = %detail.job.harness,
                dir = %target_dir.display(),
                "job has no conversation_id yet; opening interactive terminal in project directory"
            );
        }

        let Some(existing_dir) = workdir_opt else {
            let msg = format!(
                "job workdir '{}' does not exist on disk",
                target_dir.display()
            );
            warn!(job_id = %detail.job.id, error = %msg, "cannot open fallback terminal");
            return Err(JobError::InvalidWorkdir(msg));
        };

        let fallback_res = match registered_adapter {
            Some(adapter) => adapter.open_directory_in_terminal(Some(existing_dir)),
            None => open_plain_terminal_with_sandbox_config(Some(existing_dir), &self.inner.cfg),
        };

        if let Err(err) = fallback_res {
            warn!(
                job_id = %detail.job.id,
                dir = %existing_dir.display(),
                error = %err,
                "failed to spawn interactive terminal for job"
            );
            return Err(JobError::Harness(err));
        }

        info!(
            job_id = %detail.job.id,
            dir = %existing_dir.display(),
            "opened interactive terminal in job directory"
        );
        Ok(detail.job)
    }

    /// Replace the review only on an explicit request. The Git work itself
    /// stays in place. Older UI cards cannot authorize this new snapshot.
    pub fn refresh_job_review(&self, job_id: &str) -> Result<JobDetail, JobError> {
        let _guard = self
            .inner
            .worktree_op_lock
            .lock()
            .map_err(|_| JobError::LockPoisoned)?;
        let id = self.resolve_job_id(job_id)?;
        let row = self.load_worktree_row(&id)?;
        if row.status.is_active() || row.worktree_state.as_deref() != Some("pending_review") {
            return Err(JobError::InvalidRequest(
                "This job has no pending review.".into(),
            ));
        }
        let (repo, wt, branch) = row.require_paths(&id)?;
        let path = worktree::verify_worktree_path_confined(&wt, &self.effective_worktrees_root())?;
        let diff = worktree::compute_worktree_diff(&repo, &path, &branch)?;
        let conn = self.inner.conn.lock().map_err(|_| JobError::LockPoisoned)?;
        let updated = conn.execute(
            "UPDATE jobs SET diff_stat = ?1, diff_preview = ?2, diff_tree_sha = ?3, review_id = ?4
             WHERE id = ?5 AND worktree_state = 'pending_review'",
            params![
                if diff.has_changes {
                    diff.stat_summary.as_str()
                } else {
                    "No changes yet"
                },
                diff.has_changes.then_some(diff.diff_preview),
                diff.has_changes.then_some(diff.diff_tree_sha),
                diff.review_id,
                id
            ],
        )?;
        if updated != 1 {
            return Err(JobError::InvalidRequest(
                "This job changed during review.".into(),
            ));
        }
        let detail = query_job_detail(&conn, &id)?;
        drop(conn);
        self.emit_progress_event(JobEvent::Updated(detail.job.clone()));
        Ok(detail)
    }

    /// Cleanly applies pending changes from a completed job's isolated git worktree onto the
    /// target repository, then removes the temporary worktree & branch and transitions
    /// `worktree_state` to `"applied"`.
    ///
    /// Uses the persisted `diff_tree_sha` captured at review time (preventing review->apply
    /// TOCTOU). If `git apply --check` detects any conflict, returns [`JobError::Worktree`]
    /// without modifying the repository and leaves `worktree_state == "pending_review"` with the
    /// worktree intact on disk.
    pub fn apply_job_changes(&self, job_id: Option<&str>) -> Result<JobSummary, JobError> {
        self.apply_job_review(job_id, None)
    }

    pub fn apply_job_review(
        &self,
        job_id: Option<&str>,
        expected: Option<&str>,
    ) -> Result<JobSummary, JobError> {
        let _op_guard = self
            .inner
            .worktree_op_lock
            .lock()
            .map_err(|_| JobError::LockPoisoned)?;
        let resolved_id = self.resolve_worktree_job_id(job_id)?;
        let wt_row = self.load_worktree_row(&resolved_id)?;

        if wt_row.status.is_active() {
            return Err(JobError::InvalidRequest(format!(
                "cannot apply worktree changes while job '{resolved_id}' is still running"
            )));
        }
        if wt_row.worktree_state.as_deref() != Some("pending_review") {
            let state = wt_row.worktree_state.as_deref().unwrap_or("none");
            return Err(JobError::InvalidRequest(format!(
                "job '{resolved_id}' has no pending worktree changes to apply (state: '{state}')"
            )));
        }

        let (repo_root, wt_path, branch) = wt_row.require_paths(&resolved_id)?;
        let review = wt_row.review(expected)?;
        let tree = wt_row.diff_tree_sha.as_deref().ok_or_else(|| {
            JobError::InvalidRequest(
                "No changes to apply. Refresh the review after editing.".into(),
            )
        })?;
        worktree::apply_reviewed_job(
            &repo_root,
            &wt_path,
            &branch,
            &self.effective_worktrees_root(),
            tree,
            review,
        )?;

        let updated = self.update_worktree_state(&resolved_id, "applied")?;
        self.emit_progress_event(JobEvent::Updated(updated.clone()));
        info!(job_id = %resolved_id, "applied isolated worktree changes to repository");
        Ok(updated)
    }

    /// Discards pending changes from a completed job's isolated git worktree, cleanly removing
    /// the temporary worktree (strictly under `~/.local/state/orca/worktrees/`) and branch, and
    /// transitions `worktree_state` to `"discarded"`.
    pub fn discard_job_changes(&self, job_id: Option<&str>) -> Result<JobSummary, JobError> {
        self.discard_job_review(job_id, None)
    }

    pub fn discard_job_review(
        &self,
        job_id: Option<&str>,
        expected: Option<&str>,
    ) -> Result<JobSummary, JobError> {
        let _op_guard = self
            .inner
            .worktree_op_lock
            .lock()
            .map_err(|_| JobError::LockPoisoned)?;
        let resolved_id = self.resolve_worktree_job_id(job_id)?;
        let wt_row = self.load_worktree_row(&resolved_id)?;

        if wt_row.status.is_active() {
            return Err(JobError::InvalidRequest(format!(
                "cannot discard worktree changes while job '{resolved_id}' is still running"
            )));
        }
        if wt_row.worktree_state.as_deref() != Some("pending_review") {
            let state = wt_row.worktree_state.as_deref().unwrap_or("none");
            return Err(JobError::InvalidRequest(format!(
                "job '{resolved_id}' has no pending worktree changes to discard (state: '{state}')"
            )));
        }

        let (repo_root, wt_path, branch) = wt_row.require_paths(&resolved_id)?;
        worktree::verify_pending_review(
            &repo_root,
            &wt_path,
            &branch,
            &self.effective_worktrees_root(),
            wt_row.review(expected)?,
        )?;
        worktree::discard_worktree_in_root(
            &repo_root,
            &wt_path,
            &branch,
            &self.effective_worktrees_root(),
        )?;

        let updated = self.update_worktree_state(&resolved_id, "discarded")?;
        self.emit_progress_event(JobEvent::Updated(updated.clone()));
        info!(job_id = %resolved_id, "discarded isolated worktree changes");
        Ok(updated)
    }

    /// Cancels all active jobs cleanly on daemon shutdown and waits briefly for cleanup.
    pub async fn shutdown(&self) {
        let handles: Vec<(CancellationToken, watch::Receiver<bool>)> = {
            let Ok(active) = self.inner.active.lock() else {
                warn!("active job state mutex poisoned during JobManager::shutdown");
                return;
            };
            active
                .running
                .values()
                .map(|h| (h.cancel.clone(), h.done_rx.clone()))
                .collect()
        };
        for (cancel, _) in &handles {
            cancel.cancel();
        }
        for (_, mut done_rx) in handles {
            let _ =
                tokio::time::timeout(Duration::from_secs(3), done_rx.wait_for(|&done| done)).await;
        }
    }

    /// Lists up to `limit` most recent jobs (newest first).
    pub fn list_jobs(&self, limit: usize) -> Result<Vec<JobSummary>, JobError> {
        let conn = self.inner.conn.lock().map_err(|_| JobError::LockPoisoned)?;
        let mut stmt = conn.prepare(
            r#"
            SELECT
                id, harness, conversation_id, title, goal, workdir, mode, effort, status,
                current_step, summary, error_text,
                created_at_utc, started_at_utc, finished_at_utc, duration_ms,
                worktree_state, diff_stat
            FROM jobs
            ORDER BY created_at_utc DESC, rowid DESC
            LIMIT ?1
            "#,
        )?;
        let rows = stmt.query_map(params![limit as i64], row_to_job_summary)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Lists all currently active (`queued` or `running`) jobs, newest first.
    pub fn active_jobs(&self) -> Result<Vec<JobSummary>, JobError> {
        let conn = self.inner.conn.lock().map_err(|_| JobError::LockPoisoned)?;
        let mut stmt = conn.prepare(
            r#"
            SELECT
                id, harness, conversation_id, title, goal, workdir, mode, effort, status,
                current_step, summary, error_text,
                created_at_utc, started_at_utc, finished_at_utc, duration_ms,
                worktree_state, diff_stat
            FROM jobs
            WHERE status IN ('queued', 'running')
            ORDER BY created_at_utc DESC, rowid DESC
            "#,
        )?;
        let rows = stmt.query_map([], row_to_job_summary)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Lists up to `limit` most recent terminal (`completed`, `failed`, `cancelled`) jobs, newest first.
    pub fn recent_terminal_jobs(&self, limit: usize) -> Result<Vec<JobSummary>, JobError> {
        let conn = self.inner.conn.lock().map_err(|_| JobError::LockPoisoned)?;
        let mut stmt = conn.prepare(
            r#"
            SELECT
                id, harness, conversation_id, title, goal, workdir, mode, effort, status,
                current_step, summary, error_text,
                created_at_utc, started_at_utc, finished_at_utc, duration_ms,
                worktree_state, diff_stat
            FROM jobs
            WHERE status IN ('completed', 'failed', 'cancelled')
            ORDER BY COALESCE(finished_at_utc, created_at_utc) DESC, rowid DESC
            LIMIT ?1
            "#,
        )?;
        let rows = stmt.query_map(params![limit as i64], row_to_job_summary)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Retrieves full [`JobDetail`] for `job_id` (supports full UUID or unique prefix >= 6 chars).
    /// Defaults to the most recently created job when `job_id` is `None`.
    pub fn get_job(&self, job_id: Option<&str>) -> Result<JobDetail, JobError> {
        let resolved_id = match job_id.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => self.resolve_job_id(raw)?,
            None => self.latest_job_id()?,
        };

        let conn = self.inner.conn.lock().map_err(|_| JobError::LockPoisoned)?;
        let mut stmt = conn.prepare(
            r#"
            SELECT
                id, harness, conversation_id, title, goal, workdir, mode, effort, status,
                current_step, steps_json, summary, full_response, error_text,
                created_at_utc, started_at_utc, finished_at_utc, duration_ms,
                worktree_state, diff_stat, diff_preview, worktree_path, worktree_branch, review_id
            FROM jobs
            WHERE id = ?1
            "#,
        )?;
        stmt.query_row(params![resolved_id], row_to_job_detail)
            .optional()?
            .ok_or_else(|| JobError::NotFound(resolved_id))
    }

    /// Deletes settled jobs strictly older than `days` days (zero means keep forever).
    pub fn prune_older_than(&self, days: u32) -> Result<usize, JobError> {
        self.prune_older_than_at(days, Utc::now())
    }

    /// Deterministic variant of [`Self::prune_older_than`] parameterized by `now` (for tests).
    pub fn prune_older_than_at(&self, days: u32, now: DateTime<Utc>) -> Result<usize, JobError> {
        if days == 0 {
            return Ok(0);
        }
        self.purge_at(Some(days), now)
    }

    /// Remove old job history, preserving all unfinished work. A completed,
    /// failed or cancelled worker may still have a review awaiting a decision.
    pub fn purge(&self, older_than_days: Option<u32>) -> Result<usize, JobError> {
        self.purge_at(older_than_days, Utc::now())
    }

    /// Record retention never grants permission to discard edits. Only
    /// an explicit review can resolve a pending worktree. Keep unrecognized
    /// states as well so an older client cannot orphan work it cannot read.
    pub fn purge_at(
        &self,
        older_than_days: Option<u32>,
        now: DateTime<Utc>,
    ) -> Result<usize, JobError> {
        const SETTLED: &str = "status IN ('completed','failed','cancelled')
            AND (worktree_state IN ('none','applied','discarded')
                 OR (worktree_state IS NULL AND worktree_path IS NULL))";
        let cutoff = older_than_days
            .map(|days| {
                chrono::Duration::try_days(i64::from(days))
                    .and_then(|d| now.checked_sub_signed(d))
                    .ok_or_else(|| {
                        JobError::InvalidRequest(format!(
                            "older_than_days value {days} is out of representable date range"
                        ))
                    })
            })
            .transpose()?;
        let mut conn = self.inner.conn.lock().map_err(|_| JobError::LockPoisoned)?;
        // Keep selection and deletion together, including for another
        // process using the same database. Never visit a filesystem path.
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let deleted = if let Some(before) = cutoff {
            let ids = {
                let mut query = tx.prepare(&format!(
                    "SELECT id, created_at_utc FROM jobs WHERE {SETTLED}"
                ))?;
                let mut rows = query.query([])?;
                let mut ids = Vec::new();
                while let Some(row) = rows.next()? {
                    let ts: String = row.get(1)?;
                    if DateTime::parse_from_rfc3339(&ts).is_ok_and(|at| at < before) {
                        ids.push(row.get::<_, String>(0)?);
                    }
                }
                ids
            };
            let mut delete = tx.prepare("DELETE FROM jobs WHERE id = ?1")?;
            let mut count = 0;
            for id in ids {
                count += delete.execute([id])?;
            }
            count
        } else {
            tx.execute(&format!("DELETE FROM jobs WHERE {SETTLED}"), [])?
        };
        tx.commit()?;

        if deleted > 0 && self.inner.db_path.is_some() {
            if let Err(err) = conn.execute_batch("VACUUM;") {
                warn!(error = %err, "SQLite VACUUM after jobs retention purge failed");
            }
            if let Err(err) = conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);") {
                warn!(error = %err, "SQLite WAL truncate checkpoint after jobs retention purge failed");
            }
        }
        Ok(deleted)
    }

    fn maybe_opportunistic_prune_async(&self) {
        if self.inner.retention_days == 0 {
            return;
        }
        let should_prune = match self.inner.last_pruned.lock() {
            Ok(mut guard) => {
                let due = guard
                    .map(|t| t.elapsed() >= AUTO_PRUNE_INTERVAL)
                    .unwrap_or(true);
                if due {
                    *guard = Some(Instant::now());
                }
                due
            }
            Err(_) => {
                warn!("last_pruned mutex poisoned during opportunistic jobs prune check");
                false
            }
        };
        if should_prune {
            // M6: Offload retention pruning (which may invoke git worktree cleanup) off Tokio workers.
            let mgr = self.clone();
            let days = self.inner.retention_days;
            tokio::task::spawn_blocking(move || {
                let _ = mgr.prune_older_than(days);
            });
        }
    }

    fn resolve_adapter(&self, harness_name: &str) -> Result<Arc<dyn HarnessAdapter>, JobError> {
        let key = harness_name.trim().to_ascii_lowercase();
        let adapter = self
            .inner
            .adapters
            .get(&key)
            .cloned()
            .ok_or_else(|| JobError::HarnessUnavailable(harness_name.to_string()))?;
        if !adapter.is_available() {
            return Err(JobError::HarnessUnavailable(harness_name.to_string()));
        }
        Ok(adapter)
    }

    /// Returns the effective home directory used by workdir validation and expansion.
    pub fn effective_home_dir(&self) -> PathBuf {
        if let Some(ref custom) = self.inner.home_dir_override {
            return custom.clone();
        }
        std::env::var("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("/tmp"))
    }

    fn effective_usage_dir(&self) -> PathBuf {
        self.inner
            .cfg
            .usage_dir
            .clone()
            .unwrap_or_else(default_agent_usage_dir)
    }

    fn effective_worktrees_root(&self) -> PathBuf {
        self.inner
            .worktrees_root_override
            .clone()
            .unwrap_or_else(default_worktrees_dir)
    }

    fn resolve_worktree_job_id(&self, job_id: Option<&str>) -> Result<String, JobError> {
        if let Some(raw) = job_id.map(str::trim).filter(|s| !s.is_empty()) {
            return self.resolve_job_id(raw);
        }
        let conn = self.inner.conn.lock().map_err(|_| JobError::LockPoisoned)?;
        let mut query =
            conn.prepare("SELECT id FROM jobs WHERE worktree_state = 'pending_review' LIMIT 2")?;
        let ids = query
            .query_map([], |row| row.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        match ids.as_slice() {
            [id] => Ok(id.clone()),
            [] => Err(JobError::InvalidRequest(
                "There are no pending edits.".into(),
            )),
            _ => Err(JobError::InvalidRequest(
                "Several jobs have pending edits. Choose a job in Activity or specify its ID."
                    .into(),
            )),
        }
    }

    fn load_worktree_row(&self, job_id: &str) -> Result<WorktreeRow, JobError> {
        let conn = self.inner.conn.lock().map_err(|_| JobError::LockPoisoned)?;
        conn.query_row(
            r#"
            SELECT status, repo_root, worktree_path, worktree_branch, worktree_state, diff_tree_sha, review_id
            FROM jobs
            WHERE id = ?1
            "#,
            params![job_id],
            |r| {
                let status_raw: String = r.get(0)?;
                Ok(WorktreeRow {
                    status: JobStatus::from_str(&status_raw).unwrap_or(JobStatus::Failed),
                    repo_root: r.get(1)?,
                    worktree_path: r.get(2)?,
                    worktree_branch: r.get(3)?,
                    worktree_state: r.get(4)?,
                    diff_tree_sha: r.get(5)?,
                    review_id: r.get(6)?,
                })
            },
        )
        .optional()?
        .ok_or_else(|| JobError::NotFound(job_id.to_string()))
    }

    fn update_worktree_state(&self, job_id: &str, new_state: &str) -> Result<JobSummary, JobError> {
        let conn = self.inner.conn.lock().map_err(|_| JobError::LockPoisoned)?;
        conn.execute(
            "UPDATE jobs SET worktree_state = ?1 WHERE id = ?2",
            params![new_state, job_id],
        )?;
        query_job_summary(&conn, job_id)
    }

    fn latest_job_id(&self) -> Result<String, JobError> {
        let conn = self.inner.conn.lock().map_err(|_| JobError::LockPoisoned)?;
        conn.query_row(
            "SELECT id FROM jobs ORDER BY created_at_utc DESC, rowid DESC LIMIT 1",
            [],
            |r| r.get::<_, String>(0),
        )
        .optional()?
        .ok_or_else(|| JobError::NotFound("no jobs recorded yet".to_string()))
    }

    fn resolve_job_id(&self, id_or_prefix: &str) -> Result<String, JobError> {
        let conn = self.inner.conn.lock().map_err(|_| JobError::LockPoisoned)?;
        if let Some(exact) = conn
            .query_row(
                "SELECT id FROM jobs WHERE id = ?1",
                params![id_or_prefix],
                |r| r.get::<_, String>(0),
            )
            .optional()?
        {
            return Ok(exact);
        }

        if id_or_prefix.len() >= 6 {
            let escaped = escape_like_prefix(id_or_prefix);
            let pattern = format!("{escaped}%");
            let mut stmt = conn.prepare("SELECT id FROM jobs WHERE id LIKE ?1 ESCAPE '\\'")?;
            let matches: Vec<String> = stmt
                .query_map(params![pattern], |r| r.get::<_, String>(0))?
                .collect::<Result<_, _>>()?;
            if matches.len() == 1 {
                return Ok(matches.into_iter().next().unwrap());
            } else if matches.len() > 1 {
                return Err(JobError::AmbiguousId(
                    id_or_prefix.to_string(),
                    matches.len(),
                ));
            }
        }
        Err(JobError::NotFound(id_or_prefix.to_string()))
    }

    /// Atomically transfers single-owner worktree custody from `parent_job_id` (verifying it is
    /// still `pending_review` under `worktree_op_lock`) to the newly inserted follow-up job row.
    fn insert_job_row_with_worktree_transfer(
        &self,
        job: &JobSummary,
        worktree: Option<&WorktreeHandle>,
        parent_job_id: &str,
    ) -> Result<Option<JobSummary>, JobError> {
        let _op_guard = self
            .inner
            .worktree_op_lock
            .lock()
            .map_err(|_| JobError::LockPoisoned)?;

        let wt_path = worktree.map(|w| w.worktree_path.to_string_lossy().to_string());
        let wt_branch = worktree.map(|w| w.branch.as_str());
        let repo_root = worktree.map(|w| w.repo_root.to_string_lossy().to_string());
        let wt_state = job.worktree_state.as_deref().unwrap_or("none");

        let mut conn = self.inner.conn.lock().map_err(|_| JobError::LockPoisoned)?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let parent_state: Option<String> = tx
            .query_row(
                "SELECT worktree_state FROM jobs WHERE id = ?1",
                params![parent_job_id],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        if parent_state.as_deref() != Some("pending_review") {
            return Err(JobError::InvalidRequest(format!(
                "parent job '{parent_job_id}' worktree is no longer pending_review (state: '{}')",
                parent_state.as_deref().unwrap_or("none")
            )));
        }

        tx.execute(
            r#"
            UPDATE jobs
            SET worktree_state = 'none',
                worktree_path = NULL,
                worktree_branch = NULL,
                repo_root = NULL,
                review_id = NULL, diff_tree_sha = NULL
            WHERE id = ?1
            "#,
            params![parent_job_id],
        )?;

        tx.execute(
            r#"
            INSERT INTO jobs (
                id, harness, conversation_id, title, goal, workdir, mode, effort, status,
                current_step, steps_json, summary, full_response, error_text,
                created_at_utc, started_at_utc, finished_at_utc, duration_ms,
                worktree_path, worktree_branch, repo_root, diff_stat, diff_preview, worktree_state,
                diff_tree_sha
            ) VALUES (
                ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9,
                ?10, ?11, ?12, ?13, ?14,
                ?15, ?16, ?17, ?18,
                ?19, ?20, ?21, ?22, ?23, ?24,
                ?25
            )
            "#,
            params![
                job.id,
                job.harness,
                job.conversation_id,
                job.title,
                job.goal,
                job.workdir,
                job.mode.as_str(),
                job.effort.as_str(),
                job.status.as_str(),
                job.current_step,
                "[]",
                job.summary,
                Option::<String>::None,
                job.error_text,
                job.created_at_utc,
                job.started_at_utc,
                job.finished_at_utc,
                job.duration_ms,
                wt_path,
                wt_branch,
                repo_root,
                job.diff_stat,
                Option::<String>::None,
                wt_state,
                Option::<String>::None,
            ],
        )?;

        tx.commit()?;
        let parent_summary = query_job_summary(&conn, parent_job_id).ok();
        Ok(parent_summary)
    }

    fn insert_job_row(
        &self,
        job: &JobSummary,
        worktree: Option<&WorktreeHandle>,
    ) -> Result<(), JobError> {
        let wt_path = worktree.map(|w| w.worktree_path.to_string_lossy().to_string());
        let wt_branch = worktree.map(|w| w.branch.as_str());
        let repo_root = worktree.map(|w| w.repo_root.to_string_lossy().to_string());
        let wt_state = job.worktree_state.as_deref().unwrap_or("none");

        let conn = self.inner.conn.lock().map_err(|_| JobError::LockPoisoned)?;
        conn.execute(
            r#"
            INSERT INTO jobs (
                id, harness, conversation_id, title, goal, workdir, mode, effort, status,
                current_step, steps_json, summary, full_response, error_text,
                created_at_utc, started_at_utc, finished_at_utc, duration_ms,
                worktree_path, worktree_branch, repo_root, diff_stat, diff_preview, worktree_state,
                diff_tree_sha
            ) VALUES (
                ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9,
                ?10, ?11, ?12, ?13, ?14,
                ?15, ?16, ?17, ?18,
                ?19, ?20, ?21, ?22, ?23, ?24,
                ?25
            )
            "#,
            params![
                job.id,
                job.harness,
                job.conversation_id,
                job.title,
                job.goal,
                job.workdir,
                job.mode.as_str(),
                job.effort.as_str(),
                job.status.as_str(),
                job.current_step,
                "[]",
                job.summary,
                Option::<String>::None,
                job.error_text,
                job.created_at_utc,
                job.started_at_utc,
                job.finished_at_utc,
                job.duration_ms,
                wt_path,
                wt_branch,
                repo_root,
                job.diff_stat,
                Option::<String>::None,
                wt_state,
                Option::<String>::None,
            ],
        )?;
        Ok(())
    }

    fn mark_job_running(
        &self,
        job_id: &str,
        started_at_utc: &str,
        current_step: &str,
    ) -> Result<JobSummary, JobError> {
        let conn = self.inner.conn.lock().map_err(|_| JobError::LockPoisoned)?;
        conn.execute(
            "UPDATE jobs SET status = 'running', started_at_utc = ?1, current_step = ?2 WHERE id = ?3",
            params![started_at_utc, current_step, job_id],
        )?;
        query_job_summary(&conn, job_id)
    }

    fn update_job_progress(
        &self,
        job_id: &str,
        conversation_id: Option<&str>,
        current_step: &str,
        steps: &[JobStep],
    ) -> Result<JobSummary, JobError> {
        let steps_json = serde_json::to_string(steps)?;
        let conn = self.inner.conn.lock().map_err(|_| JobError::LockPoisoned)?;
        conn.execute(
            r#"
            UPDATE jobs
            SET conversation_id = COALESCE(?1, conversation_id),
                current_step = ?2,
                steps_json = ?3
            WHERE id = ?4 AND status IN ('queued', 'running')
            "#,
            params![conversation_id, current_step, steps_json, job_id],
        )?;
        query_job_summary(&conn, job_id)
    }

    fn finalize_job_row(
        &self,
        job_id: &str,
        fin: JobFinalization<'_>,
    ) -> Result<JobDetail, JobError> {
        let JobFinalization {
            status,
            conversation_id,
            steps,
            summary,
            full_response,
            error_text,
            finished_at_utc,
            duration_ms,
            wt,
        } = fin;
        let steps_json = serde_json::to_string(steps)?;
        let conn = self.inner.conn.lock().map_err(|_| JobError::LockPoisoned)?;
        if wt.clear_worktree_refs {
            conn.execute(
                r#"
                UPDATE jobs
                SET status = ?1,
                    conversation_id = COALESCE(?2, conversation_id),
                    current_step = NULL,
                    steps_json = ?3,
                    summary = ?4,
                    full_response = ?5,
                    error_text = ?6,
                    finished_at_utc = ?7,
                    duration_ms = ?8,
                    worktree_path = NULL,
                    worktree_branch = NULL,
                    repo_root = NULL,
                    diff_stat = ?9,
                    diff_preview = ?10,
                    worktree_state = ?11,
                    review_id = NULL, diff_tree_sha = NULL
                WHERE id = ?12
                "#,
                params![
                    status.as_str(),
                    conversation_id,
                    steps_json,
                    summary,
                    full_response,
                    error_text,
                    finished_at_utc,
                    duration_ms,
                    wt.diff_stat,
                    wt.diff_preview,
                    wt.worktree_state,
                    job_id,
                ],
            )?;
        } else {
            conn.execute(
                r#"
                UPDATE jobs
                SET status = ?1,
                    conversation_id = COALESCE(?2, conversation_id),
                    current_step = NULL,
                    steps_json = ?3,
                    summary = ?4,
                    full_response = ?5,
                    error_text = ?6,
                    finished_at_utc = ?7,
                    duration_ms = ?8,
                    diff_stat = ?9,
                    diff_preview = ?10,
                    worktree_state = ?11,
                    diff_tree_sha = ?12,
                    review_id = ?13
                WHERE id = ?14
                "#,
                params![
                    status.as_str(),
                    conversation_id,
                    steps_json,
                    summary,
                    full_response,
                    error_text,
                    finished_at_utc,
                    duration_ms,
                    wt.diff_stat,
                    wt.diff_preview,
                    wt.worktree_state,
                    wt.diff_tree_sha,
                    wt.review_id,
                    job_id,
                ],
            )?;
        }
        query_job_detail(&conn, job_id)
    }
}

struct ParentWorktreeTransfer {
    parent_job_id: String,
    handle: WorktreeHandle,
}

struct JobManagerOptions {
    db_path: Option<PathBuf>,
    cfg: JobsConfig,
    retention_days: u32,
    adapters: Vec<Arc<dyn HarnessAdapter>>,
    home_dir_override: Option<PathBuf>,
    worktrees_root_override: Option<PathBuf>,
    recover_orphans: bool,
    cancel_wait_timeout: Duration,
}

struct JobExecutionSpec {
    reviewed: Option<Arc<worktree::ReviewedWorkspace>>,
    adapter: Arc<dyn HarnessAdapter>,
    title: String,
    goal: String,
    workdir: PathBuf,
    mode: JobMode,
    effort: JobEffort,
    resume_conversation_id: Option<String>,
    fallback_note: Option<String>,
    parent_worktree_transfer: Option<ParentWorktreeTransfer>,
}

struct JobFinalization<'a> {
    status: JobStatus,
    conversation_id: Option<&'a str>,
    steps: &'a [JobStep],
    summary: Option<&'a str>,
    full_response: Option<&'a str>,
    error_text: Option<&'a str>,
    finished_at_utc: &'a str,
    duration_ms: i64,
    wt: &'a WorktreeFinalization,
}

struct WorktreeFinalization {
    worktree_state: String,
    diff_stat: Option<String>,
    diff_preview: Option<String>,
    diff_tree_sha: Option<String>,
    review_id: Option<String>,
    clear_worktree_refs: bool,
}

impl WorktreeFinalization {
    fn unavailable() -> Self {
        Self {
            worktree_state: "pending_review".into(),
            diff_stat: Some("Review unavailable. Inspect the worktree and refresh.".into()),
            ..Self::none(false)
        }
    }

    fn none(clear_worktree_refs: bool) -> Self {
        Self {
            worktree_state: "none".to_string(),
            diff_stat: None,
            diff_preview: None,
            diff_tree_sha: None,
            review_id: None,
            clear_worktree_refs,
        }
    }
}

struct WorktreeRow {
    status: JobStatus,
    repo_root: Option<String>,
    worktree_path: Option<String>,
    worktree_branch: Option<String>,
    worktree_state: Option<String>,
    diff_tree_sha: Option<String>,
    review_id: Option<String>,
}

impl WorktreeRow {
    fn review(&self, expected: Option<&str>) -> Result<&str, JobError> {
        let id = self.review_id.as_deref().filter(|id| !id.is_empty())
            .ok_or_else(|| JobError::InvalidRequest("This job needs a fresh review. Use Refresh review or orca-ctl job-review <id>.".into()))?;
        if expected.is_some_and(|value| id != value) {
            return Err(JobError::InvalidRequest(
                "This review changed. Check the latest changes first.".into(),
            ));
        }
        Ok(id)
    }

    fn require_paths(&self, job_id: &str) -> Result<(PathBuf, PathBuf, String), JobError> {
        let repo = self.repo_root.as_deref().ok_or_else(|| {
            JobError::InvalidRequest(format!("job '{job_id}' is missing repo_root metadata"))
        })?;
        let wt = self.worktree_path.as_deref().ok_or_else(|| {
            JobError::InvalidRequest(format!("job '{job_id}' is missing worktree_path metadata"))
        })?;
        let branch = self.worktree_branch.as_deref().ok_or_else(|| {
            JobError::InvalidRequest(format!(
                "job '{job_id}' is missing worktree_branch metadata"
            ))
        })?;
        Ok((PathBuf::from(repo), PathBuf::from(wt), branch.to_string()))
    }
}

pub fn resolve_project_folder(
    name: &str,
    cfg: &JobsConfig,
    home: &Path,
) -> Result<PathBuf, String> {
    use crate::projects::{key, valid_name};
    if !valid_name(name) {
        return Err("Please give just the project name.".into());
    }
    let needle = key(name);
    let aliases: Vec<_> = cfg
        .project_aliases
        .iter()
        .filter(|(spoken, _)| valid_name(spoken) && key(spoken) == needle)
        .map(|(_, target)| target)
        .collect();
    let mut matches = Vec::new();
    for root in &cfg.allowed_workdirs {
        let Ok(root) = validate_workdir_with_home(
            Some(root),
            None,
            &cfg.allowed_workdirs,
            JobMode::Execute,
            home,
        ) else {
            continue;
        };
        let Ok(entries) = std::fs::read_dir(&root) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(folder) = entry.file_name().into_string() else {
                continue;
            };
            if !valid_name(&folder)
                || (key(&folder) != needle
                    && !aliases.iter().any(|a| a.eq_ignore_ascii_case(&folder)))
            {
                continue;
            }
            if !entry.file_type().is_ok_and(|ty| ty.is_dir()) {
                continue;
            }
            if let Ok(canonical) = validate_workdir_with_home(
                Some(&entry.path()),
                None,
                &cfg.allowed_workdirs,
                JobMode::Execute,
                home,
            ) {
                if canonical.parent() == Some(root.as_path()) && !matches.contains(&canonical) {
                    matches.push(canonical);
                }
            }
        }
    }
    match matches.len() {
        0 => Err(format!(
            "I couldn't find a project called {name} in your work folders. Can you spell it?"
        )),
        1 => Ok(matches.remove(0)),
        _ => Err(format!(
            "More than one project matches {name}. Which folder do you mean?"
        )),
    }
}

/// Smartly resolves a voice/LLM-supplied `delegate_task` workdir hint against `cfg.default_workdir`
/// and `cfg.allowed_workdirs` BEFORE passing the result to [`validate_workdir`] (never bypassing
/// the filesystem jail!).
///
/// - `None`, `""`, `"~"`, `"~/"`, `"$HOME"`, or `$HOME` directly -> defaults cleanly to
///   `cfg.default_workdir` else the first existing directory in `cfg.allowed_workdirs` (e.g. `~/Work`).
/// - `"~/<name>"`, `"$HOME/<name>"`, or relative `"<name>"` when that path does not exist directly ->
///   checks `<allowed_dir>/<name>` (exact then single-component case-insensitive match), while
///   NEVER rewriting dotdirs (`~/.ssh`), `..` traversals, or paths outside `$HOME`.
pub fn resolve_delegate_workdir(raw: Option<&str>, cfg: &JobsConfig) -> Option<PathBuf> {
    let home = std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp"));
    resolve_delegate_workdir_with_home(
        raw,
        cfg.default_workdir.as_deref(),
        &cfg.allowed_workdirs,
        &home,
    )
}

/// Pure, testable variant of [`resolve_delegate_workdir`] parameterized by `home_dir`.
pub fn resolve_delegate_workdir_with_home(
    raw: Option<&str>,
    default_workdir: Option<&Path>,
    allowed_workdirs: &[PathBuf],
    home_dir: &Path,
) -> Option<PathBuf> {
    let expanded_roots = collect_candidate_roots(default_workdir, allowed_workdirs, home_dir);
    let default_root = || -> Option<PathBuf> {
        if let Some(def) = default_workdir.filter(|p| !p.as_os_str().is_empty()) {
            return Some(expand_tilde_with_home(def, home_dir));
        }
        expanded_roots
            .iter()
            .find(|p| p.is_dir())
            .or_else(|| expanded_roots.first())
            .cloned()
    };

    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return default_root();
    };

    if matches!(trimmed, "~" | "~/" | "$HOME" | "${HOME}") {
        return default_root();
    }

    let raw_path = Path::new(trimmed);
    let has_parent_traversal = raw_path
        .components()
        .any(|c| matches!(c, Component::ParentDir));
    let expanded = expand_tilde_with_home(raw_path, home_dir);

    // Never rewrite paths containing `..` traversal; let `validate_workdir` reject them directly.
    if has_parent_traversal {
        return Some(expanded);
    }

    // Direct `$HOME` path (e.g. "/home/user" or "/home/user/") defaults cleanly to ~/Work.
    let home_norm = home_dir.to_string_lossy();
    let home_trimmed = home_norm.trim_end_matches('/');
    let exp_norm = expanded.to_string_lossy();
    let exp_trimmed = exp_norm.trim_end_matches('/');
    if !home_trimmed.is_empty() && exp_trimmed == home_trimmed {
        return default_root();
    }

    // Case A: relative path (e.g. "orca", "test", "Work/orca", "./orca") — resolve against
    // allowed roots first (never against orcad's arbitrary process CWD!).
    if !trimmed.starts_with('~') && raw_path.is_relative() {
        let cleaned_rel = trimmed.trim_start_matches("./");
        let rel_path = Path::new(cleaned_rel);
        if is_safe_project_subpath(rel_path) {
            if let Some(found) = find_in_roots(rel_path, &expanded_roots) {
                return Some(found);
            }
            let under_home = home_dir.join(rel_path);
            if under_home.is_dir() {
                return Some(under_home);
            }
        }
        return Some(PathBuf::from(trimmed));
    }

    // Case B: `"~/<rel>"` or `"$HOME/<rel>"`.
    // If the exact expanded path already exists on disk (e.g. ~/Work/orca or ~/Notes), keep it
    // verbatim so `validate_workdir` applies exact mode & dotdir policies!
    if expanded.is_dir() {
        return Some(expanded);
    }

    let maybe_rel: Option<PathBuf> = if let Some(rest) = trimmed.strip_prefix("~/") {
        Some(PathBuf::from(rest))
    } else {
        expanded.strip_prefix(home_dir).ok().map(Path::to_path_buf)
    };

    if let Some(rel) = maybe_rel {
        if is_safe_project_subpath(&rel) {
            if let Some(found) = find_in_roots(&rel, &expanded_roots) {
                return Some(found);
            }
        }
    }

    Some(expanded)
}

fn collect_candidate_roots(
    default_workdir: Option<&Path>,
    allowed_workdirs: &[PathBuf],
    home_dir: &Path,
) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(def) = default_workdir.filter(|p| !p.as_os_str().is_empty()) {
        roots.push(expand_tilde_with_home(def, home_dir));
    }
    for root in allowed_workdirs {
        let exp = expand_tilde_with_home(root, home_dir);
        if !roots.contains(&exp) {
            roots.push(exp);
        }
    }
    roots
}

fn is_safe_project_subpath(rel: &Path) -> bool {
    let mut saw_normal = false;
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => {
                let s = seg.to_string_lossy();
                if s.is_empty() || s.starts_with('.') {
                    return false;
                }
                saw_normal = true;
            }
            _ => return false,
        }
    }
    saw_normal
}

fn find_in_roots(rel: &Path, roots: &[PathBuf]) -> Option<PathBuf> {
    // 1. Exact subpath match inside each allowlisted root.
    for root in roots {
        if !root.is_dir() {
            continue;
        }
        let candidate = root.join(rel);
        if candidate.is_dir() {
            return Some(candidate);
        }
    }

    // 2. Single-component case-insensitive match (e.g. "Orca" -> "~/Work/orca").
    let mut comps = rel.components();
    if let (Some(Component::Normal(single)), None) = (comps.next(), comps.next()) {
        let wanted = single.to_string_lossy();
        for root in roots {
            let Ok(entries) = fs::read_dir(root) else {
                continue;
            };
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if name_str.starts_with('.') {
                    continue;
                }
                if name_str.eq_ignore_ascii_case(&wanted) && entry.path().is_dir() {
                    return Some(entry.path());
                }
            }
        }
    }

    None
}

/// Lists up to `max_projects` non-hidden project folder names directly under the primary
/// configured workspace root (default `~/Work`), ordered most-recently-modified first
/// (breaking ties alphabetically). Never reads any file contents!
pub fn list_workspace_projects(cfg: &JobsConfig, max_projects: usize) -> Vec<String> {
    let home = std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp"));
    list_workspace_projects_with_home(
        cfg.default_workdir.as_deref(),
        &cfg.allowed_workdirs,
        &home,
        max_projects,
    )
}

/// Pure, testable variant of [`list_workspace_projects`] parameterized by `home_dir`.
pub fn list_workspace_projects_with_home(
    default_workdir: Option<&Path>,
    allowed_workdirs: &[PathBuf],
    home_dir: &Path,
    max_projects: usize,
) -> Vec<String> {
    if max_projects == 0 {
        return Vec::new();
    }
    let roots = collect_candidate_roots(default_workdir, allowed_workdirs, home_dir);
    let Some(primary) = roots.iter().find(|p| p.is_dir()) else {
        return Vec::new();
    };
    let Ok(entries) = fs::read_dir(primary) else {
        return Vec::new();
    };

    let mut dirs: Vec<(std::time::SystemTime, String)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.is_empty() || name.starts_with('.') {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_dir() {
            continue;
        }
        let safe_name: String = name
            .chars()
            .filter(|c| !c.is_control() && !matches!(c, '<' | '>' | ',' | '\n' | '\r'))
            .take(64)
            .collect();
        if safe_name.is_empty() {
            continue;
        }
        let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
        dirs.push((mtime, safe_name));
    }

    dirs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    dirs.into_iter()
        .take(max_projects)
        .map(|(_, name)| name)
        .collect()
}

/// Formats the compact per-turn workdir hint injected into Gemini's prompt
/// (e.g. `"~/Work (projects: test, orca, demo-app)"` — folder names only, zero file contents!).
pub fn format_workdirs_context_hint(cfg: &JobsConfig) -> Option<String> {
    let home = std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp"));
    format_workdirs_context_hint_with_home(
        cfg.default_workdir.as_deref(),
        &cfg.allowed_workdirs,
        &home,
        12,
    )
}

/// Pure, testable variant of [`format_workdirs_context_hint`] parameterized by `home_dir`.
pub fn format_workdirs_context_hint_with_home(
    default_workdir: Option<&Path>,
    allowed_workdirs: &[PathBuf],
    home_dir: &Path,
    max_projects: usize,
) -> Option<String> {
    let roots = collect_candidate_roots(default_workdir, allowed_workdirs, home_dir);
    let primary = roots.iter().find(|p| p.is_dir())?;
    let display_root = if let Ok(rel) = primary.strip_prefix(home_dir) {
        if rel.as_os_str().is_empty() {
            "~".to_string()
        } else {
            format!("~/{}", rel.display())
        }
    } else {
        primary.display().to_string()
    };

    let projects = list_workspace_projects_with_home(
        default_workdir,
        allowed_workdirs,
        home_dir,
        max_projects,
    );
    if projects.is_empty() {
        Some(display_root)
    } else {
        Some(format!(
            "{display_root} (projects: {})",
            projects.join(", ")
        ))
    }
}

/// Validates and canonicalizes a job working directory against Orca's filesystem jail.
pub fn validate_workdir(
    raw: Option<&Path>,
    cfg: &JobsConfig,
    mode: JobMode,
) -> Result<PathBuf, JobError> {
    let home = std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp"));
    validate_workdir_with_home(
        raw,
        cfg.default_workdir.as_deref(),
        &cfg.allowed_workdirs,
        mode,
        &home,
    )
}

/// Pure, testable workdir jail validator parameterized by `home_dir`.
///
/// Rules enforced unconditionally:
/// 1. Path must exist, be a directory, and canonicalize cleanly (defeating `..` & symlink escapes).
/// 2. Must reside strictly under canonical `$HOME` (NEVER `$HOME` itself, NEVER `/etc` or outside `$HOME`).
/// 3. NEVER inside hard-denied sensitive directories (`~/.ssh`, `~/.gnupg`, `~/.config/orca`,
///    `~/.aws`, `~/.local/state/orca`, `~/.config/systemd`, `~/.local/bin`, `~/.kube`, `~/.docker`,
///    `~/.pki`, `~/.password-store`).
/// 4. Hidden dotdirs under `$HOME` are rejected unless explicitly listed in `allowed_workdirs`
///    (and never override rule 3).
/// 5. For `JobMode::Execute`, the canonicalized path MUST reside inside one of `allowed_workdirs`
///    (default `[~/Work]`).
pub fn validate_workdir_with_home(
    raw: Option<&Path>,
    default_workdir: Option<&Path>,
    allowed_workdirs: &[PathBuf],
    mode: JobMode,
    home_dir: &Path,
) -> Result<PathBuf, JobError> {
    let canon_home = fs::canonicalize(home_dir).map_err(|e| {
        JobError::InvalidWorkdir(format!(
            "cannot resolve HOME directory '{}': {e}",
            home_dir.display()
        ))
    })?;

    // Resolve allowlisted roots (tilde-expanded against `home_dir` and canonicalized).
    let mut canon_allowed: Vec<PathBuf> = Vec::new();
    for root in allowed_workdirs {
        let expanded = expand_tilde_with_home(root, home_dir);
        if let Ok(canon) = fs::canonicalize(&expanded) {
            if canon.is_dir() && canon.starts_with(&canon_home) && canon != canon_home {
                canon_allowed.push(canon);
            }
        }
    }

    // Determine candidate directory: explicit `raw` -> `default_workdir` -> first existing `allowed_workdirs`.
    let candidate = if let Some(explicit) = raw.filter(|p| !p.as_os_str().is_empty()) {
        expand_tilde_with_home(explicit, home_dir)
    } else if let Some(def) = default_workdir.filter(|p| !p.as_os_str().is_empty()) {
        expand_tilde_with_home(def, home_dir)
    } else if let Some(first_allowed) = canon_allowed.first() {
        first_allowed.clone()
    } else {
        return Err(JobError::InvalidWorkdir(
            "no workdir specified and no existing directory in jobs.allowed_workdirs".to_string(),
        ));
    };

    let canon_path = fs::canonicalize(&candidate).map_err(|e| {
        JobError::InvalidWorkdir(format!(
            "directory '{}' does not exist or cannot be resolved: {e}",
            candidate.display()
        ))
    })?;

    if !canon_path.is_dir() {
        return Err(JobError::InvalidWorkdir(format!(
            "'{}' is not a directory",
            canon_path.display()
        )));
    }

    if !canon_path.starts_with(&canon_home) {
        return Err(JobError::InvalidWorkdir(format!(
            "'{}' must reside under HOME ('{}')",
            canon_path.display(),
            canon_home.display()
        )));
    }

    if canon_path == canon_home {
        return Err(JobError::InvalidWorkdir(
            "running a job directly in $HOME is not permitted — choose a project directory under $HOME"
                .to_string(),
        ));
    }

    if crate::proc::protected_files()
        .iter()
        .any(|key| key.starts_with(&canon_path))
    {
        return Err(JobError::InvalidWorkdir(
            "The selected folder contains a provider key file.".into(),
        ));
    }

    // Hard denylist check (never overridable by config or mode).
    // Bidirectional overlap blocks BOTH sensitive directories themselves AND any ancestor
    // (such as `~/.config`, `~/.local`, `~/.local/state`) whose RW bind would shadow child masks.
    for denied_rel in HARD_DENIED_HOME_SUBPATHS {
        let raw_denied = canon_home.join(denied_rel);
        if canon_path == raw_denied
            || canon_path.starts_with(&raw_denied)
            || raw_denied.starts_with(&canon_path)
        {
            return Err(JobError::InvalidWorkdir(format!(
                "access to sensitive directory '~/{denied_rel}' (or its ancestor) is forbidden"
            )));
        }
        if let Ok(canon_denied) = fs::canonicalize(&raw_denied) {
            if canon_path == canon_denied
                || canon_path.starts_with(&canon_denied)
                || canon_denied.starts_with(&canon_path)
            {
                return Err(JobError::InvalidWorkdir(format!(
                    "access to sensitive directory '~/{denied_rel}' (or its ancestor) is forbidden"
                )));
            }
        }
    }

    let is_allowlisted = canon_allowed
        .iter()
        .any(|root| canon_path == *root || canon_path.starts_with(root));

    // Reject hidden dotdirs under $HOME unless explicitly allowlisted in jobs.allowed_workdirs.
    if let Ok(rel) = canon_path.strip_prefix(&canon_home) {
        let has_hidden_component = rel.components().any(|c| match c {
            Component::Normal(seg) => seg.to_string_lossy().starts_with('.'),
            _ => false,
        });
        if has_hidden_component && !is_allowlisted {
            return Err(JobError::InvalidWorkdir(format!(
                "hidden directory '{}' is not in jobs.allowed_workdirs",
                canon_path.display()
            )));
        }
    }

    // Execute mode strictly requires an allowlisted project root.
    if mode == JobMode::Execute && !is_allowlisted {
        return Err(JobError::InvalidWorkdir(format!(
            "execute mode requires workdir inside jobs.allowed_workdirs (default ~/Work); '{}' is not allowlisted",
            canon_path.display()
        )));
    }

    Ok(canon_path)
}

fn escape_like_prefix(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' | '%' | '_' => {
                out.push('\\');
                out.push(ch);
            }
            other => out.push(other),
        }
    }
    out
}

fn expand_tilde_with_home(path: &Path, home_dir: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    if s == "~" {
        return home_dir.to_path_buf();
    }
    if let Some(rest) = s.strip_prefix("~/") {
        return home_dir.join(rest);
    }
    path.to_path_buf()
}

/// Derives a concise, user-authored job title from `goal` (never from untrusted agent output).
pub fn derive_job_title(goal: &str) -> String {
    let clean = truncate_chars(goal, MAX_TITLE_CHARS);
    if clean.is_empty() {
        "Background task".to_string()
    } else {
        clean
    }
}

fn derive_followup_title(original_title: &str, message: &str) -> String {
    let base = truncate_chars(original_title, 36);
    let hint = truncate_chars(message, 24);
    if base.is_empty() {
        derive_job_title(message)
    } else if hint.is_empty() {
        format!("{base} (follow-up)")
    } else {
        truncate_chars(&format!("{base}: {hint}"), MAX_TITLE_CHARS)
    }
}

const EXPECTED_JOBS_INDEXES: &[&str] = &["idx_jobs_created_at_utc", "idx_jobs_status"];

/// Returns `true` iff the `jobs` table, all `WORKTREE_MIGRATION_COLUMNS`, and all expected
/// indexes already exist — allowing already-migrated databases to skip write locks on boot.
fn jobs_schema_is_current(conn: &Connection) -> Result<bool, JobError> {
    let mut stmt = conn.prepare("PRAGMA table_info(jobs)")?;
    let existing_cols: HashSet<String> = stmt
        .query_map([], |r| r.get::<_, String>(1))?
        .collect::<Result<_, _>>()?;
    drop(stmt);

    if existing_cols.is_empty()
        || !existing_cols.contains("id")
        || !WORKTREE_MIGRATION_COLUMNS
            .iter()
            .all(|&(col_name, _)| existing_cols.contains(col_name))
    {
        return Ok(false);
    }

    let mut idx_stmt =
        conn.prepare("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'jobs'")?;
    let existing_indexes: HashSet<String> = idx_stmt
        .query_map([], |r| r.get::<_, String>(0))?
        .collect::<Result<_, _>>()?;
    drop(idx_stmt);

    Ok(EXPECTED_JOBS_INDEXES
        .iter()
        .all(|idx| existing_indexes.contains(*idx)))
}

fn configure_and_migrate(conn: &mut Connection, enable_wal: bool) -> Result<(), JobError> {
    // Use the exact same crash-consistent PRAGMA protocol as `Ledger`:
    // 1. `busy_timeout = 5000` FIRST (before WAL)
    // 2. WAL with jittered retry/backoff + `synchronous = NORMAL`
    // 3. `secure_delete = ON` + `foreign_keys = ON`
    crate::ledger::configure_sqlite_writer_pragmas(conn, enable_wal)?;

    // Fast path: skip write locks completely when all expected columns and indexes already exist.
    if jobs_schema_is_current(conn)? {
        return Ok(());
    }

    // Serialize `JOBS_SCHEMA_SQL` + `ensure_worktree_columns` inside a single
    // `BEGIN IMMEDIATE ... COMMIT` write transaction, re-checking inside the write lock so
    // concurrent `Ledger::open` / `JobManager::open` callers on the same `ledger.db` never race.
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    if !jobs_schema_is_current(&tx)? {
        tx.execute_batch(JOBS_SCHEMA_SQL)?;
        ensure_worktree_columns(&tx)?;
    }
    tx.commit()?;
    Ok(())
}

/// Idempotently migrates existing Slice 1A `jobs` tables by adding nullable Slice 1B worktree
/// columns without disturbing any existing rows.
fn ensure_worktree_columns(conn: &Connection) -> Result<(), JobError> {
    let mut stmt = conn.prepare("PRAGMA table_info(jobs)")?;
    let existing: HashSet<String> = stmt
        .query_map([], |r| r.get::<_, String>(1))?
        .collect::<Result<_, _>>()?;
    drop(stmt);

    for &(col_name, alter_sql) in WORKTREE_MIGRATION_COLUMNS {
        if !existing.contains(col_name) {
            conn.execute_batch(alter_sql)?;
        }
    }
    Ok(())
}

/// Shared worktree diff/review inspection helper used by normal job completion, cancellation,
/// failure, and startup orphan recovery.
///
/// Preserves the worktree as `pending_review` (with immutable `diff_tree_sha` + diff preview)
/// whenever real edits exist (or `preserve_even_if_empty` is requested), and discards clean,
/// broken, or tampered worktrees cleanly.
fn inspect_or_discard_worktree(
    repo_root: &Path,
    worktree_path: &Path,
    branch: &str,
    worktrees_root: &Path,
    preserve_even_if_empty: bool,
) -> Result<WorktreeFinalization, String> {
    match worktree::compute_worktree_diff(repo_root, worktree_path, branch) {
        Ok(diff) if diff.has_changes => Ok(WorktreeFinalization {
            worktree_state: "pending_review".to_string(),
            diff_stat: Some(diff.stat_summary),
            diff_preview: Some(diff.diff_preview),
            diff_tree_sha: Some(diff.diff_tree_sha),
            review_id: Some(diff.review_id),
            clear_worktree_refs: false,
        }),
        Ok(diff) if preserve_even_if_empty => Ok(WorktreeFinalization {
            worktree_state: "pending_review".to_string(),
            diff_stat: Some("No changes yet".to_string()),
            diff_preview: None,
            diff_tree_sha: None,
            review_id: Some(diff.review_id),
            clear_worktree_refs: false,
        }),
        Ok(_) => {
            let _ = worktree::discard_worktree_in_root(
                repo_root,
                worktree_path,
                branch,
                worktrees_root,
            );
            Ok(WorktreeFinalization::none(true))
        }
        Err(WorktreeError::TamperedWorktree(reason)) => {
            warn!(
                worktree = %worktree_path.display(),
                reason = %reason,
                "SECURITY: discarding tampered isolated git worktree"
            );
            let _ = worktree::discard_worktree_in_root(
                repo_root,
                worktree_path,
                branch,
                worktrees_root,
            );
            Err(format!(
                "security check failed: isolated worktree .git tampered ({reason})"
            ))
        }
        Err(err) => {
            warn!(
                worktree = %worktree_path.display(),
                error = %err,
                "failed to compute git worktree diff, keeping edits for manual review"
            );
            Ok(WorktreeFinalization::unavailable())
        }
    }
}

fn recover_orphaned_jobs(conn: &Connection, worktrees_root: &Path) -> Result<usize, JobError> {
    // Fast path: avoid acquiring any write lock on clean startup when no orphaned jobs exist.
    let has_orphans: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM jobs WHERE status IN ('queued', 'running'))",
        [],
        |r| r.get::<_, i32>(0),
    )? != 0;
    if !has_orphans {
        return Ok(0);
    }

    let now_utc = Utc::now().to_rfc3339();
    // Inspect isolated worktrees owned by crashed `queued`/`running` jobs so partial code edits
    // survive daemon restarts as `pending_review` instead of being discarded; clean up only
    // empty, missing, tampered, or unconfined worktrees.
    let orphaned_wts: Vec<(String, String, String, String)> = {
        let mut stmt = conn.prepare(
            "SELECT id, repo_root, worktree_path, worktree_branch FROM jobs \
             WHERE status IN ('queued', 'running') \
               AND repo_root IS NOT NULL AND worktree_path IS NOT NULL AND worktree_branch IS NOT NULL",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
            ))
        })?;
        rows.collect::<Result<Vec<_>, _>>()?
    };

    let mut handled_updated = 0usize;
    for (job_id, repo, wt, branch) in orphaned_wts {
        let repo_path = Path::new(&repo);
        let wt_path = Path::new(&wt);
        let confined_existing = wt_path.is_dir()
            && worktree::verify_worktree_path_confined(wt_path, worktrees_root).is_ok();
        if confined_existing {
            match inspect_or_discard_worktree(repo_path, wt_path, &branch, worktrees_root, false) {
                Ok(outcome) if outcome.worktree_state == "pending_review" => {
                    let changed = conn.execute(
                        r#"
                        UPDATE jobs
                        SET status = 'failed',
                            current_step = NULL,
                            error_text = COALESCE(
                                error_text,
                                'Interrupted by daemon restart — partial changes preserved for review'
                            ),
                            finished_at_utc = COALESCE(finished_at_utc, ?1),
                            diff_stat = ?2,
                            diff_preview = ?3,
                            worktree_state = 'pending_review',
                            diff_tree_sha = ?4,
                            review_id = ?5
                        WHERE id = ?6 AND status IN ('queued', 'running')
                        "#,
                        params![
                            now_utc,
                            outcome.diff_stat,
                            outcome.diff_preview,
                            outcome.diff_tree_sha,
                            outcome.review_id,
                            job_id,
                        ],
                    )?;
                    handled_updated = handled_updated.saturating_add(changed);
                }
                Ok(_) => {
                    // Clean/empty worktree (or diff error) already discarded; bulk UPDATE clears refs.
                }
                Err(tamper_msg) => {
                    let err_text = truncate_chars(&tamper_msg, 512);
                    let changed = conn.execute(
                        r#"
                        UPDATE jobs
                        SET status = 'failed',
                            current_step = NULL,
                            error_text = COALESCE(error_text, ?1),
                            finished_at_utc = COALESCE(finished_at_utc, ?2),
                            worktree_path = NULL,
                            worktree_branch = NULL,
                            repo_root = NULL,
                            diff_stat = NULL,
                            diff_preview = NULL,
                            review_id = NULL, diff_tree_sha = NULL,
                            worktree_state = 'none'
                        WHERE id = ?3 AND status IN ('queued', 'running')
                        "#,
                        params![err_text, now_utc, job_id],
                    )?;
                    handled_updated = handled_updated.saturating_add(changed);
                }
            }
        } else {
            let _ = worktree::discard_worktree_in_root(repo_path, wt_path, &branch, worktrees_root);
        }
    }

    let updated = conn.execute(
        r#"
        UPDATE jobs
        SET status = 'failed',
            current_step = NULL,
            error_text = COALESCE(error_text, 'Interrupted by daemon restart'),
            finished_at_utc = COALESCE(finished_at_utc, ?1),
            worktree_path = NULL,
            worktree_branch = NULL,
            repo_root = NULL,
            diff_stat = NULL,
            diff_preview = NULL,
            review_id = NULL, diff_tree_sha = NULL,
            worktree_state = 'none'
        WHERE status IN ('queued', 'running')
        "#,
        params![now_utc],
    )?;
    Ok(handled_updated.saturating_add(updated))
}

fn query_job_summary(conn: &Connection, job_id: &str) -> Result<JobSummary, JobError> {
    conn.query_row(
        r#"
        SELECT
            id, harness, conversation_id, title, goal, workdir, mode, effort, status,
            current_step, summary, error_text,
            created_at_utc, started_at_utc, finished_at_utc, duration_ms,
            worktree_state, diff_stat
        FROM jobs
        WHERE id = ?1
        "#,
        params![job_id],
        row_to_job_summary,
    )
    .optional()?
    .ok_or_else(|| JobError::NotFound(job_id.to_string()))
}

fn query_job_detail(conn: &Connection, job_id: &str) -> Result<JobDetail, JobError> {
    conn.query_row(
        r#"
        SELECT
            id, harness, conversation_id, title, goal, workdir, mode, effort, status,
            current_step, steps_json, summary, full_response, error_text,
            created_at_utc, started_at_utc, finished_at_utc, duration_ms,
            worktree_state, diff_stat, diff_preview, worktree_path, worktree_branch, review_id
        FROM jobs
        WHERE id = ?1
        "#,
        params![job_id],
        row_to_job_detail,
    )
    .optional()?
    .ok_or_else(|| JobError::NotFound(job_id.to_string()))
}

fn row_to_job_summary(row: &rusqlite::Row<'_>) -> rusqlite::Result<JobSummary> {
    let mode_raw: String = row.get(6)?;
    let effort_raw: String = row.get(7)?;
    let status_raw: String = row.get(8)?;

    Ok(JobSummary {
        id: row.get(0)?,
        harness: row.get(1)?,
        conversation_id: row.get(2)?,
        title: row.get(3)?,
        goal: row.get(4)?,
        workdir: row.get(5)?,
        mode: JobMode::from_str(&mode_raw).unwrap_or(JobMode::Plan),
        effort: JobEffort::from_str(&effort_raw).unwrap_or(JobEffort::Medium),
        status: JobStatus::from_str(&status_raw).unwrap_or(JobStatus::Failed),
        current_step: row.get(9)?,
        summary: row.get(10)?,
        error_text: row.get(11)?,
        created_at_utc: row.get(12)?,
        started_at_utc: row.get(13)?,
        finished_at_utc: row.get(14)?,
        duration_ms: row.get(15)?,
        worktree_state: row.get(16)?,
        diff_stat: row.get(17)?,
    })
}

fn row_to_job_detail(row: &rusqlite::Row<'_>) -> rusqlite::Result<JobDetail> {
    let mode_raw: String = row.get(6)?;
    let effort_raw: String = row.get(7)?;
    let status_raw: String = row.get(8)?;
    let steps_raw: String = row.get(10)?;
    let steps: Vec<JobStep> = serde_json::from_str(&steps_raw).unwrap_or_default();

    Ok(JobDetail {
        job: JobSummary {
            id: row.get(0)?,
            harness: row.get(1)?,
            conversation_id: row.get(2)?,
            title: row.get(3)?,
            goal: row.get(4)?,
            workdir: row.get(5)?,
            mode: JobMode::from_str(&mode_raw).unwrap_or(JobMode::Plan),
            effort: JobEffort::from_str(&effort_raw).unwrap_or(JobEffort::Medium),
            status: JobStatus::from_str(&status_raw).unwrap_or(JobStatus::Failed),
            current_step: row.get(9)?,
            summary: row.get(11)?,
            error_text: row.get(13)?,
            created_at_utc: row.get(14)?,
            started_at_utc: row.get(15)?,
            finished_at_utc: row.get(16)?,
            duration_ms: row.get(17)?,
            worktree_state: row.get(18)?,
            diff_stat: row.get(19)?,
        },
        steps,
        full_response: row.get(12)?,
        diff_preview: row.get(20)?,
        worktree_path: row.get(21)?,
        worktree_branch: row.get(22)?,
        review_id: row.get(23)?,
    })
}

/// Authoritatively resolves `<repo_common_dir>/worktrees/<name>` for an isolated worktree
/// strictly from `repo_root` via [`worktree::resolve_trusted_worktree_git_dir`] (verifying
/// non-symlink bounded `gitdir`/`commondir`/`index`, `commondir == repo_common_dir`, absence of
/// injected `config`/`config.worktree`, and unmodified `<worktree_path>/.git`).
fn resolve_trusted_worktree_git_admin_dir(
    repo_root: &Path,
    worktree_path: &Path,
) -> Option<PathBuf> {
    worktree::resolve_trusted_worktree_git_dir(repo_root, worktree_path).ok()
}

/// Maximum directory entries inspected during conservative on-disk harness session pre-checks.
const MAX_SESSION_SCAN_ENTRIES: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionScanResult {
    Found,
    NotFound,
    Inconclusive,
}

fn dir_has_prefix_or_exact(dir: &Path, cid: &str, max_entries: usize) -> SessionScanResult {
    let Ok(entries) = fs::read_dir(dir) else {
        return SessionScanResult::Inconclusive;
    };
    let dot_prefix = format!("{cid}.");
    for (scanned, entry_res) in entries.enumerate() {
        if scanned >= max_entries {
            return SessionScanResult::Inconclusive;
        }
        let Ok(entry) = entry_res else {
            return SessionScanResult::Inconclusive;
        };
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == cid || name_str.starts_with(&dot_prefix) {
            return SessionScanResult::Found;
        }
    }
    SessionScanResult::NotFound
}

fn tree_contains_id_in_filename(
    root: &Path,
    cid: &str,
    max_depth: usize,
    max_entries: usize,
) -> SessionScanResult {
    let mut stack = vec![(root.to_path_buf(), 0usize)];
    let mut scanned = 0usize;

    while let Some((dir, depth)) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            return SessionScanResult::Inconclusive;
        };
        for entry_res in entries {
            if scanned >= max_entries {
                return SessionScanResult::Inconclusive;
            }
            scanned += 1;
            let Ok(entry) = entry_res else {
                return SessionScanResult::Inconclusive;
            };
            let name = entry.file_name();
            if name.to_string_lossy().contains(cid) {
                return SessionScanResult::Found;
            }
            if depth < max_depth {
                // Use symlink-safe `file_type()` so symlink loops can never recurse infinitely.
                match entry.file_type() {
                    Ok(ft) if ft.is_dir() => stack.push((entry.path(), depth + 1)),
                    Ok(_) => {}
                    Err(_) => return SessionScanResult::Inconclusive,
                }
            }
        }
    }
    SessionScanResult::NotFound
}

/// Conservative pre-check for whether a persisted harness session artifact still exists on disk
/// before launching a detached `--resume` terminal (K25).
///
/// Returns `false` ONLY when the harness's known on-disk session root directory exists under
/// `home` AND a complete, error-free scan finds no matching artifact for `conversation_id`.
/// Whenever the session root is absent, unreadable, truncated by the scan cap, or belongs to an
/// unknown harness, returns `true` so valid sessions stored elsewhere are never falsely skipped.
fn harness_session_artifact_likely_exists(
    harness_key: &str,
    conversation_id: &str,
    home: &Path,
    has_custom_home: bool,
) -> bool {
    let Ok(cid) = validate_conversation_id(conversation_id) else {
        return false;
    };

    match harness_key {
        "agy" => {
            let agy_cli_root = home.join(".gemini").join("antigravity-cli");
            let candidate_roots = [
                agy_cli_root.join("brain"),
                agy_cli_root.join("conversations"),
            ];
            let mut saw_existing_root = false;
            for root in &candidate_roots {
                if !root.is_dir() {
                    continue;
                }
                saw_existing_root = true;
                if root.join(cid).exists() {
                    return true;
                }
                match dir_has_prefix_or_exact(root, cid, MAX_SESSION_SCAN_ENTRIES) {
                    SessionScanResult::Found | SessionScanResult::Inconclusive => return true,
                    SessionScanResult::NotFound => {}
                }
            }
            !saw_existing_root
        }
        "claude" => {
            let claude_root = if !has_custom_home {
                std::env::var_os("CLAUDE_CONFIG_DIR")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
                    .unwrap_or_else(|| home.join(".claude"))
            } else {
                home.join(".claude")
            };
            let projects_root = claude_root.join("projects");
            if !projects_root.is_dir() {
                return true;
            }
            let jsonl_name = format!("{cid}.jsonl");
            if projects_root.join(&jsonl_name).exists() || projects_root.join(cid).exists() {
                return true;
            }
            let Ok(entries) = fs::read_dir(&projects_root) else {
                return true;
            };
            for (scanned, entry_res) in entries.enumerate() {
                if scanned >= MAX_SESSION_SCAN_ENTRIES {
                    return true;
                }
                let Ok(entry) = entry_res else {
                    return true;
                };
                let project_dir = entry.path();
                if project_dir.is_dir()
                    && (project_dir.join(&jsonl_name).exists() || project_dir.join(cid).exists())
                {
                    return true;
                }
            }
            false
        }
        "codex" => {
            let codex_root = if !has_custom_home {
                std::env::var_os("CODEX_HOME")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
                    .unwrap_or_else(|| home.join(".codex"))
            } else {
                home.join(".codex")
            };
            let candidate_roots = [
                codex_root.join("sessions"),
                codex_root.join("archived_sessions"),
            ];
            let mut saw_existing_root = false;
            for root in &candidate_roots {
                if !root.is_dir() {
                    continue;
                }
                saw_existing_root = true;
                match tree_contains_id_in_filename(root, cid, 4, MAX_SESSION_SCAN_ENTRIES) {
                    SessionScanResult::Found | SessionScanResult::Inconclusive => return true,
                    SessionScanResult::NotFound => {}
                }
            }
            !saw_existing_root
        }
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::harness::HarnessRunOutput;

    type TerminalOpenRecord = (String, Option<PathBuf>, JobMode);
    type TerminalOpensLog = Arc<Mutex<Vec<TerminalOpenRecord>>>;
    type OnRunHook = Arc<dyn Fn(&HarnessRunRequest) + Send + Sync>;

    struct MockAdapter {
        name: String,
        delay: Duration,
        conv_id: String,
        emit_conversation_id: bool,
        observed_requests: Arc<Mutex<Vec<HarnessRunRequest>>>,
        terminal_opens: TerminalOpensLog,
        directory_opens: Arc<Mutex<Vec<Option<PathBuf>>>>,
        fail_message: Option<String>,
        fail_open_in_terminal: Option<String>,
        fail_open_directory: Option<String>,
        ignore_cancel: bool,
        runs: Arc<AtomicUsize>,
        on_run: Option<OnRunHook>,
    }

    impl MockAdapter {
        fn new(conv_id: &str) -> Self {
            Self::named("agy", conv_id)
        }

        fn named(name: &str, conv_id: &str) -> Self {
            Self {
                name: name.to_string(),
                delay: Duration::from_millis(15),
                conv_id: conv_id.to_string(),
                emit_conversation_id: true,
                observed_requests: Arc::new(Mutex::new(Vec::new())),
                terminal_opens: Arc::new(Mutex::new(Vec::new())),
                directory_opens: Arc::new(Mutex::new(Vec::new())),
                fail_message: None,
                fail_open_in_terminal: None,
                fail_open_directory: None,
                ignore_cancel: false,
                runs: Arc::new(AtomicUsize::new(0)),
                on_run: None,
            }
        }

        fn without_conversation_id(mut self) -> Self {
            self.emit_conversation_id = false;
            self
        }

        fn with_open_in_terminal_failure(mut self, msg: &str) -> Self {
            self.fail_open_in_terminal = Some(msg.to_string());
            self
        }

        fn with_open_directory_failure(mut self, msg: &str) -> Self {
            self.fail_open_directory = Some(msg.to_string());
            self
        }

        fn with_delay(mut self, delay: Duration) -> Self {
            self.delay = delay;
            self
        }

        fn with_failure(mut self, msg: &str) -> Self {
            self.fail_message = Some(msg.to_string());
            self
        }

        fn ignoring_cancel(mut self) -> Self {
            self.ignore_cancel = true;
            self
        }

        fn with_on_run<F: Fn(&HarnessRunRequest) + Send + Sync + 'static>(mut self, f: F) -> Self {
            self.on_run = Some(Arc::new(f));
            self
        }
    }

    #[async_trait]
    impl HarnessAdapter for MockAdapter {
        fn name(&self) -> &str {
            &self.name
        }

        fn is_available(&self) -> bool {
            true
        }

        async fn run_job(
            &self,
            req: HarnessRunRequest,
            progress_tx: mpsc::Sender<HarnessProgress>,
            cancel: CancellationToken,
        ) -> Result<HarnessRunOutput, HarnessError> {
            self.runs.fetch_add(1, Ordering::SeqCst);
            self.observed_requests.lock().unwrap().push(req.clone());
            if let Some(ref hook) = self.on_run {
                hook(&req);
            }

            let cid_opt = if self.emit_conversation_id {
                Some(
                    req.resume_conversation_id
                        .clone()
                        .unwrap_or_else(|| self.conv_id.clone()),
                )
            } else {
                None
            };

            let step = JobStep {
                ts_utc: Utc::now().to_rfc3339(),
                label: "Reading src/main.rs".to_string(),
            };
            let _ = progress_tx
                .send(HarnessProgress {
                    conversation_id: cid_opt.clone(),
                    current_step: step.label.clone(),
                    step: Some(step.clone()),
                })
                .await;

            if self.ignore_cancel {
                tokio::time::sleep(self.delay).await;
            } else {
                tokio::select! {
                    _ = cancel.cancelled() => return Err(HarnessError::Cancelled),
                    _ = tokio::time::sleep(self.delay) => {}
                }
            }

            if let Some(ref msg) = self.fail_message {
                return Err(HarnessError::ProcessFailed {
                    exit_code: Some(1),
                    message: msg.clone(),
                });
            }

            Ok(HarnessRunOutput {
                conversation_id: cid_opt,
                summary: format!("Completed: {}", req.goal),
                full_response: format!("Full details for: {}", req.goal),
                steps: vec![step],
                duration_ms: 42,
            })
        }

        fn open_in_terminal(
            &self,
            conversation_id: &str,
            workdir: Option<&Path>,
            mode: JobMode,
        ) -> Result<(), HarnessError> {
            if let Some(ref msg) = self.fail_open_in_terminal {
                return Err(HarnessError::SpawnFailed(msg.clone()));
            }
            self.terminal_opens.lock().unwrap().push((
                conversation_id.to_string(),
                workdir.map(Path::to_path_buf),
                mode,
            ));
            Ok(())
        }

        fn open_directory_in_terminal(&self, workdir: Option<&Path>) -> Result<(), HarnessError> {
            if let Some(ref msg) = self.fail_open_directory {
                return Err(HarnessError::SpawnFailed(msg.clone()));
            }
            self.directory_opens
                .lock()
                .unwrap()
                .push(workdir.map(Path::to_path_buf));
            Ok(())
        }
    }

    fn make_fake_home() -> PathBuf {
        let home = std::env::temp_dir().join(format!("orca-fake-home-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(home.join("Work").join("orca")).unwrap();
        fs::create_dir_all(home.join("Notes")).unwrap();
        fs::create_dir_all(home.join(".ssh")).unwrap();
        fs::create_dir_all(home.join(".gnupg")).unwrap();
        fs::create_dir_all(home.join(".aws")).unwrap();
        fs::create_dir_all(home.join(".config").join("orca")).unwrap();
        fs::create_dir_all(home.join(".config").join("omarchy")).unwrap();
        home
    }

    fn cfg_for_home(home: &Path) -> JobsConfig {
        JobsConfig {
            allowed_workdirs: vec![home.join("Work")],
            usage_dir: Some(home.join(".test-usage")),
            ..JobsConfig::default()
        }
    }

    #[test]
    fn workdir_jail_enforces_home_denylist_dotdirs_and_execute_allowlist() {
        let home = make_fake_home();
        let allowed = vec![home.join("Work")];

        // Valid project under ~/Work succeeds in both Plan and Execute modes.
        let ok_plan = validate_workdir_with_home(
            Some(&home.join("Work/orca")),
            None,
            &allowed,
            JobMode::Plan,
            &home,
        )
        .unwrap();
        assert_eq!(ok_plan, fs::canonicalize(home.join("Work/orca")).unwrap());

        let ok_exec = validate_workdir_with_home(
            Some(&home.join("Work/orca")),
            None,
            &allowed,
            JobMode::Execute,
            &home,
        )
        .unwrap();
        assert_eq!(ok_exec, fs::canonicalize(home.join("Work/orca")).unwrap());

        // Non-dotdir outside ~/Work (~/Notes): allowed in Plan, rejected in Execute!
        assert!(validate_workdir_with_home(
            Some(&home.join("Notes")),
            None,
            &allowed,
            JobMode::Plan,
            &home,
        )
        .is_ok());
        assert!(validate_workdir_with_home(
            Some(&home.join("Notes")),
            None,
            &allowed,
            JobMode::Execute,
            &home,
        )
        .is_err());

        // Reject $HOME itself, /etc, and sensitive dotdirs in ALL modes.
        for bad in [
            home.clone(),
            PathBuf::from("/etc"),
            home.join(".ssh"),
            home.join(".gnupg"),
            home.join(".aws"),
            home.join(".config/orca"),
            home.join(".config/omarchy"),
            home.join("Work/../../etc"),
        ] {
            assert!(
                validate_workdir_with_home(Some(&bad), None, &allowed, JobMode::Plan, &home)
                    .is_err(),
                "expected Plan rejection for {}",
                bad.display()
            );
            assert!(
                validate_workdir_with_home(Some(&bad), None, &allowed, JobMode::Execute, &home)
                    .is_err(),
                "expected Execute rejection for {}",
                bad.display()
            );
        }

        // Explicitly allowlisting ~/.config/omarchy permits it, while ~/.config/orca remains hard-denied.
        let extended_allowed = vec![
            home.join("Work"),
            home.join(".config/omarchy"),
            home.join(".config/orca"),
        ];
        assert!(validate_workdir_with_home(
            Some(&home.join(".config/omarchy")),
            None,
            &extended_allowed,
            JobMode::Execute,
            &home,
        )
        .is_ok());
        assert!(validate_workdir_with_home(
            Some(&home.join(".config/orca")),
            None,
            &extended_allowed,
            JobMode::Plan,
            &home,
        )
        .is_err());

        // Ancestors of hard-denied dirs (`~/.config`, `~/.local`, `~/.local/state`) MUST be
        // rejected even if accidentally added to `allowed_workdirs` (prevents mount shadowing!).
        fs::create_dir_all(home.join(".local/state/orca")).unwrap();
        let ancestor_allowed = vec![
            home.join("Work"),
            home.join(".config"),
            home.join(".local"),
            home.join(".local/state"),
        ];
        for ancestor in [
            home.join(".config"),
            home.join(".local"),
            home.join(".local/state"),
        ] {
            assert!(
                validate_workdir_with_home(
                    Some(&ancestor),
                    None,
                    &ancestor_allowed,
                    JobMode::Plan,
                    &home,
                )
                .is_err(),
                "expected Plan rejection for masked-dir ancestor {}",
                ancestor.display()
            );
            assert!(
                validate_workdir_with_home(
                    Some(&ancestor),
                    None,
                    &ancestor_allowed,
                    JobMode::Execute,
                    &home,
                )
                .is_err(),
                "expected Execute rejection for masked-dir ancestor {}",
                ancestor.display()
            );
        }

        // Symlink inside ~/Work pointing to ~/.ssh must be caught after canonicalization!
        #[cfg(unix)]
        {
            let link = home.join("Work/evil-ssh");
            std::os::unix::fs::symlink(home.join(".ssh"), &link).unwrap();
            assert!(
                validate_workdir_with_home(Some(&link), None, &allowed, JobMode::Plan, &home,)
                    .is_err()
            );
        }

        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn resolve_delegate_workdir_handles_defaults_shorthands_and_never_bypasses_jail() {
        let home = make_fake_home();
        fs::create_dir_all(home.join("Work").join("test")).unwrap();
        fs::create_dir_all(home.join("Work").join(".hidden_proj")).unwrap();
        let allowed = vec![home.join("Work")];

        // 1. None, "", "~", "~/", "$HOME", and raw home path default cleanly to ~/Work!
        for raw in [
            None,
            Some(""),
            Some("  "),
            Some("~"),
            Some("~/"),
            Some("$HOME"),
            Some(home.to_str().unwrap()),
        ] {
            let resolved = resolve_delegate_workdir_with_home(raw, None, &allowed, &home).unwrap();
            assert_eq!(resolved, home.join("Work"), "failed for raw={raw:?}");
            let validated = validate_workdir_with_home(
                Some(&resolved),
                None,
                &allowed,
                JobMode::Execute,
                &home,
            )
            .unwrap();
            assert_eq!(validated, fs::canonicalize(home.join("Work")).unwrap());
        }

        // 2. "~/test", "test", "Orca" (case-insensitive), and "Work/orca" resolve under ~/Work!
        for (raw, expected_name) in [
            ("~/test", "test"),
            ("test", "test"),
            ("orca", "orca"),
            ("Orca", "orca"),
            ("Work/orca", "orca"),
            ("~/Work/test", "test"),
        ] {
            let resolved =
                resolve_delegate_workdir_with_home(Some(raw), None, &allowed, &home).unwrap();
            let validated = validate_workdir_with_home(
                Some(&resolved),
                None,
                &allowed,
                JobMode::Execute,
                &home,
            )
            .unwrap();
            assert_eq!(
                validated,
                fs::canonicalize(home.join("Work").join(expected_name)).unwrap(),
                "wrong resolution for raw='{raw}'"
            );
        }

        // 3. Missing dirs, /etc, ~/.ssh, hidden dirs, and `..` traversals STILL fail validate_workdir!
        for bad in [
            "~/definitely_missing_dir_xyz",
            "definitely_missing_dir_xyz",
            "/etc",
            "~/.ssh",
            "~/.config/orca",
            ".hidden_proj",
            "~/Work/../../etc",
        ] {
            let resolved = resolve_delegate_workdir_with_home(Some(bad), None, &allowed, &home);
            assert!(
                validate_workdir_with_home(
                    resolved.as_deref(),
                    None,
                    &allowed,
                    JobMode::Execute,
                    &home,
                )
                .is_err(),
                "security jail MUST reject '{bad}' (resolved={resolved:?})"
            );
        }

        // 4. Existing ~/Notes stays ~/Notes (allowed in Plan, rejected in Execute).
        let notes =
            resolve_delegate_workdir_with_home(Some("~/Notes"), None, &allowed, &home).unwrap();
        assert_eq!(notes, home.join("Notes"));
        assert!(
            validate_workdir_with_home(Some(&notes), None, &allowed, JobMode::Plan, &home).is_ok()
        );
        assert!(
            validate_workdir_with_home(Some(&notes), None, &allowed, JobMode::Execute, &home)
                .is_err()
        );

        // 5. Workdirs context hint lists non-hidden projects under ~/Work (omitting .hidden_proj).
        let hint = format_workdirs_context_hint_with_home(None, &allowed, &home, 12).unwrap();
        assert!(hint.starts_with("~/Work (projects: "));
        assert!(hint.contains("orca"));
        assert!(hint.contains("test"));
        assert!(!hint.contains(".hidden_proj"));

        let _ = fs::remove_dir_all(&home);
    }

    #[tokio::test]
    async fn local_mode_blocks_new_jobs_and_followups_without_calling_the_harness() {
        let home = make_fake_home();
        let adapter = Arc::new(MockAdapter::new("offline"));
        let observed = adapter.observed_requests.clone();
        let (mgr, _rx) =
            JobManager::open_in_memory_with_home(cfg_for_home(&home), vec![adapter], home.clone())
                .unwrap();
        let mode = Arc::new(AtomicU8::new(RuntimeMode::Hybrid.to_u8()));
        let mgr = mgr.with_shared_runtime_mode(Arc::clone(&mode));
        assert!(mgr.check_delegation_mode().is_ok());
        mode.store(RuntimeMode::Local.to_u8(), Ordering::Release);
        let result = mgr
            .submit_job(SubmitJobRequest {
                goal: "Review the code".into(),
                workdir: Some(home.join("Work/orca")),
                mode: JobMode::Plan,
                effort: JobEffort::Low,
                harness: None,
            })
            .await;
        assert!(matches!(result, Err(JobError::InvalidRequest(_))));
        assert!(matches!(
            mgr.submit_followup(None, "keep going").await,
            Err(JobError::InvalidRequest(_))
        ));
        assert!(mgr.active_jobs().unwrap().is_empty());
        assert!(observed.lock().unwrap().is_empty());
        mode.store(RuntimeMode::Cloud.to_u8(), Ordering::Release);
        assert!(mgr.check_delegation_mode().is_ok());
        let _ = fs::remove_dir_all(&home);
    }

    #[tokio::test]
    async fn submit_complete_followup_inherits_mode_and_latest_lookup() {
        let home = make_fake_home();
        let adapter = Arc::new(MockAdapter::new("conv-alpha-1234"));
        let observed = adapter.observed_requests.clone();
        let (mgr, mut rx) =
            JobManager::open_in_memory_with_home(cfg_for_home(&home), vec![adapter], home.clone())
                .unwrap();

        let job1 = mgr
            .submit_job(SubmitJobRequest {
                goal: "Analyze src/main.rs".to_string(),
                workdir: Some(home.join("Work/orca")),
                mode: JobMode::Plan,
                effort: JobEffort::Low,
                harness: None,
            })
            .await
            .unwrap();

        // Drain events until Completed.
        let completed = loop {
            let ev = tokio::time::timeout(Duration::from_secs(3), rx.recv())
                .await
                .unwrap()
                .unwrap();
            if let JobEvent::Completed(detail) = ev {
                break detail;
            }
        };
        assert_eq!(completed.job.id, job1.id);
        assert_eq!(completed.job.status, JobStatus::Completed);
        assert_eq!(
            completed.job.conversation_id.as_deref(),
            Some("conv-alpha-1234")
        );
        assert_eq!(completed.steps.len(), 1);

        // `get_job(None)` defaults to the most recent job; prefix lookup also works.
        let latest = mgr.get_job(None).unwrap();
        assert_eq!(latest.job.id, job1.id);
        let by_prefix = mgr.get_job(Some(&job1.id[..8])).unwrap();
        assert_eq!(by_prefix.job.id, job1.id);

        // Submit follow-up on latest job: must pass `--conversation` and strictly inherit Plan mode.
        let job2 = mgr
            .submit_followup(None, "Check error handling too")
            .await
            .unwrap();
        assert_eq!(job2.mode, JobMode::Plan);
        assert_eq!(job2.conversation_id.as_deref(), Some("conv-alpha-1234"));

        loop {
            let ev = tokio::time::timeout(Duration::from_secs(3), rx.recv())
                .await
                .unwrap()
                .unwrap();
            if let JobEvent::Completed(d) = ev {
                assert_eq!(d.job.id, job2.id);
                break;
            }
        }

        let reqs = observed.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].resume_conversation_id, None);
        assert_eq!(
            reqs[1].resume_conversation_id.as_deref(),
            Some("conv-alpha-1234")
        );
        assert_eq!(reqs[1].mode, JobMode::Plan);

        let all = mgr.list_jobs(10).unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].id, job2.id);
        assert_eq!(all[1].id, job1.id);

        let _ = fs::remove_dir_all(&home);
    }

    #[tokio::test]
    async fn concurrency_cap_conversation_lease_and_ambiguous_cancel() {
        let home = make_fake_home();
        let mut cfg = cfg_for_home(&home);
        cfg.max_concurrent = 2;

        let adapter =
            Arc::new(MockAdapter::new("conv-busy-9999").with_delay(Duration::from_secs(10)));
        let opens = adapter.terminal_opens.clone();
        let (mgr, _rx) =
            JobManager::open_in_memory_with_home(cfg, vec![adapter], home.clone()).unwrap();

        let j1 = mgr
            .submit_job(SubmitJobRequest {
                goal: "Long task one".to_string(),
                workdir: Some(home.join("Work/orca")),
                mode: JobMode::Plan,
                effort: JobEffort::Low,
                harness: None,
            })
            .await
            .unwrap();
        let j2 = mgr
            .submit_job(SubmitJobRequest {
                goal: "Long task two".to_string(),
                workdir: Some(home.join("Work/orca")),
                mode: JobMode::Plan,
                effort: JobEffort::Low,
                harness: None,
            })
            .await
            .unwrap();

        // Wait briefly for both to reach Running and capture conversation_id.
        tokio::time::sleep(Duration::from_millis(80)).await;

        // 3rd concurrent job is rejected by max_concurrent=2.
        let cap_err = mgr
            .submit_job(SubmitJobRequest {
                goal: "Third task".to_string(),
                workdir: Some(home.join("Work/orca")),
                mode: JobMode::Plan,
                effort: JobEffort::Low,
                harness: None,
            })
            .await
            .unwrap_err();
        assert!(matches!(cap_err, JobError::MaxConcurrentReached(2)));

        // Follow-up on running job is rejected by per-conversation lease.
        let busy_err = mgr
            .submit_followup(Some(&j1.id), "Also do X")
            .await
            .unwrap_err();
        assert!(matches!(busy_err, JobError::ConversationBusy { .. }));

        // Ambiguous cancel without job_id refuses when >1 active.
        let ambig_err = mgr.cancel_job(None).await.unwrap_err();
        assert!(matches!(
            ambig_err,
            JobError::AmbiguousActiveJobs { count: 2, .. }
        ));

        // Explicit cancel of j2 succeeds swiftly (no 5s Notify missed-wakeup hang!).
        let cancel_started = Instant::now();
        let cancelled_j2 = mgr.cancel_job(Some(&j2.id)).await.unwrap();
        assert_eq!(cancelled_j2.status, JobStatus::Cancelled);
        assert!(
            cancel_started.elapsed() < Duration::from_secs(1),
            "cancel_job stalled for {:?}",
            cancel_started.elapsed()
        );

        // open_job_terminal on live j1 cleanly cancels j1 first, then launches terminal resume
        // preserving Plan mode!
        let open_started = Instant::now();
        let opened = mgr.open_job_terminal(Some(&j1.id)).await.unwrap();
        assert_eq!(opened.status, JobStatus::Cancelled);
        assert!(
            open_started.elapsed() < Duration::from_secs(1),
            "open_job_terminal stalled for {:?}",
            open_started.elapsed()
        );
        assert_eq!(opens.lock().unwrap().len(), 1);
        assert_eq!(opens.lock().unwrap()[0].0, "conv-busy-9999");
        assert_eq!(opens.lock().unwrap()[0].2, JobMode::Plan);

        let _ = fs::remove_dir_all(&home);
    }

    #[tokio::test]
    async fn open_job_terminal_returns_conversation_busy_if_worker_refuses_cancel() {
        let home = make_fake_home();
        let adapter = Arc::new(
            MockAdapter::new("conv-stuck-7777")
                .with_delay(Duration::from_secs(5))
                .ignoring_cancel(),
        );
        let opens = adapter.terminal_opens.clone();
        let mut conn = Connection::open_in_memory().unwrap();
        configure_and_migrate(&mut conn, false).unwrap();
        let (mgr, _rx) = JobManager::from_connection(
            conn,
            JobManagerOptions {
                db_path: None,
                cfg: cfg_for_home(&home),
                retention_days: 0,
                adapters: vec![adapter],
                home_dir_override: Some(home.clone()),
                worktrees_root_override: None,
                recover_orphans: true,
                cancel_wait_timeout: Duration::from_millis(120),
            },
        )
        .unwrap();

        let j1 = mgr
            .submit_job(SubmitJobRequest {
                goal: "Stuck task".to_string(),
                workdir: Some(home.join("Work/orca")),
                mode: JobMode::Plan,
                effort: JobEffort::Low,
                harness: None,
            })
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(60)).await;

        let err = mgr.open_job_terminal(Some(&j1.id)).await.unwrap_err();
        assert!(
            matches!(err, JobError::ConversationBusy { .. }),
            "expected ConversationBusy, got {err:?}"
        );
        assert!(
            opens.lock().unwrap().is_empty(),
            "terminal must NOT be launched while headless worker still holds conversation lease"
        );

        let _ = fs::remove_dir_all(&home);
    }

    #[tokio::test]
    async fn open_without_recovery_preserves_live_running_jobs_and_like_escapes_wildcards() {
        let dir = std::env::temp_dir().join(format!("orca-jobs-norec-{}", uuid::Uuid::new_v4()));
        let db_path = dir.join("orca").join("ledger.db");
        let home = make_fake_home();

        let (mgr, _rx) = JobManager::open_with_adapters(
            &db_path,
            cfg_for_home(&home),
            0,
            vec![Arc::new(MockAdapter::new("conv-live-1"))],
        )
        .unwrap();
        {
            let conn = mgr.inner.conn.lock().unwrap();
            conn.execute(
                "INSERT INTO jobs (id, harness, conversation_id, title, goal, workdir, mode, effort, status, steps_json, created_at_utc) VALUES ('11111111-2222-3333-4444-555555555555', 'agy', 'conv-live-1', 'Live job', 'goal', '/tmp', 'plan', 'low', 'running', '[]', '2026-11-28T00:00:00Z')",
                [],
            )
            .unwrap();
        }

        // Offline CLI open_without_recovery must NOT clobber the live running row.
        let cli_mgr = JobManager::open_without_recovery(&db_path, cfg_for_home(&home)).unwrap();
        let active = cli_mgr.active_jobs().unwrap();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].status, JobStatus::Running);

        // LIKE wildcards (`%`, `_`) must be escaped and NOT match arbitrary job IDs.
        assert!(matches!(
            cli_mgr.get_job(Some("%%%%%%")),
            Err(JobError::NotFound(_))
        ));
        assert!(matches!(
            cli_mgr.get_job(Some("______")),
            Err(JobError::NotFound(_))
        ));
        assert_eq!(
            cli_mgr.get_job(Some("11111111")).unwrap().job.id,
            "11111111-2222-3333-4444-555555555555"
        );

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&home);
    }

    #[tokio::test]
    async fn startup_recovers_orphaned_jobs_and_migrates_legacy_18_column_db() {
        let dir = std::env::temp_dir().join(format!("orca-jobs-db-{}", uuid::Uuid::new_v4()));
        let db_path = dir.join("orca").join("ledger.db");
        let home = make_fake_home();

        // Simulate a legacy Slice 1A database containing ONLY the original 18 columns + 2 rows.
        fs::create_dir_all(db_path.parent().unwrap()).unwrap();
        {
            let legacy_conn = Connection::open(&db_path).unwrap();
            legacy_conn
                .execute_batch(
                    r#"
                    CREATE TABLE jobs (
                      id                TEXT PRIMARY KEY,
                      harness           TEXT NOT NULL,
                      conversation_id   TEXT,
                      title             TEXT NOT NULL,
                      goal              TEXT NOT NULL,
                      workdir           TEXT NOT NULL,
                      mode              TEXT NOT NULL,
                      effort            TEXT NOT NULL,
                      status            TEXT NOT NULL,
                      current_step      TEXT,
                      steps_json        TEXT NOT NULL,
                      summary           TEXT,
                      full_response     TEXT,
                      error_text        TEXT,
                      created_at_utc    TEXT NOT NULL,
                      started_at_utc    TEXT,
                      finished_at_utc   TEXT,
                      duration_ms       INTEGER
                    );
                    INSERT INTO jobs (id, harness, conversation_id, title, goal, workdir, mode, effort, status, steps_json, summary, created_at_utc)
                    VALUES ('legacy-done-1', 'agy', 'conv-old-1', 'Old completed job', 'goal', '/tmp', 'plan', 'low', 'completed', '[]', 'All good.', '2026-11-28T00:00:00Z');
                    INSERT INTO jobs (id, harness, conversation_id, title, goal, workdir, mode, effort, status, steps_json, created_at_utc)
                    VALUES ('orphan-1', 'agy', NULL, 'Crashed job', 'goal', '/tmp', 'plan', 'low', 'running', '[]', '2026-11-28T00:00:00Z');
                    "#,
                )
                .unwrap();
        }

        // Opening via JobManager must safely ALTER TABLE to add all 6 nullable worktree columns,
        // preserve `legacy-done-1`, and recover `orphan-1` as `failed`.
        let adapter = Arc::new(MockAdapter::new("conv-orphan-2"));
        let (mgr2, _rx2) =
            JobManager::open_with_adapters(&db_path, cfg_for_home(&home), 0, vec![adapter])
                .unwrap();

        {
            let conn = mgr2.inner.conn.lock().unwrap();
            let mut stmt = conn.prepare("PRAGMA table_info(jobs)").unwrap();
            let cols: Vec<String> = stmt
                .query_map([], |r| r.get::<_, String>(1))
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
            assert_eq!(
                cols,
                vec![
                    "id",
                    "harness",
                    "conversation_id",
                    "title",
                    "goal",
                    "workdir",
                    "mode",
                    "effort",
                    "status",
                    "current_step",
                    "steps_json",
                    "summary",
                    "full_response",
                    "error_text",
                    "created_at_utc",
                    "started_at_utc",
                    "finished_at_utc",
                    "duration_ms",
                    "worktree_path",
                    "worktree_branch",
                    "repo_root",
                    "diff_stat",
                    "diff_preview",
                    "worktree_state",
                    "diff_tree_sha",
                    "review_id",
                ]
            );
        }

        let legacy_done = mgr2.get_job(Some("legacy-done-1")).unwrap();
        assert_eq!(legacy_done.job.status, JobStatus::Completed);
        assert_eq!(legacy_done.job.worktree_state.as_deref(), Some("none"));
        assert!(legacy_done.diff_preview.is_none());
        assert!(legacy_done.review_id.is_none());

        let orphan = mgr2.get_job(Some("orphan-1")).unwrap();
        assert_eq!(orphan.job.status, JobStatus::Failed);
        assert!(orphan
            .job
            .error_text
            .as_deref()
            .unwrap_or("")
            .contains("Interrupted by daemon restart"));
        assert!(mgr2.active_jobs().unwrap().is_empty());

        // Test prune_older_than_at & purge_at.
        let now = DateTime::parse_from_rfc3339("2026-12-15T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let pruned = mgr2.prune_older_than_at(10, now).unwrap();
        assert_eq!(pruned, 2);
        assert!(mgr2.list_jobs(10).unwrap().is_empty());

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&home);
    }

    #[tokio::test]
    async fn quota_auto_routing_falls_back_from_full_agy_to_claude() {
        let home = make_fake_home();
        let usage_dir = home.join(".test-usage");
        fs::create_dir_all(&usage_dir).unwrap();
        let ts = Utc::now().to_rfc3339();
        fs::write(
            usage_dir.join("agy.json"),
            format!(
                r#"{{"updatedAt":"{ts}","limitsStale":false,"limits":[{{"label":"Session (5-hour)","percent":0.98}}]}}"#
            ),
        )
        .unwrap();
        fs::write(
            usage_dir.join("claude.json"),
            format!(
                r#"{{"updatedAt":"{ts}","limitsStale":false,"limits":[{{"label":"Weekly (7-day)","percent":0.40}}]}}"#
            ),
        )
        .unwrap();

        let agy = Arc::new(MockAdapter::named("agy", "conv-agy-1"));
        let claude = Arc::new(MockAdapter::named("claude", "conv-claude-1"));
        let mut cfg = cfg_for_home(&home);
        cfg.usage_dir = Some(usage_dir);

        let (mgr, mut rx) = JobManager::open_in_memory_with_home(
            cfg,
            vec![agy.clone(), claude.clone()],
            home.clone(),
        )
        .unwrap();

        let auto_job = mgr
            .submit_job(SubmitJobRequest {
                goal: "Summarize workspace".to_string(),
                workdir: Some(home.join("Work/orca")),
                mode: JobMode::Plan,
                effort: JobEffort::Low,
                harness: Some("auto".to_string()),
            })
            .await
            .unwrap();
        assert_eq!(auto_job.harness, "claude");

        // Drain completion.
        loop {
            let ev = tokio::time::timeout(Duration::from_secs(3), rx.recv())
                .await
                .unwrap()
                .unwrap();
            if matches!(ev, JobEvent::Completed(ref d) if d.job.id == auto_job.id) {
                break;
            }
        }
        assert_eq!(claude.runs.load(Ordering::SeqCst), 1);
        assert_eq!(agy.runs.load(Ordering::SeqCst), 0);

        // Explicit "agy" still honors user request even at 98%.
        let explicit_job = mgr
            .submit_job(SubmitJobRequest {
                goal: "Explicit agy run".to_string(),
                workdir: Some(home.join("Work/orca")),
                mode: JobMode::Plan,
                effort: JobEffort::Low,
                harness: Some("agy".to_string()),
            })
            .await
            .unwrap();
        assert_eq!(explicit_job.harness, "agy");

        let _ = fs::remove_dir_all(&home);
    }

    #[tokio::test]
    async fn execute_job_isolates_in_git_worktree_supports_conflict_safe_apply_and_discard() {
        let home = make_fake_home();
        let repo = home.join("Work").join("demo");
        let wt_root = home.join("worktrees");
        fs::create_dir_all(&repo).unwrap();
        fs::create_dir_all(&wt_root).unwrap();

        let git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .arg("-C")
                .arg(&repo)
                .args(args)
                .env("GIT_AUTHOR_NAME", "Orca Test")
                .env("GIT_AUTHOR_EMAIL", "orca@test.local")
                .env("GIT_COMMITTER_NAME", "Orca Test")
                .env("GIT_COMMITTER_EMAIL", "orca@test.local")
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };
        git(&["init", "-b", "main"]);
        fs::write(repo.join("hello.txt"), "hello world\n").unwrap();
        git(&["add", "-A"]);
        git(&["commit", "-m", "init"]);

        let adapter = Arc::new(MockAdapter::new("conv-wt-1").with_on_run(|req| {
            fs::write(req.workdir.join("hello.txt"), "hello isolated world\n").unwrap();
            fs::write(req.workdir.join("added.txt"), "brand new file\n").unwrap();
        }));
        let mut cfg = cfg_for_home(&home);
        cfg.isolate_git_worktree = true;

        let (mgr, mut rx) = JobManager::open_in_memory_with_roots(
            cfg,
            vec![adapter],
            home.clone(),
            wt_root.clone(),
        )
        .unwrap();

        // Job 1: runs in isolated worktree -> pending_review -> live repo still untouched!
        let job1 = mgr
            .submit_job(SubmitJobRequest {
                goal: "Update hello.txt and add added.txt".to_string(),
                workdir: Some(repo.clone()),
                mode: JobMode::Execute,
                effort: JobEffort::Low,
                harness: None,
            })
            .await
            .unwrap();

        let detail1 = loop {
            let ev = tokio::time::timeout(Duration::from_secs(5), rx.recv())
                .await
                .unwrap()
                .unwrap();
            if let JobEvent::Completed(d) = ev {
                if d.job.id == job1.id {
                    break d;
                }
            }
        };

        assert_eq!(
            detail1.job.worktree_state.as_deref(),
            Some("pending_review")
        );
        assert!(detail1
            .job
            .diff_stat
            .as_deref()
            .unwrap_or("")
            .contains("2 files changed"));
        assert!(detail1
            .diff_preview
            .as_deref()
            .unwrap_or("")
            .contains("hello isolated world"));
        assert!(detail1.worktree_path.is_some());
        assert!(detail1
            .worktree_branch
            .as_deref()
            .unwrap_or("")
            .starts_with("orca/job-"));
        assert_eq!(
            fs::read_to_string(repo.join("hello.txt")).unwrap(),
            "hello world\n"
        );
        assert!(!repo.join("added.txt").exists());

        // Induce conflict in live repo -> apply_job_changes refuses safely without corrupting repo!
        fs::write(repo.join("hello.txt"), "user conflicting edit\n").unwrap();
        let conflict_err = mgr.apply_job_changes(Some(&job1.id)).unwrap_err();
        assert!(matches!(
            conflict_err,
            JobError::Worktree(WorktreeError::ApplyConflict(_))
        ));
        assert_eq!(
            fs::read_to_string(repo.join("hello.txt")).unwrap(),
            "user conflicting edit\n"
        );
        assert_eq!(
            mgr.get_job(Some(&job1.id))
                .unwrap()
                .job
                .worktree_state
                .as_deref(),
            Some("pending_review")
        );

        // Restore live repo file -> apply_job_changes succeeds cleanly & cleans up worktree!
        fs::write(repo.join("hello.txt"), "hello world\n").unwrap();
        let applied = mgr.apply_job_changes(Some(&job1.id)).unwrap();
        assert_eq!(applied.worktree_state.as_deref(), Some("applied"));
        assert_eq!(
            fs::read_to_string(repo.join("hello.txt")).unwrap(),
            "hello isolated world\n"
        );
        assert_eq!(
            fs::read_to_string(repo.join("added.txt")).unwrap(),
            "brand new file\n"
        );
        assert!(!PathBuf::from(detail1.worktree_path.unwrap()).exists());

        // Job 2: discard_job_changes cleans up worktree & branch cleanly!
        let job2 = mgr
            .submit_job(SubmitJobRequest {
                goal: "Second isolated edit to discard".to_string(),
                workdir: Some(repo.clone()),
                mode: JobMode::Execute,
                effort: JobEffort::Low,
                harness: None,
            })
            .await
            .unwrap();
        let detail2 = loop {
            let ev = tokio::time::timeout(Duration::from_secs(5), rx.recv())
                .await
                .unwrap()
                .unwrap();
            if let JobEvent::Completed(d) = ev {
                if d.job.id == job2.id {
                    break d;
                }
            }
        };
        assert_eq!(
            detail2.job.worktree_state.as_deref(),
            Some("pending_review")
        );
        let wt2_path = PathBuf::from(detail2.worktree_path.unwrap());
        assert!(wt2_path.is_dir());

        let discarded = mgr.discard_job_changes(Some(&job2.id)).unwrap();
        assert_eq!(discarded.worktree_state.as_deref(), Some("discarded"));
        assert!(!wt2_path.exists());

        // Second discard/apply on an already-discarded job must cleanly fail.
        assert!(mgr.discard_job_changes(Some(&job2.id)).is_err());
        assert!(mgr.apply_job_changes(Some(&job2.id)).is_err());

        // H2: Failed isolated execute job WITH partial edits must PRESERVE the worktree
        // (`pending_review`) so partial work is never destroyed; failed job with ZERO edits
        // must automatically clean up its empty worktree (`none`).
        let failing_partial = Arc::new(
            MockAdapter::named("claude", "conv-wt-fail-partial")
                .with_failure("simulated failure after partial edit")
                .with_on_run(|req| {
                    let _ = fs::write(req.workdir.join("partial.txt"), "keep partial work\n");
                }),
        );
        let failing_empty = Arc::new(
            MockAdapter::named("codex", "conv-wt-fail-empty")
                .with_failure("simulated early failure"),
        );
        let mut cfg_fail = cfg_for_home(&home);
        cfg_fail.isolate_git_worktree = true;
        let (mgr_fail, mut rx_fail) = JobManager::open_in_memory_with_roots(
            cfg_fail,
            vec![failing_partial, failing_empty],
            home.clone(),
            wt_root.clone(),
        )
        .unwrap();

        let job3 = mgr_fail
            .submit_job(SubmitJobRequest {
                goal: "Failing isolated edit with partial changes".to_string(),
                workdir: Some(repo.clone()),
                mode: JobMode::Execute,
                effort: JobEffort::Low,
                harness: Some("claude".to_string()),
            })
            .await
            .unwrap();
        let failed_partial_detail = loop {
            let ev = tokio::time::timeout(Duration::from_secs(5), rx_fail.recv())
                .await
                .unwrap()
                .unwrap();
            if let JobEvent::Failed(d) = ev {
                if d.job.id == job3.id {
                    break d;
                }
            }
        };
        assert_eq!(
            failed_partial_detail.job.worktree_state.as_deref(),
            Some("pending_review")
        );
        let wt3_path = PathBuf::from(failed_partial_detail.worktree_path.unwrap());
        assert!(wt3_path.join("partial.txt").is_file());
        // Discard partial failed worktree cleanly.
        mgr_fail.discard_job_changes(Some(&job3.id)).unwrap();
        assert!(!wt3_path.exists());

        let job4 = mgr_fail
            .submit_job(SubmitJobRequest {
                goal: "Failing isolated edit with no changes".to_string(),
                workdir: Some(repo.clone()),
                mode: JobMode::Execute,
                effort: JobEffort::Low,
                harness: Some("codex".to_string()),
            })
            .await
            .unwrap();
        let failed_empty_detail = loop {
            let ev = tokio::time::timeout(Duration::from_secs(5), rx_fail.recv())
                .await
                .unwrap()
                .unwrap();
            if let JobEvent::Failed(d) = ev {
                if d.job.id == job4.id {
                    break d;
                }
            }
        };
        assert_eq!(
            failed_empty_detail.job.worktree_state.as_deref(),
            Some("none")
        );
        assert!(failed_empty_detail.worktree_path.is_none());
        assert!(fs::read_dir(&wt_root).unwrap().next().is_none());

        let _ = fs::remove_dir_all(&home);
    }

    #[tokio::test]
    async fn h2_h3_m4_open_terminal_preserves_worktree_followup_reuses_it_and_apply_blocks_toctou()
    {
        let home = make_fake_home();
        let repo = home.join("Work").join("demo-h2h3");
        let wt_root = home.join("worktrees");
        fs::create_dir_all(&repo).unwrap();
        fs::create_dir_all(&wt_root).unwrap();

        let git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .arg("-C")
                .arg(&repo)
                .args(args)
                .env("GIT_AUTHOR_NAME", "Orca Test")
                .env("GIT_AUTHOR_EMAIL", "orca@test.local")
                .env("GIT_COMMITTER_NAME", "Orca Test")
                .env("GIT_COMMITTER_EMAIL", "orca@test.local")
                .output()
                .unwrap();
            assert!(out.status.success());
        };
        git(&["init", "-b", "main"]);
        fs::write(repo.join("a.txt"), "initial\n").unwrap();
        git(&["add", "-A"]);
        git(&["commit", "-m", "init"]);

        // --- H2: `open_job_terminal` on a running isolated execute job preserves worktree &
        // opens inside the confined worktree path (NEVER live `repo_root`)! ---
        let slow_adapter = Arc::new(
            MockAdapter::new("conv-takeover-1")
                .with_delay(Duration::from_secs(10))
                .with_on_run(|req| {
                    fs::write(req.workdir.join("wip.txt"), "partial progress\n").unwrap();
                }),
        );
        let opens = slow_adapter.terminal_opens.clone();
        let mut cfg = cfg_for_home(&home);
        cfg.isolate_git_worktree = true;
        let (mgr_h2, _rx_h2) = JobManager::open_in_memory_with_roots(
            cfg.clone(),
            vec![slow_adapter],
            home.clone(),
            wt_root.clone(),
        )
        .unwrap();

        let live_job = mgr_h2
            .submit_job(SubmitJobRequest {
                goal: "Long isolated execute task".to_string(),
                workdir: Some(repo.clone()),
                mode: JobMode::Execute,
                effort: JobEffort::Low,
                harness: None,
            })
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(80)).await;

        let opened = mgr_h2.open_job_terminal(Some(&live_job.id)).await.unwrap();
        assert_eq!(opened.status, JobStatus::Cancelled);
        assert_eq!(opened.worktree_state.as_deref(), Some("pending_review"));
        let post_detail = mgr_h2.get_job(Some(&live_job.id)).unwrap();
        let wt_dir = PathBuf::from(post_detail.worktree_path.as_deref().unwrap());
        assert!(wt_dir.join("wip.txt").is_file());
        assert!(!repo.join("wip.txt").exists());
        {
            let log = opens.lock().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(
                log[0].1.as_deref(),
                Some(wt_dir.as_path()),
                "open_job_terminal MUST open inside the confined worktree, NOT live repo_root"
            );
        }
        mgr_h2.discard_job_changes(Some(&live_job.id)).unwrap();

        // --- H3 & M4: `submit_followup` transfers & reuses parent's `pending_review` worktree
        // in the exact same CWD, and `apply_job_changes` applies the reviewed `diff_tree_sha`! ---
        let turn_counter = Arc::new(AtomicUsize::new(0));
        let turn_counter_cb = turn_counter.clone();
        let followup_adapter = Arc::new(MockAdapter::new("conv-followup-wt").with_on_run(
            move |req| {
                let n = turn_counter_cb.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    fs::write(req.workdir.join("a.txt"), "turn 1 edit\n").unwrap();
                } else {
                    // Turn 2 must see Turn 1's edit in the exact same worktree!
                    assert_eq!(
                        fs::read_to_string(req.workdir.join("a.txt")).unwrap(),
                        "turn 1 edit\n"
                    );
                    fs::write(req.workdir.join("b.txt"), "turn 2 edit\n").unwrap();
                }
            },
        ));
        let observed = followup_adapter.observed_requests.clone();
        let (mgr_h3, mut rx_h3) = JobManager::open_in_memory_with_roots(
            cfg,
            vec![followup_adapter],
            home.clone(),
            wt_root.clone(),
        )
        .unwrap();

        let j1 = mgr_h3
            .submit_job(SubmitJobRequest {
                goal: "Turn 1 edit".to_string(),
                workdir: Some(repo.clone()),
                mode: JobMode::Execute,
                effort: JobEffort::Low,
                harness: None,
            })
            .await
            .unwrap();
        let d1 = loop {
            let ev = tokio::time::timeout(Duration::from_secs(5), rx_h3.recv())
                .await
                .unwrap()
                .unwrap();
            if let JobEvent::Completed(d) = ev {
                if d.job.id == j1.id {
                    break d;
                }
            }
        };
        assert_eq!(d1.job.worktree_state.as_deref(), Some("pending_review"));
        let wt1_path = d1.worktree_path.clone().unwrap();

        // Follow-up transfers worktree custody from j1 -> j2 and runs in the exact same CWD!
        let j2 = mgr_h3
            .submit_followup(Some(&j1.id), "Turn 2 edit")
            .await
            .unwrap();
        let d2 = loop {
            let ev = tokio::time::timeout(Duration::from_secs(5), rx_h3.recv())
                .await
                .unwrap()
                .unwrap();
            if let JobEvent::Completed(d) = ev {
                if d.job.id == j2.id {
                    break d;
                }
            }
        };
        assert_eq!(
            mgr_h3
                .get_job(Some(&j1.id))
                .unwrap()
                .job
                .worktree_state
                .as_deref(),
            Some("none")
        );
        assert_eq!(d2.job.worktree_state.as_deref(), Some("pending_review"));
        assert_eq!(d2.worktree_path.as_deref(), Some(wt1_path.as_str()));
        {
            let reqs = observed.lock().unwrap();
            assert_eq!(reqs.len(), 2);
            assert_eq!(reqs[0].workdir, reqs[1].workdir);
        }

        // A late edit must neither reach the destination nor be silently
        // discarded by cleanup. Only the original reviewed tree is accepted.
        let late = Path::new(&wt1_path).join("sneaky.txt");
        fs::write(&late, "unreviewed\n").unwrap();
        assert!(mgr_h3.apply_job_changes(Some(&j2.id)).is_err());
        assert!(mgr_h3.discard_job_changes(Some(&j2.id)).is_err());
        assert!(late.is_file());
        assert!(!repo.join("sneaky.txt").exists());
        fs::remove_file(late).unwrap();
        let applied = mgr_h3.apply_job_changes(Some(&j2.id)).unwrap();
        assert_eq!(applied.worktree_state.as_deref(), Some("applied"));
        assert_eq!(
            fs::read_to_string(repo.join("a.txt")).unwrap(),
            "turn 1 edit\n"
        );
        assert_eq!(
            fs::read_to_string(repo.join("b.txt")).unwrap(),
            "turn 2 edit\n"
        );
        assert!(!repo.join("sneaky.txt").exists());
        assert!(!Path::new(&wt1_path).exists());

        let _ = fs::remove_dir_all(&home);
    }

    #[tokio::test]
    async fn job_manager_propagates_worker_sandbox_and_trusted_worktree_git_admin_dir() {
        let home = make_fake_home();
        let repo = home.join("Work").join("sandbox-repo");
        let wt_root = home.join("worktrees");
        fs::create_dir_all(&repo).unwrap();
        fs::create_dir_all(&wt_root).unwrap();

        let git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .arg("-C")
                .arg(&repo)
                .args(args)
                .env("GIT_AUTHOR_NAME", "Orca Test")
                .env("GIT_AUTHOR_EMAIL", "orca@test.local")
                .env("GIT_COMMITTER_NAME", "Orca Test")
                .env("GIT_COMMITTER_EMAIL", "orca@test.local")
                .output()
                .unwrap();
            assert!(out.status.success());
        };
        git(&["init", "-b", "main"]);
        fs::write(repo.join("lib.rs"), "pub fn ok() {}\n").unwrap();
        git(&["add", "-A"]);
        git(&["commit", "-m", "init"]);

        let canon_repo_git = fs::canonicalize(repo.join(".git")).unwrap();
        let expected_admin_parent = canon_repo_git.join("worktrees");
        let expected_admin_parent_cb = expected_admin_parent.clone();
        let adapter = Arc::new(MockAdapter::new("conv-sb-1").with_on_run(move |req| {
            // While the job is running, the worktree and its narrow git admin dir MUST exist!
            let admin = req
                .worktree_git_admin_dir
                .as_ref()
                .expect("worktree_git_admin_dir should be set during run");
            assert!(
                admin.is_dir(),
                "worktree_git_admin_dir must exist during run"
            );
            assert_eq!(admin.parent(), Some(expected_admin_parent_cb.as_path()));
            assert!(admin.join("gitdir").is_file());
            fs::write(req.workdir.join("lib.rs"), "pub fn ok() { /* edited */ }\n").unwrap();
        }));
        let observed = adapter.observed_requests.clone();
        let mut cfg = cfg_for_home(&home);
        cfg.isolate_git_worktree = true;
        cfg.worker_sandbox = WorkerSandboxMode::Bwrap;

        let (mgr, mut rx) = JobManager::open_in_memory_with_roots(
            cfg,
            vec![adapter],
            home.clone(),
            wt_root.clone(),
        )
        .unwrap();
        // `from_connection` MUST initialize `worker_sandbox` from `cfg.worker_sandbox` directly!
        assert_eq!(mgr.worker_sandbox(), WorkerSandboxMode::Bwrap);
        let mgr = mgr.with_worker_sandbox(WorkerSandboxMode::Off);
        assert_eq!(mgr.worker_sandbox(), WorkerSandboxMode::Off);
        let mgr = mgr.with_worker_sandbox(WorkerSandboxMode::Bwrap);
        assert_eq!(mgr.worker_sandbox(), WorkerSandboxMode::Bwrap);

        let job = mgr
            .submit_job(SubmitJobRequest {
                goal: "Check sandbox propagation".to_string(),
                workdir: Some(repo.clone()),
                mode: JobMode::Execute,
                effort: JobEffort::Low,
                harness: None,
            })
            .await
            .unwrap();

        loop {
            let ev = tokio::time::timeout(Duration::from_secs(5), rx.recv())
                .await
                .unwrap()
                .unwrap();
            if matches!(ev, JobEvent::Completed(ref d) if d.job.id == job.id) {
                break;
            }
        }

        let reqs = observed.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        let req = &reqs[0];
        assert_eq!(req.worker_sandbox, WorkerSandboxMode::Bwrap);
        let wt = req
            .worktree_path
            .as_ref()
            .expect("worktree_path should be set");
        let admin = req
            .worktree_git_admin_dir
            .as_ref()
            .expect("worktree_git_admin_dir should be resolved");
        assert_eq!(admin.parent(), Some(expected_admin_parent.as_path()));
        assert_ne!(admin, &canon_repo_git);
        assert_eq!(
            wt.parent(),
            Some(fs::canonicalize(&wt_root).unwrap().as_path())
        );

        let _ = mgr.discard_job_changes(Some(&job.id));
        let _ = fs::remove_dir_all(&home);
    }

    #[tokio::test]
    async fn open_job_terminal_falls_back_to_target_dir_without_conversation_id_or_on_resume_error()
    {
        let home = make_fake_home();
        let proj = home.join("Work").join("orca");

        // 1. Job fails early with NO conversation_id -> open_job_terminal opens target_dir instead of NoConversationId!
        let early_fail_adapter = Arc::new(
            MockAdapter::new("unused-conv")
                .without_conversation_id()
                .with_failure("early startup failure"),
        );
        let dir_opens = early_fail_adapter.directory_opens.clone();
        let term_opens = early_fail_adapter.terminal_opens.clone();
        let (mgr, mut rx) = JobManager::open_in_memory_with_home(
            cfg_for_home(&home),
            vec![early_fail_adapter],
            home.clone(),
        )
        .unwrap();

        let job = mgr
            .submit_job(SubmitJobRequest {
                goal: "Fail before init".to_string(),
                workdir: Some(proj.clone()),
                mode: JobMode::Plan,
                effort: JobEffort::Low,
                harness: None,
            })
            .await
            .unwrap();
        loop {
            let ev = tokio::time::timeout(Duration::from_secs(3), rx.recv())
                .await
                .unwrap()
                .unwrap();
            if matches!(ev, JobEvent::Failed(ref d) if d.job.id == job.id) {
                break;
            }
        }
        assert!(mgr
            .get_job(Some(&job.id))
            .unwrap()
            .job
            .conversation_id
            .is_none());

        let opened = mgr.open_job_terminal(Some(&job.id)).await.unwrap();
        assert_eq!(opened.id, job.id);
        assert!(term_opens.lock().unwrap().is_empty());
        assert_eq!(
            dir_opens.lock().unwrap().as_slice(),
            &[Some(fs::canonicalize(&proj).unwrap())]
        );

        // 2. Job HAS conversation_id, but harness resume fails -> falls back to interactive terminal in target_dir!
        let resume_fail_adapter = Arc::new(
            MockAdapter::new("conv-resume-broken").with_open_in_terminal_failure("session missing"),
        );
        let dir_opens2 = resume_fail_adapter.directory_opens.clone();
        let (mgr2, mut rx2) = JobManager::open_in_memory_with_home(
            cfg_for_home(&home),
            vec![resume_fail_adapter],
            home.clone(),
        )
        .unwrap();

        let job2 = mgr2
            .submit_job(SubmitJobRequest {
                goal: "Complete then fail resume".to_string(),
                workdir: Some(proj.clone()),
                mode: JobMode::Plan,
                effort: JobEffort::Low,
                harness: None,
            })
            .await
            .unwrap();
        loop {
            let ev = tokio::time::timeout(Duration::from_secs(3), rx2.recv())
                .await
                .unwrap()
                .unwrap();
            if matches!(ev, JobEvent::Completed(ref d) if d.job.id == job2.id) {
                break;
            }
        }

        let opened2 = mgr2.open_job_terminal(Some(&job2.id)).await.unwrap();
        assert_eq!(opened2.id, job2.id);
        assert_eq!(
            dir_opens2.lock().unwrap().as_slice(),
            &[Some(fs::canonicalize(&proj).unwrap())]
        );

        // 3. When BOTH session resume AND fallback terminal fail, error propagates clearly!
        let both_fail_adapter = Arc::new(
            MockAdapter::new("conv-both-fail")
                .with_open_in_terminal_failure("resume failed")
                .with_open_directory_failure("terminal missing"),
        );
        let (mgr3, mut rx3) = JobManager::open_in_memory_with_home(
            cfg_for_home(&home),
            vec![both_fail_adapter],
            home.clone(),
        )
        .unwrap();
        let job3 = mgr3
            .submit_job(SubmitJobRequest {
                goal: "Both fail".to_string(),
                workdir: Some(proj.clone()),
                mode: JobMode::Plan,
                effort: JobEffort::Low,
                harness: None,
            })
            .await
            .unwrap();
        loop {
            let ev = tokio::time::timeout(Duration::from_secs(3), rx3.recv())
                .await
                .unwrap()
                .unwrap();
            if matches!(ev, JobEvent::Completed(ref d) if d.job.id == job3.id) {
                break;
            }
        }
        let err3 = mgr3.open_job_terminal(Some(&job3.id)).await.unwrap_err();
        assert!(matches!(
            err3,
            JobError::Harness(HarnessError::SpawnFailed(_))
        ));

        // 4. When workdir no longer exists on disk and job has no conversation_id -> clear InvalidWorkdir error!
        let vanished = home.join("Work").join("vanished-dir");
        fs::create_dir_all(&vanished).unwrap();
        let job4 = mgr
            .submit_job(SubmitJobRequest {
                goal: "Vanishing dir".to_string(),
                workdir: Some(vanished.clone()),
                mode: JobMode::Plan,
                effort: JobEffort::Low,
                harness: None,
            })
            .await
            .unwrap();
        loop {
            let ev = tokio::time::timeout(Duration::from_secs(3), rx.recv())
                .await
                .unwrap()
                .unwrap();
            if matches!(ev, JobEvent::Failed(ref d) if d.job.id == job4.id) {
                break;
            }
        }
        fs::remove_dir_all(&vanished).unwrap();
        let err4 = mgr.open_job_terminal(Some(&job4.id)).await.unwrap_err();
        assert!(matches!(err4, JobError::InvalidWorkdir(_)));

        // 5. #18: Tampered/disallowed workdir stored in SQLite (e.g. ~/.ssh) MUST be rejected via
        //    validate_workdir_with_home before spawning any terminal!
        {
            let conn = mgr.inner.conn.lock().unwrap();
            let ssh_dir = home.join(".ssh").to_string_lossy().into_owned();
            conn.execute(
                "INSERT INTO jobs (id, harness, conversation_id, title, goal, workdir, mode, effort, status, steps_json, created_at_utc) VALUES ('tampered-wd-001', 'agy', NULL, 'Tampered job', 'goal', ?1, 'plan', 'low', 'failed', '[]', '2026-11-29T00:00:00Z')",
                params![ssh_dir],
            )
            .unwrap();
        }
        let dir_opens_before = dir_opens.lock().unwrap().len();
        let err5 = mgr
            .open_job_terminal(Some("tampered-wd-001"))
            .await
            .unwrap_err();
        assert!(matches!(err5, JobError::InvalidWorkdir(_)));
        assert_eq!(dir_opens.lock().unwrap().len(), dir_opens_before);

        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn jobs_sqlite_enables_secure_delete_and_scrubs_purged_rows_on_disk() {
        let dir =
            std::env::temp_dir().join(format!("orca-jobs-secure-del-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("ledger.db");

        let secret = "zebrasecrettoken99123";
        let mgr = JobManager::open_without_recovery(&db_path, JobsConfig::default()).unwrap();

        {
            let conn = mgr.inner.conn.lock().unwrap();
            let secure_delete: i64 = conn
                .query_row("PRAGMA secure_delete;", [], |r| r.get(0))
                .unwrap();
            assert_eq!(secure_delete, 1, "PRAGMA secure_delete must be ON");

            conn.execute(
                "INSERT INTO jobs (id, harness, conversation_id, title, goal, workdir, mode, effort, status, steps_json, summary, full_response, created_at_utc) VALUES ('job-scrub-1', 'agy', NULL, ?1, ?2, '/tmp', 'plan', 'low', 'completed', '[]', ?3, ?4, '2026-11-29T00:00:00Z')",
                params![secret, format!("goal {secret}"), format!("summary {secret}"), format!("response {secret}")],
            )
            .unwrap();
            conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")
                .unwrap();
        }

        let needle = secret.as_bytes();
        let pre_bytes = fs::read(&db_path).unwrap();
        assert!(
            pre_bytes.windows(needle.len()).any(|w| w == needle),
            "sanity check: secret token must exist on disk prior to purge"
        );

        let deleted = mgr.purge(None).unwrap();
        assert_eq!(deleted, 1);
        drop(mgr);

        for suffix in ["", "-wal", "-shm"] {
            let mut path_os = db_path.as_os_str().to_os_string();
            path_os.push(suffix);
            let p = PathBuf::from(path_os);
            if p.exists() {
                let raw = fs::read(&p).unwrap();
                assert!(
                    !raw.windows(needle.len()).any(|w| w == needle),
                    "secret token leaked in raw bytes of '{}'",
                    p.display()
                );
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn open_job_terminal_does_not_cancel_starting_job_without_conversation_id() {
        let home = make_fake_home();
        let proj = home.join("Work").join("orca");

        // K22: A live running/starting job that has NOT emitted a conversation_id yet must NOT
        // be cancelled when `open_job_terminal` is called; instead a plain shell opens in its
        // project folder and the running worker continues to completion undisturbed.
        let starting_adapter = Arc::new(
            MockAdapter::new("unused-conv")
                .without_conversation_id()
                .with_delay(Duration::from_millis(250)),
        );
        let term_opens = starting_adapter.terminal_opens.clone();
        let dir_opens = starting_adapter.directory_opens.clone();
        let (mgr, mut rx) = JobManager::open_in_memory_with_home(
            cfg_for_home(&home),
            vec![starting_adapter],
            home.clone(),
        )
        .unwrap();

        let job = mgr
            .submit_job(SubmitJobRequest {
                goal: "Still starting without session id".to_string(),
                workdir: Some(proj.clone()),
                mode: JobMode::Plan,
                effort: JobEffort::Low,
                harness: None,
            })
            .await
            .unwrap();

        // Let the worker enter Running state (with conversation_id == None).
        tokio::time::sleep(Duration::from_millis(50)).await;
        let pre = mgr.get_job(Some(&job.id)).unwrap().job;
        assert_eq!(pre.status, JobStatus::Running);
        assert!(pre.conversation_id.is_none());

        let opened = mgr.open_job_terminal(Some(&job.id)).await.unwrap();
        assert_eq!(opened.id, job.id);
        assert_eq!(
            opened.status,
            JobStatus::Running,
            "open_job_terminal MUST NOT cancel a starting job without conversation_id"
        );
        assert!(opened.conversation_id.is_none());
        assert!(
            term_opens.lock().unwrap().is_empty(),
            "must not launch harness --resume when no conversation_id exists"
        );
        assert_eq!(
            dir_opens.lock().unwrap().as_slice(),
            &[Some(fs::canonicalize(&proj).unwrap())],
            "must open project directory in plain shell instead"
        );

        // Verify the worker was genuinely undisturbed and completes cleanly (never Cancelled!).
        let completed = loop {
            let ev = tokio::time::timeout(Duration::from_secs(3), rx.recv())
                .await
                .unwrap()
                .unwrap();
            match ev {
                JobEvent::Completed(d) if d.job.id == job.id => break d,
                JobEvent::Cancelled(s) if s.id == job.id => {
                    panic!("starting job was unexpectedly cancelled by open_job_terminal!")
                }
                _ => {}
            }
        };
        assert_eq!(completed.job.status, JobStatus::Completed);

        let _ = fs::remove_dir_all(&home);
    }

    #[tokio::test]
    async fn open_job_terminal_falls_back_to_plain_shell_when_persisted_session_artifact_missing() {
        let home = make_fake_home();
        let proj = home.join("Work").join("orca");

        // 1. Conservative behavior: when known session roots do NOT exist yet under `home`,
        //    pre-check returns `true` so valid sessions in custom locations are never skipped.
        assert!(harness_session_artifact_likely_exists(
            "agy",
            "conv-any-1111",
            &home,
            true
        ));
        assert!(harness_session_artifact_likely_exists(
            "claude",
            "sess-any-1111",
            &home,
            true
        ));
        assert!(harness_session_artifact_likely_exists(
            "codex",
            "thread-any-1111",
            &home,
            true
        ));
        assert!(harness_session_artifact_likely_exists(
            "custom-harness",
            "conv-any-1111",
            &home,
            true
        ));

        // 2. AGY: create `~/.gemini/antigravity-cli/brain` with ONLY a different session.
        let agy_brain = home.join(".gemini").join("antigravity-cli").join("brain");
        fs::create_dir_all(agy_brain.join("conv-live-present")).unwrap();
        assert!(harness_session_artifact_likely_exists(
            "agy",
            "conv-live-present",
            &home,
            true
        ));
        assert!(
            !harness_session_artifact_likely_exists("agy", "conv-stale-missing", &home, true),
            "missing AGY session inside existing brain root must be detected as stale"
        );

        // AGY conversations/<cid>.pb fallback also recognized as present.
        let agy_convs = home
            .join(".gemini")
            .join("antigravity-cli")
            .join("conversations");
        fs::create_dir_all(&agy_convs).unwrap();
        fs::write(agy_convs.join("conv-pb-only.pb"), b"pb").unwrap();
        assert!(harness_session_artifact_likely_exists(
            "agy",
            "conv-pb-only",
            &home,
            true
        ));

        // 3. Claude: `~/.claude/projects/<encoded>/<cid>.jsonl`
        let claude_proj = home
            .join(".claude")
            .join("projects")
            .join("-home-orca-Work-orca");
        fs::create_dir_all(&claude_proj).unwrap();
        fs::write(claude_proj.join("claude-present-1.jsonl"), "{}\n").unwrap();
        assert!(harness_session_artifact_likely_exists(
            "claude",
            "claude-present-1",
            &home,
            true
        ));
        assert!(!harness_session_artifact_likely_exists(
            "claude",
            "claude-stale-999",
            &home,
            true
        ));

        // 4. Codex: `~/.codex/sessions/YYYY/MM/DD/rollout-...-<cid>.jsonl`
        let codex_day = home
            .join(".codex")
            .join("sessions")
            .join("2026")
            .join("12")
            .join("01");
        fs::create_dir_all(&codex_day).unwrap();
        fs::write(
            codex_day.join("rollout-2026-12-01T10-00-00-codex-present-1.jsonl"),
            "{}\n",
        )
        .unwrap();
        assert!(harness_session_artifact_likely_exists(
            "codex",
            "codex-present-1",
            &home,
            true
        ));
        assert!(!harness_session_artifact_likely_exists(
            "codex",
            "codex-stale-999",
            &home,
            true
        ));

        // 5. End-to-end K25 through `open_job_terminal`:
        //    Stale AGY session (`conv-stale-missing`) falls back to plain shell (`directory_opens`)
        //    without calling `open_in_terminal`, whereas present session (`conv-live-present`)
        //    resumes via `open_in_terminal`!
        let agy_stale_adapter = Arc::new(MockAdapter::named("agy", "conv-stale-missing"));
        let stale_terms = agy_stale_adapter.terminal_opens.clone();
        let stale_dirs = agy_stale_adapter.directory_opens.clone();
        let claude_stale_adapter = Arc::new(MockAdapter::named("claude", "claude-stale-999"));
        let claude_terms = claude_stale_adapter.terminal_opens.clone();
        let claude_dirs = claude_stale_adapter.directory_opens.clone();
        let (mgr, mut rx) = JobManager::open_in_memory_with_home(
            cfg_for_home(&home),
            vec![agy_stale_adapter, claude_stale_adapter],
            home.clone(),
        )
        .unwrap();

        let j_agy_stale = mgr
            .submit_job(SubmitJobRequest {
                goal: "Stale agy session".to_string(),
                workdir: Some(proj.clone()),
                mode: JobMode::Plan,
                effort: JobEffort::Low,
                harness: Some("agy".to_string()),
            })
            .await
            .unwrap();
        loop {
            let ev = tokio::time::timeout(Duration::from_secs(3), rx.recv())
                .await
                .unwrap()
                .unwrap();
            if matches!(ev, JobEvent::Completed(ref d) if d.job.id == j_agy_stale.id) {
                break;
            }
        }
        let opened_stale = mgr.open_job_terminal(Some(&j_agy_stale.id)).await.unwrap();
        assert_eq!(opened_stale.id, j_agy_stale.id);
        assert!(
            stale_terms.lock().unwrap().is_empty(),
            "stale AGY session must NOT invoke detached open_in_terminal"
        );
        assert_eq!(
            stale_dirs.lock().unwrap().as_slice(),
            &[Some(fs::canonicalize(&proj).unwrap())],
            "stale AGY session must fall back cleanly to plain shell in project dir"
        );

        let j_claude_stale = mgr
            .submit_job(SubmitJobRequest {
                goal: "Stale claude session".to_string(),
                workdir: Some(proj.clone()),
                mode: JobMode::Plan,
                effort: JobEffort::Low,
                harness: Some("claude".to_string()),
            })
            .await
            .unwrap();
        loop {
            let ev = tokio::time::timeout(Duration::from_secs(3), rx.recv())
                .await
                .unwrap()
                .unwrap();
            if matches!(ev, JobEvent::Completed(ref d) if d.job.id == j_claude_stale.id) {
                break;
            }
        }
        let opened_claude_stale = mgr
            .open_job_terminal(Some(&j_claude_stale.id))
            .await
            .unwrap();
        assert_eq!(opened_claude_stale.id, j_claude_stale.id);
        assert!(claude_terms.lock().unwrap().is_empty());
        assert_eq!(
            claude_dirs.lock().unwrap().as_slice(),
            &[Some(fs::canonicalize(&proj).unwrap())]
        );

        // Now verify a PRESENT session still launches `open_in_terminal` normally!
        let agy_live_adapter = Arc::new(MockAdapter::named("agy", "conv-live-present"));
        let live_terms = agy_live_adapter.terminal_opens.clone();
        let live_dirs = agy_live_adapter.directory_opens.clone();
        let (mgr_live, mut rx_live) = JobManager::open_in_memory_with_home(
            cfg_for_home(&home),
            vec![agy_live_adapter],
            home.clone(),
        )
        .unwrap();
        let j_live = mgr_live
            .submit_job(SubmitJobRequest {
                goal: "Present agy session".to_string(),
                workdir: Some(proj.clone()),
                mode: JobMode::Plan,
                effort: JobEffort::Low,
                harness: Some("agy".to_string()),
            })
            .await
            .unwrap();
        loop {
            let ev = tokio::time::timeout(Duration::from_secs(3), rx_live.recv())
                .await
                .unwrap()
                .unwrap();
            if matches!(ev, JobEvent::Completed(ref d) if d.job.id == j_live.id) {
                break;
            }
        }
        mgr_live.open_job_terminal(Some(&j_live.id)).await.unwrap();
        assert_eq!(live_terms.lock().unwrap().len(), 1);
        assert_eq!(live_terms.lock().unwrap()[0].0, "conv-live-present");
        assert!(live_dirs.lock().unwrap().is_empty());

        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn job_manager_propagates_sandbox_config_to_harness_adapters() {
        let root = std::env::temp_dir().join(format!("orca-jobs-sbxcfg-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        let db_default = root.join("default.db");
        let db_custom = root.join("custom.db");

        // 1. Secure-by-default JobsConfig propagates default SandboxConfig to all 3 adapters.
        let default_cfg = JobsConfig::default();
        let expected_default = SandboxConfig::from_jobs_config(&default_cfg);
        assert!(!expected_default.agy_pass_gemini_api_key);
        assert_eq!(expected_default.agy_gemini_api_key_env, None);
        assert!(!expected_default.claude_pass_anthropic_api_key);
        assert!(!expected_default.codex_pass_openai_api_key);
        assert!(expected_default.extra_scrub_env_vars.is_empty());
        assert!(expected_default.isolate_worker_loopback);

        let (agy_def, claude_def, codex_def) = build_default_adapters(&default_cfg);
        let expected_default_dbg = format!("sandbox_config: {expected_default:?}");
        for (name, dbg) in [
            ("agy", format!("{agy_def:?}")),
            ("claude", format!("{claude_def:?}")),
            ("codex", format!("{codex_def:?}")),
        ] {
            assert!(
                dbg.contains(&expected_default_dbg),
                "default {name} adapter missing propagated SandboxConfig: {dbg}"
            );
        }
        let (mgr_def, _rx_def) = JobManager::open(&db_default, default_cfg, 0).unwrap();
        assert_eq!(
            SandboxConfig::from_jobs_config(mgr_def.config()),
            expected_default
        );
        assert!(mgr_def.inner.adapters.contains_key("agy"));
        assert!(mgr_def.inner.adapters.contains_key("claude"));
        assert!(mgr_def.inner.adapters.contains_key("codex"));

        // 2. Explicit overrides propagate identically to AgyAdapter, ClaudeAdapter, and CodexAdapter.
        let custom_cfg = JobsConfig {
            agy_pass_gemini_api_key: true,
            agy_gemini_api_key_env: Some("CUSTOM_AGY_KEY".to_string()),
            claude_pass_anthropic_api_key: true,
            codex_pass_openai_api_key: true,
            isolate_worker_loopback: false,
            ..JobsConfig::default()
        };
        let expected_custom = SandboxConfig::from_jobs_config(&custom_cfg);
        assert!(expected_custom.agy_pass_gemini_api_key);
        assert_eq!(
            expected_custom.agy_gemini_api_key_env.as_deref(),
            Some("CUSTOM_AGY_KEY")
        );
        assert!(expected_custom.claude_pass_anthropic_api_key);
        assert!(expected_custom.codex_pass_openai_api_key);
        assert!(expected_custom.extra_scrub_env_vars.is_empty());
        assert!(!expected_custom.isolate_worker_loopback);

        let (agy_cust, claude_cust, codex_cust) = build_default_adapters(&custom_cfg);
        let expected_custom_dbg = format!("sandbox_config: {expected_custom:?}");
        for (name, dbg) in [
            ("agy", format!("{agy_cust:?}")),
            ("claude", format!("{claude_cust:?}")),
            ("codex", format!("{codex_cust:?}")),
        ] {
            assert!(
                dbg.contains(&expected_custom_dbg),
                "custom {name} adapter missing propagated SandboxConfig: {dbg}"
            );
        }
        let (mgr_cust, _rx_cust) = JobManager::open(&db_custom, custom_cfg, 0).unwrap();
        let mgr_sandbox_cfg = SandboxConfig::from_jobs_config(mgr_cust.config());
        assert_eq!(mgr_sandbox_cfg, expected_custom);
        assert!(mgr_cust.inner.adapters.contains_key("agy"));
        assert!(mgr_cust.inner.adapters.contains_key("claude"));
        assert!(mgr_cust.inner.adapters.contains_key("codex"));

        // 3. Dedicated key env var and all provider keys are scrubbed from plain-shell env plans.
        let plain_plan = crate::harness::sandbox::resolve_harness_env_plan(None, &mgr_sandbox_cfg);
        for key in [
            "CUSTOM_AGY_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "ANTHROPIC_API_KEY",
            "OPENAI_API_KEY",
            "OPENROUTER_API_KEY",
            "OLLAMA_API_KEY",
        ] {
            assert!(
                plain_plan.remove_keys.iter().any(|k| k == key),
                "plain-shell env plan must strip {key}"
            );
        }
        assert!(plain_plan.inject_gemini_api_key.is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn retention_deletes_only_settled_history_and_preserves_every_pending_review() {
        let root =
            std::env::temp_dir().join(format!("orca-jobs-retention-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        let db = root.join("jobs.db");
        let (manager, _rx) = JobManager::open(&db, JobsConfig::default(), 0).unwrap();
        let now = DateTime::parse_from_rfc3339("2026-06-01T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let old = "2026-01-01T00:00:00Z";
        let boundary = "2026-05-02T00:00:00Z";
        {
            let conn = manager.inner.conn.lock().unwrap();
            for (id, status, state, stamp) in [
                ("keep-edit", "completed", "pending_review", old),
                ("keep-partial", "failed", "pending_review", old),
                ("keep-stopped", "cancelled", "pending_review", old),
                ("keep-unknown", "completed", "newer_state", old),
                ("keep-active", "running", "none", old),
                ("keep-queue", "queued", "none", old),
                ("old-project", "completed", "applied", old),
                ("old-declined", "failed", "discarded", old),
                ("old-record", "cancelled", "none", old),
                ("at-boundary", "completed", "none", boundary),
            ] {
                conn.execute(
                    "INSERT INTO jobs (id, harness, title, goal, workdir, mode, effort,
                    status, steps_json, created_at_utc, worktree_state)
                    VALUES (?1, 'agy','Example','edit','/tmp','execute','low',?2,'[]',?3,?4)",
                    params![id, status, stamp, state],
                )
                .unwrap();
            }
        }
        assert_eq!(manager.prune_older_than_at(0, now).unwrap(), 0);
        assert_eq!(manager.prune_older_than_at(30, now).unwrap(), 3);
        assert!(manager.get_job(Some("at-boundary")).is_ok());
        assert_eq!(manager.purge_at(Some(30), now).unwrap(), 0);
        assert_eq!(manager.purge(None).unwrap(), 1);
        let survivors = manager.list_jobs(20).unwrap();
        assert_eq!(survivors.len(), 6);
        assert!(survivors.iter().all(|job| job.id.starts_with("keep-")));
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn purge_older_than_at_rejects_out_of_range_days_without_panicking() {
        let root =
            std::env::temp_dir().join(format!("orca-jobs-purge-oob-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        let db = root.join("jobs.db");
        let (mgr, _rx) = JobManager::open(&db, JobsConfig::default(), 0).unwrap();
        let now = Utc::now();

        let err_max = mgr
            .purge_at(Some(u32::MAX), now)
            .expect_err("u32::MAX days must return InvalidRequest rather than panicking");
        assert!(matches!(err_max, JobError::InvalidRequest(_)));

        let err_huge = mgr
            .prune_older_than_at(200_000_000, now)
            .expect_err("out-of-range days must return InvalidRequest rather than panicking");
        assert!(matches!(err_huge, JobError::InvalidRequest(_)));

        assert_eq!(mgr.purge_at(Some(30), now).unwrap(), 0);

        let _ = fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn recover_orphaned_jobs_preserves_dirty_worktree_as_pending_review_and_cleans_empty() {
        let home = make_fake_home();
        let repo = home.join("Work").join("demo-orphan-wt");
        let wt_root = home.join("worktrees");
        let db_path = home.join("state").join("ledger.db");
        fs::create_dir_all(&repo).unwrap();
        fs::create_dir_all(&wt_root).unwrap();
        fs::create_dir_all(db_path.parent().unwrap()).unwrap();

        let git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .arg("-C")
                .arg(&repo)
                .args(args)
                .env("GIT_AUTHOR_NAME", "Orca Test")
                .env("GIT_AUTHOR_EMAIL", "orca@test.local")
                .env("GIT_COMMITTER_NAME", "Orca Test")
                .env("GIT_COMMITTER_EMAIL", "orca@test.local")
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };
        git(&["init", "-b", "main"]);
        fs::write(repo.join("lib.rs"), "pub fn value() -> u32 { 1 }\n").unwrap();
        git(&["add", "-A"]);
        git(&["commit", "-m", "initial"]);

        // Create three isolated worktrees simulating jobs active when the daemon died:
        // 1. Dirty worktree with partial edits -> MUST recover as `pending_review`.
        // 2. Clean/unedited worktree -> MUST be discarded and set to `none`.
        // 3. Missing-on-disk worktree -> MUST prune branch and set to `none`.
        let dirty_id = "orphan-dirty-0001";
        let clean_id = "orphan-clean-0002";
        let missing_id = "orphan-missing-0003";

        let wt_dirty = worktree::create_worktree_in_root(&repo, dirty_id, &wt_root)
            .unwrap()
            .expect("dirty worktree created");
        fs::write(
            wt_dirty.worktree_path.join("lib.rs"),
            "pub fn value() -> u32 { 42 }\n",
        )
        .unwrap();
        fs::write(
            wt_dirty.worktree_path.join("partial.rs"),
            "pub fn recovered() -> bool { true }\n",
        )
        .unwrap();

        let wt_clean = worktree::create_worktree_in_root(&repo, clean_id, &wt_root)
            .unwrap()
            .expect("clean worktree created");

        let wt_missing = worktree::create_worktree_in_root(&repo, missing_id, &wt_root)
            .unwrap()
            .expect("missing worktree created");
        fs::remove_dir_all(&wt_missing.worktree_path).unwrap();

        // Persist all three as active (`running`/`queued`) rows directly in SQLite.
        {
            let mut conn = Connection::open(&db_path).unwrap();
            configure_and_migrate(&mut conn, true).unwrap();
            let insert_row = |id: &str, status: &str, wt: &WorktreeHandle| {
                conn.execute(
                    r#"
                    INSERT INTO jobs (
                        id, harness, conversation_id, title, goal, workdir, mode, effort, status,
                        current_step, steps_json, created_at_utc, started_at_utc,
                        worktree_path, worktree_branch, repo_root, worktree_state
                    ) VALUES (
                        ?1, 'agy', NULL, ?2, 'implement change', ?3, 'execute', 'medium', ?4,
                        'Editing files', '[]', '2026-12-01T10:00:00Z', '2026-12-01T10:00:01Z',
                        ?5, ?6, ?7, 'active'
                    )
                    "#,
                    params![
                        id,
                        format!("Job {id}"),
                        repo.to_string_lossy().as_ref(),
                        status,
                        wt.worktree_path.to_string_lossy().as_ref(),
                        wt.branch.as_str(),
                        wt.repo_root.to_string_lossy().as_ref(),
                    ],
                )
                .unwrap();
            };
            insert_row(dirty_id, "running", &wt_dirty);
            insert_row(clean_id, "running", &wt_clean);
            insert_row(missing_id, "queued", &wt_missing);
        }

        // Simulate daemon restart opening the SQLite DB with orphan recovery enabled.
        let mut cfg = cfg_for_home(&home);
        cfg.isolate_git_worktree = true;
        let mut conn = Connection::open(&db_path).unwrap();
        configure_and_migrate(&mut conn, true).unwrap();
        let (mgr, _rx) = JobManager::from_connection(
            conn,
            JobManagerOptions {
                db_path: Some(db_path.clone()),
                cfg,
                retention_days: 0,
                adapters: vec![Arc::new(MockAdapter::new("conv-restart"))],
                home_dir_override: Some(home.clone()),
                worktrees_root_override: Some(wt_root.clone()),
                recover_orphans: true,
                cancel_wait_timeout: CANCEL_WAIT_TIMEOUT,
            },
        )
        .unwrap();

        assert!(mgr.active_jobs().unwrap().is_empty());

        // 1. Dirty orphaned job recovered as `failed` + `pending_review` with diff & worktree intact.
        let dirty_detail = mgr.get_job(Some(dirty_id)).unwrap();
        assert_eq!(dirty_detail.job.status, JobStatus::Failed);
        assert!(dirty_detail.job.current_step.is_none());
        assert_eq!(
            dirty_detail.job.error_text.as_deref(),
            Some("Interrupted by daemon restart — partial changes preserved for review")
        );
        assert_eq!(
            dirty_detail.job.worktree_state.as_deref(),
            Some("pending_review")
        );
        assert!(dirty_detail.job.diff_stat.is_some());
        assert!(dirty_detail
            .diff_preview
            .as_deref()
            .unwrap_or("")
            .contains("partial.rs"));
        assert_eq!(
            dirty_detail.worktree_path.as_deref(),
            Some(wt_dirty.worktree_path.to_string_lossy().as_ref())
        );
        assert_eq!(
            dirty_detail.worktree_branch.as_deref(),
            Some(wt_dirty.branch.as_str())
        );
        assert!(wt_dirty.worktree_path.join("partial.rs").is_file());
        // Verify immutable `diff_tree_sha` and `repo_root` were stored in SQLite.
        {
            let db = mgr.inner.conn.lock().unwrap();
            let (repo_col, sha_col): (Option<String>, Option<String>) = db
                .query_row(
                    "SELECT repo_root, diff_tree_sha FROM jobs WHERE id = ?1",
                    params![dirty_id],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .unwrap();
            assert_eq!(
                repo_col.as_deref(),
                Some(wt_dirty.repo_root.to_string_lossy().as_ref())
            );
            assert!(
                sha_col.as_deref().is_some_and(|s| s.len() >= 40),
                "expected valid diff_tree_sha, got {sha_col:?}"
            );
        }

        // User can apply the preserved partial edits cleanly onto the live repository!
        let applied = mgr.apply_job_changes(Some(dirty_id)).unwrap();
        assert_eq!(applied.worktree_state.as_deref(), Some("applied"));
        assert_eq!(
            fs::read_to_string(repo.join("lib.rs")).unwrap(),
            "pub fn value() -> u32 { 42 }\n"
        );
        assert!(repo.join("partial.rs").is_file());
        assert!(!wt_dirty.worktree_path.exists());

        // 2. Clean orphaned job recovered as `failed` + `none` and tidied up its worktree & branch.
        let clean_detail = mgr.get_job(Some(clean_id)).unwrap();
        assert_eq!(clean_detail.job.status, JobStatus::Failed);
        assert_eq!(
            clean_detail.job.error_text.as_deref(),
            Some("Interrupted by daemon restart")
        );
        assert_eq!(clean_detail.job.worktree_state.as_deref(), Some("none"));
        assert!(clean_detail.worktree_path.is_none());
        assert!(clean_detail.worktree_branch.is_none());
        assert!(clean_detail.job.diff_stat.is_none());
        assert!(!wt_clean.worktree_path.exists());

        // 3. Missing-on-disk orphaned job recovered cleanly as `failed` + `none`.
        let missing_detail = mgr.get_job(Some(missing_id)).unwrap();
        assert_eq!(missing_detail.job.status, JobStatus::Failed);
        assert_eq!(missing_detail.job.worktree_state.as_deref(), Some("none"));
        assert!(missing_detail.worktree_path.is_none());
        assert!(missing_detail.worktree_branch.is_none());

        // Confirm no temporary `orca/job-*` branches remain in the repository.
        let branches_out = std::process::Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args(["branch", "--list", "orca/job-*"])
            .output()
            .unwrap();
        assert!(
            String::from_utf8_lossy(&branches_out.stdout)
                .trim()
                .is_empty(),
            "expected all temporary branches cleaned up, got: {}",
            String::from_utf8_lossy(&branches_out.stdout)
        );

        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn concurrent_ledger_and_job_manager_open_same_db_zero_busy_and_unified_pragmas() {
        let dir = std::env::temp_dir().join(format!("orca-unified-open-{}", uuid::Uuid::new_v4()));
        let state_dir = dir.join("orca");
        let db_path = state_dir.join("ledger.db");
        let home = make_fake_home();

        // Wave 1: 8 simultaneous threads (4 Ledger::open + 4 JobManager::open_with_adapters)
        // racing to initialize the EXACT SAME nonexistent `orca/ledger.db` behind a barrier.
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let mut ledger_handles = Vec::new();
        let mut job_handles = Vec::new();

        for i in 0..8usize {
            let b = Arc::clone(&barrier);
            let p = db_path.clone();
            if i % 2 == 0 {
                ledger_handles.push(std::thread::spawn(move || {
                    b.wait();
                    crate::ledger::Ledger::open(&p)
                }));
            } else {
                let cfg = cfg_for_home(&home);
                job_handles.push(std::thread::spawn(move || {
                    b.wait();
                    let adapter: Arc<dyn HarnessAdapter> =
                        Arc::new(MockAdapter::new(&format!("conv-race-{i}")));
                    JobManager::open_with_adapters(&p, cfg, 0, vec![adapter]).map(|(m, _rx)| m)
                }));
            }
        }

        let mut ledgers = Vec::new();
        for (idx, h) in ledger_handles.into_iter().enumerate() {
            let l = h
                .join()
                .expect("Ledger::open thread must not panic")
                .unwrap_or_else(|err| panic!("Ledger::open thread {idx} failed: {err}"));
            assert_eq!(
                l.schema_version().unwrap(),
                crate::ledger::LEDGER_SCHEMA_VERSION
            );
            ledgers.push(l);
        }

        let mut managers = Vec::new();
        for (idx, h) in job_handles.into_iter().enumerate() {
            let mgr = h
                .join()
                .expect("JobManager::open thread must not panic")
                .unwrap_or_else(|err| panic!("JobManager::open thread {idx} failed: {err}"));
            // Verify unified PRAGMAs on every opened JobManager connection.
            {
                let conn = mgr.inner.conn.lock().unwrap();
                let jm: String = conn
                    .pragma_query_value(None, "journal_mode", |r| r.get(0))
                    .unwrap();
                let fk: i64 = conn
                    .pragma_query_value(None, "foreign_keys", |r| r.get(0))
                    .unwrap();
                let sd: i64 = conn
                    .pragma_query_value(None, "secure_delete", |r| r.get(0))
                    .unwrap();
                let bt: i64 = conn
                    .pragma_query_value(None, "busy_timeout", |r| r.get(0))
                    .unwrap();
                let sync_mode: i64 = conn
                    .pragma_query_value(None, "synchronous", |r| r.get(0))
                    .unwrap();
                assert_eq!(jm.to_ascii_lowercase(), "wal");
                assert_eq!(fk, 1, "JobManager must enable PRAGMA foreign_keys = ON");
                assert_eq!(sd, 1, "JobManager must enable PRAGMA secure_delete = ON");
                assert_eq!(bt, 5000, "JobManager must set PRAGMA busy_timeout = 5000");
                assert_eq!(
                    sync_mode, 1,
                    "JobManager must set PRAGMA synchronous = NORMAL"
                );
            }
            managers.push(mgr);
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = fs::symlink_metadata(&state_dir)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            let db_mode = fs::symlink_metadata(&db_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700, "state directory must be 0700");
            assert_eq!(db_mode, 0o600, "ledger.db must be 0600");
            for suffix in ["-wal", "-shm"] {
                let sidecar = PathBuf::from(format!("{}{suffix}", db_path.display()));
                if sidecar.exists() {
                    let smode =
                        fs::symlink_metadata(&sidecar).unwrap().permissions().mode() & 0o777;
                    assert_eq!(smode, 0o600, "sidecar {suffix} must be 0600");
                }
            }
        }

        // Cross-component consistency: insert a job row via JobManager and read usage via Ledger.
        {
            let conn = managers[0].inner.conn.lock().unwrap();
            conn.execute(
                "INSERT INTO jobs (id, harness, title, goal, workdir, mode, effort, status, steps_json, created_at_utc, duration_ms) \
                 VALUES ('unified-job-1', 'agy', 'Unified test', 'goal', '/tmp', 'plan', 'low', 'completed', '[]', '2026-12-01T12:00:00Z', 1200)",
                [],
            )
            .unwrap();
        }
        let snap = ledgers[0]
            .query_usage_snapshot_with_privacy(None, false)
            .unwrap();
        assert_eq!(snap.jobs_by_harness.len(), 1);
        assert_eq!(snap.jobs_by_harness[0].harness, "agy");
        assert_eq!(snap.jobs_by_harness[0].completed_jobs, 1);

        drop(ledgers);
        drop(managers);

        // Wave 2: 8 simultaneous openers racing on a legacy rollback-journal DB missing BOTH
        // Ledger's migration columns/FTS AND JobManager's 7 worktree columns + indexes.
        let legacy_dir =
            std::env::temp_dir().join(format!("orca-unified-legacy-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&legacy_dir).unwrap();
        let legacy_db = legacy_dir.join("ledger.db");
        {
            let c = Connection::open(&legacy_db).unwrap();
            c.execute_batch(
                r#"
                CREATE TABLE turns (
                  id TEXT PRIMARY KEY, ts_utc TEXT NOT NULL, session_id TEXT NOT NULL,
                  trigger_mode TEXT NOT NULL, wake_score REAL, transcript_raw TEXT NOT NULL,
                  audio_duration_ms INTEGER, active_window_class TEXT, active_window_title TEXT,
                  active_workspace INTEGER, open_apps_json TEXT, route TEXT NOT NULL,
                  matched_rule TEXT, model_id TEXT, thinking_level TEXT,
                  prompt_tokens INTEGER, completion_tokens INTEGER, tool_calls_json TEXT NOT NULL,
                  reply_text TEXT, error_text TEXT, latency_asr_ms INTEGER,
                  latency_route_ms INTEGER, latency_exec_ms INTEGER, latency_ttfa_ms INTEGER,
                  latency_total_ms INTEGER, barge_in_interrupted INTEGER DEFAULT 0,
                  user_feedback TEXT, correction_note TEXT
                );
                CREATE TABLE jobs (
                  id TEXT PRIMARY KEY, harness TEXT NOT NULL, conversation_id TEXT,
                  title TEXT NOT NULL, goal TEXT NOT NULL, workdir TEXT NOT NULL,
                  mode TEXT NOT NULL, effort TEXT NOT NULL, status TEXT NOT NULL,
                  current_step TEXT, steps_json TEXT NOT NULL, summary TEXT,
                  full_response TEXT, error_text TEXT, created_at_utc TEXT NOT NULL,
                  started_at_utc TEXT, finished_at_utc TEXT, duration_ms INTEGER
                );
                "#,
            )
            .unwrap();
        }

        let b2 = Arc::new(std::sync::Barrier::new(8));
        let mut h2 = Vec::new();
        for i in 0..8usize {
            let b = Arc::clone(&b2);
            let p = legacy_db.clone();
            let cfg = cfg_for_home(&home);
            h2.push(std::thread::spawn(move || {
                b.wait();
                if i % 2 == 0 {
                    crate::ledger::Ledger::open(&p)
                        .map(|_| ())
                        .map_err(|e| e.to_string())
                } else {
                    JobManager::open_without_recovery(&p, cfg)
                        .map(|_| ())
                        .map_err(|e| e.to_string())
                }
            }));
        }
        for (idx, h) in h2.into_iter().enumerate() {
            h.join()
                .expect("legacy race thread must not panic")
                .unwrap_or_else(|err| panic!("legacy race thread {idx} failed: {err}"));
        }

        let verify_mgr =
            JobManager::open_without_recovery(&legacy_db, cfg_for_home(&home)).unwrap();
        {
            let conn = verify_mgr.inner.conn.lock().unwrap();
            assert!(
                jobs_schema_is_current(&conn).unwrap(),
                "all worktree columns and indexes must exist after concurrent legacy migration"
            );
            let jm: String = conn
                .pragma_query_value(None, "journal_mode", |r| r.get(0))
                .unwrap();
            assert_eq!(jm.to_ascii_lowercase(), "wal");
        }

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&legacy_dir);
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn jobs_fast_path_skips_write_lock_and_open_refuses_symlinks() {
        let dir = std::env::temp_dir().join(format!("orca-jobs-fastpath-{}", uuid::Uuid::new_v4()));
        let state_dir = dir.join("orca");
        let db_path = state_dir.join("ledger.db");
        let home = make_fake_home();

        // Initialize both Ledger and JobManager schemas cleanly.
        {
            let _l = crate::ledger::Ledger::open(&db_path).unwrap();
            let _m = JobManager::open_without_recovery(&db_path, cfg_for_home(&home)).unwrap();
        }

        // Hold an active `BEGIN IMMEDIATE` write lock on another connection — BOTH `JobManager`
        // and `Ledger` fast-path opens MUST succeed immediately with ZERO write lock acquired!
        let mut locker = Connection::open(&db_path).unwrap();
        let tx = locker
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .unwrap();
        tx.execute(
            "INSERT INTO jobs (id, harness, title, goal, workdir, mode, effort, status, steps_json, created_at_utc) \
             VALUES ('uncommitted-lock-holder', 'agy', 'Holder', 'goal', '/tmp', 'plan', 'low', 'completed', '[]', '2026-12-01T00:00:00Z')",
            [],
        )
        .unwrap();

        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let db_clone = db_path.clone();
        let home_clone = home.clone();
        let opener = std::thread::spawn(move || {
            let _m1 =
                JobManager::open_without_recovery(&db_clone, cfg_for_home(&home_clone)).unwrap();
            let (_m2, _rx) =
                JobManager::open_with_adapters(&db_clone, cfg_for_home(&home_clone), 0, Vec::new())
                    .unwrap();
            let _l = crate::ledger::Ledger::open(&db_clone).unwrap();
            done_tx.send(()).unwrap();
        });

        done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("already-migrated JobManager/Ledger opens must skip write locks on boot");
        drop(tx);
        drop(locker);
        opener.join().unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = fs::symlink_metadata(&state_dir)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            let db_mode = fs::symlink_metadata(&db_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700);
            assert_eq!(db_mode, 0o600);

            // Symlinked parent directory, dangling leaf symlink, and symlinked `-wal` refused.
            let real_dir = dir.join("real_dir");
            fs::create_dir_all(&real_dir).unwrap();
            let sym_dir = dir.join("sym_dir");
            std::os::unix::fs::symlink(&real_dir, &sym_dir).unwrap();
            assert!(matches!(
                JobManager::open_without_recovery(&sym_dir.join("ledger.db"), cfg_for_home(&home)),
                Err(JobError::Io(_))
            ));

            let dangling = dir.join("dangling_jobs.db");
            std::os::unix::fs::symlink(dir.join("nowhere.db"), &dangling).unwrap();
            assert!(matches!(
                JobManager::open_without_recovery(&dangling, cfg_for_home(&home)),
                Err(JobError::Io(_))
            ));

            let wal_victim = dir.join("wal_victim.db");
            std::os::unix::fs::symlink(
                dir.join("target_wal"),
                PathBuf::from(format!("{}-wal", wal_victim.display())),
            )
            .unwrap();
            assert!(matches!(
                JobManager::open_without_recovery(&wal_victim, cfg_for_home(&home)),
                Err(JobError::Io(_))
            ));
        }

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn job_manager_poisoned_conn_lock_returns_lock_poisoned() {
        let home = make_fake_home();
        let (mgr, _rx) = JobManager::open_in_memory(cfg_for_home(&home), Vec::new()).unwrap();

        let inner = Arc::clone(&mgr.inner);
        let _ = std::thread::spawn(move || {
            let _guard = inner.conn.lock().unwrap();
            panic!("intentional job conn poison");
        })
        .join();

        assert!(matches!(mgr.list_jobs(10), Err(JobError::LockPoisoned)));
        assert!(matches!(mgr.active_jobs(), Err(JobError::LockPoisoned)));
        assert!(matches!(
            mgr.recent_terminal_jobs(5),
            Err(JobError::LockPoisoned)
        ));

        let _ = fs::remove_dir_all(&home);
    }
}
