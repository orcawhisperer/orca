use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::{self, File};
use std::io::{BufWriter, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use regex::Regex;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;
use uuid::Uuid;

use crate::types::{LedgerStats, RiskClass, RouteKind, ToolResult, TriggerMode, TurnRecord};

/// Locked training dataset JSONL schema version (`schema_version: 1`).
pub const TRAINING_SCHEMA_VERSION: u32 = 1;

/// Maximum number of personal memories stored in the `memories` table.
pub const MAX_STORED_MEMORIES: usize = 200;

/// Maximum Unicode scalar characters permitted in a single memory `content` field.
pub const MAX_MEMORY_CONTENT_CHARS: usize = 400;

/// Maximum Unicode scalar characters permitted in a memory `category` field.
pub const MAX_MEMORY_CATEGORY_CHARS: usize = 32;

/// Default category applied when a caller supplies an empty memory category.
pub const DEFAULT_MEMORY_CATEGORY: &str = "general";

/// Minimum occurrences of a normalized non-T0 phrase to qualify as a reflex promotion candidate.
pub const REFLEX_CANDIDATE_MIN_COUNT: u64 = 3;

/// Valid `kind` values recorded in the `api_usage` table.
pub const API_USAGE_KIND_GEMINI_FLASH: &str = "gemini_flash";
pub const API_USAGE_KIND_GEMINI_DECISION: &str = "gemini_decision";
pub const API_USAGE_KIND_WEB_SEARCH: &str = "web_search";
pub const API_USAGE_KIND_SCREEN_INSPECT: &str = "screen_inspect";
pub const API_USAGE_KIND_CRASH_TRIAGE: &str = "crash_triage";

pub const VALID_API_USAGE_KINDS: &[&str] = &[
    API_USAGE_KIND_GEMINI_FLASH,
    API_USAGE_KIND_GEMINI_DECISION,
    API_USAGE_KIND_WEB_SEARCH,
    API_USAGE_KIND_SCREEN_INSPECT,
    API_USAGE_KIND_CRASH_TRIAGE,
];

/// A single cloud API usage event persisted in the `api_usage` SQLite table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiUsageRecord {
    pub id: String,
    pub ts_utc: String,
    pub kind: String,
    pub model_id: String,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub latency_ms: Option<i64>,
}

/// A single private personal memory stored in the `memories` SQLite table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryItem {
    pub id: String,
    pub ts_utc: String,
    pub updated_ts_utc: String,
    pub category: String,
    pub content: String,
    pub pinned: bool,
}

/// Aggregated token counts for a single model identifier across a usage window.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelTokenUsage {
    pub model_id: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
}

/// Aggregated delegated background job statistics grouped by harness (`agy`/`claude`/`codex`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarnessUsageRow {
    pub harness: String,
    pub total_jobs: u64,
    pub completed_jobs: u64,
    pub failed_jobs: u64,
    pub cancelled_jobs: u64,
    pub active_jobs: u64,
    pub total_duration_ms: i64,
}

/// Frequently repeated non-T0 phrase eligible for promotion into a `$0` local Tier-0 reflex or routine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReflexCandidate {
    pub phrase: String,
    pub count: u64,
    pub avg_latency_ms: i64,
    pub top_tool: Option<String>,
}

/// Raw aggregated usage telemetry returned by [`Ledger::query_usage_snapshot`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawUsageSnapshot {
    pub total_turns: u64,
    pub local_turns: u64,
    pub decision_turns: u64,
    pub cloud_turns: u64,
    pub error_turns: u64,
    pub cancelled_turns: u64,
    pub bad_feedback_turns: u64,
    pub barge_in_interrupted_turns: u64,
    pub tokens_by_model: Vec<ModelTokenUsage>,
    pub decision_calls: u64,
    pub web_search_calls: u64,
    pub screen_inspect_calls: u64,
    pub crash_triage_calls: u64,
    #[serde(default)]
    pub has_decision_tokens: bool,
    #[serde(default)]
    pub has_screen_inspect_tokens: bool,
    pub asr_ms: Vec<i64>,
    pub route_ms: Vec<i64>,
    pub exec_ms: Vec<i64>,
    pub ttfa_ms: Vec<i64>,
    pub total_ms: Vec<i64>,
    pub decision_ms: Vec<i64>,
    pub tool_counts: Vec<(String, u64)>,
    pub jobs_by_harness: Vec<HarnessUsageRow>,
    pub reflex_candidates: Vec<ReflexCandidate>,
}

/// Output serialization format for [`Ledger::export_dataset`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    #[default]
    Training,
    Raw,
}

impl ExportFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Training => "training",
            Self::Raw => "raw",
        }
    }
}

impl fmt::Display for ExportFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ExportFormat {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "training" => Ok(Self::Training),
            "raw" => Ok(Self::Raw),
            other => Err(format!(
                "invalid export format '{other}' (expected 'training' or 'raw')"
            )),
        }
    }
}

/// Filtering and serialization options for [`Ledger::export_dataset`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportDatasetOptions {
    pub format: ExportFormat,
    pub since_days: Option<u32>,
    pub only_with_decisions: bool,
    pub exclude_errors: bool,
}

/// Summary statistics returned by [`Ledger::export_dataset`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportDatasetStats {
    pub rows_exported: usize,
    pub rows_skipped: usize,
    pub redactions_applied: usize,
}

/// Minimum interval between opportunistic retention prunes triggered during `insert_turn`.
const AUTO_PRUNE_INTERVAL: Duration = Duration::from_secs(3600);

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS turns (
  id                     TEXT PRIMARY KEY,
  ts_utc                 TEXT NOT NULL,
  session_id             TEXT NOT NULL,

  -- Input & Exact OS Context (crucial features for future T1 router training)
  trigger_mode           TEXT NOT NULL,
  wake_score             REAL,
  transcript_raw         TEXT NOT NULL,
  audio_duration_ms      INTEGER,
  active_window_class    TEXT,
  active_window_title    TEXT,
  active_workspace       INTEGER,
  open_apps_json         TEXT,

  -- Routing & Model Decision
  route                  TEXT NOT NULL,
  matched_rule           TEXT,
  model_id               TEXT,
  thinking_level         TEXT,
  prompt_tokens          INTEGER,
  completion_tokens      INTEGER,

  -- Execution & Reply
  tool_calls_json        TEXT NOT NULL,
  reply_text             TEXT,
  error_text             TEXT,

  -- Full Latency Breakdown (ms)
  latency_asr_ms         INTEGER,
  latency_route_ms       INTEGER,
  latency_exec_ms        INTEGER,
  latency_ttfa_ms        INTEGER,
  latency_total_ms       INTEGER,

  -- Quality / Distillation Signals
  barge_in_interrupted   INTEGER DEFAULT 0,
  user_feedback          TEXT,
  correction_note        TEXT,

  -- Discourse / Thread Tracking
  thread_id              TEXT,
  discourse_mode         TEXT,

  -- Gemini Decisions API (Tier-0.5) Telemetry
  decision_json          TEXT,
  decision_ms            INTEGER
);

CREATE INDEX IF NOT EXISTS idx_turns_ts_utc ON turns(ts_utc);
CREATE INDEX IF NOT EXISTS idx_turns_route ON turns(route);

CREATE TABLE IF NOT EXISTS api_usage (
  id                TEXT PRIMARY KEY,
  ts_utc            TEXT NOT NULL,
  kind              TEXT NOT NULL,
  model_id          TEXT NOT NULL,
  prompt_tokens     INTEGER NOT NULL DEFAULT 0,
  completion_tokens INTEGER NOT NULL DEFAULT 0,
  latency_ms        INTEGER
);

CREATE INDEX IF NOT EXISTS idx_api_usage_ts_utc ON api_usage(ts_utc);
CREATE INDEX IF NOT EXISTS idx_api_usage_kind ON api_usage(kind);

CREATE TABLE IF NOT EXISTS memories (
  id                TEXT PRIMARY KEY,
  ts_utc            TEXT NOT NULL,
  updated_ts_utc    TEXT NOT NULL,
  category          TEXT NOT NULL,
  content           TEXT NOT NULL,
  pinned            INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_memories_updated_ts_utc ON memories(updated_ts_utc);
"#;

/// Nullable columns safely added to existing `ledger.db` tables via idempotent `ALTER TABLE`.
const MIGRATION_COLUMNS: &[(&str, &str)] = &[
    ("thread_id", "ALTER TABLE turns ADD COLUMN thread_id TEXT"),
    (
        "discourse_mode",
        "ALTER TABLE turns ADD COLUMN discourse_mode TEXT",
    ),
    (
        "decision_json",
        "ALTER TABLE turns ADD COLUMN decision_json TEXT",
    ),
    (
        "decision_ms",
        "ALTER TABLE turns ADD COLUMN decision_ms INTEGER",
    ),
];

#[derive(Debug, Error)]
pub enum LedgerError {
    #[error("SQLite error: {0}")]
    Sql(#[from] rusqlite::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("ambiguous turn id prefix '{0}': matches {1} turns")]
    AmbiguousId(String, usize),
    #[error("ambiguous memory query '{query}': matches {count} memories; be more specific or pass a memory ID")]
    AmbiguousMemoryQuery { query: String, count: usize },
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("mutex poisoned")]
    LockPoisoned,
}

/// Thread-safe SQLite WAL telemetry & training ledger (`~/.local/state/orca/ledger.db`).
#[derive(Clone)]
pub struct Ledger {
    conn: Arc<Mutex<Connection>>,
    path: Option<PathBuf>,
    retention_days: u32,
    privacy_mode: bool,
    last_pruned: Arc<Mutex<Option<Instant>>>,
}

impl Ledger {
    /// Opens (or creates) a persistent SQLite WAL database at `path` without automatic pruning.
    ///
    /// Creates any missing parent directory with `0o700` permissions (and enforces `0o700` on a
    /// dedicated `orca` state directory) and sets newly created database files to `0o600`.
    pub fn open(path: &Path) -> Result<Self, LedgerError> {
        Self::open_with_retention(path, 0)
    }

    /// Opens (or creates) a persistent SQLite WAL database at `path` and immediately prunes
    /// any turns older than `retention_days` (`0` = keep forever).
    pub fn open_with_retention(path: &Path, retention_days: u32) -> Result<Self, LedgerError> {
        let existed = path.exists();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let parent_existed = parent.exists();
                fs::create_dir_all(parent)?;
                #[cfg(unix)]
                if !parent_existed || parent.file_name().and_then(|n| n.to_str()) == Some("orca") {
                    use std::os::unix::fs::PermissionsExt;
                    fs::set_permissions(parent, fs::Permissions::from_mode(0o700))?;
                }
            }
        }
        let conn = Connection::open(path)?;
        configure_and_migrate(&conn, true)?;
        #[cfg(unix)]
        if !existed {
            set_db_permissions_0600(path)?;
        }

        let ledger = Self {
            conn: Arc::new(Mutex::new(conn)),
            path: Some(path.to_path_buf()),
            retention_days,
            privacy_mode: false,
            last_pruned: Arc::new(Mutex::new(None)),
        };

        if retention_days > 0 {
            let _ = ledger.prune_retention(retention_days)?;
            if let Ok(mut guard) = ledger.last_pruned.lock() {
                *guard = Some(Instant::now());
            }
        }

        Ok(ledger)
    }

    /// Opens an in-memory SQLite ledger for unit tests.
    pub fn open_in_memory() -> Result<Self, LedgerError> {
        Self::open_in_memory_with_retention(0)
    }

    /// Opens an in-memory SQLite ledger with a configured `retention_days` policy for tests.
    pub fn open_in_memory_with_retention(retention_days: u32) -> Result<Self, LedgerError> {
        let conn = Connection::open_in_memory()?;
        configure_and_migrate(&conn, false)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            path: None,
            retention_days,
            privacy_mode: false,
            last_pruned: Arc::new(Mutex::new(None)),
        })
    }

    /// Configures privacy mode on this ledger handle (affects sensitive text stripping in
    /// [`Self::query_usage_snapshot`]).
    pub fn with_privacy_mode(mut self, privacy_mode: bool) -> Self {
        self.privacy_mode = privacy_mode;
        self
    }

    pub fn privacy_mode(&self) -> bool {
        self.privacy_mode
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn retention_days(&self) -> u32 {
        self.retention_days
    }

    /// Inserts a completed `TurnRecord` into the `turns` table.
    pub fn insert_turn(&self, rec: &TurnRecord) -> Result<(), LedgerError> {
        let open_apps_json = serde_json::to_string(&rec.open_apps)?;
        let tool_calls_json = serde_json::to_string(&rec.tool_calls)?;

        let conn = self.conn.lock().map_err(|_| LedgerError::LockPoisoned)?;
        conn.execute(
            r#"
            INSERT INTO turns (
                id, ts_utc, session_id,
                trigger_mode, wake_score, transcript_raw, audio_duration_ms,
                active_window_class, active_window_title, active_workspace, open_apps_json,
                route, matched_rule, model_id, thinking_level, prompt_tokens, completion_tokens,
                tool_calls_json, reply_text, error_text,
                latency_asr_ms, latency_route_ms, latency_exec_ms, latency_ttfa_ms, latency_total_ms,
                barge_in_interrupted, user_feedback, correction_note,
                thread_id, discourse_mode, decision_json, decision_ms
            ) VALUES (
                ?1, ?2, ?3,
                ?4, ?5, ?6, ?7,
                ?8, ?9, ?10, ?11,
                ?12, ?13, ?14, ?15, ?16, ?17,
                ?18, ?19, ?20,
                ?21, ?22, ?23, ?24, ?25,
                ?26, ?27, ?28,
                ?29, ?30, ?31, ?32
            )
            "#,
            params![
                rec.id,
                rec.ts_utc,
                rec.session_id,
                rec.trigger_mode.as_str(),
                rec.wake_score,
                rec.transcript_raw,
                rec.audio_duration_ms,
                rec.active_window_class,
                rec.active_window_title,
                rec.active_workspace,
                open_apps_json,
                rec.route.as_str().as_ref(),
                rec.matched_rule,
                rec.model_id,
                rec.thinking_level,
                rec.prompt_tokens,
                rec.completion_tokens,
                tool_calls_json,
                rec.reply_text,
                rec.error_text,
                rec.latency_asr_ms,
                rec.latency_route_ms,
                rec.latency_exec_ms,
                rec.latency_ttfa_ms,
                rec.latency_total_ms,
                i32::from(rec.barge_in_interrupted),
                rec.user_feedback,
                rec.correction_note,
                rec.thread_id,
                rec.discourse_mode,
                rec.decision_json,
                rec.decision_ms,
            ],
        )?;
        drop(conn);

        if self.retention_days > 0 {
            let should_prune = self
                .last_pruned
                .lock()
                .map(|guard| {
                    guard
                        .map(|t| t.elapsed() >= AUTO_PRUNE_INTERVAL)
                        .unwrap_or(true)
                })
                .unwrap_or(false);
            if should_prune {
                let _ = self.prune_retention(self.retention_days);
                if let Ok(mut guard) = self.last_pruned.lock() {
                    *guard = Some(Instant::now());
                }
            }
        }

        Ok(())
    }

    /// Deletes turns older than `retention_days` (`0` = keep forever, returns `Ok(0)`).
    pub fn prune_retention(&self, retention_days: u32) -> Result<usize, LedgerError> {
        self.prune_retention_at(retention_days, Utc::now())
    }

    /// Deterministic variant of `prune_retention` parameterized by `now` (for tests).
    pub fn prune_retention_at(
        &self,
        retention_days: u32,
        now: DateTime<Utc>,
    ) -> Result<usize, LedgerError> {
        if retention_days == 0 {
            return Ok(0);
        }
        self.purge_older_than_at(retention_days, now)
    }

    /// Manually purges turns from the ledger.
    ///
    /// - `older_than_days = Some(days)`: deletes turns strictly older than `days` days.
    /// - `older_than_days = None`: deletes ALL turns from the ledger.
    pub fn purge(&self, older_than_days: Option<u32>) -> Result<usize, LedgerError> {
        self.purge_at(older_than_days, Utc::now())
    }

    /// Deterministic variant of `purge` parameterized by `now` (for tests).
    pub fn purge_at(
        &self,
        older_than_days: Option<u32>,
        now: DateTime<Utc>,
    ) -> Result<usize, LedgerError> {
        match older_than_days {
            Some(days) => self.purge_older_than_at(days, now),
            None => {
                let conn = self.conn.lock().map_err(|_| LedgerError::LockPoisoned)?;
                let deleted = conn.execute("DELETE FROM turns", [])?;
                if deleted > 0 && self.path.is_some() {
                    let _ = conn.execute_batch("VACUUM; PRAGMA wal_checkpoint(TRUNCATE);");
                }
                Ok(deleted)
            }
        }
    }

    /// Deletes turns strictly older than `now - days` using RFC3339 timestamp parsing.
    pub fn purge_older_than_at(
        &self,
        days: u32,
        now: DateTime<Utc>,
    ) -> Result<usize, LedgerError> {
        let cutoff = now - chrono::Duration::days(i64::from(days));
        let cutoff_str = cutoff.to_rfc3339();

        let conn = self.conn.lock().map_err(|_| LedgerError::LockPoisoned)?;
        let expired_ids: Vec<String> = {
            let mut stmt = conn.prepare("SELECT id, ts_utc FROM turns")?;
            let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
            let mut ids = Vec::new();
            for row in rows {
                let (id, ts_raw) = row?;
                let is_expired = match DateTime::parse_from_rfc3339(&ts_raw) {
                    Ok(dt) => dt.with_timezone(&Utc) < cutoff,
                    Err(_) => ts_raw < cutoff_str,
                };
                if is_expired {
                    ids.push(id);
                }
            }
            ids
        };

        if expired_ids.is_empty() {
            return Ok(0);
        }

        let tx = conn.unchecked_transaction()?;
        let mut deleted = 0usize;
        {
            let mut del_stmt = tx.prepare("DELETE FROM turns WHERE id = ?1")?;
            for id in &expired_ids {
                deleted += del_stmt.execute(params![id])?;
            }
        }
        tx.commit()?;

        if deleted > 0 && self.path.is_some() {
            let _ = conn.execute_batch("VACUUM; PRAGMA wal_checkpoint(TRUNCATE);");
        }
        Ok(deleted)
    }

    /// Returns the most recent `limit` turns in chronological order (oldest first).
    pub fn tail(&self, limit: usize) -> Result<Vec<TurnRecord>, LedgerError> {
        let conn = self.conn.lock().map_err(|_| LedgerError::LockPoisoned)?;
        let mut stmt = conn.prepare(
            r#"
            SELECT
                id, ts_utc, session_id,
                trigger_mode, wake_score, transcript_raw, audio_duration_ms,
                active_window_class, active_window_title, active_workspace, open_apps_json,
                route, matched_rule, model_id, thinking_level, prompt_tokens, completion_tokens,
                tool_calls_json, reply_text, error_text,
                latency_asr_ms, latency_route_ms, latency_exec_ms, latency_ttfa_ms, latency_total_ms,
                barge_in_interrupted, user_feedback, correction_note,
                thread_id, discourse_mode, decision_json, decision_ms
            FROM turns
            ORDER BY ts_utc DESC, rowid DESC
            LIMIT ?1
            "#,
        )?;
        let rows = stmt.query_map(params![limit as i64], row_to_turn_record)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        out.reverse();
        Ok(out)
    }

    /// Returns all turns in chronological order.
    pub fn all_turns(&self) -> Result<Vec<TurnRecord>, LedgerError> {
        let conn = self.conn.lock().map_err(|_| LedgerError::LockPoisoned)?;
        let mut stmt = conn.prepare(
            r#"
            SELECT
                id, ts_utc, session_id,
                trigger_mode, wake_score, transcript_raw, audio_duration_ms,
                active_window_class, active_window_title, active_workspace, open_apps_json,
                route, matched_rule, model_id, thinking_level, prompt_tokens, completion_tokens,
                tool_calls_json, reply_text, error_text,
                latency_asr_ms, latency_route_ms, latency_exec_ms, latency_ttfa_ms, latency_total_ms,
                barge_in_interrupted, user_feedback, correction_note,
                thread_id, discourse_mode, decision_json, decision_ms
            FROM turns
            ORDER BY ts_utc ASC, rowid ASC
            "#,
        )?;
        let rows = stmt.query_map([], row_to_turn_record)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Marks user feedback (`"good"`, `"bad"`, `"corrected"`) and optional note for a turn.
    /// Supports full turn IDs or unique prefixes (>= 6 chars). Returns `true` if a row was updated.
    pub fn mark_feedback(
        &self,
        id_or_prefix: &str,
        feedback: &str,
        note: Option<&str>,
    ) -> Result<bool, LedgerError> {
        let conn = self.conn.lock().map_err(|_| LedgerError::LockPoisoned)?;
        let updated = conn.execute(
            "UPDATE turns SET user_feedback = ?1, correction_note = ?2 WHERE id = ?3",
            params![feedback, note, id_or_prefix],
        )?;
        if updated > 0 {
            return Ok(true);
        }

        if id_or_prefix.len() >= 6 {
            let pattern = format!("{id_or_prefix}%");
            let mut stmt = conn.prepare("SELECT id FROM turns WHERE id LIKE ?1")?;
            let matches: Vec<String> = stmt
                .query_map(params![pattern], |r| r.get::<_, String>(0))?
                .collect::<Result<_, _>>()?;
            if matches.len() == 1 {
                conn.execute(
                    "UPDATE turns SET user_feedback = ?1, correction_note = ?2 WHERE id = ?3",
                    params![feedback, note, &matches[0]],
                )?;
                return Ok(true);
            } else if matches.len() > 1 {
                return Err(LedgerError::AmbiguousId(
                    id_or_prefix.to_string(),
                    matches.len(),
                ));
            }
        }
        Ok(false)
    }

    /// Computes aggregate routing counts, token totals, T0 hit rate, and p50/p95 latencies.
    pub fn stats(&self) -> Result<LedgerStats, LedgerError> {
        let conn = self.conn.lock().map_err(|_| LedgerError::LockPoisoned)?;
        let mut stmt = conn.prepare(
            r#"
            SELECT
                route,
                prompt_tokens,
                completion_tokens,
                latency_asr_ms,
                latency_route_ms,
                latency_exec_ms,
                latency_ttfa_ms,
                latency_total_ms
            FROM turns
            "#,
        )?;

        let mut stats = LedgerStats::default();
        let mut asr_vals = Vec::new();
        let mut route_vals = Vec::new();
        let mut exec_vals = Vec::new();
        let mut ttfa_vals = Vec::new();
        let mut total_vals = Vec::new();

        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            stats.total_turns += 1;
            let route: String = row.get(0)?;
            match route.as_str() {
                "t0_fixed" => stats.t0_turns += 1,
                "gemini_flash" => stats.gemini_turns += 1,
                s if s.starts_with("t0_5_decision:") => stats.gemini_turns += 1,
                "cancelled" => stats.cancelled_turns += 1,
                "error" => stats.error_turns += 1,
                _ => {}
            }
            if let Some(pt) = row.get::<_, Option<i64>>(1)? {
                stats.total_prompt_tokens += pt;
            }
            if let Some(ct) = row.get::<_, Option<i64>>(2)? {
                stats.total_completion_tokens += ct;
            }
            if let Some(v) = row.get::<_, Option<i64>>(3)? {
                asr_vals.push(v);
            }
            if let Some(v) = row.get::<_, Option<i64>>(4)? {
                route_vals.push(v);
            }
            if let Some(v) = row.get::<_, Option<i64>>(5)? {
                exec_vals.push(v);
            }
            if let Some(v) = row.get::<_, Option<i64>>(6)? {
                ttfa_vals.push(v);
            }
            if let Some(v) = row.get::<_, Option<i64>>(7)? {
                total_vals.push(v);
            }
        }

        if stats.total_turns > 0 {
            stats.t0_hit_rate = stats.t0_turns as f64 / stats.total_turns as f64;
        }

        stats.p50_asr_ms = percentile(&mut asr_vals, 50);
        stats.p95_asr_ms = percentile(&mut asr_vals, 95);
        stats.p50_route_ms = percentile(&mut route_vals, 50);
        stats.p95_route_ms = percentile(&mut route_vals, 95);
        stats.p50_exec_ms = percentile(&mut exec_vals, 50);
        stats.p95_exec_ms = percentile(&mut exec_vals, 95);
        stats.p50_ttfa_ms = percentile(&mut ttfa_vals, 50);
        stats.p95_ttfa_ms = percentile(&mut ttfa_vals, 95);
        stats.p50_total_ms = percentile(&mut total_vals, 50);
        stats.p95_total_ms = percentile(&mut total_vals, 95);

        Ok(stats)
    }

    /// Exports all ledger turns as newline-delimited JSONL for Section 7 eval & fine-tuning.
    pub fn export_jsonl(&self, out_path: &Path) -> Result<usize, LedgerError> {
        let turns = self.all_turns()?;
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(out_path)?;
        let mut writer = BufWriter::new(file);
        for turn in &turns {
            serde_json::to_writer(&mut writer, turn)?;
            writer.write_all(b"\n")?;
        }
        writer.flush()?;
        Ok(turns.len())
    }

    /// Exports ledger turns to `out_path` atomically with strict `0o600` permissions (refusing
    /// symlink targets) in either privacy-scrubbed `schema_version: 1` `Training` format or
    /// filtered `Raw` `TurnRecord` format.
    pub fn export_dataset(
        &self,
        out_path: &Path,
        opts: &ExportDatasetOptions,
    ) -> Result<ExportDatasetStats, LedgerError> {
        self.export_dataset_at(out_path, opts, Utc::now())
    }

    /// Deterministic-clock variant of [`Self::export_dataset`] for unit tests.
    pub fn export_dataset_at(
        &self,
        out_path: &Path,
        opts: &ExportDatasetOptions,
        now: DateTime<Utc>,
    ) -> Result<ExportDatasetStats, LedgerError> {
        let validated_out = validate_export_path(out_path, self.path.as_deref(), None)?;
        let turns = self.all_turns()?;
        let cutoff = opts
            .since_days
            .map(|days| now - chrono::Duration::days(i64::from(days)));
        let cutoff_str = cutoff.map(|dt| dt.to_rfc3339());

        let (tmp_path, file) = create_private_export_temp_file(&validated_out)?;
        let write_result = (|| -> Result<ExportDatasetStats, LedgerError> {
            let mut writer = BufWriter::new(file);
            let mut stats = ExportDatasetStats::default();
            let mut session_map: HashMap<String, String> = HashMap::new();
            let mut thread_map: HashMap<String, String> = HashMap::new();

            for turn in &turns {
                if let Some(cutoff_dt) = cutoff {
                    let keep = match DateTime::parse_from_rfc3339(&turn.ts_utc) {
                        Ok(dt) => dt.with_timezone(&Utc) >= cutoff_dt,
                        Err(_) => cutoff_str
                            .as_deref()
                            .is_none_or(|c| turn.ts_utc.as_str() >= c),
                    };
                    if !keep {
                        stats.rows_skipped += 1;
                        continue;
                    }
                }

                if opts.only_with_decisions
                    && turn
                        .decision_json
                        .as_deref()
                        .map(str::trim)
                        .is_none_or(str::is_empty)
                {
                    stats.rows_skipped += 1;
                    continue;
                }

                let has_error = turn_has_error(turn);
                if opts.exclude_errors && has_error {
                    stats.rows_skipped += 1;
                    continue;
                }

                match opts.format {
                    ExportFormat::Raw => {
                        serde_json::to_writer(&mut writer, turn)?;
                        writer.write_all(b"\n")?;
                        stats.rows_exported += 1;
                    }
                    ExportFormat::Training => {
                        stats.rows_exported += 1;
                        let turn_ref = format!("t_{:05}", stats.rows_exported);
                        let session_ref = pseudonymize_ref(&mut session_map, &turn.session_id, "s");
                        let thread_ref = turn
                            .thread_id
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(|tid| pseudonymize_ref(&mut thread_map, tid, "th"));

                        let (record, redactions) = build_training_record(
                            turn,
                            turn_ref,
                            session_ref,
                            thread_ref,
                            has_error,
                        );
                        stats.redactions_applied += redactions;
                        serde_json::to_writer(&mut writer, &record)?;
                        writer.write_all(b"\n")?;
                    }
                }
            }

            writer.flush()?;
            let inner_file = writer.into_inner().map_err(|e| e.into_error())?;
            inner_file.sync_all()?;
            Ok(stats)
        })();

        match write_result {
            Ok(stats) => {
                if let Err(err) = fs::rename(&tmp_path, &validated_out) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(LedgerError::Io(err));
                }
                Ok(stats)
            }
            Err(err) => {
                let _ = fs::remove_file(&tmp_path);
                Err(err)
            }
        }
    }

    /// Records a single cloud API usage event in the `api_usage` table using the current UTC time.
    ///
    /// Valid `kind` values: `"gemini_flash"`, `"gemini_decision"`, `"web_search"`,
    /// `"screen_inspect"`, `"crash_triage"`.
    pub fn record_api_usage(
        &self,
        kind: &str,
        model_id: &str,
        prompt_tokens: i64,
        completion_tokens: i64,
        latency_ms: Option<i64>,
    ) -> Result<ApiUsageRecord, LedgerError> {
        self.record_api_usage_at(
            &Utc::now().to_rfc3339(),
            kind,
            model_id,
            prompt_tokens,
            completion_tokens,
            latency_ms,
        )
    }

    /// Deterministic-timestamp variant of [`Self::record_api_usage`] for tests and replay.
    pub fn record_api_usage_at(
        &self,
        ts_utc: &str,
        kind: &str,
        model_id: &str,
        prompt_tokens: i64,
        completion_tokens: i64,
        latency_ms: Option<i64>,
    ) -> Result<ApiUsageRecord, LedgerError> {
        let norm_kind = sanitize_ledger_text(kind, 32).to_ascii_lowercase();
        if !VALID_API_USAGE_KINDS.contains(&norm_kind.as_str()) {
            return Err(LedgerError::InvalidInput(format!(
                "unsupported api_usage kind '{}' (expected one of: {})",
                kind,
                VALID_API_USAGE_KINDS.join(", ")
            )));
        }

        let clean_model = sanitize_ledger_text(model_id, 128);
        let final_model = if clean_model.is_empty() {
            "unknown".to_string()
        } else {
            clean_model
        };
        let clean_ts = sanitize_ledger_text(ts_utc, 64);
        let final_ts = if clean_ts.is_empty() {
            Utc::now().to_rfc3339()
        } else {
            clean_ts
        };

        let record = ApiUsageRecord {
            id: Uuid::new_v4().to_string(),
            ts_utc: final_ts,
            kind: norm_kind,
            model_id: final_model,
            prompt_tokens: prompt_tokens.max(0),
            completion_tokens: completion_tokens.max(0),
            latency_ms: latency_ms.map(|v| v.max(0)),
        };

        let conn = self.conn.lock().map_err(|_| LedgerError::LockPoisoned)?;
        conn.execute(
            r#"
            INSERT INTO api_usage (
                id, ts_utc, kind, model_id, prompt_tokens, completion_tokens, latency_ms
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
            "#,
            params![
                record.id,
                record.ts_utc,
                record.kind,
                record.model_id,
                record.prompt_tokens,
                record.completion_tokens,
                record.latency_ms,
            ],
        )?;
        Ok(record)
    }

    /// Queries `api_usage` records at or after `since_utc` (`None` returns all rows),
    /// ordered chronologically (`ts_utc ASC`).
    pub fn query_api_usage_since(
        &self,
        since_utc: Option<&str>,
    ) -> Result<Vec<ApiUsageRecord>, LedgerError> {
        let conn = self.conn.lock().map_err(|_| LedgerError::LockPoisoned)?;
        query_api_usage_rows(&conn, since_utc)
    }

    /// Saves or refreshes a private personal memory in the `memories` table.
    ///
    /// - Strips control/bidi characters, caps `content <= 400` chars and `category <= 32` chars.
    /// - Deduplicates identical normalized content by updating its timestamp, category, and pin flag.
    /// - Enforces at most `200` stored memories ([`MAX_STORED_MEMORIES`]).
    pub fn save_memory(
        &self,
        category: &str,
        content: &str,
        pinned: bool,
    ) -> Result<MemoryItem, LedgerError> {
        self.save_memory_at(&Utc::now().to_rfc3339(), category, content, pinned)
    }

    /// Deterministic-timestamp variant of [`Self::save_memory`] for unit tests.
    pub fn save_memory_at(
        &self,
        ts_utc: &str,
        category: &str,
        content: &str,
        pinned: bool,
    ) -> Result<MemoryItem, LedgerError> {
        let clean_content = sanitize_ledger_text(content, MAX_MEMORY_CONTENT_CHARS);
        if clean_content.is_empty() {
            return Err(LedgerError::InvalidInput(
                "memory content cannot be empty".to_string(),
            ));
        }

        let raw_cat = sanitize_ledger_text(category, MAX_MEMORY_CATEGORY_CHARS).to_ascii_lowercase();
        let has_explicit_cat = !raw_cat.is_empty();
        let clean_category = if has_explicit_cat {
            raw_cat
        } else {
            DEFAULT_MEMORY_CATEGORY.to_string()
        };

        let clean_ts = sanitize_ledger_text(ts_utc, 64);
        let now_ts = if clean_ts.is_empty() {
            Utc::now().to_rfc3339()
        } else {
            clean_ts
        };

        let target_norm = normalize_memory_content(&clean_content);
        let conn = self.conn.lock().map_err(|_| LedgerError::LockPoisoned)?;

        let existing_all = fetch_all_memories_ordered(&conn)?;
        if let Some(existing) = existing_all
            .iter()
            .find(|item| normalize_memory_content(&item.content) == target_norm)
        {
            let next_pinned = existing.pinned || pinned;
            let next_category = if has_explicit_cat {
                clean_category
            } else {
                existing.category.clone()
            };
            conn.execute(
                "UPDATE memories SET updated_ts_utc = ?1, category = ?2, content = ?3, pinned = ?4 WHERE id = ?5",
                params![
                    now_ts,
                    next_category,
                    clean_content,
                    i32::from(next_pinned),
                    existing.id,
                ],
            )?;
            return Ok(MemoryItem {
                id: existing.id.clone(),
                ts_utc: existing.ts_utc.clone(),
                updated_ts_utc: now_ts,
                category: next_category,
                content: clean_content,
                pinned: next_pinned,
            });
        }

        if existing_all.len() >= MAX_STORED_MEMORIES {
            return Err(LedgerError::InvalidInput(format!(
                "memory limit reached ({MAX_STORED_MEMORIES}); forget an older memory first"
            )));
        }

        let item = MemoryItem {
            id: Uuid::new_v4().to_string(),
            ts_utc: now_ts.clone(),
            updated_ts_utc: now_ts,
            category: clean_category,
            content: clean_content,
            pinned,
        };
        conn.execute(
            r#"
            INSERT INTO memories (id, ts_utc, updated_ts_utc, category, content, pinned)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6)
            "#,
            params![
                item.id,
                item.ts_utc,
                item.updated_ts_utc,
                item.category,
                item.content,
                i32::from(item.pinned),
            ],
        )?;
        Ok(item)
    }

    /// Lists stored personal memories ordered pinned-first, then newest-updated first.
    pub fn list_memories(&self, limit: usize) -> Result<Vec<MemoryItem>, LedgerError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock().map_err(|_| LedgerError::LockPoisoned)?;
        let mut stmt = conn.prepare(
            r#"
            SELECT id, ts_utc, updated_ts_utc, category, content, pinned
            FROM memories
            ORDER BY pinned DESC, updated_ts_utc DESC, rowid DESC
            LIMIT ?1
            "#,
        )?;
        let rows = stmt.query_map(params![limit as i64], row_to_memory_item)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Case-insensitive substring search across both `category` and `content`
    /// (pinned first, newest first).
    pub fn search_memories(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<MemoryItem>, LedgerError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let needle = sanitize_ledger_text(query, MAX_MEMORY_CONTENT_CHARS).to_lowercase();
        if needle.is_empty() {
            return self.list_memories(limit);
        }

        let conn = self.conn.lock().map_err(|_| LedgerError::LockPoisoned)?;
        let all = fetch_all_memories_ordered(&conn)?;
        let matches: Vec<MemoryItem> = all
            .into_iter()
            .filter(|m| {
                m.category.to_lowercase().contains(&needle)
                    || m.content.to_lowercase().contains(&needle)
            })
            .take(limit)
            .collect();
        Ok(matches)
    }

    /// Deletes a memory by exact ID first, unique ID prefix (`>= 6` chars), exact normalized
    /// content, or unique content substring (`>= 3` chars); returns the deleted item.
    ///
    /// Rejects ambiguous multi-match queries with [`LedgerError::AmbiguousMemoryQuery`] and
    /// short (`< 3` chars) non-exact substring queries with [`LedgerError::InvalidInput`].
    pub fn forget_memory(&self, id_or_query: &str) -> Result<Option<MemoryItem>, LedgerError> {
        let query = sanitize_ledger_text(id_or_query, MAX_MEMORY_CONTENT_CHARS);
        if query.is_empty() {
            return Ok(None);
        }

        let conn = self.conn.lock().map_err(|_| LedgerError::LockPoisoned)?;
        let all = fetch_all_memories_ordered(&conn)?;
        if all.is_empty() {
            return Ok(None);
        }

        // 1. Exact ID match.
        if let Some(found) = all.iter().find(|m| m.id == query).cloned() {
            conn.execute("DELETE FROM memories WHERE id = ?1", params![&found.id])?;
            return Ok(Some(found));
        }

        // 2. Unique ID prefix match (>= 6 chars).
        if query.len() >= 6 {
            let id_matches: Vec<&MemoryItem> =
                all.iter().filter(|m| m.id.starts_with(&query)).collect();
            if id_matches.len() == 1 {
                let found = id_matches[0].clone();
                conn.execute("DELETE FROM memories WHERE id = ?1", params![&found.id])?;
                return Ok(Some(found));
            } else if id_matches.len() > 1 {
                return Err(LedgerError::AmbiguousMemoryQuery {
                    query,
                    count: id_matches.len(),
                });
            }
        }

        // 3. Exact normalized content match.
        let query_norm = normalize_memory_content(&query);
        if let Some(found) = all
            .iter()
            .find(|m| normalize_memory_content(&m.content) == query_norm)
            .cloned()
        {
            conn.execute("DELETE FROM memories WHERE id = ?1", params![&found.id])?;
            return Ok(Some(found));
        }

        // 4. Case-insensitive substring match on `content` (requires >= 3 chars & unique match).
        let needle_lower = query.to_lowercase();
        let needle_chars = needle_lower.chars().count();
        if needle_chars < 3 {
            return Err(LedgerError::InvalidInput(
                "memory forget query must be at least 3 characters (or an exact memory ID)"
                    .to_string(),
            ));
        }

        let content_matches: Vec<&MemoryItem> = all
            .iter()
            .filter(|m| m.content.to_lowercase().contains(&needle_lower))
            .collect();

        if content_matches.is_empty() {
            return Ok(None);
        }
        if content_matches.len() == 1 {
            let found = content_matches[0].clone();
            conn.execute("DELETE FROM memories WHERE id = ?1", params![&found.id])?;
            return Ok(Some(found));
        }

        Err(LedgerError::AmbiguousMemoryQuery {
            query,
            count: content_matches.len(),
        })
    }

    /// Aggregates turns, cloud API usage, delegated jobs, latencies, top tools, and reflex
    /// promotion candidates for the requested UTC window (`None` = all time).
    ///
    /// Uses this ledger handle's configured `privacy_mode`.
    pub fn query_usage_snapshot(
        &self,
        since_utc: Option<&str>,
    ) -> Result<RawUsageSnapshot, LedgerError> {
        self.query_usage_snapshot_with_privacy(since_utc, self.privacy_mode)
    }

    /// Aggregates usage analytics with an explicit `privacy_mode` toggle controlling whether
    /// sensitive/private transcripts are strictly stripped from reflex promotion candidates.
    pub fn query_usage_snapshot_with_privacy(
        &self,
        since_utc: Option<&str>,
        privacy_mode: bool,
    ) -> Result<RawUsageSnapshot, LedgerError> {
        let since_clean = since_utc.map(str::trim).filter(|s| !s.is_empty());
        let since_dt = since_clean
            .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
            .map(|dt| dt.with_timezone(&Utc));
        let coarse_sql_cutoff = since_dt.map(|dt| {
            (dt - chrono::Duration::days(1))
                .format("%Y-%m-%d")
                .to_string()
        });

        let conn = self.conn.lock().map_err(|_| LedgerError::LockPoisoned)?;
        let mut snap = RawUsageSnapshot::default();

        // 1. Aggregate `turns` table.
        let mut turns_flash_tokens: HashMap<String, (u64, u64)> = HashMap::new();
        let mut turns_decision_tokens: HashMap<String, (u64, u64)> = HashMap::new();
        let mut tool_map: HashMap<String, u64> = HashMap::new();
        let mut turns_with_decision: u64 = 0;
        let mut tool_web_search_calls: u64 = 0;
        let mut tool_screen_inspect_calls: u64 = 0;

        #[derive(Default)]
        struct ReflexAccum {
            count: u64,
            latency_sum_ms: i64,
            latency_samples: u64,
            tools: HashMap<String, u64>,
        }
        let mut reflex_map: HashMap<String, ReflexAccum> = HashMap::new();

        {
            let sql = if coarse_sql_cutoff.is_some() {
                r#"
                SELECT
                    ts_utc, route, model_id, prompt_tokens, completion_tokens,
                    tool_calls_json, transcript_raw, reply_text,
                    latency_asr_ms, latency_route_ms, latency_exec_ms, latency_ttfa_ms, latency_total_ms,
                    barge_in_interrupted, user_feedback, decision_json, decision_ms
                FROM turns
                WHERE ts_utc >= ?1
                "#
            } else {
                r#"
                SELECT
                    ts_utc, route, model_id, prompt_tokens, completion_tokens,
                    tool_calls_json, transcript_raw, reply_text,
                    latency_asr_ms, latency_route_ms, latency_exec_ms, latency_ttfa_ms, latency_total_ms,
                    barge_in_interrupted, user_feedback, decision_json, decision_ms
                FROM turns
                "#
            };
            let mut stmt = conn.prepare(sql)?;
            let mut rows = if let Some(ref coarse) = coarse_sql_cutoff {
                stmt.query(params![coarse])?
            } else {
                stmt.query([])?
            };

            while let Some(row) = rows.next()? {
                let ts_raw: String = row.get(0)?;
                if !ts_is_at_or_after(&ts_raw, since_dt, since_clean) {
                    continue;
                }

                snap.total_turns += 1;
                let route: String = row.get(1)?;
                let is_t0_5_decision = route.starts_with("t0_5_decision");
                if route.starts_with("t0_fixed") {
                    snap.local_turns += 1;
                } else if is_t0_5_decision {
                    snap.decision_turns += 1;
                } else if route == "gemini_flash" {
                    snap.cloud_turns += 1;
                } else if route == "error" {
                    snap.error_turns += 1;
                } else if route == "cancelled" {
                    snap.cancelled_turns += 1;
                }

                let model_opt: Option<String> = row.get(2)?;
                let prompt_opt: Option<i64> = row.get(3)?;
                let comp_opt: Option<i64> = row.get(4)?;
                let pt = prompt_opt.unwrap_or(0).max(0) as u64;
                let ct = comp_opt.unwrap_or(0).max(0) as u64;
                if pt > 0 || ct > 0 {
                    let default_model = if is_t0_5_decision {
                        "gemini-decision-1"
                    } else {
                        "gemini-flash"
                    };
                    let model_key = model_opt
                        .as_deref()
                        .map(|m| sanitize_ledger_text(m, 128))
                        .filter(|m| !m.is_empty())
                        .unwrap_or_else(|| default_model.to_string());
                    let target_map = if is_t0_5_decision {
                        &mut turns_decision_tokens
                    } else {
                        &mut turns_flash_tokens
                    };
                    let entry = target_map.entry(model_key).or_insert((0, 0));
                    entry.0 = entry.0.saturating_add(pt);
                    entry.1 = entry.1.saturating_add(ct);
                }

                let tool_calls_raw: String = row.get(5)?;
                let tool_names = parse_tool_names(&tool_calls_raw);
                for tool_name in &tool_names {
                    *tool_map.entry(tool_name.clone()).or_insert(0) += 1;
                    if tool_name == "web_search" {
                        tool_web_search_calls += 1;
                    } else if tool_name == "screen_inspect" {
                        tool_screen_inspect_calls += 1;
                    }
                }

                let transcript_raw: String = row.get(6)?;
                let reply_text: Option<String> = row.get(7)?;
                if let Some(v) = row.get::<_, Option<i64>>(8)? {
                    if v >= 0 {
                        snap.asr_ms.push(v);
                    }
                }
                if let Some(v) = row.get::<_, Option<i64>>(9)? {
                    if v >= 0 {
                        snap.route_ms.push(v);
                    }
                }
                if let Some(v) = row.get::<_, Option<i64>>(10)? {
                    if v >= 0 {
                        snap.exec_ms.push(v);
                    }
                }
                if let Some(v) = row.get::<_, Option<i64>>(11)? {
                    if v >= 0 {
                        snap.ttfa_ms.push(v);
                    }
                }
                let total_ms_opt = row.get::<_, Option<i64>>(12)?;
                if let Some(v) = total_ms_opt {
                    if v >= 0 {
                        snap.total_ms.push(v);
                    }
                }

                let barge_in: i32 = row.get::<_, Option<i32>>(13)?.unwrap_or(0);
                if barge_in != 0 {
                    snap.barge_in_interrupted_turns += 1;
                }
                let feedback: Option<String> = row.get(14)?;
                if feedback
                    .as_deref()
                    .map(str::trim)
                    .is_some_and(|f| f.eq_ignore_ascii_case("bad"))
                {
                    snap.bad_feedback_turns += 1;
                }

                let decision_json: Option<String> = row.get(15)?;
                let decision_ms: Option<i64> = row.get(16)?;
                let had_decision = decision_ms.is_some()
                    || decision_json
                        .as_deref()
                        .map(str::trim)
                        .is_some_and(|s| !s.is_empty());
                if had_decision {
                    turns_with_decision += 1;
                }
                if let Some(v) = decision_ms {
                    if v >= 0 {
                        snap.decision_ms.push(v);
                    }
                }

                // Collect normalized non-T0 transcripts for reflex promotion candidates.
                let is_non_t0_completed = !route.starts_with("t0_fixed")
                    && route != "cancelled"
                    && route != "error";
                if is_non_t0_completed {
                    if let Some(phrase) = sanitize_reflex_candidate_phrase(
                        &transcript_raw,
                        reply_text.as_deref(),
                        &tool_names,
                        privacy_mode,
                    ) {
                        let acc = reflex_map.entry(phrase).or_default();
                        acc.count += 1;
                        if let Some(ms) = total_ms_opt.filter(|&v| v >= 0) {
                            acc.latency_sum_ms = acc.latency_sum_ms.saturating_add(ms);
                            acc.latency_samples += 1;
                        }
                        for tool_name in &tool_names {
                            *acc.tools.entry(tool_name.clone()).or_insert(0) += 1;
                        }
                    }
                }
            }
        }

        // 2. Aggregate `api_usage` table without double-counting `gemini_flash` or `gemini_decision` turns.
        let api_rows = query_api_usage_rows(&conn, since_clean)?;
        let mut api_flash_tokens: HashMap<String, (u64, u64)> = HashMap::new();
        let mut api_decision_tokens: HashMap<String, (u64, u64)> = HashMap::new();
        let mut extra_api_tokens: HashMap<String, (u64, u64)> = HashMap::new();
        let mut api_decision_calls: u64 = 0;
        let mut api_web_search_calls: u64 = 0;
        let mut api_screen_inspect_calls: u64 = 0;
        let mut api_crash_triage_calls: u64 = 0;
        let mut has_screen_inspect_tokens = false;
        let mut api_decision_latencies: Vec<i64> = Vec::new();

        for row in api_rows {
            let pt = row.prompt_tokens.max(0) as u64;
            let ct = row.completion_tokens.max(0) as u64;
            match row.kind.as_str() {
                API_USAGE_KIND_GEMINI_FLASH => {
                    let entry = api_flash_tokens.entry(row.model_id).or_insert((0, 0));
                    entry.0 = entry.0.saturating_add(pt);
                    entry.1 = entry.1.saturating_add(ct);
                }
                API_USAGE_KIND_GEMINI_DECISION => {
                    api_decision_calls += 1;
                    if let Some(ms) = row.latency_ms.filter(|&v| v >= 0) {
                        api_decision_latencies.push(ms);
                    }
                    if pt > 0 || ct > 0 {
                        let entry = api_decision_tokens.entry(row.model_id).or_insert((0, 0));
                        entry.0 = entry.0.saturating_add(pt);
                        entry.1 = entry.1.saturating_add(ct);
                    }
                }
                API_USAGE_KIND_WEB_SEARCH => {
                    api_web_search_calls += 1;
                    if pt > 0 || ct > 0 {
                        let entry = extra_api_tokens.entry(row.model_id).or_insert((0, 0));
                        entry.0 = entry.0.saturating_add(pt);
                        entry.1 = entry.1.saturating_add(ct);
                    }
                }
                API_USAGE_KIND_SCREEN_INSPECT => {
                    api_screen_inspect_calls += 1;
                    if pt > 0 || ct > 0 {
                        has_screen_inspect_tokens = true;
                        let entry = extra_api_tokens.entry(row.model_id).or_insert((0, 0));
                        entry.0 = entry.0.saturating_add(pt);
                        entry.1 = entry.1.saturating_add(ct);
                    }
                }
                API_USAGE_KIND_CRASH_TRIAGE => {
                    api_crash_triage_calls += 1;
                    if pt > 0 || ct > 0 {
                        let entry = extra_api_tokens.entry(row.model_id).or_insert((0, 0));
                        entry.0 = entry.0.saturating_add(pt);
                        entry.1 = entry.1.saturating_add(ct);
                    }
                }
                _ => {}
            }
        }

        // Merge `turns` + `api_usage` gemini_flash AND gemini_decision tokens via per-model max so
        // dual-logged turns are NEVER double-counted while out-of-band `api_usage` calls are captured.
        let mut combined_tokens: HashMap<String, (u64, u64)> = HashMap::new();
        let flash_models: HashSet<String> = turns_flash_tokens
            .keys()
            .chain(api_flash_tokens.keys())
            .cloned()
            .collect();
        for model in flash_models {
            let (tp, tc) = turns_flash_tokens.get(&model).copied().unwrap_or((0, 0));
            let (ap, ac) = api_flash_tokens.get(&model).copied().unwrap_or((0, 0));
            let merged_p = tp.max(ap);
            let merged_c = tc.max(ac);
            if merged_p > 0 || merged_c > 0 {
                let entry = combined_tokens.entry(model).or_insert((0, 0));
                entry.0 = entry.0.saturating_add(merged_p);
                entry.1 = entry.1.saturating_add(merged_c);
            }
        }

        let mut has_decision_tokens = false;
        let decision_models: HashSet<String> = turns_decision_tokens
            .keys()
            .chain(api_decision_tokens.keys())
            .cloned()
            .collect();
        for model in decision_models {
            let (tp, tc) = turns_decision_tokens.get(&model).copied().unwrap_or((0, 0));
            let (ap, ac) = api_decision_tokens.get(&model).copied().unwrap_or((0, 0));
            let merged_p = tp.max(ap);
            let merged_c = tc.max(ac);
            if merged_p > 0 || merged_c > 0 {
                has_decision_tokens = true;
                let entry = combined_tokens.entry(model).or_insert((0, 0));
                entry.0 = entry.0.saturating_add(merged_p);
                entry.1 = entry.1.saturating_add(merged_c);
            }
        }

        for (model, (ep, ec)) in extra_api_tokens {
            let entry = combined_tokens.entry(model).or_insert((0, 0));
            entry.0 = entry.0.saturating_add(ep);
            entry.1 = entry.1.saturating_add(ec);
        }

        let mut tokens_by_model: Vec<ModelTokenUsage> = combined_tokens
            .into_iter()
            .map(|(model_id, (prompt_tokens, completion_tokens))| ModelTokenUsage {
                model_id,
                prompt_tokens,
                completion_tokens,
            })
            .collect();
        tokens_by_model.sort_by(|a, b| {
            (b.prompt_tokens + b.completion_tokens)
                .cmp(&(a.prompt_tokens + a.completion_tokens))
                .then_with(|| a.model_id.cmp(&b.model_id))
        });
        snap.tokens_by_model = tokens_by_model;

        snap.decision_calls = api_decision_calls.max(turns_with_decision);
        snap.web_search_calls = api_web_search_calls.max(tool_web_search_calls);
        snap.screen_inspect_calls = api_screen_inspect_calls.max(tool_screen_inspect_calls);
        snap.crash_triage_calls = api_crash_triage_calls;
        snap.has_decision_tokens = has_decision_tokens;
        snap.has_screen_inspect_tokens = has_screen_inspect_tokens;
        if snap.decision_ms.is_empty() && !api_decision_latencies.is_empty() {
            snap.decision_ms = api_decision_latencies;
        }

        // Top tools sorted descending by count, then alphabetically.
        let mut tool_counts: Vec<(String, u64)> = tool_map.into_iter().collect();
        tool_counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        snap.tool_counts = tool_counts;

        // Reflex promotion candidates (>= 3 occurrences).
        let mut reflex_candidates: Vec<ReflexCandidate> = reflex_map
            .into_iter()
            .filter(|(_, acc)| acc.count >= REFLEX_CANDIDATE_MIN_COUNT)
            .map(|(phrase, acc)| {
                let avg_latency_ms = if acc.latency_samples > 0 {
                    acc.latency_sum_ms / acc.latency_samples as i64
                } else {
                    0
                };
                let top_tool = acc
                    .tools
                    .into_iter()
                    .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                    .map(|(name, _)| name);
                ReflexCandidate {
                    phrase,
                    count: acc.count,
                    avg_latency_ms,
                    top_tool,
                }
            })
            .collect();
        reflex_candidates.sort_by(|a, b| {
            b.count
                .cmp(&a.count)
                .then_with(|| b.avg_latency_ms.cmp(&a.avg_latency_ms))
                .then_with(|| a.phrase.cmp(&b.phrase))
        });
        reflex_candidates.truncate(10);
        snap.reflex_candidates = reflex_candidates;

        // 3. Aggregate `jobs` table gracefully (when `JobManager` has initialized it in this DB).
        let jobs_table_exists: bool = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'jobs')",
                [],
                |r| r.get::<_, i32>(0),
            )
            .unwrap_or(0)
            != 0;
        if jobs_table_exists {
            let mut harness_map: HashMap<String, HarnessUsageRow> = HashMap::new();
            let sql = if coarse_sql_cutoff.is_some() {
                "SELECT harness, status, duration_ms, created_at_utc FROM jobs WHERE created_at_utc >= ?1"
            } else {
                "SELECT harness, status, duration_ms, created_at_utc FROM jobs"
            };
            let mut stmt = conn.prepare(sql)?;
            let mut rows = if let Some(ref coarse) = coarse_sql_cutoff {
                stmt.query(params![coarse])?
            } else {
                stmt.query([])?
            };
            while let Some(row) = rows.next()? {
                let created_ts: String = row.get(3)?;
                if !ts_is_at_or_after(&created_ts, since_dt, since_clean) {
                    continue;
                }
                let harness_raw: String = row.get(0)?;
                let harness = sanitize_ledger_text(&harness_raw, 32).to_ascii_lowercase();
                let harness_key = if harness.is_empty() {
                    "unknown".to_string()
                } else {
                    harness
                };
                let status: String = row.get(1)?;
                let dur = row.get::<_, Option<i64>>(2)?.unwrap_or(0).max(0);

                let entry = harness_map
                    .entry(harness_key.clone())
                    .or_insert_with(|| HarnessUsageRow {
                        harness: harness_key,
                        ..Default::default()
                    });
                entry.total_jobs += 1;
                entry.total_duration_ms = entry.total_duration_ms.saturating_add(dur);
                match status.trim().to_ascii_lowercase().as_str() {
                    "completed" => entry.completed_jobs += 1,
                    "failed" => entry.failed_jobs += 1,
                    "cancelled" => entry.cancelled_jobs += 1,
                    "queued" | "running" => entry.active_jobs += 1,
                    _ => {}
                }
            }
            let mut jobs_by_harness: Vec<HarnessUsageRow> = harness_map.into_values().collect();
            jobs_by_harness.sort_by(|a, b| {
                b.total_jobs
                    .cmp(&a.total_jobs)
                    .then_with(|| a.harness.cmp(&b.harness))
            });
            snap.jobs_by_harness = jobs_by_harness;
        }

        Ok(snap)
    }
}

fn query_api_usage_rows(
    conn: &Connection,
    since_utc: Option<&str>,
) -> Result<Vec<ApiUsageRecord>, LedgerError> {
    let since_clean = since_utc.map(str::trim).filter(|s| !s.is_empty());
    let since_dt = since_clean
        .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
        .map(|dt| dt.with_timezone(&Utc));
    let coarse_sql_cutoff = since_dt.map(|dt| {
        (dt - chrono::Duration::days(1))
            .format("%Y-%m-%d")
            .to_string()
    });

    let sql = if coarse_sql_cutoff.is_some() {
        r#"
        SELECT id, ts_utc, kind, model_id, prompt_tokens, completion_tokens, latency_ms
        FROM api_usage
        WHERE ts_utc >= ?1
        ORDER BY ts_utc ASC, rowid ASC
        "#
    } else {
        r#"
        SELECT id, ts_utc, kind, model_id, prompt_tokens, completion_tokens, latency_ms
        FROM api_usage
        ORDER BY ts_utc ASC, rowid ASC
        "#
    };
    let mut stmt = conn.prepare(sql)?;
    let mut rows = if let Some(ref coarse) = coarse_sql_cutoff {
        stmt.query(params![coarse])?
    } else {
        stmt.query([])?
    };

    let mut out = Vec::new();
    while let Some(row) = rows.next()? {
        let ts_raw: String = row.get(1)?;
        if !ts_is_at_or_after(&ts_raw, since_dt, since_clean) {
            continue;
        }
        out.push(ApiUsageRecord {
            id: row.get(0)?,
            ts_utc: ts_raw,
            kind: row.get(2)?,
            model_id: row.get(3)?,
            prompt_tokens: row.get(4)?,
            completion_tokens: row.get(5)?,
            latency_ms: row.get(6)?,
        });
    }
    Ok(out)
}

fn fetch_all_memories_ordered(conn: &Connection) -> Result<Vec<MemoryItem>, LedgerError> {
    let mut stmt = conn.prepare(
        r#"
        SELECT id, ts_utc, updated_ts_utc, category, content, pinned
        FROM memories
        ORDER BY pinned DESC, updated_ts_utc DESC, rowid DESC
        "#,
    )?;
    let rows = stmt.query_map([], row_to_memory_item)?;
    let mut out = Vec::new();
    for row in rows {
        out.push(row?);
    }
    Ok(out)
}

fn row_to_memory_item(row: &rusqlite::Row<'_>) -> rusqlite::Result<MemoryItem> {
    let pinned_raw: i32 = row.get::<_, Option<i32>>(5)?.unwrap_or(0);
    Ok(MemoryItem {
        id: row.get(0)?,
        ts_utc: row.get(1)?,
        updated_ts_utc: row.get(2)?,
        category: row.get(3)?,
        content: row.get(4)?,
        pinned: pinned_raw != 0,
    })
}

fn sanitize_ledger_text(input: &str, max_chars: usize) -> String {
    if max_chars == 0 || input.is_empty() {
        return String::new();
    }
    let mut cleaned = String::with_capacity(input.len().min(max_chars * 4));
    let mut prev_space = true;
    for ch in input.chars() {
        let mapped = match ch {
            '\n' | '\r' | '\t' => Some(' '),
            c if c.is_control() => None,
            '\u{061C}'
            | '\u{200E}'
            | '\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}' => None,
            c => Some(c),
        };
        let Some(c) = mapped else {
            continue;
        };
        if c.is_whitespace() {
            if !prev_space {
                cleaned.push(' ');
                prev_space = true;
            }
        } else {
            cleaned.push(c);
            prev_space = false;
        }
    }
    while cleaned.ends_with(' ') {
        cleaned.pop();
    }
    cleaned.chars().take(max_chars).collect()
}

fn normalize_memory_content(content: &str) -> String {
    content
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn ts_is_at_or_after(
    ts_raw: &str,
    since_dt: Option<DateTime<Utc>>,
    since_raw: Option<&str>,
) -> bool {
    match (since_dt, since_raw) {
        (Some(cutoff), Some(cutoff_str)) => match DateTime::parse_from_rfc3339(ts_raw) {
            Ok(dt) => dt.with_timezone(&Utc) >= cutoff,
            Err(_) => ts_raw >= cutoff_str,
        },
        (None, Some(cutoff_str)) => ts_raw >= cutoff_str,
        _ => true,
    }
}

#[derive(Deserialize)]
struct ToolCallNameOnly {
    name: String,
}

fn parse_tool_names(tool_calls_json: &str) -> Vec<String> {
    let trimmed = tool_calls_json.trim();
    if trimmed.is_empty() || trimmed == "[]" {
        return Vec::new();
    }
    serde_json::from_str::<Vec<ToolCallNameOnly>>(trimmed)
        .map(|items| {
            items
                .into_iter()
                .map(|i| sanitize_ledger_text(&i.name, 64))
                .filter(|n| !n.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

fn is_sensitive_reflex_tool(tool_name: &str) -> bool {
    matches!(
        tool_name,
        "read_clipboard"
            | "write_clipboard"
            | "screen_inspect"
            | "web_search"
            | "system_inspect"
            | "get_job_details"
            | "delegate_task"
            | "control_job"
    ) || tool_name.starts_with("browser_")
        || tool_name.starts_with("memory_")
}

fn sanitize_reflex_candidate_phrase(
    transcript_raw: &str,
    reply_text: Option<&str>,
    tool_names: &[String],
    privacy_mode: bool,
) -> Option<String> {
    if privacy_mode {
        if tool_names.iter().any(|t| is_sensitive_reflex_tool(t)) {
            return None;
        }
        if reply_text
            .map(|r| r.to_ascii_lowercase().contains("[redacted"))
            .unwrap_or(false)
        {
            return None;
        }
    }

    let cleaned_raw = sanitize_ledger_text(transcript_raw, 200);
    if cleaned_raw.to_ascii_lowercase().contains("[redacted") {
        return None;
    }

    // Strip common wake prefixes before normalizing.
    let lower_start = cleaned_raw.to_ascii_lowercase();
    let mut body = cleaned_raw.as_str();
    for prefix in [
        "hey orca",
        "okay orca",
        "ok orca",
        "yo orca",
        "orca",
        "hey jarvis",
        "okay jarvis",
        "ok jarvis",
        "jarvis",
    ] {
        if let Some(after) = lower_start.strip_prefix(prefix) {
            let valid_boundary = matches!(
                after.chars().next(),
                None | Some(' ' | '\t' | ',' | ':' | ';' | '.' | '!' | '?' | '-')
            );
            if valid_boundary {
                body = cleaned_raw[prefix.len()..].trim_start_matches(|c: char| {
                    c.is_whitespace() || matches!(c, ',' | ':' | ';' | '.' | '!' | '?' | '-')
                });
                break;
            }
        }
    }

    let (scrubbed, redactions) = scrub_text_for_training(body);
    if privacy_mode && redactions > 0 {
        return None;
    }

    let lowered: String = scrubbed
        .chars()
        .map(|c| match c {
            '’' | '‘' => '\'',
            '—' | '–' => '-',
            other => other.to_ascii_lowercase(),
        })
        .collect();
    let collapsed = lowered.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim_matches(|c: char| {
        matches!(
            c,
            '.' | ',' | '!' | '?' | ';' | ':' | '"' | '\'' | '“' | '”' | '‘' | '’'
        )
    });
    let trimmed = trimmed.strip_prefix("please ").unwrap_or(trimmed);
    let trimmed = trimmed.strip_suffix(" please").unwrap_or(trimmed).trim();

    let char_len = trimmed.chars().count();
    let max_len = if privacy_mode { 60 } else { 80 };
    if char_len < 3 || char_len > max_len {
        return None;
    }
    Some(trimmed.to_string())
}

/// Validates and canonicalizes a dataset export destination path, shared by both `orcad` (IPC)
/// and offline `orca-ctl` fallback.
///
/// Security invariants:
/// - Rejects empty, relative (caller must resolve CWD/`~` first), `..` traversal, and directory paths.
/// - Walks every existing ancestor via `fs::symlink_metadata`, rejecting any symlink component
///   (including parent symlinks and dangling leaf symlinks).
/// - Canonicalizes the deepest existing ancestor and joins remaining clean components so the
///   returned `PathBuf` eliminates parent-symlink TOCTOU before `create_dir_all`/`rename`.
/// - Denies overwriting the active ledger DB (`ledger.db`, `-wal`, `-shm`), active config file/dir,
///   and sensitive user directories/dotfiles under `$HOME`.
pub fn validate_export_path(
    raw_path: &Path,
    active_ledger_path: Option<&Path>,
    active_config_path: Option<&Path>,
) -> Result<PathBuf, LedgerError> {
    let home = std::env::var("HOME")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let xdg_config = std::env::var("XDG_CONFIG_HOME")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let xdg_state = std::env::var("XDG_STATE_HOME")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    validate_export_path_with_env(
        raw_path,
        active_ledger_path,
        active_config_path,
        home.as_deref(),
        xdg_config.as_deref(),
        xdg_state.as_deref(),
    )
}

fn validate_export_path_with_env(
    raw_path: &Path,
    active_ledger_path: Option<&Path>,
    active_config_path: Option<&Path>,
    home_dir: Option<&Path>,
    xdg_config_home: Option<&Path>,
    xdg_state_home: Option<&Path>,
) -> Result<PathBuf, LedgerError> {
    if raw_path.as_os_str().is_empty() || raw_path.to_string_lossy().trim().is_empty() {
        return Err(invalid_path_err("export output path cannot be empty"));
    }
    if !raw_path.is_absolute() {
        return Err(invalid_path_err(
            "export output path must be absolute (resolve relative paths before exporting)",
        ));
    }

    let mut clean_components: Vec<std::path::Component<'_>> = Vec::new();
    let mut cleaned = PathBuf::new();
    for comp in raw_path.components() {
        match comp {
            std::path::Component::ParentDir => {
                return Err(invalid_path_err(
                    "export output path cannot contain '..' traversal segments",
                ));
            }
            std::path::Component::CurDir => {}
            other => {
                cleaned.push(other.as_os_str());
                clean_components.push(other);
            }
        }
    }

    if cleaned.file_name().is_none() || clean_components.len() < 2 {
        return Err(invalid_path_err("export output path must include a file name"));
    }

    // Walk EVERY component from `/` down to the leaf via `symlink_metadata`, rejecting any symlink
    // component (parent or dangling leaf) and finding the deepest existing ancestor.
    let mut prefix = PathBuf::new();
    let mut deepest_existing = PathBuf::new();
    let mut existing_count = 0usize;
    let total_components = clean_components.len();

    for (idx, comp) in clean_components.iter().enumerate() {
        prefix.push(comp.as_os_str());
        let is_leaf = idx + 1 == total_components;
        match fs::symlink_metadata(&prefix) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(invalid_path_err(
                        "refusing to export dataset through a symlink path component",
                    ));
                }
                if is_leaf {
                    if meta.is_dir() {
                        return Err(invalid_path_err("export destination path is a directory"));
                    }
                    if !meta.is_file() {
                        return Err(invalid_path_err(
                            "export destination path must be a regular file",
                        ));
                    }
                } else if !meta.is_dir() {
                    return Err(invalid_path_err(
                        "export destination parent component is not a directory",
                    ));
                }
                deepest_existing = prefix.clone();
                existing_count = idx + 1;
            }
            Err(err) if err.kind() == ErrorKind::NotFound => break,
            Err(err) => return Err(LedgerError::Io(err)),
        }
    }

    let mut resolved = if existing_count > 0 {
        fs::canonicalize(&deepest_existing)?
    } else {
        PathBuf::new()
    };
    for comp in &clean_components[existing_count..] {
        resolved.push(comp.as_os_str());
    }

    // 1. Deny active SQLite ledger DB and its WAL/SHM sidecars.
    if let Some(db_path) = active_ledger_path {
        let db_resolved = resolve_known_path(db_path);
        let db_wal = PathBuf::from(format!("{}-wal", db_resolved.display()));
        let db_shm = PathBuf::from(format!("{}-shm", db_resolved.display()));
        if resolved == db_resolved || resolved == db_wal || resolved == db_shm {
            return Err(invalid_path_err(
                "refusing to export dataset over active ledger database",
            ));
        }
    }

    // 2. Deny active config file and its dedicated parent directory.
    let canon_home = home_dir.map(resolve_known_path);
    let canon_tmp = resolve_known_path(&std::env::temp_dir());
    if let Some(cfg_path) = active_config_path {
        let cfg_resolved = resolve_known_path(cfg_path);
        if path_matches_or_inside(&resolved, &cfg_resolved) {
            return Err(invalid_path_err(
                "refusing to export dataset over active configuration path",
            ));
        }
        if let Some(cfg_parent) = cfg_resolved.parent() {
            let is_broad_root = cfg_parent == Path::new("/")
                || cfg_parent == canon_tmp
                || canon_home.as_deref().is_some_and(|h| cfg_parent == h);
            if !is_broad_root && path_matches_or_inside(&resolved, cfg_parent) {
                return Err(invalid_path_err(
                    "refusing to export dataset inside active configuration directory",
                ));
            }
        }
    }

    // 3. Deny sensitive XDG config / Orca state directories if explicitly set.
    if let Some(xdg_cfg) = xdg_config_home {
        let xdg_cfg_res = resolve_known_path(xdg_cfg);
        if path_matches_or_inside(&resolved, &xdg_cfg_res) {
            return Err(invalid_path_err(
                "refusing to export dataset inside XDG_CONFIG_HOME",
            ));
        }
    }
    if let Some(xdg_st) = xdg_state_home {
        let orca_state = resolve_known_path(&xdg_st.join("orca"));
        if path_matches_or_inside(&resolved, &orca_state) {
            return Err(invalid_path_err(
                "refusing to export dataset inside Orca state directory",
            ));
        }
    }

    // 4. Deny sensitive directories and shell/credential dotfiles under $HOME.
    if let Some(ref home) = canon_home {
        const DENIED_HOME_SUBPATHS: &[&str] = &[
            ".config",
            ".local/bin",
            ".local/state/orca",
            ".ssh",
            ".gnupg",
            ".aws",
            ".kube",
            ".docker",
            "API_KEYS",
            ".bashrc",
            ".bash_profile",
            ".profile",
            ".zshrc",
            ".zprofile",
            ".zshenv",
            ".xprofile",
        ];
        for rel in DENIED_HOME_SUBPATHS {
            let denied = resolve_known_path(&home.join(rel));
            if path_matches_or_inside(&resolved, &denied) {
                return Err(invalid_path_err(&format!(
                    "refusing to export dataset into sensitive user path '~/{rel}'"
                )));
            }
        }
    }

    Ok(resolved)
}

fn invalid_path_err(msg: &str) -> LedgerError {
    LedgerError::Io(std::io::Error::new(ErrorKind::InvalidInput, msg))
}

fn path_matches_or_inside(candidate: &Path, target: &Path) -> bool {
    candidate == target || candidate.starts_with(target)
}

fn resolve_known_path(path: &Path) -> PathBuf {
    let mut tail: Vec<&std::ffi::OsStr> = Vec::new();
    let mut cur = path;
    loop {
        if fs::symlink_metadata(cur).is_ok() {
            let base = fs::canonicalize(cur).unwrap_or_else(|_| cur.to_path_buf());
            let mut out = base;
            for part in tail.into_iter().rev() {
                out.push(part);
            }
            return out;
        }
        match (cur.parent(), cur.file_name()) {
            (Some(parent), Some(name)) if parent != cur => {
                tail.push(name);
                cur = parent;
            }
            _ => return path.to_path_buf(),
        }
    }
}

/// Scrubs PII and credentials from arbitrary text prior to training-dataset export or cloud
/// triage. Returns `(scrubbed_text, redactions_applied)`.
pub fn scrub_text_for_training(input: &str) -> (String, usize) {
    if input.is_empty() {
        return (String::new(), 0);
    }

    static URL_USERINFO_RE: OnceLock<Regex> = OnceLock::new();
    static URL_QUERY_RE: OnceLock<Regex> = OnceLock::new();
    static URL_FRAGMENT_RE: OnceLock<Regex> = OnceLock::new();
    static KEY_RE: OnceLock<Regex> = OnceLock::new();
    static HOME_PATH_RE: OnceLock<Regex> = OnceLock::new();
    static EMAIL_RE: OnceLock<Regex> = OnceLock::new();
    static IPV4_RE: OnceLock<Regex> = OnceLock::new();
    static NUM_RUN_RE: OnceLock<Regex> = OnceLock::new();

    let url_userinfo_re = URL_USERINFO_RE.get_or_init(|| {
        Regex::new(r#"(?P<scheme>https?://)[^\s/@"'<>)]+@"#)
            .expect("valid URL userinfo regex")
    });
    let url_query_re = URL_QUERY_RE.get_or_init(|| {
        Regex::new(r#"(?P<base>https?://[^\s?"'<>#)]+)\?[^\s"'<>#)]+"#)
            .expect("valid URL query regex")
    });
    let url_fragment_re = URL_FRAGMENT_RE.get_or_init(|| {
        Regex::new(r#"(?P<base>https?://[^\s#"'<>)]+)#[^\s"'<>)]+"#)
            .expect("valid URL fragment regex")
    });
    let key_re = KEY_RE.get_or_init(|| {
        Regex::new(
            r"(?i:\bBearer\s+[A-Za-z0-9._~+/-]{12,}=*)|\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}=*|\bAKIA[0-9A-Z]{16}\b|AIza[0-9A-Za-z_-]{20,}|\bsk-[0-9A-Za-z_-]{16,}|\bgh[pousr]_[0-9A-Za-z_]{20,}|\bgithub_pat_[0-9A-Za-z_]{20,}",
        )
        .expect("valid key/token regex")
    });
    let home_path_re = HOME_PATH_RE.get_or_init(|| {
        Regex::new(r"/home/[A-Za-z0-9._-]+(?:(?P<slash>/)|\b)").expect("valid home path regex")
    });
    let email_re = EMAIL_RE.get_or_init(|| {
        Regex::new(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}").expect("valid email regex")
    });
    let ipv4_re = IPV4_RE.get_or_init(|| {
        Regex::new(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b").expect("valid IPv4 regex")
    });
    let num_run_re = NUM_RUN_RE.get_or_init(|| {
        Regex::new(
            r"(?:\+\d{1,3}[ .-]?)?\(\d{2,4}\)[ .-]?\d{3,4}[ .-]?\d{4}|\b(?:\+\d{1,3}[ .-])?\d{3}\.\d{3}\.\d{4}\b|(?:\+\d{1,3}[ -]?)?(?:\d[ -]?){9,}\d",
        )
        .expect("valid digit/phone run regex")
    });

    let mut total = 0usize;

    let step1 = url_userinfo_re.replace_all(input, |caps: &regex::Captures<'_>| {
        total += 1;
        format!("{}[REDACTED_AUTH]@", &caps["scheme"])
    });

    let step2 = url_query_re.replace_all(step1.as_ref(), |caps: &regex::Captures<'_>| {
        total += 1;
        format!("{}?[REDACTED_QUERY]", &caps["base"])
    });

    let step3 = url_fragment_re.replace_all(step2.as_ref(), |caps: &regex::Captures<'_>| {
        total += 1;
        format!("{}#[REDACTED_FRAGMENT]", &caps["base"])
    });

    let step4 = key_re.replace_all(step3.as_ref(), |_caps: &regex::Captures<'_>| {
        total += 1;
        "[REDACTED_KEY]"
    });

    let step5 = home_path_re.replace_all(step4.as_ref(), |caps: &regex::Captures<'_>| {
        total += 1;
        if caps.name("slash").is_some() {
            "/home/<USER>/"
        } else {
            "/home/<USER>"
        }
    });

    let step6 = email_re.replace_all(step5.as_ref(), |_caps: &regex::Captures<'_>| {
        total += 1;
        "[REDACTED_EMAIL]"
    });

    let step7 = ipv4_re.replace_all(step6.as_ref(), |caps: &regex::Captures<'_>| {
        let octets = (
            caps[1].parse::<u8>().ok(),
            caps[2].parse::<u8>().ok(),
            caps[3].parse::<u8>().ok(),
            caps[4].parse::<u8>().ok(),
        );
        match octets {
            (Some(127), Some(_), Some(_), Some(_)) | (Some(0), Some(0), Some(0), Some(0)) => {
                caps[0].to_string()
            }
            (Some(_), Some(_), Some(_), Some(_)) => {
                total += 1;
                "[REDACTED_IP]".to_string()
            }
            _ => caps[0].to_string(),
        }
    });

    let step7_ref = step7.as_ref();
    let step8 = num_run_re.replace_all(step7_ref, |caps: &regex::Captures<'_>| {
        let m = caps.get(0).expect("full match");
        let matched = m.as_str();
        if is_iso_datetime_prefix(matched, &step7_ref[m.end()..]) || is_loopback_ipv4(matched) {
            return matched.to_string();
        }
        total += 1;
        "[REDACTED_NUM]".to_string()
    });

    (step8.into_owned(), total)
}

/// Preserves `YYYY-MM-DD HH` prefixes of `YYYY-MM-DD HH:MM:SS` timestamps from 10-digit redaction.
fn is_iso_datetime_prefix(matched: &str, trailing: &str) -> bool {
    if !trailing.starts_with(':') {
        return false;
    }
    let b = matched.as_bytes();
    b.len() == 13
        && b[4] == b'-'
        && b[7] == b'-'
        && b[10] == b' '
        && b[..4].iter().all(u8::is_ascii_digit)
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[8..10].iter().all(u8::is_ascii_digit)
        && b[11..13].iter().all(u8::is_ascii_digit)
}

fn is_loopback_ipv4(s: &str) -> bool {
    let mut parts = s.split('.');
    let Some(o1) = parts.next().and_then(|p| p.parse::<u8>().ok()) else {
        return false;
    };
    let Some(_o2) = parts.next().and_then(|p| p.parse::<u8>().ok()) else {
        return false;
    };
    let Some(_o3) = parts.next().and_then(|p| p.parse::<u8>().ok()) else {
        return false;
    };
    let Some(_o4) = parts.next().and_then(|p| p.parse::<u8>().ok()) else {
        return false;
    };
    parts.next().is_none() && o1 == 127
}

#[derive(Debug, Serialize)]
struct TrainingDatasetRecord {
    schema_version: u32,
    turn_ref: String,
    session_ref: String,
    thread_ref: Option<String>,
    ts_day_utc: String,
    features: TrainingFeatures,
    teacher_decision: Option<Value>,
    outcome: TrainingOutcome,
    quality: TrainingQuality,
}

#[derive(Debug, Serialize)]
struct TrainingFeatures {
    trigger_mode: TriggerMode,
    wake_score: Option<f64>,
    transcript: String,
    audio_duration_ms: Option<i64>,
    active_window_class: Option<String>,
    active_workspace: Option<String>,
    open_apps: Vec<String>,
}

#[derive(Debug, Serialize)]
struct TrainingOutcome {
    route: RouteKind,
    matched_rule: Option<String>,
    discourse_mode: Option<String>,
    model_id: Option<String>,
    tool_calls: Vec<TrainingToolCall>,
    reply_text: Option<String>,
    has_error: bool,
}

#[derive(Debug, Serialize)]
struct TrainingToolCall {
    name: String,
    args: Value,
    risk: RiskClass,
    ok: bool,
    exec_ms: i64,
}

#[derive(Debug, Serialize)]
struct TrainingQuality {
    barge_in_interrupted: bool,
    user_feedback: Option<String>,
    correction_note: Option<String>,
    latency_total_ms: Option<i64>,
}

fn turn_has_error(turn: &TurnRecord) -> bool {
    turn.route == RouteKind::Error
        || turn
            .error_text
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
}

fn pseudonymize_ref(map: &mut HashMap<String, String>, raw: &str, prefix: &str) -> String {
    if let Some(existing) = map.get(raw) {
        return existing.clone();
    }
    let next_idx = map.len() + 1;
    let alias = format!("{prefix}_{next_idx:04}");
    map.insert(raw.to_string(), alias.clone());
    alias
}

fn truncate_ts_to_utc_day(ts_utc: &str) -> String {
    if let Ok(dt) = DateTime::parse_from_rfc3339(ts_utc) {
        return dt.with_timezone(&Utc).format("%Y-%m-%d").to_string();
    }
    let trimmed = ts_utc.trim();
    if trimmed.len() >= 10 && trimmed.is_char_boundary(10) {
        let prefix = &trimmed[..10];
        let bytes = prefix.as_bytes();
        if bytes[4] == b'-'
            && bytes[7] == b'-'
            && bytes[..4].iter().all(u8::is_ascii_digit)
            && bytes[5..7].iter().all(u8::is_ascii_digit)
            && bytes[8..10].iter().all(u8::is_ascii_digit)
        {
            return prefix.to_string();
        }
    }
    "unknown".to_string()
}

fn scrub_json_value(value: &Value) -> (Value, usize) {
    match value {
        Value::String(s) => {
            let (clean, n) = scrub_text_for_training(s);
            (Value::String(clean), n)
        }
        Value::Array(items) => {
            let mut total = 0usize;
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let (clean, n) = scrub_json_value(item);
                total += n;
                out.push(clean);
            }
            (Value::Array(out), total)
        }
        Value::Object(map) => {
            let mut total = 0usize;
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                let (clean_k, nk) = scrub_text_for_training(k);
                let (clean_v, nv) = scrub_json_value(v);
                total += nk + nv;
                out.insert(clean_k, clean_v);
            }
            (Value::Object(out), total)
        }
        other => (other.clone(), 0),
    }
}

fn parse_teacher_decision(decision_json: Option<&str>, decision_ms: Option<i64>) -> Option<Value> {
    let raw = decision_json?.trim();
    if raw.is_empty() {
        return None;
    }
    match serde_json::from_str::<Value>(raw) {
        Ok(Value::Object(mut obj)) => {
            if !obj.contains_key("ms") || obj.get("ms").is_none_or(Value::is_null) {
                if let Some(ms) = decision_ms {
                    obj.insert("ms".to_string(), json!(ms));
                }
            }
            Some(Value::Object(obj))
        }
        _ => decision_ms.map(|ms| json!({ "ms": ms })),
    }
}

fn build_training_record(
    turn: &TurnRecord,
    turn_ref: String,
    session_ref: String,
    thread_ref: Option<String>,
    has_error: bool,
) -> (TrainingDatasetRecord, usize) {
    let mut redactions = 0usize;

    let (transcript, n) = scrub_text_for_training(&turn.transcript_raw);
    redactions += n;

    let active_window_class = turn.active_window_class.as_deref().map(|cls| {
        let (clean, n) = scrub_text_for_training(cls);
        redactions += n;
        clean
    });

    let mut open_apps = Vec::with_capacity(turn.open_apps.len());
    for app in &turn.open_apps {
        let (clean, n) = scrub_text_for_training(app);
        redactions += n;
        open_apps.push(clean);
    }

    let mut tool_calls = Vec::with_capacity(turn.tool_calls.len());
    for tc in &turn.tool_calls {
        let (clean_args, n) = scrub_json_value(&tc.args);
        redactions += n;
        tool_calls.push(TrainingToolCall {
            name: tc.name.clone(),
            args: clean_args,
            risk: tc.risk,
            ok: tc.ok,
            exec_ms: tc.exec_ms,
        });
    }

    let reply_text = turn.reply_text.as_deref().map(|reply| {
        let (clean, n) = scrub_text_for_training(reply);
        redactions += n;
        clean
    });

    let correction_note = turn.correction_note.as_deref().map(|note| {
        let (clean, n) = scrub_text_for_training(note);
        redactions += n;
        clean
    });

    let teacher_decision =
        parse_teacher_decision(turn.decision_json.as_deref(), turn.decision_ms).map(|val| {
            let (clean, n) = scrub_json_value(&val);
            redactions += n;
            clean
        });

    let record = TrainingDatasetRecord {
        schema_version: TRAINING_SCHEMA_VERSION,
        turn_ref,
        session_ref,
        thread_ref,
        ts_day_utc: truncate_ts_to_utc_day(&turn.ts_utc),
        features: TrainingFeatures {
            trigger_mode: turn.trigger_mode,
            wake_score: turn.wake_score,
            transcript,
            audio_duration_ms: turn.audio_duration_ms,
            active_window_class,
            active_workspace: turn.active_workspace.map(|ws| ws.to_string()),
            open_apps,
        },
        teacher_decision,
        outcome: TrainingOutcome {
            route: turn.route.clone(),
            matched_rule: turn.matched_rule.clone(),
            discourse_mode: turn.discourse_mode.clone(),
            model_id: turn.model_id.clone(),
            tool_calls,
            reply_text,
            has_error,
        },
        quality: TrainingQuality {
            barge_in_interrupted: turn.barge_in_interrupted,
            user_feedback: turn.user_feedback.clone(),
            correction_note,
            latency_total_ms: turn.latency_total_ms,
        },
    };

    (record, redactions)
}

fn create_private_export_temp_file(out_path: &Path) -> Result<(PathBuf, File), LedgerError> {
    if let Ok(meta) = fs::symlink_metadata(out_path) {
        if meta.file_type().is_symlink() {
            return Err(LedgerError::Io(std::io::Error::new(
                ErrorKind::InvalidInput,
                "refusing to export dataset through a symlink destination",
            )));
        }
        if meta.is_dir() {
            return Err(LedgerError::Io(std::io::Error::new(
                ErrorKind::InvalidInput,
                "export destination path is a directory",
            )));
        }
    }

    let parent = out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if parent != Path::new(".") {
        fs::create_dir_all(parent)?;
    }

    let base_name = out_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("dataset.jsonl");
    let tmp_name = format!(".{base_name}.orca-export-{}.tmp", Uuid::new_v4());
    let tmp_path = parent.join(tmp_name);

    let mut open_opts = fs::OpenOptions::new();
    open_opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        open_opts.mode(0o600);
    }
    let file = open_opts.open(&tmp_path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(err) = file.set_permissions(fs::Permissions::from_mode(0o600)) {
            drop(file);
            let _ = fs::remove_file(&tmp_path);
            return Err(LedgerError::Io(err));
        }
    }

    Ok((tmp_path, file))
}

fn configure_and_migrate(conn: &Connection, enable_wal: bool) -> Result<(), LedgerError> {
    if enable_wal {
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
    }
    conn.pragma_update(None, "busy_timeout", 5000)?;
    conn.execute_batch(SCHEMA_SQL)?;
    ensure_discourse_columns(conn)?;
    conn.execute_batch("CREATE INDEX IF NOT EXISTS idx_turns_thread_id ON turns(thread_id);")?;
    Ok(())
}

/// Idempotently migrates existing `turns` tables by adding nullable `thread_id` and
/// `discourse_mode` columns without disturbing any historical rows.
fn ensure_discourse_columns(conn: &Connection) -> Result<(), LedgerError> {
    let mut stmt = conn.prepare("PRAGMA table_info(turns)")?;
    let existing: HashSet<String> = stmt
        .query_map([], |r| r.get::<_, String>(1))?
        .collect::<Result<_, _>>()?;
    drop(stmt);

    for &(col_name, alter_sql) in MIGRATION_COLUMNS {
        if !existing.contains(col_name) {
            conn.execute_batch(alter_sql)?;
        }
    }
    Ok(())
}

#[cfg(unix)]
fn set_db_permissions_0600(db_path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;

    let mode = fs::Permissions::from_mode(0o600);
    if db_path.exists() {
        fs::set_permissions(db_path, mode.clone())?;
    }
    let mut wal_os = db_path.as_os_str().to_os_string();
    wal_os.push("-wal");
    let wal_path = PathBuf::from(wal_os);
    if wal_path.exists() {
        let _ = fs::set_permissions(&wal_path, mode.clone());
    }
    let mut shm_os = db_path.as_os_str().to_os_string();
    shm_os.push("-shm");
    let shm_path = PathBuf::from(shm_os);
    if shm_path.exists() {
        let _ = fs::set_permissions(&shm_path, mode);
    }
    Ok(())
}

fn row_to_turn_record(row: &rusqlite::Row<'_>) -> rusqlite::Result<TurnRecord> {
    let trigger_raw: String = row.get(3)?;
    let trigger_mode = TriggerMode::from_str(&trigger_raw).unwrap_or(TriggerMode::CliText);

    let open_apps_raw: Option<String> = row.get(10)?;
    let open_apps: Vec<String> = open_apps_raw
        .as_deref()
        .and_then(|s| serde_json::from_str(s).ok())
        .unwrap_or_default();

    let route_raw: String = row.get(11)?;
    let route = RouteKind::from_str(&route_raw).unwrap_or(RouteKind::Error);

    let tool_calls_raw: String = row.get(17)?;
    let tool_calls: Vec<ToolResult> = serde_json::from_str(&tool_calls_raw).unwrap_or_default();

    let barge_in: i32 = row.get::<_, Option<i32>>(25)?.unwrap_or(0);

    Ok(TurnRecord {
        id: row.get(0)?,
        ts_utc: row.get(1)?,
        session_id: row.get(2)?,
        trigger_mode,
        wake_score: row.get(4)?,
        transcript_raw: row.get(5)?,
        audio_duration_ms: row.get(6)?,
        active_window_class: row.get(7)?,
        active_window_title: row.get(8)?,
        active_workspace: row.get(9)?,
        open_apps,
        route,
        matched_rule: row.get(12)?,
        model_id: row.get(13)?,
        thinking_level: row.get(14)?,
        prompt_tokens: row.get(15)?,
        completion_tokens: row.get(16)?,
        tool_calls,
        reply_text: row.get(18)?,
        error_text: row.get(19)?,
        latency_asr_ms: row.get(20)?,
        latency_route_ms: row.get(21)?,
        latency_exec_ms: row.get(22)?,
        latency_ttfa_ms: row.get(23)?,
        latency_total_ms: row.get(24)?,
        barge_in_interrupted: barge_in != 0,
        user_feedback: row.get(26)?,
        correction_note: row.get(27)?,
        thread_id: row.get(28)?,
        discourse_mode: row.get(29)?,
        decision_json: row.get(30)?,
        decision_ms: row.get(31)?,
    })
}

/// Nearest-rank percentile on a slice of latency samples.
pub fn percentile(values: &mut [i64], pct: usize) -> Option<i64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable();
    let n = values.len();
    let rank = (pct * n).div_ceil(100);
    let idx = rank.saturating_sub(1).min(n - 1);
    Some(values[idx])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::RiskClass;
    use serde_json::json;

    fn sample_turn(
        id: &str,
        ts_utc: &str,
        route: RouteKind,
        total_ms: i64,
        prompt_tokens: Option<i64>,
    ) -> TurnRecord {
        TurnRecord {
            id: id.to_string(),
            ts_utc: ts_utc.to_string(),
            session_id: "sess-1".to_string(),
            trigger_mode: TriggerMode::WakeWord,
            wake_score: Some(0.91),
            transcript_raw: "switch to workspace 2".to_string(),
            audio_duration_ms: Some(1200),
            active_window_class: Some("Alacritty".to_string()),
            active_window_title: Some("nvim".to_string()),
            active_workspace: Some(1),
            open_apps: vec!["Alacritty".to_string(), "chromium".to_string()],
            route: route.clone(),
            matched_rule: Some("workspace_switch".to_string()),
            model_id: if route == RouteKind::GeminiFlash {
                Some("gemini-3.8-flash".to_string())
            } else {
                None
            },
            thinking_level: Some("MINIMAL".to_string()),
            prompt_tokens,
            completion_tokens: prompt_tokens.map(|p| p / 4),
            tool_calls: vec![ToolResult {
                name: "workspace_switch".to_string(),
                args: json!({"workspace": 2}),
                risk: RiskClass::Safe,
                ok: true,
                exec_ms: 8,
                summary: "Switched to workspace 2.".to_string(),
                data: None,
            }],
            reply_text: Some("Switched to workspace 2.".to_string()),
            error_text: None,
            latency_asr_ms: Some(300),
            latency_route_ms: Some(2),
            latency_exec_ms: Some(8),
            latency_ttfa_ms: Some(110),
            latency_total_ms: Some(total_ms),
            barge_in_interrupted: false,
            user_feedback: None,
            correction_note: None,
            thread_id: None,
            discourse_mode: None,
            decision_json: None,
            decision_ms: None,
        }
    }

    #[test]
    fn schema_matches_all_28_spec_columns_and_enables_wal() {
        let dir = std::env::temp_dir().join(format!("orca-ledger-{}", uuid::Uuid::new_v4()));
        let db_path = dir.join("ledger.db");
        let ledger = Ledger::open(&db_path).unwrap();

        let conn = ledger.conn.lock().unwrap();
        let journal: String = conn
            .pragma_query_value(None, "journal_mode", |r| r.get(0))
            .unwrap();
        assert_eq!(journal.to_lowercase(), "wal");

        let mut stmt = conn.prepare("PRAGMA table_info(turns)").unwrap();
        let cols: Vec<String> = stmt
            .query_map([], |r| r.get::<_, String>(1))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();

        let expected = vec![
            "id",
            "ts_utc",
            "session_id",
            "trigger_mode",
            "wake_score",
            "transcript_raw",
            "audio_duration_ms",
            "active_window_class",
            "active_window_title",
            "active_workspace",
            "open_apps_json",
            "route",
            "matched_rule",
            "model_id",
            "thinking_level",
            "prompt_tokens",
            "completion_tokens",
            "tool_calls_json",
            "reply_text",
            "error_text",
            "latency_asr_ms",
            "latency_route_ms",
            "latency_exec_ms",
            "latency_ttfa_ms",
            "latency_total_ms",
            "barge_in_interrupted",
            "user_feedback",
            "correction_note",
            "thread_id",
            "discourse_mode",
            "decision_json",
            "decision_ms",
        ];
        assert_eq!(cols, expected);
        drop(stmt);
        drop(conn);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn migrates_legacy_28_column_turns_table_safely_with_discourse_columns() {
        let dir = std::env::temp_dir().join(format!("orca-ledger-mig-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("ledger.db");

        // Create a pre-discourse 28-column `turns` table with a legacy row.
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                r#"
                CREATE TABLE turns (
                  id TEXT PRIMARY KEY,
                  ts_utc TEXT NOT NULL,
                  session_id TEXT NOT NULL,
                  trigger_mode TEXT NOT NULL,
                  wake_score REAL,
                  transcript_raw TEXT NOT NULL,
                  audio_duration_ms INTEGER,
                  active_window_class TEXT,
                  active_window_title TEXT,
                  active_workspace INTEGER,
                  open_apps_json TEXT,
                  route TEXT NOT NULL,
                  matched_rule TEXT,
                  model_id TEXT,
                  thinking_level TEXT,
                  prompt_tokens INTEGER,
                  completion_tokens INTEGER,
                  tool_calls_json TEXT NOT NULL,
                  reply_text TEXT,
                  error_text TEXT,
                  latency_asr_ms INTEGER,
                  latency_route_ms INTEGER,
                  latency_exec_ms INTEGER,
                  latency_ttfa_ms INTEGER,
                  latency_total_ms INTEGER,
                  barge_in_interrupted INTEGER DEFAULT 0,
                  user_feedback TEXT,
                  correction_note TEXT
                );
                INSERT INTO turns (
                  id, ts_utc, session_id, trigger_mode, transcript_raw,
                  route, tool_calls_json, reply_text
                ) VALUES (
                  'legacy-0001', '2026-11-28T09:00:00Z', 'sess-old', 'cli_text',
                  'what time is it', 't0_fixed', '[]', 'It is 9:00 AM.'
                );
                "#,
            )
            .unwrap();
        }

        // Opening via Ledger runs idempotent ALTER TABLE migration without losing legacy data.
        let ledger = Ledger::open(&db_path).unwrap();
        let mut new_turn = sample_turn(
            "new-0002",
            "2026-11-28T10:00:00Z",
            RouteKind::GeminiFlash,
            800,
            Some(250),
        );
        new_turn.thread_id = Some("thread-xyz".to_string());
        new_turn.discourse_mode = Some("continue_thread".to_string());
        new_turn.decision_json = Some(r#"{"model":"gemini-decision-1","ms":215,"fired_reflex":false}"#.to_string());
        new_turn.decision_ms = Some(215);
        ledger.insert_turn(&new_turn).unwrap();

        let mut reflex_turn = sample_turn(
            "reflex-0003",
            "2026-11-28T10:01:00Z",
            RouteKind::T05Decision("volume_down".to_string()),
            250,
            None,
        );
        reflex_turn.discourse_mode = Some("ephemeral_t0".to_string());
        reflex_turn.decision_json = Some(r#"{"model":"gemini-decision-1","ms":220,"fired_reflex":true}"#.to_string());
        reflex_turn.decision_ms = Some(220);
        ledger.insert_turn(&reflex_turn).unwrap();

        let all = ledger.all_turns().unwrap();
        assert_eq!(all.len(), 3);
        assert_eq!(all[0].id, "legacy-0001");
        assert_eq!(all[0].thread_id, None);
        assert_eq!(all[0].discourse_mode, None);
        assert_eq!(all[0].decision_json, None);
        assert_eq!(all[0].decision_ms, None);
        assert_eq!(all[1].id, "new-0002");
        assert_eq!(all[1].thread_id.as_deref(), Some("thread-xyz"));
        assert_eq!(all[1].discourse_mode.as_deref(), Some("continue_thread"));
        assert_eq!(all[1].decision_ms, Some(215));
        assert!(all[1].decision_json.as_deref().unwrap().contains("gemini-decision-1"));
        assert_eq!(all[2].route, RouteKind::T05Decision("volume_down".to_string()));
        assert_eq!(all[2].decision_ms, Some(220));

        // Re-opening again is 100% idempotent.
        drop(ledger);
        let reopened = Ledger::open(&db_path).unwrap();
        assert_eq!(reopened.all_turns().unwrap().len(), 3);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn insert_tail_feedback_stats_and_jsonl_export() {
        let ledger = Ledger::open_in_memory().unwrap();
        let t1 = sample_turn(
            "11111111-aaaa-4bbb-8ccc-000000000001",
            "2026-11-28T10:00:00Z",
            RouteKind::T0Fixed,
            400,
            None,
        );
        let t2 = sample_turn(
            "22222222-aaaa-4bbb-8ccc-000000000002",
            "2026-11-28T10:01:00Z",
            RouteKind::GeminiFlash,
            1500,
            Some(400),
        );
        let t3 = sample_turn(
            "33333333-aaaa-4bbb-8ccc-000000000003",
            "2026-11-28T10:02:00Z",
            RouteKind::T0Fixed,
            500,
            None,
        );
        ledger.insert_turn(&t1).unwrap();
        ledger.insert_turn(&t2).unwrap();
        ledger.insert_turn(&t3).unwrap();

        let last2 = ledger.tail(2).unwrap();
        assert_eq!(last2.len(), 2);
        assert_eq!(last2[0].id, t2.id);
        assert_eq!(last2[1].id, t3.id);
        assert_eq!(last2[0].wake_score, Some(0.91));
        assert_eq!(last2[0].open_apps, vec!["Alacritty", "chromium"]);

        // Prefix match for mark-bad
        assert!(ledger
            .mark_feedback("22222222", "bad", Some("wrong tool"))
            .unwrap());
        let updated = ledger.tail(2).unwrap();
        assert_eq!(updated[0].user_feedback.as_deref(), Some("bad"));
        assert_eq!(updated[0].correction_note.as_deref(), Some("wrong tool"));

        let stats = ledger.stats().unwrap();
        assert_eq!(stats.total_turns, 3);
        assert_eq!(stats.t0_turns, 2);
        assert_eq!(stats.gemini_turns, 1);
        assert!((stats.t0_hit_rate - (2.0 / 3.0)).abs() < 1e-6);
        assert_eq!(stats.total_prompt_tokens, 400);
        assert_eq!(stats.total_completion_tokens, 100);
        assert_eq!(stats.p50_total_ms, Some(500));
        assert_eq!(stats.p95_total_ms, Some(1500));

        let out_path =
            std::env::temp_dir().join(format!("orca-export-{}.jsonl", uuid::Uuid::new_v4()));
        let count = ledger.export_jsonl(&out_path).unwrap();
        assert_eq!(count, 3);
        let lines: Vec<String> = fs::read_to_string(&out_path)
            .unwrap()
            .lines()
            .map(String::from)
            .collect();
        assert_eq!(lines.len(), 3);
        let parsed: TurnRecord = serde_json::from_str(&lines[1]).unwrap();
        assert_eq!(parsed.id, t2.id);
        assert_eq!(parsed.user_feedback.as_deref(), Some("bad"));
        let _ = fs::remove_file(&out_path);
    }

    #[test]
    fn retention_pruning_and_manual_purge_work_accurately() {
        let now = DateTime::parse_from_rfc3339("2026-11-28T12:00:00Z")
            .unwrap()
            .with_timezone(&Utc);

        let ledger = Ledger::open_in_memory().unwrap();
        let old_45d = sample_turn(
            "aaaaaaaa-0000-4000-8000-000000000001",
            "2026-10-14T11:59:59Z", // 45 days old
            RouteKind::T0Fixed,
            200,
            None,
        );
        let old_10d = sample_turn(
            "bbbbbbbb-0000-4000-8000-000000000002",
            "2026-11-18T11:59:59Z", // 10 days old
            RouteKind::GeminiFlash,
            900,
            Some(100),
        );
        let recent_1d = sample_turn(
            "cccccccc-0000-4000-8000-000000000003",
            "2026-11-27T12:00:00Z", // 1 day old
            RouteKind::T0Fixed,
            150,
            None,
        );
        ledger.insert_turn(&old_45d).unwrap();
        ledger.insert_turn(&old_10d).unwrap();
        ledger.insert_turn(&recent_1d).unwrap();

        // retention_days = 0 means keep forever.
        assert_eq!(ledger.prune_retention_at(0, now).unwrap(), 0);
        assert_eq!(ledger.all_turns().unwrap().len(), 3);

        // retention_days = 30 prunes only the 45-day-old turn.
        assert_eq!(ledger.prune_retention_at(30, now).unwrap(), 1);
        let remaining: Vec<String> = ledger
            .all_turns()
            .unwrap()
            .into_iter()
            .map(|t| t.id)
            .collect();
        assert_eq!(remaining, vec![old_10d.id.clone(), recent_1d.id.clone()]);

        // Manual purge --older-than 7 deletes the 10-day-old turn and keeps 1-day-old.
        assert_eq!(ledger.purge_at(Some(7), now).unwrap(), 1);
        let remaining: Vec<String> = ledger
            .all_turns()
            .unwrap()
            .into_iter()
            .map(|t| t.id)
            .collect();
        assert_eq!(remaining, vec![recent_1d.id.clone()]);

        // Manual purge --all deletes all remaining turns.
        assert_eq!(ledger.purge_at(None, now).unwrap(), 1);
        assert!(ledger.all_turns().unwrap().is_empty());
    }

    #[test]
    fn open_with_retention_prunes_on_startup_and_enforces_private_permissions() {
        let root = std::env::temp_dir().join(format!("orca-ledger-ret-{}", uuid::Uuid::new_v4()));
        let state_dir = root.join("orca");
        let db_path = state_dir.join("ledger.db");

        // Create DB and insert one expired turn (2020) and one current turn.
        {
            let ledger = Ledger::open(&db_path).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let dir_mode = fs::metadata(&state_dir).unwrap().permissions().mode() & 0o777;
                let db_mode = fs::metadata(&db_path).unwrap().permissions().mode() & 0o777;
                assert_eq!(dir_mode, 0o700, "state dir must be 0700");
                assert_eq!(db_mode, 0o600, "newly created ledger DB must be 0600");
            }

            let ancient = sample_turn(
                "dddddddd-0000-4000-8000-000000000001",
                "2020-01-01T00:00:00Z",
                RouteKind::T0Fixed,
                100,
                None,
            );
            let fresh = sample_turn(
                "eeeeeeee-0000-4000-8000-000000000002",
                &Utc::now().to_rfc3339(),
                RouteKind::T0Fixed,
                120,
                None,
            );
            ledger.insert_turn(&ancient).unwrap();
            ledger.insert_turn(&fresh).unwrap();
            assert_eq!(ledger.all_turns().unwrap().len(), 2);
        }

        // Re-opening with retention_days = 30 automatically prunes the 2020 turn on startup.
        let reopened = Ledger::open_with_retention(&db_path, 30).unwrap();
        let turns = reopened.all_turns().unwrap();
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].id, "eeeeeeee-0000-4000-8000-000000000002");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn scrub_text_for_training_redacts_all_pii_classes_and_preserves_loopback() {
        let input = concat!(
            "keys: AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz ",
            "sk-proj1234567890abcdef ",
            "ghp_abcdefghijklmnopqrstuvwxyz0123 ",
            "gho_abcdefghijklmnopqrstuvwxyz0123 ",
            "ghu_abcdefghijklmnopqrstuvwxyz0123 ",
            "github_pat_11ABCDEFGH0123456789abcdef ",
            "bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9== | ",
            "path=/home/alice.dev/Work/secret.txt | ",
            "mail=alice+work@example.org | ",
            "ips=192.168.1.42 10.0.0.5 127.0.0.1 0.0.0.0 | ",
            "url=https://api.example.com/v1/search?token=supersecret&user=alice | ",
            "card=4532-1234-5678-9010 alt=4532 1234 5678 9010 acct=123456789012 | ",
            "ts=2026-11-29 05:25:35 iso=2026-11-29T05:25:35Z"
        );

        let (clean, count) = scrub_text_for_training(input);
        assert!(count >= 15, "expected all PII items redacted, got {count}");

        // Secrets & PII must be gone.
        for leaked in [
            "AIzaSyAbCdEf",
            "sk-proj1234",
            "ghp_abcdef",
            "gho_abcdef",
            "ghu_abcdef",
            "github_pat_11",
            "eyJhbGci",
            "/home/alice.dev/",
            "alice+work@example.org",
            "192.168.1.42",
            "10.0.0.5",
            "token=supersecret",
            "4532-1234-5678-9010",
            "4532 1234 5678 9010",
            "123456789012",
        ] {
            assert!(
                !clean.contains(leaked),
                "leaked token '{leaked}' remained in scrubbed text: {clean}"
            );
        }

        // Exact redaction placeholders & preserved safe tokens.
        assert!(clean.contains("[REDACTED_KEY]"));
        assert!(clean.contains("/home/<USER>/Work/secret.txt"));
        assert!(clean.contains("[REDACTED_EMAIL]"));
        assert!(clean.contains("[REDACTED_IP]"));
        assert!(clean.contains("127.0.0.1"));
        assert!(clean.contains("0.0.0.0"));
        assert!(clean.contains("https://api.example.com/v1/search?[REDACTED_QUERY]"));
        assert!(clean.contains("[REDACTED_NUM]"));
        assert!(clean.contains("2026-11-29 05:25:35"));
        assert!(clean.contains("2026-11-29T05:25:35Z"));
    }

    #[test]
    fn export_dataset_training_schema_v1_scrubs_pseudonymizes_filters_and_enforces_0600() {
        let now = DateTime::parse_from_rfc3339("2026-11-29T12:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let ledger = Ledger::open_in_memory().unwrap();

        // Turn 1: old (20 days ago), no decision, no error.
        let mut t_old = sample_turn(
            "aaaa0001-1111-4111-8111-000000000001",
            "2026-11-09T08:00:00Z",
            RouteKind::T0Fixed,
            180,
            None,
        );
        t_old.session_id = "sess-real-uuid-old".to_string();
        ledger.insert_turn(&t_old).unwrap();

        // Turn 2: recent, thread A, session 1, rich PII across transcript, window_title, tool_calls, reply, correction_note, decision_json without "ms".
        let mut t1 = sample_turn(
            "bbbb0002-2222-4222-8222-000000000002",
            "2026-11-29T01:15:30Z",
            RouteKind::GeminiFlash,
            480,
            Some(320),
        );
        t1.session_id = "sess-real-uuid-1".to_string();
        t1.thread_id = Some("thread-real-uuid-alpha".to_string());
        t1.discourse_mode = Some("new_topic".to_string());
        t1.trigger_mode = TriggerMode::Ptt;
        t1.wake_score = None;
        t1.audio_duration_ms = Some(1420);
        t1.active_window_class = Some("brave-origin".to_string());
        t1.active_window_title = Some("PRIVATE BANKING STATEMENT - SECRET TITLE".to_string());
        t1.active_workspace = Some(2);
        t1.open_apps = vec!["brave-origin".to_string(), "ghostty".to_string()];
        t1.transcript_raw =
            "email bob@example.com about /home/orca/notes.md with AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz"
                .to_string();
        t1.matched_rule = None;
        t1.tool_calls = vec![ToolResult {
            name: "open_url".to_string(),
            args: json!({
                "url": "https://docs.example.com/view?secret=xyz",
                "nested": {
                    "host": "192.168.10.99",
                    "local": "127.0.0.1",
                    "items": ["card 4532-1234-5678-9010", "/home/orca/file.rs"]
                }
            }),
            risk: RiskClass::Safe,
            ok: true,
            exec_ms: 18,
            summary: "Opened private URL for bob@example.com".to_string(),
            data: Some(json!({ "clipboard_secret": "DO_NOT_EXPORT_TOOL_DATA" })),
        }];
        t1.reply_text = Some("Sent details to bob@example.com from 10.20.30.40.".to_string());
        t1.user_feedback = Some("corrected".to_string());
        t1.correction_note = Some("Don't use Bearer secretTokenValue123456".to_string());
        t1.decision_json = Some(
            r#"{"model":"gemini-decision-1","is_direct_os":0.05,"fired_reflex":false}"#.to_string(),
        );
        t1.decision_ms = Some(195);
        ledger.insert_turn(&t1).unwrap();

        // Turn 3: recent, SAME session 1 and SAME thread A (proves deterministic multi-turn linkage).
        let mut t2 = sample_turn(
            "cccc0003-3333-4333-8333-000000000003",
            "2026-11-29T01:16:00Z",
            RouteKind::T05Decision("volume_down".to_string()),
            210,
            None,
        );
        t2.session_id = "sess-real-uuid-1".to_string();
        t2.thread_id = Some("thread-real-uuid-alpha".to_string());
        t2.discourse_mode = Some("continue_thread".to_string());
        t2.active_workspace = None;
        t2.decision_json = Some(
            r#"{"model":"gemini-decision-1","ms":180,"fired_reflex":true}"#.to_string(),
        );
        t2.decision_ms = Some(180);
        ledger.insert_turn(&t2).unwrap();

        // Turn 4: recent error turn in session 2, no thread, with decision.
        let mut t_err = sample_turn(
            "dddd0004-4444-4444-8444-000000000004",
            "2026-11-29T02:00:00Z",
            RouteKind::Error,
            90,
            None,
        );
        t_err.session_id = "sess-real-uuid-2".to_string();
        t_err.thread_id = None;
        t_err.error_text = Some("network timeout".to_string());
        t_err.decision_json = Some(r#"{"model":"gemini-decision-1","ms":150}"#.to_string());
        t_err.decision_ms = Some(150);
        ledger.insert_turn(&t_err).unwrap();

        let dir = std::env::temp_dir().join(format!("orca-export-v1-{}", Uuid::new_v4()));
        let training_path = dir.join("training.jsonl");

        // Export training format with since_days=7, only_with_decisions=true, exclude_errors=true.
        let opts = ExportDatasetOptions {
            format: ExportFormat::Training,
            since_days: Some(7),
            only_with_decisions: true,
            exclude_errors: true,
        };
        let stats = ledger.export_dataset_at(&training_path, &opts, now).unwrap();
        assert_eq!(stats.rows_exported, 2);
        assert_eq!(stats.rows_skipped, 2); // t_old (too old + no decision) and t_err (error)
        assert!(stats.redactions_applied >= 9);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&training_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "exported dataset file must have 0600 permissions");
        }

        let content = fs::read_to_string(&training_path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 2);

        // Zero raw UUIDs, window titles, tool_calls.data, or raw PII anywhere in the exported file.
        for forbidden in [
            "bbbb0002",
            "cccc0003",
            "sess-real-uuid-1",
            "thread-real-uuid-alpha",
            "PRIVATE BANKING STATEMENT",
            "active_window_title",
            "DO_NOT_EXPORT_TOOL_DATA",
            "bob@example.com",
            "AIzaSyAbCdEf",
            "/home/orca/",
            "secret=xyz",
            "192.168.10.99",
            "10.20.30.40",
            "4532-1234-5678-9010",
            "secretTokenValue123456",
        ] {
            assert!(
                !content.contains(forbidden),
                "forbidden string '{forbidden}' leaked into training export:\n{content}"
            );
        }

        let row1: Value = serde_json::from_str(lines[0]).unwrap();
        let row2: Value = serde_json::from_str(lines[1]).unwrap();

        // Exact locked schema_version: 1 contract assertions.
        assert_eq!(row1["schema_version"], 1);
        assert_eq!(row1["turn_ref"], "t_00001");
        assert_eq!(row1["session_ref"], "s_0001");
        assert_eq!(row1["thread_ref"], "th_0001");
        assert_eq!(row1["ts_day_utc"], "2026-11-29");

        // Multi-turn linkage preserved deterministically across row1 & row2.
        assert_eq!(row2["turn_ref"], "t_00002");
        assert_eq!(row2["session_ref"], "s_0001");
        assert_eq!(row2["thread_ref"], "th_0001");
        assert!(row2["features"]["active_workspace"].is_null());

        // Features object checks.
        let feat1 = row1["features"].as_object().unwrap();
        assert_eq!(feat1.len(), 7);
        assert_eq!(feat1["trigger_mode"], "ptt");
        assert!(feat1["wake_score"].is_null());
        assert_eq!(
            feat1["transcript"],
            "email [REDACTED_EMAIL] about /home/<USER>/notes.md with [REDACTED_KEY]"
        );
        assert_eq!(feat1["audio_duration_ms"], 1420);
        assert_eq!(feat1["active_window_class"], "brave-origin");
        assert_eq!(feat1["active_workspace"], "2");
        assert_eq!(feat1["open_apps"], json!(["brave-origin", "ghostty"]));

        // Teacher decision object backfills missing "ms" from decision_ms.
        assert_eq!(row1["teacher_decision"]["model"], "gemini-decision-1");
        assert_eq!(row1["teacher_decision"]["ms"], 195);

        // Outcome object checks.
        let out1 = row1["outcome"].as_object().unwrap();
        assert_eq!(out1.len(), 7);
        assert_eq!(out1["route"], "gemini_flash");
        assert!(out1["matched_rule"].is_null());
        assert_eq!(out1["discourse_mode"], "new_topic");
        assert_eq!(out1["model_id"], "gemini-3.8-flash");
        assert_eq!(out1["has_error"], false);
        assert_eq!(
            out1["reply_text"],
            "Sent details to [REDACTED_EMAIL] from [REDACTED_IP]."
        );
        let tc1 = out1["tool_calls"][0].as_object().unwrap();
        assert_eq!(tc1.len(), 5, "tool_calls[*] must contain ONLY name, args, risk, ok, exec_ms");
        assert!(tc1.get("data").is_none());
        assert!(tc1.get("summary").is_none());
        assert_eq!(tc1["name"], "open_url");
        assert_eq!(tc1["risk"], "safe");
        assert_eq!(tc1["ok"], true);
        assert_eq!(tc1["exec_ms"], 18);
        assert_eq!(
            tc1["args"]["url"],
            "https://docs.example.com/view?[REDACTED_QUERY]"
        );
        assert_eq!(tc1["args"]["nested"]["host"], "[REDACTED_IP]");
        assert_eq!(tc1["args"]["nested"]["local"], "127.0.0.1");
        assert_eq!(
            tc1["args"]["nested"]["items"],
            json!(["card [REDACTED_NUM]", "/home/<USER>/file.rs"])
        );

        // Quality object checks.
        let qual1 = row1["quality"].as_object().unwrap();
        assert_eq!(qual1.len(), 4);
        assert_eq!(qual1["barge_in_interrupted"], false);
        assert_eq!(qual1["user_feedback"], "corrected");
        assert_eq!(qual1["correction_note"], "Don't use [REDACTED_KEY]");
        assert_eq!(qual1["latency_total_ms"], 480);

        // Verify Training format with no filters exports all 4 rows, includes null teacher_decision & null thread_ref & s_0002.
        let all_training_path = dir.join("all_training.jsonl");
        let all_stats = ledger
            .export_dataset_at(&all_training_path, &ExportDatasetOptions::default(), now)
            .unwrap();
        assert_eq!(all_stats.rows_exported, 4);
        assert_eq!(all_stats.rows_skipped, 0);
        let all_lines: Vec<Value> = fs::read_to_string(&all_training_path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert!(all_lines[0]["teacher_decision"].is_null());
        assert!(all_lines[3]["thread_ref"].is_null());
        assert_eq!(all_lines[3]["outcome"]["has_error"], true);

        // Verify Raw format preserves full TurnRecord with filtering.
        let raw_path = dir.join("raw.jsonl");
        let raw_stats = ledger
            .export_dataset_at(
                &raw_path,
                &ExportDatasetOptions {
                    format: ExportFormat::Raw,
                    since_days: Some(7),
                    only_with_decisions: true,
                    exclude_errors: false,
                },
                now,
            )
            .unwrap();
        assert_eq!(raw_stats.rows_exported, 3);
        assert_eq!(raw_stats.rows_skipped, 1);
        assert_eq!(raw_stats.redactions_applied, 0);
        let raw_first: TurnRecord = serde_json::from_str(
            fs::read_to_string(&raw_path).unwrap().lines().next().unwrap(),
        )
        .unwrap();
        assert_eq!(raw_first.id, t1.id);
        assert_eq!(
            raw_first.active_window_title.as_deref(),
            Some("PRIVATE BANKING STATEMENT - SECRET TITLE")
        );

        // Symlink refusal check on Unix.
        #[cfg(unix)]
        {
            let target = dir.join("victim.txt");
            fs::write(&target, "untouched").unwrap();
            let link = dir.join("evil-link.jsonl");
            std::os::unix::fs::symlink(&target, &link).unwrap();
            let err = ledger
                .export_dataset_at(&link, &ExportDatasetOptions::default(), now)
                .unwrap_err();
            assert!(matches!(err, LedgerError::Io(_)));
            assert_eq!(fs::read_to_string(&target).unwrap(), "untouched");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn scrub_text_hardening_catches_phones_jwt_aws_bare_home_url_auth_fragment_and_json_keys() {
        let input = concat!(
            "phones: 9876543210 555-123-4567 (555) 123-4567 +1 (555) 123-4567 555.123.4567 | ",
            "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c | ",
            "aws=AKIAIOSFODNN7EXAMPLE gh=ghs_abcdefghijklmnopqrstuvwxyz0123 ghr_abcdefghijklmnopqrstuvwxyz0123 | ",
            "home_bare=/home/orca home_trail=/home/orca/Work | ",
            "url1=https://alice:supersecret@api.example.com/v1?tok=abc#access_token=xyz ",
            "url2=http://bob:pw@example.org/cb#frag_secret | ",
            "ts=2026-11-29 05:25:35 lo=127.0.0.1 lo2=127.100.100.100"
        );

        let (clean, count) = scrub_text_for_training(input);
        assert!(count >= 15, "expected >=15 redactions, got {count}: {clean}");

        for leaked in [
            "9876543210",
            "555-123-4567",
            "(555) 123-4567",
            "+1 (555) 123-4567",
            "555.123.4567",
            "eyJhbGciOiJIUzI1NiJ9",
            "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV",
            "AKIAIOSFODNN7EXAMPLE",
            "ghs_abcdef",
            "ghr_abcdef",
            "/home/orca",
            "alice:supersecret",
            "bob:pw",
            "tok=abc",
            "access_token=xyz",
            "frag_secret",
        ] {
            assert!(
                !clean.contains(leaked),
                "leaked token '{leaked}' remained in scrubbed text:\n{clean}"
            );
        }

        assert!(clean.contains("home_bare=/home/<USER> home_trail=/home/<USER>/Work"));
        assert!(clean.contains(
            "https://[REDACTED_AUTH]@api.example.com/v1?[REDACTED_QUERY]#[REDACTED_FRAGMENT]"
        ));
        assert!(clean.contains("http://[REDACTED_AUTH]@example.org/cb#[REDACTED_FRAGMENT]"));
        assert!(clean.contains("2026-11-29 05:25:35"));
        assert!(clean.contains("127.0.0.1"));
        assert!(clean.contains("127.100.100.100"));

        // JSON object keys AND values AND teacher_decision must all be scrubbed recursively.
        let ledger = Ledger::open_in_memory().unwrap();
        let mut turn = sample_turn(
            "eeee0005-5555-4555-8555-000000000005",
            "2026-11-29T12:00:00Z",
            RouteKind::GeminiFlash,
            300,
            Some(100),
        );
        turn.tool_calls = vec![ToolResult {
            name: "delegate_task".to_string(),
            args: json!({
                "/home/orca/key_email_alice@example.com": {
                    "workdir": "/home/orca",
                    "AKIAIOSFODNN7EXAMPLE": "call (555) 123-4567"
                }
            }),
            risk: RiskClass::Safe,
            ok: true,
            exec_ms: 10,
            summary: "ok".to_string(),
            data: None,
        }];
        turn.decision_json = Some(
            json!({
                "model": "gemini-decision-1",
                "note_alice@example.com": "/home/orca"
            })
            .to_string(),
        );
        turn.decision_ms = Some(111);
        ledger.insert_turn(&turn).unwrap();

        let dir = std::env::temp_dir().join(format!("orca-scrub-keys-{}", Uuid::new_v4()));
        let out = dir.join("out.jsonl");
        let stats = ledger
            .export_dataset(&out, &ExportDatasetOptions::default())
            .unwrap();
        assert_eq!(stats.rows_exported, 1);
        let raw_line = fs::read_to_string(&out).unwrap();
        for forbidden in [
            "/home/orca",
            "alice@example.com",
            "AKIAIOSFODNN7EXAMPLE",
            "(555) 123-4567",
        ] {
            assert!(
                !raw_line.contains(forbidden),
                "forbidden '{forbidden}' leaked into exported JSON:\n{raw_line}"
            );
        }
        let parsed: Value = serde_json::from_str(raw_line.trim()).unwrap();
        assert_eq!(parsed["teacher_decision"]["ms"], 111);
        assert_eq!(
            parsed["teacher_decision"]["[REDACTED_EMAIL]"],
            "/home/<USER>"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_export_path_denies_sensitive_paths_active_db_and_parent_symlinks() {
        let root = std::env::temp_dir().join(format!("orca-valpath-{}", Uuid::new_v4()));
        let fake_home = root.join("home_user");
        let cfg_dir = fake_home.join(".config").join("orca");
        let cfg_file = cfg_dir.join("config.toml");
        let state_dir = fake_home.join(".local").join("state").join("orca");
        let db_file = state_dir.join("ledger.db");
        let safe_dir = root.join("exports");
        fs::create_dir_all(&cfg_dir).unwrap();
        fs::create_dir_all(&state_dir).unwrap();
        fs::create_dir_all(&safe_dir).unwrap();
        fs::write(&cfg_file, "").unwrap();
        fs::write(&db_file, "").unwrap();

        // Valid path under safe_dir (including non-existent nested dir) succeeds & canonicalizes parent.
        let good = safe_dir.join("nested").join("training.jsonl");
        let validated = validate_export_path_with_env(
            &good,
            Some(&db_file),
            Some(&cfg_file),
            Some(&fake_home),
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            validated,
            fs::canonicalize(&safe_dir)
                .unwrap()
                .join("nested")
                .join("training.jsonl")
        );

        // Relative, empty, traversal, and directory paths rejected.
        for bad in [
            PathBuf::from(""),
            PathBuf::from("   "),
            PathBuf::from("relative/out.jsonl"),
            safe_dir.join("..").join("escape.jsonl"),
            safe_dir.clone(),
        ] {
            assert!(
                validate_export_path_with_env(
                    &bad,
                    Some(&db_file),
                    Some(&cfg_file),
                    Some(&fake_home),
                    None,
                    None
                )
                .is_err(),
                "expected rejection for {}",
                bad.display()
            );
        }

        // Active ledger DB (+ -wal/-shm) and active config file/dir rejected.
        let custom_cfg_dir = root.join("custom_cfg");
        fs::create_dir_all(&custom_cfg_dir).unwrap();
        let custom_cfg = custom_cfg_dir.join("orca.toml");
        for bad in [
            db_file.clone(),
            PathBuf::from(format!("{}-wal", db_file.display())),
            PathBuf::from(format!("{}-shm", db_file.display())),
            cfg_file.clone(),
            cfg_dir.join("env"),
            custom_cfg.clone(),
            custom_cfg_dir.join("sibling.jsonl"),
        ] {
            assert!(
                validate_export_path_with_env(
                    &bad,
                    Some(&db_file),
                    Some(&custom_cfg),
                    Some(&fake_home),
                    None,
                    None
                )
                .is_err(),
                "expected rejection for active db/config path {}",
                bad.display()
            );
        }

        // Sensitive user dirs and shell dotfiles under $HOME rejected.
        for rel in [
            ".bashrc",
            ".bash_profile",
            ".profile",
            ".zshrc",
            ".zprofile",
            ".zshenv",
            ".xprofile",
            "API_KEYS",
            ".local/bin/orcad",
            ".local/state/orca/ui_state.json",
            ".config/systemd/user/orcad.service",
            ".config/hypr/hyprland.conf",
            ".ssh/authorized_keys",
            ".gnupg/secring.gpg",
            ".aws/credentials",
            ".kube/config",
            ".docker/config.json",
        ] {
            let target = fake_home.join(rel);
            assert!(
                validate_export_path_with_env(
                    &target,
                    Some(&db_file),
                    Some(&cfg_file),
                    Some(&fake_home),
                    None,
                    None
                )
                .is_err(),
                "expected rejection for sensitive home path ~/{rel}"
            );
        }

        // Parent directory symlink AND dangling leaf symlink rejected on Unix.
        #[cfg(unix)]
        {
            let real_target_dir = root.join("real_target");
            fs::create_dir_all(&real_target_dir).unwrap();
            let symlink_parent = root.join("link_parent");
            std::os::unix::fs::symlink(&real_target_dir, &symlink_parent).unwrap();
            assert!(validate_export_path_with_env(
                &symlink_parent.join("sub").join("out.jsonl"),
                Some(&db_file),
                Some(&cfg_file),
                Some(&fake_home),
                None,
                None
            )
            .is_err());

            let dangling_leaf = safe_dir.join("dangling.jsonl");
            std::os::unix::fs::symlink(root.join("nonexistent_victim"), &dangling_leaf).unwrap();
            assert!(validate_export_path_with_env(
                &dangling_leaf,
                Some(&db_file),
                Some(&cfg_file),
                Some(&fake_home),
                None,
                None
            )
            .is_err());
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn api_usage_record_and_query_since_validate_kinds_and_timestamps() {
        let ledger = Ledger::open_in_memory().unwrap();

        // Unknown kind rejected cleanly.
        assert!(matches!(
            ledger.record_api_usage("bogus_kind", "gemini-3.5-flash-lite", 100, 20, Some(50)),
            Err(LedgerError::InvalidInput(_))
        ));

        // Record all 5 supported kinds across timestamps, including negative clamp check.
        let r1 = ledger
            .record_api_usage_at(
                "2026-11-28T08:00:00Z",
                "gemini_flash",
                "gemini-3.5-flash-lite",
                -50,
                120,
                Some(-10),
            )
            .unwrap();
        assert_eq!(r1.prompt_tokens, 0);
        assert_eq!(r1.completion_tokens, 120);
        assert_eq!(r1.latency_ms, Some(0));

        ledger
            .record_api_usage_at(
                "2026-11-29T09:00:00Z",
                "gemini_decision",
                "gemini-decision-1",
                80,
                12,
                Some(175),
            )
            .unwrap();
        ledger
            .record_api_usage_at(
                "2026-11-29T09:05:00Z",
                "web_search",
                "gemini-3.5-flash-lite",
                300,
                90,
                Some(420),
            )
            .unwrap();
        ledger
            .record_api_usage_at(
                "2026-11-29T09:10:00Z",
                "screen_inspect",
                "gemini-3.5-flash-lite",
                900,
                110,
                Some(650),
            )
            .unwrap();
        ledger
            .record_api_usage_at(
                "2026-11-29T09:15:00Z",
                "crash_triage",
                "gemini-3.5-flash-lite",
                450,
                80,
                Some(310),
            )
            .unwrap();

        let all = ledger.query_api_usage_since(None).unwrap();
        assert_eq!(all.len(), 5);

        let recent = ledger
            .query_api_usage_since(Some("2026-11-29T09:05:00Z"))
            .unwrap();
        assert_eq!(recent.len(), 3);
        assert_eq!(recent[0].kind, "web_search");
        assert_eq!(recent[1].kind, "screen_inspect");
        assert_eq!(recent[2].kind, "crash_triage");
    }

    #[test]
    fn memories_save_dedup_order_search_forget_and_enforce_limits() {
        let ledger = Ledger::open_in_memory().unwrap();

        // Empty content rejected.
        assert!(matches!(
            ledger.save_memory("prefs", "  \n\t\u{202E}  ", false),
            Err(LedgerError::InvalidInput(_))
        ));

        // Strips control/bidi chars and enforces <= 400 content & <= 32 category caps.
        let long_cat = format!("PREFS_{}", "x".repeat(50));
        let long_content = format!("  Editor\u{202E} is\nNeovim {} ", "a".repeat(450));
        let m1 = ledger
            .save_memory_at("2026-11-29T08:00:00Z", &long_cat, &long_content, false)
            .unwrap();
        assert_eq!(m1.category.chars().count(), MAX_MEMORY_CATEGORY_CHARS);
        assert_eq!(m1.content.chars().count(), MAX_MEMORY_CONTENT_CHARS);
        assert!(!m1.content.contains('\u{202E}'));
        assert!(!m1.content.contains('\n'));

        let m2 = ledger
            .save_memory_at("2026-11-29T09:00:00Z", "work", "Main repo is ~/Work/orca", false)
            .unwrap();
        let m3 = ledger
            .save_memory_at(
                "2026-11-29T07:00:00Z",
                "prefs",
                "Favorite coffee is oat cortado",
                true,
            )
            .unwrap();

        // Deduplicates identical normalized content by updating timestamp & preserving pin.
        let m3_dup = ledger
            .save_memory_at(
                "2026-11-29T10:00:00Z",
                "drinks",
                "  favorite   coffee is OAT cortado ",
                false,
            )
            .unwrap();
        assert_eq!(m3_dup.id, m3.id);
        assert_eq!(m3_dup.ts_utc, "2026-11-29T07:00:00Z");
        assert_eq!(m3_dup.updated_ts_utc, "2026-11-29T10:00:00Z");
        assert_eq!(m3_dup.category, "drinks");
        assert!(m3_dup.pinned, "dedup must preserve pinned=true");

        // List orders pinned first, then newest updated first.
        let listed = ledger.list_memories(10).unwrap();
        assert_eq!(listed.len(), 3);
        assert_eq!(listed[0].id, m3.id);
        assert_eq!(listed[1].id, m2.id);
        assert_eq!(listed[2].id, m1.id);

        // Search matches case-insensitively across both category and content (and is LIKE-safe).
        let by_cat = ledger.search_memories("DRINKS", 10).unwrap();
        assert_eq!(by_cat.len(), 1);
        assert_eq!(by_cat[0].id, m3.id);

        let by_content = ledger.search_memories("work/orca", 10).unwrap();
        assert_eq!(by_content.len(), 1);
        assert_eq!(by_content[0].id, m2.id);

        assert!(ledger.search_memories("%_%", 10).unwrap().is_empty());

        // Forget by exact ID, then by content substring.
        let deleted_m1 = ledger.forget_memory(&m1.id).unwrap().unwrap();
        assert_eq!(deleted_m1.id, m1.id);
        assert_eq!(ledger.list_memories(10).unwrap().len(), 2);

        let deleted_m2 = ledger.forget_memory("work/orca").unwrap().unwrap();
        assert_eq!(deleted_m2.id, m2.id);
        assert_eq!(ledger.list_memories(10).unwrap().len(), 1);

        // Short (<3 chars) non-exact substring query must NEVER delete even a single matching memory.
        ledger
            .save_memory("prefs", "Unique zqtoken note", false)
            .unwrap();
        assert!(matches!(
            ledger.forget_memory("zq"),
            Err(LedgerError::InvalidInput(_))
        ));
        assert!(ledger
            .search_memories("zqtoken", 10)
            .unwrap()
            .len()
            == 1);

        // Multi-match >= 3-char substring MUST return AmbiguousMemoryQuery without deleting either.
        ledger
            .save_memory("prefs", "I prefer dark theme", false)
            .unwrap();
        ledger
            .save_memory("prefs", "I prefer dark theme in Alacritty", false)
            .unwrap();
        assert!(matches!(
            ledger.forget_memory("da"),
            Err(LedgerError::InvalidInput(_))
        ));
        assert!(matches!(
            ledger.forget_memory("dark theme"),
            Err(LedgerError::AmbiguousMemoryQuery { count: 2, .. })
        ));
        assert_eq!(ledger.search_memories("dark theme", 10).unwrap().len(), 2);

        // Exact normalized content match and unique substring still delete cleanly.
        let exact = ledger.forget_memory("I prefer dark theme").unwrap().unwrap();
        assert_eq!(exact.content, "I prefer dark theme");
        let unique = ledger.forget_memory("Alacritty").unwrap().unwrap();
        assert_eq!(unique.content, "I prefer dark theme in Alacritty");

        // Enforce max 200 stored memories.
        let fresh_ledger = Ledger::open_in_memory().unwrap();
        for i in 0..MAX_STORED_MEMORIES {
            fresh_ledger
                .save_memory("notes", &format!("Unique fact number {i}"), false)
                .unwrap();
        }
        // Updating an existing memory at 200 still succeeds via dedup.
        fresh_ledger
            .save_memory("notes", "unique fact number 0", true)
            .unwrap();
        // Adding a 201st distinct memory is rejected cleanly.
        assert!(matches!(
            fresh_ledger.save_memory("notes", "201st distinct fact", false),
            Err(LedgerError::InvalidInput(_))
        ));
    }

    #[test]
    fn query_usage_snapshot_aggregates_turns_api_jobs_no_double_count_and_privacy_reflex() {
        let ledger = Ledger::open_in_memory().unwrap();

        // Old turn outside window (should be excluded when since_utc is set).
        let old_turn = sample_turn(
            "old-turn-0001",
            "2026-11-20T10:00:00Z",
            RouteKind::T0Fixed,
            150,
            None,
        );
        ledger.insert_turn(&old_turn).unwrap();

        // 2 local T0 turns in window.
        let mut t_local1 = sample_turn(
            "loc-0001",
            "2026-11-29T10:00:00Z",
            RouteKind::T0Fixed,
            180,
            None,
        );
        t_local1.barge_in_interrupted = true;
        ledger.insert_turn(&t_local1).unwrap();
        ledger
            .insert_turn(&sample_turn(
                "loc-0002",
                "2026-11-29T10:01:00Z",
                RouteKind::T0Fixed,
                210,
                None,
            ))
            .unwrap();

        // 1 Tier-0.5 Decision turn in window WITH decision tokens logged in BOTH `turns` AND `api_usage`
        // (regression test for Finding #3: must NEVER double-count T0.5 tokens!).
        let mut t_dec = sample_turn(
            "dec-0001",
            "2026-11-29T10:02:00Z",
            RouteKind::T05Decision("volume_up".to_string()),
            260,
            Some(150),
        );
        t_dec.model_id = Some("gemini-decision-1".to_string());
        t_dec.completion_tokens = Some(20);
        t_dec.transcript_raw = "turn it up a bit".to_string();
        t_dec.decision_ms = Some(190);
        t_dec.decision_json = Some(r#"{"model":"gemini-decision-1"}"#.to_string());
        t_dec.tool_calls = vec![ToolResult {
            name: "volume_adjust".to_string(),
            args: json!({ "delta": "raise" }),
            risk: RiskClass::Safe,
            ok: true,
            exec_ms: 10,
            summary: "Raised volume.".to_string(),
            data: None,
        }];
        ledger.insert_turn(&t_dec).unwrap();

        // 3 repeated Gemini Flash turns for safe reflex candidate ("open spotify").
        for i in 0..3 {
            let mut t = sample_turn(
                &format!("cld-safe-{i}"),
                &format!("2026-11-29T10:1{i}:00Z"),
                RouteKind::GeminiFlash,
                600 + i * 100,
                Some(400),
            );
            t.model_id = Some("gemini-3.5-flash-lite".to_string());
            t.transcript_raw = if i == 0 {
                "Hey Orca, Open Spotify!".to_string()
            } else {
                "open spotify".to_string()
            };
            t.tool_calls = vec![ToolResult {
                name: "launch_app".to_string(),
                args: json!({ "app_name": "spotify" }),
                risk: RiskClass::Safe,
                ok: true,
                exec_ms: 20,
                summary: "Launched Spotify.".to_string(),
                data: None,
            }];
            if i == 2 {
                t.user_feedback = Some("bad".to_string());
            }
            ledger.insert_turn(&t).unwrap();
        }

        // 3 repeated Gemini Flash turns containing sensitive email & web_search tool.
        for i in 0..3 {
            let mut t = sample_turn(
                &format!("cld-priv-{i}"),
                &format!("2026-11-29T10:2{i}:00Z"),
                RouteKind::GeminiFlash,
                900,
                Some(200),
            );
            t.model_id = Some("gemini-3.5-flash-lite".to_string());
            t.transcript_raw = "email alice@example.com about taxes".to_string();
            t.tool_calls = vec![ToolResult {
                name: "web_search".to_string(),
                args: json!({ "query": "taxes" }),
                risk: RiskClass::Safe,
                ok: true,
                exec_ms: 300,
                summary: "Searched.".to_string(),
                data: None,
            }];
            ledger.insert_turn(&t).unwrap();
        }

        // 3 repeated `system_inspect` + 3 repeated `get_job_details` turns (must be stripped in privacy_mode).
        for i in 0..3 {
            let mut t_sys = sample_turn(
                &format!("cld-sys-{i}"),
                &format!("2026-11-29T10:23:0{i}Z"),
                RouteKind::GeminiFlash,
                500,
                None,
            );
            t_sys.model_id = Some("gemini-3.5-flash-lite".to_string());
            t_sys.transcript_raw = "check secret repo status".to_string();
            t_sys.tool_calls = vec![ToolResult {
                name: "system_inspect".to_string(),
                args: json!({ "probe": "git_status" }),
                risk: RiskClass::ReadOnly,
                ok: true,
                exec_ms: 15,
                summary: "Clean.".to_string(),
                data: None,
            }];
            ledger.insert_turn(&t_sys).unwrap();

            let mut t_job = sample_turn(
                &format!("cld-job-{i}"),
                &format!("2026-11-29T10:24:0{i}Z"),
                RouteKind::GeminiFlash,
                500,
                None,
            );
            t_job.model_id = Some("gemini-3.5-flash-lite".to_string());
            t_job.transcript_raw = "show my secret job output".to_string();
            t_job.tool_calls = vec![ToolResult {
                name: "get_job_details".to_string(),
                args: json!({}),
                risk: RiskClass::ReadOnly,
                ok: true,
                exec_ms: 15,
                summary: "Done.".to_string(),
                data: None,
            }];
            ledger.insert_turn(&t_job).unwrap();
        }

        // 1 Error + 1 Cancelled turn.
        ledger
            .insert_turn(&sample_turn(
                "err-0001",
                "2026-11-29T10:30:00Z",
                RouteKind::Error,
                90,
                None,
            ))
            .unwrap();
        ledger
            .insert_turn(&sample_turn(
                "can-0001",
                "2026-11-29T10:31:00Z",
                RouteKind::Cancelled,
                50,
                None,
            ))
            .unwrap();

        // Dual-log gemini_flash AND gemini_decision in api_usage (exact same token totals as turns)
        // PLUS screen_inspect & crash_triage rows.
        ledger
            .record_api_usage_at(
                "2026-11-29T10:10:05Z",
                "gemini_flash",
                "gemini-3.5-flash-lite",
                1800,
                450,
                Some(500),
            )
            .unwrap();
        ledger
            .record_api_usage_at(
                "2026-11-29T10:02:01Z",
                "gemini_decision",
                "gemini-decision-1",
                150,
                20,
                Some(190),
            )
            .unwrap();
        ledger
            .record_api_usage_at(
                "2026-11-29T10:25:00Z",
                "screen_inspect",
                "gemini-3.8-flash",
                1000,
                120,
                Some(700),
            )
            .unwrap();
        ledger
            .record_api_usage_at(
                "2026-11-29T10:26:00Z",
                "crash_triage",
                "gemini-3.8-flash",
                500,
                80,
                Some(320),
            )
            .unwrap();

        // First query WITHOUT `jobs` table present: must succeed gracefully with empty jobs list.
        let snap_no_jobs = ledger
            .query_usage_snapshot(Some("2026-11-29T00:00:00Z"))
            .unwrap();
        assert!(snap_no_jobs.jobs_by_harness.is_empty());

        // Now create `jobs` table (matching JobManager schema) and insert sample rows.
        {
            let conn = ledger.conn.lock().unwrap();
            conn.execute_batch(
                r#"
                CREATE TABLE jobs (
                    id TEXT PRIMARY KEY,
                    harness TEXT NOT NULL,
                    status TEXT NOT NULL,
                    duration_ms INTEGER,
                    created_at_utc TEXT NOT NULL
                );
                INSERT INTO jobs VALUES ('j1', 'agy', 'completed', 42000, '2026-11-29T10:40:00Z');
                INSERT INTO jobs VALUES ('j2', 'agy', 'failed', 18000, '2026-11-29T10:41:00Z');
                INSERT INTO jobs VALUES ('j3', 'claude', 'completed', 30000, '2026-11-29T10:42:00Z');
                INSERT INTO jobs VALUES ('j-old', 'codex', 'completed', 10000, '2026-11-20T10:00:00Z');
                "#,
            )
            .unwrap();
        }

        // Standard (privacy_mode = false) query.
        let snap = ledger
            .query_usage_snapshot(Some("2026-11-29T00:00:00Z"))
            .unwrap();
        assert_eq!(snap.total_turns, 17);
        assert_eq!(snap.local_turns, 2);
        assert_eq!(snap.decision_turns, 1);
        assert_eq!(snap.cloud_turns, 12);
        assert_eq!(snap.error_turns, 1);
        assert_eq!(snap.cancelled_turns, 1);
        assert_eq!(snap.bad_feedback_turns, 1);
        assert_eq!(snap.barge_in_interrupted_turns, 1);

        // Verify NO double-counting of gemini_flash OR t0_5_decision tokens!
        let lite = snap
            .tokens_by_model
            .iter()
            .find(|m| m.model_id == "gemini-3.5-flash-lite")
            .unwrap();
        assert_eq!(lite.prompt_tokens, 1800);
        assert_eq!(lite.completion_tokens, 450);

        let flash38 = snap
            .tokens_by_model
            .iter()
            .find(|m| m.model_id == "gemini-3.8-flash")
            .unwrap();
        assert_eq!(flash38.prompt_tokens, 1500);
        assert_eq!(flash38.completion_tokens, 200);

        let dec_tok = snap
            .tokens_by_model
            .iter()
            .find(|m| m.model_id == "gemini-decision-1")
            .unwrap();
        assert_eq!(dec_tok.prompt_tokens, 150);
        assert_eq!(dec_tok.completion_tokens, 20);
        assert!(snap.has_decision_tokens);
        assert!(snap.has_screen_inspect_tokens);

        assert_eq!(snap.decision_calls, 1);
        assert_eq!(snap.web_search_calls, 3);
        assert_eq!(snap.screen_inspect_calls, 1);
        assert_eq!(snap.crash_triage_calls, 1);
        assert_eq!(snap.decision_ms, vec![190]);
        assert_eq!(snap.total_ms.len(), 17);

        // Jobs grouped by harness (only in-window jobs included).
        assert_eq!(snap.jobs_by_harness.len(), 2);
        assert_eq!(snap.jobs_by_harness[0].harness, "agy");
        assert_eq!(snap.jobs_by_harness[0].total_jobs, 2);
        assert_eq!(snap.jobs_by_harness[0].completed_jobs, 1);
        assert_eq!(snap.jobs_by_harness[0].failed_jobs, 1);
        assert_eq!(snap.jobs_by_harness[0].total_duration_ms, 60_000);
        assert_eq!(snap.jobs_by_harness[1].harness, "claude");
        assert_eq!(snap.jobs_by_harness[1].total_jobs, 1);

        // Reflex candidates: even with privacy_mode=false, raw email is scrubbed.
        assert!(snap
            .reflex_candidates
            .iter()
            .all(|c| !c.phrase.contains("alice@example.com")));
        let spotify = snap
            .reflex_candidates
            .iter()
            .find(|c| c.phrase == "open spotify")
            .unwrap();
        assert_eq!(spotify.count, 3);
        assert_eq!(spotify.avg_latency_ms, 700);
        assert_eq!(spotify.top_tool.as_deref(), Some("launch_app"));

        // Privacy mode ON strictly omits web_search/PII, system_inspect, and get_job_details turns.
        let priv_snap = ledger
            .query_usage_snapshot_with_privacy(Some("2026-11-29T00:00:00Z"), true)
            .unwrap();
        assert_eq!(priv_snap.reflex_candidates.len(), 1);
        assert_eq!(priv_snap.reflex_candidates[0].phrase, "open spotify");
    }
}
