//! Thread-safe SQLite WAL telemetry, personal memory, temporal entity graph, and
//! hybrid semantic recall ledger (`~/.local/state/orca/ledger.db`).

mod answers;
pub use answers::personal_subject;
mod embeddings;
mod memory;
pub use memory::memory_matches_prompt;
mod schema;
mod turns;
mod usage;

#[cfg(test)]
mod tests;

use std::collections::HashSet;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use crate::codec::scrub_text_for_training;
pub use crate::tool_policy::{MAX_MEMORY_CATEGORY_CHARS, MAX_MEMORY_CONTENT_CHARS};
pub use crate::types::TurnCacheUsage;

pub use turns::validate_export_path;

#[cfg(unix)]
pub(crate) use schema::set_db_permissions_0600;
pub(crate) use schema::{
    configure_sqlite_reader_pragmas, configure_sqlite_writer_pragmas, prepare_private_sqlite_path,
};

use schema::{configure_and_migrate, scrub_and_compact_after_delete, FTS_MAP_TABLE_TURNS};

#[cfg(test)]
use embeddings::filter_semantic_candidates;
#[cfg(test)]
use memory::format_graph_display_path_with_home;
#[cfg(test)]
use schema::{FTS_MAP_TABLE_MEMORIES, MIGRATION_COLUMNS};
#[cfg(test)]
use turns::validate_export_path_with_env;
#[cfg(test)]
use usage::is_sensitive_reflex_tool;

/// Locked training dataset JSONL schema version (`schema_version: 1`).
pub const TRAINING_SCHEMA_VERSION: u32 = 1;

/// Current SQLite `PRAGMA user_version` schema revision for `ledger.db`.
///
/// Bump this constant whenever introducing a new column migration or one-shot FTS/index backfill
/// so already-migrated databases skip redundant `PRAGMA table_info` / `ALTER TABLE` and full-table
/// FTS reconciliation scans on startup.
pub const LEDGER_SCHEMA_VERSION: u32 = 2;

/// Maximum number of personal memories stored in the `memories` table.
pub const MAX_STORED_MEMORIES: usize = 200;

/// Default category applied when a caller supplies an empty memory category.
pub const DEFAULT_MEMORY_CATEGORY: &str = "general";

/// Maximum number of entities stored in the temporal OS entity graph (`entities` table).
pub const MAX_STORED_ENTITIES: usize = 1000;

/// Maximum direct project subdirectories synced per [`Ledger::sync_work_project_entities`] scan.
pub const MAX_WORK_SCAN_PROJECTS: usize = 200;

/// Maximum Unicode scalar characters for episodic turn transcript/reply excerpts.
pub const MAX_EPISODIC_EXCERPT_CHARS: usize = 200;

/// Valid `memory_embeddings.kind` discriminator for personal memories.
pub const MEMORY_EMBED_KIND_MEMORY: &str = "memory";
/// Valid `memory_embeddings.kind` discriminator for substantive episodic turns.
pub const MEMORY_EMBED_KIND_TURN: &str = "turn";
/// Minimum cosine similarity required for semantic candidates in hybrid RRF recall.
pub const HYBRID_SEMANTIC_MIN_SCORE: f32 = 0.62;
/// Minimum scored corpus size before applying corpus median-lift gating.
pub const HYBRID_SEMANTIC_MEDIAN_LIFT_MIN_CORPUS: usize = 12;
/// Cosine similarity threshold at or above which semantic candidates bypass corpus median-lift
/// gating, preserving homogeneous high-confidence corpora.
pub const HYBRID_SEMANTIC_MEDIAN_LIFT_HIGH_CONFIDENCE: f32 = 0.72;
/// Minimum cosine lift above the corpus median (`p50`) required for mid-band semantic candidates
/// (`< HYBRID_SEMANTIC_MEDIAN_LIFT_HIGH_CONFIDENCE`) when at least
/// [`HYBRID_SEMANTIC_MEDIAN_LIFT_MIN_CORPUS`] vectors were scored.
pub const HYBRID_SEMANTIC_MIN_MEDIAN_LIFT: f32 = 0.11;

/// Minimum occurrences of a normalized non-T0 phrase to qualify as a reflex promotion candidate.
pub const REFLEX_CANDIDATE_MIN_COUNT: u64 = 3;

/// Valid `kind` values recorded in the `api_usage` table.
pub const API_USAGE_KIND_BRAIN: &str = "brain";
/// Standalone assistant calls have no corresponding row in turns.
pub const API_USAGE_KIND_ASSISTANT: &str = "assistant";
pub const API_USAGE_KIND_GEMINI_FLASH: &str = "gemini_flash";
pub const API_USAGE_KIND_GEMINI_DECISION: &str = "gemini_decision";
pub const API_USAGE_KIND_WEB_SEARCH: &str = "web_search";
pub const API_USAGE_KIND_SCREEN_INSPECT: &str = "screen_inspect";
pub const API_USAGE_KIND_CRASH_TRIAGE: &str = "crash_triage";

pub const VALID_API_USAGE_KINDS: &[&str] = &[
    API_USAGE_KIND_BRAIN,
    API_USAGE_KIND_ASSISTANT,
    API_USAGE_KIND_GEMINI_FLASH,
    API_USAGE_KIND_GEMINI_DECISION,
    API_USAGE_KIND_WEB_SEARCH,
    API_USAGE_KIND_SCREEN_INSPECT,
    API_USAGE_KIND_CRASH_TRIAGE,
];

/// Minimum interval between opportunistic retention prunes triggered during `insert_turn`.
pub(super) const AUTO_PRUNE_INTERVAL: Duration = Duration::from_secs(3600);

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

/// Summary statistics returned by [`Ledger::sync_embeddings`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEmbedSyncReport {
    pub memories_embedded: usize,
    pub turns_embedded: usize,
    pub skipped_unchanged: usize,
    pub pruned: usize,
    pub total_vectors: usize,
}

/// A bounded episodic past-turn match returned by [`Ledger::search_past_turns`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodicTurnHit {
    pub id: String,
    pub ts_utc: String,
    pub route: String,
    pub transcript: String,
    pub reply: String,
}

/// A node in Orca's deterministic temporal OS entity graph (`entities` table).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityNode {
    pub id: String,
    pub kind: String,
    pub name: String,
    pub canonical_key: String,
    pub metadata_json: String,
    pub updated_ts_utc: String,
}

/// A directed temporal relationship edge between two [`EntityNode`]s (`edges` table).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntityEdge {
    pub id: String,
    pub src_id: String,
    pub rel: String,
    pub dst_id: String,
    pub weight: f64,
    pub source: String,
    pub valid_from: String,
    pub valid_to: Option<String>,
}

/// An active 1-hop fact projected from the temporal OS entity graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphFact {
    pub subject: String,
    pub relation: String,
    pub object: String,
    pub source: String,
    pub valid_from: String,
}

/// Aggregated token, cache, and native web-search counts for a single model identifier across a usage window.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelTokenUsage {
    pub model_id: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    #[serde(default)]
    pub cache_read_tokens: i64,
    #[serde(default)]
    pub cache_creation_tokens: i64,
    #[serde(default)]
    pub web_search_requests: u64,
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
    /// Provider-reported Live media counts grouped by the same model ID.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub live_tokens: std::collections::BTreeMap<String, crate::types::LiveTokenBreakdown>,
    /// Subset of tokens_by_model eligible for a time-limited rate. The public
    /// per-model total is still a single row across the pricing transition.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub discounted_tokens: std::collections::BTreeMap<String, ModelTokenUsage>,
    #[serde(default)]
    pub missing_cloud_usage: bool,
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
///
/// File-backed handles maintain a dedicated concurrent WAL reader connection
/// (`PRAGMA query_only = ON`) alongside the writer connection so pure read queries
/// (`stats`, `tail`, `all_turns`, `list_memories`, `search_*`, `query_usage_snapshot*`,
/// `export_*`, entity graph reads) never stall behind turn writes, `sync_embeddings`,
/// `prune_retention`, or `VACUUM`. In-memory handles share a single connection between
/// `writer` and `reader`.
#[derive(Clone)]
pub struct Ledger {
    pub(super) writer: Arc<Mutex<Connection>>,
    pub(super) reader: Arc<Mutex<Connection>>,
    pub(super) path: Option<PathBuf>,
    pub(super) retention_days: u32,
    pub(super) privacy_mode: bool,
    pub(super) last_pruned: Arc<Mutex<Option<Instant>>>,
}

impl Ledger {
    pub(super) fn lock_writer(&self) -> Result<std::sync::MutexGuard<'_, Connection>, LedgerError> {
        self.writer.lock().map_err(|_| LedgerError::LockPoisoned)
    }

    pub(super) fn lock_reader(&self) -> Result<std::sync::MutexGuard<'_, Connection>, LedgerError> {
        self.reader.lock().map_err(|_| LedgerError::LockPoisoned)
    }

    /// Opens (or creates) a persistent SQLite WAL database at `path` without automatic pruning.
    ///
    /// Refuses symlinked path components and sidecars, creates any missing parent directory
    /// with `0o700` permissions (and enforces `0o700` on a dedicated `orca` state directory),
    /// and pre-creates `path` atomically with `0o600` permissions (no world-readable umask window).
    pub fn open(path: &Path) -> Result<Self, LedgerError> {
        Self::open_with_retention(path, 0)
    }

    /// Opens (or creates) a persistent SQLite WAL database at `path` and immediately prunes
    /// any turns older than `retention_days` (`0` = keep forever).
    pub fn open_with_retention(path: &Path, retention_days: u32) -> Result<Self, LedgerError> {
        prepare_private_sqlite_path(path)?;

        let mut writer = Connection::open(path)?;
        configure_and_migrate(&mut writer, true)?;

        let reader = Connection::open(path)?;
        configure_sqlite_reader_pragmas(&reader)?;

        #[cfg(unix)]
        set_db_permissions_0600(path)?;

        let ledger = Self {
            writer: Arc::new(Mutex::new(writer)),
            reader: Arc::new(Mutex::new(reader)),
            path: Some(path.to_path_buf()),
            retention_days,
            privacy_mode: false,
            last_pruned: Arc::new(Mutex::new(None)),
        };

        if retention_days > 0 {
            let _ = ledger.prune_retention(retention_days)?;
            let mut guard = ledger
                .last_pruned
                .lock()
                .map_err(|_| LedgerError::LockPoisoned)?;
            *guard = Some(Instant::now());
        }

        Ok(ledger)
    }

    /// Opens an in-memory SQLite ledger for unit tests.
    pub fn open_in_memory() -> Result<Self, LedgerError> {
        Self::open_in_memory_with_retention(0)
    }

    /// Opens an in-memory SQLite ledger with a configured `retention_days` policy for tests.
    pub fn open_in_memory_with_retention(retention_days: u32) -> Result<Self, LedgerError> {
        let mut conn = Connection::open_in_memory()?;
        configure_and_migrate(&mut conn, false)?;
        let shared = Arc::new(Mutex::new(conn));
        Ok(Self {
            writer: Arc::clone(&shared),
            reader: shared,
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

    /// Returns the database's current SQLite `PRAGMA user_version` schema revision.
    pub fn schema_version(&self) -> Result<u32, LedgerError> {
        let conn = self.lock_reader()?;
        let raw: i64 = conn.pragma_query_value(None, "user_version", |row| row.get(0))?;
        Ok(u32::try_from(raw).unwrap_or(0))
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
    /// - `older_than_days = None`: deletes ALL turns from the ledger (preserving user `memories`).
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
                let mut conn = self.lock_writer()?;
                let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                let deleted = tx.execute("DELETE FROM turns", [])?;
                let fts_deleted = tx.execute("DELETE FROM turns_fts", [])?;
                tx.execute(
                    "DELETE FROM fts_rowid_map WHERE table_name = ?1",
                    params![FTS_MAP_TABLE_TURNS],
                )?;
                let emb_deleted =
                    tx.execute("DELETE FROM memory_embeddings WHERE kind = 'turn'", [])?;
                tx.commit()?;
                if deleted > 0 || fts_deleted > 0 || emb_deleted > 0 {
                    scrub_and_compact_after_delete(&conn, self.path.is_some());
                }
                Ok(deleted)
            }
        }
    }

    /// Deletes turns strictly older than `now - days` using RFC3339 timestamp parsing
    /// and prunes matching rows from `turns_fts` (by indexed `rowid`, never O(N^2) scanning)
    /// and `memory_embeddings`.
    pub fn purge_older_than_at(&self, days: u32, now: DateTime<Utc>) -> Result<usize, LedgerError> {
        let cutoff = chrono::Duration::try_days(i64::from(days))
            .and_then(|d| now.checked_sub_signed(d))
            .ok_or_else(|| {
                LedgerError::InvalidInput(format!(
                    "older_than_days value {days} is out of representable date range"
                ))
            })?;
        let cutoff_str = cutoff.to_rfc3339();

        let mut conn = self.lock_writer()?;
        let expired_ids: Vec<String> = {
            let mut stmt = conn.prepare("SELECT id, ts_utc FROM turns")?;
            let rows =
                stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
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

        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut deleted = 0usize;
        {
            let mut del_stmt = tx.prepare("DELETE FROM turns WHERE id = ?1")?;
            let mut lookup_map = tx.prepare(
                "SELECT fts_rowid FROM fts_rowid_map WHERE table_name = ?1 AND item_id = ?2",
            )?;
            let mut del_fts_rowid =
                tx.prepare("DELETE FROM turns_fts WHERE rowid = ?1 AND id = ?2")?;
            let mut del_map =
                tx.prepare("DELETE FROM fts_rowid_map WHERE table_name = ?1 AND item_id = ?2")?;
            let mut del_emb_stmt =
                tx.prepare("DELETE FROM memory_embeddings WHERE kind = 'turn' AND item_id = ?1")?;
            let mut unmapped_ids: HashSet<&str> = HashSet::new();
            for id in &expired_ids {
                deleted += del_stmt.execute(params![id])?;
                let mapped_rowid: Option<i64> = lookup_map
                    .query_row(params![FTS_MAP_TABLE_TURNS, id], |r| r.get(0))
                    .optional()?;
                if let Some(fts_rowid) = mapped_rowid {
                    let removed = del_fts_rowid.execute(params![fts_rowid, id])?;
                    del_map.execute(params![FTS_MAP_TABLE_TURNS, id])?;
                    if removed == 0 {
                        unmapped_ids.insert(id.as_str());
                    }
                } else {
                    unmapped_ids.insert(id.as_str());
                }
                del_emb_stmt.execute(params![id])?;
            }
            // Single-pass O(N) fallback ONLY if any deleted turn had no rowid mapping
            // (e.g. direct external SQLite writes to `turns_fts`), never O(N^2).
            if !unmapped_ids.is_empty() {
                let fallback_rows: Vec<(i64, String)> = {
                    let mut scan = tx.prepare("SELECT rowid, id FROM turns_fts")?;
                    let rows =
                        scan.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))?;
                    let mut out = Vec::new();
                    for row in rows {
                        let (rid, fid) = row?;
                        if unmapped_ids.contains(fid.as_str()) {
                            out.push((rid, fid));
                        }
                    }
                    out
                };
                for (rid, fid) in fallback_rows {
                    del_fts_rowid.execute(params![rid, fid])?;
                }
            }
        }
        tx.commit()?;

        if deleted > 0 {
            scrub_and_compact_after_delete(&conn, self.path.is_some());
        }
        Ok(deleted)
    }
}

/// A structured memory search must not turn an empty or sanitized query into
/// list-all. Restrict this input to one line, as in the desktop search box.
pub fn valid_memory_search(query: &str) -> bool {
    !query.trim().is_empty()
        && query.chars().count() <= 400
        && !query.chars().any(char::is_control)
        && !sanitize_ledger_text(query, MAX_MEMORY_CONTENT_CHARS).is_empty()
}

pub(super) fn sanitize_ledger_text(input: &str, max_chars: usize) -> String {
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

pub(super) fn ts_is_at_or_after(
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
