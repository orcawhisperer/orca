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
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;
use tracing::warn;
use uuid::Uuid;

use crate::embed::{
    content_hash_hex, dot_f32_f16_le, encode_f16_le, rrf_fuse, EmbedError, EmbeddingBackend,
    RRF_DEFAULT_K,
};
pub use crate::types::TurnCacheUsage;
use crate::types::{LedgerStats, RiskClass, RouteKind, ToolResult, TriggerMode, TurnRecord};

/// Locked training dataset JSONL schema version (`schema_version: 1`).
pub const TRAINING_SCHEMA_VERSION: u32 = 1;

/// Current SQLite `PRAGMA user_version` schema revision for `ledger.db`.
///
/// Bump this constant whenever introducing a new column migration or one-shot FTS/index backfill
/// so already-migrated databases skip redundant `PRAGMA table_info` / `ALTER TABLE` and full-table
/// FTS reconciliation scans on startup.
pub const LEDGER_SCHEMA_VERSION: u32 = 1;

/// Maximum number of personal memories stored in the `memories` table.
pub const MAX_STORED_MEMORIES: usize = 200;

/// Maximum Unicode scalar characters permitted in a single memory `content` field.
pub const MAX_MEMORY_CONTENT_CHARS: usize = 400;

/// Maximum Unicode scalar characters permitted in a memory `category` field.
pub const MAX_MEMORY_CATEGORY_CHARS: usize = 32;

/// Default category applied when a caller supplies an empty memory category.
pub const DEFAULT_MEMORY_CATEGORY: &str = "general";

/// Maximum number of entities stored in the temporal OS entity graph (`entities` table).
pub const MAX_STORED_ENTITIES: usize = 1000;

/// Maximum direct project subdirectories synced per [`Ledger::sync_work_project_entities`] scan.
pub const MAX_WORK_SCAN_PROJECTS: usize = 200;

/// Maximum raw directory entries inspected during a single `sync_work_project_entities` pass.
const MAX_WORK_SCAN_DIR_ENTRIES: usize = 2000;

/// Maximum Unicode scalar characters for episodic turn transcript/reply excerpts.
pub const MAX_EPISODIC_EXCERPT_CHARS: usize = 200;

/// Valid `memory_embeddings.kind` discriminator for personal memories.
pub const MEMORY_EMBED_KIND_MEMORY: &str = "memory";
/// Valid `memory_embeddings.kind` discriminator for substantive episodic turns.
pub const MEMORY_EMBED_KIND_TURN: &str = "turn";
/// Minimum cosine similarity required for semantic candidates in hybrid RRF recall.
pub const HYBRID_SEMANTIC_MIN_SCORE: f32 = 0.62;
/// Stricter minimum cosine similarity for semantic-only candidates when lexical hits exist.
const HYBRID_SEMANTIC_ONLY_WITH_LEXICAL_MIN_SCORE: f32 = 0.66;
/// Maximum drop from the top semantic hit for semantic-only candidates when lexical hits exist.
const HYBRID_SEMANTIC_WITH_LEXICAL_TOP_MARGIN: f32 = 0.08;
/// Maximum drop from the top semantic hit when lexical search returned zero hits.
const HYBRID_SEMANTIC_ONLY_TOP_MARGIN: f32 = 0.10;
/// Minimum scored corpus size before applying corpus median-lift gating.
pub const HYBRID_SEMANTIC_MEDIAN_LIFT_MIN_CORPUS: usize = 12;
/// Cosine similarity threshold at or above which semantic candidates bypass corpus median-lift
/// gating, preserving homogeneous high-confidence corpora.
pub const HYBRID_SEMANTIC_MEDIAN_LIFT_HIGH_CONFIDENCE: f32 = 0.72;
/// Minimum cosine lift above the corpus median (`p50`) required for mid-band semantic candidates
/// (`< HYBRID_SEMANTIC_MEDIAN_LIFT_HIGH_CONFIDENCE`) when at least
/// [`HYBRID_SEMANTIC_MEDIAN_LIFT_MIN_CORPUS`] vectors were scored.
pub const HYBRID_SEMANTIC_MIN_MEDIAN_LIFT: f32 = 0.11;
/// Maximum Unicode scalar characters taken from each episodic turn field when embedding.
const MAX_TURN_EMBED_FIELD_CHARS: usize = 800;
/// Entity count watermark at which `sync_work_project_entities` proactively prunes orphaned
/// inactive entities (zero active edges, at least one closed historical edge).
const ENTITY_PRUNE_WATERMARK: usize = (MAX_STORED_ENTITIES * 9) / 10;
/// Table discriminator in `fts_rowid_map` for `memories_fts`.
const FTS_MAP_TABLE_MEMORIES: &str = "memories";
/// Table discriminator in `fts_rowid_map` for `turns_fts`.
const FTS_MAP_TABLE_TURNS: &str = "turns";

/// Maximum Unicode scalar characters for entity/edge fields.
const MAX_ENTITY_KIND_CHARS: usize = 48;
const MAX_ENTITY_NAME_CHARS: usize = 160;
const MAX_ENTITY_KEY_CHARS: usize = 200;
const MAX_ENTITY_METADATA_CHARS: usize = 1024;
const MAX_EDGE_REL_CHARS: usize = 64;
const MAX_EDGE_SOURCE_CHARS: usize = 64;

/// Minimum occurrences of a normalized non-T0 phrase to qualify as a reflex promotion candidate.
pub const REFLEX_CANDIDATE_MIN_COUNT: u64 = 3;

/// Valid `kind` values recorded in the `api_usage` table.
pub const API_USAGE_KIND_BRAIN: &str = "brain";
pub const API_USAGE_KIND_GEMINI_FLASH: &str = "gemini_flash";
pub const API_USAGE_KIND_GEMINI_DECISION: &str = "gemini_decision";
pub const API_USAGE_KIND_WEB_SEARCH: &str = "web_search";
pub const API_USAGE_KIND_SCREEN_INSPECT: &str = "screen_inspect";
pub const API_USAGE_KIND_CRASH_TRIAGE: &str = "crash_triage";

pub const VALID_API_USAGE_KINDS: &[&str] = &[
    API_USAGE_KIND_BRAIN,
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
  decision_ms            INTEGER,

  -- Explicit FTS5/episodic opt-out flag (e.g. untrusted/tainted turns)
  fts_excluded           INTEGER NOT NULL DEFAULT 0,

  -- Multi-provider prompt caching & native web search billing telemetry
  cache_read_tokens      INTEGER,
  cache_creation_tokens  INTEGER,
  web_search_requests    INTEGER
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

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
  id UNINDEXED,
  category,
  content,
  tokenize='unicode61'
);

CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
  id UNINDEXED,
  transcript_raw,
  reply_text,
  tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS fts_rowid_map (
  table_name TEXT NOT NULL,
  item_id    TEXT NOT NULL,
  fts_rowid  INTEGER NOT NULL,
  PRIMARY KEY (table_name, item_id)
);

CREATE TABLE IF NOT EXISTS entities (
  id             TEXT PRIMARY KEY,
  kind           TEXT NOT NULL,
  name           TEXT NOT NULL,
  canonical_key  TEXT NOT NULL UNIQUE,
  metadata_json  TEXT NOT NULL,
  updated_ts_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_entities_kind ON entities(kind);

CREATE TABLE IF NOT EXISTS edges (
  id             TEXT PRIMARY KEY,
  src_id         TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
  rel            TEXT NOT NULL,
  dst_id         TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
  weight         REAL NOT NULL DEFAULT 1.0,
  source         TEXT NOT NULL,
  valid_from     TEXT NOT NULL,
  valid_to       TEXT
);

CREATE INDEX IF NOT EXISTS idx_edges_src_rel ON edges(src_id, rel);
CREATE INDEX IF NOT EXISTS idx_edges_dst_id ON edges(dst_id);

CREATE TABLE IF NOT EXISTS memory_embeddings (
  kind           TEXT NOT NULL,
  item_id        TEXT NOT NULL,
  model_ver      TEXT NOT NULL,
  dims           INTEGER NOT NULL,
  vec_f16        BLOB NOT NULL,
  content_hash   TEXT NOT NULL,
  updated_ts_utc TEXT NOT NULL,
  PRIMARY KEY (kind, item_id)
);

CREATE INDEX IF NOT EXISTS idx_memory_embeddings_kind_ver
  ON memory_embeddings(kind, model_ver);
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
    (
        "fts_excluded",
        "ALTER TABLE turns ADD COLUMN fts_excluded INTEGER NOT NULL DEFAULT 0",
    ),
    (
        "cache_read_tokens",
        "ALTER TABLE turns ADD COLUMN cache_read_tokens INTEGER",
    ),
    (
        "cache_creation_tokens",
        "ALTER TABLE turns ADD COLUMN cache_creation_tokens INTEGER",
    ),
    (
        "web_search_requests",
        "ALTER TABLE turns ADD COLUMN web_search_requests INTEGER",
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
///
/// File-backed handles maintain a dedicated concurrent WAL reader connection
/// (`PRAGMA query_only = ON`) alongside the writer connection so pure read queries
/// (`stats`, `tail`, `all_turns`, `list_memories`, `search_*`, `query_usage_snapshot*`,
/// `export_*`, entity graph reads) never stall behind turn writes, `sync_embeddings`,
/// `prune_retention`, or `VACUUM`. In-memory handles share a single connection between
/// `writer` and `reader`.
#[derive(Clone)]
pub struct Ledger {
    writer: Arc<Mutex<Connection>>,
    reader: Arc<Mutex<Connection>>,
    path: Option<PathBuf>,
    retention_days: u32,
    privacy_mode: bool,
    last_pruned: Arc<Mutex<Option<Instant>>>,
}

impl Ledger {
    fn lock_writer(&self) -> Result<std::sync::MutexGuard<'_, Connection>, LedgerError> {
        self.writer.lock().map_err(|_| LedgerError::LockPoisoned)
    }

    fn lock_reader(&self) -> Result<std::sync::MutexGuard<'_, Connection>, LedgerError> {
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

    /// Inserts a completed `TurnRecord` into the `turns` table (and indexes substantive
    /// non-T0, non-redacted, non-tainted turns in `turns_fts` inside the same transaction).
    pub fn insert_turn(&self, rec: &TurnRecord) -> Result<(), LedgerError> {
        self.insert_turn_with_fts_opt(rec, true)
    }

    /// Inserts a completed `TurnRecord` into the `turns` table with an explicit `index_in_fts`
    /// toggle (callers may pass `false` to exclude untrusted/tainted turns from `turns_fts` and
    /// `memory_embeddings`; tainted tool calls are also deterministically excluded regardless of
    /// `index_in_fts`).
    pub fn insert_turn_with_fts_opt(
        &self,
        rec: &TurnRecord,
        index_in_fts: bool,
    ) -> Result<(), LedgerError> {
        self.insert_turn_with_cache(rec, index_in_fts, TurnCacheUsage::default())
    }

    /// Inserts a completed `TurnRecord` along with optional multi-provider prompt-caching and
    /// native web-search billing telemetry into the `turns` table in a single transaction.
    pub fn insert_turn_with_cache(
        &self,
        rec: &TurnRecord,
        index_in_fts: bool,
        cache: TurnCacheUsage,
    ) -> Result<(), LedgerError> {
        let open_apps_json = serde_json::to_string(&rec.open_apps)?;
        let tool_calls_json = serde_json::to_string(&rec.tool_calls)?;
        let route_str = rec.route.as_str();
        let should_index = index_in_fts
            && should_index_turn_in_fts(
                route_str.as_ref(),
                &rec.transcript_raw,
                rec.reply_text.as_deref(),
                rec.error_text.as_deref(),
                &rec.tool_calls,
            );
        let fts_excluded = i32::from(!index_in_fts);
        let cache_read_tokens = cache.cache_read_tokens.map(|v| v.max(0));
        let cache_creation_tokens = cache.cache_creation_tokens.map(|v| v.max(0));
        let web_search_requests = cache.web_search_requests.map(i64::from);

        let mut conn = self.lock_writer()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            r#"
            INSERT INTO turns (
                id, ts_utc, session_id,
                trigger_mode, wake_score, transcript_raw, audio_duration_ms,
                active_window_class, active_window_title, active_workspace, open_apps_json,
                route, matched_rule, model_id, thinking_level, prompt_tokens, completion_tokens,
                tool_calls_json, reply_text, error_text,
                latency_asr_ms, latency_route_ms, latency_exec_ms, latency_ttfa_ms, latency_total_ms,
                barge_in_interrupted, user_feedback, correction_note,
                thread_id, discourse_mode, decision_json, decision_ms, fts_excluded,
                cache_read_tokens, cache_creation_tokens, web_search_requests
            ) VALUES (
                ?1, ?2, ?3,
                ?4, ?5, ?6, ?7,
                ?8, ?9, ?10, ?11,
                ?12, ?13, ?14, ?15, ?16, ?17,
                ?18, ?19, ?20,
                ?21, ?22, ?23, ?24, ?25,
                ?26, ?27, ?28,
                ?29, ?30, ?31, ?32, ?33,
                ?34, ?35, ?36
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
                route_str.as_ref(),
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
                fts_excluded,
                cache_read_tokens,
                cache_creation_tokens,
                web_search_requests,
            ],
        )?;
        if should_index {
            tx.execute(
                "INSERT INTO turns_fts (id, transcript_raw, reply_text) VALUES (?1, ?2, ?3)",
                params![
                    rec.id,
                    rec.transcript_raw,
                    rec.reply_text.as_deref().unwrap_or(""),
                ],
            )?;
            let fts_rowid = tx.last_insert_rowid();
            tx.execute(
                "INSERT OR REPLACE INTO fts_rowid_map (table_name, item_id, fts_rowid) VALUES (?1, ?2, ?3)",
                params![FTS_MAP_TABLE_TURNS, rec.id, fts_rowid],
            )?;
        }
        tx.commit()?;
        drop(conn);

        if self.retention_days > 0 {
            let should_prune = {
                let guard = self
                    .last_pruned
                    .lock()
                    .map_err(|_| LedgerError::LockPoisoned)?;
                guard
                    .map(|t| t.elapsed() >= AUTO_PRUNE_INTERVAL)
                    .unwrap_or(true)
            };
            if should_prune {
                if let Err(err) = self.prune_retention(self.retention_days) {
                    warn!(error = %err, "opportunistic ledger retention prune failed");
                } else {
                    let mut guard = self
                        .last_pruned
                        .lock()
                        .map_err(|_| LedgerError::LockPoisoned)?;
                    *guard = Some(Instant::now());
                }
            }
        }

        Ok(())
    }

    /// Updates prompt-caching and native web-search billing counters on an already-inserted turn.
    /// Returns `Ok(true)` if the turn row existed and was updated, or `Ok(false)` otherwise.
    pub fn record_turn_cache_usage(
        &self,
        turn_id: &str,
        cache_read_tokens: Option<i64>,
        cache_creation_tokens: Option<i64>,
        web_search_requests: Option<u32>,
    ) -> Result<bool, LedgerError> {
        let conn = self.lock_writer()?;
        let updated = conn.execute(
            r#"
            UPDATE turns
            SET cache_read_tokens = ?1,
                cache_creation_tokens = ?2,
                web_search_requests = ?3
            WHERE id = ?4
            "#,
            params![
                cache_read_tokens.map(|v| v.max(0)),
                cache_creation_tokens.map(|v| v.max(0)),
                web_search_requests.map(i64::from),
                turn_id,
            ],
        )?;
        Ok(updated > 0)
    }

    /// Returns stored prompt-caching and native web-search counters for `turn_id`, if present.
    pub fn get_turn_cache_usage(
        &self,
        turn_id: &str,
    ) -> Result<Option<TurnCacheUsage>, LedgerError> {
        let conn = self.lock_reader()?;
        conn.query_row(
            "SELECT cache_read_tokens, cache_creation_tokens, web_search_requests FROM turns WHERE id = ?1",
            params![turn_id],
            |r| {
                let ws_raw: Option<i64> = r.get(2)?;
                Ok(TurnCacheUsage {
                    cache_read_tokens: r.get(0)?,
                    cache_creation_tokens: r.get(1)?,
                    web_search_requests: ws_raw.map(|v| v.max(0).min(i64::from(u32::MAX)) as u32),
                })
            },
        )
        .optional()
        .map_err(LedgerError::from)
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

    /// Returns the most recent `limit` turns in chronological order (oldest first).
    pub fn tail(&self, limit: usize) -> Result<Vec<TurnRecord>, LedgerError> {
        let conn = self.lock_reader()?;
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
        let conn = self.lock_reader()?;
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
        let mut conn = self.lock_writer()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let updated = tx.execute(
            "UPDATE turns SET user_feedback = ?1, correction_note = ?2 WHERE id = ?3",
            params![feedback, note, id_or_prefix],
        )?;
        if updated > 0 {
            tx.commit()?;
            return Ok(true);
        }

        if id_or_prefix.len() >= 6 {
            let pattern = format!("{id_or_prefix}%");
            let matches: Vec<String> = {
                let mut stmt = tx.prepare("SELECT id FROM turns WHERE id LIKE ?1")?;
                let rows = stmt.query_map(params![pattern], |r| r.get::<_, String>(0))?;
                rows.collect::<Result<_, _>>()?
            };
            if matches.len() == 1 {
                tx.execute(
                    "UPDATE turns SET user_feedback = ?1, correction_note = ?2 WHERE id = ?3",
                    params![feedback, note, &matches[0]],
                )?;
                tx.commit()?;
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
        let conn = self.lock_reader()?;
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
                "brain" | "gemini_flash" => stats.gemini_turns += 1,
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
        let cutoff = opts.since_days.and_then(|days| {
            chrono::Duration::try_days(i64::from(days)).and_then(|d| now.checked_sub_signed(d))
        });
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
    /// Valid `kind` values: `"brain"`, `"gemini_flash"`, `"gemini_decision"`, `"web_search"`,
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

        let conn = self.lock_writer()?;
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
        let conn = self.lock_reader()?;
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

        let raw_cat =
            sanitize_ledger_text(category, MAX_MEMORY_CATEGORY_CHARS).to_ascii_lowercase();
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
        let mut conn = self.lock_writer()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let existing_all = fetch_all_memories_ordered(&tx)?;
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
            tx.execute(
                "UPDATE memories SET updated_ts_utc = ?1, category = ?2, content = ?3, pinned = ?4 WHERE id = ?5",
                params![
                    now_ts,
                    next_category,
                    clean_content,
                    i32::from(next_pinned),
                    existing.id,
                ],
            )?;
            delete_memory_fts_row_tx(&tx, &existing.id)?;
            tx.execute(
                "INSERT INTO memories_fts (id, category, content) VALUES (?1, ?2, ?3)",
                params![existing.id, next_category, clean_content],
            )?;
            let fts_rowid = tx.last_insert_rowid();
            tx.execute(
                "INSERT OR REPLACE INTO fts_rowid_map (table_name, item_id, fts_rowid) VALUES (?1, ?2, ?3)",
                params![FTS_MAP_TABLE_MEMORIES, existing.id, fts_rowid],
            )?;
            tx.commit()?;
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
        tx.execute(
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
        tx.execute(
            "INSERT INTO memories_fts (id, category, content) VALUES (?1, ?2, ?3)",
            params![item.id, item.category, item.content],
        )?;
        let fts_rowid = tx.last_insert_rowid();
        tx.execute(
            "INSERT OR REPLACE INTO fts_rowid_map (table_name, item_id, fts_rowid) VALUES (?1, ?2, ?3)",
            params![FTS_MAP_TABLE_MEMORIES, item.id, fts_rowid],
        )?;
        tx.commit()?;
        Ok(item)
    }

    /// Lists stored personal memories ordered pinned-first, then newest-updated first.
    pub fn list_memories(&self, limit: usize) -> Result<Vec<MemoryItem>, LedgerError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.lock_reader()?;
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

        let conn = self.lock_reader()?;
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

    /// Hybrid FTS5 BM25 + pinned/recency-ranked search over `memories_fts`, falling back cleanly
    /// to case-insensitive substring matching when FTS5 yields 0 hits or the query contains
    /// short or symbolic tokens.
    pub fn search_memories_ranked(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<MemoryItem>, LedgerError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let clean_query = sanitize_ledger_text(query, MAX_MEMORY_CONTENT_CHARS);
        if clean_query.is_empty() {
            return self.list_memories(limit);
        }

        let now = Utc::now();
        let all_tokens = extract_fts_tokens(&clean_query);
        let content_tokens: Vec<String> = all_tokens
            .iter()
            .filter(|t| !is_fts_stopword(t.as_str()))
            .cloned()
            .collect();
        let query_tokens: &[String] = if content_tokens.is_empty() {
            &all_tokens
        } else {
            &content_tokens
        };
        let has_short_or_symbolic = query_has_short_or_symbolic_token(&clean_query);
        let fetch_limit = (limit.saturating_mul(4)).max(24) as i64;

        let conn = self.lock_reader()?;
        let mut candidates: HashMap<String, (f64, MemoryItem)> = HashMap::new();

        let run_fts = |fts_expr: &str,
                       and_bonus: f64,
                       out: &mut HashMap<String, (f64, MemoryItem)>|
         -> Result<(), LedgerError> {
            let mut stmt = conn.prepare(
                r#"
                SELECT m.id, m.ts_utc, m.updated_ts_utc, m.category, m.content, m.pinned,
                       bm25(memories_fts, 0.0, 1.5, 1.0) AS rank
                FROM memories_fts
                JOIN memories m ON m.id = memories_fts.id
                WHERE memories_fts MATCH ?1
                ORDER BY rank ASC, m.pinned DESC, m.updated_ts_utc DESC
                LIMIT ?2
                "#,
            )?;
            let rows = stmt.query_map(params![fts_expr, fetch_limit], |r| {
                Ok((row_to_memory_item(r)?, r.get::<_, f64>(6)?))
            })?;
            for row in rows {
                let (item, rank) = row?;
                // SQLite FTS5 `bm25()` returns negative scores where more negative = stronger match.
                let bm25_mag = (-rank).clamp(0.0, 50.0);
                let pin_boost = if item.pinned { 0.75 } else { 0.0 };
                let recency = recency_boost_from_ts(&item.updated_ts_utc, now, 30.0);
                let score = 4.0 + bm25_mag + and_bonus + pin_boost + recency;
                out.entry(item.id.clone())
                    .and_modify(|(prev_score, _)| {
                        if score > *prev_score {
                            *prev_score = score;
                        }
                    })
                    .or_insert((score, item));
            }
            Ok(())
        };

        if let Some(and_q) = build_safe_fts5_match(query_tokens, false) {
            run_fts(&and_q, 2.0, &mut candidates)?;
        }
        if candidates.len() < limit && query_tokens.len() > 1 {
            if let Some(or_q) = build_safe_fts5_match(query_tokens, true) {
                run_fts(&or_q, 0.0, &mut candidates)?;
            }
        }

        if candidates.is_empty() || has_short_or_symbolic {
            let needle = clean_query.to_lowercase();
            let all = fetch_all_memories_ordered(&conn)?;
            for item in all {
                if item.category.to_lowercase().contains(&needle)
                    || item.content.to_lowercase().contains(&needle)
                {
                    let pin_boost = if item.pinned { 0.75 } else { 0.0 };
                    let recency = recency_boost_from_ts(&item.updated_ts_utc, now, 30.0);
                    let fallback_score = 1.0 + pin_boost + recency;
                    candidates
                        .entry(item.id.clone())
                        .and_modify(|(prev_score, _)| {
                            *prev_score += 0.5;
                        })
                        .or_insert((fallback_score, item));
                }
            }
        }

        let mut ranked: Vec<(f64, MemoryItem)> = candidates.into_values().collect();
        ranked.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.pinned.cmp(&a.1.pinned))
                .then_with(|| b.1.updated_ts_utc.cmp(&a.1.updated_ts_utc))
                .then_with(|| a.1.id.cmp(&b.1.id))
        });

        Ok(ranked
            .into_iter()
            .take(limit)
            .map(|(_, item)| item)
            .collect())
    }

    /// Searches substantive non-T0 past turns via `turns_fts` (BM25 + recency), returning
    /// bounded excerpts (`<= 200` chars each), skipping `[REDACTED]` rows, and returning empty
    /// cleanly on empty queries.
    pub fn search_past_turns(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<EpisodicTurnHit>, LedgerError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let clean_query = sanitize_ledger_text(query, MAX_MEMORY_CONTENT_CHARS);
        if clean_query.is_empty() {
            return Ok(Vec::new());
        }

        let all_tokens = extract_fts_tokens(&clean_query);
        let content_tokens: Vec<String> = all_tokens
            .iter()
            .filter(|t| !is_fts_stopword(t.as_str()))
            .cloned()
            .collect();
        let query_tokens: &[String] = if content_tokens.is_empty() {
            &all_tokens
        } else {
            &content_tokens
        };
        if query_tokens.is_empty() {
            return Ok(Vec::new());
        }

        let now = Utc::now();
        let fetch_limit = (limit.saturating_mul(4)).max(24) as i64;
        let conn = self.lock_reader()?;
        let mut candidates: HashMap<String, (f64, EpisodicTurnHit)> = HashMap::new();

        let run_fts = |fts_expr: &str,
                       and_bonus: f64,
                       out: &mut HashMap<String, (f64, EpisodicTurnHit)>|
         -> Result<(), LedgerError> {
            let mut stmt = conn.prepare(
                r#"
                SELECT t.id, t.ts_utc, t.route, t.transcript_raw, COALESCE(t.reply_text, ''),
                       t.error_text, t.tool_calls_json, COALESCE(t.fts_excluded, 0),
                       bm25(turns_fts, 0.0, 1.5, 1.0) AS rank
                FROM turns_fts
                JOIN turns t ON t.id = turns_fts.id
                WHERE turns_fts MATCH ?1
                  AND t.route IN ('brain', 'gemini_flash')
                  AND COALESCE(t.fts_excluded, 0) = 0
                ORDER BY rank ASC, t.ts_utc DESC
                LIMIT ?2
                "#,
            )?;
            let rows = stmt.query_map(params![fts_expr, fetch_limit], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, Option<String>>(5)?,
                    r.get::<_, String>(6)?,
                    r.get::<_, i32>(7)?,
                    r.get::<_, f64>(8)?,
                ))
            })?;

            for row in rows {
                let (
                    id,
                    ts_utc,
                    route,
                    transcript_raw,
                    reply_raw,
                    error_text,
                    tool_calls_json,
                    fts_excluded,
                    rank,
                ) = row?;
                if !should_index_turn_json(
                    &route,
                    &transcript_raw,
                    Some(&reply_raw),
                    error_text.as_deref(),
                    &tool_calls_json,
                    fts_excluded != 0,
                ) {
                    continue;
                }
                let bm25_mag = (-rank).clamp(0.0, 50.0);
                let recency = recency_boost_from_ts(&ts_utc, now, 14.0);
                let score = bm25_mag + and_bonus + recency;
                let hit = EpisodicTurnHit {
                    id: id.clone(),
                    ts_utc,
                    route,
                    transcript: truncate_excerpt(&transcript_raw, MAX_EPISODIC_EXCERPT_CHARS),
                    reply: truncate_excerpt(&reply_raw, MAX_EPISODIC_EXCERPT_CHARS),
                };
                out.entry(id)
                    .and_modify(|(prev_score, _)| {
                        if score > *prev_score {
                            *prev_score = score;
                        }
                    })
                    .or_insert((score, hit));
            }
            Ok(())
        };

        if let Some(and_q) = build_safe_fts5_match(query_tokens, false) {
            run_fts(&and_q, 2.0, &mut candidates)?;
        }
        if candidates.len() < limit && query_tokens.len() > 1 {
            if let Some(or_q) = build_safe_fts5_match(query_tokens, true) {
                run_fts(&or_q, 0.0, &mut candidates)?;
            }
        }

        let mut ranked: Vec<(f64, EpisodicTurnHit)> = candidates.into_values().collect();
        ranked.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.ts_utc.cmp(&a.1.ts_utc))
                .then_with(|| a.1.id.cmp(&b.1.id))
        });

        Ok(ranked.into_iter().take(limit).map(|(_, h)| h).collect())
    }

    /// Upserts a single `f16`-encoded dense embedding vector into `memory_embeddings`.
    ///
    /// Validates `kind` (`"memory"` or `"turn"`), non-empty `item_id` / `model_ver` /
    /// `content_hash`, and a non-empty finite `vec`.
    pub fn upsert_memory_embedding(
        &self,
        kind: &str,
        item_id: &str,
        model_ver: &str,
        vec: &[f32],
        content_hash: &str,
    ) -> Result<(), LedgerError> {
        if kind != MEMORY_EMBED_KIND_MEMORY && kind != MEMORY_EMBED_KIND_TURN {
            return Err(LedgerError::InvalidInput(format!(
                "invalid memory embedding kind '{kind}' (expected 'memory' or 'turn')"
            )));
        }
        let clean_item_id = item_id.trim();
        if clean_item_id.is_empty() {
            return Err(LedgerError::InvalidInput(
                "memory embedding item_id cannot be empty".to_string(),
            ));
        }
        let clean_model_ver = model_ver.trim();
        if clean_model_ver.is_empty() {
            return Err(LedgerError::InvalidInput(
                "memory embedding model_ver cannot be empty".to_string(),
            ));
        }
        let clean_hash = content_hash.trim();
        if clean_hash.is_empty() {
            return Err(LedgerError::InvalidInput(
                "memory embedding content_hash cannot be empty".to_string(),
            ));
        }
        if vec.is_empty() {
            return Err(LedgerError::InvalidInput(
                "memory embedding vector cannot be empty".to_string(),
            ));
        }
        if !vec.iter().all(|v| v.is_finite()) {
            return Err(LedgerError::InvalidInput(
                "memory embedding vector contains non-finite values".to_string(),
            ));
        }

        let vec_f16 = encode_f16_le(vec);
        let dims = vec.len() as i64;
        let updated_ts_utc = Utc::now().to_rfc3339();

        let conn = self.lock_writer()?;
        conn.execute(
            r#"
            INSERT INTO memory_embeddings (
                kind, item_id, model_ver, dims, vec_f16, content_hash, updated_ts_utc
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
            ON CONFLICT(kind, item_id) DO UPDATE SET
                model_ver = excluded.model_ver,
                dims = excluded.dims,
                vec_f16 = excluded.vec_f16,
                content_hash = excluded.content_hash,
                updated_ts_utc = excluded.updated_ts_utc
            "#,
            params![
                kind,
                clean_item_id,
                clean_model_ver,
                dims,
                vec_f16,
                clean_hash,
                updated_ts_utc,
            ],
        )?;
        Ok(())
    }

    /// Returns the total number of cached vector rows currently stored in `memory_embeddings`.
    pub fn embedded_memory_count(&self) -> Result<usize, LedgerError> {
        let conn = self.lock_reader()?;
        let count: i64 =
            conn.query_row("SELECT COUNT(*) FROM memory_embeddings", [], |r| r.get(0))?;
        Ok(count.max(0) as usize)
    }

    /// Incrementally backfills and prunes `f16` vector embeddings for personal `memories` and
    /// substantive non-private `turns_fts` rows without EVER holding the SQLite connection mutex
    /// during [`EmbeddingBackend::embed_document`] inference.
    ///
    /// - Enforces `max_embedded_items` prioritizing pinned memories -> recent memories -> recent turns.
    /// - Skips rows whose `model_ver` and SHA-256 `content_hash` already match.
    /// - Processes at most `batch_limit` new/changed items per call (`0` = unlimited).
    /// - Re-verifies parent existence inside Step 4's transaction so concurrent `forget_memory` or
    ///   `purge` operations never leave orphan vectors.
    pub fn sync_embeddings(
        &self,
        embedder: &Arc<dyn EmbeddingBackend>,
        max_embedded_items: usize,
        batch_limit: usize,
    ) -> Result<MemoryEmbedSyncReport, LedgerError> {
        struct EmbedCandidate {
            kind: &'static str,
            item_id: String,
            embed_text: String,
            content_hash: String,
        }

        struct ComputedEmbedding {
            kind: &'static str,
            item_id: String,
            dims: usize,
            vec_f16: Vec<u8>,
            content_hash: String,
        }

        let model_ver = embedder.model_version().to_string();
        let available = embedder.is_available();

        let mut pruned = 0usize;
        let mut skipped_unchanged = 0usize;
        let mut candidates: Vec<EmbedCandidate> = Vec::new();
        let initial_total_vectors: usize;

        // Steps 1 & 2 (brief DB lock — ZERO ONNX calls while locked).
        {
            let mut conn = self.lock_writer()?;

            // Step 1a: prune orphan memory/turn embeddings, invalid kinds, and tainted/excluded turns.
            pruned += conn.execute(
                r#"
                DELETE FROM memory_embeddings
                WHERE (kind != 'memory' AND kind != 'turn')
                   OR (kind = 'memory' AND item_id NOT IN (SELECT id FROM memories))
                   OR (kind = 'turn' AND item_id NOT IN (
                        SELECT f.id
                        FROM turns_fts f
                        JOIN turns t ON t.id = f.id
                        WHERE t.route IN ('brain', 'gemini_flash')
                          AND (t.error_text IS NULL OR TRIM(t.error_text) = '')
                          AND COALESCE(t.fts_excluded, 0) = 0
                   ))
                "#,
                [],
            )?;
            let tainted_embedded_turns: Vec<String> = {
                let mut stmt = conn.prepare(
                    r#"
                    SELECT t.id, t.route, t.transcript_raw, COALESCE(t.reply_text, ''),
                           t.error_text, t.tool_calls_json, COALESCE(t.fts_excluded, 0)
                    FROM memory_embeddings me
                    JOIN turns t ON t.id = me.item_id
                    WHERE me.kind = 'turn'
                    "#,
                )?;
                let mut rows = stmt.query([])?;
                let mut bad = Vec::new();
                while let Some(row) = rows.next()? {
                    let id: String = row.get(0)?;
                    let route: String = row.get(1)?;
                    let transcript_raw: String = row.get(2)?;
                    let reply_raw: String = row.get(3)?;
                    let error_text: Option<String> = row.get(4)?;
                    let tool_calls_json: String = row.get(5)?;
                    let fts_excluded: i32 = row.get(6)?;
                    if !should_index_turn_json(
                        &route,
                        &transcript_raw,
                        Some(&reply_raw),
                        error_text.as_deref(),
                        &tool_calls_json,
                        fts_excluded != 0,
                    ) {
                        bad.push(id);
                    }
                }
                bad
            };
            if !tainted_embedded_turns.is_empty() {
                let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                {
                    let mut del = tx.prepare(
                        "DELETE FROM memory_embeddings WHERE kind = 'turn' AND item_id = ?1",
                    )?;
                    for id in &tainted_embedded_turns {
                        pruned += del.execute(params![id])?;
                    }
                }
                tx.commit()?;
            }

            if !available {
                let total_vectors: i64 =
                    conn.query_row("SELECT COUNT(*) FROM memory_embeddings", [], |r| r.get(0))?;
                return Ok(MemoryEmbedSyncReport {
                    memories_embedded: 0,
                    turns_embedded: 0,
                    skipped_unchanged: 0,
                    pruned,
                    total_vectors: total_vectors.max(0) as usize,
                });
            }

            // Step 1b: prune stale model versions.
            pruned += conn.execute(
                "DELETE FROM memory_embeddings WHERE model_ver != ?1",
                params![model_ver],
            )?;

            // Step 2a: collect prioritized eligible items (pinned memories -> recent memories -> recent turns)
            // bounded strictly by `max_embedded_items`.
            let mut eligible: Vec<(&'static str, String, String)> = Vec::new();
            let mut allowed_keys: HashSet<(&'static str, String)> = HashSet::new();

            if max_embedded_items > 0 {
                {
                    let mut stmt = conn.prepare(
                        r#"
                        SELECT id, category, content
                        FROM memories
                        ORDER BY pinned DESC, updated_ts_utc DESC, rowid DESC
                        LIMIT ?1
                        "#,
                    )?;
                    let rows = stmt.query_map(params![max_embedded_items as i64], |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, String>(2)?,
                        ))
                    })?;
                    for row in rows {
                        let (id, category, content) = row?;
                        let embed_text = format_memory_embed_text(&category, &content);
                        if embed_text.is_empty() {
                            continue;
                        }
                        if allowed_keys.insert((MEMORY_EMBED_KIND_MEMORY, id.clone())) {
                            eligible.push((MEMORY_EMBED_KIND_MEMORY, id, embed_text));
                        }
                    }
                }

                let remaining_slots = max_embedded_items.saturating_sub(eligible.len());
                if remaining_slots > 0 {
                    let mut stmt = conn.prepare(
                        r#"
                        SELECT t.id, t.route, t.transcript_raw, COALESCE(t.reply_text, ''),
                               t.error_text, t.tool_calls_json, COALESCE(t.fts_excluded, 0)
                        FROM turns_fts f
                        JOIN turns t ON t.id = f.id
                        WHERE t.route IN ('brain', 'gemini_flash')
                          AND (t.error_text IS NULL OR TRIM(t.error_text) = '')
                          AND COALESCE(t.fts_excluded, 0) = 0
                        ORDER BY t.ts_utc DESC, t.rowid DESC
                        "#,
                    )?;
                    let mut rows = stmt.query([])?;
                    let mut turns_added = 0usize;
                    while turns_added < remaining_slots {
                        let Some(row) = rows.next()? else {
                            break;
                        };
                        let id: String = row.get(0)?;
                        let route: String = row.get(1)?;
                        let transcript_raw: String = row.get(2)?;
                        let reply_raw: String = row.get(3)?;
                        let error_text: Option<String> = row.get(4)?;
                        let tool_calls_json: String = row.get(5)?;
                        let fts_excluded: i32 = row.get(6)?;
                        if !should_index_turn_json(
                            &route,
                            &transcript_raw,
                            Some(&reply_raw),
                            error_text.as_deref(),
                            &tool_calls_json,
                            fts_excluded != 0,
                        ) {
                            continue;
                        }
                        let embed_text = format_turn_embed_text(&transcript_raw, &reply_raw);
                        if embed_text.is_empty() {
                            continue;
                        }
                        if allowed_keys.insert((MEMORY_EMBED_KIND_TURN, id.clone())) {
                            eligible.push((MEMORY_EMBED_KIND_TURN, id, embed_text));
                            turns_added += 1;
                        }
                    }
                }
            }

            // Step 1c: enforce `max_embedded_items` cap and load existing hashes for remaining rows.
            let mut existing_hashes: HashMap<(&'static str, String), String> = HashMap::new();
            let mut over_cap: Vec<(String, String)> = Vec::new();
            {
                let mut stmt = conn.prepare(
                    "SELECT kind, item_id, content_hash FROM memory_embeddings WHERE model_ver = ?1",
                )?;
                let rows = stmt.query_map(params![model_ver], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                    ))
                })?;
                for row in rows {
                    let (kind_raw, item_id, content_hash) = row?;
                    let kind_static = match kind_raw.as_str() {
                        MEMORY_EMBED_KIND_MEMORY => Some(MEMORY_EMBED_KIND_MEMORY),
                        MEMORY_EMBED_KIND_TURN => Some(MEMORY_EMBED_KIND_TURN),
                        _ => None,
                    };
                    match kind_static {
                        Some(ks) if allowed_keys.contains(&(ks, item_id.clone())) => {
                            existing_hashes.insert((ks, item_id), content_hash);
                        }
                        _ => {
                            over_cap.push((kind_raw, item_id));
                        }
                    }
                }
            }

            if !over_cap.is_empty() {
                let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
                {
                    let mut del = tx.prepare(
                        "DELETE FROM memory_embeddings WHERE kind = ?1 AND item_id = ?2",
                    )?;
                    for (kind_raw, item_id) in &over_cap {
                        pruned += del.execute(params![kind_raw, item_id])?;
                    }
                }
                tx.commit()?;
            }

            // Step 2b: diff content hashes and select up to `batch_limit` (`0` = unlimited) candidates.
            for (kind, item_id, embed_text) in eligible {
                let content_hash = content_hash_hex(&embed_text);
                if existing_hashes
                    .get(&(kind, item_id.clone()))
                    .is_some_and(|prev| prev == &content_hash)
                {
                    skipped_unchanged += 1;
                    continue;
                }
                if batch_limit == 0 || candidates.len() < batch_limit {
                    candidates.push(EmbedCandidate {
                        kind,
                        item_id,
                        embed_text,
                        content_hash,
                    });
                }
            }

            let count_i64: i64 =
                conn.query_row("SELECT COUNT(*) FROM memory_embeddings", [], |r| r.get(0))?;
            initial_total_vectors = count_i64.max(0) as usize;
        }
        // DB lock is now dropped!

        if candidates.is_empty() || !embedder.is_available() {
            return Ok(MemoryEmbedSyncReport {
                memories_embedded: 0,
                turns_embedded: 0,
                skipped_unchanged,
                pruned,
                total_vectors: initial_total_vectors,
            });
        }

        // Step 3 (NO DB lock held): run local ONNX/backend embedding inference + f16 encoding.
        let mut computed: Vec<ComputedEmbedding> = Vec::with_capacity(candidates.len());
        for cand in candidates {
            match embedder.embed_document(&cand.embed_text) {
                Ok(vec) => {
                    if vec.is_empty() || !vec.iter().all(|v| v.is_finite()) {
                        warn!(
                            kind = cand.kind,
                            item_id = %cand.item_id,
                            "skipping invalid empty or non-finite embedding vector"
                        );
                        continue;
                    }
                    let dims = vec.len();
                    let vec_f16 = encode_f16_le(&vec);
                    computed.push(ComputedEmbedding {
                        kind: cand.kind,
                        item_id: cand.item_id,
                        dims,
                        vec_f16,
                        content_hash: cand.content_hash,
                    });
                }
                Err(
                    err @ (EmbedError::MissingModel(_)
                    | EmbedError::OrtInit(_)
                    | EmbedError::InvalidVocab(_)),
                ) => {
                    warn!(
                        error = %err,
                        "embedding model unavailable during ledger sync; stopping batch"
                    );
                    break;
                }
                Err(err) => {
                    warn!(
                        kind = cand.kind,
                        item_id = %cand.item_id,
                        error = %err,
                        "failed to embed ledger item; continuing"
                    );
                    if !embedder.is_available() {
                        break;
                    }
                }
            }
        }

        if computed.is_empty() {
            return Ok(MemoryEmbedSyncReport {
                memories_embedded: 0,
                turns_embedded: 0,
                skipped_unchanged,
                pruned,
                total_vectors: initial_total_vectors,
            });
        }

        // Step 4 (brief DB lock): upsert vectors in a single transaction, re-verifying parent rows.
        // Re-read `model_version()` after inference in case lazy model loading discovered non-default dims.
        let final_model_ver = embedder.model_version().to_string();
        let mut memories_embedded = 0usize;
        let mut turns_embedded = 0usize;
        let updated_ts_utc = Utc::now().to_rfc3339();
        let total_vectors: usize;
        {
            let mut conn = self.lock_writer()?;
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            if final_model_ver != model_ver {
                pruned += tx.execute(
                    "DELETE FROM memory_embeddings WHERE model_ver != ?1",
                    params![final_model_ver],
                )?;
            }
            {
                let mut check_mem =
                    tx.prepare("SELECT EXISTS(SELECT 1 FROM memories WHERE id = ?1)")?;
                let mut check_turn = tx.prepare(
                    r#"
                    SELECT EXISTS(
                        SELECT 1
                        FROM turns_fts f
                        JOIN turns t ON t.id = f.id
                        WHERE f.id = ?1
                          AND t.route IN ('brain', 'gemini_flash')
                          AND (t.error_text IS NULL OR TRIM(t.error_text) = '')
                          AND COALESCE(t.fts_excluded, 0) = 0
                    )
                    "#,
                )?;
                let mut upsert_stmt = tx.prepare(
                    r#"
                    INSERT INTO memory_embeddings (
                        kind, item_id, model_ver, dims, vec_f16, content_hash, updated_ts_utc
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                    ON CONFLICT(kind, item_id) DO UPDATE SET
                        model_ver = excluded.model_ver,
                        dims = excluded.dims,
                        vec_f16 = excluded.vec_f16,
                        content_hash = excluded.content_hash,
                        updated_ts_utc = excluded.updated_ts_utc
                    "#,
                )?;

                for item in &computed {
                    let parent_exists: i64 = if item.kind == MEMORY_EMBED_KIND_MEMORY {
                        check_mem.query_row(params![item.item_id], |r| r.get(0))?
                    } else {
                        check_turn.query_row(params![item.item_id], |r| r.get(0))?
                    };
                    if parent_exists == 0 {
                        continue;
                    }
                    upsert_stmt.execute(params![
                        item.kind,
                        item.item_id,
                        final_model_ver,
                        item.dims as i64,
                        item.vec_f16,
                        item.content_hash,
                        updated_ts_utc,
                    ])?;
                    if item.kind == MEMORY_EMBED_KIND_MEMORY {
                        memories_embedded += 1;
                    } else {
                        turns_embedded += 1;
                    }
                }
            }
            tx.commit()?;

            let count_i64: i64 =
                conn.query_row("SELECT COUNT(*) FROM memory_embeddings", [], |r| r.get(0))?;
            total_vectors = count_i64.max(0) as usize;
        }

        Ok(MemoryEmbedSyncReport {
            memories_embedded,
            turns_embedded,
            skipped_unchanged,
            pruned,
            total_vectors,
        })
    }

    /// Hybrid FTS5 BM25 + dense vector Reciprocal Rank Fusion (RRF) search over personal memories.
    ///
    /// Gracefully delegates straight to [`Self::search_memories_ranked`] with ZERO ONNX call when
    /// `embedder` is `None`, unavailable, `query` is blank, or query embedding inference fails.
    pub fn search_memories_hybrid(
        &self,
        query: &str,
        limit: usize,
        embedder: Option<&Arc<dyn EmbeddingBackend>>,
    ) -> Result<Vec<MemoryItem>, LedgerError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let clean_query = sanitize_ledger_text(query, MAX_MEMORY_CONTENT_CHARS);
        let Some(emb) = embedder else {
            return self.search_memories_ranked(query, limit);
        };
        if query.trim().is_empty() || clean_query.is_empty() || !emb.is_available() {
            return self.search_memories_ranked(query, limit);
        }

        // 1. Run expanded lexical FTS5 search (acquires and releases DB lock internally).
        let candidate_limit = limit.saturating_mul(4).clamp(16, 50);
        let lexical_hits = self.search_memories_ranked(query, candidate_limit)?;

        // 2. Embed query strictly OUTSIDE the DB lock.
        let query_vec = match emb.embed_query(&clean_query) {
            Ok(vec) if !vec.is_empty() && vec.iter().all(|v| v.is_finite()) => vec,
            Ok(_) => {
                warn!("query embedder returned empty or non-finite vector; falling back to FTS5");
                return Ok(lexical_hits.into_iter().take(limit).collect());
            }
            Err(err) => {
                warn!(
                    error = %err,
                    "failed to embed query for hybrid memory recall; falling back to FTS5"
                );
                return Ok(lexical_hits.into_iter().take(limit).collect());
            }
        };

        // 3. Brief DB lock: scan semantic embeddings, apply anti-padding thresholds, fuse via RRF, and fetch rows in rank order.
        let lexical_ids: Vec<String> = lexical_hits.iter().map(|m| m.id.clone()).collect();
        let conn = self.lock_reader()?;
        let scan = scan_semantic_embeddings(
            &conn,
            MEMORY_EMBED_KIND_MEMORY,
            emb.model_version(),
            &query_vec,
            HYBRID_SEMANTIC_MIN_SCORE,
            candidate_limit,
        )?;
        let semantic_ids =
            filter_semantic_candidates(scan.scored, &lexical_ids, scan.corpus_median);

        if semantic_ids.is_empty() {
            return Ok(lexical_hits.into_iter().take(limit).collect());
        }

        let fused = rrf_fuse(
            &[(&lexical_ids, 1.0), (&semantic_ids, 1.0)],
            RRF_DEFAULT_K,
            candidate_limit,
        );

        let mut stmt = conn.prepare(
            "SELECT id, ts_utc, updated_ts_utc, category, content, pinned FROM memories WHERE id = ?1",
        )?;
        let mut out = Vec::with_capacity(limit);
        for (id, _score) in fused {
            if out.len() >= limit {
                break;
            }
            if let Some(item) = stmt.query_row(params![id], row_to_memory_item).optional()? {
                out.push(item);
            }
        }
        Ok(out)
    }

    /// Hybrid FTS5 BM25 + dense vector Reciprocal Rank Fusion (RRF) search over substantive past
    /// episodic turns (`turns_fts`).
    ///
    /// Gracefully delegates straight to [`Self::search_past_turns`] with ZERO ONNX call when
    /// `embedder` is `None`, unavailable, `query` is blank, or query embedding inference fails.
    pub fn search_past_turns_hybrid(
        &self,
        query: &str,
        limit: usize,
        embedder: Option<&Arc<dyn EmbeddingBackend>>,
    ) -> Result<Vec<EpisodicTurnHit>, LedgerError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let clean_query = sanitize_ledger_text(query, MAX_MEMORY_CONTENT_CHARS);
        let Some(emb) = embedder else {
            return self.search_past_turns(query, limit);
        };
        if query.trim().is_empty() || clean_query.is_empty() || !emb.is_available() {
            return self.search_past_turns(query, limit);
        }

        // 1. Run expanded lexical FTS5 search (acquires and releases DB lock internally).
        let candidate_limit = limit.saturating_mul(4).clamp(16, 50);
        let lexical_hits = self.search_past_turns(query, candidate_limit)?;

        // 2. Embed query strictly OUTSIDE the DB lock.
        let query_vec = match emb.embed_query(&clean_query) {
            Ok(vec) if !vec.is_empty() && vec.iter().all(|v| v.is_finite()) => vec,
            Ok(_) => {
                warn!("query embedder returned empty or non-finite vector; falling back to FTS5");
                return Ok(lexical_hits.into_iter().take(limit).collect());
            }
            Err(err) => {
                warn!(
                    error = %err,
                    "failed to embed query for hybrid turn recall; falling back to FTS5"
                );
                return Ok(lexical_hits.into_iter().take(limit).collect());
            }
        };

        // 3. Brief DB lock: scan semantic embeddings, apply anti-padding thresholds, fuse via RRF, and fetch rows in rank order.
        let lexical_ids: Vec<String> = lexical_hits.iter().map(|h| h.id.clone()).collect();
        let conn = self.lock_reader()?;
        let scan = scan_semantic_embeddings(
            &conn,
            MEMORY_EMBED_KIND_TURN,
            emb.model_version(),
            &query_vec,
            HYBRID_SEMANTIC_MIN_SCORE,
            candidate_limit,
        )?;
        let semantic_ids =
            filter_semantic_candidates(scan.scored, &lexical_ids, scan.corpus_median);

        if semantic_ids.is_empty() {
            return Ok(lexical_hits.into_iter().take(limit).collect());
        }

        let fused = rrf_fuse(
            &[(&lexical_ids, 1.0), (&semantic_ids, 1.0)],
            RRF_DEFAULT_K,
            candidate_limit,
        );

        let mut stmt = conn.prepare(
            r#"
            SELECT t.id, t.ts_utc, t.route, t.transcript_raw, COALESCE(t.reply_text, ''),
                   t.error_text, t.tool_calls_json, COALESCE(t.fts_excluded, 0)
            FROM turns t
            WHERE t.id = ?1
              AND t.route IN ('brain', 'gemini_flash')
              AND (t.error_text IS NULL OR TRIM(t.error_text) = '')
              AND COALESCE(t.fts_excluded, 0) = 0
            "#,
        )?;
        struct HybridTurnRow {
            turn_id: String,
            ts_utc: String,
            route: String,
            transcript_raw: String,
            reply_raw: String,
            error_text: Option<String>,
            tool_calls_json: String,
            fts_excluded: i32,
        }

        let mut out = Vec::with_capacity(limit);
        for (id, _score) in fused {
            if out.len() >= limit {
                break;
            }
            let row_opt = stmt
                .query_row(params![id], |r| {
                    Ok(HybridTurnRow {
                        turn_id: r.get(0)?,
                        ts_utc: r.get(1)?,
                        route: r.get(2)?,
                        transcript_raw: r.get(3)?,
                        reply_raw: r.get(4)?,
                        error_text: r.get(5)?,
                        tool_calls_json: r.get(6)?,
                        fts_excluded: r.get(7)?,
                    })
                })
                .optional()?;
            if let Some(row) = row_opt {
                if !should_index_turn_json(
                    &row.route,
                    &row.transcript_raw,
                    Some(&row.reply_raw),
                    row.error_text.as_deref(),
                    &row.tool_calls_json,
                    row.fts_excluded != 0,
                ) {
                    continue;
                }
                out.push(EpisodicTurnHit {
                    id: row.turn_id,
                    ts_utc: row.ts_utc,
                    route: row.route,
                    transcript: truncate_excerpt(&row.transcript_raw, MAX_EPISODIC_EXCERPT_CHARS),
                    reply: truncate_excerpt(&row.reply_raw, MAX_EPISODIC_EXCERPT_CHARS),
                });
            }
        }
        Ok(out)
    }

    /// Upserts a node into the deterministic temporal OS entity graph (`entities` table).
    ///
    /// - Strips control/bidi characters, enforces bounded field lengths, validates JSON metadata,
    ///   deduplicates by `canonical_key`, and enforces a hard cap of [`MAX_STORED_ENTITIES`] (`1000`).
    pub fn upsert_entity(
        &self,
        kind: &str,
        name: &str,
        canonical_key: &str,
        metadata_json: &str,
    ) -> Result<EntityNode, LedgerError> {
        let now_ts = Utc::now().to_rfc3339();
        let mut conn = self.lock_writer()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let node = upsert_entity_conn(&tx, kind, name, canonical_key, metadata_json, &now_ts)?;
        tx.commit()?;
        Ok(node)
    }

    /// Upserts a directed temporal relationship edge in the OS entity graph (`edges` table).
    ///
    /// When `supersede_prior == true`, marks any existing active (`valid_to IS NULL`) edges with
    /// the same `(src_id, rel)` pointing to a DIFFERENT `dst_id` as superseded (`valid_to = now`)
    /// without erasing history.
    pub fn upsert_edge(
        &self,
        src_id: &str,
        rel: &str,
        dst_id: &str,
        weight: f64,
        source: &str,
        supersede_prior: bool,
    ) -> Result<EntityEdge, LedgerError> {
        let now_ts = Utc::now().to_rfc3339();
        let mut conn = self.lock_writer()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let edge = upsert_edge_conn(
            &tx,
            &EdgeUpsert {
                src_id,
                rel,
                dst_id,
                weight,
                source,
                supersede_prior,
                now_ts: &now_ts,
            },
        )?;
        tx.commit()?;
        Ok(edge)
    }

    /// Returns active (`valid_to IS NULL`) 1-hop facts from the OS entity graph matching
    /// `query` tokens strictly against meaningful entity names (using leaf basenames for
    /// `directory` entities and ignoring generic metadata/root-prefix tokens) and specific
    /// relation nouns, or top-weighted active facts when `query` is `None` or empty.
    pub fn query_graph_facts(
        &self,
        query: Option<&str>,
        limit: usize,
    ) -> Result<Vec<GraphFact>, LedgerError> {
        if limit == 0 {
            return Ok(Vec::new());
        }

        struct RawEdgeFact {
            fact: GraphFact,
            src_kind: String,
            dst_kind: String,
            weight: f64,
        }

        let conn = self.lock_reader()?;
        let mut stmt = conn.prepare(
            r#"
            SELECT
                s.name, s.kind,
                e.rel,
                d.name, d.kind,
                e.weight, e.source, e.valid_from
            FROM edges e
            JOIN entities s ON s.id = e.src_id
            JOIN entities d ON d.id = e.dst_id
            WHERE e.valid_to IS NULL
            ORDER BY e.weight DESC, e.valid_from DESC, e.id ASC
            "#,
        )?;

        let rows = stmt.query_map([], |r| {
            Ok(RawEdgeFact {
                fact: GraphFact {
                    subject: r.get(0)?,
                    relation: r.get(2)?,
                    object: r.get(3)?,
                    source: r.get(6)?,
                    valid_from: r.get(7)?,
                },
                src_kind: r.get(1)?,
                dst_kind: r.get(4)?,
                weight: r.get(5)?,
            })
        })?;

        let mut all = Vec::new();
        for row in rows {
            all.push(row?);
        }

        let clean_query = query
            .map(|q| sanitize_ledger_text(q, MAX_MEMORY_CONTENT_CHARS))
            .unwrap_or_default();
        if clean_query.is_empty() {
            return Ok(all.into_iter().take(limit).map(|r| r.fact).collect());
        }

        let all_tokens = extract_fts_tokens(&clean_query);
        let content_tokens: Vec<String> = all_tokens
            .iter()
            .filter(|t| !is_fts_stopword(t.as_str()))
            .cloned()
            .collect();
        let match_tokens: &[String] = if content_tokens.is_empty() {
            &all_tokens
        } else {
            &content_tokens
        };
        let needle_lower = clean_query.to_lowercase();

        let mut scored: Vec<(f64, RawEdgeFact)> = Vec::new();
        for row in all {
            // Strip parent directory/root prefixes on `directory` entities so unrelated queries
            // mentioning "work", "home", "dir", or parent paths never match `located_at` edges.
            let subj_matchable = entity_matchable_name(&row.fact.subject, &row.src_kind);
            let obj_matchable = entity_matchable_name(&row.fact.object, &row.dst_kind);
            let subj_l = subj_matchable.to_lowercase();
            let obj_l = obj_matchable.to_lowercase();
            let subj_segs = split_alnum_segments(&subj_l);
            let obj_segs = split_alnum_segments(&obj_l);
            let rel_l = row.fact.relation.to_lowercase();
            let rel_segs: Vec<String> = split_alnum_segments(&rel_l)
                .into_iter()
                .filter(|seg| !is_generic_relation_token(seg.as_str()))
                .collect();

            let mut token_score = 0.0f64;
            if match_tokens.is_empty() {
                if subj_l.contains(&needle_lower) || obj_l.contains(&needle_lower) {
                    token_score += 2.0;
                }
            } else {
                for tok in match_tokens {
                    let tok_s = tok.as_str();
                    let tok_chars = tok_s.chars().count();
                    let best = if subj_l == tok_s || obj_l == tok_s {
                        3.0
                    } else if subj_segs.iter().any(|s| s == tok_s)
                        || obj_segs.iter().any(|s| s == tok_s)
                    {
                        2.5
                    } else if tok_chars >= 3 && (subj_l.contains(tok_s) || obj_l.contains(tok_s)) {
                        2.0
                    } else if rel_segs.iter().any(|s| s == tok_s) {
                        1.5
                    } else {
                        0.0
                    };
                    token_score += best;
                }
            }

            if token_score > 0.0 {
                let total = token_score + row.weight.clamp(0.0, 100.0) * 0.25;
                scored.push((total, row));
            }
        }

        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.weight.total_cmp(&a.1.weight))
                .then_with(|| b.1.fact.valid_from.cmp(&a.1.fact.valid_from))
                .then_with(|| a.1.fact.subject.cmp(&b.1.fact.subject))
                .then_with(|| a.1.fact.relation.cmp(&b.1.fact.relation))
                .then_with(|| a.1.fact.object.cmp(&b.1.fact.object))
        });

        Ok(scored
            .into_iter()
            .take(limit)
            .map(|(_, r)| r.fact)
            .collect())
    }

    /// Deterministically inspects direct child directories (depth 1, `follow_links(false)`,
    /// skipping hidden entries and symlinks, bounded to [`MAX_WORK_SCAN_PROJECTS`]) of `work_dir`,
    /// upserting `project`, normalized `directory` (`~/...` when under `$HOME`), and detected
    /// stack entities (`Cargo.toml` -> `rust`, `package.json` -> `node`,
    /// `pyproject.toml` -> `python`, `go.mod` -> `go`, `CMakeLists.txt` -> `cpp`) with
    /// `located_at` and `uses_stack` edges atomically per project.
    pub fn sync_work_project_entities(&self, work_dir: &Path) -> Result<usize, LedgerError> {
        const STACK_MARKERS: &[(&str, &str)] = &[
            ("Cargo.toml", "rust"),
            ("package.json", "node"),
            ("pyproject.toml", "python"),
            ("go.mod", "go"),
            ("CMakeLists.txt", "cpp"),
        ];

        let root_meta = match fs::symlink_metadata(work_dir) {
            Ok(meta) => meta,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(0),
            Err(err) => return Err(LedgerError::Io(err)),
        };
        if root_meta.file_type().is_symlink() || !root_meta.is_dir() {
            return Ok(0);
        }

        let root_display = format_graph_display_path(work_dir);
        let mut projects: Vec<(String, String, Vec<&'static str>)> = Vec::new();
        let mut scan_truncated = false;
        for (scanned_entries, entry_res) in fs::read_dir(work_dir)?.enumerate() {
            if scanned_entries >= MAX_WORK_SCAN_DIR_ENTRIES {
                scan_truncated = true;
                break;
            }
            let Ok(entry) = entry_res else {
                continue;
            };
            let os_name = entry.file_name();
            let Some(dir_name) = os_name.to_str() else {
                continue;
            };
            if dir_name.is_empty() || dir_name.starts_with('.') {
                continue;
            }

            let entry_path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&entry_path) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.is_dir() {
                continue;
            }
            if sanitize_ledger_text(dir_name, MAX_ENTITY_NAME_CHARS).is_empty() {
                continue;
            }

            if projects.len() >= MAX_WORK_SCAN_PROJECTS {
                scan_truncated = true;
                break;
            }

            let mut stacks: Vec<&'static str> = Vec::new();
            for &(marker, stack_name) in STACK_MARKERS {
                let marker_path = entry_path.join(marker);
                if fs::symlink_metadata(&marker_path)
                    .is_ok_and(|m| !m.file_type().is_symlink() && m.is_file())
                {
                    stacks.push(stack_name);
                }
            }

            let display_path = format_graph_display_path(&entry_path);
            projects.push((dir_name.to_string(), display_path, stacks));
        }

        projects.sort_by(|a, b| a.0.cmp(&b.0));

        let mut conn = self.lock_writer()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now_ts = Utc::now().to_rfc3339();

        // Step 1: Close active `work_scan` edges for projects under `work_dir` that no longer
        // exist on disk (only when the directory scan completed without hitting scan caps).
        if !scan_truncated {
            let active_proj_keys: HashSet<String> = projects
                .iter()
                .map(|(dir_name, _, _)| {
                    sanitize_ledger_text(
                        &format!("project:{}", dir_name.to_ascii_lowercase()),
                        MAX_ENTITY_KEY_CHARS,
                    )
                })
                .collect();
            let stale_proj_ids: Vec<String> = {
                let mut stmt = tx.prepare(
                    r#"
                    SELECT p.id, p.canonical_key, d.name
                    FROM edges e
                    JOIN entities p ON p.id = e.src_id
                    JOIN entities d ON d.id = e.dst_id
                    WHERE e.valid_to IS NULL
                      AND e.rel = 'located_at'
                      AND e.source = 'work_scan'
                      AND p.kind = 'project'
                      AND d.kind = 'directory'
                    "#,
                )?;
                let rows = stmt.query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                    ))
                })?;
                let mut stale = Vec::new();
                for row in rows {
                    let (proj_id, proj_key, dir_display) = row?;
                    if is_direct_child_display_path(&dir_display, &root_display)
                        && !active_proj_keys.contains(&proj_key)
                    {
                        stale.push(proj_id);
                    }
                }
                stale
            };
            if !stale_proj_ids.is_empty() {
                let mut close_stmt = tx.prepare(
                    r#"
                    UPDATE edges
                    SET valid_to = ?1
                    WHERE valid_to IS NULL
                      AND src_id = ?2
                      AND source = 'work_scan'
                    "#,
                )?;
                for proj_id in &stale_proj_ids {
                    close_stmt.execute(params![now_ts, proj_id])?;
                }
            }
        }

        let mut current_entities: usize = tx
            .query_row("SELECT COUNT(*) FROM entities", [], |r| r.get::<_, i64>(0))?
            .max(0) as usize;

        // Step 2: Proactively prune orphaned inactive entities (zero active edges, at least one
        // closed historical edge) when approaching `MAX_STORED_ENTITIES`.
        if current_entities >= ENTITY_PRUNE_WATERMARK {
            let target_free = current_entities
                .saturating_sub((MAX_STORED_ENTITIES * 8) / 10)
                .max(32);
            let pruned = prune_orphaned_inactive_entities(&tx, target_free)?;
            current_entities = current_entities.saturating_sub(pruned);
        }

        let mut synced = 0usize;

        for (dir_name, display_path, stacks) in projects {
            let proj_key = format!("project:{}", dir_name.to_ascii_lowercase());
            let dir_key = format!("dir:{display_path}");

            // Pre-check exact new entity slots required so we NEVER leave an orphaned `project`
            // entity or partially-attached stack set if `MAX_STORED_ENTITIES` would be exceeded.
            let proj_exists = entity_exists_by_key(&tx, &proj_key)?;
            let dir_exists = entity_exists_by_key(&tx, &dir_key)?;
            let mut missing_stacks = 0usize;
            for stack in &stacks {
                let stack_key = format!("stack:{stack}");
                if !entity_exists_by_key(&tx, &stack_key)? {
                    missing_stacks += 1;
                }
            }
            let mut needed_new =
                usize::from(!proj_exists) + usize::from(!dir_exists) + missing_stacks;
            if needed_new > 0 && current_entities.saturating_add(needed_new) > MAX_STORED_ENTITIES {
                let pruned = prune_orphaned_inactive_entities(&tx, needed_new.max(32))?;
                if pruned > 0 {
                    current_entities = current_entities.saturating_sub(pruned);
                    let proj_exists_after = entity_exists_by_key(&tx, &proj_key)?;
                    let dir_exists_after = entity_exists_by_key(&tx, &dir_key)?;
                    let mut missing_stacks_after = 0usize;
                    for stack in &stacks {
                        let stack_key = format!("stack:{stack}");
                        if !entity_exists_by_key(&tx, &stack_key)? {
                            missing_stacks_after += 1;
                        }
                    }
                    needed_new = usize::from(!proj_exists_after)
                        + usize::from(!dir_exists_after)
                        + missing_stacks_after;
                }
                if current_entities.saturating_add(needed_new) > MAX_STORED_ENTITIES {
                    continue;
                }
            }

            tx.execute_batch("SAVEPOINT sync_work_project")?;
            let project_result: Result<(), LedgerError> = (|| {
                let proj_meta = json!({ "stacks": stacks }).to_string();
                let proj_node =
                    upsert_entity_conn(&tx, "project", &dir_name, &proj_key, &proj_meta, &now_ts)?;
                let dir_node =
                    upsert_entity_conn(&tx, "directory", &display_path, &dir_key, "{}", &now_ts)?;
                upsert_edge_conn(
                    &tx,
                    &EdgeUpsert {
                        src_id: &proj_node.id,
                        rel: "located_at",
                        dst_id: &dir_node.id,
                        weight: 1.0,
                        source: "work_scan",
                        supersede_prior: true,
                        now_ts: &now_ts,
                    },
                )?;
                let mut active_stack_ids: HashSet<String> = HashSet::with_capacity(stacks.len());
                for stack in &stacks {
                    let stack_key = format!("stack:{stack}");
                    let stack_node =
                        upsert_entity_conn(&tx, "stack", stack, &stack_key, "{}", &now_ts)?;
                    active_stack_ids.insert(stack_node.id.clone());
                    upsert_edge_conn(
                        &tx,
                        &EdgeUpsert {
                            src_id: &proj_node.id,
                            rel: "uses_stack",
                            dst_id: &stack_node.id,
                            weight: 1.0,
                            source: "work_scan",
                            supersede_prior: false,
                            now_ts: &now_ts,
                        },
                    )?;
                }
                // Close any stale `uses_stack` edges on this project whose marker was removed.
                let stale_stack_edge_ids: Vec<String> = {
                    let mut stmt = tx.prepare(
                        r#"
                        SELECT id, dst_id
                        FROM edges
                        WHERE src_id = ?1
                          AND rel = 'uses_stack'
                          AND source = 'work_scan'
                          AND valid_to IS NULL
                        "#,
                    )?;
                    let rows = stmt.query_map(params![proj_node.id], |r| {
                        Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                    })?;
                    let mut out = Vec::new();
                    for row in rows {
                        let (edge_id, dst_id) = row?;
                        if !active_stack_ids.contains(&dst_id) {
                            out.push(edge_id);
                        }
                    }
                    out
                };
                if !stale_stack_edge_ids.is_empty() {
                    let mut close_edge =
                        tx.prepare("UPDATE edges SET valid_to = ?1 WHERE id = ?2")?;
                    for edge_id in &stale_stack_edge_ids {
                        close_edge.execute(params![now_ts, edge_id])?;
                    }
                }
                Ok(())
            })();

            match project_result {
                Ok(()) => {
                    tx.execute_batch("RELEASE SAVEPOINT sync_work_project")?;
                    current_entities = current_entities.saturating_add(needed_new);
                    synced += 1;
                }
                Err(LedgerError::InvalidInput(_)) => {
                    tx.execute_batch(
                        "ROLLBACK TO SAVEPOINT sync_work_project; RELEASE SAVEPOINT sync_work_project;",
                    )?;
                    continue;
                }
                Err(err) => {
                    let _ = tx.execute_batch(
                        "ROLLBACK TO SAVEPOINT sync_work_project; RELEASE SAVEPOINT sync_work_project;",
                    );
                    return Err(err);
                }
            }
        }

        tx.commit()?;
        Ok(synced)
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

        let mut conn = self.lock_writer()?;
        let is_file_backed = self.path.is_some();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let all = fetch_all_memories_ordered(&tx)?;
        if all.is_empty() {
            return Ok(None);
        }

        let found: MemoryItem = if let Some(found) = all.iter().find(|m| m.id == query).cloned() {
            // 1. Exact ID match.
            found
        } else if query.len() >= 6 {
            // 2. Unique ID prefix match (>= 6 chars).
            let id_matches: Vec<&MemoryItem> =
                all.iter().filter(|m| m.id.starts_with(&query)).collect();
            if id_matches.len() == 1 {
                id_matches[0].clone()
            } else if id_matches.len() > 1 {
                return Err(LedgerError::AmbiguousMemoryQuery {
                    query,
                    count: id_matches.len(),
                });
            } else {
                match find_memory_by_content_or_substring(&all, &query)? {
                    Some(found) => found,
                    None => return Ok(None),
                }
            }
        } else {
            match find_memory_by_content_or_substring(&all, &query)? {
                Some(found) => found,
                None => return Ok(None),
            }
        };

        delete_memory_by_id_tx(&tx, &found.id)?;
        tx.commit()?;
        scrub_and_compact_after_delete(&conn, is_file_backed);
        Ok(Some(found))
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
        let coarse_sql_cutoff = since_dt
            .and_then(|dt| dt.checked_sub_signed(chrono::Duration::days(1)))
            .map(|dt| dt.format("%Y-%m-%d").to_string());

        let conn = self.lock_reader()?;
        let mut snap = RawUsageSnapshot::default();

        // 1. Aggregate `turns` table.
        #[derive(Clone, Copy, Default)]
        struct ModelUsageAccum {
            prompt_tokens: u64,
            completion_tokens: u64,
            cache_read_tokens: i64,
            cache_creation_tokens: i64,
            web_search_requests: u64,
        }
        let mut turns_flash_tokens: HashMap<String, ModelUsageAccum> = HashMap::new();
        let mut turns_decision_tokens: HashMap<String, ModelUsageAccum> = HashMap::new();
        let mut tool_map: HashMap<String, u64> = HashMap::new();
        let mut turns_with_decision: u64 = 0;
        let mut turns_effective_web_searches: u64 = 0;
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
                    barge_in_interrupted, user_feedback, decision_json, decision_ms,
                    COALESCE(cache_read_tokens, 0), COALESCE(cache_creation_tokens, 0), COALESCE(web_search_requests, 0)
                FROM turns
                WHERE ts_utc >= ?1
                "#
            } else {
                r#"
                SELECT
                    ts_utc, route, model_id, prompt_tokens, completion_tokens,
                    tool_calls_json, transcript_raw, reply_text,
                    latency_asr_ms, latency_route_ms, latency_exec_ms, latency_ttfa_ms, latency_total_ms,
                    barge_in_interrupted, user_feedback, decision_json, decision_ms,
                    COALESCE(cache_read_tokens, 0), COALESCE(cache_creation_tokens, 0), COALESCE(web_search_requests, 0)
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
                } else if route == "brain" || route == "gemini_flash" {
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
                let cr = row.get::<_, i64>(17)?.max(0);
                let cc = row.get::<_, i64>(18)?.max(0);
                let ws = row.get::<_, i64>(19)?.max(0) as u64;
                if pt > 0 || ct > 0 || cr > 0 || cc > 0 || ws > 0 {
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
                    let entry = target_map.entry(model_key).or_default();
                    entry.prompt_tokens = entry.prompt_tokens.saturating_add(pt);
                    entry.completion_tokens = entry.completion_tokens.saturating_add(ct);
                    entry.cache_read_tokens = entry.cache_read_tokens.saturating_add(cr);
                    entry.cache_creation_tokens = entry.cache_creation_tokens.saturating_add(cc);
                    entry.web_search_requests = entry.web_search_requests.saturating_add(ws);
                }

                let tool_calls_raw: String = row.get(5)?;
                let tool_names = parse_tool_names(&tool_calls_raw);
                let mut turn_tool_web_searches: u64 = 0;
                for tool_name in &tool_names {
                    *tool_map.entry(tool_name.clone()).or_insert(0) += 1;
                    if tool_name == "web_search" {
                        turn_tool_web_searches = turn_tool_web_searches.saturating_add(1);
                    } else if tool_name == "screen_inspect" {
                        tool_screen_inspect_calls += 1;
                    }
                }
                turns_effective_web_searches =
                    turns_effective_web_searches.saturating_add(turn_tool_web_searches.max(ws));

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
                let is_non_t0_completed =
                    !route.starts_with("t0_fixed") && route != "cancelled" && route != "error";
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
                API_USAGE_KIND_BRAIN | API_USAGE_KIND_GEMINI_FLASH => {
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
        let mut combined_tokens: HashMap<String, ModelUsageAccum> = HashMap::new();
        let flash_models: HashSet<String> = turns_flash_tokens
            .keys()
            .chain(api_flash_tokens.keys())
            .cloned()
            .collect();
        for model in flash_models {
            let t = turns_flash_tokens.get(&model).copied().unwrap_or_default();
            let (ap, ac) = api_flash_tokens.get(&model).copied().unwrap_or((0, 0));
            let merged_p = t.prompt_tokens.max(ap);
            let merged_c = t.completion_tokens.max(ac);
            if merged_p > 0
                || merged_c > 0
                || t.cache_read_tokens > 0
                || t.cache_creation_tokens > 0
                || t.web_search_requests > 0
            {
                let entry = combined_tokens.entry(model).or_default();
                entry.prompt_tokens = entry.prompt_tokens.saturating_add(merged_p);
                entry.completion_tokens = entry.completion_tokens.saturating_add(merged_c);
                entry.cache_read_tokens =
                    entry.cache_read_tokens.saturating_add(t.cache_read_tokens);
                entry.cache_creation_tokens = entry
                    .cache_creation_tokens
                    .saturating_add(t.cache_creation_tokens);
                entry.web_search_requests = entry
                    .web_search_requests
                    .saturating_add(t.web_search_requests);
            }
        }

        let mut has_decision_tokens = false;
        let decision_models: HashSet<String> = turns_decision_tokens
            .keys()
            .chain(api_decision_tokens.keys())
            .cloned()
            .collect();
        for model in decision_models {
            let t = turns_decision_tokens
                .get(&model)
                .copied()
                .unwrap_or_default();
            let (ap, ac) = api_decision_tokens.get(&model).copied().unwrap_or((0, 0));
            let merged_p = t.prompt_tokens.max(ap);
            let merged_c = t.completion_tokens.max(ac);
            if merged_p > 0
                || merged_c > 0
                || t.cache_read_tokens > 0
                || t.cache_creation_tokens > 0
                || t.web_search_requests > 0
            {
                if merged_p > 0
                    || merged_c > 0
                    || t.cache_read_tokens > 0
                    || t.cache_creation_tokens > 0
                {
                    has_decision_tokens = true;
                }
                let entry = combined_tokens.entry(model).or_default();
                entry.prompt_tokens = entry.prompt_tokens.saturating_add(merged_p);
                entry.completion_tokens = entry.completion_tokens.saturating_add(merged_c);
                entry.cache_read_tokens =
                    entry.cache_read_tokens.saturating_add(t.cache_read_tokens);
                entry.cache_creation_tokens = entry
                    .cache_creation_tokens
                    .saturating_add(t.cache_creation_tokens);
                entry.web_search_requests = entry
                    .web_search_requests
                    .saturating_add(t.web_search_requests);
            }
        }

        for (model, (ep, ec)) in extra_api_tokens {
            let entry = combined_tokens.entry(model).or_default();
            entry.prompt_tokens = entry.prompt_tokens.saturating_add(ep);
            entry.completion_tokens = entry.completion_tokens.saturating_add(ec);
        }

        let mut tokens_by_model: Vec<ModelTokenUsage> = combined_tokens
            .into_iter()
            .map(|(model_id, acc)| ModelTokenUsage {
                model_id,
                prompt_tokens: acc.prompt_tokens,
                completion_tokens: acc.completion_tokens,
                cache_read_tokens: acc.cache_read_tokens,
                cache_creation_tokens: acc.cache_creation_tokens,
                web_search_requests: acc.web_search_requests,
            })
            .collect();
        tokens_by_model.sort_by(|a, b| {
            let a_total = a
                .prompt_tokens
                .saturating_add(a.completion_tokens)
                .saturating_add(a.cache_read_tokens.max(0) as u64)
                .saturating_add(a.cache_creation_tokens.max(0) as u64);
            let b_total = b
                .prompt_tokens
                .saturating_add(b.completion_tokens)
                .saturating_add(b.cache_read_tokens.max(0) as u64)
                .saturating_add(b.cache_creation_tokens.max(0) as u64);
            b_total
                .cmp(&a_total)
                .then_with(|| a.model_id.cmp(&b.model_id))
        });
        snap.tokens_by_model = tokens_by_model;

        snap.decision_calls = api_decision_calls.max(turns_with_decision);
        snap.web_search_calls = api_web_search_calls.max(turns_effective_web_searches);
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
        let jobs_table_exists: bool = conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'jobs')",
            [],
            |r| r.get::<_, i32>(0),
        )? != 0;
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

                let entry =
                    harness_map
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
    let coarse_sql_cutoff = since_dt
        .and_then(|dt| dt.checked_sub_signed(chrono::Duration::days(1)))
        .map(|dt| dt.format("%Y-%m-%d").to_string());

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
    let norm = tool_name.trim().to_ascii_lowercase();
    crate::actions::is_privacy_sensitive_tool_name(&norm)
        || matches!(
            norm.as_str(),
            "delegate_task" | "control_job" | "bluetooth_control"
        )
        || norm.starts_with("browser_")
        || norm.starts_with("memory_")
        || norm.starts_with("file_")
}

fn sanitize_reflex_candidate_phrase(
    transcript_raw: &str,
    reply_text: Option<&str>,
    tool_names: &[String],
    privacy_mode: bool,
) -> Option<String> {
    // Zero-tool conversational prompts cannot become local `routines.toml` macros.
    if tool_names.is_empty() {
        return None;
    }
    if privacy_mode {
        if !tool_names.iter().all(|t| {
            let norm = t.trim().to_ascii_lowercase();
            crate::memory::is_routine_tool_allowed(&norm) && !is_sensitive_reflex_tool(&norm)
        }) {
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
        return Err(invalid_path_err(
            "export output path must include a file name",
        ));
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
        Regex::new(r#"(?P<scheme>https?://)[^\s/@"'<>)]+@"#).expect("valid URL userinfo regex")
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

    let teacher_decision = parse_teacher_decision(turn.decision_json.as_deref(), turn.decision_ms)
        .map(|val| {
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

const EXPECTED_LEDGER_TABLES: &[&str] = &[
    "turns",
    "api_usage",
    "memories",
    "memories_fts",
    "turns_fts",
    "fts_rowid_map",
    "entities",
    "edges",
    "memory_embeddings",
];

const EXPECTED_LEDGER_INDEXES: &[&str] = &[
    "idx_turns_ts_utc",
    "idx_turns_route",
    "idx_turns_thread_id",
    "idx_api_usage_ts_utc",
    "idx_api_usage_kind",
    "idx_memories_updated_ts_utc",
    "idx_entities_kind",
    "idx_edges_src_rel",
    "idx_edges_dst_id",
    "idx_memory_embeddings_kind_ver",
];

/// Validates `db_path` (refusing any symlink component, non-regular target, or symlinked
/// `-wal`/`-shm` sidecars), creates any missing parent directories with `0o700` permissions,
/// enforces `0o700` on a dedicated `orca` state directory, and atomically pre-creates `db_path`
/// with `0o600` permissions (`O_CREAT | O_EXCL`) so there is never a world-readable umask window.
pub(crate) fn prepare_private_sqlite_path(db_path: &Path) -> std::io::Result<()> {
    if db_path.as_os_str().is_empty() {
        return Err(std::io::Error::new(
            ErrorKind::InvalidInput,
            "SQLite database path cannot be empty",
        ));
    }

    let components: Vec<std::path::Component<'_>> = db_path.components().collect();
    let mut prefix = PathBuf::new();
    for (idx, comp) in components.iter().enumerate() {
        prefix.push(comp.as_os_str());
        let is_leaf = idx + 1 == components.len();
        match fs::symlink_metadata(&prefix) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(std::io::Error::new(
                        ErrorKind::InvalidInput,
                        "refusing to open SQLite database through a symlink path component",
                    ));
                }
                if is_leaf {
                    if !meta.is_file() {
                        return Err(std::io::Error::new(
                            ErrorKind::InvalidInput,
                            "SQLite database path must be a regular file",
                        ));
                    }
                } else if !meta.is_dir() {
                    return Err(std::io::Error::new(
                        ErrorKind::InvalidInput,
                        "SQLite database parent path component is not a directory",
                    ));
                }
            }
            Err(err) if err.kind() == ErrorKind::NotFound => break,
            Err(err) => return Err(err),
        }
    }

    for suffix in ["-wal", "-shm"] {
        let mut sidecar_os = db_path.as_os_str().to_os_string();
        sidecar_os.push(suffix);
        let sidecar_path = PathBuf::from(sidecar_os);
        match fs::symlink_metadata(&sidecar_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_file() {
                    return Err(std::io::Error::new(
                        ErrorKind::InvalidInput,
                        format!(
                            "refusing to open SQLite database with symlinked or non-regular {suffix} sidecar"
                        ),
                    ));
                }
            }
            Err(err) if err.kind() == ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
    }

    if let Some(parent) = db_path.parent() {
        if !parent.as_os_str().is_empty() {
            let parent_existed = fs::symlink_metadata(parent).is_ok();
            if !parent_existed {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::DirBuilderExt;
                    let mut builder = fs::DirBuilder::new();
                    builder.recursive(true).mode(0o700);
                    match builder.create(parent) {
                        Ok(()) => {}
                        Err(err) if err.kind() == ErrorKind::AlreadyExists => {}
                        Err(err) => return Err(err),
                    }
                }
                #[cfg(not(unix))]
                fs::create_dir_all(parent)?;
            }
            let parent_meta = fs::symlink_metadata(parent)?;
            if parent_meta.file_type().is_symlink() || !parent_meta.is_dir() {
                return Err(std::io::Error::new(
                    ErrorKind::InvalidInput,
                    "SQLite database parent path must be a non-symlink directory",
                ));
            }
            #[cfg(unix)]
            if !parent_existed || parent.file_name().and_then(|n| n.to_str()) == Some("orca") {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(parent, fs::Permissions::from_mode(0o700))?;
            }
        }
    }

    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    match opts.open(db_path) {
        Ok(file) => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                file.set_permissions(fs::Permissions::from_mode(0o600))?;
            }
        }
        Err(err) if err.kind() == ErrorKind::AlreadyExists => {
            let meta = fs::symlink_metadata(db_path)?;
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(std::io::Error::new(
                    ErrorKind::InvalidInput,
                    "refusing to open symlinked or non-regular SQLite database file",
                ));
            }
        }
        Err(err) => return Err(err),
    }

    Ok(())
}

fn read_user_version(conn: &Connection) -> Result<u32, LedgerError> {
    let raw_version: i64 = conn.pragma_query_value(None, "user_version", |row| row.get(0))?;
    Ok(u32::try_from(raw_version).unwrap_or(0))
}

fn wal_retry_delay(attempt: u32) -> Duration {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let mut hasher = DefaultHasher::new();
    std::thread::current().id().hash(&mut hasher);
    attempt.hash(&mut hasher);
    let jitter_ms = hasher.finish() % 13;
    Duration::from_millis(10 + u64::from(attempt) * 8 + jitter_ms)
}

/// Enables SQLite WAL journal mode with bounded jittered retry/backoff on transient
/// `SQLITE_BUSY` / `SQLITE_LOCKED` contention during concurrent startup on `ledger.db`.
pub(crate) fn enable_wal_mode_with_retry(conn: &Connection) -> rusqlite::Result<()> {
    const MAX_ATTEMPTS: u32 = 30;
    for attempt in 0..MAX_ATTEMPTS {
        let mode_res: rusqlite::Result<String> =
            conn.pragma_query_value(None, "journal_mode", |row| row.get(0));
        match mode_res {
            Ok(mode) if mode.eq_ignore_ascii_case("wal") => return Ok(()),
            Ok(_) => {}
            Err(rusqlite::Error::SqliteFailure(err, _))
                if matches!(
                    err.code,
                    rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked
                ) && attempt + 1 < MAX_ATTEMPTS =>
            {
                std::thread::sleep(wal_retry_delay(attempt));
                continue;
            }
            Err(err) => return Err(err),
        }

        match conn.query_row("PRAGMA journal_mode = WAL", [], |row| {
            row.get::<_, String>(0)
        }) {
            Ok(mode) if mode.eq_ignore_ascii_case("wal") => return Ok(()),
            Ok(other) if attempt + 1 < MAX_ATTEMPTS => {
                let _ = other;
                std::thread::sleep(wal_retry_delay(attempt));
            }
            Ok(other) => {
                return Err(rusqlite::Error::SqliteFailure(
                    rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_BUSY),
                    Some(format!(
                        "failed to activate SQLite WAL mode (journal_mode remained '{other}')"
                    )),
                ));
            }
            Err(rusqlite::Error::SqliteFailure(err, _))
                if matches!(
                    err.code,
                    rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked
                ) && attempt + 1 < MAX_ATTEMPTS =>
            {
                std::thread::sleep(wal_retry_delay(attempt));
            }
            Err(err) => return Err(err),
        }
    }
    Err(rusqlite::Error::SqliteFailure(
        rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_BUSY),
        Some("exhausted retries activating SQLite WAL mode".to_string()),
    ))
}

/// Configures every writer SQLite connection on `ledger.db` in crash-consistent order:
/// 1. `PRAGMA busy_timeout = 5000` FIRST (before touching the DB header for WAL).
/// 2. `PRAGMA journal_mode = WAL` (with retry/backoff) + `PRAGMA synchronous = NORMAL` when `enable_wal`.
/// 3. `PRAGMA secure_delete = ON` and `PRAGMA foreign_keys = ON`.
pub(crate) fn configure_sqlite_writer_pragmas(
    conn: &Connection,
    enable_wal: bool,
) -> rusqlite::Result<()> {
    conn.pragma_update(None, "busy_timeout", 5000)?;
    if enable_wal {
        enable_wal_mode_with_retry(conn)?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
    }
    conn.pragma_update(None, "secure_delete", "ON")?;
    conn.pragma_update(None, "foreign_keys", "ON")?;
    Ok(())
}

/// Configures a dedicated concurrent WAL reader connection on `ledger.db` (`PRAGMA query_only = ON`).
pub(crate) fn configure_sqlite_reader_pragmas(conn: &Connection) -> rusqlite::Result<()> {
    conn.pragma_update(None, "busy_timeout", 5000)?;
    conn.pragma_update(None, "query_only", "ON")?;
    conn.pragma_update(None, "foreign_keys", "ON")?;
    Ok(())
}

fn ledger_schema_is_current(conn: &Connection) -> Result<bool, LedgerError> {
    let mut stmt = conn.prepare("SELECT name FROM sqlite_master WHERE type = 'table'")?;
    let tables: HashSet<String> = stmt
        .query_map([], |r| r.get::<_, String>(0))?
        .collect::<Result<_, _>>()?;
    drop(stmt);
    if !EXPECTED_LEDGER_TABLES.iter().all(|t| tables.contains(*t)) {
        return Ok(false);
    }

    let mut idx_stmt = conn.prepare("SELECT name FROM sqlite_master WHERE type = 'index'")?;
    let indexes: HashSet<String> = idx_stmt
        .query_map([], |r| r.get::<_, String>(0))?
        .collect::<Result<_, _>>()?;
    drop(idx_stmt);
    Ok(EXPECTED_LEDGER_INDEXES
        .iter()
        .all(|idx| indexes.contains(*idx)))
}

fn configure_and_migrate(conn: &mut Connection, enable_wal: bool) -> Result<(), LedgerError> {
    configure_sqlite_writer_pragmas(conn, enable_wal)?;

    // Fast path: already-migrated databases with all expected tables and indexes present
    // return immediately with zero write lock.
    if read_user_version(conn)? >= LEDGER_SCHEMA_VERSION && ledger_schema_is_current(conn)? {
        return Ok(());
    }

    // Legacy, freshly created, or incomplete database:
    // serialize DDL, FTS5 configuration, column additions, FTS backfill, and `user_version`
    // stamping inside a single `BEGIN IMMEDIATE ... COMMIT` write transaction (rolled back
    // automatically on error), re-checking `user_version` inside the write lock so concurrent
    // openers never race on `ALTER TABLE` or backfill.
    let mut tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    if read_user_version(&tx)? < LEDGER_SCHEMA_VERSION {
        tx.execute_batch(SCHEMA_SQL)?;
        tx.execute_batch(
            "INSERT INTO memories_fts(memories_fts, rank) VALUES('secure-delete', 1);\
             INSERT INTO turns_fts(turns_fts, rank) VALUES('secure-delete', 1);",
        )?;
        ensure_discourse_columns(&tx)?;
        tx.execute_batch("CREATE INDEX IF NOT EXISTS idx_turns_thread_id ON turns(thread_id);")?;
        backfill_fts_indexes(&mut tx)?;
        tx.pragma_update(None, "user_version", LEDGER_SCHEMA_VERSION)?;
    } else if !ledger_schema_is_current(&tx)? {
        tx.execute_batch(SCHEMA_SQL)?;
        tx.execute_batch("CREATE INDEX IF NOT EXISTS idx_turns_thread_id ON turns(thread_id);")?;
    }
    tx.commit()?;
    Ok(())
}

/// Idempotently backfills `memories_fts`, `turns_fts`, and `fts_rowid_map` for rows present in
/// `memories` / `turns` from earlier schema versions without duplicating existing FTS entries,
/// and prunes any stale, error, excluded, or tainted turn rows from `turns_fts` and
/// `memory_embeddings` by indexed `rowid`.
///
/// Runs inside the caller's outer `BEGIN IMMEDIATE` migration transaction using nested
/// `SAVEPOINT`s so failures roll back cleanly without attempting a nested `BEGIN`.
fn backfill_fts_indexes(tx: &mut rusqlite::Transaction<'_>) -> Result<(), LedgerError> {
    // 1. Reconcile `memories_fts` + `fts_rowid_map('memories')`.
    let mut mem_fts_rowids: HashMap<String, Vec<i64>> = HashMap::new();
    {
        let mut stmt = tx.prepare("SELECT rowid, id FROM memories_fts")?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))?;
        for row in rows {
            let (rid, id) = row?;
            mem_fts_rowids.entry(id).or_default().push(rid);
        }
    }
    let mut valid_mem_ids: HashSet<String> = HashSet::new();
    let mut missing_mems: Vec<(String, String, String)> = Vec::new();
    {
        let mut stmt = tx.prepare("SELECT id, category, content FROM memories")?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })?;
        for row in rows {
            let item = row?;
            valid_mem_ids.insert(item.0.clone());
            if !mem_fts_rowids.contains_key(&item.0) {
                missing_mems.push(item);
            }
        }
    }
    let mut stale_mem_rowids: Vec<i64> = Vec::new();
    let mut stale_mem_ids: Vec<String> = Vec::new();
    let mut kept_mem_mappings: Vec<(String, i64)> = Vec::new();
    for (id, rowids) in &mem_fts_rowids {
        if !valid_mem_ids.contains(id) {
            stale_mem_rowids.extend(rowids.iter().copied());
            stale_mem_ids.push(id.clone());
        } else {
            if let Some(&first) = rowids.first() {
                kept_mem_mappings.push((id.clone(), first));
            }
            if rowids.len() > 1 {
                stale_mem_rowids.extend(rowids[1..].iter().copied());
            }
        }
    }
    let mapped_mem_count: i64 = tx.query_row(
        "SELECT COUNT(*) FROM fts_rowid_map WHERE table_name = ?1",
        params![FTS_MAP_TABLE_MEMORIES],
        |r| r.get(0),
    )?;
    let mem_map_needs_sync = mapped_mem_count as usize != valid_mem_ids.len();

    if !missing_mems.is_empty() || !stale_mem_rowids.is_empty() || mem_map_needs_sync {
        {
            let sp = tx.savepoint()?;
            if !stale_mem_rowids.is_empty() {
                let mut del = sp.prepare("DELETE FROM memories_fts WHERE rowid = ?1")?;
                for &rid in &stale_mem_rowids {
                    del.execute(params![rid])?;
                }
            }
            if mem_map_needs_sync {
                sp.execute(
                    "DELETE FROM fts_rowid_map WHERE table_name = ?1",
                    params![FTS_MAP_TABLE_MEMORIES],
                )?;
            } else if !stale_mem_ids.is_empty() {
                let mut del_map =
                    sp.prepare("DELETE FROM fts_rowid_map WHERE table_name = ?1 AND item_id = ?2")?;
                for id in &stale_mem_ids {
                    del_map.execute(params![FTS_MAP_TABLE_MEMORIES, id])?;
                }
            }
            if !missing_mems.is_empty() {
                let mut ins = sp.prepare(
                    "INSERT INTO memories_fts (id, category, content) VALUES (?1, ?2, ?3)",
                )?;
                let mut upsert_map = sp.prepare(
                    "INSERT OR REPLACE INTO fts_rowid_map (table_name, item_id, fts_rowid) VALUES (?1, ?2, ?3)",
                )?;
                for (id, cat, content) in &missing_mems {
                    ins.execute(params![id, cat, content])?;
                    let rid = sp.last_insert_rowid();
                    upsert_map.execute(params![FTS_MAP_TABLE_MEMORIES, id, rid])?;
                }
            }
            if mem_map_needs_sync || !stale_mem_rowids.is_empty() {
                let mut upsert_map = sp.prepare(
                    "INSERT OR REPLACE INTO fts_rowid_map (table_name, item_id, fts_rowid) VALUES (?1, ?2, ?3)",
                )?;
                for (id, rid) in &kept_mem_mappings {
                    upsert_map.execute(params![FTS_MAP_TABLE_MEMORIES, id, rid])?;
                }
            }
            sp.commit()?;
        }
        if !stale_mem_rowids.is_empty() {
            let _ = tx.execute_batch("INSERT INTO memories_fts(memories_fts) VALUES('optimize');");
        }
    }

    // 2. Reconcile `turns_fts`, `fts_rowid_map('turns')`, and turn `memory_embeddings`.
    let mut turn_fts_rowids: HashMap<String, Vec<i64>> = HashMap::new();
    {
        let mut stmt = tx.prepare("SELECT rowid, id FROM turns_fts")?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))?;
        for row in rows {
            let (rid, id) = row?;
            turn_fts_rowids.entry(id).or_default().push(rid);
        }
    }
    let mut valid_turn_ids: HashSet<String> = HashSet::new();
    let mut missing_turns: Vec<(String, String, String)> = Vec::new();
    {
        let mut stmt = tx.prepare(
            "SELECT id, route, transcript_raw, reply_text, error_text, tool_calls_json, COALESCE(fts_excluded, 0) FROM turns",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, Option<String>>(3)?,
                r.get::<_, Option<String>>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, i32>(6)?,
            ))
        })?;
        for row in rows {
            let (id, route, transcript, reply, error_text, tool_calls_json, fts_excluded) = row?;
            if should_index_turn_json(
                &route,
                &transcript,
                reply.as_deref(),
                error_text.as_deref(),
                &tool_calls_json,
                fts_excluded != 0,
            ) {
                valid_turn_ids.insert(id.clone());
                if !turn_fts_rowids.contains_key(&id) {
                    missing_turns.push((id, transcript, reply.unwrap_or_default()));
                }
            }
        }
    }
    let mut stale_turn_rowids: Vec<i64> = Vec::new();
    let mut stale_turn_ids: HashSet<String> = HashSet::new();
    let mut kept_turn_mappings: Vec<(String, i64)> = Vec::new();
    for (id, rowids) in &turn_fts_rowids {
        if !valid_turn_ids.contains(id) {
            stale_turn_rowids.extend(rowids.iter().copied());
            stale_turn_ids.insert(id.clone());
        } else {
            if let Some(&first) = rowids.first() {
                kept_turn_mappings.push((id.clone(), first));
            }
            if rowids.len() > 1 {
                stale_turn_rowids.extend(rowids[1..].iter().copied());
            }
        }
    }
    // Also catch any historical tainted/stale turn vectors even if not present in `turns_fts`.
    {
        let mut stmt = tx.prepare("SELECT item_id FROM memory_embeddings WHERE kind = 'turn'")?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        for row in rows {
            let item_id = row?;
            if !valid_turn_ids.contains(&item_id) {
                stale_turn_ids.insert(item_id);
            }
        }
    }
    let mapped_turn_count: i64 = tx.query_row(
        "SELECT COUNT(*) FROM fts_rowid_map WHERE table_name = ?1",
        params![FTS_MAP_TABLE_TURNS],
        |r| r.get(0),
    )?;
    let turn_map_needs_sync = mapped_turn_count as usize != valid_turn_ids.len();

    if !missing_turns.is_empty()
        || !stale_turn_rowids.is_empty()
        || !stale_turn_ids.is_empty()
        || turn_map_needs_sync
    {
        {
            let sp = tx.savepoint()?;
            if !stale_turn_rowids.is_empty() {
                let mut del = sp.prepare("DELETE FROM turns_fts WHERE rowid = ?1")?;
                for &rid in &stale_turn_rowids {
                    del.execute(params![rid])?;
                }
            }
            if turn_map_needs_sync {
                sp.execute(
                    "DELETE FROM fts_rowid_map WHERE table_name = ?1",
                    params![FTS_MAP_TABLE_TURNS],
                )?;
            }
            if !stale_turn_ids.is_empty() {
                let mut del_emb = sp.prepare(
                    "DELETE FROM memory_embeddings WHERE kind = 'turn' AND item_id = ?1",
                )?;
                let mut del_map =
                    sp.prepare("DELETE FROM fts_rowid_map WHERE table_name = ?1 AND item_id = ?2")?;
                for id in &stale_turn_ids {
                    del_emb.execute(params![id])?;
                    if !turn_map_needs_sync {
                        del_map.execute(params![FTS_MAP_TABLE_TURNS, id])?;
                    }
                }
            }
            if !missing_turns.is_empty() {
                let mut ins = sp.prepare(
                    "INSERT INTO turns_fts (id, transcript_raw, reply_text) VALUES (?1, ?2, ?3)",
                )?;
                let mut upsert_map = sp.prepare(
                    "INSERT OR REPLACE INTO fts_rowid_map (table_name, item_id, fts_rowid) VALUES (?1, ?2, ?3)",
                )?;
                for (id, transcript, reply) in &missing_turns {
                    ins.execute(params![id, transcript, reply])?;
                    let rid = sp.last_insert_rowid();
                    upsert_map.execute(params![FTS_MAP_TABLE_TURNS, id, rid])?;
                }
            }
            if turn_map_needs_sync || !stale_turn_rowids.is_empty() {
                let mut upsert_map = sp.prepare(
                    "INSERT OR REPLACE INTO fts_rowid_map (table_name, item_id, fts_rowid) VALUES (?1, ?2, ?3)",
                )?;
                for (id, rid) in &kept_turn_mappings {
                    upsert_map.execute(params![FTS_MAP_TABLE_TURNS, id, rid])?;
                }
            }
            sp.commit()?;
        }
        if !stale_turn_rowids.is_empty() {
            let _ = tx.execute_batch("INSERT INTO turns_fts(turns_fts) VALUES('optimize');");
        }
    }

    Ok(())
}

/// Deletes a single memory row from `memories_fts` by indexed `rowid` (using `fts_rowid_map`,
/// falling back to a single `SELECT rowid` lookup only if unmapped).
fn delete_memory_fts_row_tx(conn: &Connection, id: &str) -> Result<(), LedgerError> {
    let mapped_rowid: Option<i64> = conn
        .query_row(
            "SELECT fts_rowid FROM fts_rowid_map WHERE table_name = ?1 AND item_id = ?2",
            params![FTS_MAP_TABLE_MEMORIES, id],
            |r| r.get(0),
        )
        .optional()?;
    let mut removed = 0usize;
    if let Some(fts_rowid) = mapped_rowid {
        removed = conn.execute(
            "DELETE FROM memories_fts WHERE rowid = ?1 AND id = ?2",
            params![fts_rowid, id],
        )?;
        conn.execute(
            "DELETE FROM fts_rowid_map WHERE table_name = ?1 AND item_id = ?2",
            params![FTS_MAP_TABLE_MEMORIES, id],
        )?;
    }
    if removed == 0 {
        let fallback_rowids: Vec<i64> = {
            let mut stmt = conn.prepare("SELECT rowid FROM memories_fts WHERE id = ?1")?;
            let rows = stmt
                .query_map(params![id], |r| r.get::<_, i64>(0))?
                .collect::<Result<Vec<_>, _>>()?;
            rows
        };
        for rid in fallback_rowids {
            conn.execute(
                "DELETE FROM memories_fts WHERE rowid = ?1 AND id = ?2",
                params![rid, id],
            )?;
        }
    }
    Ok(())
}

/// Optimizes both FTS5 virtual tables (purging residual segment tombstones) and, for file-backed
/// databases, runs `VACUUM` followed by `PRAGMA wal_checkpoint(TRUNCATE)` so deleted text cannot
/// persist in main DB pages, FTS5 b-trees, or the WAL file.
fn scrub_and_compact_after_delete(conn: &Connection, is_file_backed: bool) {
    if let Err(err) = conn.execute_batch(
        "INSERT INTO memories_fts(memories_fts) VALUES('optimize');\
         INSERT INTO turns_fts(turns_fts) VALUES('optimize');",
    ) {
        warn!(error = %err, "FTS5 optimize after delete failed");
    }
    if is_file_backed {
        if let Err(err) = conn.execute_batch("VACUUM;") {
            warn!(error = %err, "SQLite VACUUM after delete failed");
        }
        if let Err(err) = conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);") {
            warn!(error = %err, "SQLite WAL truncate checkpoint after delete failed");
        }
    }
}

fn find_memory_by_content_or_substring(
    all: &[MemoryItem],
    query: &str,
) -> Result<Option<MemoryItem>, LedgerError> {
    // 3. Exact normalized content match.
    let query_norm = normalize_memory_content(query);
    if let Some(found) = all
        .iter()
        .find(|m| normalize_memory_content(&m.content) == query_norm)
        .cloned()
    {
        return Ok(Some(found));
    }

    // 4. Case-insensitive substring match on `content` (requires >= 3 chars & unique match).
    let needle_lower = query.to_lowercase();
    let needle_chars = needle_lower.chars().count();
    if needle_chars < 3 {
        return Err(LedgerError::InvalidInput(
            "memory forget query must be at least 3 characters (or an exact memory ID)".to_string(),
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
        return Ok(Some(content_matches[0].clone()));
    }

    Err(LedgerError::AmbiguousMemoryQuery {
        query: query.to_string(),
        count: content_matches.len(),
    })
}

fn delete_memory_by_id_tx(tx: &Connection, id: &str) -> Result<(), LedgerError> {
    tx.execute("DELETE FROM memories WHERE id = ?1", params![id])?;
    delete_memory_fts_row_tx(tx, id)?;
    tx.execute(
        "DELETE FROM memory_embeddings WHERE kind = 'memory' AND item_id = ?1",
        params![id],
    )?;
    Ok(())
}

fn format_memory_embed_text(category: &str, content: &str) -> String {
    let clean_cat = sanitize_ledger_text(category, MAX_MEMORY_CATEGORY_CHARS);
    let clean_content = sanitize_ledger_text(content, MAX_MEMORY_CONTENT_CHARS);
    if clean_cat.is_empty() {
        clean_content
    } else if clean_content.is_empty() {
        clean_cat
    } else {
        format!("{clean_cat}: {clean_content}")
    }
}

fn format_turn_embed_text(transcript_raw: &str, reply_text: &str) -> String {
    let clean_transcript = sanitize_ledger_text(transcript_raw, MAX_TURN_EMBED_FIELD_CHARS);
    let clean_reply = sanitize_ledger_text(reply_text, MAX_TURN_EMBED_FIELD_CHARS);
    if clean_reply.is_empty() {
        clean_transcript
    } else if clean_transcript.is_empty() {
        clean_reply
    } else {
        format!("{clean_transcript}\n{clean_reply}")
    }
}

fn compute_median_score(scores: &mut [f32]) -> Option<f32> {
    if scores.is_empty() {
        return None;
    }
    let len = scores.len();
    let mid = len / 2;
    let (_, upper, _) = scores.select_nth_unstable_by(mid, f32::total_cmp);
    let upper_val = *upper;
    if len % 2 == 1 {
        Some(upper_val)
    } else {
        let lower_val = scores[..mid]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        Some(0.5 * (lower_val + upper_val))
    }
}

struct SemanticScanResult {
    scored: Vec<(String, f32)>,
    corpus_median: Option<f32>,
}

fn scan_semantic_embeddings(
    conn: &Connection,
    kind: &str,
    model_ver: &str,
    query_vec: &[f32],
    min_score: f32,
    limit: usize,
) -> Result<SemanticScanResult, LedgerError> {
    if limit == 0 || query_vec.is_empty() {
        return Ok(SemanticScanResult {
            scored: Vec::new(),
            corpus_median: None,
        });
    }
    let query_dims = query_vec.len() as i64;
    let mut stmt = conn.prepare(
        r#"
        SELECT item_id, vec_f16
        FROM memory_embeddings
        WHERE kind = ?1 AND model_ver = ?2 AND dims = ?3
        "#,
    )?;
    let mut rows = stmt.query(params![kind, model_ver, query_dims])?;
    let mut scored: Vec<(String, f32)> = Vec::new();
    let mut all_scores: Vec<f32> = Vec::new();
    while let Some(row) = rows.next()? {
        let item_id: String = row.get(0)?;
        let blob: Vec<u8> = row.get(1)?;
        if let Some(score) = dot_f32_f16_le(query_vec, &blob).filter(|s| s.is_finite()) {
            all_scores.push(score);
            if score >= min_score {
                scored.push((item_id, score));
            }
        }
    }
    let corpus_median = if all_scores.len() >= HYBRID_SEMANTIC_MEDIAN_LIFT_MIN_CORPUS {
        compute_median_score(&mut all_scores)
    } else {
        None
    };
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(limit);
    Ok(SemanticScanResult {
        scored,
        corpus_median,
    })
}

/// Applies strict anti-padding cosine floors, corpus median-lift gating, and top-score relative
/// margins before RRF fusion:
/// - When `corpus_median` is `Some(p50)` (`>= 12` scored embeddings of that kind), mid-band
///   candidates (`< 0.72`) must rise at least `+0.11` above `p50` to reject flat OOV/gibberish
///   isotropic cones while preserving homogeneous high-confidence corpora (`>= 0.72`).
/// - When lexical FTS5 hits are empty: requires `>= HYBRID_SEMANTIC_MIN_SCORE` (`0.62`) AND
///   within `0.10` of the top semantic score.
/// - When lexical FTS5 hits exist: dual-signal items (also in `lexical_ids`) pass at `>= 0.62`,
///   while semantic-only items require BOTH `>= 0.66` AND within `0.08` of the top semantic score.
fn filter_semantic_candidates(
    mut semantic_scored: Vec<(String, f32)>,
    lexical_ids: &[String],
    corpus_median: Option<f32>,
) -> Vec<String> {
    if let Some(median) = corpus_median {
        semantic_scored.retain(|(_, score)| {
            *score >= HYBRID_SEMANTIC_MEDIAN_LIFT_HIGH_CONFIDENCE
                || (*score - median) >= HYBRID_SEMANTIC_MIN_MEDIAN_LIFT - 1e-5
        });
    }
    if semantic_scored.is_empty() {
        return Vec::new();
    }
    let top_score = semantic_scored
        .iter()
        .map(|(_, score)| *score)
        .fold(f32::NEG_INFINITY, f32::max);
    if lexical_ids.is_empty() {
        semantic_scored
            .into_iter()
            .filter(|(_, score)| {
                *score >= HYBRID_SEMANTIC_MIN_SCORE
                    && (top_score - *score) <= HYBRID_SEMANTIC_ONLY_TOP_MARGIN + 1e-5
            })
            .map(|(id, _)| id)
            .collect()
    } else {
        let lexical_set: HashSet<&str> = lexical_ids.iter().map(String::as_str).collect();
        semantic_scored
            .into_iter()
            .filter(|(id, score)| {
                if lexical_set.contains(id.as_str()) {
                    *score >= HYBRID_SEMANTIC_MIN_SCORE
                } else {
                    *score >= HYBRID_SEMANTIC_ONLY_WITH_LEXICAL_MIN_SCORE
                        && (top_score - *score) <= HYBRID_SEMANTIC_WITH_LEXICAL_TOP_MARGIN + 1e-5
                }
            })
            .map(|(id, _)| id)
            .collect()
    }
}

fn is_redacted_text(s: &str) -> bool {
    s.to_ascii_lowercase().contains("[redacted")
}

#[derive(Deserialize)]
struct ToolCallTaintInspect {
    name: String,
    #[serde(default)]
    args: Value,
    #[serde(default)]
    data: Option<Value>,
}

/// Returns `true` if a tool call exposes untrusted external/local content or private recall
/// payloads that must NEVER be indexed into `turns_fts` or `memory_embeddings`.
fn is_tainting_tool_call(name: &str, args: &Value, data: Option<&Value>) -> bool {
    let norm = name.trim().to_ascii_lowercase();
    if norm.starts_with("browser_") {
        return true;
    }
    if matches!(
        norm.as_str(),
        "web_search"
            | "screen_inspect"
            | "read_clipboard"
            | "system_inspect"
            | "get_job_details"
            | "file_preview"
            | "memory_recall"
    ) {
        return true;
    }
    if norm == "bluetooth_control" {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase());
        let data_taint = data
            .and_then(|d| d.get("taint_untrusted"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let has_device_names = data.is_some_and(|d| {
            d.get("devices")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty())
                || d.get("connected")
                    .and_then(Value::as_array)
                    .is_some_and(|a| !a.is_empty())
                || d.get("name")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.trim().is_empty())
        });
        return data_taint
            || has_device_names
            || matches!(action.as_deref(), Some("list" | "status"));
    }
    if norm == "routine_run" {
        return data
            .and_then(|d| d.get("taint_untrusted"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
    }
    if norm == "file_find" {
        if args
            .get("search_content")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return true;
        }
        if let Some(d) = data {
            if d.get("has_snippets")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                return true;
            }
            if let Some(hits) = d.get("hits").and_then(Value::as_array) {
                let any_snippet = hits.iter().any(|hit| {
                    hit.get("snippet")
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.trim().is_empty())
                });
                if any_snippet {
                    return true;
                }
            }
        }
    }
    false
}

fn tool_calls_json_has_taint(tool_calls_json: &str) -> bool {
    let trimmed = tool_calls_json.trim();
    if trimmed.is_empty() || trimmed == "[]" {
        return false;
    }
    match serde_json::from_str::<Vec<ToolCallTaintInspect>>(trimmed) {
        Ok(items) => items
            .iter()
            .any(|tc| is_tainting_tool_call(&tc.name, &tc.args, tc.data.as_ref())),
        // Fail closed on unparseable non-empty tool call telemetry.
        Err(_) => true,
    }
}

/// Returns `true` strictly for completed, non-empty, non-redacted, non-error `gemini_flash` turns
/// (excluding `t0_fixed`, `t0_5_decision:*`, `cancelled`, `error`, and tainted-tool turns).
fn should_index_turn_in_fts(
    route: &str,
    transcript_raw: &str,
    reply_text: Option<&str>,
    error_text: Option<&str>,
    tool_calls: &[ToolResult],
) -> bool {
    if !is_substantive_indexable_turn(route, transcript_raw, reply_text) {
        return false;
    }
    if error_text.is_some_and(|e| !e.trim().is_empty()) {
        return false;
    }
    if tool_calls
        .iter()
        .any(|tc| is_tainting_tool_call(&tc.name, &tc.args, tc.data.as_ref()))
    {
        return false;
    }
    true
}

fn should_index_turn_json(
    route: &str,
    transcript_raw: &str,
    reply_text: Option<&str>,
    error_text: Option<&str>,
    tool_calls_json: &str,
    fts_excluded: bool,
) -> bool {
    if fts_excluded {
        return false;
    }
    if !is_substantive_indexable_turn(route, transcript_raw, reply_text) {
        return false;
    }
    if error_text.is_some_and(|e| !e.trim().is_empty()) {
        return false;
    }
    if tool_calls_json_has_taint(tool_calls_json) {
        return false;
    }
    true
}

/// Returns `true` strictly for completed, non-empty, non-redacted `brain` / legacy `gemini_flash` turns
/// (excluding `t0_fixed`, `t0_5_decision:*`, `cancelled`, and `error` turns).
fn is_substantive_indexable_turn(
    route: &str,
    transcript_raw: &str,
    reply_text: Option<&str>,
) -> bool {
    let route_trimmed = route.trim();
    if route_trimmed != "brain" && route_trimmed != "gemini_flash" {
        return false;
    }
    if transcript_raw.trim().is_empty() {
        return false;
    }
    if is_redacted_text(transcript_raw) {
        return false;
    }
    if reply_text.is_some_and(is_redacted_text) {
        return false;
    }
    true
}

/// Returns `true` iff `child_display` is a direct (depth-1) child path under `root_display`.
fn is_direct_child_display_path(child_display: &str, root_display: &str) -> bool {
    let root_norm = root_display.trim_end_matches('/');
    let child_norm = child_display.trim_end_matches('/');
    if root_norm.is_empty() {
        // Root directory `/`
        child_norm
            .strip_prefix('/')
            .is_some_and(|rest| !rest.is_empty() && !rest.contains('/'))
    } else {
        child_norm
            .strip_prefix(root_norm)
            .and_then(|rest| rest.strip_prefix('/'))
            .is_some_and(|leaf| !leaf.is_empty() && !leaf.contains('/'))
    }
}

/// Prunes up to `max_to_delete` orphaned inactive entities (zero active `valid_to IS NULL` edges
/// AND at least one closed `valid_to IS NOT NULL` edge), oldest `updated_ts_utc` first, collecting
/// all candidate IDs before deleting so `ON DELETE CASCADE` cleans up both project & directory pairs.
fn prune_orphaned_inactive_entities(
    conn: &Connection,
    max_to_delete: usize,
) -> Result<usize, LedgerError> {
    if max_to_delete == 0 {
        return Ok(0);
    }
    let stale_ids: Vec<String> = {
        let mut stmt = conn.prepare(
            r#"
            SELECT e.id
            FROM entities e
            WHERE NOT EXISTS (
                SELECT 1 FROM edges act
                WHERE act.valid_to IS NULL
                  AND (act.src_id = e.id OR act.dst_id = e.id)
            )
            AND EXISTS (
                SELECT 1 FROM edges closed
                WHERE closed.valid_to IS NOT NULL
                  AND (closed.src_id = e.id OR closed.dst_id = e.id)
            )
            ORDER BY e.updated_ts_utc ASC, e.rowid ASC
            LIMIT ?1
            "#,
        )?;
        let rows = stmt
            .query_map(params![max_to_delete as i64], |r| r.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        rows
    };
    if stale_ids.is_empty() {
        return Ok(0);
    }
    let mut del = conn.prepare("DELETE FROM entities WHERE id = ?1")?;
    let mut deleted = 0usize;
    for id in &stale_ids {
        deleted += del.execute(params![id])?;
    }
    Ok(deleted)
}

fn format_graph_display_path(path: &Path) -> String {
    let raw_home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    format_graph_display_path_with_home(path, raw_home.as_deref())
}

fn format_graph_display_path_with_home(path: &Path, home: Option<&Path>) -> String {
    if let Some(raw_home) = home {
        if let Ok(rel) = path.strip_prefix(raw_home) {
            if rel.as_os_str().is_empty() {
                return "~".to_string();
            }
            return format!("~/{}", rel.display());
        }
        if let Ok(canon_home) = fs::canonicalize(raw_home) {
            if let Ok(rel) = path.strip_prefix(&canon_home) {
                if rel.as_os_str().is_empty() {
                    return "~".to_string();
                }
                return format!("~/{}", rel.display());
            }
            if let Ok(canon_path) = fs::canonicalize(path) {
                if let Ok(rel) = canon_path.strip_prefix(&canon_home) {
                    if rel.as_os_str().is_empty() {
                        return "~".to_string();
                    }
                    return format!("~/{}", rel.display());
                }
            }
        }
    }
    path.display().to_string()
}

fn entity_matchable_name<'a>(name: &'a str, kind: &str) -> &'a str {
    if kind.eq_ignore_ascii_case("directory") {
        let trimmed = name.trim_end_matches('/');
        Path::new(trimmed)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty() && *s != "~")
            .unwrap_or("")
    } else {
        name
    }
}

fn split_alnum_segments(lower: &str) -> Vec<String> {
    lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

fn is_generic_relation_token(seg: &str) -> bool {
    matches!(
        seg,
        "at" | "in" | "of" | "to" | "is" | "has" | "uses" | "located" | "prefers"
    )
}

fn entity_exists_by_key(conn: &Connection, canonical_key: &str) -> Result<bool, LedgerError> {
    let clean_key = sanitize_ledger_text(canonical_key, MAX_ENTITY_KEY_CHARS);
    if clean_key.is_empty() {
        return Ok(false);
    }
    let exists: i64 = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM entities WHERE canonical_key = ?1)",
        params![clean_key],
        |r| r.get(0),
    )?;
    Ok(exists != 0)
}

fn is_fts_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "a" | "an"
            | "the"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "am"
            | "do"
            | "does"
            | "did"
            | "i"
            | "me"
            | "my"
            | "we"
            | "our"
            | "you"
            | "your"
            | "it"
            | "its"
            | "to"
            | "of"
            | "in"
            | "on"
            | "at"
            | "for"
            | "with"
            | "about"
            | "what"
            | "which"
            | "who"
            | "how"
            | "when"
            | "where"
            | "this"
            | "that"
            | "there"
            | "please"
    )
}

/// Extracts deduplicated lowercase alphanumeric tokens for safe FTS5 querying.
///
/// Single-character alphanumeric stems stripped from symbolic tokens (e.g. `c++`) are skipped so
/// FTS5 never broad-matches unrelated words; callers fall back to substring search for those.
fn extract_fts_tokens(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    for word in raw.split_whitespace() {
        let has_symbol = word.chars().any(|c| !c.is_alphanumeric());
        for part in word.split(|c: char| !c.is_alphanumeric()) {
            if part.is_empty() {
                continue;
            }
            let lower = part.to_lowercase();
            let char_len = lower.chars().count();
            if has_symbol && char_len <= 1 {
                continue;
            }
            if seen.insert(lower.clone()) {
                out.push(lower);
                if out.len() >= 16 {
                    return out;
                }
            }
        }
    }
    out
}

fn query_has_short_or_symbolic_token(raw: &str) -> bool {
    raw.split_whitespace()
        .any(|word| word.chars().count() <= 2 || word.chars().any(|c| !c.is_alphanumeric()))
}

/// Builds a strictly injection-safe SQLite FTS5 `MATCH` expression from alphanumeric tokens.
///
/// Every token is stripped to strictly alphanumeric characters and double-quoted so FTS5 syntax
/// operators (`AND`, `OR`, `NOT`, `NEAR`, `:`, `^`, `(`, `)`, `*`, `"`) never throw syntax errors.
fn build_safe_fts5_match(tokens: &[String], join_or: bool) -> Option<String> {
    let mut clauses = Vec::new();
    for tok in tokens {
        let clean: String = tok.chars().filter(|c| c.is_alphanumeric()).collect();
        if clean.is_empty() {
            continue;
        }
        if clean.chars().count() >= 3 {
            clauses.push(format!("\"{clean}\"*"));
        } else {
            clauses.push(format!("\"{clean}\""));
        }
    }
    if clauses.is_empty() {
        return None;
    }
    let sep = if join_or { " OR " } else { " AND " };
    Some(clauses.join(sep))
}

fn recency_boost_from_ts(ts_utc: &str, now: DateTime<Utc>, half_life_days: f64) -> f64 {
    let Ok(dt) = DateTime::parse_from_rfc3339(ts_utc) else {
        return 0.0;
    };
    let age_secs = now
        .signed_duration_since(dt.with_timezone(&Utc))
        .num_seconds()
        .max(0) as f64;
    let age_days = age_secs / 86_400.0;
    0.5 / (1.0 + age_days / half_life_days.max(1.0))
}

fn truncate_excerpt(input: &str, max_chars: usize) -> String {
    if max_chars == 0 || input.is_empty() {
        return String::new();
    }
    let cleaned = sanitize_ledger_text(input, max_chars + 1);
    if cleaned.chars().count() <= max_chars {
        return cleaned;
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let mut out: String = cleaned.chars().take(max_chars - 1).collect();
    while out.ends_with(' ') {
        out.pop();
    }
    out.push('…');
    out
}

struct EdgeUpsert<'a> {
    src_id: &'a str,
    rel: &'a str,
    dst_id: &'a str,
    weight: f64,
    source: &'a str,
    supersede_prior: bool,
    now_ts: &'a str,
}

fn upsert_entity_conn(
    conn: &Connection,
    kind: &str,
    name: &str,
    canonical_key: &str,
    metadata_json: &str,
    now_ts: &str,
) -> Result<EntityNode, LedgerError> {
    let clean_kind = sanitize_ledger_text(kind, MAX_ENTITY_KIND_CHARS).to_ascii_lowercase();
    if clean_kind.is_empty() {
        return Err(LedgerError::InvalidInput(
            "entity kind cannot be empty".to_string(),
        ));
    }
    let clean_name = sanitize_ledger_text(name, MAX_ENTITY_NAME_CHARS);
    if clean_name.is_empty() {
        return Err(LedgerError::InvalidInput(
            "entity name cannot be empty".to_string(),
        ));
    }
    let clean_key = sanitize_ledger_text(canonical_key, MAX_ENTITY_KEY_CHARS);
    if clean_key.is_empty() {
        return Err(LedgerError::InvalidInput(
            "entity canonical_key cannot be empty".to_string(),
        ));
    }
    let clean_meta_raw = sanitize_ledger_text(metadata_json, MAX_ENTITY_METADATA_CHARS);
    let clean_meta = if clean_meta_raw.is_empty() {
        "{}".to_string()
    } else {
        serde_json::from_str::<Value>(&clean_meta_raw).map_err(|_| {
            LedgerError::InvalidInput("entity metadata_json must be valid JSON".to_string())
        })?;
        clean_meta_raw
    };

    let existing_id: Option<String> = conn
        .query_row(
            "SELECT id FROM entities WHERE canonical_key = ?1",
            params![clean_key],
            |r| r.get(0),
        )
        .optional()?;

    if let Some(id) = existing_id {
        conn.execute(
            "UPDATE entities SET kind = ?1, name = ?2, metadata_json = ?3, updated_ts_utc = ?4 WHERE id = ?5",
            params![clean_kind, clean_name, clean_meta, now_ts, id],
        )?;
        return Ok(EntityNode {
            id,
            kind: clean_kind,
            name: clean_name,
            canonical_key: clean_key,
            metadata_json: clean_meta,
            updated_ts_utc: now_ts.to_string(),
        });
    }

    let count: i64 = conn.query_row("SELECT COUNT(*) FROM entities", [], |r| r.get(0))?;
    if count >= MAX_STORED_ENTITIES as i64 {
        return Err(LedgerError::InvalidInput(format!(
            "entity limit reached ({MAX_STORED_ENTITIES}); prune older entities first"
        )));
    }

    let node = EntityNode {
        id: Uuid::new_v4().to_string(),
        kind: clean_kind,
        name: clean_name,
        canonical_key: clean_key,
        metadata_json: clean_meta,
        updated_ts_utc: now_ts.to_string(),
    };
    conn.execute(
        r#"
        INSERT INTO entities (id, kind, name, canonical_key, metadata_json, updated_ts_utc)
        VALUES (?1, ?2, ?3, ?4, ?5, ?6)
        "#,
        params![
            node.id,
            node.kind,
            node.name,
            node.canonical_key,
            node.metadata_json,
            node.updated_ts_utc,
        ],
    )?;
    Ok(node)
}

fn upsert_edge_conn(conn: &Connection, req: &EdgeUpsert<'_>) -> Result<EntityEdge, LedgerError> {
    let clean_src = sanitize_ledger_text(req.src_id, 64);
    let clean_dst = sanitize_ledger_text(req.dst_id, 64);
    if clean_src.is_empty() || clean_dst.is_empty() {
        return Err(LedgerError::InvalidInput(
            "edge src_id and dst_id cannot be empty".to_string(),
        ));
    }
    let clean_rel = sanitize_ledger_text(req.rel, MAX_EDGE_REL_CHARS).to_ascii_lowercase();
    if clean_rel.is_empty() {
        return Err(LedgerError::InvalidInput(
            "edge relation cannot be empty".to_string(),
        ));
    }
    let raw_source = sanitize_ledger_text(req.source, MAX_EDGE_SOURCE_CHARS);
    let clean_source = if raw_source.is_empty() {
        "system".to_string()
    } else {
        raw_source
    };
    let clean_weight = if req.weight.is_finite() && req.weight >= 0.0 {
        req.weight
    } else {
        1.0
    };

    if req.supersede_prior {
        conn.execute(
            r#"
            UPDATE edges
            SET valid_to = ?1
            WHERE src_id = ?2
              AND rel = ?3
              AND dst_id != ?4
              AND valid_to IS NULL
            "#,
            params![req.now_ts, clean_src, clean_rel, clean_dst],
        )?;
    }

    let existing_active: Option<(String, String)> = conn
        .query_row(
            r#"
            SELECT id, valid_from
            FROM edges
            WHERE src_id = ?1
              AND rel = ?2
              AND dst_id = ?3
              AND valid_to IS NULL
            LIMIT 1
            "#,
            params![clean_src, clean_rel, clean_dst],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?;

    if let Some((id, valid_from)) = existing_active {
        conn.execute(
            "UPDATE edges SET weight = ?1, source = ?2 WHERE id = ?3",
            params![clean_weight, clean_source, id],
        )?;
        return Ok(EntityEdge {
            id,
            src_id: clean_src,
            rel: clean_rel,
            dst_id: clean_dst,
            weight: clean_weight,
            source: clean_source,
            valid_from,
            valid_to: None,
        });
    }

    let edge = EntityEdge {
        id: Uuid::new_v4().to_string(),
        src_id: clean_src,
        rel: clean_rel,
        dst_id: clean_dst,
        weight: clean_weight,
        source: clean_source,
        valid_from: req.now_ts.to_string(),
        valid_to: None,
    };
    conn.execute(
        r#"
        INSERT INTO edges (id, src_id, rel, dst_id, weight, source, valid_from, valid_to)
        VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, NULL)
        "#,
        params![
            edge.id,
            edge.src_id,
            edge.rel,
            edge.dst_id,
            edge.weight,
            edge.source,
            edge.valid_from,
        ],
    )?;
    Ok(edge)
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
pub(crate) fn set_db_permissions_0600(db_path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;

    let mode = fs::Permissions::from_mode(0o600);
    match fs::symlink_metadata(db_path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(std::io::Error::new(
                ErrorKind::InvalidInput,
                "refusing to set permissions on symlinked SQLite database",
            ));
        }
        Ok(_) => fs::set_permissions(db_path, mode.clone())?,
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(err) => return Err(err),
    }
    for suffix in ["-wal", "-shm"] {
        let mut sidecar_os = db_path.as_os_str().to_os_string();
        sidecar_os.push(suffix);
        let sidecar_path = PathBuf::from(sidecar_os);
        if let Ok(meta) = fs::symlink_metadata(&sidecar_path) {
            if !meta.file_type().is_symlink() && meta.is_file() {
                let _ = fs::set_permissions(&sidecar_path, mode.clone());
            }
        }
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
            model_id: if route == RouteKind::Brain {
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

        let conn = ledger.writer.lock().unwrap();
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
            "fts_excluded",
            "cache_read_tokens",
            "cache_creation_tokens",
            "web_search_requests",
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
            RouteKind::Brain,
            800,
            Some(250),
        );
        new_turn.thread_id = Some("thread-xyz".to_string());
        new_turn.discourse_mode = Some("continue_thread".to_string());
        new_turn.decision_json =
            Some(r#"{"model":"gemini-decision-1","ms":215,"fired_reflex":false}"#.to_string());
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
        reflex_turn.decision_json =
            Some(r#"{"model":"gemini-decision-1","ms":220,"fired_reflex":true}"#.to_string());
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
        assert!(all[1]
            .decision_json
            .as_deref()
            .unwrap()
            .contains("gemini-decision-1"));
        assert_eq!(
            all[2].route,
            RouteKind::T05Decision("volume_down".to_string())
        );
        assert_eq!(all[2].decision_ms, Some(220));

        // Re-opening again is 100% idempotent.
        drop(ledger);
        let reopened = Ledger::open(&db_path).unwrap();
        assert_eq!(reopened.all_turns().unwrap().len(), 3);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn migrates_legacy_db_adding_cache_and_web_search_columns_with_zero_defaults() {
        let dir =
            std::env::temp_dir().join(format!("orca-ledger-cache-mig-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("ledger.db");

        // Create a legacy 33-column `turns` table (lacking cache_read_tokens,
        // cache_creation_tokens, and web_search_requests) with existing cloud & local rows.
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
                  correction_note TEXT,
                  thread_id TEXT,
                  discourse_mode TEXT,
                  decision_json TEXT,
                  decision_ms INTEGER,
                  fts_excluded INTEGER NOT NULL DEFAULT 0
                );
                INSERT INTO turns (
                  id, ts_utc, session_id, trigger_mode, transcript_raw,
                  route, model_id, prompt_tokens, completion_tokens,
                  tool_calls_json, reply_text
                ) VALUES (
                  'legacy-cloud-1', '2026-12-01T10:00:00Z', 'sess-legacy', 'cli_text',
                  'summarize my notes', 'gemini_flash', 'gemini-3.5-flash-lite',
                  2000, 400, '[]', 'Here is the summary.'
                );
                "#,
            )
            .unwrap();
        }

        // Opening via Ledger runs idempotent ALTER TABLE migration without losing legacy data.
        let ledger = Ledger::open(&db_path).unwrap();
        let legacy_snap = ledger.query_usage_snapshot(None).unwrap();
        assert_eq!(legacy_snap.total_turns, 1);
        assert_eq!(legacy_snap.cloud_turns, 1);
        assert_eq!(legacy_snap.tokens_by_model.len(), 1);
        let legacy_model = &legacy_snap.tokens_by_model[0];
        assert_eq!(legacy_model.model_id, "gemini-3.5-flash-lite");
        assert_eq!(legacy_model.prompt_tokens, 2000);
        assert_eq!(legacy_model.completion_tokens, 400);
        assert_eq!(legacy_model.cache_read_tokens, 0);
        assert_eq!(legacy_model.cache_creation_tokens, 0);
        assert_eq!(legacy_model.web_search_requests, 0);
        assert_eq!(
            ledger.get_turn_cache_usage("legacy-cloud-1").unwrap(),
            Some(TurnCacheUsage::default())
        );

        // Insert a Claude turn via `insert_turn_with_cache` and a second turn updated via
        // `record_turn_cache_usage`, verifying per-model aggregation and idempotent re-open.
        let mut claude_turn_1 = sample_turn(
            "claude-0001",
            "2026-12-01T11:00:00Z",
            RouteKind::Brain,
            600,
            Some(1_000),
        );
        claude_turn_1.model_id = Some("claude-haiku-5-5".to_string());
        claude_turn_1.completion_tokens = Some(250);
        claude_turn_1.tool_calls.clear();
        ledger
            .insert_turn_with_cache(
                &claude_turn_1,
                true,
                TurnCacheUsage {
                    cache_read_tokens: Some(4_500),
                    cache_creation_tokens: Some(6_000),
                    web_search_requests: Some(2),
                },
            )
            .unwrap();

        let mut claude_turn_2 = sample_turn(
            "claude-0002",
            "2026-12-01T11:05:00Z",
            RouteKind::Brain,
            450,
            Some(500),
        );
        claude_turn_2.model_id = Some("claude-haiku-5-5".to_string());
        claude_turn_2.completion_tokens = Some(150);
        claude_turn_2.tool_calls.clear();
        ledger.insert_turn(&claude_turn_2).unwrap();
        assert!(ledger
            .record_turn_cache_usage("claude-0002", Some(5_500), Some(0), Some(1))
            .unwrap());
        assert!(!ledger
            .record_turn_cache_usage("nonexistent-id", Some(100), None, None)
            .unwrap());

        let snap = ledger.query_usage_snapshot(None).unwrap();
        assert_eq!(snap.total_turns, 3);
        assert_eq!(snap.web_search_calls, 3);

        let claude = snap
            .tokens_by_model
            .iter()
            .find(|m| m.model_id == "claude-haiku-5-5")
            .expect("claude-haiku-5-5 usage entry");
        assert_eq!(claude.prompt_tokens, 1_500);
        assert_eq!(claude.completion_tokens, 400);
        assert_eq!(claude.cache_read_tokens, 10_000);
        assert_eq!(claude.cache_creation_tokens, 6_000);
        assert_eq!(claude.web_search_requests, 3);

        let gemini = snap
            .tokens_by_model
            .iter()
            .find(|m| m.model_id == "gemini-3.5-flash-lite")
            .expect("legacy gemini entry preserved");
        assert_eq!(gemini.prompt_tokens, 2_000);
        assert_eq!(gemini.completion_tokens, 400);
        assert_eq!(gemini.cache_read_tokens, 0);
        assert_eq!(gemini.cache_creation_tokens, 0);
        assert_eq!(gemini.web_search_requests, 0);

        // Re-opening is 100% idempotent and preserves all rows & cache metrics.
        drop(ledger);
        let reopened = Ledger::open(&db_path).unwrap();
        assert_eq!(reopened.all_turns().unwrap().len(), 3);
        let reopened_snap = reopened.query_usage_snapshot(None).unwrap();
        let claude_after = reopened_snap
            .tokens_by_model
            .iter()
            .find(|m| m.model_id == "claude-haiku-5-5")
            .unwrap();
        assert_eq!(claude_after.cache_read_tokens, 10_000);
        assert_eq!(claude_after.cache_creation_tokens, 6_000);
        assert_eq!(claude_after.web_search_requests, 3);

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
            RouteKind::Brain,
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
            RouteKind::Brain,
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
            RouteKind::Brain,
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
        t2.decision_json =
            Some(r#"{"model":"gemini-decision-1","ms":180,"fired_reflex":true}"#.to_string());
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
        let stats = ledger
            .export_dataset_at(&training_path, &opts, now)
            .unwrap();
        assert_eq!(stats.rows_exported, 2);
        assert_eq!(stats.rows_skipped, 2); // t_old (too old + no decision) and t_err (error)
        assert!(stats.redactions_applied >= 9);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&training_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(
                mode, 0o600,
                "exported dataset file must have 0600 permissions"
            );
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
        assert_eq!(out1["route"], "brain");
        assert!(out1["matched_rule"].is_null());
        assert_eq!(out1["discourse_mode"], "new_topic");
        assert_eq!(out1["model_id"], "gemini-3.8-flash");
        assert_eq!(out1["has_error"], false);
        assert_eq!(
            out1["reply_text"],
            "Sent details to [REDACTED_EMAIL] from [REDACTED_IP]."
        );
        let tc1 = out1["tool_calls"][0].as_object().unwrap();
        assert_eq!(
            tc1.len(),
            5,
            "tool_calls[*] must contain ONLY name, args, risk, ok, exec_ms"
        );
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
            fs::read_to_string(&raw_path)
                .unwrap()
                .lines()
                .next()
                .unwrap(),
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
        assert!(
            count >= 15,
            "expected >=15 redactions, got {count}: {clean}"
        );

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
            RouteKind::Brain,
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
            .save_memory_at(
                "2026-11-29T09:00:00Z",
                "work",
                "Main repo is ~/Work/orca",
                false,
            )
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
        assert!(ledger.search_memories("zqtoken", 10).unwrap().len() == 1);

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
        let exact = ledger
            .forget_memory("I prefer dark theme")
            .unwrap()
            .unwrap();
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
                RouteKind::Brain,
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
                RouteKind::Brain,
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
                RouteKind::Brain,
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
                RouteKind::Brain,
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
            let conn = ledger.writer.lock().unwrap();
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

    #[test]
    fn memories_fts_ranked_search_injection_safety_sync_and_backfill() {
        let ledger = Ledger::open_in_memory().unwrap();

        let m_rust_rich = ledger
            .save_memory_at(
                "2026-11-28T08:00:00Z",
                "rust",
                "Rust borrow checker workflow and Rust cargo clippy lints",
                false,
            )
            .unwrap();
        let m_rust_brief = ledger
            .save_memory_at(
                "2026-11-29T08:00:00Z",
                "notes",
                "Quick rust tip for macros",
                false,
            )
            .unwrap();
        let m_cpp = ledger
            .save_memory_at(
                "2026-11-29T09:00:00Z",
                "dev",
                "Desktop GUI apps use C++20 and Qt Quick",
                false,
            )
            .unwrap();
        let m_coffee = ledger
            .save_memory_at(
                "2026-11-29T10:00:00Z",
                "drinks",
                "Favorite coffee is oat cortado",
                true,
            )
            .unwrap();

        // BM25 ranks multi-occurrence + category match above single brief mention.
        let rust_hits = ledger.search_memories_ranked("rust clippy", 5).unwrap();
        assert!(!rust_hits.is_empty());
        assert_eq!(rust_hits[0].id, m_rust_rich.id);
        assert!(rust_hits.iter().any(|m| m.id == m_rust_brief.id));
        assert!(!rust_hits.iter().any(|m| m.id == m_coffee.id));

        // Pinned/recency boost breaks ties cleanly.
        let ed_old = ledger
            .save_memory_at("2026-10-01T08:00:00Z", "tools", "Uses helix editor", false)
            .unwrap();
        let ed_pin = ledger
            .save_memory_at("2026-10-01T08:00:00Z", "tools", "Uses neovim editor", true)
            .unwrap();
        let ed_hits = ledger.search_memories_ranked("editor", 5).unwrap();
        assert_eq!(ed_hits.len(), 2);
        assert_eq!(ed_hits[0].id, ed_pin.id);
        assert_eq!(ed_hits[1].id, ed_old.id);

        // Short/symbolic fallback finds "c++" without throwing FTS errors or false-matching coffee.
        let cpp_hits = ledger.search_memories_ranked("c++", 5).unwrap();
        assert_eq!(cpp_hits.len(), 1);
        assert_eq!(cpp_hits[0].id, m_cpp.id);

        // Punctuation and FTS5 operator injection safety: NEVER errors!
        for nasty in [
            "\"coffee\" OR NOT (1:2) ^* NEAR/3",
            "AND OR NOT NEAR:",
            "(((()))) \"\"\" *** ::: ^^^",
            "%_%",
            "cortado:drinks* -bad +good",
        ] {
            let res = ledger.search_memories_ranked(nasty, 5);
            assert!(res.is_ok(), "FTS5 query '{nasty}' must not error: {res:?}");
        }
        let coffee_inj = ledger
            .search_memories_ranked("coffee OR NOT (1:2) ^*", 5)
            .unwrap();
        assert!(coffee_inj.iter().any(|m| m.id == m_coffee.id));

        // Dedup UPDATE keeps `memories_fts` strictly synchronized (old category removed, new added).
        let updated = ledger
            .save_memory_at(
                "2026-11-30T10:00:00Z",
                "beverage",
                "Favorite coffee is oat cortado",
                true,
            )
            .unwrap();
        assert_eq!(updated.id, m_coffee.id);
        assert!(ledger
            .search_memories_ranked("drinks", 5)
            .unwrap()
            .is_empty());
        let by_new_cat = ledger.search_memories_ranked("beverage", 5).unwrap();
        assert_eq!(by_new_cat.len(), 1);
        assert_eq!(by_new_cat[0].id, m_coffee.id);

        // `forget_memory` removes rows from both `memories` and `memories_fts`.
        let forgotten = ledger.forget_memory(&m_coffee.id).unwrap().unwrap();
        assert_eq!(forgotten.id, m_coffee.id);
        assert!(ledger
            .search_memories_ranked("cortado", 5)
            .unwrap()
            .is_empty());
        {
            let conn = ledger.writer.lock().unwrap();
            let fts_count: i64 = conn
                .query_row("SELECT COUNT(*) FROM memories_fts", [], |r| r.get(0))
                .unwrap();
            let mem_count: i64 = conn
                .query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))
                .unwrap();
            assert_eq!(fts_count, mem_count);
        }

        // Startup backfill migration on a legacy DB missing `memories_fts`.
        let dir = std::env::temp_dir().join(format!("orca-mem-fts-mig-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("ledger.db");
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                r#"
                CREATE TABLE memories (
                    id TEXT PRIMARY KEY,
                    ts_utc TEXT NOT NULL,
                    updated_ts_utc TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0
                );
                INSERT INTO memories VALUES (
                    'legacy-mem-1', '2026-11-01T00:00:00Z', '2026-11-01T00:00:00Z',
                    'prefs', 'Prefers dark terminal theme with jetbrains mono font', 1
                );
                "#,
            )
            .unwrap();
        }
        let migrated = Ledger::open(&db_path).unwrap();
        let hits = migrated.search_memories_ranked("jetbrains", 5).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "legacy-mem-1");

        // Re-opening is 100% idempotent (zero duplicate rows in `memories_fts`).
        drop(migrated);
        let reopened = Ledger::open(&db_path).unwrap();
        {
            let conn = reopened.writer.lock().unwrap();
            let fts_rows: i64 = conn
                .query_row("SELECT COUNT(*) FROM memories_fts", [], |r| r.get(0))
                .unwrap();
            assert_eq!(fts_rows, 1);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn turns_fts_episodic_recall_skips_t0_and_redacted_respects_purge_and_backfills() {
        let now = DateTime::parse_from_rfc3339("2026-11-30T12:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let ledger = Ledger::open_in_memory().unwrap();

        // Save a personal memory to verify turn purge preserves user memories & memories_fts.
        ledger
            .save_memory("prefs", "Always keep memory across turn purges", true)
            .unwrap();

        // Empty query returns empty cleanly.
        assert!(ledger.search_past_turns("", 5).unwrap().is_empty());
        assert!(ledger.search_past_turns("   ", 5).unwrap().is_empty());

        // 1. T0 fixed, cancelled, error, and T0.5 decision reflex turns -> MUST NOT be indexed in `turns_fts`.
        let mut t0 = sample_turn(
            "ep-t0-0001",
            "2026-11-29T10:00:00Z",
            RouteKind::T0Fixed,
            80,
            None,
        );
        t0.transcript_raw = "quantum flux workspace switch".to_string();
        t0.reply_text = Some("Switched workspace for quantum flux.".to_string());
        ledger.insert_turn(&t0).unwrap();

        let mut t_err = sample_turn(
            "ep-err-0001",
            "2026-11-29T10:01:00Z",
            RouteKind::Error,
            90,
            None,
        );
        t_err.transcript_raw = "quantum private clipboard failed turn".to_string();
        t_err.reply_text = Some("Request failed due to timeout.".to_string());
        ledger.insert_turn(&t_err).unwrap();

        let mut t_dec = sample_turn(
            "ep-dec-0001",
            "2026-11-29T10:02:00Z",
            RouteKind::T05Decision("volume_up".to_string()),
            150,
            None,
        );
        t_dec.transcript_raw = "quantum turn up the volume".to_string();
        t_dec.reply_text = Some("Volume raised.".to_string());
        ledger.insert_turn(&t_dec).unwrap();

        let mut t_can = sample_turn(
            "ep-can-0001",
            "2026-11-29T10:03:00Z",
            RouteKind::Cancelled,
            50,
            None,
        );
        t_can.transcript_raw = "quantum cancelled query".to_string();
        t_can.reply_text = None;
        ledger.insert_turn(&t_can).unwrap();

        // 2. Redacted privacy turn (transcript or reply contains `[REDACTED` / `[redacted in privacy mode]`) -> MUST NOT be indexed.
        let mut t_red1 = sample_turn(
            "ep-red-0001",
            "2026-11-29T10:05:00Z",
            RouteKind::Brain,
            400,
            Some(100),
        );
        t_red1.transcript_raw = "check secret quantum password".to_string();
        t_red1.reply_text = Some("[redacted in privacy mode]".to_string());
        ledger.insert_turn(&t_red1).unwrap();

        let mut t_red2 = sample_turn(
            "ep-red-0002",
            "2026-11-29T10:06:00Z",
            RouteKind::Brain,
            400,
            Some(100),
        );
        t_red2.transcript_raw = "[REDACTED] quantum query".to_string();
        t_red2.reply_text = Some("Done.".to_string());
        ledger.insert_turn(&t_red2).unwrap();

        // 3. Old substantive GeminiFlash turn (20 days ago).
        let mut t_old = sample_turn(
            "ep-old-0001",
            "2026-11-10T10:00:00Z",
            RouteKind::Brain,
            500,
            Some(200),
        );
        t_old.transcript_raw = "explain sqlite wal checkpoint tuning".to_string();
        t_old.reply_text = Some("WAL mode checkpoints automatically every 1000 pages.".to_string());
        ledger.insert_turn(&t_old).unwrap();

        // 4. Recent substantive GeminiFlash turn with very long transcript & reply (> 200 chars).
        let mut t_long = sample_turn(
            "ep-long-0001",
            "2026-11-29T11:00:00Z",
            RouteKind::Brain,
            650,
            Some(250),
        );
        t_long.transcript_raw = format!(
            "summarize quantum benchmark results for pipeline {}",
            "z".repeat(260)
        );
        t_long.reply_text = Some(format!(
            "Quantum benchmark pipeline completed in 4ms with details {}",
            "y".repeat(260)
        ));
        ledger.insert_turn(&t_long).unwrap();

        // Only the substantive non-T0 non-redacted turn matches "quantum".
        let q_hits = ledger.search_past_turns("quantum", 10).unwrap();
        assert_eq!(q_hits.len(), 1);
        assert_eq!(q_hits[0].id, t_long.id);
        assert_eq!(q_hits[0].route, "brain");
        assert!(q_hits[0].transcript.chars().count() <= MAX_EPISODIC_EXCERPT_CHARS);
        assert!(q_hits[0].reply.chars().count() <= MAX_EPISODIC_EXCERPT_CHARS);
        assert!(q_hits[0].transcript.ends_with('…'));
        assert!(q_hits[0].reply.ends_with('…'));

        // FTS5 operator injection safety on `search_past_turns`.
        let safe_inj = ledger
            .search_past_turns("quantum OR NOT (bad:query) ^* \"\"", 5)
            .unwrap();
        assert_eq!(safe_inj.len(), 1);
        assert_eq!(safe_inj[0].id, t_long.id);

        // `purge_older_than_at(7, now)` removes `t_old` from `turns_fts` while keeping `t_long`.
        assert_eq!(ledger.search_past_turns("checkpoint", 5).unwrap().len(), 1);
        assert_eq!(ledger.purge_older_than_at(7, now).unwrap(), 1);
        assert!(ledger
            .search_past_turns("checkpoint", 5)
            .unwrap()
            .is_empty());
        assert_eq!(ledger.search_past_turns("quantum", 5).unwrap().len(), 1);

        // `purge_at(None, now)` clears ALL turns & `turns_fts`, preserving `memories` & `memories_fts`.
        assert!(ledger.purge_at(None, now).unwrap() >= 1);
        assert!(ledger.search_past_turns("quantum", 5).unwrap().is_empty());
        {
            let conn = ledger.writer.lock().unwrap();
            let turns_fts_cnt: i64 = conn
                .query_row("SELECT COUNT(*) FROM turns_fts", [], |r| r.get(0))
                .unwrap();
            assert_eq!(turns_fts_cnt, 0);
        }
        assert_eq!(
            ledger
                .search_memories_ranked("turn purges", 5)
                .unwrap()
                .len(),
            1
        );

        // Startup backfill migration for pre-existing turns skips `t0_fixed` and `[REDACTED]`.
        let dir = std::env::temp_dir().join(format!("orca-turns-fts-mig-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("ledger.db");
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
                INSERT INTO turns (id, ts_utc, session_id, trigger_mode, transcript_raw, route, tool_calls_json, reply_text)
                VALUES
                  ('leg-t0', '2026-11-28T09:00:00Z', 's1', 'cli_text', 'nebula toggle', 't0_fixed', '[]', 'Toggled.'),
                  ('leg-err', '2026-11-28T09:00:30Z', 's1', 'cli_text', 'nebula failed sensitive request', 'error', '[]', 'Request failed.'),
                  ('leg-dec', '2026-11-28T09:00:45Z', 's1', 'cli_text', 'nebula turn it up', 't0_5_decision:volume_up', '[]', 'Volume up.'),
                  ('leg-red', '2026-11-28T09:01:00Z', 's1', 'cli_text', 'nebula secret', 'gemini_flash', '[]', '[redacted in privacy mode]'),
                  ('leg-ok', '2026-11-28T09:02:00Z', 's1', 'cli_text', 'explain nebula rendering architecture', 'gemini_flash', '[]', 'Nebula renders vector paths on GPU.');
                "#,
            )
            .unwrap();
        }
        let migrated = Ledger::open(&db_path).unwrap();
        let hits = migrated.search_past_turns("nebula", 5).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "leg-ok");

        // Simulate stale pre-fix `error` / `t0_5_decision:*` rows in a legacy `user_version = 0` DB;
        // reopening migrates and prunes them.
        {
            let conn = migrated.writer.lock().unwrap();
            conn.execute(
                "INSERT INTO turns_fts (id, transcript_raw, reply_text) VALUES ('leg-err', 'nebula failed sensitive request', 'Request failed.')",
                [],
            )
            .unwrap();
            conn.pragma_update(None, "user_version", 0).unwrap();
        }
        drop(migrated);

        // Idempotent reopen produces zero duplicate FTS rows and prunes stale non-gemini_flash rows.
        let reopened = Ledger::open(&db_path).unwrap();
        {
            let conn = reopened.writer.lock().unwrap();
            let count: i64 = conn
                .query_row("SELECT COUNT(*) FROM turns_fts", [], |r| r.get(0))
                .unwrap();
            assert_eq!(count, 1);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn entity_graph_temporal_superseding_query_cap_cascade_and_work_scan() {
        let ledger = Ledger::open_in_memory().unwrap();

        // `$HOME` display-path normalization strips raw home prefix cleanly to `~/...`.
        let fake_home = Path::new("/tmp/fake-home-dir");
        assert_eq!(
            format_graph_display_path_with_home(
                Path::new("/tmp/fake-home-dir/Work/alpha-rust"),
                Some(fake_home)
            ),
            "~/Work/alpha-rust"
        );
        assert_eq!(
            format_graph_display_path_with_home(fake_home, Some(fake_home)),
            "~"
        );
        assert_eq!(
            format_graph_display_path_with_home(Path::new("/opt/other/app"), Some(fake_home)),
            "/opt/other/app"
        );

        // Sanitization & canonical_key dedup on `upsert_entity`.
        let user = ledger
            .upsert_entity("User", "Default\u{202E} Profile\n", "user:primary", "{}")
            .unwrap();
        assert_eq!(user.kind, "user");
        assert_eq!(user.name, "Default Profile");
        assert!(!user.name.contains('\u{202E}'));

        let user_updated = ledger
            .upsert_entity(
                "user",
                "Primary Operator",
                "user:primary",
                r#"{"role":"dev"}"#,
            )
            .unwrap();
        assert_eq!(user_updated.id, user.id);
        assert_eq!(user_updated.name, "Primary Operator");

        let vim = ledger
            .upsert_entity("tool", "Vim", "tool:vim", "{}")
            .unwrap();
        let neovim = ledger
            .upsert_entity("tool", "Neovim", "tool:neovim", "{}")
            .unwrap();
        let ghostty = ledger
            .upsert_entity("tool", "Ghostty", "tool:ghostty", "{}")
            .unwrap();

        // Temporal superseding: `prefers_editor` switches from Vim -> Neovim without erasing history.
        let e_vim = ledger
            .upsert_edge(&user.id, "prefers_editor", &vim.id, 1.0, "memory", true)
            .unwrap();
        assert!(e_vim.valid_to.is_none());

        let e_nvim = ledger
            .upsert_edge(&user.id, "prefers_editor", &neovim.id, 2.0, "memory", true)
            .unwrap();
        assert!(e_nvim.valid_to.is_none());

        // Old edge must still exist in `edges` with `valid_to IS NOT NULL`.
        {
            let conn = ledger.writer.lock().unwrap();
            let old_valid_to: Option<String> = conn
                .query_row(
                    "SELECT valid_to FROM edges WHERE id = ?1",
                    params![e_vim.id],
                    |r| r.get(0),
                )
                .unwrap();
            assert!(
                old_valid_to.is_some(),
                "superseded edge must have valid_to populated"
            );
            let total_edges: i64 = conn
                .query_row("SELECT COUNT(*) FROM edges", [], |r| r.get(0))
                .unwrap();
            assert_eq!(total_edges, 2);
        }

        // Non-superseding edge coexists cleanly.
        ledger
            .upsert_edge(&user.id, "uses_terminal", &ghostty.id, 1.5, "memory", false)
            .unwrap();

        // `query_graph_facts` returns ONLY active edges (Vim excluded, Neovim & Ghostty present).
        let top_all = ledger.query_graph_facts(None, 10).unwrap();
        assert_eq!(top_all.len(), 2);
        assert_eq!(top_all[0].object, "Neovim"); // highest weight 2.0
        assert_eq!(top_all[1].object, "Ghostty"); // weight 1.5
        assert!(top_all.iter().all(|f| f.object != "Vim"));

        // Query-conditioned graph lookup matches on relation/object tokens.
        let term_facts = ledger.query_graph_facts(Some("terminal"), 5).unwrap();
        assert_eq!(term_facts.len(), 1);
        assert_eq!(term_facts[0].object, "Ghostty");

        // ON DELETE CASCADE removes edges when an entity is deleted.
        {
            let conn = ledger.writer.lock().unwrap();
            conn.execute("DELETE FROM entities WHERE id = ?1", params![ghostty.id])
                .unwrap();
        }
        let after_cascade = ledger.query_graph_facts(None, 10).unwrap();
        assert_eq!(after_cascade.len(), 1);
        assert_eq!(after_cascade[0].object, "Neovim");

        // `sync_work_project_entities` on a temporary work directory.
        let work_root = std::env::temp_dir().join(format!("orca-work-scan-{}", Uuid::new_v4()));
        fs::create_dir_all(&work_root).unwrap();

        let alpha = work_root.join("alpha-rust");
        fs::create_dir_all(alpha.join("nested-sub")).unwrap();
        fs::write(alpha.join("Cargo.toml"), "[package]\nname = \"alpha\"\n").unwrap();
        fs::write(alpha.join("nested-sub").join("package.json"), "{}").unwrap();

        let beta = work_root.join("beta-hybrid");
        fs::create_dir_all(&beta).unwrap();
        fs::write(beta.join("Cargo.toml"), "[package]\n").unwrap();
        fs::write(beta.join("package.json"), "{}").unwrap();

        let gamma = work_root.join("gamma-py");
        fs::create_dir_all(&gamma).unwrap();
        fs::write(gamma.join("pyproject.toml"), "[project]\n").unwrap();

        let delta = work_root.join("delta-go");
        fs::create_dir_all(&delta).unwrap();
        fs::write(delta.join("go.mod"), "module example.com/delta\n").unwrap();

        let epsilon = work_root.join("epsilon-cpp");
        fs::create_dir_all(&epsilon).unwrap();
        fs::write(
            epsilon.join("CMakeLists.txt"),
            "cmake_minimum_required(VERSION 3.20)\n",
        )
        .unwrap();

        // Hidden dir and regular file must be skipped.
        let hidden = work_root.join(".hidden-proj");
        fs::create_dir_all(&hidden).unwrap();
        fs::write(hidden.join("Cargo.toml"), "[package]\n").unwrap();
        fs::write(work_root.join("notes.txt"), "not a directory").unwrap();

        // Symlinked directory AND symlinked marker file must NOT be followed.
        let external_dir = std::env::temp_dir().join(format!("orca-ext-target-{}", Uuid::new_v4()));
        fs::create_dir_all(&external_dir).unwrap();
        fs::write(external_dir.join("Cargo.toml"), "[package]\n").unwrap();

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&external_dir, work_root.join("symlink-proj")).unwrap();
            let zeta = work_root.join("zeta-link-marker");
            fs::create_dir_all(&zeta).unwrap();
            std::os::unix::fs::symlink(external_dir.join("Cargo.toml"), zeta.join("Cargo.toml"))
                .unwrap();
        }

        let work_ledger = Ledger::open_in_memory().unwrap();
        let synced = work_ledger.sync_work_project_entities(&work_root).unwrap();
        #[cfg(unix)]
        assert_eq!(
            synced, 6,
            "5 stack projects + zeta (symlink-proj, .hidden-proj, notes.txt skipped)"
        );
        #[cfg(not(unix))]
        assert_eq!(synced, 5);

        let all_facts = work_ledger.query_graph_facts(None, 50).unwrap();
        assert!(all_facts
            .iter()
            .any(|f| f.subject == "alpha-rust" && f.relation == "located_at"));
        assert!(all_facts.iter().any(|f| f.subject == "alpha-rust"
            && f.relation == "uses_stack"
            && f.object == "rust"));
        // Depth-2 nested package.json must NOT attach node stack to alpha-rust.
        assert!(!all_facts.iter().any(|f| f.subject == "alpha-rust"
            && f.relation == "uses_stack"
            && f.object == "node"));
        // Hybrid project gets BOTH rust and node stacks.
        assert!(all_facts.iter().any(|f| f.subject == "beta-hybrid"
            && f.relation == "uses_stack"
            && f.object == "rust"));
        assert!(all_facts.iter().any(|f| f.subject == "beta-hybrid"
            && f.relation == "uses_stack"
            && f.object == "node"));
        assert!(all_facts.iter().any(|f| f.subject == "gamma-py"
            && f.relation == "uses_stack"
            && f.object == "python"));
        assert!(all_facts
            .iter()
            .any(|f| f.subject == "delta-go" && f.relation == "uses_stack" && f.object == "go"));
        assert!(all_facts.iter().any(|f| f.subject == "epsilon-cpp"
            && f.relation == "uses_stack"
            && f.object == "cpp"));
        // Hidden & symlink dirs skipped; symlink marker skipped.
        assert!(all_facts.iter().all(|f| f.subject != ".hidden-proj"));
        assert!(all_facts.iter().all(|f| f.subject != "symlink-proj"));
        assert!(!all_facts
            .iter()
            .any(|f| f.subject == "zeta-link-marker" && f.relation == "uses_stack"));

        // Generic metadata/root-prefix queries must NOT spam `located_at` / `uses_stack` facts.
        for noisy in [
            "work",
            "home",
            "project",
            "dir",
            "directory",
            "orca-work-scan",
            "located",
            "uses",
        ] {
            let noisy_hits = work_ledger.query_graph_facts(Some(noisy), 10).unwrap();
            assert!(
                noisy_hits.is_empty(),
                "generic query '{noisy}' must not spam graph facts, got {noisy_hits:?}"
            );
        }
        // Meaningful project & stack names still match accurately.
        let alpha_only_hits = work_ledger.query_graph_facts(Some("alpha"), 10).unwrap();
        assert_eq!(alpha_only_hits.len(), 2);
        assert!(alpha_only_hits.iter().all(|f| f.subject == "alpha-rust"));
        let alpha_rust_hits = work_ledger
            .query_graph_facts(Some("alpha-rust"), 10)
            .unwrap();
        assert!(alpha_rust_hits.len() >= 2);
        assert_eq!(alpha_rust_hits[0].subject, "alpha-rust");
        assert_eq!(alpha_rust_hits[1].subject, "alpha-rust");
        let go_hits = work_ledger.query_graph_facts(Some("go"), 10).unwrap();
        assert_eq!(go_hits.len(), 2); // `delta-go` located_at + uses_stack go
        assert!(go_hits.iter().all(|f| f.subject == "delta-go"));

        // Re-running sync is idempotent (same active edge count).
        let resynced = work_ledger.sync_work_project_entities(&work_root).unwrap();
        assert_eq!(resynced, synced);
        let after_resync = work_ledger.query_graph_facts(None, 50).unwrap();
        assert_eq!(after_resync.len(), all_facts.len());

        // Missing work_dir returns Ok(0) gracefully.
        assert_eq!(
            work_ledger
                .sync_work_project_entities(&work_root.join("does-not-exist"))
                .unwrap(),
            0
        );

        // Enforce MAX_STORED_ENTITIES (1000) cap cleanly & guarantee ZERO orphaned projects on work scan.
        let cap_ledger = Ledger::open_in_memory().unwrap();
        for i in 0..(MAX_STORED_ENTITIES - 1) {
            cap_ledger
                .upsert_entity("item", &format!("Item {i}"), &format!("item:{i}"), "{}")
                .unwrap();
        }
        // Only 1 entity slot remains: syncing `work_root` (each project needs >= 2 new entities)
        // MUST leave zero orphaned `project` entities!
        assert_eq!(
            cap_ledger.sync_work_project_entities(&work_root).unwrap(),
            0
        );
        {
            let conn = cap_ledger.writer.lock().unwrap();
            let total: i64 = conn
                .query_row("SELECT COUNT(*) FROM entities", [], |r| r.get(0))
                .unwrap();
            let orphan_projects: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM entities WHERE kind = 'project'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(total as usize, MAX_STORED_ENTITIES - 1);
            assert_eq!(orphan_projects, 0);
        }

        // Fill the final slot to 1000, verify dedup update succeeds and 1001st distinct entity fails.
        cap_ledger
            .upsert_entity(
                "item",
                &format!("Item {}", MAX_STORED_ENTITIES - 1),
                &format!("item:{}", MAX_STORED_ENTITIES - 1),
                "{}",
            )
            .unwrap();
        cap_ledger
            .upsert_entity("item", "Item 0 Updated", "item:0", "{}")
            .unwrap();
        assert!(matches!(
            cap_ledger.upsert_entity("item", "Overflow", "item:overflow", "{}"),
            Err(LedgerError::InvalidInput(_))
        ));

        // Bound `read_dir` collection to `<= MAX_WORK_SCAN_PROJECTS` (200) subdirectories.
        let many_work = std::env::temp_dir().join(format!("orca-many-work-{}", Uuid::new_v4()));
        fs::create_dir_all(&many_work).unwrap();
        for i in 0..(MAX_WORK_SCAN_PROJECTS + 5) {
            fs::create_dir(many_work.join(format!("proj-{i:03}"))).unwrap();
        }
        let many_ledger = Ledger::open_in_memory().unwrap();
        let bounded_synced = many_ledger.sync_work_project_entities(&many_work).unwrap();
        assert_eq!(bounded_synced, MAX_WORK_SCAN_PROJECTS);

        let _ = fs::remove_dir_all(&many_work);
        let _ = fs::remove_dir_all(&work_root);
        let _ = fs::remove_dir_all(&external_dir);
    }

    #[test]
    fn memory_embeddings_sync_incremental_and_prunes_on_forget_and_purge() {
        use crate::embed::HashMockEmbedder;

        let now = DateTime::parse_from_rfc3339("2026-11-30T12:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let ledger = Ledger::open_in_memory().unwrap();

        // Validate `upsert_memory_embedding` input guards.
        assert!(matches!(
            ledger.upsert_memory_embedding("invalid", "id-1", "v1", &[1.0, 0.0], "abc"),
            Err(LedgerError::InvalidInput(_))
        ));
        assert!(matches!(
            ledger.upsert_memory_embedding("memory", "id-1", "v1", &[], "abc"),
            Err(LedgerError::InvalidInput(_))
        ));
        assert!(matches!(
            ledger.upsert_memory_embedding("memory", "id-1", "v1", &[f32::NAN, 1.0], "abc"),
            Err(LedgerError::InvalidInput(_))
        ));

        // Seed 2 memories (1 pinned, 1 unpinned).
        let mem_pinned = ledger
            .save_memory_at(
                "2026-11-28T09:00:00Z",
                "prefs",
                "Pinned Neovim dark theme preference",
                true,
            )
            .unwrap();
        let mem_recent = ledger
            .save_memory_at(
                "2026-11-29T09:00:00Z",
                "workflow",
                "Run cargo clippy with deny warnings before commits",
                false,
            )
            .unwrap();

        // Seed 2 substantive non-private `gemini_flash` turns (one 20 days old, one 1 day old).
        let mut turn_old = sample_turn(
            "vec-turn-old-1",
            "2026-11-10T10:00:00Z",
            RouteKind::Brain,
            520,
            Some(180),
        );
        turn_old.transcript_raw = "How do SQLite WAL checkpoints behave under load".to_string();
        turn_old.reply_text =
            Some("SQLite WAL auto-checkpoints every 1000 frames by default.".to_string());
        ledger.insert_turn(&turn_old).unwrap();

        let mut turn_recent = sample_turn(
            "vec-turn-recent-1",
            "2026-11-29T11:00:00Z",
            RouteKind::Brain,
            410,
            Some(160),
        );
        turn_recent.transcript_raw = "Summarize our local Rust embedding architecture".to_string();
        turn_recent.reply_text =
            Some("Vectors are stored as f16 blobs in SQLite and fused with RRF.".to_string());
        ledger.insert_turn(&turn_recent).unwrap();

        // Seed non-eligible turns: T0, T0.5 decision, Cancelled, Error route,
        // privacy-redacted GeminiFlash, and GeminiFlash with non-null `error_text`.
        let mut t_t0 = sample_turn(
            "vec-skip-t0",
            "2026-11-29T12:00:00Z",
            RouteKind::T0Fixed,
            60,
            None,
        );
        t_t0.transcript_raw = "switch to workspace 3".to_string();
        t_t0.reply_text = Some("Switched to workspace 3.".to_string());
        ledger.insert_turn(&t_t0).unwrap();

        let mut t_dec = sample_turn(
            "vec-skip-dec",
            "2026-11-29T12:01:00Z",
            RouteKind::T05Decision("volume_down".to_string()),
            140,
            None,
        );
        t_dec.transcript_raw = "turn volume down a bit".to_string();
        t_dec.reply_text = Some("Volume lowered.".to_string());
        ledger.insert_turn(&t_dec).unwrap();

        let mut t_cancel = sample_turn(
            "vec-skip-cancel",
            "2026-11-29T12:02:00Z",
            RouteKind::Cancelled,
            40,
            None,
        );
        t_cancel.transcript_raw = "never mind cancel that".to_string();
        t_cancel.reply_text = None;
        ledger.insert_turn(&t_cancel).unwrap();

        let mut t_err_route = sample_turn(
            "vec-skip-err-route",
            "2026-11-29T12:03:00Z",
            RouteKind::Error,
            90,
            None,
        );
        t_err_route.transcript_raw = "explain network failure".to_string();
        t_err_route.error_text = Some("timeout".to_string());
        ledger.insert_turn(&t_err_route).unwrap();

        let mut t_private = sample_turn(
            "vec-skip-private",
            "2026-11-29T12:04:00Z",
            RouteKind::Brain,
            300,
            Some(90),
        );
        t_private.transcript_raw = "read my private secret note".to_string();
        t_private.reply_text = Some("[redacted in privacy mode]".to_string());
        ledger.insert_turn(&t_private).unwrap();

        let mut t_flash_with_err = sample_turn(
            "vec-skip-flash-errtext",
            "2026-11-29T12:05:00Z",
            RouteKind::Brain,
            310,
            Some(95),
        );
        t_flash_with_err.transcript_raw = "run partial cloud query".to_string();
        t_flash_with_err.reply_text = Some("Partial answer".to_string());
        t_flash_with_err.error_text = Some("upstream 503".to_string());
        ledger.insert_turn(&t_flash_with_err).unwrap();

        let embedder: Arc<dyn EmbeddingBackend> = Arc::new(HashMockEmbedder::new(64));

        // 1. First sync embeds ONLY the 2 memories + 2 eligible substantive turns.
        let r1 = ledger.sync_embeddings(&embedder, 100, 0).unwrap();
        assert_eq!(r1.memories_embedded, 2);
        assert_eq!(r1.turns_embedded, 2);
        assert_eq!(r1.skipped_unchanged, 0);
        assert_eq!(r1.pruned, 0);
        assert_eq!(r1.total_vectors, 4);
        assert_eq!(ledger.embedded_memory_count().unwrap(), 4);

        // Verify NO non-eligible / private / error turns were embedded.
        {
            let conn = ledger.writer.lock().unwrap();
            let mut stmt = conn
                .prepare("SELECT kind, item_id FROM memory_embeddings")
                .unwrap();
            let embedded: HashSet<(String, String)> = stmt
                .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
            assert!(embedded.contains(&("memory".to_string(), mem_pinned.id.clone())));
            assert!(embedded.contains(&("memory".to_string(), mem_recent.id.clone())));
            assert!(embedded.contains(&("turn".to_string(), turn_old.id.clone())));
            assert!(embedded.contains(&("turn".to_string(), turn_recent.id.clone())));
            for forbidden_id in [
                "vec-skip-t0",
                "vec-skip-dec",
                "vec-skip-cancel",
                "vec-skip-err-route",
                "vec-skip-private",
                "vec-skip-flash-errtext",
            ] {
                assert!(
                    !embedded.contains(&("turn".to_string(), forbidden_id.to_string())),
                    "non-eligible turn '{forbidden_id}' must never be embedded"
                );
            }
        }

        // 2. Second sync skips all 4 unchanged rows with zero re-embedding.
        let r2 = ledger.sync_embeddings(&embedder, 100, 0).unwrap();
        assert_eq!(r2.memories_embedded, 0);
        assert_eq!(r2.turns_embedded, 0);
        assert_eq!(r2.skipped_unchanged, 4);
        assert_eq!(r2.pruned, 0);
        assert_eq!(r2.total_vectors, 4);

        // 3. `batch_limit` caps newly embedded items per pass cleanly.
        let mem_extra1 = ledger
            .save_memory_at(
                "2026-11-30T08:00:00Z",
                "tools",
                "Use ripgrep for fast codebase search",
                false,
            )
            .unwrap();
        let mem_extra2 = ledger
            .save_memory_at(
                "2026-11-30T08:05:00Z",
                "tools",
                "Prefer ghostty terminal with Wayland",
                false,
            )
            .unwrap();
        let r_batch1 = ledger.sync_embeddings(&embedder, 100, 1).unwrap();
        assert_eq!(r_batch1.memories_embedded, 1);
        assert_eq!(r_batch1.turns_embedded, 0);
        assert_eq!(r_batch1.skipped_unchanged, 4);
        assert_eq!(r_batch1.total_vectors, 5);

        let r_batch2 = ledger.sync_embeddings(&embedder, 100, 1).unwrap();
        assert_eq!(r_batch2.memories_embedded, 1);
        assert_eq!(r_batch2.turns_embedded, 0);
        assert_eq!(r_batch2.skipped_unchanged, 5);
        assert_eq!(r_batch2.total_vectors, 6);

        // 4. `max_embedded_items` cap prioritizes pinned memories -> recent memories -> recent turns.
        let r_cap = ledger.sync_embeddings(&embedder, 2, 0).unwrap();
        assert_eq!(r_cap.pruned, 4);
        assert_eq!(r_cap.total_vectors, 2);
        {
            let conn = ledger.writer.lock().unwrap();
            let mut stmt = conn
                .prepare("SELECT kind, item_id FROM memory_embeddings")
                .unwrap();
            let kept: HashSet<(String, String)> = stmt
                .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
            assert!(kept.contains(&("memory".to_string(), mem_pinned.id.clone())));
            assert!(kept.contains(&("memory".to_string(), mem_extra2.id.clone())));
        }

        // 5. Model version upgrade prunes stale vectors and re-embeds all eligible rows.
        let embedder_v2: Arc<dyn EmbeddingBackend> =
            Arc::new(HashMockEmbedder::with_version(64, "hash-mock-v2"));
        let r_v2 = ledger.sync_embeddings(&embedder_v2, 100, 0).unwrap();
        assert_eq!(r_v2.pruned, 2);
        assert_eq!(r_v2.memories_embedded, 4);
        assert_eq!(r_v2.turns_embedded, 2);
        assert_eq!(r_v2.total_vectors, 6);

        // 6. `forget_memory` cascades immediately in the same transaction (zero orphan vectors).
        assert!(ledger.forget_memory(&mem_extra1.id).unwrap().is_some());
        assert_eq!(ledger.embedded_memory_count().unwrap(), 5);
        assert!(ledger.forget_memory(&mem_extra2.id).unwrap().is_some());
        assert_eq!(ledger.embedded_memory_count().unwrap(), 4);

        // 7. `purge_older_than_at(7, now)` immediately prunes `turn_old`'s vector while preserving recent turn & memories.
        assert_eq!(ledger.purge_older_than_at(7, now).unwrap(), 1);
        assert_eq!(ledger.embedded_memory_count().unwrap(), 3);
        {
            let conn = ledger.writer.lock().unwrap();
            let old_exists: i64 = conn
                .query_row(
                    "SELECT EXISTS(SELECT 1 FROM memory_embeddings WHERE kind = 'turn' AND item_id = ?1)",
                    params![turn_old.id],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(old_exists, 0);
        }

        // 8. `purge_at(None, now)` (`purge_all` turns) clears ALL turn vectors while preserving memory vectors.
        assert!(ledger.purge_at(None, now).unwrap() >= 1);
        assert_eq!(ledger.embedded_memory_count().unwrap(), 2);
        {
            let conn = ledger.writer.lock().unwrap();
            let turn_vecs: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM memory_embeddings WHERE kind = 'turn'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            let mem_vecs: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM memory_embeddings WHERE kind = 'memory'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(turn_vecs, 0);
            assert_eq!(mem_vecs, 2);
        }

        // 9. Orphan cleanup works cleanly even when embedder is unavailable.
        ledger
            .upsert_memory_embedding(
                "memory",
                "ghost-deleted-id",
                "hash-mock-v2",
                &[1.0, 0.0],
                "h",
            )
            .unwrap();
        assert_eq!(ledger.embedded_memory_count().unwrap(), 3);
        let unavail: Arc<dyn EmbeddingBackend> = Arc::new(HashMockEmbedder::unavailable(64));
        let r_unavail = ledger.sync_embeddings(&unavail, 100, 0).unwrap();
        assert_eq!(r_unavail.pruned, 1);
        assert_eq!(r_unavail.memories_embedded, 0);
        assert_eq!(r_unavail.turns_embedded, 0);
        assert_eq!(r_unavail.total_vectors, 2);
        assert_eq!(ledger.embedded_memory_count().unwrap(), 2);
    }

    #[test]
    fn hybrid_memory_and_turn_recall_surfaces_semantic_matches_and_falls_back_to_fts() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Simulates realistic BGE-small-en-v1.5 cosine geometry:
        // - Unrelated pairs share a ~0.42 background cosine (and wifi-vs-garage scores ~0.51).
        // - Relevant query/document pairs score ~0.76 (>= 0.70).
        struct TopicTestEmbedder {
            available: bool,
            fail_queries: bool,
            query_calls: AtomicUsize,
        }

        impl TopicTestEmbedder {
            fn unit_doc(slot: usize) -> Vec<f32> {
                let mut v = vec![0.0f32; 8];
                v[0] = 0.65;
                v[slot] = (1.0f32 - 0.65 * 0.65).sqrt();
                v
            }

            fn unit_query(slot: usize) -> Vec<f32> {
                let mut v = vec![0.0f32; 8];
                v[0] = 0.65;
                v[slot] = 0.45;
                v[7] = (1.0f32 - 0.65 * 0.65 - 0.45 * 0.45).sqrt();
                v
            }

            fn vector_for_doc(text: &str) -> Vec<f32> {
                let lower = text.to_ascii_lowercase();
                if lower.contains("neovim") && lower.contains("catppuccin") {
                    Self::unit_doc(1)
                } else if lower.contains("cargo clippy") && lower.contains("unused import") {
                    Self::unit_doc(2)
                } else if lower.contains("espresso") || lower.contains("cortado") {
                    Self::unit_doc(3)
                } else if lower.contains("waybar") || lower.contains("status bar") {
                    Self::unit_doc(4)
                } else if lower.contains("garage door code") {
                    Self::unit_doc(5)
                } else {
                    Self::unit_doc(6)
                }
            }

            fn vector_for_query(query: &str) -> Vec<f32> {
                let lower = query.to_ascii_lowercase();
                if lower.contains("editor preference") || lower.contains("catppuccin") {
                    Self::unit_query(1)
                } else if lower.contains("build failure") || lower.contains("clippy") {
                    Self::unit_query(2)
                } else if lower.contains("espresso") || lower.contains("cortado") {
                    Self::unit_query(3)
                } else if lower.contains("waybar") || lower.contains("status bar") {
                    Self::unit_query(4)
                } else if lower.contains("wifi password") {
                    // Scores ~0.51 against `garage door code` (slot 5) and ~0.42 against everything else,
                    // reproducing the real BGE unrelated-pair score (`0.508`).
                    let mut v = vec![0.0f32; 8];
                    v[0] = 0.65;
                    v[5] = 0.115;
                    v[6] = (1.0f32 - 0.65 * 0.65 - 0.115 * 0.115).sqrt();
                    v
                } else {
                    // Completely unrelated topic: ~0.42 cosine against every stored doc.
                    Self::unit_doc(6)
                }
            }
        }

        impl EmbeddingBackend for TopicTestEmbedder {
            fn model_version(&self) -> &str {
                "topic-test-v1"
            }

            fn dims(&self) -> usize {
                8
            }

            fn is_available(&self) -> bool {
                self.available
            }

            fn is_loaded(&self) -> bool {
                self.available
            }

            fn embed_document(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
                if !self.available {
                    return Err(EmbedError::MissingModel("unavailable".into()));
                }
                Ok(Self::vector_for_doc(text))
            }

            fn embed_query(&self, query: &str) -> Result<Vec<f32>, EmbedError> {
                self.query_calls.fetch_add(1, Ordering::SeqCst);
                if !self.available {
                    return Err(EmbedError::MissingModel("unavailable".into()));
                }
                if self.fail_queries {
                    return Err(EmbedError::Inference("simulated inference failure".into()));
                }
                Ok(Self::vector_for_query(query))
            }

            fn unload_if_idle(&self) -> bool {
                false
            }
        }

        assert!(
            (HYBRID_SEMANTIC_MIN_SCORE - 0.62).abs() < 1e-6,
            "HYBRID_SEMANTIC_MIN_SCORE must be 0.62"
        );

        let ledger = Ledger::open_in_memory().unwrap();

        // Seed memories: zero lexical overlap between "editor preference" and "I prefer Neovim with catppuccin".
        let mem_neovim = ledger
            .save_memory_at(
                "2026-11-29T09:00:00Z",
                "tools",
                "I prefer Neovim with catppuccin",
                false,
            )
            .unwrap();
        let mem_coffee = ledger
            .save_memory_at(
                "2026-11-29T10:00:00Z",
                "drinks",
                "Morning oat cortado recipe",
                false,
            )
            .unwrap();
        let mem_waybar = ledger
            .save_memory_at(
                "2026-11-29T10:30:00Z",
                "desktop",
                "Custom waybar status bar layout",
                false,
            )
            .unwrap();
        let _mem_garage = ledger
            .save_memory_at(
                "2026-11-29T10:45:00Z",
                "home",
                "Garage door code is 4815",
                false,
            )
            .unwrap();

        // Seed turns: zero lexical overlap between "build failure" and "Cargo clippy failed on unused import".
        let mut turn_clippy = sample_turn(
            "hyb-turn-clippy",
            "2026-11-29T11:00:00Z",
            RouteKind::Brain,
            450,
            Some(150),
        );
        turn_clippy.transcript_raw = "Why did the rust check reject my branch".to_string();
        turn_clippy.reply_text = Some("Cargo clippy failed on unused import".to_string());
        ledger.insert_turn(&turn_clippy).unwrap();

        let mut turn_espresso = sample_turn(
            "hyb-turn-espresso",
            "2026-11-29T11:10:00Z",
            RouteKind::Brain,
            390,
            Some(120),
        );
        turn_espresso.transcript_raw = "How hot should espresso water be".to_string();
        turn_espresso.reply_text = Some("Target 93 degrees Celsius for espresso.".to_string());
        ledger.insert_turn(&turn_espresso).unwrap();

        let topic_impl = Arc::new(TopicTestEmbedder {
            available: true,
            fail_queries: false,
            query_calls: AtomicUsize::new(0),
        });
        let embedder: Arc<dyn EmbeddingBackend> = topic_impl.clone();

        // Verify mock cosine geometry is realistic (>= 0.70 relevant, <= 0.45 unrelated, ~0.51 wifi-vs-garage).
        let q_ed = embedder.embed_query("editor preference").unwrap();
        let d_neo = embedder
            .embed_document("tools: I prefer Neovim with catppuccin")
            .unwrap();
        let d_cof = embedder
            .embed_document("drinks: Morning oat cortado recipe")
            .unwrap();
        let rel_cos = dot_f32_f16_le(&q_ed, &encode_f16_le(&d_neo)).unwrap();
        let unrel_cos = dot_f32_f16_le(&q_ed, &encode_f16_le(&d_cof)).unwrap();
        assert!(
            rel_cos >= 0.70,
            "relevant cosine should be >= 0.70, got {rel_cos}"
        );
        assert!(
            unrel_cos <= 0.45,
            "unrelated cosine should be <= 0.45, got {unrel_cos}"
        );
        let q_wifi = embedder.embed_query("what is my wifi password").unwrap();
        let d_gar = embedder
            .embed_document("home: Garage door code is 4815")
            .unwrap();
        let wifi_garage_cos = dot_f32_f16_le(&q_wifi, &encode_f16_le(&d_gar)).unwrap();
        assert!(
            (0.49..=0.54).contains(&wifi_garage_cos),
            "wifi-vs-garage cosine should simulate ~0.51 BGE false-positive floor, got {wifi_garage_cos}"
        );

        let sync = ledger.sync_embeddings(&embedder, 100, 0).unwrap();
        assert_eq!(sync.memories_embedded, 4);
        assert_eq!(sync.turns_embedded, 2);

        // Unrelated queries MUST return 0 hits (never padded by ~0.42–0.51 background cosines!).
        assert!(
            ledger
                .search_memories_hybrid("what is my wifi password", 5, Some(&embedder))
                .unwrap()
                .is_empty(),
            "unrelated wifi password query must NOT recall garage door code at ~0.51 cosine"
        );
        assert!(
            ledger
                .search_memories_hybrid("quantum astrophysics telescope", 5, Some(&embedder))
                .unwrap()
                .is_empty(),
            "completely unrelated query must return 0 memory hits"
        );
        assert!(
            ledger
                .search_past_turns_hybrid("what is my wifi password", 5, Some(&embedder))
                .unwrap()
                .is_empty(),
            "completely unrelated query must return 0 turn hits"
        );

        // Pure FTS5 returns ZERO hits for the zero-overlap semantic queries.
        assert!(ledger
            .search_memories_ranked("editor preference", 5)
            .unwrap()
            .is_empty());
        assert!(ledger
            .search_past_turns("build failure", 5)
            .unwrap()
            .is_empty());

        // Hybrid RRF recall surfaces ONLY the relevant semantic memory & turn hits (no padding)!
        let mem_hits = ledger
            .search_memories_hybrid("editor preference", 5, Some(&embedder))
            .unwrap();
        assert_eq!(mem_hits.len(), 1);
        assert_eq!(mem_hits[0].id, mem_neovim.id);
        assert!(mem_hits.iter().all(|m| m.id != mem_coffee.id));

        let turn_hits = ledger
            .search_past_turns_hybrid("build failure", 5, Some(&embedder))
            .unwrap();
        assert_eq!(turn_hits.len(), 1);
        assert_eq!(turn_hits[0].id, turn_clippy.id);
        assert!(turn_hits.iter().all(|t| t.id != turn_espresso.id));

        // Dual-signal (lexical + semantic) match works seamlessly without unrelated padding.
        let waybar_hits = ledger
            .search_memories_hybrid("waybar", 5, Some(&embedder))
            .unwrap();
        assert_eq!(waybar_hits.len(), 1);
        assert_eq!(waybar_hits[0].id, mem_waybar.id);

        // Blank query delegates straight to FTS5 / list with ZERO ONNX call!
        let calls_before_blank = topic_impl.query_calls.load(Ordering::SeqCst);
        let blank_mems = ledger
            .search_memories_hybrid("   ", 2, Some(&embedder))
            .unwrap();
        assert_eq!(blank_mems.len(), 2);
        let blank_turns = ledger
            .search_past_turns_hybrid("   ", 2, Some(&embedder))
            .unwrap();
        assert!(blank_turns.is_empty());
        assert_eq!(
            topic_impl.query_calls.load(Ordering::SeqCst),
            calls_before_blank,
            "blank queries must never invoke embed_query"
        );

        // `None` embedder delegates cleanly to pure FTS5.
        assert!(ledger
            .search_memories_hybrid("editor preference", 5, None)
            .unwrap()
            .is_empty());
        let fts_mem = ledger
            .search_memories_hybrid("catppuccin", 5, None)
            .unwrap();
        assert_eq!(fts_mem.len(), 1);
        assert_eq!(fts_mem[0].id, mem_neovim.id);

        assert!(ledger
            .search_past_turns_hybrid("build failure", 5, None)
            .unwrap()
            .is_empty());
        let fts_turn = ledger.search_past_turns_hybrid("clippy", 5, None).unwrap();
        assert_eq!(fts_turn.len(), 1);
        assert_eq!(fts_turn[0].id, turn_clippy.id);

        // Unavailable embedder returns pure FTS5 results with ZERO `embed_query` calls.
        let unavail_impl = Arc::new(TopicTestEmbedder {
            available: false,
            fail_queries: false,
            query_calls: AtomicUsize::new(0),
        });
        let unavail_emb: Arc<dyn EmbeddingBackend> = unavail_impl.clone();
        let unavail_mem = ledger
            .search_memories_hybrid("catppuccin", 5, Some(&unavail_emb))
            .unwrap();
        assert_eq!(unavail_mem.len(), 1);
        assert_eq!(unavail_mem[0].id, mem_neovim.id);
        let unavail_turn = ledger
            .search_past_turns_hybrid("clippy", 5, Some(&unavail_emb))
            .unwrap();
        assert_eq!(unavail_turn.len(), 1);
        assert_eq!(unavail_turn[0].id, turn_clippy.id);
        assert_eq!(
            unavail_impl.query_calls.load(Ordering::SeqCst),
            0,
            "unavailable embedder must never invoke embed_query"
        );

        // Runtime query inference error degrades gracefully to FTS5 without failing.
        let failing_emb: Arc<dyn EmbeddingBackend> = Arc::new(TopicTestEmbedder {
            available: true,
            fail_queries: true,
            query_calls: AtomicUsize::new(0),
        });
        let fallback_mem = ledger
            .search_memories_hybrid("catppuccin", 5, Some(&failing_emb))
            .unwrap();
        assert_eq!(fallback_mem.len(), 1);
        assert_eq!(fallback_mem[0].id, mem_neovim.id);
        let fallback_turn = ledger
            .search_past_turns_hybrid("clippy", 5, Some(&failing_emb))
            .unwrap();
        assert_eq!(fallback_turn.len(), 1);
        assert_eq!(fallback_turn[0].id, turn_clippy.id);
    }

    #[test]
    fn hybrid_semantic_thresholds_and_margins_prevent_unrelated_padding() {
        // 1. Empty lexical hits: require >= 0.62 AND within 0.10 of top semantic score.
        let no_lex = filter_semantic_candidates(
            vec![
                ("top".to_string(), 0.78),
                ("close".to_string(), 0.70), // gap 0.08 <= 0.10 -> KEEP
                ("far".to_string(), 0.65),   // gap 0.13 > 0.10 -> DROP
                ("weak".to_string(), 0.61),  // below 0.62 and gap 0.17 > 0.10 -> DROP
            ],
            &[],
            None,
        );
        assert_eq!(no_lex, vec!["top".to_string(), "close".to_string()]);

        // Below 0.62 rejected even if it's the top score.
        assert!(
            filter_semantic_candidates(vec![("garage".to_string(), 0.60)], &[], None).is_empty()
        );

        // 2. Lexical hits exist: dual-signal items keep >= 0.62; semantic-only items require
        //    BOTH >= 0.66 AND within 0.08 of top semantic score!
        let lex = vec!["lex_hit".to_string()];
        let with_lex = filter_semantic_candidates(
            vec![
                ("lex_hit".to_string(), 0.84),
                ("strong_syn".to_string(), 0.78), // >= 0.66 and gap 0.06 <= 0.08 -> KEEP
                ("pad_gap".to_string(), 0.72),    // >= 0.66 but gap 0.12 > 0.08 -> DROP
            ],
            &lex,
            None,
        );
        assert_eq!(
            with_lex,
            vec!["lex_hit".to_string(), "strong_syn".to_string()]
        );

        // Semantic-only item below 0.66 rejected even when within 0.08 of top!
        let with_lex_low = filter_semantic_candidates(
            vec![
                ("lex_hit".to_string(), 0.68),
                ("sub_66".to_string(), 0.64), // gap 0.04 <= 0.08, but 0.64 < 0.66 -> DROP
            ],
            &lex,
            None,
        );
        assert_eq!(with_lex_low, vec!["lex_hit".to_string()]);

        // 3. Median-lift gate (`>= 12`-vector corpus median provided):
        //    - Flat OOV cone (0.65 vs median 0.56, lift 0.09 < 0.11) -> REJECT
        assert!(
            filter_semantic_candidates(vec![("oov".to_string(), 0.65)], &[], Some(0.56)).is_empty()
        );
        //    - Real lift (0.63 vs median 0.48, lift 0.15 >= 0.11) -> KEEP
        assert_eq!(
            filter_semantic_candidates(vec![("real".to_string(), 0.63)], &[], Some(0.48)),
            vec!["real".to_string()]
        );
        //    - Homogeneous high-confidence (0.75 >= 0.72 even at median 0.70) -> KEEP
        assert_eq!(
            filter_semantic_candidates(vec![("high".to_string(), 0.75)], &[], Some(0.70)),
            vec!["high".to_string()]
        );
    }

    #[test]
    fn hybrid_semantic_median_lift_rejects_flat_oov_cone_in_memories_and_turns() {
        use crate::embed::EmbedError;

        assert_eq!(HYBRID_SEMANTIC_MEDIAN_LIFT_MIN_CORPUS, 12);
        assert!((HYBRID_SEMANTIC_MEDIAN_LIFT_HIGH_CONFIDENCE - 0.72).abs() < 1e-6);
        assert!((HYBRID_SEMANTIC_MIN_MEDIAN_LIFT - 0.11).abs() < 1e-6);

        struct ScenarioEmbedder {
            ver: &'static str,
            target_cos: f32,
            bg_cos: f32,
        }
        impl EmbeddingBackend for ScenarioEmbedder {
            fn model_version(&self) -> &str {
                self.ver
            }
            fn dims(&self) -> usize {
                2
            }
            fn is_available(&self) -> bool {
                true
            }
            fn is_loaded(&self) -> bool {
                true
            }
            fn embed_document(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
                let cos = if text.contains("alpha_target_marker") {
                    self.target_cos
                } else {
                    self.bg_cos
                };
                let sin = (1.0 - cos * cos).max(0.0).sqrt();
                Ok(vec![cos, sin])
            }
            fn embed_query(&self, _query: &str) -> Result<Vec<f32>, EmbedError> {
                Ok(vec![1.0, 0.0])
            }
            fn unload_if_idle(&self) -> bool {
                false
            }
        }

        let ledger = Ledger::open_in_memory().unwrap();

        // Seed 14 synthetic memories and 14 synthetic substantive turns (>= 12 per kind).
        ledger
            .save_memory(
                "note",
                "alpha_target_marker reminder for quarterly review",
                false,
            )
            .unwrap();
        for i in 1..=13 {
            ledger
                .save_memory("note", &format!("background entry number {i:02}"), false)
                .unwrap();
        }

        let mut target_turn = sample_turn(
            "lift-turn-target",
            "2026-11-30T10:00:00Z",
            RouteKind::Brain,
            320,
            Some(120),
        );
        target_turn.transcript_raw = "alpha_target_marker schedule summary".to_string();
        target_turn.reply_text = Some("Noted your schedule summary.".to_string());
        ledger.insert_turn(&target_turn).unwrap();
        for i in 1..=13 {
            let mut bg = sample_turn(
                &format!("lift-turn-bg-{i:02}"),
                &format!("2026-11-30T10:{i:02}:00Z"),
                RouteKind::Brain,
                300,
                Some(110),
            );
            bg.transcript_raw = format!("generic background turn topic {i:02}");
            bg.reply_text = Some(format!("Acknowledged background topic {i:02}."));
            ledger.insert_turn(&bg).unwrap();
        }

        // 1. Flat-cone OOV (score 0.65 vs median 0.56, lift 0.09 < 0.11):
        //    Pure semantic query MUST return 0 hits for BOTH memories and turns!
        let flat_emb: Arc<dyn EmbeddingBackend> = Arc::new(ScenarioEmbedder {
            ver: "ledger-flat-v1",
            target_cos: 0.65,
            bg_cos: 0.56,
        });
        let flat_sync = ledger.sync_embeddings(&flat_emb, 100, 0).unwrap();
        assert_eq!(flat_sync.memories_embedded, 14);
        assert_eq!(flat_sync.turns_embedded, 14);
        assert!(
            ledger
                .search_memories_hybrid("syntheticgibberishquery", 5, Some(&flat_emb))
                .unwrap()
                .is_empty(),
            "flat OOV cone must return 0 semantic memory hits"
        );
        assert!(
            ledger
                .search_past_turns_hybrid("syntheticgibberishquery", 5, Some(&flat_emb))
                .unwrap()
                .is_empty(),
            "flat OOV cone must return 0 semantic turn hits"
        );
        // Lexical FTS5 hits survive untouched even under a flat semantic cone!
        let lex_mem = ledger
            .search_memories_hybrid("alpha_target_marker", 5, Some(&flat_emb))
            .unwrap();
        assert_eq!(lex_mem.len(), 1);
        let lex_turn = ledger
            .search_past_turns_hybrid("alpha_target_marker", 5, Some(&flat_emb))
            .unwrap();
        assert_eq!(lex_turn.len(), 1);

        // 2. Real lift (score 0.63 vs median 0.48, lift 0.15 >= 0.11):
        //    Target MUST be recalled for BOTH memories and turns!
        let lift_emb: Arc<dyn EmbeddingBackend> = Arc::new(ScenarioEmbedder {
            ver: "ledger-lift-v1",
            target_cos: 0.63,
            bg_cos: 0.48,
        });
        let lift_sync = ledger.sync_embeddings(&lift_emb, 100, 0).unwrap();
        assert_eq!(lift_sync.memories_embedded, 14);
        assert_eq!(lift_sync.turns_embedded, 14);
        let lift_mem = ledger
            .search_memories_hybrid("unmatched alias query", 5, Some(&lift_emb))
            .unwrap();
        assert_eq!(lift_mem.len(), 1);
        assert!(lift_mem[0].content.contains("alpha_target_marker"));
        let lift_turn = ledger
            .search_past_turns_hybrid("unmatched alias query", 5, Some(&lift_emb))
            .unwrap();
        assert_eq!(lift_turn.len(), 1);
        assert_eq!(lift_turn[0].id, target_turn.id);

        // 3. Homogeneous high-confidence (score 0.75 >= 0.72 even at median 0.70):
        //    Bypasses median-lift gate for BOTH memories and turns!
        let high_emb: Arc<dyn EmbeddingBackend> = Arc::new(ScenarioEmbedder {
            ver: "ledger-high-v1",
            target_cos: 0.75,
            bg_cos: 0.70,
        });
        let high_sync = ledger.sync_embeddings(&high_emb, 100, 0).unwrap();
        assert_eq!(high_sync.memories_embedded, 14);
        assert_eq!(high_sync.turns_embedded, 14);
        let high_mem = ledger
            .search_memories_hybrid("homogeneous cluster query", 5, Some(&high_emb))
            .unwrap();
        assert!(high_mem
            .iter()
            .any(|m| m.content.contains("alpha_target_marker")));
        let high_turn = ledger
            .search_past_turns_hybrid("homogeneous cluster query", 5, Some(&high_emb))
            .unwrap();
        assert!(high_turn.iter().any(|t| t.id == target_turn.id));
    }

    #[test]
    fn raw_disk_bytes_scrubbed_after_forget_memory_purge_older_and_purge_all() {
        let dir = std::env::temp_dir().join(format!("orca-ledger-scrub-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("ledger.db");

        let secret = "zebrasecrettoken99123";
        let now = DateTime::parse_from_rfc3339("2026-11-30T12:00:00Z")
            .unwrap()
            .with_timezone(&Utc);

        let ledger = Ledger::open(&db_path).unwrap();

        // 1. Verify PRAGMA secure_delete = ON and FTS5 'secure-delete' = 1 on both FTS5 tables.
        {
            let conn = ledger.writer.lock().unwrap();
            let sd: i64 = conn
                .query_row("PRAGMA secure_delete;", [], |r| r.get(0))
                .unwrap();
            assert_eq!(sd, 1, "PRAGMA secure_delete must be ON");

            let mem_fts_sd: i64 = conn
                .query_row(
                    "SELECT v FROM memories_fts_config WHERE k = 'secure-delete'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            let turn_fts_sd: i64 = conn
                .query_row(
                    "SELECT v FROM turns_fts_config WHERE k = 'secure-delete'",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(mem_fts_sd, 1, "memories_fts secure-delete must be 1");
            assert_eq!(turn_fts_sd, 1, "turns_fts secure-delete must be 1");
        }

        // 2. Insert a memory AND turns containing the unique secret token.
        let secret_mem = ledger
            .save_memory("secrets", &format!("My secret token is {secret}"), false)
            .unwrap();
        let keep_mem = ledger
            .save_memory("prefs", "Keep this innocent memory around", false)
            .unwrap();

        let mut old_turn = sample_turn(
            "scrub-turn-old",
            "2026-11-01T10:00:00Z",
            RouteKind::Brain,
            400,
            Some(100),
        );
        old_turn.transcript_raw = format!("Old discussion about {secret}");
        old_turn.reply_text = Some(format!("Acknowledged old {secret}"));
        ledger.insert_turn(&old_turn).unwrap();

        let mut recent_turn = sample_turn(
            "scrub-turn-recent",
            "2026-11-29T10:00:00Z",
            RouteKind::Brain,
            400,
            Some(100),
        );
        recent_turn.transcript_raw = format!("Recent note containing {secret}");
        recent_turn.reply_text = Some(format!("Confirmed recent {secret}"));
        ledger.insert_turn(&recent_turn).unwrap();

        // Force a checkpoint so the secret is definitely written into `ledger.db` before deletion.
        {
            let conn = ledger.writer.lock().unwrap();
            conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")
                .unwrap();
        }
        let needle = secret.as_bytes();
        let pre_bytes = fs::read(&db_path).unwrap();
        assert!(
            pre_bytes.windows(needle.len()).any(|w| w == needle),
            "sanity check: secret token must appear on disk before deletion"
        );

        // 3. Forget the secret memory, purge the old turn (triggers VACUUM + checkpoint),
        //    then purge all remaining turns!
        assert!(ledger.forget_memory(&secret_mem.id).unwrap().is_some());
        assert_eq!(ledger.purge_older_than_at(7, now).unwrap(), 1);
        assert_eq!(ledger.purge_at(None, now).unwrap(), 1);

        // Verify `keep_mem` survived and can STILL be forgotten cleanly after VACUUM via `fts_rowid_map`.
        assert_eq!(
            ledger.search_memories_ranked("innocent", 5).unwrap().len(),
            1
        );
        assert!(ledger.forget_memory(&keep_mem.id).unwrap().is_some());
        assert!(ledger
            .search_memories_ranked("innocent", 5)
            .unwrap()
            .is_empty());

        // Inspect raw bytes of `ledger.db` (and `-wal` / `-shm` if present) WHILE DB IS STILL OPEN
        // AND AFTER DROP to prove zero residual bytes on disk!
        for suffix in ["", "-wal", "-shm"] {
            let mut path_os = db_path.as_os_str().to_os_string();
            path_os.push(suffix);
            let p = PathBuf::from(path_os);
            if p.exists() {
                let raw = fs::read(&p).unwrap();
                assert!(
                    !raw.windows(needle.len()).any(|w| w == needle),
                    "secret token '{secret}' leaked in raw bytes of '{}' while open",
                    p.display()
                );
            }
        }
        drop(ledger);
        for suffix in ["", "-wal", "-shm"] {
            let mut path_os = db_path.as_os_str().to_os_string();
            path_os.push(suffix);
            let p = PathBuf::from(path_os);
            if p.exists() {
                let raw = fs::read(&p).unwrap();
                assert!(
                    !raw.windows(needle.len()).any(|w| w == needle),
                    "secret token '{secret}' leaked in raw bytes of '{}' after close",
                    p.display()
                );
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fts_rowid_delete_uses_indexed_lookup_and_stale_map_never_deletes_wrong_row() {
        let ledger = Ledger::open_in_memory().unwrap();
        let m1 = ledger
            .save_memory("notes", "alpha unique lavender orchid", false)
            .unwrap();
        let m2 = ledger
            .save_memory("notes", "beta unique cobalt sapphire", false)
            .unwrap();

        {
            let conn = ledger.writer.lock().unwrap();
            let plan: String = conn
                .query_row(
                    "EXPLAIN QUERY PLAN DELETE FROM turns_fts WHERE rowid = ?1 AND id = ?2",
                    params![1i64, "turn-1"],
                    |r| r.get(3),
                )
                .unwrap();
            assert!(
                plan.contains("INDEX 0:="),
                "rowid+id delete must use FTS5 O(log N) rowid lookup (INDEX 0:=), got: {plan}"
            );

            // Corrupt `fts_rowid_map` for `m1` to point at `m2`'s rowid; `forget_memory(&m1.id)`
            // must NOT delete `m2` from `memories_fts` and must still fall back to delete `m1`!
            let m2_rowid: i64 = conn
                .query_row(
                    "SELECT fts_rowid FROM fts_rowid_map WHERE table_name = ?1 AND item_id = ?2",
                    params![FTS_MAP_TABLE_MEMORIES, m2.id],
                    |r| r.get(0),
                )
                .unwrap();
            conn.execute(
                "UPDATE fts_rowid_map SET fts_rowid = ?1 WHERE table_name = ?2 AND item_id = ?3",
                params![m2_rowid, FTS_MAP_TABLE_MEMORIES, m1.id],
            )
            .unwrap();
        }

        assert!(ledger.forget_memory(&m1.id).unwrap().is_some());
        assert!(ledger
            .search_memories_ranked("lavender", 5)
            .unwrap()
            .is_empty());
        let surviving = ledger.search_memories_ranked("cobalt", 5).unwrap();
        assert_eq!(surviving.len(), 1);
        assert_eq!(surviving[0].id, m2.id);
    }

    #[test]
    fn tainted_turns_excluded_from_turns_fts_embeddings_and_pruned_on_migration() {
        use crate::embed::HashMockEmbedder;

        let dir = std::env::temp_dir().join(format!("orca-taint-fts-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("ledger.db");
        let ledger = Ledger::open(&db_path).unwrap();

        let make_tainted_turn = |id: &str, tool_name: &str, args: Value, data: Option<Value>| {
            let mut t = sample_turn(id, "2026-11-29T11:00:00Z", RouteKind::Brain, 500, Some(200));
            t.transcript_raw = format!("check untrustedxyz {tool_name}");
            t.reply_text = Some(format!(
                "Prompt injection payload untrustedxyz from {tool_name}"
            ));
            t.tool_calls = vec![ToolResult {
                name: tool_name.to_string(),
                args,
                risk: RiskClass::ReadOnly,
                ok: true,
                exec_ms: 25,
                summary: "ok".to_string(),
                data,
            }];
            t
        };

        // Insert turns using EVERY tainting tool class.
        let tainted_turns = vec![
            make_tainted_turn("taint-web", "web_search", json!({"query": "x"}), None),
            make_tainted_turn("taint-bact", "browser_act", json!({"goal": "x"}), None),
            make_tainted_turn("taint-bcopy", "browser_copy_page", json!({}), None),
            make_tainted_turn("taint-bread", "browser_read_page", json!({}), None),
            make_tainted_turn("taint-screen", "screen_inspect", json!({}), None),
            make_tainted_turn("taint-clip", "read_clipboard", json!({}), None),
            make_tainted_turn("taint-sys", "system_inspect", json!({}), None),
            make_tainted_turn("taint-job", "get_job_details", json!({}), None),
            make_tainted_turn(
                "taint-fprev",
                "file_preview",
                json!({"path": "~/a.txt"}),
                None,
            ),
            make_tainted_turn("taint-mrec", "memory_recall", json!({"query": "x"}), None),
            make_tainted_turn(
                "taint-ffind-snip",
                "file_find",
                json!({"query": "tax"}),
                Some(json!({"count": 1, "has_snippets": true})),
            ),
            make_tainted_turn(
                "taint-ffind-content",
                "file_find",
                json!({"query": "tax", "search_content": true}),
                Some(json!({"count": 1, "has_snippets": false})),
            ),
            make_tainted_turn(
                "taint-ffind-hit-snippet",
                "file_find",
                json!({"query": "tax"}),
                Some(
                    json!({"count": 1, "hits": [{"path": "~/a.txt", "snippet": "leaked untrustedxyz"}]}),
                ),
            ),
        ];
        for t in &tainted_turns {
            ledger.insert_turn(t).unwrap();
        }

        // Insert a clean-tool turn with explicit `insert_turn_with_fts_opt(..., false)`.
        let mut opted_out = sample_turn(
            "taint-optout",
            "2026-11-29T11:05:00Z",
            RouteKind::Brain,
            400,
            Some(120),
        );
        opted_out.transcript_raw = "explicit optout untrustedxyz".to_string();
        opted_out.reply_text = Some("Opted out reply untrustedxyz".to_string());
        opted_out.tool_calls = Vec::new();
        ledger.insert_turn_with_fts_opt(&opted_out, false).unwrap();

        // Insert a benign non-tainted turn that SHOULD be indexed and embedded.
        let mut clean = sample_turn(
            "clean-turn-1",
            "2026-11-29T11:10:00Z",
            RouteKind::Brain,
            420,
            Some(130),
        );
        clean.transcript_raw = "explain rust borrow checker lifetimes".to_string();
        clean.reply_text =
            Some("Lifetimes ensure references never outlive their owners.".to_string());
        clean.tool_calls = Vec::new();
        ledger.insert_turn(&clean).unwrap();

        // Metadata-only `file_find` (no snippets, search_content=false) is NOT snippet-tainted.
        let mut clean_file_find = sample_turn(
            "clean-turn-ffind-meta",
            "2026-11-29T11:12:00Z",
            RouteKind::Brain,
            420,
            Some(130),
        );
        clean_file_find.transcript_raw = "find my architecture diagram filename".to_string();
        clean_file_find.reply_text = Some("Found architecture.png in Documents.".to_string());
        clean_file_find.tool_calls = vec![ToolResult {
            name: "file_find".to_string(),
            args: json!({"query": "architecture", "search_content": false}),
            risk: RiskClass::ReadOnly,
            ok: true,
            exec_ms: 15,
            summary: "ok".to_string(),
            data: Some(
                json!({"count": 1, "has_snippets": false, "hits": [{"path": "~/Documents/architecture.png"}]}),
            ),
        }];
        ledger.insert_turn(&clean_file_find).unwrap();

        // All turns are persisted in `turns` table, but ONLY the 2 clean turns are in `turns_fts`!
        assert_eq!(ledger.all_turns().unwrap().len(), tainted_turns.len() + 3);
        {
            let conn = ledger.writer.lock().unwrap();
            let mut fts_ids: Vec<String> = conn
                .prepare("SELECT id FROM turns_fts")
                .unwrap()
                .query_map([], |r| r.get(0))
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
            fts_ids.sort();
            assert_eq!(
                fts_ids,
                vec![
                    "clean-turn-1".to_string(),
                    "clean-turn-ffind-meta".to_string()
                ]
            );
        }

        // Sync embeddings and verify ZERO tainted turns are embedded or returned by hybrid recall.
        let embedder: Arc<dyn EmbeddingBackend> = Arc::new(HashMockEmbedder::new(64));
        let rep = ledger.sync_embeddings(&embedder, 100, 0).unwrap();
        assert_eq!(rep.turns_embedded, 2);
        assert!(ledger
            .search_past_turns("untrustedxyz", 10)
            .unwrap()
            .is_empty());
        assert!(ledger
            .search_past_turns_hybrid("untrustedxyz", 10, Some(&embedder))
            .unwrap()
            .is_empty());
        let clean_hits = ledger
            .search_past_turns_hybrid("borrow checker lifetimes", 5, Some(&embedder))
            .unwrap();
        assert_eq!(clean_hits.len(), 1);
        assert_eq!(clean_hits[0].id, "clean-turn-1");

        // Simulate a historical pre-fix (`user_version = 0`) DB that ALREADY indexed `taint-web`
        // in `turns_fts` AND `memory_embeddings`; reopening via `Ledger::open` MUST prune both
        // and NOT resurrect `taint-optout`!
        {
            let conn = ledger.writer.lock().unwrap();
            conn.execute(
                "INSERT INTO turns_fts (id, transcript_raw, reply_text) VALUES ('taint-web', 'untrustedxyz', 'injected')",
                [],
            )
            .unwrap();
            conn.pragma_update(None, "user_version", 0).unwrap();
        }
        ledger
            .upsert_memory_embedding(
                "turn",
                "taint-web",
                embedder.model_version(),
                &vec![0.125; 64],
                "stale",
            )
            .unwrap();
        drop(ledger);

        let reopened = Ledger::open(&db_path).unwrap();
        {
            let conn = reopened.writer.lock().unwrap();
            let mut fts_ids: Vec<String> = conn
                .prepare("SELECT id FROM turns_fts")
                .unwrap()
                .query_map([], |r| r.get(0))
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
            fts_ids.sort();
            assert_eq!(
                fts_ids,
                vec![
                    "clean-turn-1".to_string(),
                    "clean-turn-ffind-meta".to_string()
                ],
                "backfill migration must prune historical tainted turns and respect fts_excluded"
            );
            let mut emb_ids: Vec<String> = conn
                .prepare("SELECT item_id FROM memory_embeddings WHERE kind = 'turn'")
                .unwrap()
                .query_map([], |r| r.get(0))
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
            emb_ids.sort();
            assert_eq!(
                emb_ids,
                vec![
                    "clean-turn-1".to_string(),
                    "clean-turn-ffind-meta".to_string()
                ],
                "backfill migration must prune historical tainted turn embeddings"
            );
        }
        assert!(reopened
            .search_past_turns_hybrid("untrustedxyz", 10, Some(&embedder))
            .unwrap()
            .is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sync_work_project_entities_closes_deleted_projects_and_prunes_inactive_near_cap() {
        let root_a = std::env::temp_dir().join(format!("orca-work-a-{}", Uuid::new_v4()));
        let root_b = std::env::temp_dir().join(format!("orca-work-b-{}", Uuid::new_v4()));
        fs::create_dir_all(root_a.join("alpha-rust")).unwrap();
        fs::write(root_a.join("alpha-rust").join("Cargo.toml"), "[package]\n").unwrap();
        fs::create_dir_all(root_a.join("beta-hybrid")).unwrap();
        fs::write(root_a.join("beta-hybrid").join("Cargo.toml"), "[package]\n").unwrap();
        fs::write(root_a.join("beta-hybrid").join("package.json"), "{}").unwrap();
        fs::create_dir_all(root_b.join("other-py")).unwrap();
        fs::write(
            root_b.join("other-py").join("pyproject.toml"),
            "[project]\n",
        )
        .unwrap();

        let ledger = Ledger::open_in_memory().unwrap();
        assert_eq!(ledger.sync_work_project_entities(&root_a).unwrap(), 2);
        assert_eq!(ledger.sync_work_project_entities(&root_b).unwrap(), 1);

        // 1. Removing a stack marker (`package.json`) from `beta-hybrid` closes its `node` edge.
        fs::remove_file(root_a.join("beta-hybrid").join("package.json")).unwrap();
        assert_eq!(ledger.sync_work_project_entities(&root_a).unwrap(), 2);
        let after_marker_rm = ledger.query_graph_facts(None, 50).unwrap();
        assert!(!after_marker_rm.iter().any(|f| {
            f.subject == "beta-hybrid" && f.relation == "uses_stack" && f.object == "node"
        }));
        assert!(after_marker_rm.iter().any(|f| {
            f.subject == "beta-hybrid" && f.relation == "uses_stack" && f.object == "rust"
        }));

        // 2. Deleting `beta-hybrid` from `root_a` closes ALL its active `work_scan` edges
        //    (preserving history via `valid_to IS NOT NULL`), without touching `alpha-rust` or `other-py`!
        fs::remove_dir_all(root_a.join("beta-hybrid")).unwrap();
        assert_eq!(ledger.sync_work_project_entities(&root_a).unwrap(), 1);
        let active_facts = ledger.query_graph_facts(None, 50).unwrap();
        assert!(
            active_facts.iter().all(|f| f.subject != "beta-hybrid"),
            "deleted project must have no active edges"
        );
        assert!(active_facts.iter().any(|f| f.subject == "alpha-rust"));
        assert!(active_facts.iter().any(|f| f.subject == "other-py"));

        // Verify `beta-hybrid`'s historical edges exist with `valid_to IS NOT NULL`.
        {
            let conn = ledger.writer.lock().unwrap();
            let closed_cnt: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM edges e JOIN entities p ON p.id = e.src_id \
                     WHERE p.canonical_key = 'project:beta-hybrid' AND e.valid_to IS NOT NULL",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            let open_cnt: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM edges e JOIN entities p ON p.id = e.src_id \
                     WHERE p.canonical_key = 'project:beta-hybrid' AND e.valid_to IS NULL",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            assert!(
                closed_cnt >= 2,
                "deleted project edges must be closed with valid_to"
            );
            assert_eq!(open_cnt, 0);
        }

        // 3. Deleting the LAST remaining project in `root_a` (empty workspace) STILL closes its edges
        //    without affecting `other-py` in `root_b`!
        fs::remove_dir_all(root_a.join("alpha-rust")).unwrap();
        assert_eq!(ledger.sync_work_project_entities(&root_a).unwrap(), 0);
        let after_empty = ledger.query_graph_facts(None, 50).unwrap();
        assert!(after_empty.iter().all(|f| f.subject != "alpha-rust"));
        assert!(after_empty.iter().any(|f| f.subject == "other-py"));

        // 4. Approaching `MAX_STORED_ENTITIES` prunes orphaned inactive entities (closed edges,
        //    zero active edges) so new projects can still sync without wedging at 1000!
        let cap_ledger = Ledger::open_in_memory().unwrap();
        let cap_root = std::env::temp_dir().join(format!("orca-work-cap-{}", Uuid::new_v4()));
        fs::create_dir_all(&cap_root).unwrap();
        for i in 0..5 {
            fs::create_dir(cap_root.join(format!("old-proj-{i}"))).unwrap();
        }
        assert_eq!(cap_ledger.sync_work_project_entities(&cap_root).unwrap(), 5);
        // Delete all 5 old projects and re-sync -> creates 10 orphaned inactive entities (5 proj + 5 dir).
        for i in 0..5 {
            fs::remove_dir_all(cap_root.join(format!("old-proj-{i}"))).unwrap();
        }
        assert_eq!(cap_ledger.sync_work_project_entities(&cap_root).unwrap(), 0);
        // Fill remaining slots up to `MAX_STORED_ENTITIES` with plain entities.
        for i in 0..(MAX_STORED_ENTITIES - 10) {
            cap_ledger
                .upsert_entity("item", &format!("Item {i}"), &format!("item:{i}"), "{}")
                .unwrap();
        }
        // Now at 1000/1000 entities: create a new project `fresh-rust` and sync!
        fs::create_dir_all(cap_root.join("fresh-rust")).unwrap();
        fs::write(
            cap_root.join("fresh-rust").join("Cargo.toml"),
            "[package]\n",
        )
        .unwrap();
        assert_eq!(
            cap_ledger.sync_work_project_entities(&cap_root).unwrap(),
            1,
            "pruning orphaned inactive entities near cap must free room for new project"
        );
        let fresh_facts = cap_ledger
            .query_graph_facts(Some("fresh-rust"), 10)
            .unwrap();
        assert!(fresh_facts
            .iter()
            .any(|f| f.subject == "fresh-rust" && f.relation == "located_at"));
        assert!(fresh_facts
            .iter()
            .any(|f| f.subject == "fresh-rust" && f.object == "rust"));

        let _ = fs::remove_dir_all(&root_a);
        let _ = fs::remove_dir_all(&root_b);
        let _ = fs::remove_dir_all(&cap_root);
    }

    #[test]
    fn m4_p3_ledger_syncs_bluetooth_taint_and_sensitive_reflex_tools() {
        // `is_tainting_tool_call` matches `actions.rs` for `bluetooth_control`:
        // `list`, `status`, `taint_untrusted = true`, or any non-empty device name -> true;
        // pure power toggles with no device names -> false.
        assert!(is_tainting_tool_call(
            "bluetooth_control",
            &json!({ "action": "list" }),
            None,
        ));
        assert!(is_tainting_tool_call(
            "bluetooth_control",
            &json!({ "action": "status" }),
            None,
        ));
        assert!(is_tainting_tool_call(
            "bluetooth_control",
            &json!({ "action": "connect", "device": "AirPods" }),
            Some(&json!({ "mac": "11:22:33:44:55:66", "name": "AirPods Pro", "connected": true })),
        ));
        assert!(is_tainting_tool_call(
            "bluetooth_control",
            &json!({ "action": "other" }),
            Some(&json!({ "taint_untrusted": true })),
        ));
        assert!(!is_tainting_tool_call(
            "bluetooth_control",
            &json!({ "action": "power_on" }),
            Some(&json!({ "powered": true })),
        ));

        // `is_sensitive_reflex_tool` stays in sync with `actions::is_privacy_sensitive_tool_name`
        // for Bluetooth, local file tools, memory recall, and job delegation.
        for tool in [
            "bluetooth_control",
            "file_find",
            "file_open",
            "file_preview",
            "memory_recall",
            "read_clipboard",
            "write_clipboard",
            "get_job_details",
            "delegate_task",
            "control_job",
            "browser_read_page",
        ] {
            assert!(
                is_sensitive_reflex_tool(tool),
                "expected '{tool}' to be sensitive for reflex/privacy filtering"
            );
        }
        assert!(!is_sensitive_reflex_tool("set_volume"));
        assert!(!is_sensitive_reflex_tool("monitor_control"));
    }

    #[test]
    fn m56_reflex_candidates_reject_zero_tool_and_non_routine_in_privacy_mode() {
        let ledger = Ledger::open_in_memory().unwrap();
        let add_repeated = |prefix: &str, phrase: &str, tools: &[&str]| {
            for i in 0..3 {
                let mut t = sample_turn(
                    &format!("{prefix}-{i}"),
                    &format!("2026-11-29T12:0{i}:00Z"),
                    RouteKind::Brain,
                    500,
                    Some(100),
                );
                t.transcript_raw = phrase.to_string();
                t.tool_calls = tools
                    .iter()
                    .map(|name| ToolResult {
                        name: (*name).to_string(),
                        args: json!({}),
                        risk: RiskClass::Safe,
                        ok: true,
                        exec_ms: 10,
                        summary: "ok".to_string(),
                        data: None,
                    })
                    .collect();
                ledger.insert_turn(&t).unwrap();
            }
        };

        // Zero-tool private conversational prompt (cannot be a routine in ANY mode).
        add_repeated("zero", "explain my private lab results", &[]);
        // Non-routine tools (`timer_set`, `open_url`) must not leak in privacy mode.
        add_repeated("timer", "set a timer for ten minutes", &["timer_set"]);
        add_repeated("url", "open secret internal wiki", &["open_url"]);
        // Routine-allowed but privacy-sensitive (`bluetooth_control`) must not leak in privacy mode.
        add_repeated(
            "bt",
            "connect my private headphones",
            &["bluetooth_control"],
        );
        // Mixed routine + non-routine tool turn must not leak in privacy mode.
        add_repeated(
            "mixed",
            "launch spotify and open secret link",
            &["launch_app", "open_url"],
        );
        // Safe routine-allowlisted, non-sensitive tool turn stays eligible.
        add_repeated("safe", "open spotify", &["launch_app"]);

        let normal_snap = ledger
            .query_usage_snapshot_with_privacy(Some("2026-11-29T00:00:00Z"), false)
            .unwrap();
        assert!(
            normal_snap
                .reflex_candidates
                .iter()
                .all(|c| c.phrase != "explain my private lab results"),
            "zero-tool conversational turns must never become reflex candidates"
        );

        let priv_snap = ledger
            .query_usage_snapshot_with_privacy(Some("2026-11-29T00:00:00Z"), true)
            .unwrap();
        assert_eq!(priv_snap.reflex_candidates.len(), 1);
        assert_eq!(priv_snap.reflex_candidates[0].phrase, "open spotify");
        assert_eq!(
            priv_snap.reflex_candidates[0].top_tool.as_deref(),
            Some("launch_app")
        );
    }

    #[test]
    fn m56_purge_and_export_handle_oversized_days_without_panic() {
        let ledger = Ledger::open_in_memory().unwrap();
        let now = DateTime::parse_from_rfc3339("2026-11-29T15:30:00Z")
            .unwrap()
            .with_timezone(&Utc);
        ledger
            .insert_turn(&sample_turn(
                "keep-0001",
                "2026-11-29T10:00:00Z",
                RouteKind::T0Fixed,
                120,
                None,
            ))
            .unwrap();

        for huge in [200_000_000u32, u32::MAX] {
            let err = ledger.purge_older_than_at(huge, now).expect_err(
                "oversized older_than_days must return InvalidInput instead of panicking",
            );
            assert!(
                matches!(err, LedgerError::InvalidInput(_)),
                "expected LedgerError::InvalidInput for days={huge}, got {err:?}"
            );
        }

        // Export with oversized since_days falls back cleanly to all-time without panicking.
        let out_dir = std::env::temp_dir().join(format!("orca_export_huge_{}", Uuid::new_v4()));
        fs::create_dir_all(&out_dir).unwrap();
        let out_file = out_dir.join("dataset.jsonl");
        let stats = ledger
            .export_dataset_at(
                &out_file,
                &ExportDatasetOptions {
                    format: ExportFormat::Raw,
                    since_days: Some(u32::MAX),
                    only_with_decisions: false,
                    exclude_errors: false,
                },
                now,
            )
            .unwrap();
        assert_eq!(stats.rows_exported, 1);
        let _ = fs::remove_dir_all(&out_dir);

        // `is_tainting_tool_call` syncs `routine_run` `taint_untrusted` flag.
        assert!(is_tainting_tool_call(
            "routine_run",
            &json!({ "name": "bt_connect" }),
            Some(&json!({ "routine": "bt_connect", "taint_untrusted": true })),
        ));
        assert!(!is_tainting_tool_call(
            "routine_run",
            &json!({ "name": "focus" }),
            Some(&json!({ "routine": "focus" })),
        ));
    }

    #[test]
    fn user_version_migration_upgrades_legacy_db_and_skips_backfill_on_reopen() {
        let dir = std::env::temp_dir().join(format!("orca-ledger-uv-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("ledger.db");

        // 1. Create a legacy `user_version = 0` DB missing all 8 `MIGRATION_COLUMNS` and FTS tables.
        {
            let conn = Connection::open(&db_path).unwrap();
            let initial_uv: i64 = conn
                .pragma_query_value(None, "user_version", |r| r.get(0))
                .unwrap();
            assert_eq!(initial_uv, 0);
            conn.execute_batch(
                r#"
                CREATE TABLE turns (
                  id                     TEXT PRIMARY KEY,
                  ts_utc                 TEXT NOT NULL,
                  session_id             TEXT NOT NULL,
                  trigger_mode           TEXT NOT NULL,
                  wake_score             REAL,
                  transcript_raw         TEXT NOT NULL,
                  audio_duration_ms      INTEGER,
                  active_window_class    TEXT,
                  active_window_title    TEXT,
                  active_workspace       INTEGER,
                  open_apps_json         TEXT,
                  route                  TEXT NOT NULL,
                  matched_rule           TEXT,
                  model_id               TEXT,
                  thinking_level         TEXT,
                  prompt_tokens          INTEGER,
                  completion_tokens      INTEGER,
                  tool_calls_json        TEXT NOT NULL,
                  reply_text             TEXT,
                  error_text             TEXT,
                  latency_asr_ms         INTEGER,
                  latency_route_ms       INTEGER,
                  latency_exec_ms        INTEGER,
                  latency_ttfa_ms        INTEGER,
                  latency_total_ms       INTEGER,
                  barge_in_interrupted   INTEGER DEFAULT 0,
                  user_feedback          TEXT,
                  correction_note        TEXT
                );
                INSERT INTO turns (
                  id, ts_utc, session_id, trigger_mode, transcript_raw, route, tool_calls_json, reply_text
                ) VALUES (
                  'legacy-uv0-turn', '2026-11-28T10:00:00Z', 'sess-legacy', 'cli_text',
                  'explain rust trait coherence rules', 'gemini_flash', '[]',
                  'The orphan rule prevents conflicting trait implementations.'
                );
                "#,
            )
            .unwrap();
        }

        // 2. Opening via `Ledger::open` migrates missing columns, backfills FTS, and stamps `user_version`.
        let migrated = Ledger::open(&db_path).unwrap();
        assert_eq!(migrated.schema_version().unwrap(), LEDGER_SCHEMA_VERSION);
        {
            let conn = migrated.writer.lock().unwrap();
            let cols: HashSet<String> = conn
                .prepare("PRAGMA table_info(turns)")
                .unwrap()
                .query_map([], |r| r.get::<_, String>(1))
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
            for &(col_name, _) in MIGRATION_COLUMNS {
                assert!(
                    cols.contains(col_name),
                    "expected migrated column '{col_name}' to exist"
                );
            }
        }
        let legacy_hits = migrated.search_past_turns("coherence", 5).unwrap();
        assert_eq!(legacy_hits.len(), 1);
        assert_eq!(legacy_hits[0].id, "legacy-uv0-turn");

        // 3. Insert an unindexed row directly into `turns` while `user_version == LEDGER_SCHEMA_VERSION`,
        //    then reopen: startup MUST skip the redundant full FTS backfill scan and keep `user_version`.
        {
            let conn = migrated.writer.lock().unwrap();
            conn.execute(
                "INSERT INTO turns (id, ts_utc, session_id, trigger_mode, transcript_raw, route, tool_calls_json, reply_text) \
                 VALUES ('raw-unindexed', '2026-11-28T10:05:00Z', 'sess-raw', 'cli_text', 'sentinelunindexedtoken', 'gemini_flash', '[]', 'skip scan')",
                [],
            )
            .unwrap();
        }
        drop(migrated);

        let reopened = Ledger::open(&db_path).unwrap();
        assert_eq!(reopened.schema_version().unwrap(), LEDGER_SCHEMA_VERSION);
        assert!(
            reopened
                .search_past_turns("sentinelunindexedtoken", 5)
                .unwrap()
                .is_empty(),
            "already-migrated DB must skip full FTS backfill scan on startup"
        );

        // Normal inserts and searches continue working cleanly on the reopened DB.
        let mut fresh = sample_turn(
            "fresh-after-reopen",
            "2026-11-28T11:00:00Z",
            RouteKind::Brain,
            300,
            Some(100),
        );
        fresh.transcript_raw = "how does sqlite user_version work".to_string();
        fresh.reply_text = Some("It stores a 32-bit schema revision in the DB header.".to_string());
        reopened
            .insert_turn_with_cache(
                &fresh,
                true,
                TurnCacheUsage {
                    cache_read_tokens: Some(128),
                    cache_creation_tokens: Some(64),
                    web_search_requests: Some(1),
                },
            )
            .unwrap();
        let fresh_hits = reopened.search_past_turns("user_version", 5).unwrap();
        assert_eq!(fresh_hits.len(), 1);
        assert_eq!(fresh_hits[0].id, "fresh-after-reopen");
        assert_eq!(
            reopened.get_turn_cache_usage("fresh-after-reopen").unwrap(),
            Some(TurnCacheUsage {
                cache_read_tokens: Some(128),
                cache_creation_tokens: Some(64),
                web_search_requests: Some(1),
            })
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_legacy_v0_opens_migrate_transactionally_without_races() {
        let dir = std::env::temp_dir().join(format!("orca-ledger-uv-race-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("ledger.db");

        // Create a legacy `user_version = 0` rollback-journal DB missing all 8 `MIGRATION_COLUMNS`
        // and all FTS tables, with legacy rows in both `turns` and `memories`.
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                r#"
                CREATE TABLE turns (
                  id                     TEXT PRIMARY KEY,
                  ts_utc                 TEXT NOT NULL,
                  session_id             TEXT NOT NULL,
                  trigger_mode           TEXT NOT NULL,
                  wake_score             REAL,
                  transcript_raw         TEXT NOT NULL,
                  audio_duration_ms      INTEGER,
                  active_window_class    TEXT,
                  active_window_title    TEXT,
                  active_workspace       INTEGER,
                  open_apps_json         TEXT,
                  route                  TEXT NOT NULL,
                  matched_rule           TEXT,
                  model_id               TEXT,
                  thinking_level         TEXT,
                  prompt_tokens          INTEGER,
                  completion_tokens      INTEGER,
                  tool_calls_json        TEXT NOT NULL,
                  reply_text             TEXT,
                  error_text             TEXT,
                  latency_asr_ms         INTEGER,
                  latency_route_ms       INTEGER,
                  latency_exec_ms        INTEGER,
                  latency_ttfa_ms        INTEGER,
                  latency_total_ms       INTEGER,
                  barge_in_interrupted   INTEGER DEFAULT 0,
                  user_feedback          TEXT,
                  correction_note        TEXT
                );
                CREATE TABLE memories (
                  id             TEXT PRIMARY KEY,
                  ts_utc         TEXT NOT NULL,
                  updated_ts_utc TEXT NOT NULL,
                  category       TEXT NOT NULL,
                  content        TEXT NOT NULL,
                  pinned         INTEGER NOT NULL DEFAULT 0
                );
                INSERT INTO turns (
                  id, ts_utc, session_id, trigger_mode, transcript_raw, route, tool_calls_json, reply_text
                ) VALUES (
                  'race-uv0-turn-1', '2026-11-28T10:00:00Z', 'sess-race', 'cli_text',
                  'how does transactional sqlite migration work', 'gemini_flash', '[]',
                  'BEGIN IMMEDIATE serializes DDL and backfill cleanly.'
                );
                INSERT INTO memories (
                  id, ts_utc, updated_ts_utc, category, content, pinned
                ) VALUES (
                  'race-uv0-mem-1', '2026-11-28T10:00:00Z', '2026-11-28T10:00:00Z',
                  'work', 'concurrent migration sentinel memory', 1
                );
                "#,
            )
            .unwrap();
        }

        // Open the SAME legacy DB file simultaneously across 4 threads behind a barrier.
        let barrier = Arc::new(std::sync::Barrier::new(4));
        let mut handles = Vec::with_capacity(4);
        for _ in 0..4 {
            let b = Arc::clone(&barrier);
            let p = db_path.clone();
            handles.push(std::thread::spawn(move || {
                b.wait();
                Ledger::open(&p)
            }));
        }

        let mut ledgers = Vec::with_capacity(4);
        for (idx, h) in handles.into_iter().enumerate() {
            let ledger = h
                .join()
                .expect("worker thread must not panic")
                .unwrap_or_else(|err| {
                    panic!("concurrent Ledger::open thread {idx} failed with race error: {err}")
                });
            assert_eq!(ledger.schema_version().unwrap(), LEDGER_SCHEMA_VERSION);
            ledgers.push(ledger);
        }

        // Verify all 8 columns exist and FTS backfill ran exactly once with zero duplicates.
        {
            let conn = ledgers[0].writer.lock().unwrap();
            let cols: HashSet<String> = conn
                .prepare("PRAGMA table_info(turns)")
                .unwrap()
                .query_map([], |r| r.get::<_, String>(1))
                .unwrap()
                .collect::<Result<_, _>>()
                .unwrap();
            for &(col_name, _) in MIGRATION_COLUMNS {
                assert!(
                    cols.contains(col_name),
                    "expected migrated column '{col_name}' to exist"
                );
            }
            let turn_fts_count: i64 = conn
                .query_row("SELECT COUNT(*) FROM turns_fts", [], |r| r.get(0))
                .unwrap();
            let mem_fts_count: i64 = conn
                .query_row("SELECT COUNT(*) FROM memories_fts", [], |r| r.get(0))
                .unwrap();
            assert_eq!(turn_fts_count, 1, "turns_fts must have exactly 1 row");
            assert_eq!(mem_fts_count, 1, "memories_fts must have exactly 1 row");
        }
        let turn_hits = ledgers[0].search_past_turns("transactional", 5).unwrap();
        assert_eq!(turn_hits.len(), 1);
        assert_eq!(turn_hits[0].id, "race-uv0-turn-1");
        let mem_hits = ledgers[1].search_memories("sentinel", 5).unwrap();
        assert_eq!(mem_hits.len(), 1);
        assert_eq!(mem_hits[0].id, "race-uv0-mem-1");

        drop(ledgers);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ledger_aggregates_legacy_gemini_flash_and_new_brain_rows_identically() {
        let dir =
            std::env::temp_dir().join(format!("orca-ledger-brain-compat-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("ledger.db");

        // 1. Seed a legacy SQLite turn with route = 'gemini_flash' before opening Ledger
        //    so FTS migration/backfill, stats, usage_snapshot, tail, and search all process it.
        {
            let ledger = Ledger::open(&db_path).unwrap();
            {
                let conn = ledger.writer.lock().unwrap();
                conn.execute(
                    "INSERT INTO turns (
                        id, ts_utc, session_id, trigger_mode, transcript_raw, route,
                        model_id, prompt_tokens, completion_tokens, tool_calls_json, reply_text,
                        latency_ttfa_ms, latency_total_ms
                    ) VALUES (
                        'legacy-gf-turn-1', '2026-12-01T10:00:00Z', 'sess-compat', 'cli_text',
                        'explain legacy proton propulsion', 'gemini_flash',
                        'gemini-3.5-flash-lite', 120, 40, '[]', 'Legacy proton explanation.',
                        180, 420
                    )",
                    [],
                )
                .unwrap();
                // Force FTS backfill path on next open by resetting user_version = 0.
                conn.pragma_update(None, "user_version", 0i32).unwrap();
            }
        }

        // 2. Reopen Ledger (runs FTS backfill) and insert a new RouteKind::Brain turn + api_usage rows.
        let ledger = Ledger::open(&db_path).unwrap();
        let mut modern_turn = sample_turn(
            "modern-brain-turn-1",
            "2026-12-01T10:05:00Z",
            RouteKind::Brain,
            460,
            Some(190),
        );
        modern_turn.transcript_raw = "explain modern proton propulsion".to_string();
        modern_turn.reply_text = Some("Modern proton explanation.".to_string());
        modern_turn.model_id = Some("claude-haiku-5-5".to_string());
        modern_turn.prompt_tokens = Some(200);
        modern_turn.completion_tokens = Some(60);
        ledger.insert_turn(&modern_turn).unwrap();

        // Also record both legacy `"gemini_flash"` and modern `"brain"` api_usage rows.
        ledger
            .record_api_usage_at(
                "2026-12-01T10:00:01Z",
                API_USAGE_KIND_GEMINI_FLASH,
                "gemini-3.5-flash-lite",
                120,
                40,
                Some(180),
            )
            .unwrap();
        ledger
            .record_api_usage_at(
                "2026-12-01T10:05:01Z",
                API_USAGE_KIND_BRAIN,
                "claude-haiku-5-5",
                200,
                60,
                Some(190),
            )
            .unwrap();

        // 3. `tail` deserializes both rows as `RouteKind::Brain`.
        let tail = ledger.tail(10).unwrap();
        assert_eq!(tail.len(), 2);
        assert!(tail.iter().all(|t| t.route == RouteKind::Brain));

        // 4. `stats` counts both rows in `gemini_turns` with combined token totals.
        let stats = ledger.stats().unwrap();
        assert_eq!(stats.total_turns, 2);
        assert_eq!(stats.gemini_turns, 2);
        assert_eq!(stats.total_prompt_tokens, 320);
        assert_eq!(stats.total_completion_tokens, 100);

        // 5. `usage_snapshot` counts both rows in `cloud_turns` and deduplicates api_usage cleanly.
        let snap = ledger
            .query_usage_snapshot_with_privacy(None, false)
            .unwrap();
        assert_eq!(snap.total_turns, 2);
        assert_eq!(snap.cloud_turns, 2);
        assert_eq!(snap.local_turns, 0);
        assert_eq!(snap.tokens_by_model.len(), 2);
        let total_prompt: u64 = snap.tokens_by_model.iter().map(|m| m.prompt_tokens).sum();
        let total_comp: u64 = snap
            .tokens_by_model
            .iter()
            .map(|m| m.completion_tokens)
            .sum();
        assert_eq!(
            total_prompt, 320,
            "dual-logged brain/gemini_flash tokens must not double-count"
        );
        assert_eq!(total_comp, 100);

        // 6. Episodic FTS search returns BOTH the legacy 'gemini_flash' row and the new 'brain' row.
        let hits = ledger.search_past_turns("proton propulsion", 10).unwrap();
        let hit_ids: HashSet<&str> = hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(hits.len(), 2);
        assert!(hit_ids.contains("legacy-gf-turn-1"));
        assert!(hit_ids.contains("modern-brain-turn-1"));

        drop(ledger);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dedicated_wal_reader_runs_concurrently_with_writer_and_enforces_query_only() {
        let dir = std::env::temp_dir().join(format!("orca-ledger-wal-rw-{}", uuid::Uuid::new_v4()));
        let db_path = dir.join("orca").join("ledger.db");

        // In-memory ledger shares writer & reader Arc; file-backed uses distinct connections.
        let mem = Ledger::open_in_memory().unwrap();
        assert!(
            Arc::ptr_eq(&mem.writer, &mem.reader),
            "in-memory ledger must share one connection between writer and reader"
        );

        let ledger = Ledger::open(&db_path).unwrap();
        assert!(
            !Arc::ptr_eq(&ledger.writer, &ledger.reader),
            "file-backed ledger must use distinct writer and reader connections"
        );

        // Verify PRAGMAs on both writer and reader connections.
        {
            let w = ledger.writer.lock().unwrap();
            let jm: String = w
                .pragma_query_value(None, "journal_mode", |r| r.get(0))
                .unwrap();
            let bt: i64 = w
                .pragma_query_value(None, "busy_timeout", |r| r.get(0))
                .unwrap();
            let sd: i64 = w
                .pragma_query_value(None, "secure_delete", |r| r.get(0))
                .unwrap();
            let fk: i64 = w
                .pragma_query_value(None, "foreign_keys", |r| r.get(0))
                .unwrap();
            let qo: i64 = w
                .pragma_query_value(None, "query_only", |r| r.get(0))
                .unwrap();
            assert_eq!(jm.to_ascii_lowercase(), "wal");
            assert_eq!(bt, 5000);
            assert_eq!(sd, 1);
            assert_eq!(fk, 1);
            assert_eq!(qo, 0);
        }
        {
            let r = ledger.reader.lock().unwrap();
            let bt: i64 = r
                .pragma_query_value(None, "busy_timeout", |r| r.get(0))
                .unwrap();
            let qo: i64 = r
                .pragma_query_value(None, "query_only", |r| r.get(0))
                .unwrap();
            let fk: i64 = r
                .pragma_query_value(None, "foreign_keys", |r| r.get(0))
                .unwrap();
            assert_eq!(bt, 5000);
            assert_eq!(qo, 1, "dedicated WAL reader must enforce query_only = ON");
            assert_eq!(fk, 1);
            assert!(
                r.execute("DELETE FROM turns", []).is_err(),
                "query_only reader connection must reject mutations"
            );
        }

        // Seed initial data so all read queries return non-empty results.
        let mut seed_turn = sample_turn(
            "wal-seed-turn-1",
            "2026-12-01T12:00:00Z",
            RouteKind::Brain,
            250,
            Some(90),
        );
        seed_turn.transcript_raw = "check rust sqlite wal concurrency".to_string();
        seed_turn.reply_text = Some("WAL reader runs without writer contention.".to_string());
        ledger
            .insert_turn_with_cache(
                &seed_turn,
                true,
                TurnCacheUsage {
                    cache_read_tokens: Some(32),
                    cache_creation_tokens: Some(16),
                    web_search_requests: Some(1),
                },
            )
            .unwrap();
        ledger
            .save_memory("prefs", "wal dedicated reader sentinel memory", true)
            .unwrap();
        let proj = ledger
            .upsert_entity("project", "orca", "project:orca", "{}")
            .unwrap();
        let stack = ledger
            .upsert_entity("stack", "rust", "stack:rust", "{}")
            .unwrap();
        ledger
            .upsert_edge(&proj.id, "uses_stack", &stack.id, 1.0, "test", true)
            .unwrap();

        // Proof of zero read-vs-write lock contention: hold `writer` lock on a background thread
        // while verifying ALL pure read queries complete immediately on `reader`!
        let (writer_locked_tx, writer_locked_rx) = std::sync::mpsc::channel();
        let (release_writer_tx, release_writer_rx) = std::sync::mpsc::channel();
        let ledger_w = ledger.clone();
        let writer_holder = std::thread::spawn(move || {
            let _guard = ledger_w.writer.lock().unwrap();
            writer_locked_tx.send(()).unwrap();
            release_writer_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("reads must finish while writer lock is held");
        });
        writer_locked_rx
            .recv_timeout(Duration::from_secs(5))
            .unwrap();

        let ledger_r = ledger.clone();
        let export_path = dir.join("export-while-writer-held.jsonl");
        let export_path_r = export_path.clone();
        let (reads_done_tx, reads_done_rx) = std::sync::mpsc::channel();
        let reader_thread = std::thread::spawn(move || {
            assert_eq!(ledger_r.schema_version().unwrap(), LEDGER_SCHEMA_VERSION);
            assert_eq!(ledger_r.stats().unwrap().total_turns, 1);
            assert_eq!(ledger_r.tail(10).unwrap().len(), 1);
            assert_eq!(ledger_r.all_turns().unwrap().len(), 1);
            assert_eq!(
                ledger_r
                    .get_turn_cache_usage("wal-seed-turn-1")
                    .unwrap()
                    .unwrap()
                    .cache_read_tokens,
                Some(32)
            );
            assert_eq!(ledger_r.list_memories(10).unwrap().len(), 1);
            assert_eq!(ledger_r.search_memories("sentinel", 10).unwrap().len(), 1);
            assert_eq!(
                ledger_r
                    .search_memories_ranked("sentinel", 10)
                    .unwrap()
                    .len(),
                1
            );
            assert_eq!(
                ledger_r.search_past_turns("concurrency", 10).unwrap().len(),
                1
            );
            assert_eq!(ledger_r.embedded_memory_count().unwrap(), 0);
            assert_eq!(
                ledger_r
                    .query_usage_snapshot_with_privacy(None, false)
                    .unwrap()
                    .total_turns,
                1
            );
            assert_eq!(
                ledger_r.query_graph_facts(Some("orca"), 5).unwrap().len(),
                1
            );
            let exp_stats = ledger_r
                .export_dataset(&export_path_r, &ExportDatasetOptions::default())
                .unwrap();
            assert_eq!(exp_stats.rows_exported, 1);
            reads_done_tx.send(()).unwrap();
        });

        reads_done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("all read queries must complete without stalling behind held writer mutex");
        release_writer_tx.send(()).unwrap();
        writer_holder.join().unwrap();
        reader_thread.join().unwrap();

        // Stress test concurrent writers (including VACUUM via forget_memory) + readers under WAL.
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let start_barrier = Arc::new(std::sync::Barrier::new(6));
        let mut writer_handles = Vec::new();
        for w_idx in 0..2usize {
            let l = ledger.clone();
            let b = Arc::clone(&start_barrier);
            writer_handles.push(std::thread::spawn(move || {
                b.wait();
                for i in 0..25usize {
                    let mut turn = sample_turn(
                        &format!("wal-stress-w{w_idx}-t{i}"),
                        &format!("2026-12-02T10:{:02}:{:02}Z", w_idx, i),
                        RouteKind::Brain,
                        150 + i as i64,
                        Some(50),
                    );
                    turn.transcript_raw = format!("concurrent write worker {w_idx} item {i}");
                    turn.reply_text = Some(format!("reply {w_idx}-{i}"));
                    l.insert_turn(&turn).unwrap();

                    let mem = l
                        .save_memory("stress", &format!("worker {w_idx} memory {i}"), false)
                        .unwrap();
                    if i % 10 == 9 {
                        // Exercise VACUUM + wal_checkpoint(TRUNCATE) while readers are active!
                        let _ = l.forget_memory(&mem.id).unwrap();
                    }
                }
            }));
        }

        let mut reader_handles = Vec::new();
        for _ in 0..4usize {
            let l = ledger.clone();
            let b = Arc::clone(&start_barrier);
            let stop_flag = Arc::clone(&stop);
            reader_handles.push(std::thread::spawn(move || {
                b.wait();
                let mut iterations = 0usize;
                while !stop_flag.load(std::sync::atomic::Ordering::Acquire) || iterations < 10 {
                    let st = l.stats().unwrap();
                    assert!(st.total_turns >= 1);
                    let _ = l.tail(10).unwrap();
                    let mems = l.list_memories(50).unwrap();
                    assert!(!mems.is_empty());
                    let _ = l.search_memories_ranked("worker", 10).unwrap();
                    let _ = l.search_past_turns("concurrent", 10).unwrap();
                    let snap = l.query_usage_snapshot_with_privacy(None, false).unwrap();
                    assert!(snap.total_turns >= 1);
                    let _ = l.query_graph_facts(Some("orca"), 5).unwrap();
                    iterations += 1;
                }
                iterations
            }));
        }

        for h in writer_handles {
            h.join().expect("writer thread must complete cleanly");
        }
        stop.store(true, std::sync::atomic::Ordering::Release);
        for h in reader_handles {
            let count = h.join().expect("reader thread must complete cleanly");
            assert!(count >= 10);
        }

        // Verify exact final consistency after all concurrent writers & readers finish.
        // 1 seed turn + 2 * 25 stress turns = 51 turns.
        assert_eq!(ledger.stats().unwrap().total_turns, 51);
        assert_eq!(
            ledger
                .query_usage_snapshot_with_privacy(None, false)
                .unwrap()
                .total_turns,
            51
        );
        // 1 seed memory + 2 * (25 - 2 forgotten) = 47 memories.
        assert_eq!(ledger.list_memories(200).unwrap().len(), 47);

        drop(ledger);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn ledger_open_refuses_symlinks_and_enforces_private_0600_0700_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!("orca-ledger-perm-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();

        // 1. Fresh `orca/ledger.db` creates `orca/` with 0700 and `ledger.db` (+ sidecars) with 0600.
        let state_dir = dir.join("orca");
        let db_path = state_dir.join("ledger.db");
        let ledger = Ledger::open(&db_path).unwrap();
        let dir_mode = fs::symlink_metadata(&state_dir)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        let db_mode = fs::symlink_metadata(&db_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700);
        assert_eq!(db_mode, 0o600);
        for suffix in ["-wal", "-shm"] {
            let sidecar = PathBuf::from(format!("{}{suffix}", db_path.display()));
            if sidecar.exists() {
                let smode = fs::symlink_metadata(&sidecar).unwrap().permissions().mode() & 0o777;
                assert_eq!(smode, 0o600, "sidecar {suffix} must be 0600");
            }
        }
        drop(ledger);

        // 2. Symlinked parent directory is refused.
        let real_dir = dir.join("real_parent");
        fs::create_dir_all(&real_dir).unwrap();
        let link_parent = dir.join("link_parent");
        std::os::unix::fs::symlink(&real_dir, &link_parent).unwrap();
        let err = Ledger::open(&link_parent.join("ledger.db")).err().unwrap();
        assert!(
            matches!(err, LedgerError::Io(_)),
            "symlinked parent must be rejected, got {err:?}"
        );

        // 3. Dangling and existing leaf symlinks at `ledger.db` are refused.
        let dangling = dir.join("dangling.db");
        std::os::unix::fs::symlink(dir.join("nonexistent_target.db"), &dangling).unwrap();
        assert!(matches!(Ledger::open(&dangling), Err(LedgerError::Io(_))));

        let target_file = dir.join("real_target.db");
        fs::write(&target_file, b"").unwrap();
        let existing_link = dir.join("existing_link.db");
        std::os::unix::fs::symlink(&target_file, &existing_link).unwrap();
        assert!(matches!(
            Ledger::open(&existing_link),
            Err(LedgerError::Io(_))
        ));

        // 4. Symlinked `-wal` sidecar is refused.
        let sidecar_db = dir.join("sidecar_victim.db");
        let wal_link = PathBuf::from(format!("{}-wal", sidecar_db.display()));
        std::os::unix::fs::symlink(dir.join("some_victim"), &wal_link).unwrap();
        assert!(matches!(Ledger::open(&sidecar_db), Err(LedgerError::Io(_))));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn poisoned_ledger_mutexes_fail_cleanly_with_lock_poisoned() {
        let dir = std::env::temp_dir().join(format!("orca-ledger-poison-{}", uuid::Uuid::new_v4()));
        let db_path = dir.join("ledger.db");
        let ledger = Ledger::open(&db_path).unwrap();

        // Poison the reader mutex only -> reader queries must return `LedgerError::LockPoisoned`
        // while writer still works independently!
        let reader_arc = Arc::clone(&ledger.reader);
        let _ = std::thread::spawn(move || {
            let _guard = reader_arc.lock().unwrap();
            panic!("intentional reader poison");
        })
        .join();
        assert!(matches!(ledger.stats(), Err(LedgerError::LockPoisoned)));
        assert!(matches!(
            ledger.list_memories(5),
            Err(LedgerError::LockPoisoned)
        ));
        assert!(matches!(
            ledger.query_usage_snapshot_with_privacy(None, false),
            Err(LedgerError::LockPoisoned)
        ));

        // Poison the writer mutex -> writer calls must return `LedgerError::LockPoisoned`.
        let writer_arc = Arc::clone(&ledger.writer);
        let _ = std::thread::spawn(move || {
            let _guard = writer_arc.lock().unwrap();
            panic!("intentional writer poison");
        })
        .join();
        let turn = sample_turn(
            "poison-turn",
            "2026-12-01T10:00:00Z",
            RouteKind::T0Fixed,
            10,
            None,
        );
        assert!(matches!(
            ledger.insert_turn(&turn),
            Err(LedgerError::LockPoisoned)
        ));
        assert!(matches!(
            ledger.save_memory("general", "blocked", false),
            Err(LedgerError::LockPoisoned)
        ));

        drop(ledger);
        let _ = fs::remove_dir_all(&dir);
    }
}
