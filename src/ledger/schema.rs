//! SQLite WAL schema, `PRAGMA` configuration, `user_version` migrations, FTS5 backfill,
//! and injection-safe FTS5 query/text helpers for `ledger.db`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::Duration;

use chrono::{DateTime, Utc};
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde::Deserialize;
use serde_json::Value;
use tracing::warn;

use crate::types::ToolResult;

use super::{sanitize_ledger_text, LedgerError, LEDGER_SCHEMA_VERSION};

/// Table discriminator in `fts_rowid_map` for `memories_fts`.
pub(super) const FTS_MAP_TABLE_MEMORIES: &str = "memories";
/// Table discriminator in `fts_rowid_map` for `turns_fts`.
pub(super) const FTS_MAP_TABLE_TURNS: &str = "turns";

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
  web_search_requests    INTEGER,
  live_token_counts      TEXT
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
pub(super) const MIGRATION_COLUMNS: &[(&str, &str)] = &[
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
    (
        "live_token_counts",
        "ALTER TABLE turns ADD COLUMN live_token_counts TEXT",
    ),
];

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

pub(super) fn configure_and_migrate(
    conn: &mut Connection,
    enable_wal: bool,
) -> Result<(), LedgerError> {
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
    let previous = read_user_version(&tx)?;
    if previous < LEDGER_SCHEMA_VERSION {
        tx.execute_batch(SCHEMA_SQL)?;
        tx.execute_batch(
            "INSERT INTO memories_fts(memories_fts, rank) VALUES('secure-delete', 1);\
             INSERT INTO turns_fts(turns_fts, rank) VALUES('secure-delete', 1);",
        )?;
        ensure_discourse_columns(&tx)?;
        tx.execute_batch("CREATE INDEX IF NOT EXISTS idx_turns_thread_id ON turns(thread_id);")?;
        // v2 adds only nullable numeric metadata. Avoid rewriting any
        // existing v1 text or its search index during this upgrade.
        if previous == 0 {
            backfill_fts_indexes(&mut tx)?;
        }
        tx.pragma_update(None, "user_version", LEDGER_SCHEMA_VERSION)?;
    } else if !ledger_schema_is_current(&tx)? {
        tx.execute_batch(SCHEMA_SQL)?;
        tx.execute_batch("CREATE INDEX IF NOT EXISTS idx_turns_thread_id ON turns(thread_id);")?;
    }
    tx.commit()?;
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
pub(super) fn delete_memory_fts_row_tx(conn: &Connection, id: &str) -> Result<(), LedgerError> {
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
pub(super) fn scrub_and_compact_after_delete(conn: &Connection, is_file_backed: bool) {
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

fn tool_calls_json_has_taint(tool_calls_json: &str) -> bool {
    let trimmed = tool_calls_json.trim();
    if trimmed.is_empty() || trimmed == "[]" {
        return false;
    }
    match serde_json::from_str::<Vec<ToolCallTaintInspect>>(trimmed) {
        Ok(items) => items.iter().any(|tc| {
            !crate::tool_policy::classify_tool_call_taint(
                &tc.name,
                &tc.args,
                tc.data.as_ref(),
                true,
            )
            .is_empty()
        }),
        // Fail closed on unparseable non-empty tool call telemetry.
        Err(_) => true,
    }
}

/// Returns `true` strictly for completed, non-empty, non-redacted, non-error `gemini_flash` turns
/// (excluding `t0_fixed`, `t0_5_decision:*`, `cancelled`, `error`, and tainted-tool turns).
pub(super) fn should_index_turn_in_fts(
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
    if tool_calls.iter().any(|tc| {
        !crate::tool_policy::classify_tool_call_taint(&tc.name, &tc.args, tc.data.as_ref(), true)
            .is_empty()
    }) {
        return false;
    }
    true
}

pub(super) fn should_index_turn_json(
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
    if !matches!(route_trimmed, "brain" | "local_brain" | "gemini_flash") {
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

pub(super) fn is_fts_stopword(tok: &str) -> bool {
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
pub(super) fn extract_fts_tokens(raw: &str) -> Vec<String> {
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

pub(super) fn query_has_short_or_symbolic_token(raw: &str) -> bool {
    raw.split_whitespace()
        .any(|word| word.chars().count() <= 2 || word.chars().any(|c| !c.is_alphanumeric()))
}

/// Builds a strictly injection-safe SQLite FTS5 `MATCH` expression from alphanumeric tokens.
///
/// Every token is stripped to strictly alphanumeric characters and double-quoted so FTS5 syntax
/// operators (`AND`, `OR`, `NOT`, `NEAR`, `:`, `^`, `(`, `)`, `*`, `"`) never throw syntax errors.
pub(super) fn build_safe_fts5_match(tokens: &[String], join_or: bool) -> Option<String> {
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

pub(super) fn recency_boost_from_ts(ts_utc: &str, now: DateTime<Utc>, half_life_days: f64) -> f64 {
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

pub(super) fn truncate_excerpt(input: &str, max_chars: usize) -> String {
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
