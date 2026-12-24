//! Turn persistence, tail/stats queries, feedback marking, and private JSONL dataset export.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Instant;

use chrono::{DateTime, Utc};
use rusqlite::{params, OptionalExtension, TransactionBehavior};
use serde::Serialize;
use serde_json::{json, Value};
use tracing::warn;
use uuid::Uuid;

use crate::codec::scrub_text_for_training;
use crate::types::{
    LedgerStats, RiskClass, RouteKind, ToolResult, TriggerMode, TurnCacheUsage, TurnRecord,
};

use super::schema::{should_index_turn_in_fts, FTS_MAP_TABLE_TURNS};
use super::{
    percentile, ExportDatasetOptions, ExportDatasetStats, ExportFormat, Ledger, LedgerError,
    AUTO_PRUNE_INTERVAL, TRAINING_SCHEMA_VERSION,
};

impl Ledger {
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
        self.insert_turn_with_usage(rec, index_in_fts, cache, None)
    }

    pub(crate) fn insert_turn_with_usage(
        &self,
        rec: &TurnRecord,
        index_in_fts: bool,
        cache: TurnCacheUsage,
        breakdown: Option<crate::types::LiveTokenBreakdown>,
    ) -> Result<(), LedgerError> {
        let live_counts = breakdown
            .filter(|b| b.input_count() > 0 || b.output_count() > 0)
            .map(|b| serde_json::to_string(&b))
            .transpose()?;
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
                cache_read_tokens, cache_creation_tokens, web_search_requests, live_token_counts
            ) VALUES (
                ?1, ?2, ?3,
                ?4, ?5, ?6, ?7,
                ?8, ?9, ?10, ?11,
                ?12, ?13, ?14, ?15, ?16, ?17,
                ?18, ?19, ?20,
                ?21, ?22, ?23, ?24, ?25,
                ?26, ?27, ?28,
                ?29, ?30, ?31, ?32, ?33,
                ?34, ?35, ?36, ?37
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
                live_counts,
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
                "local_brain" => stats.local_brain_turns += 1,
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

pub(super) fn validate_export_path_with_env(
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
