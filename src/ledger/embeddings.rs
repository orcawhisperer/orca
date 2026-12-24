//! Compact `f16` vector embedding synchronization and hybrid BM25 + dense Reciprocal Rank Fusion
//! (RRF) recall over personal memories and substantive episodic turns.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use tracing::warn;

use crate::embed::{
    content_hash_hex, dot_f32_f16_le, encode_f16_le, rrf_fuse, EmbedError, EmbeddingBackend,
    RRF_DEFAULT_K,
};

use super::memory::row_to_memory_item;
use super::schema::{should_index_turn_json, truncate_excerpt};
use super::{
    sanitize_ledger_text, EpisodicTurnHit, Ledger, LedgerError, MemoryEmbedSyncReport, MemoryItem,
    HYBRID_SEMANTIC_MEDIAN_LIFT_HIGH_CONFIDENCE, HYBRID_SEMANTIC_MEDIAN_LIFT_MIN_CORPUS,
    HYBRID_SEMANTIC_MIN_MEDIAN_LIFT, HYBRID_SEMANTIC_MIN_SCORE, MAX_EPISODIC_EXCERPT_CHARS,
    MAX_MEMORY_CATEGORY_CHARS, MAX_MEMORY_CONTENT_CHARS, MEMORY_EMBED_KIND_MEMORY,
    MEMORY_EMBED_KIND_TURN,
};

/// Stricter minimum cosine similarity for semantic-only candidates when lexical hits exist.
const HYBRID_SEMANTIC_ONLY_WITH_LEXICAL_MIN_SCORE: f32 = 0.66;
/// Maximum drop from the top semantic hit for semantic-only candidates when lexical hits exist.
const HYBRID_SEMANTIC_WITH_LEXICAL_TOP_MARGIN: f32 = 0.08;
/// Maximum drop from the top semantic hit when lexical search returned zero hits.
const HYBRID_SEMANTIC_ONLY_TOP_MARGIN: f32 = 0.10;
/// Maximum Unicode scalar characters taken from each episodic turn field when embedding.
const MAX_TURN_EMBED_FIELD_CHARS: usize = 800;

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

struct EligibleEmbedItems {
    items: Vec<(&'static str, String, String)>,
    allowed_keys: HashSet<(&'static str, String)>,
}

struct PruneAndHashes {
    pruned: usize,
    existing_hashes: HashMap<(&'static str, String), String>,
}

struct PreparedEmbedSync {
    pruned: usize,
    skipped_unchanged: usize,
    candidates: Vec<EmbedCandidate>,
    initial_total_vectors: usize,
}

struct PersistEmbedOutcome {
    pruned_extra: usize,
    memories_embedded: usize,
    turns_embedded: usize,
    total_vectors: usize,
}

impl Ledger {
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
        let model_ver = embedder.model_version().to_string();
        let available = embedder.is_available();

        // Steps 1 & 2 (brief DB lock — ZERO ONNX calls while locked).
        let prepared = {
            let mut conn = self.lock_writer()?;
            prepare_embedding_sync(
                &mut conn,
                &model_ver,
                available,
                max_embedded_items,
                batch_limit,
            )?
        };
        // DB lock is now dropped!

        if !available || prepared.candidates.is_empty() || !embedder.is_available() {
            return Ok(MemoryEmbedSyncReport {
                memories_embedded: 0,
                turns_embedded: 0,
                skipped_unchanged: prepared.skipped_unchanged,
                pruned: prepared.pruned,
                total_vectors: prepared.initial_total_vectors,
            });
        }

        // Step 3 (NO DB lock held): run local ONNX/backend embedding inference + f16 encoding.
        let computed = compute_embedding_batch(embedder.as_ref(), prepared.candidates);
        if computed.is_empty() {
            return Ok(MemoryEmbedSyncReport {
                memories_embedded: 0,
                turns_embedded: 0,
                skipped_unchanged: prepared.skipped_unchanged,
                pruned: prepared.pruned,
                total_vectors: prepared.initial_total_vectors,
            });
        }

        // Step 4 (brief DB lock): upsert vectors in a single transaction, re-verifying parent rows.
        // Re-read `model_version()` after inference in case lazy model loading discovered non-default dims.
        let final_model_ver = embedder.model_version().to_string();
        let persisted = {
            let mut conn = self.lock_writer()?;
            persist_computed_embeddings(&mut conn, &model_ver, &final_model_ver, &computed)?
        };

        Ok(MemoryEmbedSyncReport {
            memories_embedded: persisted.memories_embedded,
            turns_embedded: persisted.turns_embedded,
            skipped_unchanged: prepared.skipped_unchanged,
            pruned: prepared.pruned + persisted.pruned_extra,
            total_vectors: persisted.total_vectors,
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
        self.search_memories_impl(query, limit, embedder, false)
    }

    /// Only for a person explicitly searching their saved facts. A possible
    /// paraphrase may be listed to the user but is never injected into a model,
    /// used to identify a fact to delete or used to authorize an action.
    pub fn search_requested_memories(
        &self,
        query: &str,
        limit: usize,
        embedder: Option<&Arc<dyn EmbeddingBackend>>,
    ) -> Result<Vec<MemoryItem>, LedgerError> {
        let natural_query = query.split_whitespace().take(3).count() >= 3;
        self.search_memories_impl(query, limit, embedder, natural_query)
    }

    fn search_memories_impl(
        &self,
        query: &str,
        limit: usize,
        embedder: Option<&Arc<dyn EmbeddingBackend>>,
        suggest: bool,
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
            if suggest {
                SUGGEST_MIN_SCORE
            } else {
                HYBRID_SEMANTIC_MIN_SCORE
            },
            candidate_limit,
        )?;
        let semantic_ids = memory_candidates(scan, &lexical_ids, suggest);

        if semantic_ids.is_empty() {
            return Ok(lexical_hits.into_iter().take(limit).collect());
        }

        let fused = rrf_fuse(
            // Break single-signal ties in favor of meaning for a whole
            // sentence. A shared noun or verb need not be its subject.
            &[
                (&lexical_ids, 1.0),
                (&semantic_ids, if suggest { 1.01 } else { 1.0 }),
            ],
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
              AND t.route IN ('brain', 'local_brain', 'gemini_flash')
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
}

/// Step 1a: prunes orphan memory/turn embeddings, invalid kinds, and tainted/excluded turns.
fn prune_orphan_and_tainted_turn_embeddings(conn: &mut Connection) -> Result<usize, LedgerError> {
    let mut pruned = conn.execute(
        r#"
        DELETE FROM memory_embeddings
        WHERE (kind != 'memory' AND kind != 'turn')
           OR (kind = 'memory' AND item_id NOT IN (SELECT id FROM memories))
           OR (kind = 'turn' AND item_id NOT IN (
                SELECT f.id
                FROM turns_fts f
                JOIN turns t ON t.id = f.id
                WHERE t.route IN ('brain', 'local_brain', 'gemini_flash')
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
            let mut del =
                tx.prepare("DELETE FROM memory_embeddings WHERE kind = 'turn' AND item_id = ?1")?;
            for id in &tainted_embedded_turns {
                pruned += del.execute(params![id])?;
            }
        }
        tx.commit()?;
    }

    Ok(pruned)
}

/// Step 2a: collects prioritized eligible items (pinned memories -> recent memories -> recent turns)
/// bounded strictly by `max_embedded_items`.
fn collect_eligible_embed_items(
    conn: &Connection,
    max_embedded_items: usize,
) -> Result<EligibleEmbedItems, LedgerError> {
    let mut eligible: Vec<(&'static str, String, String)> = Vec::new();
    let mut allowed_keys: HashSet<(&'static str, String)> = HashSet::new();

    if max_embedded_items == 0 {
        return Ok(EligibleEmbedItems {
            items: eligible,
            allowed_keys,
        });
    }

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
            WHERE t.route IN ('brain', 'local_brain', 'gemini_flash')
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

    Ok(EligibleEmbedItems {
        items: eligible,
        allowed_keys,
    })
}

/// Step 1c: prunes embeddings outside `allowed_keys` and returns existing content hashes for kept rows.
fn prune_over_cap_and_load_hashes(
    conn: &mut Connection,
    model_ver: &str,
    allowed_keys: &HashSet<(&'static str, String)>,
) -> Result<PruneAndHashes, LedgerError> {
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

    let mut pruned = 0usize;
    if !over_cap.is_empty() {
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        {
            let mut del =
                tx.prepare("DELETE FROM memory_embeddings WHERE kind = ?1 AND item_id = ?2")?;
            for (kind_raw, item_id) in &over_cap {
                pruned += del.execute(params![kind_raw, item_id])?;
            }
        }
        tx.commit()?;
    }

    Ok(PruneAndHashes {
        pruned,
        existing_hashes,
    })
}

/// Steps 1 & 2 combined inside a brief SQLite writer lock (ZERO inference calls while locked).
fn prepare_embedding_sync(
    conn: &mut Connection,
    model_ver: &str,
    available: bool,
    max_embedded_items: usize,
    batch_limit: usize,
) -> Result<PreparedEmbedSync, LedgerError> {
    let mut pruned = prune_orphan_and_tainted_turn_embeddings(conn)?;

    if !available {
        let total_vectors: i64 =
            conn.query_row("SELECT COUNT(*) FROM memory_embeddings", [], |r| r.get(0))?;
        return Ok(PreparedEmbedSync {
            pruned,
            skipped_unchanged: 0,
            candidates: Vec::new(),
            initial_total_vectors: total_vectors.max(0) as usize,
        });
    }

    // Step 1b: prune stale model versions.
    pruned += conn.execute(
        "DELETE FROM memory_embeddings WHERE model_ver != ?1",
        params![model_ver],
    )?;

    let eligible_res = collect_eligible_embed_items(conn, max_embedded_items)?;
    let prune_res = prune_over_cap_and_load_hashes(conn, model_ver, &eligible_res.allowed_keys)?;
    pruned += prune_res.pruned;

    // Step 2b: diff content hashes and select up to `batch_limit` (`0` = unlimited) candidates.
    let mut skipped_unchanged = 0usize;
    let mut candidates: Vec<EmbedCandidate> = Vec::new();
    for (kind, item_id, embed_text) in eligible_res.items {
        let content_hash = content_hash_hex(&embed_text);
        if prune_res
            .existing_hashes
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
    Ok(PreparedEmbedSync {
        pruned,
        skipped_unchanged,
        candidates,
        initial_total_vectors: count_i64.max(0) as usize,
    })
}

/// Step 3 (strictly outside any DB lock): computes `f16` vectors for selected candidates.
fn compute_embedding_batch(
    embedder: &dyn EmbeddingBackend,
    candidates: Vec<EmbedCandidate>,
) -> Vec<ComputedEmbedding> {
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
    computed
}

/// Step 4 (brief DB lock): upserts newly computed vectors in a single transaction, re-verifying
/// parent existence so concurrent deletes never leave orphan rows.
fn persist_computed_embeddings(
    conn: &mut Connection,
    prev_model_ver: &str,
    final_model_ver: &str,
    computed: &[ComputedEmbedding],
) -> Result<PersistEmbedOutcome, LedgerError> {
    let mut pruned_extra = 0usize;
    let mut memories_embedded = 0usize;
    let mut turns_embedded = 0usize;
    let updated_ts_utc = Utc::now().to_rfc3339();

    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    if final_model_ver != prev_model_ver {
        pruned_extra += tx.execute(
            "DELETE FROM memory_embeddings WHERE model_ver != ?1",
            params![final_model_ver],
        )?;
    }
    {
        let mut check_mem = tx.prepare("SELECT category,content FROM memories WHERE id = ?1")?;
        let mut check_turn = tx.prepare(
            r#"
            SELECT EXISTS(
                SELECT 1
                FROM turns_fts f
                JOIN turns t ON t.id = f.id
                WHERE f.id = ?1
                  AND t.route IN ('brain', 'local_brain', 'gemini_flash')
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

        for item in computed {
            if item.kind == MEMORY_EMBED_KIND_MEMORY {
                // The worker spends most of its time outside the lock. A correction
                // may have replaced this fact even when its ID is still valid.
                let current = check_mem
                    .query_row(params![item.item_id], |row| {
                        let category: String = row.get(0)?;
                        let content: String = row.get(1)?;
                        Ok(content_hash_hex(&format_memory_embed_text(
                            &category, &content,
                        )))
                    })
                    .optional()?;
                if current.as_deref() != Some(item.content_hash.as_str()) {
                    continue;
                }
            } else if !check_turn.query_row(params![item.item_id], |r| r.get::<_, bool>(0))? {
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
    Ok(PersistEmbedOutcome {
        pruned_extra,
        memories_embedded,
        turns_embedded,
        total_vectors: count_i64.max(0) as usize,
    })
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

// For manual search we can show a single possible match below the normal
// threshold if it stands out from a sufficiently large corpus. These cutoffs
// are similarity scores, not calibrated probabilities.
const SUGGEST_MIN_SCORE: f32 = 0.56;
const SUGGEST_MIN_LIFT: f32 = 0.13;

fn memory_candidates(
    scan: SemanticScanResult,
    lexical_ids: &[String],
    suggest: bool,
) -> Vec<String> {
    let suggestion = if suggest {
        scan.scored
            .first()
            .zip(scan.corpus_median)
            .and_then(|((id, score), median)| {
                (*score >= SUGGEST_MIN_SCORE && *score - median >= SUGGEST_MIN_LIFT)
                    .then(|| id.clone())
            })
    } else {
        None
    };
    let mut candidates = filter_semantic_candidates(scan.scored, lexical_ids, scan.corpus_median);
    if let Some(id) = suggestion {
        if !candidates.contains(&id) {
            candidates.insert(0, id);
        }
    }
    candidates
}

#[test]
fn only_explicit_recall_can_offer_one_weaker_match_above_the_background() {
    let values = |corpus_median| SemanticScanResult {
        scored: vec![("a".into(), 0.59), ("b".into(), 0.58)],
        corpus_median,
    };
    assert_eq!(memory_candidates(values(Some(0.42)), &[], true), vec!["a"]);
    assert!(memory_candidates(values(Some(0.42)), &[], false).is_empty());
    assert!(memory_candidates(values(Some(0.55)), &[], true).is_empty());
    assert!(memory_candidates(values(None), &[], true).is_empty());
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
pub(super) fn filter_semantic_candidates(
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

#[test]
fn late_embedding_cannot_restore_an_edited_or_removed_fact() {
    let ledger = Ledger::open_in_memory().unwrap();
    let mem = ledger
        .save_memory("home", "The scarf is in the attic.", false)
        .unwrap();
    let computed = [ComputedEmbedding {
        kind: MEMORY_EMBED_KIND_MEMORY,
        item_id: mem.id.clone(),
        dims: 1,
        vec_f16: vec![0, 0],
        content_hash: content_hash_hex(&format_memory_embed_text(&mem.category, &mem.content)),
    }];
    let commit = || {
        persist_computed_embeddings(&mut ledger.lock_writer().unwrap(), "v", "v", &computed)
            .unwrap()
            .memories_embedded
    };
    assert_eq!(commit(), 1);
    let edited = ledger
        .edit_memory(&mem.id, Some("The scarf is in the trunk."), None, None)
        .unwrap();
    assert_eq!(ledger.embedded_memory_count().unwrap(), 0);
    assert_eq!(commit(), 0);
    ledger
        .forget_selected_memory(&edited.id, &edited.updated_ts_utc)
        .unwrap();
    assert_eq!(commit(), 0);
    assert_eq!(ledger.embedded_memory_count().unwrap(), 0);
}
