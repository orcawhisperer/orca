//! Personal memories CRUD/FTS5 search, episodic turn search, and deterministic temporal OS
//! entity graph (`entities`/`edges`) + `~/Work` project entity synchronization.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde_json::{json, Value};
use uuid::Uuid;

use super::schema::{
    build_safe_fts5_match, delete_memory_fts_row_tx, extract_fts_tokens, is_fts_stopword,
    query_has_short_or_symbolic_token, recency_boost_from_ts, scrub_and_compact_after_delete,
    should_index_turn_json, truncate_excerpt, FTS_MAP_TABLE_MEMORIES,
};
use super::{
    sanitize_ledger_text, EntityEdge, EntityNode, EpisodicTurnHit, GraphFact, Ledger, LedgerError,
    MemoryItem, DEFAULT_MEMORY_CATEGORY, MAX_EPISODIC_EXCERPT_CHARS, MAX_MEMORY_CATEGORY_CHARS,
    MAX_MEMORY_CONTENT_CHARS, MAX_STORED_ENTITIES, MAX_STORED_MEMORIES, MAX_WORK_SCAN_PROJECTS,
};

/// Maximum raw directory entries inspected during a single `sync_work_project_entities` pass.
const MAX_WORK_SCAN_DIR_ENTRIES: usize = 2000;

/// Entity count watermark at which `sync_work_project_entities` proactively prunes orphaned
/// inactive entities (zero active edges, at least one closed historical edge).
const ENTITY_PRUNE_WATERMARK: usize = (MAX_STORED_ENTITIES * 9) / 10;

/// Maximum Unicode scalar characters for entity/edge fields.
const MAX_ENTITY_KIND_CHARS: usize = 48;
const MAX_ENTITY_NAME_CHARS: usize = 160;
const MAX_ENTITY_KEY_CHARS: usize = 200;
const MAX_ENTITY_METADATA_CHARS: usize = 1024;
const MAX_EDGE_REL_CHARS: usize = 64;
const MAX_EDGE_SOURCE_CHARS: usize = 64;

/// A shared adjective or noun in a longer general question is too little
/// evidence to inject a personal fact. Keep short lookups, personal questions
/// and multi-term matches. Pinned facts are handled by the caller.
pub fn memory_matches_prompt(query: &str, fact: &str) -> bool {
    let tokens = extract_fts_tokens(query);
    if tokens.len() <= 2
        || tokens
            .iter()
            .any(|t| matches!(t.as_str(), "my" | "mine" | "our" | "i" | "remember"))
    {
        return true;
    }
    let terms = extract_fts_tokens(fact);
    tokens
        .iter()
        .filter(|t| !is_fts_stopword(t) && terms.contains(t))
        .take(2)
        .count()
        == 2
}

#[test]
fn automatic_context_avoids_incidental_terms() {
    let fact = "The spare key is in a blue vase.";
    assert!(!memory_matches_prompt("Why does the sky look blue?", fact));
    assert!(!memory_matches_prompt(
        "Tell me a fact about blue whales",
        fact
    ));
    assert!(memory_matches_prompt("Where is the spare key?", fact));
    assert!(memory_matches_prompt("Do you remember the vase?", fact));
    assert!(memory_matches_prompt("vase", fact));
}

/// Never apply an edit, delete or one-time disclosure to an approximate text match.
fn selected_memory<'a>(
    items: &'a [MemoryItem],
    id: &str,
    if_updated: Option<&str>,
) -> Result<&'a MemoryItem, LedgerError> {
    let id = id.trim().to_ascii_lowercase();
    if !(8..=36).contains(&id.len()) || !id.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-') {
        return Err(LedgerError::InvalidInput(
            "Use the first 8 or more characters of a memory ID.".into(),
        ));
    }
    let mut matches = items.iter().filter(|m| m.id.starts_with(&id));
    let item = matches.next().ok_or_else(|| {
        LedgerError::InvalidInput("That memory is no longer available. Refresh the list.".into())
    })?;
    if matches.next().is_some() {
        return Err(LedgerError::InvalidInput(
            "Several memories share that prefix. Use the full memory ID.".into(),
        ));
    }
    if if_updated.is_some_and(|ts| ts != item.updated_ts_utc) {
        return Err(LedgerError::InvalidInput(
            "That memory changed. Refresh the list and review the new text.".into(),
        ));
    }
    Ok(item)
}

fn checked_content(content: &str) -> Result<String, LedgerError> {
    let clean = sanitize_ledger_text(content, MAX_MEMORY_CONTENT_CHARS + 1);
    if clean.is_empty() || clean.chars().count() > MAX_MEMORY_CONTENT_CHARS {
        return Err(LedgerError::InvalidInput(format!(
            "A memory needs 1 to {MAX_MEMORY_CONTENT_CHARS} characters."
        )));
    }
    Ok(clean)
}

fn reject_credential(text: &str) -> Result<(), LedgerError> {
    if crate::utterance::credential_assignment(text) {
        return Err(LedgerError::InvalidInput(
            "Keep passwords and access codes out of saved memories.".into(),
        ));
    }
    Ok(())
}

fn index_memory_tx(tx: &Connection, item: &MemoryItem) -> Result<(), LedgerError> {
    tx.execute(
        "INSERT INTO memories_fts (id, category, content) VALUES (?1, ?2, ?3)",
        params![item.id, item.category, item.content],
    )?;
    let rowid = tx.last_insert_rowid();
    tx.execute(
        "INSERT OR REPLACE INTO fts_rowid_map (table_name, item_id, fts_rowid) VALUES (?1, ?2, ?3)",
        params![FTS_MAP_TABLE_MEMORIES, item.id, rowid],
    )?;
    Ok(())
}

fn replace_memory_tx(
    tx: &Connection,
    before: &MemoryItem,
    after: &MemoryItem,
) -> Result<(), LedgerError> {
    tx.execute(
        "UPDATE memories SET updated_ts_utc = ?1, category = ?2, content = ?3, pinned = ?4 WHERE id = ?5",
        params![after.updated_ts_utc, after.category, after.content, i32::from(after.pinned), after.id],
    )?;
    if before.content != after.content || before.category != after.category {
        delete_memory_fts_row_tx(tx, &after.id)?;
        index_memory_tx(tx, after)?;
        tx.execute(
            "DELETE FROM memory_embeddings WHERE kind = 'memory' AND item_id = ?1",
            params![after.id],
        )?;
    }
    Ok(())
}

impl Ledger {
    /// Resolve a single current version. No substring fallback or fuzzy recall.
    pub fn selected_memory(
        &self,
        id: &str,
        if_updated: Option<&str>,
    ) -> Result<MemoryItem, LedgerError> {
        let conn = self.lock_reader()?;
        let items = fetch_all_memories_ordered(&conn)?;
        selected_memory(&items, id, if_updated).cloned()
    }

    /// Update one fact by ID without changing its creation time or creating a second memory.
    pub fn edit_memory(
        &self,
        id: &str,
        content: Option<&str>,
        pinned: Option<bool>,
        if_updated: Option<&str>,
    ) -> Result<MemoryItem, LedgerError> {
        if content.is_none() && pinned.is_none() {
            return Err(LedgerError::InvalidInput(
                "Supply new text or change the pin.".into(),
            ));
        }
        let clean = content.map(checked_content).transpose()?;
        if let Some(text) = &clean {
            reject_credential(text)?;
        }
        let mut conn = self.lock_writer()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let items = fetch_all_memories_ordered(&tx)?;
        let old = selected_memory(&items, id, if_updated)?;
        let mut item = old.clone();
        if let Some(text) = clean {
            let key = normalize_memory_content(&text);
            if items
                .iter()
                .any(|m| m.id != old.id && normalize_memory_content(&m.content) == key)
            {
                return Err(LedgerError::InvalidInput(
                    "Another memory already contains this text.".into(),
                ));
            }
            item.content = text;
        }
        if let Some(value) = pinned {
            item.pinned = value;
        }
        if item == *old {
            return Ok(item);
        }
        item.updated_ts_utc = Utc::now().to_rfc3339();
        replace_memory_tx(&tx, old, &item)?;
        tx.commit()?;
        if old.content != item.content {
            scrub_and_compact_after_delete(&conn, self.path.is_some());
        }
        Ok(item)
    }

    /// Compare and delete one version shown in the memory editor.
    pub fn forget_selected_memory(&self, id: &str, if_updated: &str) -> Result<(), LedgerError> {
        let mut conn = self.lock_writer()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let items = fetch_all_memories_ordered(&tx)?;
        let selected = selected_memory(&items, id, Some(if_updated))?;
        delete_memory_by_id_tx(&tx, &selected.id)?;
        tx.commit()?;
        scrub_and_compact_after_delete(&conn, self.path.is_some());
        Ok(())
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
        self.save_memory_at(
            &Utc::now().to_rfc3339(),
            category,
            &checked_content(content)?,
            pinned,
        )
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
        reject_credential(&clean_content)?;
        reject_credential(&raw_cat)?;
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
            let item = MemoryItem {
                id: existing.id.clone(),
                ts_utc: existing.ts_utc.clone(),
                updated_ts_utc: now_ts,
                category: next_category,
                content: clean_content,
                pinned: next_pinned,
            };
            replace_memory_tx(&tx, existing, &item)?;
            tx.commit()?;
            return Ok(item);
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
        index_memory_tx(&tx, &item)?;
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
                  AND t.route IN ('brain', 'local_brain', 'gemini_flash')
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
        self.delete_matching_memory(id_or_query, false)
    }

    /// Conversation input may be a partial transcript. Never accept a
    /// substring, an ID prefix or a fuzzy search result as deletion authority.
    pub fn forget_exact_fact(&self, content: &str) -> Result<Option<MemoryItem>, LedgerError> {
        self.delete_matching_memory(content, true)
    }

    fn delete_matching_memory(
        &self,
        id_or_query: &str,
        exact_fact: bool,
    ) -> Result<Option<MemoryItem>, LedgerError> {
        if id_or_query.chars().count() > MAX_MEMORY_CONTENT_CHARS {
            return Err(LedgerError::InvalidInput("Memory query too long.".into()));
        }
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

        let found: MemoryItem = if exact_fact {
            // Bind selection and removal to the same write transaction.
            // Ignore sentence-ending punctuation supplied by transcription.
            let key =
                |s: &str| normalize_memory_content(s.trim_end_matches(['.', '!', '?', '…', ' ']));
            let requested = key(&query);
            let mut matches = all.iter().filter(|m| key(&m.content) == requested);
            let Some(one) = matches.next() else {
                return Ok(None);
            };
            if requested.is_empty() || matches.next().is_some() {
                return Ok(None);
            }
            one.clone()
        } else if let Some(found) = all.iter().find(|m| m.id == query).cloned() {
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
}

#[test]
fn conversational_forget_requires_one_whole_fact() {
    let ledger = Ledger::open_in_memory().unwrap();
    let fact = ledger
        .save_memory("fact", "I like oat milk.", false)
        .unwrap();
    for input in ["oat", "I like oat", &fact.id[..8], fact.id.as_str()] {
        assert!(
            ledger.forget_exact_fact(input).unwrap().is_none(),
            "{input}"
        );
    }
    assert!(ledger.forget_memory(&"x".repeat(401)).is_err());
    assert_eq!(
        ledger
            .forget_exact_fact("I LIKE  OAT MILK!")
            .unwrap()
            .unwrap()
            .id,
        fact.id
    );
    assert!(ledger.list_memories(5).unwrap().is_empty());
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

pub(super) fn row_to_memory_item(row: &rusqlite::Row<'_>) -> rusqlite::Result<MemoryItem> {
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

fn normalize_memory_content(content: &str) -> String {
    content
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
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

pub(super) fn format_graph_display_path_with_home(path: &Path, home: Option<&Path>) -> String {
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
