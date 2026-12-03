//! Fast ranked FTS5 BM25 + dense `f16` semantic Reciprocal Rank Fusion (RRF) search,
//! query synonym/intent planning, embedding synchronization, and read-time ghost pruning.

use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use rusqlite::{params, Connection, OptionalExtension};

use crate::embed::{
    content_hash_hex, dot_f32_f16_le, encode_f16_le, rrf_fuse, EmbeddingBackend, RRF_DEFAULT_K,
};
use crate::fs_safe::expand_tilde_path;

use super::index::set_db_permissions_0600;
use super::{
    format_display_path, now_unix_secs, sanitize_text_output, tokenize_stem, truncate_chars,
    FileEmbedSyncReport, FileError, FileHit, FileIndex, FileKind, FileSearchQuery,
    MIN_SEMANTIC_COSINE, MIN_SEMANTIC_ONLY_WHEN_LEXICAL_PRESENT,
    SEMANTIC_MEDIAN_LIFT_HIGH_CONFIDENCE, SEMANTIC_MEDIAN_LIFT_MIN_CORPUS,
    SEMANTIC_MIN_MEDIAN_LIFT,
};

/// Maximum cosine drop below the top semantic hit allowed for semantic-only additions when lexical
/// matches already exist.
const SEMANTIC_WITH_LEXICAL_TOP_DELTA: f32 = 0.08;

/// Maximum cosine drop below the top semantic hit allowed for pure-semantic queries (no lexical hits).
const SEMANTIC_ONLY_TOP_DELTA: f32 = 0.10;

/// Maximum Unicode scalar characters in the compact text representation passed to the embedder.
pub(super) const MAX_FILE_EMBED_TEXT_CHARS: usize = 1000;

#[derive(Debug, Clone)]
struct QueryPlan {
    raw_tokens: Vec<String>,
    search_tokens: Vec<String>,
    snippet_words: Vec<String>,
    boost_kind: Option<FileKind>,
}

fn plan_search_query(raw: &str) -> QueryPlan {
    let raw_tokens: Vec<String> = tokenize_stem(raw)
        .split_whitespace()
        .map(str::to_string)
        .collect();

    let raw_words_all: Vec<String> = raw
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase)
        .collect();

    let mut boost_kind: Option<FileKind> = None;
    let mut non_intent: Vec<String> = Vec::new();
    let mut non_intent_words: Vec<String> = Vec::new();

    let classify_intent = |tok: &str, boost: &mut Option<FileKind>| -> bool {
        match tok {
            "movie" | "movies" | "film" | "films" | "video" | "videos" => {
                boost.get_or_insert(FileKind::Video);
                true
            }
            "photo" | "photos" | "pic" | "pics" | "picture" | "pictures" | "image" | "images" => {
                boost.get_or_insert(FileKind::Image);
                true
            }
            "screenshot" | "screenshots" => {
                boost.get_or_insert(FileKind::Image);
                false
            }
            "song" | "songs" | "music" | "audio" => {
                boost.get_or_insert(FileKind::Audio);
                true
            }
            "pdf" | "doc" | "docs" | "document" | "documents" => {
                boost.get_or_insert(FileKind::Document);
                true
            }
            "cv" | "resume" => {
                boost.get_or_insert(FileKind::Document);
                false
            }
            _ => false,
        }
    };

    for tok in &raw_tokens {
        if !classify_intent(tok.as_str(), &mut boost_kind) {
            non_intent.push(tok.clone());
        }
    }
    for word in &raw_words_all {
        let mut dummy = None;
        if !classify_intent(word.as_str(), &mut dummy) {
            non_intent_words.push(word.clone());
        }
    }

    let search_tokens = if non_intent.is_empty() {
        raw_tokens.clone()
    } else {
        non_intent
    };
    let snippet_words = if non_intent_words.is_empty() {
        raw_words_all
    } else {
        non_intent_words
    };

    QueryPlan {
        raw_tokens,
        search_tokens,
        snippet_words,
        boost_kind,
    }
}

/// Builds a strictly safe SQLite FTS5 `MATCH` expression from pre-tokenized alphanumeric words.
/// Every token is wrapped in double quotes with prefix `*` so punctuation and FTS5 keywords
/// (`AND`, `OR`, `NOT`, `NEAR`, `:`, `^`, `(`, `)`) can never cause syntax errors.
fn build_safe_fts_query(tokens: &[String], join_or: bool) -> Option<String> {
    let mut clauses = Vec::new();
    for tok in tokens {
        let clean: String = tok.chars().filter(|c| c.is_alphanumeric()).collect();
        if clean.is_empty() {
            continue;
        }
        let clause = match clean.as_str() {
            "cv" | "resume" => r#"("cv"* OR "resume"*)"#.to_string(),
            _ => format!("\"{clean}\"*"),
        };
        clauses.push(clause);
    }
    if clauses.is_empty() {
        return None;
    }
    let sep = if join_or { " OR " } else { " AND " };
    Some(clauses.join(sep))
}

/// Builds a safe FTS5 `MATCH` expression for document snippets that matches both whole
/// alphanumeric words (e.g. camelCase identifiers like `OpenTelemetry`) and their split parts.
fn build_safe_snippet_fts_query(words: &[String], join_or: bool) -> Option<String> {
    let mut clauses = Vec::new();
    for word in words {
        let clean: String = word.chars().filter(|c| c.is_alphanumeric()).collect();
        if clean.is_empty() {
            continue;
        }
        let clause = match clean.as_str() {
            "cv" | "resume" => r#"("cv"* OR "resume"*)"#.to_string(),
            _ => {
                let parts: Vec<String> = tokenize_stem(&clean)
                    .split_whitespace()
                    .map(|p| format!("\"{p}\"*"))
                    .collect();
                if parts.len() > 1 {
                    format!("(\"{clean}\"* OR ({}))", parts.join(" AND "))
                } else {
                    format!("\"{clean}\"*")
                }
            }
        };
        clauses.push(clause);
    }
    if clauses.is_empty() {
        return None;
    }
    let sep = if join_or { " OR " } else { " AND " };
    Some(clauses.join(sep))
}

#[derive(Debug, Clone)]
struct CandidateRow {
    path: String,
    name: String,
    stem_tokens: String,
    ext: String,
    kind: FileKind,
    mtime_ns: i64,
    is_dir: bool,
    snippet: Option<String>,
    fts_rank: f64,
    from_snippet: bool,
}

/// Precomputed boundary-safe folder filter used both inside SQL `WHERE` (before `LIMIT`)
/// and as a strict segment-boundary post-check in Rust.
struct FolderFilter {
    expanded_lower: String,
    expanded_prefix_like: String,
    stripped_segments: Vec<String>,
    seg_end_like: Option<String>,
    seg_mid_like: Option<String>,
}

fn escape_sql_like(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' | '%' | '_' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

impl FolderFilter {
    fn from_raw(raw: Option<&str>) -> Option<Self> {
        let trimmed = raw?.trim();
        if trimmed.is_empty() {
            return None;
        }
        let expanded_lower = expand_tilde_path(trimmed)
            .to_string_lossy()
            .trim_end_matches('/')
            .to_ascii_lowercase();
        let expanded_prefix_like = format!("{}/%", escape_sql_like(&expanded_lower));

        let raw_lower = trimmed.to_ascii_lowercase();
        let stripped = raw_lower.trim_start_matches("~/").trim_matches('/');
        let stripped_segments: Vec<String> = stripped
            .split('/')
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();

        let (seg_end_like, seg_mid_like) = if !stripped_segments.is_empty() {
            let joined = escape_sql_like(&stripped_segments.join("/"));
            (Some(format!("%/{joined}")), Some(format!("%/{joined}/%")))
        } else {
            (None, None)
        };

        Some(Self {
            expanded_lower,
            expanded_prefix_like,
            stripped_segments,
            seg_end_like,
            seg_mid_like,
        })
    }

    fn matches(&self, path: &str, dir: &str) -> bool {
        let dir_l = dir.trim_end_matches('/').to_ascii_lowercase();
        let path_l = path.trim_end_matches('/').to_ascii_lowercase();
        if dir_l == self.expanded_lower
            || dir_l.starts_with(&format!("{}/", self.expanded_lower))
            || path_l == self.expanded_lower
            || path_l.starts_with(&format!("{}/", self.expanded_lower))
        {
            return true;
        }
        if !self.stripped_segments.is_empty() {
            let dir_segs: Vec<&str> = dir_l.split('/').filter(|s| !s.is_empty()).collect();
            let want_len = self.stripped_segments.len();
            if dir_segs.len() >= want_len
                && dir_segs.windows(want_len).any(|w| {
                    w.iter()
                        .zip(self.stripped_segments.iter())
                        .all(|(a, b)| *a == b.as_str())
                })
            {
                return true;
            }
        }
        false
    }
}

fn is_wildcard_browse_query(raw: &str, has_scope_filter: bool) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "*" {
        return true;
    }
    if has_scope_filter {
        let lower = trimmed.to_ascii_lowercase();
        return matches!(lower.as_str(), "all" | "recent");
    }
    false
}

impl FileIndex {
    /// Searches indexed artifacts using safe FTS5 BM25 + synonym/kind/exact/recency scoring,
    /// verifying returned top hits on disk (`stat()`) and purging missing ghost entries immediately.
    ///
    /// Wildcard/browse queries (`""`, `"*"`, or `"all"`/`"recent"` when scoped by `folder` or
    /// `kind`) bypass FTS5 cleanly and return matching items ordered strictly newest-first
    /// (`mtime_ns DESC`).
    pub fn search(&self, query: &FileSearchQuery) -> Result<Vec<FileHit>, FileError> {
        let limit = if query.limit == 0 {
            10
        } else {
            query.limit.min(50)
        };
        let fetch_limit = (limit * 4).max(24) as i64;
        let plan = plan_search_query(&query.query);
        let folder_filter = FolderFilter::from_raw(query.folder.as_deref());
        let has_scope_filter = folder_filter.is_some() || query.kind.is_some();
        let browse_mode = is_wildcard_browse_query(&query.query, has_scope_filter)
            || plan.search_tokens.is_empty();

        let mut candidates: HashMap<String, CandidateRow> = HashMap::new();

        {
            let conn = self.reader.lock().map_err(|_| FileError::LockPoisoned)?;

            if browse_mode {
                // Wildcard/browse query: return most recently modified files matching optional kind/folder.
                let mut stmt = conn.prepare(
                    "SELECT f.path, f.dir, f.name, f.stem_tokens, f.ext, f.kind,
                            f.mtime_ns, f.is_dir, s.snippet
                     FROM files f
                     LEFT JOIN file_snippets s
                       ON s.path = f.path AND s.mtime_ns = f.mtime_ns AND s.size_bytes = f.size_bytes
                     WHERE (?1 IS NULL OR f.kind = ?1)
                       AND (?2 IS NULL
                            OR lower(f.dir) = ?2
                            OR lower(f.dir) LIKE ?3 ESCAPE '\\'
                            OR (?4 IS NOT NULL AND lower(f.dir) LIKE ?4 ESCAPE '\\')
                            OR (?5 IS NOT NULL AND lower(f.dir) LIKE ?5 ESCAPE '\\'))
                     ORDER BY f.mtime_ns DESC
                     LIMIT ?6",
                )?;
                let kind_str = query.kind.map(FileKind::as_str);
                let f_exact = folder_filter.as_ref().map(|f| f.expanded_lower.as_str());
                let f_prefix = folder_filter
                    .as_ref()
                    .map(|f| f.expanded_prefix_like.as_str());
                let f_end = folder_filter
                    .as_ref()
                    .and_then(|f| f.seg_end_like.as_deref());
                let f_mid = folder_filter
                    .as_ref()
                    .and_then(|f| f.seg_mid_like.as_deref());
                let rows = stmt.query_map(
                    params![kind_str, f_exact, f_prefix, f_end, f_mid, fetch_limit],
                    |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, String>(2)?,
                            r.get::<_, String>(3)?,
                            r.get::<_, String>(4)?,
                            r.get::<_, String>(5)?,
                            r.get::<_, i64>(6)?,
                            r.get::<_, i64>(7)? != 0,
                            r.get::<_, Option<String>>(8)?,
                        ))
                    },
                )?;
                for r in rows {
                    let (path, dir, name, stem_tokens, ext, kind_s, mtime_ns, is_dir, snippet) = r?;
                    let Some(kind) = FileKind::parse_str(&kind_s) else {
                        continue;
                    };
                    if let Some(ff) = folder_filter.as_ref() {
                        if !ff.matches(&path, &dir) {
                            continue;
                        }
                    }
                    candidates.insert(
                        path.clone(),
                        CandidateRow {
                            path,
                            name,
                            stem_tokens,
                            ext,
                            kind,
                            mtime_ns,
                            is_dir,
                            snippet,
                            fts_rank: 0.0,
                            from_snippet: false,
                        },
                    );
                }
            } else {
                // 1. Primary filename/dir FTS5 search (AND first, OR fallback only if empty).
                let and_q = build_safe_fts_query(&plan.search_tokens, false);
                if let Some(fts_q) = and_q.as_deref() {
                    query_files_fts(
                        &conn,
                        fts_q,
                        query.kind,
                        folder_filter.as_ref(),
                        fetch_limit,
                        &mut candidates,
                    )?;
                }
                if candidates.is_empty() && plan.search_tokens.len() > 1 {
                    if let Some(or_q) = build_safe_fts_query(&plan.search_tokens, true) {
                        query_files_fts(
                            &conn,
                            &or_q,
                            query.kind,
                            folder_filter.as_ref(),
                            fetch_limit,
                            &mut candidates,
                        )?;
                    }
                }

                // 2. Document snippet FTS5 search when requested OR when filename hits < limit.
                if query.search_content || candidates.len() < limit {
                    let before_snippets = candidates.len();
                    if let Some(fts_q) = build_safe_snippet_fts_query(&plan.snippet_words, false) {
                        query_snippets_fts(
                            &conn,
                            &fts_q,
                            query.kind,
                            folder_filter.as_ref(),
                            fetch_limit,
                            &mut candidates,
                        )?;
                    }
                    if candidates.len() == before_snippets && plan.snippet_words.len() > 1 {
                        if let Some(or_q) = build_safe_snippet_fts_query(&plan.snippet_words, true)
                        {
                            query_snippets_fts(
                                &conn,
                                &or_q,
                                query.kind,
                                folder_filter.as_ref(),
                                fetch_limit,
                                &mut candidates,
                            )?;
                        }
                    }
                }
            }
        }

        let now_secs = now_unix_secs();
        let mut scored: Vec<(f64, CandidateRow)> = candidates
            .into_values()
            .map(|c| {
                let s = if browse_mode {
                    let age_secs =
                        (now_secs as f64 - (c.mtime_ns as f64 / 1_000_000_000.0)).max(0.0);
                    let age_days = age_secs / 86_400.0;
                    3.0 / (1.0 + age_days / 14.0)
                } else {
                    score_candidate(&c, &plan, query.kind, now_secs)
                };
                (s, c)
            })
            .collect();

        if browse_mode {
            scored.sort_by(|a, b| {
                b.1.mtime_ns
                    .cmp(&a.1.mtime_ns)
                    .then_with(|| a.1.path.cmp(&b.1.path))
            });
        } else {
            scored.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| b.1.mtime_ns.cmp(&a.1.mtime_ns))
                    .then_with(|| a.1.path.cmp(&b.1.path))
            });
        }

        // Read-time `stat()` verification: drop ghost/missing files immediately and purge from DB!
        let mut hits: Vec<FileHit> = Vec::with_capacity(limit);
        let mut ghost_paths: Vec<PathBuf> = Vec::new();
        let snippet_tokens: &[String] = if browse_mode {
            &[]
        } else {
            &plan.search_tokens
        };

        for (score, cand) in scored {
            let pb = PathBuf::from(&cand.path);
            match fs::symlink_metadata(&pb) {
                Ok(meta) if !meta.file_type().is_symlink() => {
                    let parent_display = pb.parent().map(format_display_path).unwrap_or_default();
                    let display_path = format_display_path(&pb);
                    let previewable = !cand.is_dir && FileKind::is_previewable_ext(&cand.ext);
                    let mtime_unix = cand.mtime_ns / 1_000_000_000;
                    let snippet = cand.snippet.map(|s| summarize_snippet(&s, snippet_tokens));
                    hits.push(FileHit {
                        path: pb,
                        display_path,
                        name: cand.name,
                        parent_display,
                        ext: cand.ext,
                        kind: cand.kind,
                        size_bytes: meta.len(),
                        mtime_unix,
                        is_dir: cand.is_dir,
                        previewable,
                        snippet,
                        score,
                    });
                    if hits.len() >= limit {
                        break;
                    }
                }
                _ => {
                    ghost_paths.push(pb);
                }
            }
        }

        if !ghost_paths.is_empty() {
            for ghost in ghost_paths {
                let _ = self.delete_path(&ghost);
            }
        }

        Ok(hits)
    }

    /// Returns the number of persisted `f16` file vectors currently stored in `file_embeddings`.
    pub fn embedded_count(&self) -> usize {
        let Ok(conn) = self.reader.lock() else {
            return 0;
        };
        conn.query_row("SELECT COUNT(*) FROM file_embeddings", [], |r| {
            r.get::<_, i64>(0)
        })
        .map(|n| n.max(0) as usize)
        .unwrap_or(0)
    }

    /// Monotonically increasing generation counter bumped whenever `files` or `file_snippets`
    /// change (via scans, watcher upserts/renames/deletes, or snippet purges), NOT bumped by
    /// `sync_embeddings`. Callers can compare this against their last-synced generation in O(1)
    /// without acquiring SQLite locks to know when watcher mutations need re-embedding.
    pub fn embeddings_dirty_generation(&self) -> u64 {
        self.files_dirty_gen.load(Ordering::Acquire)
    }

    /// Counts how many of the top `max_embedded_files` eligible files/folders lack an embedding
    /// row for `model_ver` (fast SQLite read for deciding whether another backfill batch is needed).
    pub fn pending_embeddings_count(
        &self,
        model_ver: &str,
        max_embedded_files: usize,
    ) -> Result<usize, FileError> {
        if max_embedded_files == 0 {
            return Ok(0);
        }
        let max_limit_i64 = i64::try_from(max_embedded_files).unwrap_or(i64::MAX);
        let conn = self.reader.lock().map_err(|_| FileError::LockPoisoned)?;
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM (
                 SELECT f.path, e.model_ver
                 FROM files f
                 LEFT JOIN file_embeddings e ON e.path = f.path
                 WHERE f.kind IN ('document', 'video', 'audio', 'image', 'folder')
                 ORDER BY f.mtime_ns DESC, f.path ASC
                 LIMIT ?1
             ) sub
             WHERE sub.model_ver IS NULL OR sub.model_ver != ?2",
            params![max_limit_i64, model_ver],
            |r| r.get(0),
        )?;
        Ok(count.max(0) as usize)
    }

    /// Incrementally synchronizes `f16` semantic vectors in `file_embeddings` for eligible
    /// user-facing files and folder landmarks (`document`, `video`, `audio`, `image`, `folder`),
    /// capped at the `max_embedded_files` newest entries (`mtime_ns DESC`).
    ///
    /// Never holds any SQLite lock during embedding inference. Skips unchanged items whose
    /// `(model_ver, content_hash)` already match, prunes stale model versions or overflow rows,
    /// and tolerates concurrent file deletions cleanly without violating foreign-key constraints.
    pub fn sync_embeddings(
        &self,
        embedder: &Arc<dyn EmbeddingBackend>,
        max_embedded_files: usize,
        batch_limit: usize,
    ) -> Result<FileEmbedSyncReport, FileError> {
        let never_cancel = AtomicBool::new(false);
        self.sync_embeddings_cancellable(embedder, max_embedded_files, batch_limit, &never_cancel)
    }

    /// Cancellable variant of [`Self::sync_embeddings`] that stops cleanly between inference
    /// items when `cancel` is set, persisting already-computed vectors and reporting `remaining`.
    pub fn sync_embeddings_cancellable(
        &self,
        embedder: &Arc<dyn EmbeddingBackend>,
        max_embedded_files: usize,
        batch_limit: usize,
        cancel: &AtomicBool,
    ) -> Result<FileEmbedSyncReport, FileError> {
        if !embedder.is_available() || cancel.load(Ordering::Relaxed) {
            return Ok(FileEmbedSyncReport {
                embedded: 0,
                skipped_unchanged: 0,
                pruned: 0,
                total_vectors: self.embedded_count(),
                remaining: 0,
            });
        }

        let model_ver = embedder.model_version().to_string();
        let max_limit_i64 = i64::try_from(max_embedded_files).unwrap_or(i64::MAX);

        if max_embedded_files == 0 {
            let pruned = {
                let mut conn = self.writer.lock().map_err(|_| FileError::LockPoisoned)?;
                let tx = conn.transaction()?;
                let deleted = tx.execute("DELETE FROM file_embeddings", [])?;
                tx.commit()?;
                deleted
            };
            if pruned > 0 {
                self.db_generation.fetch_add(1, Ordering::Release);
                set_db_permissions_0600(&self.config.db_path);
            }
            return Ok(FileEmbedSyncReport {
                embedded: 0,
                skipped_unchanged: 0,
                pruned,
                total_vectors: 0,
                remaining: 0,
            });
        }

        // 1. Lock reader briefly to fetch top `max_embedded_files` eligible files + existing hashes.
        let eligible: Vec<EmbedCandidateRow> = {
            let conn = self.reader.lock().map_err(|_| FileError::LockPoisoned)?;
            let mut stmt = conn.prepare(
                "SELECT f.path, f.name, f.kind, f.ext, s.snippet, e.model_ver, e.content_hash
                 FROM files f
                 LEFT JOIN file_snippets s
                   ON s.path = f.path AND s.mtime_ns = f.mtime_ns AND s.size_bytes = f.size_bytes
                 LEFT JOIN file_embeddings e ON e.path = f.path
                 WHERE f.kind IN ('document', 'video', 'audio', 'image', 'folder')
                 ORDER BY f.mtime_ns DESC, f.path ASC
                 LIMIT ?1",
            )?;
            let iter = stmt.query_map(params![max_limit_i64], |r| {
                Ok(EmbedCandidateRow {
                    path: r.get(0)?,
                    name: r.get(1)?,
                    kind: r.get(2)?,
                    ext: r.get(3)?,
                    snippet: r.get(4)?,
                    existing_model_ver: r.get(5)?,
                    existing_hash: r.get(6)?,
                })
            })?;
            iter.collect::<Result<Vec<_>, _>>()?
        };

        // 2. Lock writer briefly to prune stale model versions, non-eligible kinds, and rows past cap.
        let mut pruned = {
            let mut conn = self.writer.lock().map_err(|_| FileError::LockPoisoned)?;
            let tx = conn.transaction()?;
            let deleted = tx.execute(
                "DELETE FROM file_embeddings
                 WHERE model_ver != ?1
                    OR path NOT IN (
                        SELECT path FROM files
                        WHERE kind IN ('document', 'video', 'audio', 'image', 'folder')
                        ORDER BY mtime_ns DESC, path ASC
                        LIMIT ?2
                    )",
                params![model_ver, max_limit_i64],
            )?;
            tx.commit()?;
            deleted
        };
        if pruned > 0 {
            self.db_generation.fetch_add(1, Ordering::Release);
            set_db_permissions_0600(&self.config.db_path);
        }

        // 3. Outside all DB locks: hash embed text, skip unchanged, collect up to `batch_limit`.
        let mut skipped_unchanged = 0usize;
        let mut remaining = 0usize;
        let mut to_embed: Vec<(String, String, String)> = Vec::new();
        for row in eligible {
            let model_matches = row.existing_model_ver.as_deref() == Some(model_ver.as_str());
            if !model_matches && batch_limit > 0 && to_embed.len() >= batch_limit {
                remaining += 1;
                continue;
            }
            let display_path = format_display_path(Path::new(&row.path));
            let embed_text = build_file_embed_text(
                &row.name,
                &display_path,
                &row.kind,
                &row.ext,
                row.snippet.as_deref().unwrap_or(""),
            );
            let hash = content_hash_hex(&embed_text);
            if model_matches && row.existing_hash.as_deref() == Some(hash.as_str()) {
                skipped_unchanged += 1;
                continue;
            }
            if batch_limit == 0 || to_embed.len() < batch_limit {
                to_embed.push((row.path, hash, embed_text));
            } else {
                remaining += 1;
            }
        }

        // 4. Outside all DB locks: run embedding inference and `f16` encoding.
        let mut computed: Vec<(String, usize, Vec<u8>, String)> =
            Vec::with_capacity(to_embed.len());
        let total_planned = to_embed.len();
        for (idx, (path, content_hash, embed_text)) in to_embed.into_iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                remaining += total_planned.saturating_sub(idx);
                break;
            }
            match embedder.embed_document(&embed_text) {
                Ok(vec) if !vec.is_empty() => {
                    let dims = vec.len();
                    let blob = encode_f16_le(&vec);
                    computed.push((path, dims, blob, content_hash));
                }
                Ok(_) => {
                    tracing::warn!(path = %path, "embedding backend returned empty vector; skipping");
                }
                Err(err) => {
                    tracing::warn!(path = %path, error = %err, "file embedding failed; skipping");
                    if !embedder.is_available() {
                        remaining += total_planned.saturating_sub(idx + 1);
                        break;
                    }
                }
            }
        }

        // 5. Re-acquire writer briefly to upsert computed vectors in one transaction,
        //    verifying `files.path` still exists so concurrent deletions never fail FK checks.
        //    Re-read `model_version()` after inference in case lazy model loading discovered
        //    non-default dimensions (mirroring `Ledger::sync_embeddings`).
        let final_model_ver = embedder.model_version().to_string();
        let version_changed = final_model_ver != model_ver;
        let mut embedded = 0usize;
        let total_vectors = if !computed.is_empty() || version_changed {
            let updated_at = now_unix_secs();
            let mut conn = self.writer.lock().map_err(|_| FileError::LockPoisoned)?;
            let tx = conn.transaction()?;
            let mut version_pruned = 0usize;
            if version_changed {
                version_pruned = tx.execute(
                    "DELETE FROM file_embeddings WHERE model_ver != ?1",
                    params![final_model_ver],
                )?;
                pruned += version_pruned;
                skipped_unchanged = 0;
            }
            if !computed.is_empty() {
                let mut upsert_stmt = tx.prepare(
                    "INSERT INTO file_embeddings(path, model_ver, dims, vec_f16, content_hash, updated_at)
                     SELECT f.path, ?2, ?3, ?4, ?5, ?6
                     FROM files f
                     WHERE f.path = ?1
                     ON CONFLICT(path) DO UPDATE SET
                         model_ver = excluded.model_ver,
                         dims = excluded.dims,
                         vec_f16 = excluded.vec_f16,
                         content_hash = excluded.content_hash,
                         updated_at = excluded.updated_at",
                )?;
                for (path, dims, blob, content_hash) in &computed {
                    let changed = upsert_stmt.execute(params![
                        path,
                        final_model_ver,
                        *dims as i64,
                        blob,
                        content_hash,
                        updated_at,
                    ])?;
                    embedded += changed;
                }
            }
            if version_changed {
                let pending_i64: i64 = tx.query_row(
                    "SELECT COUNT(*) FROM (
                         SELECT f.path, e.model_ver
                         FROM files f
                         LEFT JOIN file_embeddings e ON e.path = f.path
                         WHERE f.kind IN ('document', 'video', 'audio', 'image', 'folder')
                         ORDER BY f.mtime_ns DESC, f.path ASC
                         LIMIT ?1
                     ) sub
                     WHERE sub.model_ver IS NULL OR sub.model_ver != ?2",
                    params![max_limit_i64, final_model_ver],
                    |r| r.get(0),
                )?;
                remaining = pending_i64.max(0) as usize;
            }
            let total: i64 =
                tx.query_row("SELECT COUNT(*) FROM file_embeddings", [], |r| r.get(0))?;
            tx.commit()?;
            if embedded > 0 || version_pruned > 0 {
                self.db_generation.fetch_add(1, Ordering::Release);
                set_db_permissions_0600(&self.config.db_path);
            }
            total.max(0) as usize
        } else {
            self.embedded_count()
        };

        Ok(FileEmbedSyncReport {
            embedded,
            skipped_unchanged,
            pruned,
            total_vectors,
            remaining,
        })
    }

    /// Hybrid Reciprocal Rank Fusion (RRF) search combining FTS5/BM25 lexical ranking with local
    /// `f16` vector cosine similarity from `file_embeddings`.
    ///
    /// Gracefully delegates to [`Self::search`] with zero embedding calls when `embedder` is
    /// `None`, unavailable, or `query` is a wildcard/browse query (`""`, `"*"`, or scoped
    /// `"all"`/`"recent"`). Enforces identical `folder` and `kind` filters across both channels,
    /// verifies final hits on disk (`stat()`), and never attaches content snippets when
    /// `!query.search_content`.
    pub fn search_hybrid(
        &self,
        query: &FileSearchQuery,
        embedder: Option<&Arc<dyn EmbeddingBackend>>,
    ) -> Result<Vec<FileHit>, FileError> {
        let limit = if query.limit == 0 {
            10
        } else {
            query.limit.min(50)
        };
        let Some(embedder) = embedder else {
            return Ok(finalize_lexical_fallback(
                self.search(query)?,
                limit,
                query.search_content,
            ));
        };
        if !embedder.is_available() {
            return Ok(finalize_lexical_fallback(
                self.search(query)?,
                limit,
                query.search_content,
            ));
        }

        let folder_filter = FolderFilter::from_raw(query.folder.as_deref());
        let has_scope_filter = folder_filter.is_some() || query.kind.is_some();
        let plan = plan_search_query(&query.query);
        let trimmed = query.query.trim();
        let browse_mode = trimmed.is_empty()
            || trimmed == "*"
            || is_wildcard_browse_query(trimmed, has_scope_filter)
            || plan.search_tokens.is_empty();
        if browse_mode {
            return Ok(finalize_lexical_fallback(
                self.search(query)?,
                limit,
                query.search_content,
            ));
        }

        // 1. Expanded lexical BM25 candidate pool (existing FTS5 search, disk-verified).
        let candidate_limit = (limit * 4).clamp(20, 60);
        let lexical_query = FileSearchQuery {
            query: query.query.clone(),
            kind: query.kind,
            folder: query.folder.clone(),
            search_content: query.search_content,
            limit: candidate_limit.min(50),
        };
        let lexical_hits = self.search(&lexical_query)?;

        // 2. Embed query completely outside any SQLite lock; fall back to BM25 on error.
        let query_vec = match embedder.embed_query(trimmed) {
            Ok(vec) if !vec.is_empty() => vec,
            Ok(_) => {
                tracing::warn!(
                    "embedding backend returned empty query vector; falling back to BM25"
                );
                return Ok(finalize_lexical_fallback(
                    lexical_hits,
                    limit,
                    query.search_content,
                ));
            }
            Err(err) => {
                tracing::warn!(error = %err, "query embedding failed; falling back to BM25");
                return Ok(finalize_lexical_fallback(
                    lexical_hits,
                    limit,
                    query.search_content,
                ));
            }
        };

        // 3. Brief reader lock: zero-allocation cosine scan over filtered `file_embeddings`.
        let model_ver = embedder.model_version();
        let query_dims = query_vec.len() as i64;
        let kind_str = query.kind.map(FileKind::as_str);
        let f_exact = folder_filter.as_ref().map(|f| f.expanded_lower.as_str());
        let f_prefix = folder_filter
            .as_ref()
            .map(|f| f.expanded_prefix_like.as_str());
        let f_end = folder_filter
            .as_ref()
            .and_then(|f| f.seg_end_like.as_deref());
        let f_mid = folder_filter
            .as_ref()
            .and_then(|f| f.seg_mid_like.as_deref());

        let (mut semantic_scored, mut all_scores): (Vec<(String, f32)>, Vec<f32>) = {
            let conn = self.reader.lock().map_err(|_| FileError::LockPoisoned)?;
            let mut stmt = conn.prepare(
                "SELECT f.path, f.dir, e.vec_f16
                 FROM file_embeddings e
                 JOIN files f ON f.path = e.path
                 WHERE e.model_ver = ?1
                   AND e.dims = ?2
                   AND (?3 IS NULL OR f.kind = ?3)
                   AND (?4 IS NULL
                        OR lower(f.dir) = ?4
                        OR lower(f.dir) LIKE ?5 ESCAPE '\\'
                        OR (?6 IS NOT NULL AND lower(f.dir) LIKE ?6 ESCAPE '\\')
                        OR (?7 IS NOT NULL AND lower(f.dir) LIKE ?7 ESCAPE '\\'))",
            )?;
            let mut scored = Vec::new();
            let mut all_scores = Vec::new();
            let mut rows = stmt.query(params![
                model_ver, query_dims, kind_str, f_exact, f_prefix, f_end, f_mid,
            ])?;
            while let Some(row) = rows.next()? {
                let rusqlite::types::ValueRef::Text(path_bytes) = row.get_ref(0)? else {
                    continue;
                };
                let rusqlite::types::ValueRef::Text(dir_bytes) = row.get_ref(1)? else {
                    continue;
                };
                let Ok(path_str) = std::str::from_utf8(path_bytes) else {
                    continue;
                };
                let Ok(dir_str) = std::str::from_utf8(dir_bytes) else {
                    continue;
                };
                if let Some(ff) = folder_filter.as_ref() {
                    if !ff.matches(path_str, dir_str) {
                        continue;
                    }
                }
                if let rusqlite::types::ValueRef::Blob(blob) = row.get_ref(2)? {
                    if let Some(cos) = dot_f32_f16_le(&query_vec, blob) {
                        if cos.is_finite() {
                            all_scores.push(cos);
                            if cos >= MIN_SEMANTIC_COSINE {
                                scored.push((path_str.to_string(), cos));
                            }
                        }
                    }
                }
            }
            (scored, all_scores)
        };

        // Corpus median-lift anti-cone gate: when >= 12 vectors were scored, require mid-band
        // semantic candidates (< 0.72) to rise at least +0.11 above the corpus p50 median so
        // flat OOV/gibberish isotropic cones return 0 semantic hits while high-confidence folders
        // (>= 0.72) and lexical BM25 hits are preserved untouched.
        if all_scores.len() >= SEMANTIC_MEDIAN_LIFT_MIN_CORPUS {
            all_scores.sort_by(f32::total_cmp);
            let mid = all_scores.len() / 2;
            let median = if all_scores.len() % 2 == 1 {
                all_scores[mid]
            } else {
                0.5 * (all_scores[mid - 1] + all_scores[mid])
            };
            semantic_scored.retain(|(_, score)| {
                *score >= SEMANTIC_MEDIAN_LIFT_HIGH_CONFIDENCE
                    || (*score - median) >= SEMANTIC_MIN_MEDIAN_LIFT - 1e-5
            });
        }

        semantic_scored.sort_by(|(pa, sa), (pb, sb)| sb.total_cmp(sa).then_with(|| pa.cmp(pb)));
        semantic_scored.truncate(candidate_limit);

        let lexical_ids: Vec<String> = lexical_hits
            .iter()
            .map(|h| h.path.to_string_lossy().to_string())
            .collect();
        let lexical_id_set: HashSet<&str> = lexical_ids.iter().map(String::as_str).collect();

        // Calibrated semantic gating:
        // - When lexical BM25 already returned matches, only admit semantic-only additions
        //   scoring >= MIN_SEMANTIC_ONLY_WHEN_LEXICAL_PRESENT (0.66) AND within 0.08 of the top
        //   semantic hit so single exact matches never get padded with unrelated files.
        // - When lexical BM25 is empty (pure semantic query), keep semantic candidates >=
        //   MIN_SEMANTIC_COSINE (0.61) and within 0.10 of the top semantic score.
        let top_semantic = semantic_scored.first().map(|(_, s)| *s).unwrap_or(0.0);
        let semantic_ids: Vec<String> = if !lexical_hits.is_empty() {
            let min_with_top = (top_semantic - SEMANTIC_WITH_LEXICAL_TOP_DELTA)
                .max(MIN_SEMANTIC_ONLY_WHEN_LEXICAL_PRESENT);
            semantic_scored
                .into_iter()
                .filter(|(p, score)| {
                    *score >= MIN_SEMANTIC_COSINE
                        && (lexical_id_set.contains(p.as_str()) || *score >= min_with_top)
                })
                .map(|(p, _)| p)
                .collect()
        } else {
            let min_with_top = (top_semantic - SEMANTIC_ONLY_TOP_DELTA).max(MIN_SEMANTIC_COSINE);
            semantic_scored
                .into_iter()
                .filter(|(_, score)| *score >= min_with_top)
                .map(|(p, _)| p)
                .collect()
        };

        if lexical_hits.is_empty() && semantic_ids.is_empty() {
            return Ok(Vec::new());
        }

        // 4. Reciprocal Rank Fusion over lexical and semantic candidate rankings.
        let joined_search = plan.search_tokens.join(" ");
        let has_exact_filename_match = !joined_search.is_empty()
            && lexical_hits.iter().any(|h| {
                Path::new(&h.name)
                    .file_stem()
                    .and_then(OsStr::to_str)
                    .map(tokenize_stem)
                    .is_some_and(|stem| stem == joined_search)
            });
        let semantic_weight = if has_exact_filename_match { 0.85 } else { 1.0 };

        let rrf_limit = (limit * 2).max(candidate_limit);
        let fused = rrf_fuse(
            &[(&lexical_ids, 1.0), (&semantic_ids, semantic_weight)],
            RRF_DEFAULT_K,
            rrf_limit,
        );

        let mut lexical_map: HashMap<String, FileHit> = lexical_hits
            .into_iter()
            .map(|h| (h.path.to_string_lossy().to_string(), h))
            .collect();

        // 5. Fetch metadata from DB for purely semantic winners not already in `lexical_map`.
        let missing_paths: Vec<&str> = fused
            .iter()
            .map(|(p, _)| p.as_str())
            .filter(|p| !lexical_map.contains_key(*p))
            .collect();

        let mut semantic_meta: HashMap<String, SemanticMetaRow> =
            HashMap::with_capacity(missing_paths.len());
        if !missing_paths.is_empty() {
            let conn = self.reader.lock().map_err(|_| FileError::LockPoisoned)?;
            if query.search_content {
                let mut stmt = conn.prepare(
                    "SELECT f.path, f.name, f.ext, f.kind, f.mtime_ns, f.is_dir, s.snippet
                     FROM files f
                     LEFT JOIN file_snippets s
                       ON s.path = f.path AND s.mtime_ns = f.mtime_ns AND s.size_bytes = f.size_bytes
                     WHERE f.path = ?1",
                )?;
                for path in missing_paths {
                    let row_opt = stmt
                        .query_row(params![path], |r| {
                            Ok((
                                r.get::<_, String>(0)?,
                                r.get::<_, String>(1)?,
                                r.get::<_, String>(2)?,
                                r.get::<_, String>(3)?,
                                r.get::<_, i64>(4)?,
                                r.get::<_, i64>(5)? != 0,
                                r.get::<_, Option<String>>(6)?,
                            ))
                        })
                        .optional()?;
                    if let Some((p, name, ext, kind_s, mtime_ns, is_dir, snippet)) = row_opt {
                        if let Some(kind) = FileKind::parse_str(&kind_s) {
                            semantic_meta.insert(
                                p.clone(),
                                SemanticMetaRow {
                                    path: p,
                                    name,
                                    ext,
                                    kind,
                                    mtime_ns,
                                    is_dir,
                                    snippet,
                                },
                            );
                        }
                    }
                }
            } else {
                let mut stmt = conn.prepare(
                    "SELECT f.path, f.name, f.ext, f.kind, f.mtime_ns, f.is_dir
                     FROM files f
                     WHERE f.path = ?1",
                )?;
                for path in missing_paths {
                    let row_opt = stmt
                        .query_row(params![path], |r| {
                            Ok((
                                r.get::<_, String>(0)?,
                                r.get::<_, String>(1)?,
                                r.get::<_, String>(2)?,
                                r.get::<_, String>(3)?,
                                r.get::<_, i64>(4)?,
                                r.get::<_, i64>(5)? != 0,
                            ))
                        })
                        .optional()?;
                    if let Some((p, name, ext, kind_s, mtime_ns, is_dir)) = row_opt {
                        if let Some(kind) = FileKind::parse_str(&kind_s) {
                            semantic_meta.insert(
                                p.clone(),
                                SemanticMetaRow {
                                    path: p,
                                    name,
                                    ext,
                                    kind,
                                    mtime_ns,
                                    is_dir,
                                    snippet: None,
                                },
                            );
                        }
                    }
                }
            }
        }

        // 6. Materialize ranked `FileHit`s, enforcing disk `stat()` verification and
        //    strictly respecting `query.search_content`.
        let mut hits: Vec<FileHit> = Vec::with_capacity(limit);
        let mut ghost_paths: Vec<PathBuf> = Vec::new();
        for (path, rrf_score) in fused {
            if let Some(mut hit) = lexical_map.remove(&path) {
                hit.score = rrf_score;
                if !query.search_content {
                    hit.snippet = None;
                }
                hits.push(hit);
            } else if let Some(meta_row) = semantic_meta.remove(&path) {
                let pb = PathBuf::from(&meta_row.path);
                match fs::symlink_metadata(&pb) {
                    Ok(fs_meta) if !fs_meta.file_type().is_symlink() => {
                        let parent_display =
                            pb.parent().map(format_display_path).unwrap_or_default();
                        let display_path = format_display_path(&pb);
                        let previewable =
                            !meta_row.is_dir && FileKind::is_previewable_ext(&meta_row.ext);
                        let mtime_unix = meta_row.mtime_ns / 1_000_000_000;
                        let snippet = if query.search_content {
                            meta_row
                                .snippet
                                .map(|s| summarize_snippet(&s, &plan.search_tokens))
                        } else {
                            None
                        };
                        hits.push(FileHit {
                            path: pb,
                            display_path,
                            name: meta_row.name,
                            parent_display,
                            ext: meta_row.ext,
                            kind: meta_row.kind,
                            size_bytes: fs_meta.len(),
                            mtime_unix,
                            is_dir: meta_row.is_dir,
                            previewable,
                            snippet,
                            score: rrf_score,
                        });
                    }
                    _ => {
                        ghost_paths.push(pb);
                    }
                }
            }

            if hits.len() >= limit {
                break;
            }
        }

        for ghost in ghost_paths {
            let _ = self.delete_path(&ghost);
        }

        Ok(hits)
    }
}

struct EmbedCandidateRow {
    path: String,
    name: String,
    kind: String,
    ext: String,
    snippet: Option<String>,
    existing_model_ver: Option<String>,
    existing_hash: Option<String>,
}

struct SemanticMetaRow {
    path: String,
    name: String,
    ext: String,
    kind: FileKind,
    mtime_ns: i64,
    is_dir: bool,
    snippet: Option<String>,
}

fn finalize_lexical_fallback(
    mut hits: Vec<FileHit>,
    limit: usize,
    search_content: bool,
) -> Vec<FileHit> {
    hits.truncate(limit);
    if !search_content {
        for hit in &mut hits {
            hit.snippet = None;
        }
    }
    hits
}

/// Builds a compact, high-signal semantic text representation of an indexed file or folder
/// (`"{name} | {kind} {ext} | {parent_display} | {bounded_snippet}"`), capped at
/// `MAX_FILE_EMBED_TEXT_CHARS` Unicode scalar characters for fast WordPiece tokenization.
pub fn build_file_embed_text(
    name: &str,
    display_path: &str,
    kind: &str,
    ext: &str,
    snippet: &str,
) -> String {
    let trimmed_name = name.trim();
    let trimmed_kind = kind.trim();
    let trimmed_ext = ext.trim().trim_start_matches('.');
    let trimmed_display = display_path.trim();

    let parent_display = if let Some((parent, leaf)) = trimmed_display.rsplit_once('/') {
        if !trimmed_name.is_empty() && leaf == trimmed_name {
            if parent.is_empty() {
                "/"
            } else {
                parent
            }
        } else {
            trimmed_display
        }
    } else {
        trimmed_display
    };

    let mut parts: Vec<String> = Vec::with_capacity(4);
    if !trimmed_name.is_empty() {
        parts.push(trimmed_name.to_string());
    }
    match (trimmed_kind.is_empty(), trimmed_ext.is_empty()) {
        (false, false) => parts.push(format!("{trimmed_kind} {trimmed_ext}")),
        (false, true) => parts.push(trimmed_kind.to_string()),
        (true, false) => parts.push(trimmed_ext.to_string()),
        (true, true) => {}
    }
    if !parent_display.is_empty() {
        parts.push(parent_display.to_string());
    }

    let cleaned_snippet: String = sanitize_text_output(snippet)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if !cleaned_snippet.is_empty() {
        parts.push(cleaned_snippet);
    }

    truncate_chars(&parts.join(" | "), MAX_FILE_EMBED_TEXT_CHARS)
}

fn query_files_fts(
    conn: &Connection,
    fts_query: &str,
    kind_filter: Option<FileKind>,
    folder_filter: Option<&FolderFilter>,
    limit: i64,
    out: &mut HashMap<String, CandidateRow>,
) -> Result<(), FileError> {
    let kind_str = kind_filter.map(FileKind::as_str);
    let f_exact = folder_filter.map(|f| f.expanded_lower.as_str());
    let f_prefix = folder_filter.map(|f| f.expanded_prefix_like.as_str());
    let f_end = folder_filter.and_then(|f| f.seg_end_like.as_deref());
    let f_mid = folder_filter.and_then(|f| f.seg_mid_like.as_deref());

    let mut stmt = conn.prepare(
        "SELECT f.path, f.dir, f.name, f.stem_tokens, f.ext, f.kind,
                f.mtime_ns, f.is_dir, s.snippet, bm25(files_fts, 0.0, 6.0, 5.0, 1.5, 1.0) AS rank
         FROM files_fts
         JOIN files f ON f.rowid = files_fts.rowid
         LEFT JOIN file_snippets s
           ON s.path = f.path AND s.mtime_ns = f.mtime_ns AND s.size_bytes = f.size_bytes
         WHERE files_fts MATCH ?1
           AND (?2 IS NULL OR f.kind = ?2)
           AND (?3 IS NULL
                OR lower(f.dir) = ?3
                OR lower(f.dir) LIKE ?4 ESCAPE '\\'
                OR (?5 IS NOT NULL AND lower(f.dir) LIKE ?5 ESCAPE '\\')
                OR (?6 IS NOT NULL AND lower(f.dir) LIKE ?6 ESCAPE '\\'))
         ORDER BY rank ASC
         LIMIT ?7",
    )?;
    let rows = stmt.query_map(
        params![fts_query, kind_str, f_exact, f_prefix, f_end, f_mid, limit],
        |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, i64>(6)?,
                r.get::<_, i64>(7)? != 0,
                r.get::<_, Option<String>>(8)?,
                r.get::<_, f64>(9)?,
            ))
        },
    )?;
    for r in rows {
        let (path, dir, name, stem_tokens, ext, kind_s, mtime_ns, is_dir, snippet, rank) = r?;
        let Some(kind) = FileKind::parse_str(&kind_s) else {
            continue;
        };
        if let Some(ff) = folder_filter {
            if !ff.matches(&path, &dir) {
                continue;
            }
        }
        out.entry(path.clone()).or_insert(CandidateRow {
            path,
            name,
            stem_tokens,
            ext,
            kind,
            mtime_ns,
            is_dir,
            snippet,
            fts_rank: rank,
            from_snippet: false,
        });
    }
    Ok(())
}

fn query_snippets_fts(
    conn: &Connection,
    fts_query: &str,
    kind_filter: Option<FileKind>,
    folder_filter: Option<&FolderFilter>,
    limit: i64,
    out: &mut HashMap<String, CandidateRow>,
) -> Result<(), FileError> {
    let kind_str = kind_filter.map(FileKind::as_str);
    let f_exact = folder_filter.map(|f| f.expanded_lower.as_str());
    let f_prefix = folder_filter.map(|f| f.expanded_prefix_like.as_str());
    let f_end = folder_filter.and_then(|f| f.seg_end_like.as_deref());
    let f_mid = folder_filter.and_then(|f| f.seg_mid_like.as_deref());

    let mut stmt = conn.prepare(
        "SELECT f.path, f.dir, f.name, f.stem_tokens, f.ext, f.kind,
                f.mtime_ns, f.is_dir, s.snippet, bm25(file_snippets_fts) AS rank
         FROM file_snippets_fts
         JOIN file_snippets s ON s.rowid = file_snippets_fts.rowid
         JOIN files f
           ON f.path = s.path AND s.mtime_ns = f.mtime_ns AND s.size_bytes = f.size_bytes
         WHERE file_snippets_fts MATCH ?1
           AND (?2 IS NULL OR f.kind = ?2)
           AND (?3 IS NULL
                OR lower(f.dir) = ?3
                OR lower(f.dir) LIKE ?4 ESCAPE '\\'
                OR (?5 IS NOT NULL AND lower(f.dir) LIKE ?5 ESCAPE '\\')
                OR (?6 IS NOT NULL AND lower(f.dir) LIKE ?6 ESCAPE '\\'))
         ORDER BY rank ASC
         LIMIT ?7",
    )?;
    let rows = stmt.query_map(
        params![fts_query, kind_str, f_exact, f_prefix, f_end, f_mid, limit],
        |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, i64>(6)?,
                r.get::<_, i64>(7)? != 0,
                r.get::<_, Option<String>>(8)?,
                r.get::<_, f64>(9)?,
            ))
        },
    )?;
    for r in rows {
        let (path, dir, name, stem_tokens, ext, kind_s, mtime_ns, is_dir, snippet, rank) = r?;
        let Some(kind) = FileKind::parse_str(&kind_s) else {
            continue;
        };
        if let Some(ff) = folder_filter {
            if !ff.matches(&path, &dir) {
                continue;
            }
        }
        out.entry(path.clone()).or_insert(CandidateRow {
            path,
            name,
            stem_tokens,
            ext,
            kind,
            mtime_ns,
            is_dir,
            snippet,
            fts_rank: rank,
            from_snippet: true,
        });
    }
    Ok(())
}

fn score_candidate(
    cand: &CandidateRow,
    plan: &QueryPlan,
    explicit_kind: Option<FileKind>,
    now_secs: i64,
) -> f64 {
    // SQLite FTS5 `bm25()` returns negative values where more negative = stronger match.
    let bm25_boost = (-cand.fts_rank).clamp(0.0, 25.0);
    let mut score = if cand.from_snippet {
        bm25_boost * 0.75
    } else {
        bm25_boost + 4.0
    };

    let stem_words: Vec<&str> = cand.stem_tokens.split_whitespace().collect();
    let stem_no_ext = Path::new(&cand.name)
        .file_stem()
        .and_then(OsStr::to_str)
        .map(tokenize_stem)
        .unwrap_or_default();

    let joined_search = plan.search_tokens.join(" ");
    if !joined_search.is_empty() && stem_no_ext == joined_search {
        score += 14.0;
    }

    // Token coverage bonus (including cv <-> resume synonym match).
    let mut matched = 0usize;
    for qtok in &plan.search_tokens {
        let hit = stem_words.iter().any(|&w| {
            w == qtok
                || w.starts_with(qtok.as_str())
                || (qtok == "cv" && w == "resume")
                || (qtok == "resume" && w == "cv")
        });
        if hit {
            matched += 1;
        }
    }
    if !plan.search_tokens.is_empty() {
        let ratio = matched as f64 / plan.search_tokens.len() as f64;
        score += ratio * 8.0;
    }

    // Kind boost from explicit filter or intent words ("movie", "photo", "song", "pdf").
    if let Some(target_kind) = explicit_kind.or(plan.boost_kind) {
        if cand.kind == target_kind {
            score += 6.0;
        }
    }
    if plan.raw_tokens.iter().any(|t| t == "pdf") && cand.ext == "pdf" {
        score += 4.0;
    }

    // Recency boost (smooth decay over 90 days).
    let mtime_secs = cand.mtime_ns / 1_000_000_000;
    let age_days = (now_secs.saturating_sub(mtime_secs).max(0) as f64) / 86_400.0;
    let recency = 3.0 / (1.0 + age_days / 14.0);
    score += recency;

    score
}

fn summarize_snippet(snippet: &str, tokens: &[String]) -> String {
    let single_line: String = snippet.split_whitespace().collect::<Vec<_>>().join(" ");
    if single_line.chars().count() <= 180 {
        return single_line;
    }
    let lower = single_line.to_ascii_lowercase();
    for tok in tokens {
        if let Some(byte_idx) = lower.find(tok.as_str()) {
            let char_idx = single_line[..byte_idx].chars().count();
            let start = char_idx.saturating_sub(45);
            let excerpt: String = single_line.chars().skip(start).take(175).collect();
            return if start > 0 {
                format!("…{excerpt}…")
            } else {
                format!("{excerpt}…")
            };
        }
    }
    let prefix: String = single_line.chars().take(175).collect();
    format!("{prefix}…")
}
