//! Cloud API usage logging, usage snapshot aggregation (turns, API usage, delegated harness
//! jobs), and privacy-aware reflex promotion candidate extraction.

use std::collections::{HashMap, HashSet};

use chrono::{DateTime, Utc};
use rusqlite::{params, Connection};
use serde::Deserialize;
use uuid::Uuid;

use crate::codec::scrub_text_for_training;

use super::{
    sanitize_ledger_text, ts_is_at_or_after, ApiUsageRecord, HarnessUsageRow, Ledger, LedgerError,
    ModelTokenUsage, RawUsageSnapshot, ReflexCandidate, API_USAGE_KIND_ASSISTANT,
    API_USAGE_KIND_BRAIN, API_USAGE_KIND_CRASH_TRIAGE, API_USAGE_KIND_GEMINI_DECISION,
    API_USAGE_KIND_GEMINI_FLASH, API_USAGE_KIND_SCREEN_INSPECT, API_USAGE_KIND_WEB_SEARCH,
    REFLEX_CANDIDATE_MIN_COUNT, VALID_API_USAGE_KINDS,
};

struct UsageWindow<'a> {
    since_clean: Option<&'a str>,
    since_dt: Option<DateTime<Utc>>,
    coarse_sql_cutoff: Option<String>,
}

impl<'a> UsageWindow<'a> {
    fn parse(since_utc: Option<&'a str>) -> Self {
        let since_clean = since_utc.map(str::trim).filter(|s| !s.is_empty());
        let since_dt = since_clean
            .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
            .map(|dt| dt.with_timezone(&Utc));
        let coarse_sql_cutoff = since_dt
            .and_then(|dt| dt.checked_sub_signed(chrono::Duration::days(1)))
            .map(|dt| dt.format("%Y-%m-%d").to_string());
        Self {
            since_clean,
            since_dt,
            coarse_sql_cutoff,
        }
    }

    fn includes(&self, ts_raw: &str) -> bool {
        ts_is_at_or_after(ts_raw, self.since_dt, self.since_clean)
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct ModelPeriod {
    id: String,
    discounted: bool,
}

impl ModelPeriod {
    fn new(id: String, timestamp: &str) -> Self {
        let discounted = crate::types::discounted_flash_rate(&id, timestamp);
        Self { id, discounted }
    }
}

#[derive(Clone, Copy, Default)]
struct ModelUsageAccum {
    prompt_tokens: u64,
    completion_tokens: u64,
    cache_read_tokens: i64,
    cache_creation_tokens: i64,
    web_search_requests: u64,
}

#[derive(Default)]
struct ReflexAccum {
    count: u64,
    latency_sum_ms: i64,
    latency_samples: u64,
    tools: HashMap<String, u64>,
}

#[derive(Default)]
struct TurnsUsageAccum {
    turns_flash_tokens: HashMap<ModelPeriod, ModelUsageAccum>,
    turns_decision_tokens: HashMap<ModelPeriod, ModelUsageAccum>,
    tool_map: HashMap<String, u64>,
    turns_with_decision: u64,
    turns_effective_web_searches: u64,
    tool_screen_inspect_calls: u64,
    reflex_map: HashMap<String, ReflexAccum>,
}

#[derive(Default)]
struct ApiUsageAccum {
    api_flash_tokens: HashMap<ModelPeriod, (u64, u64)>,
    api_decision_tokens: HashMap<ModelPeriod, (u64, u64)>,
    extra_api_tokens: HashMap<ModelPeriod, (u64, u64)>,
    api_decision_calls: u64,
    api_web_search_calls: u64,
    api_screen_inspect_calls: u64,
    api_crash_triage_calls: u64,
    has_screen_inspect_tokens: bool,
    missing_assistant_usage: bool,
    api_decision_latencies: Vec<i64>,
}

impl Ledger {
    /// Records a single cloud API usage event in the `api_usage` table using the current UTC time.
    ///
    /// Supported categories are listed in [`super::VALID_API_USAGE_KINDS`].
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
        let window = UsageWindow::parse(since_utc);
        let conn = self.lock_reader()?;
        let mut snap = RawUsageSnapshot::default();

        // 1. Aggregate `turns` table.
        let turns_acc = aggregate_turns_usage(&conn, &window, privacy_mode, &mut snap)?;

        // 2. Aggregate `api_usage` table without double-counting `gemini_flash` or `gemini_decision` turns.
        let api_rows = query_api_usage_rows(&conn, window.since_clean)?;
        let api_acc = aggregate_api_usage(api_rows);

        snap.decision_calls = api_acc
            .api_decision_calls
            .max(turns_acc.turns_with_decision);
        snap.web_search_calls = api_acc
            .api_web_search_calls
            .max(turns_acc.turns_effective_web_searches);
        snap.screen_inspect_calls = api_acc
            .api_screen_inspect_calls
            .max(turns_acc.tool_screen_inspect_calls);
        snap.crash_triage_calls = api_acc.api_crash_triage_calls;
        snap.has_screen_inspect_tokens = api_acc.has_screen_inspect_tokens;
        snap.missing_cloud_usage |= api_acc.missing_assistant_usage;
        if snap.decision_ms.is_empty() && !api_acc.api_decision_latencies.is_empty() {
            snap.decision_ms = api_acc.api_decision_latencies;
        }

        let (tokens_by_model, has_decision_tokens) = merge_model_token_usage(
            &turns_acc,
            &api_acc.api_flash_tokens,
            &api_acc.api_decision_tokens,
            api_acc.extra_api_tokens,
            &mut snap.discounted_tokens,
        );
        snap.tokens_by_model = tokens_by_model;
        snap.has_decision_tokens = has_decision_tokens;

        // Top tools sorted descending by count, then alphabetically.
        let mut tool_counts: Vec<(String, u64)> = turns_acc.tool_map.into_iter().collect();
        tool_counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        snap.tool_counts = tool_counts;

        // Reflex promotion candidates (>= 3 occurrences).
        snap.reflex_candidates = finalize_reflex_candidates(turns_acc.reflex_map);

        // 3. Aggregate `jobs` table gracefully (when `JobManager` has initialized it in this DB).
        snap.jobs_by_harness = aggregate_jobs_by_harness(&conn, &window)?;

        Ok(snap)
    }
}

fn aggregate_turns_usage(
    conn: &Connection,
    window: &UsageWindow<'_>,
    privacy_mode: bool,
    snap: &mut RawUsageSnapshot,
) -> Result<TurnsUsageAccum, LedgerError> {
    let mut acc = TurnsUsageAccum::default();

    let sql = if window.coarse_sql_cutoff.is_some() {
        r#"
        SELECT
            ts_utc, route, model_id, prompt_tokens, completion_tokens,
            tool_calls_json, transcript_raw, reply_text,
            latency_asr_ms, latency_route_ms, latency_exec_ms, latency_ttfa_ms, latency_total_ms,
            barge_in_interrupted, user_feedback, decision_json, decision_ms,
            COALESCE(cache_read_tokens, 0), COALESCE(cache_creation_tokens, 0), COALESCE(web_search_requests, 0), live_token_counts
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
            COALESCE(cache_read_tokens, 0), COALESCE(cache_creation_tokens, 0), COALESCE(web_search_requests, 0), live_token_counts
        FROM turns
        "#
    };
    let mut stmt = conn.prepare(sql)?;
    let mut rows = if let Some(ref coarse) = window.coarse_sql_cutoff {
        stmt.query(params![coarse])?
    } else {
        stmt.query([])?
    };

    while let Some(row) = rows.next()? {
        let ts_raw: String = row.get(0)?;
        if !window.includes(&ts_raw) {
            continue;
        }

        snap.total_turns += 1;
        let route: String = row.get(1)?;
        let is_t0_5_decision = route.starts_with("t0_5_decision");
        if route.starts_with("t0_fixed") || route == "local_brain" {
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
        if matches!(route.as_str(), "brain" | "gemini_flash")
            && (prompt_opt.is_none() || comp_opt.is_none())
        {
            snap.missing_cloud_usage = true;
        }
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
            // Keep loopback tokens visible without charging them at a cloud rate,
            // even when both providers use the same model identifier.
            let model_key = if route == "local_brain"
                && !model_key.starts_with("local/")
                && !model_key.starts_with("ollama/")
            {
                format!("local/{model_key}")
            } else {
                model_key
            };
            if let Some(counts) = row.get::<_, Option<String>>(20)? {
                if let Ok(breakdown) =
                    serde_json::from_str::<crate::types::LiveTokenBreakdown>(&counts)
                {
                    if breakdown.input_count() <= pt && breakdown.output_count() <= ct {
                        snap.live_tokens
                            .entry(model_key.clone())
                            .or_default()
                            .accumulate(breakdown);
                    }
                }
            }
            let target_map = if is_t0_5_decision {
                &mut acc.turns_decision_tokens
            } else {
                &mut acc.turns_flash_tokens
            };
            let entry = target_map
                .entry(ModelPeriod::new(model_key, &ts_raw))
                .or_default();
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
            *acc.tool_map.entry(tool_name.clone()).or_insert(0) += 1;
            if tool_name == "web_search" {
                turn_tool_web_searches = turn_tool_web_searches.saturating_add(1);
            } else if tool_name == "screen_inspect" {
                acc.tool_screen_inspect_calls += 1;
            }
        }
        acc.turns_effective_web_searches = acc
            .turns_effective_web_searches
            .saturating_add(turn_tool_web_searches.max(ws));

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
            acc.turns_with_decision += 1;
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
                let entry = acc.reflex_map.entry(phrase).or_default();
                entry.count += 1;
                if let Some(ms) = total_ms_opt.filter(|&v| v >= 0) {
                    entry.latency_sum_ms = entry.latency_sum_ms.saturating_add(ms);
                    entry.latency_samples += 1;
                }
                for tool_name in &tool_names {
                    *entry.tools.entry(tool_name.clone()).or_insert(0) += 1;
                }
            }
        }
    }

    Ok(acc)
}

fn aggregate_api_usage(api_rows: Vec<ApiUsageRecord>) -> ApiUsageAccum {
    let mut acc = ApiUsageAccum::default();

    for row in api_rows {
        let pt = row.prompt_tokens.max(0) as u64;
        let ct = row.completion_tokens.max(0) as u64;
        let model = ModelPeriod::new(row.model_id, &row.ts_utc);
        match row.kind.as_str() {
            API_USAGE_KIND_BRAIN | API_USAGE_KIND_GEMINI_FLASH => {
                let entry = acc.api_flash_tokens.entry(model).or_insert((0, 0));
                entry.0 = entry.0.saturating_add(pt);
                entry.1 = entry.1.saturating_add(ct);
            }
            API_USAGE_KIND_GEMINI_DECISION => {
                acc.api_decision_calls += 1;
                if let Some(ms) = row.latency_ms.filter(|&v| v >= 0) {
                    acc.api_decision_latencies.push(ms);
                }
                if pt > 0 || ct > 0 {
                    let entry = acc.api_decision_tokens.entry(model).or_insert((0, 0));
                    entry.0 = entry.0.saturating_add(pt);
                    entry.1 = entry.1.saturating_add(ct);
                }
            }
            API_USAGE_KIND_ASSISTANT => {
                acc.missing_assistant_usage |= pt == 0 || ct == 0;
                let entry = acc.extra_api_tokens.entry(model).or_default();
                entry.0 = entry.0.saturating_add(pt);
                entry.1 = entry.1.saturating_add(ct);
            }
            API_USAGE_KIND_WEB_SEARCH => {
                acc.api_web_search_calls += 1;
                if pt > 0 || ct > 0 {
                    let entry = acc.extra_api_tokens.entry(model).or_insert((0, 0));
                    entry.0 = entry.0.saturating_add(pt);
                    entry.1 = entry.1.saturating_add(ct);
                }
            }
            API_USAGE_KIND_SCREEN_INSPECT => {
                acc.api_screen_inspect_calls += 1;
                if pt > 0 || ct > 0 {
                    acc.has_screen_inspect_tokens = true;
                    let entry = acc.extra_api_tokens.entry(model).or_insert((0, 0));
                    entry.0 = entry.0.saturating_add(pt);
                    entry.1 = entry.1.saturating_add(ct);
                }
            }
            API_USAGE_KIND_CRASH_TRIAGE => {
                acc.api_crash_triage_calls += 1;
                if pt > 0 || ct > 0 {
                    let entry = acc.extra_api_tokens.entry(model).or_insert((0, 0));
                    entry.0 = entry.0.saturating_add(pt);
                    entry.1 = entry.1.saturating_add(ct);
                }
            }
            _ => {}
        }
    }

    acc
}

/// Merges `turns` + `api_usage` tokens for one category via per-model `max` so dual-logged turns
/// are never double-counted while out-of-band `api_usage` calls are captured. Returns `true` if
/// any merged model row recorded non-zero token counts.
fn merge_token_bucket(
    turns_tokens: &HashMap<ModelPeriod, ModelUsageAccum>,
    api_tokens: &HashMap<ModelPeriod, (u64, u64)>,
    combined_tokens: &mut HashMap<ModelPeriod, ModelUsageAccum>,
) -> bool {
    let mut saw_nonzero_tokens = false;
    let models: HashSet<ModelPeriod> = turns_tokens
        .keys()
        .chain(api_tokens.keys())
        .cloned()
        .collect();
    for model in models {
        let t = turns_tokens.get(&model).copied().unwrap_or_default();
        let (ap, ac) = api_tokens.get(&model).copied().unwrap_or((0, 0));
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
                saw_nonzero_tokens = true;
            }
            let entry = combined_tokens.entry(model).or_default();
            entry.prompt_tokens = entry.prompt_tokens.saturating_add(merged_p);
            entry.completion_tokens = entry.completion_tokens.saturating_add(merged_c);
            entry.cache_read_tokens = entry.cache_read_tokens.saturating_add(t.cache_read_tokens);
            entry.cache_creation_tokens = entry
                .cache_creation_tokens
                .saturating_add(t.cache_creation_tokens);
            entry.web_search_requests = entry
                .web_search_requests
                .saturating_add(t.web_search_requests);
        }
    }
    saw_nonzero_tokens
}

fn merge_model_token_usage(
    turns_acc: &TurnsUsageAccum,
    api_flash_tokens: &HashMap<ModelPeriod, (u64, u64)>,
    api_decision_tokens: &HashMap<ModelPeriod, (u64, u64)>,
    extra_api_tokens: HashMap<ModelPeriod, (u64, u64)>,
    discounted: &mut std::collections::BTreeMap<String, ModelTokenUsage>,
) -> (Vec<ModelTokenUsage>, bool) {
    let mut combined_tokens: HashMap<ModelPeriod, ModelUsageAccum> = HashMap::new();
    let _ = merge_token_bucket(
        &turns_acc.turns_flash_tokens,
        api_flash_tokens,
        &mut combined_tokens,
    );
    let has_decision_tokens = merge_token_bucket(
        &turns_acc.turns_decision_tokens,
        api_decision_tokens,
        &mut combined_tokens,
    );

    for (model, (ep, ec)) in extra_api_tokens {
        let entry = combined_tokens.entry(model).or_default();
        entry.prompt_tokens = entry.prompt_tokens.saturating_add(ep);
        entry.completion_tokens = entry.completion_tokens.saturating_add(ec);
    }

    let mut by_model: HashMap<String, ModelTokenUsage> = HashMap::new();
    for (period, acc) in combined_tokens {
        let row = by_model
            .entry(period.id.clone())
            .or_insert_with(|| ModelTokenUsage {
                model_id: period.id.clone(),
                ..Default::default()
            });
        row.prompt_tokens = row.prompt_tokens.saturating_add(acc.prompt_tokens);
        row.completion_tokens = row.completion_tokens.saturating_add(acc.completion_tokens);
        row.cache_read_tokens = row.cache_read_tokens.saturating_add(acc.cache_read_tokens);
        row.cache_creation_tokens = row
            .cache_creation_tokens
            .saturating_add(acc.cache_creation_tokens);
        row.web_search_requests = row
            .web_search_requests
            .saturating_add(acc.web_search_requests);
        if period.discounted {
            discounted.insert(
                period.id.clone(),
                ModelTokenUsage {
                    model_id: period.id,
                    prompt_tokens: acc.prompt_tokens,
                    completion_tokens: acc.completion_tokens,
                    cache_read_tokens: acc.cache_read_tokens,
                    cache_creation_tokens: acc.cache_creation_tokens,
                    ..Default::default()
                },
            );
        }
    }
    let mut tokens_by_model: Vec<_> = by_model.into_values().collect();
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

    (tokens_by_model, has_decision_tokens)
}

fn finalize_reflex_candidates(reflex_map: HashMap<String, ReflexAccum>) -> Vec<ReflexCandidate> {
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
    reflex_candidates
}

fn aggregate_jobs_by_harness(
    conn: &Connection,
    window: &UsageWindow<'_>,
) -> Result<Vec<HarnessUsageRow>, LedgerError> {
    let jobs_table_exists: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'jobs')",
        [],
        |r| r.get::<_, i32>(0),
    )? != 0;
    if !jobs_table_exists {
        return Ok(Vec::new());
    }

    let mut harness_map: HashMap<String, HarnessUsageRow> = HashMap::new();
    let sql = if window.coarse_sql_cutoff.is_some() {
        "SELECT harness, status, duration_ms, created_at_utc FROM jobs WHERE created_at_utc >= ?1"
    } else {
        "SELECT harness, status, duration_ms, created_at_utc FROM jobs"
    };
    let mut stmt = conn.prepare(sql)?;
    let mut rows = if let Some(ref coarse) = window.coarse_sql_cutoff {
        stmt.query(params![coarse])?
    } else {
        stmt.query([])?
    };
    while let Some(row) = rows.next()? {
        let created_ts: String = row.get(3)?;
        if !window.includes(&created_ts) {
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
    Ok(jobs_by_harness)
}

fn query_api_usage_rows(
    conn: &Connection,
    since_utc: Option<&str>,
) -> Result<Vec<ApiUsageRecord>, LedgerError> {
    let window = UsageWindow::parse(since_utc);
    let sql = if window.coarse_sql_cutoff.is_some() {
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
    let mut rows = if let Some(ref coarse) = window.coarse_sql_cutoff {
        stmt.query(params![coarse])?
    } else {
        stmt.query([])?
    };

    let mut out = Vec::new();
    while let Some(row) = rows.next()? {
        let ts_raw: String = row.get(1)?;
        if !window.includes(&ts_raw) {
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

pub(super) fn is_sensitive_reflex_tool(tool_name: &str) -> bool {
    let norm = tool_name.trim().to_ascii_lowercase();
    crate::tool_policy::is_privacy_sensitive_tool_name(&norm)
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
            crate::tool_policy::is_routine_tool_allowed(&norm) && !is_sensitive_reflex_tool(&norm)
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
