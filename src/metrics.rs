//! Usage Metrics Intelligence & Cost/Latency Reporting for Orca.
//!
//! Pure, deterministic analytics built on [`crate::ledger::RawUsageSnapshot`]:
//! - Exact nearest-rank `p50` / `p95` stage latency percentiles (`StagePercentiles`)
//! - Configurable, transparent USD cost estimation (`UsagePricing`)
//! - Rich structured [`UsageReport`] and compact [`UiUsageSummary`] for `ui_state.json`
//! - Spoken TTS summaries (`format_usage_spoken_summary`) and aligned terminal tables (`format_usage_cli_table`)

use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

use chrono::{DateTime, Duration, TimeZone, Utc};
use serde::{Deserialize, Serialize};

use crate::ledger::{
    percentile, HarnessUsageRow, ModelTokenUsage, RawUsageSnapshot, ReflexCandidate,
};

/// Maximum number of top tools retained in [`UsageReport::top_tools`].
pub const MAX_REPORT_TOP_TOOLS: usize = 8;

/// Maximum number of reflex promotion candidates retained in [`UsageReport::reflex_candidates`].
pub const MAX_REPORT_REFLEX_CANDIDATES: usize = 6;

use crate::types::{strip_provider_prefix, CostNote, LiveTokenBreakdown};
pub use crate::types::{ModelPricing, UsagePricing};

/// Strict exact or snapshot-family model matcher (`exact`, `<family>-*`, or `<family>@*`),
/// after stripping an optional known provider prefix (`anthropic/`, `openai/`, `google/`, `models/`).
fn matches_model_family(model_lower: &str, family: &str) -> bool {
    let bare = strip_provider_prefix(model_lower);
    if bare == family {
        return true;
    }
    bare.strip_prefix(family)
        .is_some_and(|rest| rest.starts_with('-') || rest.starts_with('@'))
}

fn warn_unknown_model_pricing_once(model_id: &str) {
    static WARNED_MODELS: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    let key = model_id.to_ascii_lowercase();
    let should_warn = WARNED_MODELS
        .get_or_init(|| Mutex::new(HashSet::new()))
        .lock()
        .map(|mut seen| seen.len() < 256 && seen.insert(key))
        .unwrap_or(false);
    if should_warn {
        tracing::warn!(
            model_id = %sanitize_terminal_text(model_id),
            "Unknown model ID has no built-in usage pricing; estimating $0.00 (add a [usage.pricing_overrides] entry to bill this model)"
        );
    }
}

// Standard Gemini 4 Live rates per million tokens.
// https://aistudio.google.com/docs/pricing#gemini-4-live (24 Dec 2026)
// Missing details are common in older ledgers. Conservatively apply the
// audio rate to only those tokens, and identify the approximation in the UI.
const LIVE_INPUT_TEXT: f64 = 0.75;
const LIVE_INPUT_VISUAL: f64 = 1.00;
const LIVE_INPUT_AUDIO: f64 = 3.00;
const LIVE_OUTPUT_TEXT: f64 = 4.50;
const LIVE_OUTPUT_AUDIO: f64 = 12.00;

fn live_cost(row: &ModelTokenUsage, details: LiveTokenBreakdown) -> (f64, bool) {
    let unknown_input = row.prompt_tokens.saturating_sub(details.input_count());
    let unknown_output = row.completion_tokens.saturating_sub(details.output_count());
    let cost = details.input_text as f64 * LIVE_INPUT_TEXT
        + details.input_visual as f64 * LIVE_INPUT_VISUAL
        + details.input_audio.saturating_add(unknown_input) as f64 * LIVE_INPUT_AUDIO
        + details.output_text as f64 * LIVE_OUTPUT_TEXT
        + details.output_audio.saturating_add(unknown_output) as f64 * LIVE_OUTPUT_AUDIO;
    (cost / 1_000_000.0, unknown_input > 0 || unknown_output > 0)
}

impl UsagePricing {
    fn use_live_rates(&self, id: &str) -> bool {
        strip_provider_prefix(&id.trim().to_ascii_lowercase()) == "gemini-4-live"
            && !self
                .pricing_overrides
                .keys()
                .any(|key| key.trim().eq_ignore_ascii_case(id.trim()))
    }

    /// Resolves cache-aware per-model pricing for `model_id`, returning `None` for unrecognized
    /// models instead of silently billing them at unrelated built-in rates.
    ///
    /// Lookup precedence:
    /// 1. Exact (case-insensitive) match in [`Self::pricing_overrides`]
    /// 2. Free local models (`local/*`, `ollama/*`) -> `Some($0.00)`
    /// 3. Strict exact/snapshot-family matches for Anthropic Claude 5.5, OpenAI GPT-6, and Gemini
    /// 4. Unrecognized model IDs log a deduplicated warning and return `None`
    pub fn try_pricing_for_model(&self, model_id: &str) -> Option<ModelPricing> {
        let trimmed = model_id.trim();
        if let Some((_, custom)) = self
            .pricing_overrides
            .iter()
            .find(|(k, _)| k.trim().eq_ignore_ascii_case(trimmed))
        {
            return Some(custom.clone());
        }

        let model_lower = trimmed.to_ascii_lowercase();
        if model_lower.starts_with("local/") || model_lower.starts_with("ollama/") {
            return Some(ModelPricing::default());
        }

        if matches_model_family(&model_lower, "claude-haiku-5-5") {
            return Some(ModelPricing {
                input_per_1m: 0.10,
                output_per_1m: 0.50,
                cache_read_per_1m: 0.01,
                cache_write_per_1m: 0.125,
                web_search_per_call_usd: 0.01,
                input_excludes_cache: true,
            });
        }
        if matches_model_family(&model_lower, "claude-sonnet-5-5") {
            return Some(ModelPricing {
                input_per_1m: 2.00,
                output_per_1m: 10.00,
                cache_read_per_1m: 0.10,
                cache_write_per_1m: 2.50,
                web_search_per_call_usd: 0.01,
                input_excludes_cache: true,
            });
        }
        if matches_model_family(&model_lower, "claude-opus-5-5") {
            return Some(ModelPricing {
                input_per_1m: 4.00,
                output_per_1m: 20.00,
                cache_read_per_1m: 0.20,
                cache_write_per_1m: 5.00,
                web_search_per_call_usd: 0.01,
                input_excludes_cache: true,
            });
        }

        if matches_model_family(&model_lower, "gpt-6-luna") {
            return Some(ModelPricing {
                input_per_1m: 0.10,
                output_per_1m: 0.50,
                cache_read_per_1m: 0.01,
                cache_write_per_1m: 0.125,
                web_search_per_call_usd: 0.01,
                input_excludes_cache: false,
            });
        }
        if matches_model_family(&model_lower, "gpt-6.1-terra") {
            return Some(ModelPricing {
                input_per_1m: 1.00,
                output_per_1m: 5.00,
                cache_read_per_1m: 0.05,
                cache_write_per_1m: 1.25,
                web_search_per_call_usd: 0.01,
                input_excludes_cache: false,
            });
        }
        if matches_model_family(&model_lower, "gpt-6.2-sol") {
            return Some(ModelPricing {
                input_per_1m: 2.00,
                output_per_1m: 10.00,
                cache_read_per_1m: 0.10,
                cache_write_per_1m: 2.50,
                web_search_per_call_usd: 0.01,
                input_excludes_cache: false,
            });
        }
        if matches_model_family(&model_lower, "gpt-6.2-astra") {
            return Some(ModelPricing {
                input_per_1m: 8.00,
                output_per_1m: 40.00,
                cache_read_per_1m: 0.40,
                cache_write_per_1m: 10.00,
                web_search_per_call_usd: 0.01,
                input_excludes_cache: false,
            });
        }

        let bare = strip_provider_prefix(&model_lower);
        if bare == "gemini-4-live" {
            return Some(ModelPricing {
                input_per_1m: LIVE_INPUT_AUDIO,
                output_per_1m: LIVE_OUTPUT_AUDIO,
                cache_read_per_1m: LIVE_INPUT_AUDIO,
                web_search_per_call_usd: sanitize_rate(self.web_search_per_call_usd),
                ..Default::default()
            });
        }
        if bare == "gemini-helium" {
            return Some(ModelPricing {
                input_per_1m: 1.50,
                output_per_1m: 7.50,
                cache_read_per_1m: 0.075,
                cache_write_per_1m: 0.0,
                web_search_per_call_usd: sanitize_rate(self.web_search_per_call_usd),
                input_excludes_cache: false,
            });
        }
        // Exact IDs matter. In particular a TTS, image or experimental model
        // cannot inherit a text model's rate by containing "flash" or "lite".
        let rates = match bare {
            "gemini-3.5-flash-lite" => Some((
                self.gemini_flash_lite_prompt_per_1m,
                self.gemini_flash_lite_completion_per_1m,
            )),
            "gemini-3.8-flash" => Some((
                self.gemini_flash_prompt_per_1m,
                self.gemini_flash_completion_per_1m,
            )),
            "gemini-decision-1" | "gemini-decision-2" => {
                Some((self.decision_prompt_per_1m, self.decision_completion_per_1m))
            }
            "gemini-2.5-flash-lite" => Some((0.10, 0.40)),
            "gemini-3.1-flash-lite" => Some((0.25, 1.50)),
            _ => None,
        };
        if let Some((input_rate, output_rate)) = rates {
            let clean_in = sanitize_rate(input_rate);
            return Some(ModelPricing {
                input_per_1m: clean_in,
                output_per_1m: sanitize_rate(output_rate),
                cache_read_per_1m: 0.10 * clean_in,
                cache_write_per_1m: 0.0,
                web_search_per_call_usd: if bare == "gemini-2.5-flash-lite" {
                    0.035
                } else {
                    sanitize_rate(self.web_search_per_call_usd)
                },
                input_excludes_cache: false,
            });
        }

        warn_unknown_model_pricing_once(trimmed);
        None
    }

    /// Resolves cache-aware per-model pricing for `model_id`, defaulting to `$0.00` for
    /// unrecognized models (see [`Self::try_pricing_for_model`] to detect unknown models).
    pub fn pricing_for_model(&self, model_id: &str) -> ModelPricing {
        self.try_pricing_for_model(model_id).unwrap_or_default()
    }

    /// Estimates total USD cost for a [`RawUsageSnapshot`] with cache-aware per-model pricing.
    pub fn estimate_cost_usd(&self, raw: &RawUsageSnapshot) -> f64 {
        self.estimate_with_note(raw).0
    }

    fn estimate_with_note(&self, raw: &RawUsageSnapshot) -> (f64, Option<CostNote>) {
        let mut total = 0.0_f64;
        let mut note = raw.missing_cloud_usage.then_some(CostNote::Partial);
        let mut saw_decision_model_tokens = false;
        let mut total_model_web_searches = 0u64;

        for entry in &raw.tokens_by_model {
            let model_lower = entry.model_id.to_ascii_lowercase();
            if model_lower.contains("decision")
                && (entry.prompt_tokens > 0
                    || entry.completion_tokens > 0
                    || entry.cache_read_tokens > 0
                    || entry.cache_creation_tokens > 0)
            {
                saw_decision_model_tokens = true;
            }

            let mp = self
                .try_pricing_for_model(&entry.model_id)
                .unwrap_or_else(|| {
                    note = Some(CostNote::Partial);
                    ModelPricing::default()
                });
            let cache_read = entry.cache_read_tokens.max(0) as u64;
            let cache_write = entry.cache_creation_tokens.max(0) as u64;
            let uncached_input = if mp.input_excludes_cache {
                entry.prompt_tokens
            } else {
                entry
                    .prompt_tokens
                    .saturating_sub(cache_read.saturating_add(cache_write))
            };

            let input_cost = (uncached_input as f64 / 1_000_000.0) * sanitize_rate(mp.input_per_1m);
            let cache_read_cost =
                (cache_read as f64 / 1_000_000.0) * sanitize_rate(mp.cache_read_per_1m);
            let cache_write_cost =
                (cache_write as f64 / 1_000_000.0) * sanitize_rate(mp.cache_write_per_1m);
            let output_cost =
                (entry.completion_tokens as f64 / 1_000_000.0) * sanitize_rate(mp.output_per_1m);
            if self.use_live_rates(&entry.model_id) {
                let (estimate, inferred) = live_cost(
                    entry,
                    raw.live_tokens
                        .get(&entry.model_id)
                        .copied()
                        .unwrap_or_default(),
                );
                total += estimate;
                if inferred && note.is_none() {
                    note = Some(CostNote::LiveAudioRate);
                }
            } else {
                total += input_cost + cache_read_cost + cache_write_cost + output_cost;
                if let Some(early) = raw.discounted_tokens.get(&entry.model_id) {
                    // Use the promotional rates only with the built-in tariff.
                    // Custom rates and exact overrides are already final.
                    if strip_provider_prefix(&model_lower) == "gemini-3.8-flash"
                        && self.gemini_flash_prompt_per_1m == 1.5
                        && self.gemini_flash_completion_per_1m == 7.5
                        && !self
                            .pricing_overrides
                            .keys()
                            .any(|key| key.trim().eq_ignore_ascii_case(entry.model_id.trim()))
                    {
                        let read = (early.cache_read_tokens.max(0) as u64).min(cache_read);
                        let input = early.prompt_tokens.saturating_sub(read).min(uncached_input);
                        let output = early.completion_tokens.min(entry.completion_tokens);
                        total -= (input as f64 * mp.input_per_1m
                            + read as f64 * mp.cache_read_per_1m
                            + output as f64 * mp.output_per_1m)
                            / 2_000_000.0;
                    }
                }
            }

            if entry.web_search_requests > 0 {
                total_model_web_searches =
                    total_model_web_searches.saturating_add(entry.web_search_requests);
                total +=
                    entry.web_search_requests as f64 * sanitize_rate(mp.web_search_per_call_usd);
            }
        }

        if raw.decision_calls > 0 && !raw.has_decision_tokens && !saw_decision_model_tokens {
            total += raw.decision_calls as f64 * sanitize_rate(self.decision_per_call_fallback_usd);
        }

        let unattributed_web_searches = raw
            .web_search_calls
            .saturating_sub(total_model_web_searches);
        if unattributed_web_searches > 0 {
            total += unattributed_web_searches as f64 * sanitize_rate(self.web_search_per_call_usd);
        }

        if raw.screen_inspect_calls > 0 && !raw.has_screen_inspect_tokens {
            total +=
                raw.screen_inspect_calls as f64 * sanitize_rate(self.screen_inspect_per_call_usd);
        }

        if !total.is_finite() {
            return (0.0, Some(CostNote::Partial));
        }
        (total.max(0.0), note)
    }
}

fn sanitize_rate(rate: f64) -> f64 {
    if rate.is_finite() && rate > 0.0 {
        rate
    } else {
        0.0
    }
}

/// Exact nearest-rank `p50` and `p95` latency summary for a pipeline stage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagePercentiles {
    pub count: u64,
    pub p50_ms: Option<i64>,
    pub p95_ms: Option<i64>,
}

/// Computes exact nearest-rank `p50` and `p95` percentiles from raw millisecond samples.
///
/// Negative values are ignored defensively so corrupted latency samples cannot skew percentiles.
pub fn compute_percentiles(samples: &[i64]) -> StagePercentiles {
    if samples.is_empty() {
        return StagePercentiles::default();
    }
    let mut cleaned: Vec<i64> = samples.iter().copied().filter(|&v| v >= 0).collect();
    if cleaned.is_empty() {
        return StagePercentiles::default();
    }
    let count = cleaned.len() as u64;
    let p50_ms = percentile(&mut cleaned, 50);
    let p95_ms = percentile(&mut cleaned, 95);
    StagePercentiles {
        count,
        p50_ms,
        p95_ms,
    }
}

/// Structured usage intelligence report for CLI, IPC, voice, and A2UI surfaces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UsageReport {
    pub window_label: String,
    pub window_days: Option<u32>,
    pub total_turns: u64,
    pub local_turns: u64,
    pub decision_turns: u64,
    pub cloud_turns: u64,
    pub error_turns: u64,
    #[serde(default)]
    pub cancelled_turns: u64,
    pub bad_feedback_turns: u64,
    #[serde(default)]
    pub barge_in_interrupted_turns: u64,
    pub local_pct: u8,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub decision_calls: u64,
    pub web_search_calls: u64,
    pub screen_inspect_calls: u64,
    #[serde(default)]
    pub crash_triage_calls: u64,
    pub est_cost_usd: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_note: Option<CostNote>,
    pub stage_asr: StagePercentiles,
    pub stage_route: StagePercentiles,
    pub stage_exec: StagePercentiles,
    pub stage_ttfa: StagePercentiles,
    pub stage_total: StagePercentiles,
    #[serde(default)]
    pub stage_decision: StagePercentiles,
    pub top_tools: Vec<(String, u64)>,
    #[serde(default)]
    pub tokens_by_model: Vec<ModelTokenUsage>,
    pub jobs_by_harness: Vec<HarnessUsageRow>,
    pub reflex_candidates: Vec<ReflexCandidate>,
}

/// Compact usage summary strip published in `ui_state.json` (matches `orca.presence` `Model.js`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct UiUsageSummary {
    pub today_turns: u64,
    pub today_local_pct: u8,
    pub today_est_cost_usd: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_note: Option<CostNote>,
    pub today_tokens: u64,
    pub active_timers: u32,
}

impl UiUsageSummary {
    /// Builds a [`UiUsageSummary`] from a `"Today"` [`UsageReport`] and live active timer count.
    pub fn from_today_report(report: &UsageReport, active_timers: u32) -> Self {
        let est = if report.est_cost_usd.is_finite() && report.est_cost_usd > 0.0 {
            (report.est_cost_usd * 10_000.0).round() / 10_000.0
        } else {
            0.0
        };
        Self {
            today_turns: report.total_turns,
            today_local_pct: report.local_pct,
            today_est_cost_usd: est,
            cost_note: report.cost_note,
            today_tokens: report
                .prompt_tokens
                .saturating_add(report.completion_tokens),
            active_timers,
        }
    }
}

/// Computes an RFC3339 UTC cutoff timestamp for a usage window (`None` = all time,
/// `Some(1)` = start of today UTC or rolling 24h when `rolling_day` is true).
///
/// Oversized `window_days` values that overflow `chrono::Duration` or `DateTime<Utc>` cleanly
/// fall back to `None` (all time) instead of panicking.
pub fn window_since_utc(window_days: Option<u32>, now: DateTime<Utc>) -> Option<String> {
    let days = window_days?;
    if days == 0 {
        return None;
    }
    if days == 1 {
        let start_of_day = Utc
            .with_ymd_and_hms(
                now.format("%Y").to_string().parse().unwrap_or(1970),
                now.format("%m").to_string().parse().unwrap_or(1),
                now.format("%d").to_string().parse().unwrap_or(1),
                0,
                0,
                0,
            )
            .single()
            .or_else(|| now.checked_sub_signed(Duration::days(1)))?;
        return Some(start_of_day.to_rfc3339());
    }
    Duration::try_days(i64::from(days))
        .and_then(|d| now.checked_sub_signed(d))
        .map(|dt| dt.to_rfc3339())
}

/// Returns the canonical human label for a window duration (`Some(1)` -> `"Today"`, etc.).
pub fn window_label_for_days(window_days: Option<u32>) -> String {
    match window_days {
        None | Some(0) => "All time".to_string(),
        Some(1) => "Today".to_string(),
        Some(days) => format!("{days} days"),
    }
}

/// Transforms a [`RawUsageSnapshot`] into a complete [`UsageReport`].
pub fn build_usage_report(
    raw: &RawUsageSnapshot,
    window_label: &str,
    window_days: Option<u32>,
    pricing: &UsagePricing,
) -> UsageReport {
    build_usage_report_with_privacy(raw, window_label, window_days, pricing, false)
}

/// Privacy-aware variant of [`build_usage_report`].
///
/// When `privacy_mode` is `true`, reflex promotion candidates are additionally filtered so only
/// safe, non-sensitive local routine-allowlisted tools can appear.
pub fn build_usage_report_with_privacy(
    raw: &RawUsageSnapshot,
    window_label: &str,
    window_days: Option<u32>,
    pricing: &UsagePricing,
    privacy_mode: bool,
) -> UsageReport {
    let local_pct = if raw.total_turns == 0 {
        0
    } else {
        ((raw.local_turns as f64 / raw.total_turns as f64) * 100.0)
            .round()
            .clamp(0.0, 100.0) as u8
    };

    let mut prompt_tokens = 0u64;
    let mut completion_tokens = 0u64;
    for row in &raw.tokens_by_model {
        prompt_tokens = prompt_tokens.saturating_add(row.prompt_tokens);
        completion_tokens = completion_tokens.saturating_add(row.completion_tokens);
    }

    let (est_cost_usd, cost_note) = pricing.estimate_with_note(raw);

    let mut top_tools = raw.tool_counts.clone();
    top_tools.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top_tools.truncate(MAX_REPORT_TOP_TOOLS);

    let mut reflex_candidates: Vec<ReflexCandidate> = if privacy_mode {
        raw.reflex_candidates
            .iter()
            .filter(|c| {
                c.top_tool.as_deref().is_some_and(|tool| {
                    let norm = tool.trim().to_ascii_lowercase();
                    crate::tool_policy::is_routine_tool_allowed(&norm)
                        && !crate::tool_policy::is_privacy_sensitive_tool_name(&norm)
                })
            })
            .cloned()
            .collect()
    } else {
        raw.reflex_candidates.clone()
    };
    reflex_candidates.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| b.avg_latency_ms.cmp(&a.avg_latency_ms))
            .then_with(|| a.phrase.cmp(&b.phrase))
    });
    reflex_candidates.truncate(MAX_REPORT_REFLEX_CANDIDATES);

    let label_trimmed = window_label.trim();
    let clean_label = if label_trimmed.is_empty() {
        window_label_for_days(window_days)
    } else {
        label_trimmed.to_string()
    };

    UsageReport {
        window_label: clean_label,
        window_days,
        total_turns: raw.total_turns,
        local_turns: raw.local_turns,
        decision_turns: raw.decision_turns,
        cloud_turns: raw.cloud_turns,
        error_turns: raw.error_turns,
        cancelled_turns: raw.cancelled_turns,
        bad_feedback_turns: raw.bad_feedback_turns,
        barge_in_interrupted_turns: raw.barge_in_interrupted_turns,
        local_pct,
        prompt_tokens,
        completion_tokens,
        decision_calls: raw.decision_calls,
        web_search_calls: raw.web_search_calls,
        screen_inspect_calls: raw.screen_inspect_calls,
        crash_triage_calls: raw.crash_triage_calls,
        est_cost_usd,
        cost_note,
        stage_asr: compute_percentiles(&raw.asr_ms),
        stage_route: compute_percentiles(&raw.route_ms),
        stage_exec: compute_percentiles(&raw.exec_ms),
        stage_ttfa: compute_percentiles(&raw.ttfa_ms),
        stage_total: compute_percentiles(&raw.total_ms),
        stage_decision: compute_percentiles(&raw.decision_ms),
        top_tools,
        tokens_by_model: raw.tokens_by_model.clone(),
        jobs_by_harness: raw.jobs_by_harness.clone(),
        reflex_candidates,
    }
}

/// Formats a crisp 1–2 sentence TTS-friendly spoken usage summary.
///
/// Example:
/// `"Today you've run 24 turns, 42 percent handled locally, using about 88 thousand tokens — roughly one cent."`
pub fn format_usage_spoken_summary(report: &UsageReport) -> String {
    let prefix = spoken_window_prefix(&report.window_label);
    if report.total_turns == 0 {
        return match report.window_label.trim().to_ascii_lowercase().as_str() {
            "today" => "You haven't run any Orca turns today yet.".to_string(),
            "all time" => "You haven't run any Orca turns yet.".to_string(),
            _ => format!("{prefix} you haven't run any Orca turns yet."),
        };
    }

    let turn_word = if report.total_turns == 1 {
        "turn"
    } else {
        "turns"
    };
    let total_tokens = report
        .prompt_tokens
        .saturating_add(report.completion_tokens);

    let first_sentence = if let Some(note) = report.cost_note {
        let amount = if report.est_cost_usd > 0.0 {
            format!(" I can account for {}.", format_usd(report.est_cost_usd))
        } else {
            String::new()
        };
        format!(
            "{prefix} you've run {} {turn_word}, {} percent handled locally. {}{amount}",
            report.total_turns,
            report.local_pct,
            note.explanation()
        )
    } else if total_tokens == 0 && report.est_cost_usd <= 0.0 {
        format!(
            "{prefix} you've run {} {turn_word}, {} percent handled locally, at no cloud cost.",
            report.total_turns, report.local_pct
        )
    } else {
        let token_phrase = spoken_tokens(total_tokens);
        let cost_phrase = spoken_cost(report.est_cost_usd);
        format!(
            "{prefix} you've run {} {turn_word}, {} percent handled locally, using {token_phrase} — {cost_phrase}.",
            report.total_turns, report.local_pct
        )
    };

    if let Some(ttfa) = report.stage_ttfa.p50_ms {
        let jobs_total: u64 = report.jobs_by_harness.iter().map(|j| j.total_jobs).sum();
        if jobs_total > 0 {
            let job_word = if jobs_total == 1 { "job" } else { "jobs" };
            return format!(
                "{first_sentence} Median response time is {ttfa} milliseconds, with {jobs_total} background {job_word}."
            );
        }
    }

    first_sentence
}

fn spoken_window_prefix(window_label: &str) -> String {
    let trimmed = window_label.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "today" => "Today".to_string(),
        "all time" => "All time,".to_string(),
        s if s.ends_with("days") || s.ends_with("day") => format!("Over the last {trimmed}"),
        "" => "So far".to_string(),
        _ => format!("For {trimmed}"),
    }
}

fn spoken_tokens(tokens: u64) -> String {
    if tokens == 0 {
        "no cloud tokens".to_string()
    } else if tokens < 1_000 {
        format!("{tokens} tokens")
    } else if tokens < 1_000_000 {
        let thousands = ((tokens as f64) / 1_000.0).round() as u64;
        format!("about {thousands} thousand tokens")
    } else {
        let millions = (tokens as f64) / 1_000_000.0;
        format!("about {millions:.1} million tokens")
    }
}

fn spoken_cost(cost_usd: f64) -> String {
    if !cost_usd.is_finite() || cost_usd <= 0.0 {
        return "at no cloud cost".to_string();
    }
    if cost_usd < 0.005 {
        return "less than a cent".to_string();
    }
    let cents = (cost_usd * 100.0).round() as u64;
    if cents == 1 {
        "roughly one cent".to_string()
    } else if cents < 100 {
        format!("roughly {cents} cents")
    } else {
        format!("about ${cost_usd:.2}")
    }
}

/// Strips ANSI CSI (`\x1b[...`), OSC (`\x1b]...(\x07|\x1b\\)`), DCS/SOS/PM/APC, 2-byte/multi-byte
/// ESC sequences, 8-bit C1 controls (`\u{80}..=\u{9f}`, including C1 CSI `\u{9b}` / OSC `\u{9d}`),
/// C0 controls (`\x00..=\x1f`, `\x7f`), and Unicode bidi override/isolate characters, collapsing
/// newlines/tabs/whitespace into single spaces safe for terminal output.
pub fn sanitize_terminal_text(raw: &str) -> String {
    let mut stripped = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                // CSI sequence: ESC [ <param/intermediate>* <final 0x40..=0x7E>
                Some('[') => {
                    chars.next();
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                // OSC / DCS / SOS / PM / APC string-terminated sequence:
                // ESC (] | P | X | ^ | _) ... (BEL | ST = ESC \ | 8-bit ST = U+009C)
                Some(']' | 'P' | 'X' | '^' | '_') => {
                    chars.next();
                    while let Some(c) = chars.next() {
                        if c == '\x07' || c == '\u{009C}' {
                            break;
                        }
                        if c == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                // Multi-byte ESC intermediate sequence (e.g. ESC ( B)
                Some(c) if (' '..='/').contains(&c) => {
                    chars.next();
                    for n in chars.by_ref() {
                        if ('0'..='~').contains(&n) {
                            break;
                        }
                    }
                }
                // 2-byte ESC sequence (e.g. ESC c, ESC 7, ESC M)
                Some(_) => {
                    chars.next();
                }
                None => {}
            }
            continue;
        }
        // 8-bit C1 CSI (U+009B)
        if ch == '\u{009B}' {
            for c in chars.by_ref() {
                if ('@'..='~').contains(&c) {
                    break;
                }
            }
            continue;
        }
        // 8-bit C1 DCS (U+0090), SOS (U+0098), OSC (U+009D), PM (U+009E), APC (U+009F)
        if matches!(
            ch,
            '\u{0090}' | '\u{0098}' | '\u{009D}' | '\u{009E}' | '\u{009F}'
        ) {
            while let Some(c) = chars.next() {
                if c == '\x07' || c == '\u{009C}' {
                    break;
                }
                if c == '\x1b' && chars.peek() == Some(&'\\') {
                    chars.next();
                    break;
                }
            }
            continue;
        }
        match ch {
            '\n' | '\r' | '\t' | '\u{0085}' | '\u{2028}' | '\u{2029}' => stripped.push(' '),
            c if c.is_control() => {}
            '\u{061C}'
            | '\u{200E}'
            | '\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}' => {}
            c => stripped.push(c),
        }
    }
    stripped.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Formats an aligned, human-readable terminal table for `orca-ctl usage`.
pub fn format_usage_cli_table(report: &UsageReport) -> String {
    let mut out = String::new();
    let total_tokens = report
        .prompt_tokens
        .saturating_add(report.completion_tokens);
    let clean_window = {
        let s = sanitize_terminal_text(&report.window_label);
        if s.is_empty() {
            window_label_for_days(report.window_days)
        } else {
            s
        }
    };

    out.push_str(&format!("Orca Usage Report ({clean_window})\n"));
    out.push_str("============================================================\n");
    out.push_str(&format!(
        "{:<22} {:>10}   {:<20} {:>7}%\n",
        "Total turns:", report.total_turns, "Local hit rate:", report.local_pct
    ));
    out.push_str(&format!(
        "{:<22} {:>10}   {:<20} {:>8}\n",
        "Local:", report.local_turns, "Decisions (T0.5):", report.decision_turns
    ));
    out.push_str(&format!(
        "{:<22} {:>10}   {:<20} {:>8}\n",
        "Cloud:",
        report.cloud_turns,
        "Errors / Bad:",
        format!("{}/{}", report.error_turns, report.bad_feedback_turns)
    ));
    out.push_str("------------------------------------------------------------\n");
    out.push_str(&format!(
        "{:<22} {:>10}   {:<20} {:>8}\n",
        "Prompt tokens:",
        format_compact_count(report.prompt_tokens),
        "Completion tokens:",
        format_compact_count(report.completion_tokens)
    ));
    out.push_str(&format!(
        "{:<22} {:>10}   {:<20} {:>8}\n",
        "Total tokens:",
        format_compact_count(total_tokens),
        "Est. cost (USD):",
        if report.cost_note.is_some() && report.est_cost_usd == 0.0 {
            "Unknown".to_string()
        } else {
            format_usd(report.est_cost_usd)
        }
    ));
    if let Some(note) = report.cost_note {
        out.push_str(note.explanation());
        out.push('\n');
    }
    out.push_str(&format!(
        "{:<22} {:>10}   {:<20} {:>8}\n",
        "Decision API calls:",
        report.decision_calls,
        "Search / Vision:",
        format!(
            "{}/{}",
            report.web_search_calls, report.screen_inspect_calls
        )
    ));

    out.push_str("------------------------------------------------------------\n");
    out.push_str(&format!(
        "{:<14} {:>8} {:>12} {:>12}\n",
        "Stage", "Samples", "p50", "p95"
    ));
    let mut stages: Vec<(&str, StagePercentiles)> = vec![
        ("ASR", report.stage_asr),
        ("Route", report.stage_route),
        ("Exec", report.stage_exec),
        ("TTFA", report.stage_ttfa),
        ("Total", report.stage_total),
    ];
    if report.stage_decision.count > 0 {
        stages.push(("Decision", report.stage_decision));
    }
    for (name, st) in stages {
        out.push_str(&format!(
            "{:<14} {:>8} {:>12} {:>12}\n",
            name,
            st.count,
            fmt_opt_ms(st.p50_ms),
            fmt_opt_ms(st.p95_ms)
        ));
    }

    if !report.top_tools.is_empty() {
        out.push_str("------------------------------------------------------------\n");
        out.push_str("Top Tools:\n");
        for (tool, count) in &report.top_tools {
            let clean_tool = {
                let s = sanitize_terminal_text(tool);
                if s.is_empty() {
                    "-".to_string()
                } else {
                    s
                }
            };
            out.push_str(&format!("  {:<32} {:>8}\n", clean_tool, count));
        }
    }

    if !report.jobs_by_harness.is_empty() {
        out.push_str("------------------------------------------------------------\n");
        out.push_str(&format!(
            "{:<12} {:>8} {:>10} {:>8} {:>12}\n",
            "Harness", "Jobs", "Completed", "Failed", "Duration"
        ));
        for row in &report.jobs_by_harness {
            let clean_harness = {
                let s = sanitize_terminal_text(&row.harness);
                if s.is_empty() {
                    "unknown".to_string()
                } else {
                    s
                }
            };
            out.push_str(&format!(
                "{:<12} {:>8} {:>10} {:>8} {:>12}\n",
                clean_harness,
                row.total_jobs,
                row.completed_jobs,
                row.failed_jobs,
                format_duration_ms(row.total_duration_ms)
            ));
        }
    }

    if !report.reflex_candidates.is_empty() {
        out.push_str("------------------------------------------------------------\n");
        out.push_str("Reflex Promotion Candidates (>= 3 cloud runs):\n");
        for cand in &report.reflex_candidates {
            let clean_phrase = sanitize_terminal_text(&cand.phrase);
            let clean_tool = cand
                .top_tool
                .as_deref()
                .map(sanitize_terminal_text)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "-".to_string());
            out.push_str(&format!(
                "  \"{}\"  ({}x, avg {} ms, tool: {})\n",
                clean_phrase, cand.count, cand.avg_latency_ms, clean_tool
            ));
        }
    }

    out
}

fn fmt_opt_ms(val: Option<i64>) -> String {
    match val {
        Some(ms) => format!("{ms} ms"),
        None => "-".to_string(),
    }
}

fn format_usd(cost: f64) -> String {
    if !cost.is_finite() || cost <= 0.0 {
        "$0.00".to_string()
    } else if cost < 0.01 {
        format!("${cost:.4}")
    } else {
        format!("${cost:.2}")
    }
}

fn format_compact_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 10_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn format_duration_ms(ms: i64) -> String {
    if ms <= 0 {
        return "0s".to_string();
    }
    let secs = ms / 1000;
    if secs < 60 {
        format!("{secs}s")
    } else {
        let mins = secs / 60;
        let rem = secs % 60;
        format!("{mins}m {rem}s")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_raw_snapshot() -> RawUsageSnapshot {
        RawUsageSnapshot {
            total_turns: 24,
            live_tokens: Default::default(),
            discounted_tokens: Default::default(),
            missing_cloud_usage: false,
            local_turns: 10,
            decision_turns: 4,
            cloud_turns: 9,
            error_turns: 1,
            cancelled_turns: 0,
            bad_feedback_turns: 1,
            barge_in_interrupted_turns: 2,
            tokens_by_model: vec![ModelTokenUsage {
                model_id: "gemini-3.5-flash-lite".to_string(),
                prompt_tokens: 70_000,
                completion_tokens: 18_000,
                ..Default::default()
            }],
            decision_calls: 6,
            web_search_calls: 0,
            screen_inspect_calls: 0,
            crash_triage_calls: 0,
            has_decision_tokens: false,
            has_screen_inspect_tokens: false,
            asr_ms: vec![210, 250, 290, 310, 480],
            route_ms: vec![1, 2, 3, 240, 380],
            exec_ms: vec![8, 12, 15, 25, 95],
            ttfa_ms: vec![110, 140, 260, 420, 610],
            total_ms: vec![340, 420, 690, 980, 1540],
            decision_ms: vec![160, 190, 230],
            tool_counts: vec![
                ("volume_adjust".to_string(), 7),
                ("workspace_switch".to_string(), 5),
                ("web_search".to_string(), 2),
            ],
            jobs_by_harness: vec![HarnessUsageRow {
                harness: "agy".to_string(),
                total_jobs: 3,
                completed_jobs: 2,
                failed_jobs: 1,
                cancelled_jobs: 0,
                active_jobs: 0,
                total_duration_ms: 95_000,
            }],
            reflex_candidates: vec![ReflexCandidate {
                phrase: "open github notifications".to_string(),
                count: 4,
                avg_latency_ms: 720,
                top_tool: Some("open_url".to_string()),
            }],
        }
    }

    #[test]
    fn compute_percentiles_handles_empty_single_exact_and_negative_samples() {
        assert_eq!(compute_percentiles(&[]), StagePercentiles::default());
        assert_eq!(compute_percentiles(&[-5, -1]), StagePercentiles::default());

        let single = compute_percentiles(&[125]);
        assert_eq!(
            single,
            StagePercentiles {
                count: 1,
                p50_ms: Some(125),
                p95_ms: Some(125),
            }
        );

        let samples: Vec<i64> = (1..=100).collect();
        let pct = compute_percentiles(&samples);
        assert_eq!(pct.count, 100);
        assert_eq!(pct.p50_ms, Some(50));
        assert_eq!(pct.p95_ms, Some(95));

        let with_neg = compute_percentiles(&[-10, 100, 200, 300, 400]);
        assert_eq!(with_neg.count, 4);
        assert_eq!(with_neg.p50_ms, Some(200));
        assert_eq!(with_neg.p95_ms, Some(400));
    }

    #[test]
    fn standard_text_prices_and_uncounted_cloud_calls_are_distinguished() {
        let pricing = UsagePricing::default();
        let mut raw = RawUsageSnapshot {
            total_turns: 1,
            cloud_turns: 1,
            tokens_by_model: vec![ModelTokenUsage {
                model_id: "gemini-3.5-flash-lite".into(),
                prompt_tokens: 650148,
                cache_read_tokens: 399950,
                completion_tokens: 1053,
                ..Default::default()
            }],
            ..Default::default()
        };
        assert!((pricing.estimate_cost_usd(&raw) - 0.0896904).abs() < 1e-12);
        raw.tokens_by_model.clear();
        raw.missing_cloud_usage = true;
        let report = build_usage_report(&raw, "Today", Some(1), &pricing);
        assert_eq!(report.cost_note, Some(CostNote::Partial));
        assert!(format_usage_cli_table(&report).contains("Unknown"));
        assert!(format_usage_spoken_summary(&report).contains("incomplete"));
    }

    #[test]
    fn pricing_estimates_flash_lite_flash_decision_search_and_vision_deterministically() {
        let pricing = UsagePricing::default();
        let raw = RawUsageSnapshot {
            tokens_by_model: vec![
                ModelTokenUsage {
                    model_id: "gemini-3.5-flash-lite".to_string(),
                    prompt_tokens: 1_000_000,
                    completion_tokens: 500_000,
                    ..Default::default()
                },
                ModelTokenUsage {
                    model_id: "gemini-3.8-flash".to_string(),
                    prompt_tokens: 1_000_000,
                    completion_tokens: 100_000,
                    ..Default::default()
                },
            ],
            decision_calls: 10,
            web_search_calls: 2,
            screen_inspect_calls: 1,
            ..Default::default()
        };

        // Flash-Lite: 0.30 + 1.25 = 1.55
        // Flash (standard): 1.50 + 0.75 = 2.25
        // Decisions fallback (no decision model tokens): 10 * 0.00005 = 0.0005
        // Search: 2 * 0.014 = 0.028
        // Vision: 1 * 0.0004 = 0.0004
        // Total = 3.8289
        let est = pricing.estimate_cost_usd(&raw);
        assert!((est - 3.8289).abs() < 1e-9, "got {est}");

        // If decision model tokens ARE present, fallback per-call charge is not double-applied.
        let mut raw_with_dec = raw.clone();
        raw_with_dec.has_decision_tokens = true;
        raw_with_dec.tokens_by_model.push(ModelTokenUsage {
            model_id: "gemini-decision-1".to_string(),
            prompt_tokens: 100_000,
            completion_tokens: 10_000,
            ..Default::default()
        });
        let est_dec = pricing.estimate_cost_usd(&raw_with_dec);
        // 1.55 + 2.25 + 0.01 + 0.028 + 0.0004 = 3.8384
        assert!((est_dec - 3.8384).abs() < 1e-9, "got {est_dec}");

        // Custom Gemini decision model name (without "decision" substring) + recorded screen_inspect
        // tokens must suppress BOTH per-call fallback surcharges cleanly.
        let custom = RawUsageSnapshot {
            tokens_by_model: vec![ModelTokenUsage {
                model_id: "gemini-custom-fast-gate-v2".to_string(),
                prompt_tokens: 1_000_000,
                completion_tokens: 0,
                ..Default::default()
            }],
            decision_calls: 10,
            screen_inspect_calls: 5,
            has_decision_tokens: true,
            has_screen_inspect_tokens: true,
            ..Default::default()
        };
        let est_custom = pricing.estimate_cost_usd(&custom);
        // A custom model requires an explicit tariff. Neither fallback applies.
        assert_eq!(est_custom, 0.);
        assert_eq!(
            pricing.estimate_with_note(&custom).1,
            Some(CostNote::Partial)
        );
    }

    #[test]
    fn build_report_ui_summary_spoken_and_cli_table_match_contract() {
        let raw = sample_raw_snapshot();
        let report = build_usage_report(&raw, "Today", Some(1), &UsagePricing::default());

        assert_eq!(report.window_label, "Today");
        assert_eq!(report.window_days, Some(1));
        assert_eq!(report.total_turns, 24);
        assert_eq!(report.local_turns, 10);
        assert_eq!(report.decision_turns, 4);
        assert_eq!(report.cloud_turns, 9);
        assert_eq!(report.error_turns, 1);
        assert_eq!(report.bad_feedback_turns, 1);
        assert_eq!(report.local_pct, 42);
        assert_eq!(report.prompt_tokens, 70_000);
        assert_eq!(report.completion_tokens, 18_000);
        assert_eq!(report.decision_calls, 6);
        assert_eq!(report.stage_ttfa.p50_ms, Some(260));
        assert_eq!(report.stage_ttfa.p95_ms, Some(610));
        assert_eq!(report.top_tools[0], ("volume_adjust".to_string(), 7));
        assert_eq!(report.jobs_by_harness.len(), 1);
        assert_eq!(report.reflex_candidates.len(), 1);

        // Spoken summary is crisp, 1-2 sentences, with natural numbers & cost.
        let spoken = format_usage_spoken_summary(&report);
        assert!(
            spoken.contains("Today you've run 24 turns, 42 percent handled locally"),
            "unexpected spoken summary: {spoken}"
        );
        assert!(
            spoken.contains("about 88 thousand tokens"),
            "unexpected spoken tokens: {spoken}"
        );
        assert!(
            spoken.contains("roughly 7 cents"),
            "unexpected spoken cost: {spoken}"
        );

        // UiUsageSummary matches shell-plugin wire schema.
        let ui = UiUsageSummary::from_today_report(&report, 2);
        assert_eq!(ui.today_turns, 24);
        assert_eq!(ui.today_local_pct, 42);
        assert_eq!(ui.today_tokens, 88_000);
        assert_eq!(ui.active_timers, 2);
        let serialized = serde_json::to_value(ui).unwrap();
        assert_eq!(serialized["today_turns"], 24);
        assert_eq!(serialized["today_local_pct"], 42);
        assert_eq!(serialized["today_tokens"], 88_000);
        assert_eq!(serialized["active_timers"], 2);
        assert!(serialized["today_est_cost_usd"].as_f64().unwrap() > 0.01);

        // CLI table includes all key sections cleanly.
        let table = format_usage_cli_table(&report);
        assert!(table.contains("Orca Usage Report (Today)"));
        assert!(table.contains("Local hit rate:"));
        assert!(table.contains("42%"));
        assert!(table.contains("TTFA"));
        assert!(table.contains("260 ms"));
        assert!(table.contains("volume_adjust"));
        assert!(table.contains("agy"));
        assert!(table.contains("open github notifications"));
    }

    #[test]
    fn spoken_summary_handles_empty_zero_cost_and_large_windows() {
        let empty = build_usage_report(
            &RawUsageSnapshot::default(),
            "Today",
            Some(1),
            &UsagePricing::default(),
        );
        assert_eq!(
            format_usage_spoken_summary(&empty),
            "You haven't run any Orca turns today yet."
        );

        let local_only = RawUsageSnapshot {
            total_turns: 1,
            local_turns: 1,
            ..Default::default()
        };
        let local_report =
            build_usage_report(&local_only, "7 days", Some(7), &UsagePricing::default());
        assert_eq!(
            format_usage_spoken_summary(&local_report),
            "Over the last 7 days you've run 1 turn, 100 percent handled locally, at no cloud cost."
        );

        let big = RawUsageSnapshot {
            total_turns: 120,
            local_turns: 60,
            cloud_turns: 60,
            tokens_by_model: vec![ModelTokenUsage {
                model_id: "gemini-3.8-flash".to_string(),
                prompt_tokens: 1_500_000,
                completion_tokens: 400_000,
                ..Default::default()
            }],
            ..Default::default()
        };
        let big_report = build_usage_report(&big, "30 days", Some(30), &UsagePricing::default());
        let spoken_big = format_usage_spoken_summary(&big_report);
        assert!(spoken_big.contains("Over the last 30 days you've run 120 turns"));
        assert!(spoken_big.contains("about 1.9 million tokens"));
        assert!(spoken_big.contains("about $5.25"));
    }

    #[test]
    fn window_since_utc_computes_today_and_multi_day_cutoffs() {
        let now = DateTime::parse_from_rfc3339("2026-11-29T15:30:00Z")
            .unwrap()
            .with_timezone(&Utc);
        assert_eq!(window_since_utc(None, now), None);
        assert_eq!(window_since_utc(Some(0), now), None);
        assert_eq!(
            window_since_utc(Some(1), now).as_deref(),
            Some("2026-11-29T00:00:00+00:00")
        );
        assert_eq!(
            window_since_utc(Some(7), now).as_deref(),
            Some("2026-11-22T15:30:00+00:00")
        );
        // Oversized window_days must never panic on chrono Duration / DateTime underflow.
        assert_eq!(window_since_utc(Some(u32::MAX), now), None);
        assert_eq!(window_since_utc(Some(200_000_000), now), None);
    }

    #[test]
    fn m56_sanitize_terminal_text_and_cli_table_strip_ansi_osc_c1_and_bidi() {
        assert_eq!(sanitize_terminal_text("\x1b[31mRED\x1b[0m"), "RED");
        assert_eq!(sanitize_terminal_text("\x1b]0;pwn\x07safe"), "safe");
        assert_eq!(
            sanitize_terminal_text("before\x1b]52;c;ZGF0YQ==\x1b\\after"),
            "beforeafter"
        );
        assert_eq!(
            sanitize_terminal_text("\u{009B}31mC1\u{009B}0m \u{009D}0;pwn\u{009C}ok"),
            "C1 ok"
        );
        assert_eq!(
            sanitize_terminal_text("\x1bcreset\x00\x07\x7f\u{202E}line1\n\tline2"),
            "resetline1 line2"
        );

        let mut raw = sample_raw_snapshot();
        raw.tool_counts = vec![("\x1b[31mRED_TOOL\x1b[0m\nnext".to_string(), 5)];
        raw.jobs_by_harness = vec![HarnessUsageRow {
            harness: "\x1b]0;pwn\x07agy".to_string(),
            total_jobs: 1,
            completed_jobs: 1,
            failed_jobs: 0,
            cancelled_jobs: 0,
            active_jobs: 0,
            total_duration_ms: 5_000,
        }];
        raw.reflex_candidates = vec![ReflexCandidate {
            phrase: "\x1b[31mRED\x1b[0m \x1b]0;pwn\x07open\u{202E} app\nnow".to_string(),
            count: 4,
            avg_latency_ms: 420,
            top_tool: Some("\x1b[32mlaunch_app\x1b[0m".to_string()),
        }];
        let report = build_usage_report(
            &raw,
            "\x1b[31mToday\x1b[0m\x1b]0;pwn\x07",
            Some(1),
            &UsagePricing::default(),
        );
        let table = format_usage_cli_table(&report);
        assert!(!table.contains('\x1b'), "ESC leaked into table: {table:?}");
        assert!(!table.contains('\x07'), "BEL leaked into table: {table:?}");
        assert!(
            !table.contains('\u{202E}'),
            "bidi leaked into table: {table:?}"
        );
        assert!(
            !table.contains("pwn"),
            "OSC payload leaked into table: {table:?}"
        );
        assert!(table.contains("Orca Usage Report (Today)"));
        assert!(table.contains("RED_TOOL next"));
        assert!(table.contains("agy"));
        assert!(table.contains("\"RED open app now\""));
        assert!(table.contains("tool: launch_app"));
    }

    #[test]
    fn m56_build_usage_report_with_privacy_filters_non_routine_and_zero_tool_reflex_candidates() {
        let mut raw = sample_raw_snapshot();
        raw.reflex_candidates = vec![
            ReflexCandidate {
                phrase: "private zero tool chat".to_string(),
                count: 5,
                avg_latency_ms: 500,
                top_tool: None,
            },
            ReflexCandidate {
                phrase: "set pasta timer".to_string(),
                count: 4,
                avg_latency_ms: 500,
                top_tool: Some("timer_set".to_string()),
            },
            ReflexCandidate {
                phrase: "connect headphones".to_string(),
                count: 4,
                avg_latency_ms: 500,
                top_tool: Some("bluetooth_control".to_string()),
            },
            ReflexCandidate {
                phrase: "open spotify".to_string(),
                count: 3,
                avg_latency_ms: 400,
                top_tool: Some("launch_app".to_string()),
            },
        ];

        let priv_report =
            build_usage_report_with_privacy(&raw, "Today", Some(1), &UsagePricing::default(), true);
        assert_eq!(priv_report.reflex_candidates.len(), 1);
        assert_eq!(priv_report.reflex_candidates[0].phrase, "open spotify");
    }

    #[test]
    fn anthropic_claude_5_5_cache_aware_and_web_search_pricing() {
        let pricing = UsagePricing::default();

        // Haiku 5.5: $0.10 in, $0.50 out, $0.01 cache read (0.10x), $0.125 cache write (1.25x),
        // $0.01/search, input_excludes_cache = true.
        let haiku_rates = pricing.pricing_for_model("claude-haiku-5-5");
        assert!(haiku_rates.input_excludes_cache);
        assert!((haiku_rates.input_per_1m - 0.10).abs() < 1e-12);
        assert!((haiku_rates.output_per_1m - 0.50).abs() < 1e-12);
        assert!((haiku_rates.cache_read_per_1m - 0.01).abs() < 1e-12);
        assert!((haiku_rates.cache_write_per_1m - 0.125).abs() < 1e-12);
        assert!((haiku_rates.web_search_per_call_usd - 0.01).abs() < 1e-12);

        let haiku_snap = RawUsageSnapshot {
            tokens_by_model: vec![ModelTokenUsage {
                model_id: "claude-haiku-5-5".to_string(),
                prompt_tokens: 100_000,
                completion_tokens: 50_000,
                cache_read_tokens: 800_000,
                cache_creation_tokens: 200_000,
                web_search_requests: 2,
            }],
            web_search_calls: 2,
            ..Default::default()
        };
        // Uncached input (NOT reduced by cache!): 0.1 * 0.10 = 0.010
        // Cache read (0.10x): 0.8 * 0.01 = 0.008
        // Cache write (1.25x): 0.2 * 0.125 = 0.025
        // Output: 0.05 * 0.50 = 0.025
        // Web search: 2 * 0.01 = 0.020 (NOT double-counted against raw.web_search_calls)
        // Total = 0.088
        let haiku_cost = pricing.estimate_cost_usd(&haiku_snap);
        assert!((haiku_cost - 0.088).abs() < 1e-9, "got {haiku_cost}");

        // Sonnet 5.5: $2.00 in, $10.00 out, $0.10 cache read (0.05x!), $2.50 cache write (1.25x).
        let sonnet_snap = RawUsageSnapshot {
            tokens_by_model: vec![ModelTokenUsage {
                model_id: "claude-sonnet-5-5-20261101".to_string(),
                prompt_tokens: 100_000,
                completion_tokens: 100_000,
                cache_read_tokens: 1_000_000,
                cache_creation_tokens: 100_000,
                web_search_requests: 1,
            }],
            web_search_calls: 1,
            ..Default::default()
        };
        // 0.20 + 0.10 (0.05x!) + 0.25 + 1.00 + 0.01 = 1.56
        let sonnet_cost = pricing.estimate_cost_usd(&sonnet_snap);
        assert!((sonnet_cost - 1.56).abs() < 1e-9, "got {sonnet_cost}");

        // Opus 5.5: $4.00 in, $20.00 out, $0.20 cache read (0.05x!), $5.00 cache write (1.25x).
        let opus_snap = RawUsageSnapshot {
            tokens_by_model: vec![ModelTokenUsage {
                model_id: "claude-opus-5-5".to_string(),
                prompt_tokens: 250_000,
                completion_tokens: 50_000,
                cache_read_tokens: 1_000_000,
                cache_creation_tokens: 200_000,
                web_search_requests: 0,
            }],
            ..Default::default()
        };
        // 1.00 + 0.20 (0.05x!) + 1.00 + 1.00 = 3.20
        let opus_cost = pricing.estimate_cost_usd(&opus_snap);
        assert!((opus_cost - 3.20).abs() < 1e-9, "got {opus_cost}");
    }

    #[test]
    fn openai_gpt_6_family_cache_inclusive_pricing() {
        let pricing = UsagePricing::default();

        // gpt-6-luna: $0.10 in, $0.50 out, $0.01 cache read (0.10x), $0.125 cache write,
        // input_excludes_cache = false -> uncached = (prompt - cache_read - cache_write).max(0).
        let luna_snap = RawUsageSnapshot {
            tokens_by_model: vec![ModelTokenUsage {
                model_id: "gpt-6-luna".to_string(),
                prompt_tokens: 1_000_000,
                completion_tokens: 200_000,
                cache_read_tokens: 700_000,
                cache_creation_tokens: 100_000,
                web_search_requests: 1,
            }],
            web_search_calls: 1,
            ..Default::default()
        };
        // Uncached = 1_000_000 - 700_000 - 100_000 = 200_000 -> 0.2 * 0.10 = 0.020
        // Cache read = 0.7 * 0.01 = 0.007
        // Cache write = 0.1 * 0.125 = 0.0125
        // Output = 0.2 * 0.50 = 0.100
        // Web search = 0.010
        // Total = 0.1495
        let luna_cost = pricing.estimate_cost_usd(&luna_snap);
        assert!((luna_cost - 0.1495).abs() < 1e-9, "got {luna_cost}");

        // gpt-6.1-terra: $1.00 in, $5.00 out, $0.05 cache read (0.05x!), $1.25 cache write.
        let terra_snap = RawUsageSnapshot {
            tokens_by_model: vec![ModelTokenUsage {
                model_id: "gpt-6.1-terra".to_string(),
                prompt_tokens: 1_000_000,
                completion_tokens: 100_000,
                cache_read_tokens: 800_000,
                cache_creation_tokens: 0,
                web_search_requests: 0,
            }],
            ..Default::default()
        };
        // Uncached = 200_000 -> 0.20; cache read = 0.8 * 0.05 = 0.04; output = 0.50 -> 0.74
        let terra_cost = pricing.estimate_cost_usd(&terra_snap);
        assert!((terra_cost - 0.74).abs() < 1e-9, "got {terra_cost}");

        // gpt-6.2-sol: $2.00 in, $10.00 out, $0.10 cache read (0.05x!), $2.50 cache write.
        let sol_snap = RawUsageSnapshot {
            tokens_by_model: vec![ModelTokenUsage {
                model_id: "gpt-6.2-sol".to_string(),
                prompt_tokens: 1_000_000,
                completion_tokens: 100_000,
                cache_read_tokens: 600_000,
                cache_creation_tokens: 200_000,
                web_search_requests: 2,
            }],
            web_search_calls: 2,
            ..Default::default()
        };
        // Uncached = 200_000 -> 0.40; read = 0.6 * 0.10 = 0.06; write = 0.2 * 2.50 = 0.50;
        // output = 1.00; web search = 0.02 -> 1.98
        let sol_cost = pricing.estimate_cost_usd(&sol_snap);
        assert!((sol_cost - 1.98).abs() < 1e-9, "got {sol_cost}");

        // gpt-6.2-astra: $8.00 in, $40.00 out, $0.40 cache read (0.05x!), $10.00 cache write.
        let astra_snap = RawUsageSnapshot {
            tokens_by_model: vec![ModelTokenUsage {
                model_id: "gpt-6.2-astra".to_string(),
                prompt_tokens: 1_000_000,
                completion_tokens: 100_000,
                cache_read_tokens: 1_200_000, // defensively clamped so uncached == 0
                cache_creation_tokens: 0,
                web_search_requests: 0,
            }],
            ..Default::default()
        };
        // Uncached = 0; read = 1.2 * 0.40 = 0.48; output = 4.00 -> 4.48
        let astra_cost = pricing.estimate_cost_usd(&astra_snap);
        assert!((astra_cost - 4.48).abs() < 1e-9, "got {astra_cost}");
    }

    #[test]
    fn gemini_implicit_cache_discount_and_mixed_provider_web_search_dedup() {
        let pricing = UsagePricing::default();

        // Gemini implicit cache hit: (prompt - cache_read).max(0) * rate_in + cache_read * 0.10 * rate_in.
        let gemini_cached = RawUsageSnapshot {
            tokens_by_model: vec![ModelTokenUsage {
                model_id: "gemini-3.5-flash-lite".to_string(),
                prompt_tokens: 1_000_000,
                completion_tokens: 100_000,
                cache_read_tokens: 600_000,
                cache_creation_tokens: 0,
                web_search_requests: 0,
            }],
            ..Default::default()
        };
        // Uncached: 0.4 * 0.30 = 0.120
        // Cache read: 0.6 * 0.03 = 0.018
        // Output: 0.1 * 2.50 = 0.250
        // Total = 0.388
        let est = pricing.estimate_cost_usd(&gemini_cached);
        assert!((est - 0.388).abs() < 1e-9, "got {est}");

        // Mixed window: 2 Anthropic native searches ($0.01 each) + 1 Gemini search ($0.014).
        let mixed = RawUsageSnapshot {
            tokens_by_model: vec![
                ModelTokenUsage {
                    model_id: "claude-haiku-5-5".to_string(),
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    cache_read_tokens: 0,
                    cache_creation_tokens: 0,
                    web_search_requests: 2,
                },
                ModelTokenUsage {
                    model_id: "gemini-3.5-flash-lite".to_string(),
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    cache_read_tokens: 0,
                    cache_creation_tokens: 0,
                    web_search_requests: 0,
                },
            ],
            web_search_calls: 3,
            ..Default::default()
        };
        let mixed_cost = pricing.estimate_cost_usd(&mixed);
        assert!((mixed_cost - 0.034).abs() < 1e-9, "got {mixed_cost}");
    }

    #[test]
    fn pricing_overrides_and_local_zero_cost_models() {
        let mut pricing = UsagePricing::default();

        let helium = pricing
            .try_pricing_for_model("models/gemini-helium")
            .unwrap();
        assert_eq!(helium.input_per_1m, 1.5);
        assert_eq!(helium.output_per_1m, 7.5);
        assert_eq!(helium.cache_read_per_1m, 0.075);

        // Local & Ollama models must always bill $0.00 (even if name contains "sol" or "lite"!).
        for local_model in ["local/llama-3.3-8b", "ollama/qwen3:8b", "ollama/solar-lite"] {
            let snap = RawUsageSnapshot {
                tokens_by_model: vec![ModelTokenUsage {
                    model_id: local_model.to_string(),
                    prompt_tokens: 5_000_000,
                    completion_tokens: 1_000_000,
                    cache_read_tokens: 2_000_000,
                    cache_creation_tokens: 500_000,
                    web_search_requests: 2,
                }],
                web_search_calls: 2,
                ..Default::default()
            };
            assert!(
                pricing.estimate_cost_usd(&snap).abs() < 1e-12,
                "expected $0.00 for local model {local_model}"
            );
        }

        // Exact (case-insensitive) override in `[usage.pricing_overrides]` wins over built-in rates!
        pricing.pricing_overrides.insert(
            "Claude-Haiku-5-5".to_string(),
            ModelPricing {
                input_per_1m: 0.50,
                output_per_1m: 2.00,
                cache_read_per_1m: 0.05,
                cache_write_per_1m: 0.625,
                web_search_per_call_usd: 0.02,
                input_excludes_cache: true,
            },
        );
        let override_snap = RawUsageSnapshot {
            tokens_by_model: vec![ModelTokenUsage {
                model_id: "claude-haiku-5-5".to_string(),
                prompt_tokens: 1_000_000,
                completion_tokens: 500_000,
                cache_read_tokens: 1_000_000,
                cache_creation_tokens: 0,
                web_search_requests: 1,
            }],
            web_search_calls: 1,
            ..Default::default()
        };
        // 0.50 + 0.05 + 1.00 + 0.02 = 1.57
        let override_cost = pricing.estimate_cost_usd(&override_snap);
        assert!((override_cost - 1.57).abs() < 1e-9, "got {override_cost}");
    }

    #[test]
    fn strict_model_family_pricing_rejects_false_positives_and_unknown_models() {
        let mut pricing = UsagePricing::default();

        // Substring false positives and older/unknown model families MUST return None / $0.00!
        for unknown in [
            "mistral-solar",
            "upstage/solar-pro",
            "terra-7b-instruct",
            "astra-mini-v1",
            "lunar-chat-1",
            "claude-sonnet-4-5",
            "claude-haiku-3-5",
            "claude-opus-4-1",
            "claude-sonnet-5-50",
            "gpt-6.2-solar",
            "gpt-4o",
            "custom-fast-gate-v2",
        ] {
            assert_eq!(
                pricing.try_pricing_for_model(unknown),
                None,
                "unknown/unrelated model '{unknown}' must NOT match built-in pricing"
            );
            let snap = RawUsageSnapshot {
                tokens_by_model: vec![ModelTokenUsage {
                    model_id: unknown.to_string(),
                    prompt_tokens: 1_000_000,
                    completion_tokens: 1_000_000,
                    cache_read_tokens: 500_000,
                    cache_creation_tokens: 250_000,
                    web_search_requests: 2,
                }],
                web_search_calls: 2,
                ..Default::default()
            };
            assert!(
                pricing.estimate_cost_usd(&snap).abs() < 1e-12,
                "unknown model '{unknown}' must contribute $0.00 instead of silently billing at unrelated rates"
            );
        }

        // Exact & snapshot/provider-prefixed Claude 5.5 families match cleanly.
        for sonnet in [
            "claude-sonnet-5-5",
            "claude-sonnet-5-5-20261021",
            "claude-sonnet-5-5@20261021",
            "anthropic/claude-sonnet-5-5",
            "models/claude-sonnet-5-5-20261021",
        ] {
            let mp = pricing
                .try_pricing_for_model(sonnet)
                .unwrap_or_else(|| panic!("expected Sonnet 5.5 pricing for '{sonnet}'"));
            assert!((mp.input_per_1m - 2.00).abs() < 1e-12);
            assert!((mp.output_per_1m - 10.00).abs() < 1e-12);
            assert!(mp.input_excludes_cache);
        }

        // Exact & snapshot/provider-prefixed GPT-6 families match cleanly.
        assert!(pricing
            .try_pricing_for_model("openai/gpt-6-luna-2026-10-01")
            .is_some());
        assert!(pricing
            .try_pricing_for_model("gpt-6.1-terra@2026")
            .is_some());
        let sol_mp = pricing
            .try_pricing_for_model("openai/gpt-6.2-sol-20261021")
            .expect("gpt-6.2-sol snapshot should match");
        assert!((sol_mp.input_per_1m - 2.00).abs() < 1e-12);
        assert!(pricing
            .try_pricing_for_model("gpt-6.2-astra-preview")
            .is_some());

        // Provider-prefixed Gemini models preserve 100% existing Gemini pricing.
        let gem_lite = pricing
            .try_pricing_for_model("models/gemini-3.5-flash-lite")
            .expect("models/gemini-3.5-flash-lite should match");
        assert!((gem_lite.input_per_1m - pricing.gemini_flash_lite_prompt_per_1m).abs() < 1e-12);
        let gem_dec = pricing
            .try_pricing_for_model("google/gemini-decision-1")
            .expect("google/gemini-decision-1 should match");
        assert!((gem_dec.input_per_1m - pricing.decision_prompt_per_1m).abs() < 1e-12);

        // Local models are explicitly recognized (`Some($0.00)`).
        assert_eq!(
            pricing.try_pricing_for_model("local/mistral-solar"),
            Some(ModelPricing::default())
        );
        assert_eq!(
            pricing.try_pricing_for_model("ollama/qwen3:8b"),
            Some(ModelPricing::default())
        );

        // `[usage.pricing_overrides]` still overrides any previously-unknown model ID!
        pricing.pricing_overrides.insert(
            "claude-sonnet-4-5".to_string(),
            ModelPricing {
                input_per_1m: 3.00,
                output_per_1m: 15.00,
                cache_read_per_1m: 0.30,
                cache_write_per_1m: 3.75,
                web_search_per_call_usd: 0.01,
                input_excludes_cache: true,
            },
        );
        let overridden = pricing
            .try_pricing_for_model("claude-sonnet-4-5")
            .expect("pricing_overrides must match claude-sonnet-4-5");
        assert!((overridden.input_per_1m - 3.00).abs() < 1e-12);
    }

    #[test]
    fn usage_pricing_deserializes_new_gemini_flash_and_legacy_flash_keys_identically() {
        let legacy_toml = r#"
flash_lite_prompt_per_1m = 0.12
flash_lite_completion_per_1m = 0.48
flash_prompt_per_1m = 0.35
flash_completion_per_1m = 2.75
"#;
        let modern_toml = r#"
gemini_flash_lite_prompt_per_1m = 0.12
gemini_flash_lite_completion_per_1m = 0.48
gemini_flash_prompt_per_1m = 0.35
gemini_flash_completion_per_1m = 2.75
"#;
        let from_legacy_toml: UsagePricing = toml::from_str(legacy_toml).unwrap();
        let from_modern_toml: UsagePricing = toml::from_str(modern_toml).unwrap();
        assert_eq!(from_legacy_toml, from_modern_toml);
        assert!((from_modern_toml.gemini_flash_lite_prompt_per_1m - 0.12).abs() < 1e-12);
        assert!((from_modern_toml.gemini_flash_lite_completion_per_1m - 0.48).abs() < 1e-12);
        assert!((from_modern_toml.gemini_flash_prompt_per_1m - 0.35).abs() < 1e-12);
        assert!((from_modern_toml.gemini_flash_completion_per_1m - 2.75).abs() < 1e-12);

        let legacy_json = r#"{
            "flash_lite_prompt_per_1m": 0.12,
            "flash_lite_completion_per_1m": 0.48,
            "flash_prompt_per_1m": 0.35,
            "flash_completion_per_1m": 2.75
        }"#;
        let from_legacy_json: UsagePricing = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(from_legacy_json, from_modern_toml);
    }
}
