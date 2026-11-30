//! Live Omarchy quota-aware execution harness selector.
//!
//! Reads Omarchy's agent usage telemetry files under
//! `~/.local/state/omarchy/agents/usage/{agy,claude,codex}.json` (produced by
//! `omarchy.agents` collectors) and transparently routes `"auto"` jobs away from
//! a default harness whose rolling utilization has reached or exceeded `95%`.
//!
//! Missing, stale, or malformed usage JSON files are tolerated gracefully and never crash.

use std::fs;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde_json::Value;

/// Rolling quota utilization threshold (`95%`) at or above which `"auto"` routing
/// falls back to the next installed harness with headroom.
pub const QUOTA_HIGH_WATERMARK_PCT: f64 = 95.0;

/// Maximum age of an `updatedAt` / `limitsFetchedAt` timestamp before cached quota readings
/// are treated as stale.
pub const MAX_USAGE_AGE_SECS: i64 = 6 * 3600;

/// Default fallback probe order when the primary default harness is near or over quota.
const FALLBACK_ORDER: &[&str] = &["claude", "codex", "agy"];

/// Parsed quota snapshot for a single harness from Omarchy's usage JSON file.
#[derive(Debug, Clone, PartialEq)]
pub struct HarnessQuotaStatus {
    pub harness: String,
    /// Peak primary rolling utilization percentage in `0.0..=100.0`, if fresh and available.
    pub utilization_pct: Option<f64>,
    /// Label of the peak primary rolling limit window (e.g. `"Session (5-hour)"`, `"Weekly (7-day)"`).
    pub window_label: Option<String>,
    /// True when the collector explicitly flagged `retryAdvised: true`.
    pub retry_advised: bool,
    /// True when limits were marked stale (`limitsStale: true`) or timestamp was missing/too old.
    pub stale: bool,
}

impl HarnessQuotaStatus {
    /// Returns `true` if this harness has known headroom below `QUOTA_HIGH_WATERMARK_PCT`
    /// (or if usage telemetry is unavailable/stale, so missing/stale files never block execution).
    pub fn has_headroom(&self) -> bool {
        if self.stale {
            return true;
        }
        if self.retry_advised {
            return false;
        }
        match self.utilization_pct {
            Some(pct) => pct < QUOTA_HIGH_WATERMARK_PCT,
            None => true,
        }
    }
}

/// Returns Omarchy's default agent usage directory (`$XDG_STATE_HOME/omarchy/agents/usage`
/// or `~/.local/state/omarchy/agents/usage`).
pub fn default_usage_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_STATE_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg)
                .join("omarchy")
                .join("agents")
                .join("usage");
        }
    }
    let home = std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp"));
    home.join(".local")
        .join("state")
        .join("omarchy")
        .join("agents")
        .join("usage")
}

/// Reads and parses `{usage_dir}/{harness}.json` safely, tolerating missing, stale, or malformed files.
pub fn read_harness_quota(usage_dir: &Path, harness: &str) -> HarnessQuotaStatus {
    read_harness_quota_at(usage_dir, harness, Utc::now())
}

/// Deterministic timestamp variant of [`read_harness_quota`] for unit tests.
pub fn read_harness_quota_at(
    usage_dir: &Path,
    harness: &str,
    now: DateTime<Utc>,
) -> HarnessQuotaStatus {
    let key = harness.trim().to_ascii_lowercase();
    let unknown = HarnessQuotaStatus {
        harness: key.clone(),
        utilization_pct: None,
        window_label: None,
        retry_advised: false,
        stale: false,
    };

    if key.is_empty()
        || !key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return unknown;
    }

    let path = usage_dir.join(format!("{key}.json"));
    let Ok(raw) = fs::read_to_string(&path) else {
        return unknown;
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return unknown;
    };

    let limits_stale = val
        .get("limitsStale")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    // Check freshness conservatively: require a valid fresh `updatedAt` or positive `limitsFetchedAt`.
    // Undated or unparseable timestamps are treated as stale so unverified files never trigger
    // spurious fallbacks.
    let freshness_ts = parse_usage_timestamp(&val);
    let age_stale = match freshness_ts {
        Some(ts) => {
            let age_secs = now.signed_duration_since(ts).num_seconds();
            age_secs > MAX_USAGE_AGE_SECS
        }
        None => true,
    };

    let retry_advised = val
        .get("retryAdvised")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    if limits_stale || age_stale {
        return HarnessQuotaStatus {
            harness: key,
            utilization_pct: None,
            window_label: None,
            retry_advised: false,
            stale: true,
        };
    }

    let (utilization_pct, window_label) = extract_peak_utilization(&val);

    HarnessQuotaStatus {
        harness: key,
        utilization_pct,
        window_label,
        retry_advised,
        stale: false,
    }
}

fn parse_usage_timestamp(val: &Value) -> Option<DateTime<Utc>> {
    if let Some(updated) = val.get("updatedAt").and_then(Value::as_str) {
        if let Ok(dt) = DateTime::parse_from_rfc3339(updated.trim()) {
            return Some(dt.with_timezone(&Utc));
        }
    }
    if let Some(fetched_ms) = val.get("limitsFetchedAt").and_then(Value::as_i64) {
        if fetched_ms > 0 {
            if let Some(dt) = DateTime::from_timestamp_millis(fetched_ms) {
                return Some(dt);
            }
        }
    }
    None
}

/// Selects the execution harness for a delegated job.
///
/// - Explicit `"agy"`, `"claude"`, or `"codex"` honors the user's choice whenever installed
///   (regardless of quota readings) and returns an error if not available.
/// - `None` or `"auto"` prefers `default_harness` (typically `"agy"`) if available and below
///   `95%` rolling utilization; otherwise selects the next installed harness with headroom
///   (`claude` -> `codex` -> `agy` -> any other installed) and returns a human-readable
///   fallback reason note.
pub fn select_harness(
    requested: Option<&str>,
    default_harness: &str,
    available: &[&str],
    usage_dir: &Path,
) -> Result<(String, Option<String>), String> {
    select_harness_at(requested, default_harness, available, usage_dir, Utc::now())
}

/// Deterministic timestamp variant of [`select_harness`] for unit tests.
pub fn select_harness_at(
    requested: Option<&str>,
    default_harness: &str,
    available: &[&str],
    usage_dir: &Path,
    now: DateTime<Utc>,
) -> Result<(String, Option<String>), String> {
    let mut avail_norm: Vec<String> = Vec::new();
    for raw in available {
        let key = raw.trim().to_ascii_lowercase();
        if !key.is_empty() && !avail_norm.contains(&key) {
            avail_norm.push(key);
        }
    }
    if avail_norm.is_empty() {
        return Err("no installed execution harnesses available".to_string());
    }

    let req_norm = requested
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);

    // Explicit harness selection always honors the user's request if installed.
    if let Some(req) = req_norm.as_deref() {
        if req != "auto" {
            if avail_norm.iter().any(|a| a == req) {
                return Ok((req.to_string(), None));
            }
            return Err(format!(
                "requested harness '{req}' is not available (installed: {})",
                avail_norm.join(", ")
            ));
        }
    }

    let def_norm = {
        let d = default_harness.trim().to_ascii_lowercase();
        if d.is_empty() || d == "auto" {
            "agy".to_string()
        } else {
            d
        }
    };

    // Build ordered candidate list: default_harness first (if installed), then FALLBACK_ORDER,
    // then any remaining installed harnesses.
    let mut candidates: Vec<String> = Vec::new();
    let default_installed = avail_norm.iter().any(|a| a == &def_norm);
    if default_installed {
        candidates.push(def_norm.clone());
    }
    for &pref in FALLBACK_ORDER {
        if avail_norm.iter().any(|a| a == pref) && !candidates.iter().any(|c| c == pref) {
            candidates.push(pref.to_string());
        }
    }
    for extra in &avail_norm {
        if !candidates.contains(extra) {
            candidates.push(extra.clone());
        }
    }

    let statuses: Vec<HarnessQuotaStatus> = candidates
        .iter()
        .map(|name| read_harness_quota_at(usage_dir, name, now))
        .collect();

    // Case 1: default_harness is installed and has headroom -> select without fallback note.
    if default_installed {
        if let Some(primary) = statuses.first() {
            if primary.has_headroom() {
                return Ok((primary.harness.clone(), None));
            }

            // Default harness is near/over quota -> find first alternative with headroom.
            let exhausted_reason = format_exhausted_desc(primary);
            for alt in statuses.iter().skip(1) {
                if alt.has_headroom() {
                    let note = format!(
                        "Auto-selected '{}' because '{}' is {} (threshold {:.0}%)",
                        alt.harness, primary.harness, exhausted_reason, QUOTA_HIGH_WATERMARK_PCT
                    );
                    return Ok((alt.harness.clone(), Some(note)));
                }
            }

            // Every available harness is >= 95% (or rate-limited): pick lowest utilization.
            let best = statuses
                .iter()
                .min_by(|a, b| {
                    let ua = effective_pressure(a);
                    let ub = effective_pressure(b);
                    ua.total_cmp(&ub)
                })
                .unwrap_or(primary);

            let note = if best.harness == primary.harness {
                format!(
                    "All installed harnesses are near quota; staying on '{}' ({})",
                    best.harness, exhausted_reason
                )
            } else {
                format!(
                    "All installed harnesses are near quota; routed from '{}' ({}) to '{}' ({})",
                    primary.harness,
                    exhausted_reason,
                    best.harness,
                    format_exhausted_desc(best)
                )
            };
            return Ok((best.harness.clone(), Some(note)));
        }
    }

    // Case 2: default_harness is NOT installed -> pick first installed candidate with headroom.
    if let Some(chosen) = statuses.iter().find(|s| s.has_headroom()) {
        let note = format!(
            "Default harness '{}' is unavailable; using '{}'",
            def_norm, chosen.harness
        );
        return Ok((chosen.harness.clone(), Some(note)));
    }

    let best = statuses
        .iter()
        .min_by(|a, b| effective_pressure(a).total_cmp(&effective_pressure(b)))
        .expect("candidates is non-empty");
    let note = format!(
        "Default harness '{}' is unavailable and remaining harnesses are near quota; using '{}'",
        def_norm, best.harness
    );
    Ok((best.harness.clone(), Some(note)))
}

fn format_exhausted_desc(status: &HarnessQuotaStatus) -> String {
    if status.retry_advised && status.utilization_pct.is_none() {
        return "rate-limited (retry advised)".to_string();
    }
    match (status.utilization_pct, status.window_label.as_deref()) {
        (Some(pct), Some(label)) => format!("at {:.0}% {} quota", pct, label),
        (Some(pct), None) => format!("at {:.0}% quota", pct),
        (None, _) => "rate-limited".to_string(),
    }
}

fn effective_pressure(status: &HarnessQuotaStatus) -> f64 {
    let base = status.utilization_pct.unwrap_or(if status.retry_advised {
        100.0
    } else {
        0.0
    });
    if status.retry_advised {
        base.max(100.0)
    } else {
        base
    }
}

/// Extracts peak primary rolling utilization percentage (`0.0..=100.0`) and window label
/// from an Omarchy `agents/usage/<id>.json` document.
///
/// Omarchy's native schema stores `"percent"` as a `0.0..=1.0` fraction (`0.5572` = `55.72%`).
/// Explicitly percentage-scaled fallback fields (`usedPercent`, `used_percent`,
/// `utilization_pct`, `rolling_utilization_pct`) are ALWAYS interpreted on the `0..=100`
/// percentage scale so values like `usedPercent: 1` mean `1%`, never `100%`.
fn extract_peak_utilization(val: &Value) -> (Option<f64>, Option<String>) {
    if let Some(limits) = val.get("limits").and_then(Value::as_array) {
        let mut primary_max: Option<(f64, String)> = None;
        let mut any_max: Option<(f64, String)> = None;

        for entry in limits {
            let Some(pct) = extract_entry_percent(entry) else {
                continue;
            };

            let label = entry
                .get("label")
                .or_else(|| entry.get("title"))
                .and_then(Value::as_str)
                .unwrap_or("rolling")
                .trim();
            let title = entry.get("title").and_then(Value::as_str);

            if any_max.as_ref().is_none_or(|(best, _)| pct > *best) {
                any_max = Some((pct, label.to_string()));
            }
            if is_primary_limit_window(label, title)
                && primary_max.as_ref().is_none_or(|(best, _)| pct > *best)
            {
                primary_max = Some((pct, label.to_string()));
            }
        }

        if let Some((pct, label)) = primary_max.or(any_max) {
            return (Some(pct), Some(label));
        }
    }

    // Fallback for flat usage schemas if `limits` array is absent/empty.
    for (key, allow_fraction) in [
        ("rolling_utilization_pct", false),
        ("utilization_pct", false),
        ("usedPercent", false),
        ("used_percent", false),
        ("utilization", true),
        ("percent", true),
    ] {
        if let Some(raw_pct) = val.get(key).and_then(Value::as_f64) {
            if let Some(pct) = normalize_percent(raw_pct, allow_fraction) {
                return (Some(pct), Some("rolling".to_string()));
            }
        }
    }

    (None, None)
}

fn extract_entry_percent(entry: &Value) -> Option<f64> {
    // Omarchy native collector field (`0.0..=1.0` fraction; also tolerates `> 1.0` percentage).
    if let Some(raw) = entry.get("percent").and_then(Value::as_f64) {
        return normalize_percent(raw, true);
    }
    if let Some(raw) = entry.get("utilization").and_then(Value::as_f64) {
        return normalize_percent(raw, true);
    }
    // Explicit 0..=100 percentage fields: NEVER scale `1` to `100%`.
    for key in ["usedPercent", "used_percent", "utilization_pct"] {
        if let Some(raw) = entry.get(key).and_then(Value::as_f64) {
            return normalize_percent(raw, false);
        }
    }
    None
}

fn normalize_percent(raw: f64, allow_unit_fraction: bool) -> Option<f64> {
    if !raw.is_finite() || raw < 0.0 {
        return None;
    }
    let pct = if allow_unit_fraction && raw <= 1.0 {
        raw * 100.0
    } else {
        raw
    };
    Some(pct.clamp(0.0, 100.0))
}

/// Distinguishes account-wide rolling windows (`"Session (5-hour)"`, `"Weekly (7-day)"`,
/// `"Included total"`, `"Daily"`, etc.) from model-specific sub-quotas (`"Fable Weekly"`,
/// `"Auto models Weekly"`).
fn is_primary_limit_window(label: &str, title: Option<&str>) -> bool {
    let check = |s: &str| -> bool {
        let lower = s.trim().to_ascii_lowercase();
        lower.starts_with("session")
            || lower.starts_with("weekly")
            || lower.starts_with("daily")
            || lower.starts_with("hourly")
            || lower.starts_with("5-hour")
            || lower.starts_with("5h")
            || lower.starts_with("7-day")
            || lower.starts_with("7d")
            || lower.starts_with("rolling")
            || lower.starts_with("included total")
            || lower.starts_with("total")
            || lower.starts_with("overall")
            || lower.starts_with("primary")
            || lower.starts_with("usage")
            || lower.starts_with("quota")
            || lower.starts_with("account")
            || lower.starts_with("plan")
    };
    check(label) || title.is_some_and(check)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration as ChronoDuration;

    fn make_usage_dir() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("orca-quota-test-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn falls_back_from_98_pct_agy_to_claude_with_reason_note() {
        let dir = make_usage_dir();
        let now = Utc::now();
        let ts = now.to_rfc3339();

        // Real Omarchy fraction schema: agy at 98% Session quota; claude at 54% Weekly + 100% Fable sub-bucket.
        fs::write(
            dir.join("agy.json"),
            format!(
                r#"{{"schemaVersion":1,"id":"agy","updatedAt":"{ts}","ready":true,"limitsStale":false,"limits":[{{"label":"Session (5-hour)","title":"Session","percent":0.98}},{{"label":"Weekly (7-day)","title":"Weekly","percent":0.55}}]}}"#
            ),
        )
        .unwrap();
        fs::write(
            dir.join("claude.json"),
            format!(
                r#"{{"schemaVersion":1,"id":"claude","updatedAt":"{ts}","ready":true,"limitsStale":false,"limits":[{{"label":"Weekly (7-day)","percent":0.54}},{{"label":"Fable Weekly","title":"Fable Weekly","percent":1.0}}]}}"#
            ),
        )
        .unwrap();
        fs::write(
            dir.join("codex.json"),
            format!(
                r#"{{"schemaVersion":1,"id":"codex","updatedAt":"{ts}","ready":true,"limitsStale":false,"limits":[{{"label":"Weekly","percent":0.20}}]}}"#
            ),
        )
        .unwrap();

        let (chosen, note) = select_harness_at(
            Some("auto"),
            "agy",
            &["agy", "claude", "codex"],
            &dir,
            now,
        )
        .unwrap();
        assert_eq!(chosen, "claude");
        let reason = note.expect("expected fallback reason note");
        assert!(reason.contains("agy"), "reason: {reason}");
        assert!(reason.contains("98%"), "reason: {reason}");
        assert!(reason.contains("claude"), "reason: {reason}");

        // Explicit "agy" STILL honors user request even when at 98%.
        let (explicit, explicit_note) = select_harness_at(
            Some("agy"),
            "agy",
            &["agy", "claude", "codex"],
            &dir,
            now,
        )
        .unwrap();
        assert_eq!(explicit, "agy");
        assert!(explicit_note.is_none());

        // Unavailable explicit harness returns an informative error.
        assert!(select_harness_at(Some("opencode"), "agy", &["agy", "claude"], &dir, now).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn falls_back_through_claude_to_codex_when_both_agy_and_claude_are_full() {
        let dir = make_usage_dir();
        let now = Utc::now();
        let ts = now.to_rfc3339();

        // Exercises 0..=100 usedPercent alongside 0.0..=1.0 percent fractions.
        fs::write(
            dir.join("agy.json"),
            format!(r#"{{"updatedAt":"{ts}","limits":[{{"label":"Session","usedPercent":96.0}}]}}"#),
        )
        .unwrap();
        fs::write(
            dir.join("claude.json"),
            format!(r#"{{"updatedAt":"{ts}","limits":[{{"label":"Weekly (7-day)","percent":0.97}}]}}"#),
        )
        .unwrap();
        fs::write(
            dir.join("codex.json"),
            format!(r#"{{"updatedAt":"{ts}","limits":[{{"label":"Weekly","percent":0.35}}]}}"#),
        )
        .unwrap();

        let (chosen, note) =
            select_harness_at(None, "agy", &["agy", "claude", "codex"], &dir, now).unwrap();
        assert_eq!(chosen, "codex");
        assert!(note.unwrap().contains("codex"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn used_percent_one_is_not_misread_as_100_and_missing_timestamp_is_stale() {
        let dir = make_usage_dir();
        let now = Utc::now();
        let ts = now.to_rfc3339();

        // L1: `usedPercent: 1` must be 1%, NOT 100%!
        fs::write(
            dir.join("agy.json"),
            format!(r#"{{"updatedAt":"{ts}","limits":[{{"label":"Session","usedPercent":1}}]}}"#),
        )
        .unwrap();
        let status = read_harness_quota_at(&dir, "agy", now);
        assert!(!status.stale);
        assert_eq!(status.utilization_pct, Some(1.0));
        assert!(status.has_headroom());

        let (chosen, note) =
            select_harness_at(Some("auto"), "agy", &["agy", "claude"], &dir, now).unwrap();
        assert_eq!(chosen, "agy");
        assert!(note.is_none());

        // L1: missing BOTH `updatedAt` and `limitsFetchedAt` is conservatively treated as stale.
        fs::write(
            dir.join("agy.json"),
            r#"{"limitsStale":false,"limits":[{"label":"Session","percent":0.99}]}"#,
        )
        .unwrap();
        let undated = read_harness_quota_at(&dir, "agy", now);
        assert!(undated.stale);
        assert!(undated.has_headroom());

        // Valid fresh `limitsFetchedAt` (epoch ms) without `updatedAt` is accepted as fresh.
        let fetched_ms = now.timestamp_millis();
        fs::write(
            dir.join("agy.json"),
            format!(
                r#"{{"limitsFetchedAt":{fetched_ms},"limitsStale":false,"limits":[{{"label":"Session","percent":0.98}}]}}"#
            ),
        )
        .unwrap();
        let by_fetched = read_harness_quota_at(&dir, "agy", now);
        assert!(!by_fetched.stale);
        assert_eq!(by_fetched.utilization_pct, Some(98.0));
        assert!(!by_fetched.has_headroom());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tolerates_missing_stale_and_malformed_usage_files_gracefully() {
        let dir = make_usage_dir();
        let now = Utc::now();
        let old_ts = (now - ChronoDuration::hours(12)).to_rfc3339();

        // Malformed JSON for agy -> treated as unknown headroom -> keeps default "agy".
        fs::write(dir.join("agy.json"), "{ not valid json !!!").unwrap();
        let (chosen, note) =
            select_harness_at(Some("auto"), "agy", &["agy", "claude"], &dir, now).unwrap();
        assert_eq!(chosen, "agy");
        assert!(note.is_none());

        // Stale limits (limitsStale: true) -> does not falsely block default.
        fs::write(
            dir.join("agy.json"),
            format!(
                r#"{{"updatedAt":"{}","limitsStale":true,"limits":[{{"label":"Session","percent":0.99}}]}}"#,
                now.to_rfc3339()
            ),
        )
        .unwrap();
        let (chosen_stale, note_stale) =
            select_harness_at(Some("auto"), "agy", &["agy", "claude"], &dir, now).unwrap();
        assert_eq!(chosen_stale, "agy");
        assert!(note_stale.is_none());

        // Age-stale updatedAt (>6h old) -> does not falsely block default.
        fs::write(
            dir.join("agy.json"),
            format!(
                r#"{{"updatedAt":"{old_ts}","limitsStale":false,"limits":[{{"label":"Session","percent":0.99}}]}}"#
            ),
        )
        .unwrap();
        let (chosen_old, note_old) =
            select_harness_at(Some("auto"), "agy", &["agy", "claude"], &dir, now).unwrap();
        assert_eq!(chosen_old, "agy");
        assert!(note_old.is_none());

        // Missing directory completely -> still cleanly picks default.
        let missing_dir = dir.join("does-not-exist");
        let (chosen_missing, note_missing) =
            select_harness_at(None, "agy", &["agy", "claude"], &missing_dir, now).unwrap();
        assert_eq!(chosen_missing, "agy");
        assert!(note_missing.is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prefers_default_when_below_95_percent() {
        let dir = make_usage_dir();
        let now = Utc::now();
        let ts = now.to_rfc3339();
        fs::write(
            dir.join("agy.json"),
            format!(
                r#"{{"updatedAt":"{ts}","limits":[{{"label":"Session (5-hour)","percent":0.0}},{{"label":"Weekly (7-day)","percent":0.5572}}]}}"#
            ),
        )
        .unwrap();

        let (chosen, note) =
            select_harness_at(Some("auto"), "agy", &["agy", "claude", "codex"], &dir, now).unwrap();
        assert_eq!(chosen, "agy");
        assert!(note.is_none());

        let _ = fs::remove_dir_all(&dir);
    }
}
