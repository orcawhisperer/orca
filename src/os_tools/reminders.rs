//! Omarchy schedules a systemd timer, then refreshes its indicator and notifies.
//! Either later step can fail after the schedule changed. Also, "reminder show"
//! can print an empty array when its systemctl subprocess failed. Read the
//! scheduler directly and use the Omarchy record only to verify a new message.

use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use super::{run_argv, ActionOutcome, CMD_TIMEOUT, SHORT_CMD_TIMEOUT};
use crate::tool_policy::{required_i64, validate_reminder};

const UNKNOWN: &str = "I couldn't check your desktop reminders.";
const UNCONFIRMED: &str = "I couldn't confirm that reminder. Check Omarchy before trying again.";
const UNAVAILABLE: &str = "I couldn't read the reminder schedule, so I didn't request a reminder.";

type Schedule = BTreeMap<String, u64>;

fn now_seconds() -> Option<u64> {
    Some(SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_secs())
}

#[derive(Deserialize)]
struct Timer {
    unit: String,
    next: u64,
}

fn parse_schedule(text: &str, now: u64) -> Option<Schedule> {
    let mut active = Schedule::new();
    for Timer { unit, next } in serde_json::from_str::<Vec<Timer>>(text).ok()? {
        // The JSON "next" field is a realtime timestamp in microseconds.
        // A missing date or a format change is not evidence of zero reminders.
        if !unit.starts_with("omarchy-reminder-")
            || !unit.ends_with(".timer")
            || next == u64::MAX
            || next < 1_000_000_000_000_000
        {
            return None;
        }
        let at = next / 1_000_000;
        if at > now && active.insert(unit, at).is_some() {
            return None;
        }
    }
    Some(active)
}

async fn schedule() -> Option<Schedule> {
    let table = run_argv(
        "systemctl",
        &[
            "--user",
            "list-timers",
            "--all",
            "--output=json",
            "omarchy-reminder-*.timer",
        ],
        SHORT_CMD_TIMEOUT,
    )
    .await
    .ok()?;
    if !table.success {
        return None;
    }
    parse_schedule(&table.stdout, now_seconds()?)
}

fn matches_new_entry(
    before: &Schedule,
    after: &Schedule,
    listing: &str,
    minutes: u32,
    message: &str,
    start: u64,
    end: u64,
) -> bool {
    let Ok(view) = serde_json::from_str::<Value>(listing) else {
        return false;
    };
    let Some(entries) = view["reminders"].as_array() else {
        return false;
    };
    if view["count"].as_u64() != Some(entries.len() as u64)
        || entries.len() != after.len()
        || view["active"] != true
    {
        return false;
    }
    // Omarchy names one timer per requested duration and creation second.
    // A pre-existing timer, a replaced label or two competing writes cannot
    // substantiate this specific request.
    let prefix = format!("omarchy-reminder-{minutes}m-");
    let mut added = after.iter().filter(|(id, _)| !before.contains_key(*id));
    let Some((id, &at)) = added.next() else {
        return false;
    };
    if added.next().is_some() {
        return false;
    }
    let Some(stamp) = id
        .strip_prefix(&prefix)
        .and_then(|s| s.strip_suffix(".timer"))
        .and_then(|s| s.parse::<u64>().ok())
    else {
        return false;
    };
    let duration = u64::from(minutes) * 60;
    (start..=end).contains(&stamp)
        && (start.saturating_add(duration)..=end.saturating_add(duration + 1)).contains(&at)
        && entries
            .iter()
            .filter(|entry| {
                entry["timer"].as_str() == Some(id.as_str())
                    && entry["minutes"] == minutes
                    && entry["message"].as_str() == Some(message)
                    && entry["at"].as_u64().is_some_and(|v| v.abs_diff(at) <= 1)
            })
            .count()
            == 1
}

pub(crate) async fn exec_reminder_set(args: &Value, cancel: &CancellationToken) -> ActionOutcome {
    let (minutes, message) = validate_reminder(
        required_i64(args, "minutes")?,
        args.get("message").and_then(Value::as_str).unwrap_or(""),
    )?;
    let before = tokio::select! {
        biased;
        _ = cancel.cancelled() => return Err("Cancelled.".into()),
        state = schedule() => state.ok_or(UNAVAILABLE)?,
    };
    let start = now_seconds().ok_or(UNAVAILABLE)?;
    // The helper writes the label before trying to create its unit. Protect
    // the existing label when two requests arrive in the same second.
    if before.contains_key(&format!("omarchy-reminder-{minutes}m-{start}.timer")) {
        return Err(
            "A reminder with that duration was just scheduled. I didn't add another.".into(),
        );
    }
    let duration = minutes.to_string();
    let mut argv = vec!["reminder", duration.as_str()];
    if !message.is_empty() {
        argv.push(&message);
    }
    if cancel.is_cancelled() {
        return Err("Cancelled.".into());
    }
    let completed = run_argv("omarchy", &argv, CMD_TIMEOUT)
        .await
        .is_ok_and(|output| output.success);
    // Never resubmit, including after a timeout. Check only this effect.
    let (after, listing) = tokio::join!(
        schedule(),
        run_argv("omarchy", &["reminder", "show", "--json"], CMD_TIMEOUT)
    );
    let after = after.ok_or(UNCONFIRMED)?;
    let listing = listing.map_err(|_| UNCONFIRMED)?;
    if !listing.success
        || !matches_new_entry(
            &before,
            &after,
            &listing.stdout,
            minutes,
            &message,
            start,
            now_seconds().ok_or(UNCONFIRMED)?,
        )
    {
        return Err(UNCONFIRMED.into());
    }
    let unit = if minutes == 1 { "minute" } else { "minutes" };
    let mut summary = format!("Reminder scheduled for {minutes} {unit}");
    if !message.is_empty() {
        summary.push_str(" to ");
        summary.push_str(&message);
    }
    summary.push('.');
    if !completed {
        summary.push_str(" I couldn't confirm the desktop notification.");
    }
    Ok((
        summary,
        Some(json!({"minutes":minutes,"scheduled":true,"command_completed":completed})),
    ))
}

pub(crate) async fn exec_reminder_list() -> ActionOutcome {
    let schedule = schedule().await.ok_or(UNKNOWN)?;
    let count = schedule.len();
    // Never include other reminders' labels or message files in model input.
    let mut summary = match count {
        0 => "You have no active desktop reminders.".to_string(),
        1 => "You have one active desktop reminder.".to_string(),
        _ => format!("You have {count} active desktop reminders."),
    };
    let next = schedule.values().min().copied();
    if let Some(at) = next {
        let secs = at.saturating_sub(now_seconds().ok_or(UNKNOWN)?);
        if secs < 60 {
            summary.push_str(" The next one is due in under a minute.");
        } else {
            let mins = secs.div_ceil(60);
            let unit = if mins == 1 { "minute" } else { "minutes" };
            summary.push_str(&format!(" The next one is due in about {mins} {unit}."));
        }
    }
    Ok((summary, Some(json!({"count":count,"next_at":next}))))
}

/// Retrieve up to eight labels for an explicit, on-device list request.
/// This runs only for a local display, after the aggregate response has
/// been decided. Keep the text out of ToolResult, speech and model input.
pub async fn local_reminder_preview(count: u64, next_at: u64) -> Option<Vec<String>> {
    let (active, listing) = tokio::join!(
        schedule(),
        run_argv("omarchy", &["reminder", "show", "--json"], CMD_TIMEOUT)
    );
    let mut active = active?;
    let listing = listing.ok()?;
    if !listing.success
        || active.len() as u64 != count
        || active.values().min()?.abs_diff(next_at) > 1
    {
        return None;
    }
    let view: Value = serde_json::from_str(&listing.stdout).ok()?;
    let rows = view["reminders"].as_array()?;
    if view["count"] != count || rows.len() as u64 != count || view["active"] != true {
        return None;
    }
    let mut reminders = Vec::new();
    for row in rows {
        let at = active.remove(row["timer"].as_str()?)?;
        if row["at"].as_u64()?.abs_diff(at) > 1 {
            return None;
        }
        let label = crate::codec::sanitize_single_line(row["message"].as_str()?, 240);
        let label = crate::codec::scrub_text_for_training(&label).0;
        reminders.push((at, label));
    }
    reminders.sort_by_key(|(at, _)| *at);
    reminders
        .into_iter()
        .take(8)
        .map(|(at, label)| {
            let time = chrono::DateTime::from_timestamp(i64::try_from(at).ok()?, 0)?
                .with_timezone(&chrono::Local);
            let text = if label.trim().is_empty() {
                "Reminder"
            } else {
                &label
            };
            Some(format!("{} · {text}", time.format("%a %d %b %H:%M")))
        })
        .collect()
}

pub(super) async fn clear_reminders() -> ActionOutcome {
    // Omarchy tolerates some failures from systemctl stop. A status code
    // cannot establish that the schedule is now empty.
    let _ = run_argv("omarchy", &["reminder", "clear"], CMD_TIMEOUT).await;
    match schedule().await {
        Some(current) if current.is_empty() => Ok((
            "No active desktop reminders remain.".into(),
            Some(json!({"count":0})),
        )),
        Some(_) => Err("Some desktop reminders are still scheduled. Check Omarchy.".into()),
        None => Err("I couldn't confirm that the reminders were cleared. Check Omarchy.".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: u64 = 1_800_000_000;
    const NAME: &str = "omarchy-reminder-3m-1800000000.timer";

    #[test]
    fn no_reminders_requires_an_intact_list() {
        assert_eq!(parse_schedule("[]", NOW), Some(Schedule::new()));
        for bad in [
            "",
            "{}",
            r#"[{"unit":"omarchy-reminder-3m-1800000000.timer"}]"#,
            r#"[{"unit":"omarchy-reminder-3m-1800000000.timer","next":null}]"#,
            r#"[{"unit":"omarchy-reminder-3m-1800000000.timer","next":1800000180}]"#,
            r#"[{"unit":"something-else.timer","next":1800000180000000}]"#,
        ] {
            assert_eq!(parse_schedule(bad, NOW), None);
        }
        let item = json!({"unit":NAME,"next":(NOW+180)*1_000_000,"last":null});
        let list = json!([item]).to_string();
        assert_eq!(parse_schedule(&list, NOW).unwrap()[NAME], NOW + 180);
        assert!(parse_schedule(&list, NOW + 181).unwrap().is_empty());
        assert!(parse_schedule(&json!([item, item]).to_string(), NOW).is_none());
    }

    #[test]
    fn only_one_new_matching_reminder_confirms_a_request() {
        let empty = Schedule::new();
        let scheduled = Schedule::from([(NAME.to_owned(), NOW + 180)]);
        let view = json!({"count":1,"active":true,"reminders":[
            {"timer":NAME,"minutes":3,"message":"Call Zoe","at":NOW+180}]});
        let check = |before: &Schedule, after: &Schedule, view: &Value| {
            matches_new_entry(
                before,
                after,
                &view.to_string(),
                3,
                "Call Zoe",
                NOW,
                NOW + 2,
            )
        };
        assert!(check(&empty, &scheduled, &view));
        assert!(!check(&empty, &empty, &view));
        assert!(!check(&scheduled, &scheduled, &view));
        assert!(!check(
            &empty,
            &Schedule::from([(NAME.to_string(), NOW + 580)]),
            &view
        ));
        for (key, value) in [
            ("timer", json!("omarchy-reminder-3m-1799999999.timer")),
            ("message", json!("Call Joe")),
            ("minutes", json!(4)),
            ("at", json!(NOW + 195)),
        ] {
            let mut v = view.clone();
            v["reminders"][0][key] = value;
            assert!(!check(&empty, &scheduled, &v));
        }
        let mut ambiguous = scheduled.clone();
        ambiguous.insert("omarchy-reminder-3m-1800000001.timer".into(), NOW + 181);
        assert!(!check(&empty, &ambiguous, &view));
        assert!(!matches_new_entry(
            &empty,
            &scheduled,
            "",
            3,
            "Call Zoe",
            NOW,
            NOW + 2
        ));
        assert!(!matches_new_entry(
            &empty,
            &scheduled,
            &view.to_string(),
            3,
            "Call Zoe",
            NOW + 1,
            NOW + 2
        ));
    }

    #[tokio::test]
    async fn cancelled_reminder_never_enters_the_schedule_check() {
        let stop = CancellationToken::new();
        stop.cancel();
        assert_eq!(
            exec_reminder_set(&json!({"minutes":3,"message":"Call Zoe"}), &stop).await,
            Err("Cancelled.".to_string())
        );
    }
}
