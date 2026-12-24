//! Short-lived answers to “what did you do?”. The only values retained here
//! are timestamps and static phrases chosen from executor receipts. Neither
//! model text, arguments, paths nor content can become part of this recap.
use crate::boottime::BootInstant;
use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::Duration;

use crate::tool_policy::tool_result_minted_overlay;
use crate::types::ToolResult;

const WINDOW: Duration = Duration::from_secs(10 * 60);
const LIMIT: usize = 4;
const FILE_OPEN: &str = "I asked the desktop to open a file.";
const FILE_SEARCH: &str = "I searched for files.";

pub fn requested(text: &str) -> bool {
    let lower = crate::router_t0::strip_wake_prefix(text)
        .trim()
        .to_ascii_lowercase();
    let words = lower.trim_end_matches(['.', '!', '?', '…', ' ']);
    let words = words.strip_suffix(" please").unwrap_or(words);
    let words = words.strip_prefix("please ").unwrap_or(words);
    matches!(
        words,
        "what have you done"
            | "what have you done so far"
            | "what did you do"
            | "what did you just do"
            | "what actions did you take"
            | "what did you change"
            | "show recent actions"
            | "show me your recent actions"
    )
}

#[derive(Default)]
pub struct RecentActions(Mutex<VecDeque<(BootInstant, &'static str)>>);

impl RecentActions {
    pub fn record(&self, results: &[ToolResult]) {
        if results.is_empty() {
            return;
        }
        let mut entries = self.0.lock().unwrap_or_else(|e| e.into_inner());
        for result in results {
            if entries.len() == LIMIT {
                entries.pop_front();
            }
            entries.push_back((BootInstant::now() + WINDOW, describe(result)));
        }
    }

    pub fn clear(&self) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    pub fn summary(&self) -> Option<String> {
        self.summaries(false).0
    }

    /// Use the same snapshot for display and speech. Only collapse a
    /// successful open already described with its result number, and the
    /// immediately preceding search. Never suppress an error or an approval.
    pub fn summaries(&self, numbered_open: bool) -> (Option<String>, Option<String>) {
        let mut entries = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let now = BootInstant::now();
        entries.retain(|(expiry, _)| now < *expiry);
        if entries.is_empty() {
            return (None, None);
        }
        let omit = if numbered_open {
            entries.iter().rposition(|entry| entry.1 == FILE_OPEN)
        } else {
            None
        };
        let mut text = String::from("Recent tool activity.");
        let mut speech = Vec::new();
        for (index, &(_, item)) in entries.iter().enumerate() {
            text.push(' ');
            text.push_str(item);
            if omit != Some(index) && !(item == FILE_SEARCH && omit == Some(index + 1)) {
                speech.push(item);
            }
        }
        (Some(text), (!speech.is_empty()).then(|| speech.join(" ")))
    }
}

pub const NO_RECENT: &str = "I have no recent tool results to report for this topic.";

fn describe(r: &ToolResult) -> &'static str {
    if tool_result_minted_overlay(r) {
        return "I requested approval. That doesn't confirm the action.";
    }
    let name = r.name.as_str();
    if !r.ok {
        return match name {
            "media_control" => "I couldn't confirm playback.",
            "brightness_adjust" => "I couldn't confirm display brightness.",
            "nightlight_toggle" => "I couldn't confirm the Night Light setting.",
            "dnd_toggle" => "I couldn't confirm the notification setting.",
            "timer_set" | "timer_cancel" => "I couldn't confirm a timer change.",
            "reminder_set" => "I couldn't confirm a reminder. Check the schedule before retrying.",
            "reminder_list" => "I couldn't check your reminders.",
            "mic_mute_toggle" => "I couldn't confirm the microphone mute state.",
            "volume_adjust" | "volume_mute_toggle" => "I couldn't confirm a volume change.",
            "window_close_active" | "close_video_player" => "I couldn't confirm the window closed.",
            "window_press_escape" => "I couldn't confirm Escape was sent.",
            "window_toggle_fullscreen" => "I couldn't confirm the window's display mode.",
            "window_move_workspace" => "I couldn't confirm the window moved.",
            "window_focus_app" => "I couldn't confirm the app came to the front.",
            "workspace_switch" => "I couldn't confirm the workspace change.",
            "file_open" => "I couldn't confirm a file launch.",
            "launch_app" => "I couldn't confirm an app launch.",
            "write_clipboard" => "I couldn't confirm a clipboard change.",
            "delegate_task" | "control_job" => "I couldn't confirm a job change.",
            _ if name.starts_with("browser_") => "I couldn't confirm the browser result.",
            _ => "One tool result was unconfirmed.",
        };
    }
    if r.data
        .as_ref()
        .and_then(|d| d.get("changed"))
        .and_then(serde_json::Value::as_bool)
        == Some(false)
    {
        match name {
            "window_move_workspace" | "window_toggle_fullscreen" | "window_focus_app" => {
                return "The window was already in the requested state."
            }
            "workspace_switch" => return "That workspace was already active.",
            "media_control" => return "Playback was already in the requested state.",
            "brightness_adjust" => return "Display brightness was already at the requested value.",
            "nightlight_toggle" => return "Night Light was already in the requested state.",
            "dnd_toggle" => return "Do Not Disturb was already in the requested state.",
            "volume_adjust" | "volume_mute_toggle" | "mic_mute_toggle" => {
                return "The audio setting was already at the requested value."
            }
            _ => {}
        }
    }
    match name {
        "timer_set" => "I started a timer.",
        "timer_cancel" => "I cancelled a timer.",
        "timer_list" => "I checked your timers.",
        "mic_mute_toggle" => "I changed the microphone mute setting.",
        "dnd_toggle" => "I changed Do Not Disturb.",
        "nightlight_toggle" => "I changed Night Light.",
        "volume_mute_toggle" => "I changed the speaker mute setting.",
        "volume_adjust" => "I adjusted the volume.",
        "read_clipboard" => "I read the clipboard.",
        "write_clipboard" | "browser_copy_page" => "I updated the clipboard.",
        "screen_inspect" => "I inspected the requested screen.",
        "web_search" => "I ran a web search.",
        "browser_read_page" => "I read a browser page.",
        "browser_list_tabs" => "I checked the open tabs.",
        "browser_act" => "I ran a browser task. Check the page for its final state.",
        "browser_navigate" | "open_url" => "I requested a page launch.",
        "browser_switch_tab" => "I switched tabs.",
        "browser_tab_control" => "I used a tab control.",
        "media_control"
            if r.data
                .as_ref()
                .is_some_and(|d| d["action"] == "Next" || d["action"] == "Previous") =>
        {
            "I requested a track change."
        }
        "browser_media" | "media_control" => "I used a media control.",
        "reminder_set" => "I confirmed a scheduled reminder.",
        "reminder_list" => "I checked your reminder schedule.",
        "file_find" => FILE_SEARCH,
        "file_open" => FILE_OPEN,
        "project_open" => "I requested a project folder launch.",
        "launch_app" => "I asked the desktop to open an app.",
        "delegate_task" => "I started a job. Check Activity for its status.",
        "control_job" => "The job controller accepted a request.",
        "get_job_details" | "list_jobs" => "I checked background jobs.",
        "memory_save" => "I saved a memory.",
        "memory_forget" => "I removed a memory.",
        "memory_search" | "memory_list" => "I checked saved memories.",
        "workspace_switch" => "I switched workspaces.",
        "window_move_workspace" => "I moved a window.",
        "window_toggle_fullscreen" => "I changed a window's display mode.",
        "window_close_active" | "close_video_player" => "I closed a window.",
        "window_press_escape" => "I sent Escape.",
        "window_focus_app" => "I brought a window to the front.",
        "brightness_adjust" => "I adjusted display brightness.",
        _ => "Another tool returned a result.",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::RiskClass;
    use serde_json::json;

    #[test]
    fn bounded_report_cannot_echo_provider_data_or_confirm_approvals() {
        let log = RecentActions::default();
        let mut event = ToolResult {
            name: "timer_set".into(),
            args: json!({"label":"MarkXTest"}),
            ok: true,
            risk: RiskClass::ExplicitOnly,
            exec_ms: 0,
            summary: "MarkXTest".into(),
            data: Some(json!({"overlay_minted":true})),
        };
        log.record(&[event.clone()]);
        assert!(log.summary().unwrap().contains("approval"));
        assert!(!log.summary().unwrap().contains("started"));
        event.data = None;
        log.record(&vec![event.clone(); LIMIT - 1]);
        event.ok = false;
        log.record(&[event]);
        let summary = log.summary().unwrap();
        assert_eq!(summary.matches("started").count(), LIMIT - 1);
        assert!(!summary.contains("MarkXTest") && !summary.contains("approval"));
        assert!(summary.contains("couldn't confirm"));
        for entry in log.0.lock().unwrap().iter_mut() {
            entry.0 = BootInstant::now();
        }
        assert!(log.summary().is_none());
        let mut log_items = log.0.lock().unwrap();
        for item in [
            "I started a timer.",
            FILE_SEARCH,
            FILE_OPEN,
            "I couldn't confirm a file launch.",
        ] {
            log_items.push_back((BootInstant::now() + WINDOW, item));
        }
        drop(log_items);
        let (full, spoken) = log.summaries(true);
        assert!(full.unwrap().contains(FILE_OPEN));
        assert_eq!(
            spoken.as_deref(),
            Some("I started a timer. I couldn't confirm a file launch.")
        );
        assert!(requested("Orca, what did you just do?"));
        assert!(!requested("What did you do with my draft?"));
        assert!(!requested("Repeat ‘what did you do?’"));
    }
}
