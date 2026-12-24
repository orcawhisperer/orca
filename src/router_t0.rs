use std::sync::OnceLock;

use chrono::{DateTime, Local};
use regex::Regex;
use serde_json::json;

use crate::tool_policy::{player_fullscreen_call, validate_app_name, withholds_action};
use crate::types::{action, DesktopContext, RouterDecision, RuntimeMode, ToolCall};
pub use crate::utterance::{is_bare_wake_transcript, strip_wake_prefix};
use crate::utterance::{normalize_command, trim_outer_punctuation};

pub use crate::memory_intent::{
    chat_note_request, excludes_saved_context, history_request, personal_memory_request,
    ChatNoteRequest, HistoryRequest,
};

struct CompiledPatterns {
    workspace_switch: Regex,
    window_move_workspace: Regex,
    focus_app: Regex,
    volume_relative: Regex,
    volume_set: Regex,
    brightness_set: Regex,
    reminder_with_msg: Regex,
    reminder_bare: Regex,
    timer_set_prefix: Regex,
    timer_set_for: Regex,
    timer_cancel_named: Regex,
    click_badge: Regex,
}

fn patterns() -> &'static CompiledPatterns {
    static PATTERNS: OnceLock<CompiledPatterns> = OnceLock::new();
    PATTERNS.get_or_init(|| CompiledPatterns {
        workspace_switch: Regex::new(
            r"^(?:(?:switch|go|jump|change|move|open)\s+(?:to\s+)?)?(?:workspace|desktop)\s+([a-z0-9-]+)$",
        )
        .expect("valid workspace_switch regex"),
        window_move_workspace: Regex::new(
            r"^(?:move|send)\s+(?:(?:this|the|active|current)\s+)?(?:window\s+)?to\s+(?:workspace|desktop)\s+([a-z0-9-]+)$",
        )
        .expect("valid window_move_workspace regex"),
        focus_app: Regex::new(r"^(?:focus(?:\s+on)?(?:\s+app)?|focus\s+window)\s+(.+)$")
            .expect("valid focus_app regex"),
        volume_relative: Regex::new(
            r"^(?:(?:(?:turn|bump) )?(?:(?:the|my) )?(?:(?:speaker|system) )?volume (up|down)|(?:turn |bump )?(up|down|raise|increase|lower|decrease) (?:(?:the|my) )?(?:(?:speaker|system) )?volume)(?: (.+))?$",
        )
        .expect("valid volume_relative regex"),
        volume_set: Regex::new(
            r"^(?:(?:set|change|put) (?:(?:the|my) )?)?(?:(?:speaker|system) )?volume(?: to| at)? ([a-z0-9% -]+)$",
        )
        .expect("valid volume_set regex"),
        brightness_set: Regex::new(
            r"^(?:(?:set|change|make|put|adjust|turn)\s+(?:(?:the|my)\s+)?)?(?:(?:screen|display)\s+)?brightness(?:\s+(?:to|at))?\s+([a-z0-9%\s-]+)$",
        )
        .expect("valid brightness_set regex"),
        reminder_with_msg: Regex::new(
            r"^(?:remind\s+me|set\s+(?:a\s+)?reminder)\s+(?:in|for)\s+([a-z0-9-]+(?:\s+[a-z0-9-]+)?)\s+(minute|minutes|min|mins|hour|hours|hr|hrs)\s+(?:to|about|for)\s+(.+)$",
        )
        .expect("valid reminder_with_msg regex"),
        reminder_bare: Regex::new(
            r"^(?:remind\s+me|set\s+(?:a\s+)?reminder)\s+(?:in|for)\s+([a-z0-9-]+(?:\s+[a-z0-9-]+)?)\s+(minute|minutes|min|mins|hour|hours|hr|hrs)$",
        )
        .expect("valid reminder_bare regex"),
        timer_set_prefix: Regex::new(
            r"^(?:set|start|create|add) (?:me )?(.+?) timer(?:,? (?:for|called|named|labeled|labelled) (.+))?$",
        )
        .expect("valid timer_set_prefix regex"),
        timer_set_for: Regex::new(
            r"^(?:(?:(?:set|start|create|add) (?:me )?(?:a |an )?)?(?:timer|countdown) (?:for|of)|count down(?: for)?) (.+?)(?:,? (?:for|called|named|labeled|labelled) (.+))?$",
        )
        .expect("valid timer_set_for regex"),
        timer_cancel_named: Regex::new(
            r"^(?:cancel|stop|delete|clear|remove)\s+(?:(?:my|the)\s+)?(.+?)\s+timer$",
        )
        .expect("valid timer_cancel_named regex"),
        click_badge: Regex::new(
            r"^click\s+(?:(?:number|badge)\s+)?([a-z0-9][a-z0-9\s-]*)$",
        )
        .expect("valid click_badge regex"),
    })
}

/// Deterministic Tier-0 voice command router (`$0`, `<2ms` parse).
/// Strips any leading wake prefix (`"hey orca"`, `"orca"`, `"hey jarvis"`),
/// matches fixed desktop commands, and escalates everything else to Gemini Flash.
pub fn route(transcript: &str) -> RouterDecision {
    route_at(transcript, Local::now())
}

fn has_class_token(lower: &str, token: &str) -> bool {
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|seg| seg == token)
}

/// Match application IDs exactly. A browser title, file path or unrelated
/// class containing the word "video" must never authorize a window close.
pub fn is_native_video_player(class: &str) -> bool {
    matches!(
        class.to_ascii_lowercase().as_str(),
        "omaview"
            | "mpv"
            | "io.mpv.mpv"
            | "vlc"
            | "org.videolan.vlc"
            | "celluloid"
            | "io.github.celluloid_player.celluloid"
            | "totem"
            | "org.gnome.totem"
            | "clapper"
            | "com.github.rafostar.clapper"
    )
}

/// Returns `true` when a Hyprland window class belongs to a Chromium-family browser
/// that can host the Orca MV3 browser bridge extension.
pub fn is_bridged_browser_window_class(class: &str) -> bool {
    let cls = class.trim();
    if cls.is_empty() {
        return false;
    }
    let lower = cls.to_ascii_lowercase();
    has_class_token(&lower, "brave")
        || has_class_token(&lower, "chromium")
        || has_class_token(&lower, "chrome")
        || has_class_token(&lower, "vivaldi")
        || has_class_token(&lower, "msedge")
        || lower == "edge"
        || (has_class_token(&lower, "microsoft") && has_class_token(&lower, "edge"))
}

/// Returns `true` when a Hyprland window class belongs to a web browser
/// (either a bridged Chromium-family browser or a non-bridged browser such as
/// Firefox, Zen, LibreWolf, or Arc). Uses delimiter-bounded token matching so
/// substrings like `"arc"` inside `"org.omarchy.*"` never match.
pub fn is_browser_window_class(window_class: Option<&str>) -> bool {
    let Some(cls) = window_class.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    if is_bridged_browser_window_class(cls) {
        return true;
    }
    let lower = cls.to_ascii_lowercase();
    has_class_token(&lower, "firefox")
        || has_class_token(&lower, "librewolf")
        || has_class_token(&lower, "zen")
        || lower == "arc"
        || lower == "arc-browser"
        || lower.ends_with(".arc")
}

/// Context-aware entry point matching the daemon pipeline signature.
/// Adds browser-window-scoped Tier-0 routes (`"scroll down"`, `"go back"`, `"close tab"`, etc.)
/// strictly when the active Hyprland window is a bridged Chromium-family browser so non-bridged
/// browsers (Firefox, Zen, LibreWolf) and Omarchy apps (`org.omarchy.*`) escalate cleanly to the
/// LLM instead of mutating Brave in the background.
pub fn route_with_context(transcript: &str, ctx: &DesktopContext) -> RouterDecision {
    let base = route(transcript);
    // A title is only a hint to inspect the active tab. It cannot choose a
    // background tab, an arbitrary destination, or an action by itself.
    if ctx
        .active_window_class
        .as_deref()
        .is_some_and(is_bridged_browser_window_class)
        && ctx.active_window_title.as_deref().is_some_and(|title| {
            title
                .split(" - ")
                .any(|part| part.trim().eq_ignore_ascii_case("youtube"))
        })
        && (matches!(&base, RouterDecision::EscalateToLlm)
            || matches!(&base, RouterDecision::Action { tool_call, .. } if tool_call.name == "window_toggle_fullscreen"))
    {
        if let Some(mut call) = player_fullscreen_call(strip_wake_prefix(transcript), true, None) {
            if let Some(args) = call.args.as_object_mut() {
                args.remove("tab_query");
            }
            return action("player_fullscreen_active", &call.name, call.args);
        }
    }
    if base != RouterDecision::EscalateToLlm || withholds_action(strip_wake_prefix(transcript)) {
        return base;
    }

    if ctx
        .active_window_class
        .as_deref()
        .is_some_and(is_bridged_browser_window_class)
    {
        let raw_stripped = strip_wake_prefix(transcript);
        if let Some(decision) = personal_memory_request(raw_stripped) {
            return decision;
        }
        let cleaned_original = trim_outer_punctuation(raw_stripped);
        let norm = normalize_command(cleaned_original);
        match norm.as_str() {
            "scroll to top" | "scroll to the top" | "go to top" | "go to the top"
            | "top of the page" | "top of page" | "back to top" | "back to the top" => {
                return action(
                    "browser_scroll_top",
                    "browser_act",
                    json!({ "goal": "scroll to top" }),
                );
            }
            "scroll to bottom"
            | "scroll to the bottom"
            | "scroll to the end"
            | "scroll to end"
            | "go to bottom"
            | "go to the bottom"
            | "go to the end"
            | "bottom of the page"
            | "bottom of page"
            | "end of the page" => {
                return action(
                    "browser_scroll_bottom",
                    "browser_act",
                    json!({ "goal": "scroll to bottom" }),
                );
            }
            "scroll down" | "scroll down the page" | "scroll the page down" => {
                return action(
                    "browser_scroll_down",
                    "browser_act",
                    json!({ "goal": "scroll down" }),
                );
            }
            "scroll up" | "scroll up the page" | "scroll the page up" => {
                return action(
                    "browser_scroll_up",
                    "browser_act",
                    json!({ "goal": "scroll up" }),
                );
            }
            "copy this page" | "copy this document" | "copy the page" | "copy the document"
            | "copy page content" | "copy page text" | "copy entire page" | "copy whole page"
            | "copy full page" => {
                return action("browser_copy_page", "browser_copy_page", json!({}));
            }
            "go back" | "navigate back" | "back a page" => {
                return action(
                    "browser_go_back",
                    "browser_tab_control",
                    json!({ "action": "go_back" }),
                );
            }
            "go forward" | "navigate forward" | "forward a page" => {
                return action(
                    "browser_go_forward",
                    "browser_tab_control",
                    json!({ "action": "go_forward" }),
                );
            }
            "refresh page" | "refresh this page" | "refresh the page" | "reload page"
            | "reload this page" | "reload the page" | "reload tab" | "reload this tab" => {
                return action(
                    "browser_reload_tab",
                    "browser_tab_control",
                    json!({ "action": "reload_tab" }),
                );
            }
            "close this tab"
            | "close tab"
            | "close the tab"
            | "close current tab"
            | "close the current tab"
            | "close the active tab"
            | "close active tab" => {
                return action(
                    "browser_close_tab",
                    "browser_tab_control",
                    json!({ "action": "close_tab" }),
                );
            }
            _ => {}
        }
    }

    RouterDecision::EscalateToLlm
}

/// Deterministic router parameterized by local time (for reproducible unit tests).
pub fn route_at(transcript: &str, now: DateTime<Local>) -> RouterDecision {
    let raw_stripped = strip_wake_prefix(transcript);
    if withholds_action(raw_stripped) {
        return RouterDecision::EscalateToLlm;
    }
    let cleaned_original = trim_outer_punctuation(raw_stripped);
    if cleaned_original.is_empty() {
        return RouterDecision::EscalateToLlm;
    }

    let norm = normalize_command(cleaned_original);
    if norm.is_empty() {
        return RouterDecision::EscalateToLlm;
    }

    // Limit polite forms to this small set of everyday requests. In particular,
    // do not turn a question about a destructive action into permission to run it.
    let request = polite_request(&norm);
    // 1. Playback / barge-in cancellation
    if let Some(rule_id) = match_cancel(request) {
        return RouterDecision::Cancel {
            rule_id: rule_id.to_string(),
        };
    }

    // Keep the stop path for existing jobs available even offline. "Stop"
    // alone affects the assistant, never a separate worker.
    match request {
        "stop the background job"
        | "cancel the background job"
        | "cancel my background job"
        | "stop my background job"
        | "cancel the background task"
        | "stop the background task"
        | "stop the running job"
        | "cancel the running job" => {
            return action(
                "cancel_background_job",
                "control_job",
                json!({"action": "cancel"}),
            );
        }
        "are any jobs running"
        | "are there any jobs running"
        | "are there any background jobs"
        | "are any background jobs running"
        | "what jobs are running"
        | "what background jobs are running"
        | "how many jobs are running"
        | "how many background jobs are running"
        | "is the background job still running"
        | "is my background job still running" => {
            return action(
                "active_job_count",
                "get_job_details",
                json!({"active_only": true}),
            );
        }
        _ => {}
    }

    // 1b. Explicit conversation thread reset ("new topic", "reset conversation")
    if let Some(rule_id) = match_reset_thread(&norm) {
        return RouterDecision::ResetThread {
            rule_id: rule_id.to_string(),
        };
    }

    // 1c. Explicit Full-Duplex Conversation Mode toggles ("conversation mode", "exit conversation mode")
    if let Some((rule_id, enabled)) = match_conversation_mode(&norm) {
        return RouterDecision::SetConversationMode {
            rule_id: rule_id.to_string(),
            enabled,
        };
    }

    // 1d. Explicit Runtime Mode switching ("switch to local mode", "use cloud mode", "enable hybrid mode")
    if let Some((rule_id, mode)) = match_runtime_mode(&norm) {
        return RouterDecision::SetRuntimeMode {
            rule_id: rule_id.to_string(),
            mode,
        };
    }

    // A barge-in and a clock question can share one transcription. Only
    // consume the interruption marker for read-only clock/date replies.
    let clock = ["stop. ", "stop, ", "stop ", "wait, ", "wait "]
        .iter()
        .find_map(|prefix| request.strip_prefix(prefix))
        .unwrap_or(request);
    if let Some(reply) = clock_reply(clock, now).or_else(|| clock_correction(clock, now)) {
        return reply;
    }

    // 3. Battery status (read-only desktop grounding focused on battery)
    if matches!(
        request,
        "battery"
            | "battery status"
            | "battery level"
            | "battery percentage"
            | "check battery"
            | "check the battery"
            | "how much battery"
            | "how much battery do i have"
            | "how much battery is left"
            | "what's my battery"
            | "whats my battery"
            | "what is my battery"
            | "what's the battery"
            | "what is the battery"
    ) {
        return action(
            "battery_status",
            "get_desktop_status",
            json!({ "section": "battery" }),
        );
    }

    // 4. Exact-match fixed commands (fast path)
    if let Some(call) = focused_control(transcript) {
        return action(&call.name, &call.name, call.args);
    }
    if let Some(call) = player_fullscreen_call(request, false, None) {
        return action("player_fullscreen", &call.name, call.args);
    }
    if let Some(decision) = named_transport(request) {
        return decision;
    }
    if let Some(decision) = match_exact_actions(&norm) {
        return decision;
    }

    if request != norm {
        if let Some(action) = match_exact_actions(request) {
            if matches!(&action, RouterDecision::Action { tool_call, .. } if matches!(tool_call.name.as_str(), "volume_adjust" | "volume_mute_toggle" | "mic_mute_toggle" | "nightlight_toggle" | "dnd_toggle" | "brightness_adjust" | "media_control"))
            {
                return action;
            }
        }
    }
    let p = patterns();

    // 5. Move window to workspace 1..=10 (check BEFORE workspace_switch!)
    if let Some(caps) = p.window_move_workspace.captures(&norm) {
        if let Some(ws) = parse_workspace_token(&caps[1]) {
            return action(
                "window_move_workspace",
                "window_move_workspace",
                json!({ "workspace": ws }),
            );
        }
        return RouterDecision::EscalateToLlm;
    }

    // 6. Switch workspace 1..=10
    if let Some(caps) = p.workspace_switch.captures(&norm) {
        if let Some(ws) = parse_workspace_token(&caps[1]) {
            return action(
                "workspace_switch",
                "workspace_switch",
                json!({ "workspace": ws }),
            );
        }
        return RouterDecision::EscalateToLlm;
    }

    // 7. Volume relative by N ("volume up 10", "turn volume down 15 percent")
    //    Never intercept in-browser/web media player commands (e.g. "YouTube", "video", "player").
    if !mentions_web_media_player(&norm) {
        if let Some(caps) = p.volume_relative.captures(request) {
            let Some(direction) = caps.get(1).or_else(|| caps.get(2)) else {
                return RouterDecision::EscalateToLlm;
            };
            let up = matches!(direction.as_str(), "up" | "raise" | "increase");
            let amount = caps.get(3).map_or("", |m| m.as_str());
            if matches!(
                amount,
                "" | "a little"
                    | "a little bit"
                    | "a bit"
                    | "a touch"
                    | "a notch"
                    | "one notch"
                    | "one step"
                    | "by one step"
            ) {
                return volume_step(up);
            }
            if let Some(n) = parse_percent_phrase(amount.strip_prefix("by ").unwrap_or(amount)) {
                if (1..=100).contains(&n) {
                    let (rule, delta) = if up {
                        ("volume_up_delta", format!("+{n}"))
                    } else {
                        ("volume_down_delta", format!("-{n}"))
                    };
                    return action(rule, "volume_adjust", json!({ "delta": delta }));
                }
            }
            return RouterDecision::EscalateToLlm;
        }

        // 8. Set volume to N% ("set volume 50", "volume fifty percent")
        if let Some(caps) = p.volume_set.captures(request) {
            if let Some(n) = parse_percent_phrase(&caps[1]) {
                if n <= 100 {
                    return action(
                        "volume_set",
                        "volume_adjust",
                        json!({ "delta": format!("{n}%") }),
                    );
                }
            }
            return RouterDecision::EscalateToLlm;
        }
    }

    // 9. Set brightness to N% ("brightness 70 percent", "set brightness to fifty")
    if let Some(caps) = p.brightness_set.captures(request) {
        if let Some(n) = parse_percent_phrase(&caps[1]) {
            if n <= 100 {
                return action(
                    "brightness_set",
                    "brightness_adjust",
                    json!({ "value": format!("{n}%") }),
                );
            }
        }
        return RouterDecision::EscalateToLlm;
    }

    // A count needs only the local scheduler. Never send reminder messages
    // to the planner to answer a simple status question.
    if matches!(
        request,
        "show reminders"
            | "show my reminders"
            | "list reminders"
            | "list my reminders"
            | "what reminders do i have"
            | "do i have any reminders"
            | "how many reminders do i have"
            | "how many reminders are active"
            | "how many active reminders do i have"
    ) {
        let rule = if request.starts_with("how many ") || request.starts_with("do i ") {
            "reminder_count"
        } else {
            "reminder_list"
        };
        return action(rule, "reminder_list", json!({}));
    }

    // 10. Reminder with message ("remind me in 15 minutes to check the oven")
    if let Some(caps) = p.reminder_with_msg.captures(&norm) {
        if let Some(minutes) = parse_duration_minutes(&caps[1], &caps[2]) {
            if crate::utterance::ambiguous_write_detail(&caps[3]) {
                return RouterDecision::DirectReply {
                    rule_id: "reminder_clarify".into(),
                    reply:
                        "I haven’t set a reminder. Please give me one time and one short message."
                            .into(),
                };
            }
            // Preserve original casing from cleaned_original when possible.
            let msg = extract_original_reminder_tail(cleaned_original, &caps[3]);
            if !msg.is_empty() && !msg.starts_with('-') && msg.len() <= 240 {
                return action(
                    "reminder_set",
                    "reminder_set",
                    json!({ "minutes": minutes, "message": msg }),
                );
            }
        }
        return RouterDecision::EscalateToLlm;
    }

    // 11. Bare reminder ("remind me in 5 minutes")
    if let Some(caps) = p.reminder_bare.captures(&norm) {
        if let Some(minutes) = parse_duration_minutes(&caps[1], &caps[2]) {
            return action(
                "reminder_set",
                "reminder_set",
                json!({ "minutes": minutes, "message": "" }),
            );
        }
        return RouterDecision::EscalateToLlm;
    }

    if matches!(
        request,
        "set a timer"
            | "start a countdown"
            | "set a countdown"
            | "start a timer"
            | "set me a timer"
            | "start me a timer"
            | "set timer"
            | "start timer"
    ) {
        return timer_clarify();
    }

    // 11b. Countdown timers ("set a 5 minute timer [for pasta]", "start a 30 second timer")
    if let Some((caps, amount_first)) = p
        .timer_set_for
        .captures(request)
        .map(|m| (m, false))
        .or_else(|| p.timer_set_prefix.captures(request).map(|m| (m, true)))
    {
        let raw_duration = &caps[1];
        if let Some(corrected) = timer_correction(raw_duration) {
            // An edit cannot silently lose a named timer's label.
            return if caps.get(2).is_some() {
                timer_clarify()
            } else {
                corrected
            };
        }
        if let Some(duration_secs) = parse_duration(raw_duration).or_else(|| {
            // "Set a five-minute timer" has an article preceding the duration.
            // Only strip it in the prefix form, never in a duration-only reply.
            if amount_first {
                parse_duration(
                    raw_duration
                        .strip_prefix("a ")
                        .or_else(|| raw_duration.strip_prefix("an "))?,
                )
            } else {
                None
            }
        }) {
            let mut args = serde_json::Map::new();
            args.insert("duration_secs".to_string(), json!(duration_secs));
            if let Some(m) = caps.get(2) {
                // A repair after a label must never schedule the original
                // duration under a label such as "tea, actually 15 minutes".
                if let Some(clarification) = timer_label_clarification(m.as_str()) {
                    return clarification;
                }
                let raw_label = extract_original_reminder_tail(cleaned_original, m.as_str());
                let trimmed = raw_label.trim();
                if !trimmed.is_empty() && !trimmed.starts_with('-') && trimmed.chars().count() <= 64
                {
                    args.insert("label".to_string(), json!(trimmed));
                } else {
                    return repeat_countdown();
                }
            }
            return action("timer_set", "timer_set", serde_json::Value::Object(args));
        }
        // The command shape is clear but the duration isn't. Keep it
        // local for both “timer for …” and “… minute timer”.
        return repeat_countdown();
    }
    if unclear_countdown(request) {
        return repeat_countdown();
    }

    // 11c. Cancel a named countdown timer ("cancel pasta timer", "stop the coffee timer")
    if let Some(caps) = p.timer_cancel_named.captures(&norm) {
        let candidate = caps[1].trim();
        if matches!(candidate, "all" | "every" | "all my") {
            return action(
                "timer_cancel_all",
                "timer_cancel",
                json!({ "target": "all" }),
            );
        }
        if matches!(candidate, "my" | "the" | "active" | "current" | "running") {
            return action("timer_cancel", "timer_cancel", json!({}));
        }
        if !candidate.is_empty()
            && !candidate.starts_with('-')
            && candidate.chars().count() <= 64
            && !candidate.contains("reminder")
        {
            let orig_label = extract_original_timer_target(cleaned_original, candidate);
            return action(
                "timer_cancel_named",
                "timer_cancel",
                json!({ "target": orig_label }),
            );
        }
        return RouterDecision::EscalateToLlm;
    }

    // 12. Click numbered browser badge ("click 14", "click number fourteen")
    if let Some(caps) = p.click_badge.captures(&norm) {
        if let Some(num) = parse_badge_number(&caps[1]) {
            return action(
                "browser_badges_click",
                "browser_badges",
                json!({ "action": "click", "num": num }),
            );
        }
    }

    // 13. Focus app ("focus firefox", "focus slack", "focus app ghostty")
    if let Some(caps) = p.focus_app.captures(&norm) {
        let candidate = caps[1].trim();
        if is_plausible_focus_app_target(candidate) {
            if let Ok(app_name) = validate_app_name(candidate) {
                return action(
                    "window_focus_app",
                    "window_focus_app",
                    json!({ "app_name": app_name }),
                );
            }
        }
    }

    // 14. Local file lookup ("where is my resume", "find movie interstellar", "find pdf kubernetes")
    if let Some(name) = crate::projects::open_request(&norm) {
        return action("project_open", "project_open", json!({"name": name}));
    }
    if let Some(decision) = match_local_file_find(request) {
        return decision;
    }

    RouterDecision::EscalateToLlm
}

fn volume_step(up: bool) -> RouterDecision {
    let (rule, delta) = if up {
        ("volume_up", "raise")
    } else {
        ("volume_down", "lower")
    };
    action(rule, "volume_adjust", json!({ "delta": delta }))
}

fn match_cancel(norm: &str) -> Option<&'static str> {
    match norm {
        "stop" | "stop talking" | "stop speaking" | "stop listening" | "stop now"
        | "stop answering" | "wait, stop" | "wait stop" | "stop there" | "stop for a second"
        | "that's enough" | "that is enough" => Some("cancel_stop"),
        "shut up" | "be quiet" | "quiet" => Some("cancel_shut_up"),
        "cancel"
        | "cancel that"
        | "cancel this"
        | "cancel it"
        | "cancel that request"
        | "cancel the request"
        | "no, cancel"
        | "no cancel"
        | "abort" => Some("cancel_cancel"),
        "never mind"
        | "nevermind"
        | "actually never mind"
        | "actually, never mind"
        | "actually nevermind"
        | "no, never mind"
        | "no never mind"
        | "actually, nevermind" => Some("cancel_never_mind"),
        _ => None,
    }
}

fn match_reset_thread(norm: &str) -> Option<&'static str> {
    match norm {
        "new topic"
        | "start a new topic"
        | "start new topic"
        | "reset conversation"
        | "reset the conversation"
        | "reset thread"
        | "clear conversation"
        | "clear history"
        | "forget that"
        | "start over" => Some("reset_thread"),
        _ => None,
    }
}

fn match_conversation_mode(norm: &str) -> Option<(&'static str, bool)> {
    match norm {
        "conversation mode"
        | "start conversation mode"
        | "enable conversation mode"
        | "turn on conversation mode"
        | "enter conversation mode"
        | "duplex mode"
        | "start duplex mode"
        | "enable duplex mode"
        | "full duplex mode"
        | "full-duplex mode" => Some(("conversation_mode_on", true)),
        "exit conversation mode"
        | "stop conversation mode"
        | "disable conversation mode"
        | "turn off conversation mode"
        | "leave conversation mode"
        | "end conversation mode"
        | "exit duplex mode"
        | "stop duplex mode"
        | "disable duplex mode"
        | "turn off duplex mode" => Some(("conversation_mode_off", false)),
        _ => None,
    }
}

fn match_runtime_mode(norm: &str) -> Option<(&'static str, RuntimeMode)> {
    match norm {
        "switch to local mode"
        | "use local mode"
        | "enable local mode"
        | "enter local mode"
        | "turn on local mode"
        | "go to local mode"
        | "local mode" => Some(("runtime_mode_local", RuntimeMode::Local)),
        "switch to hybrid mode"
        | "use hybrid mode"
        | "enable hybrid mode"
        | "enter hybrid mode"
        | "turn on hybrid mode"
        | "go to hybrid mode"
        | "hybrid mode" => Some(("runtime_mode_hybrid", RuntimeMode::Hybrid)),
        "switch to cloud mode"
        | "use cloud mode"
        | "enable cloud mode"
        | "enter cloud mode"
        | "turn on cloud mode"
        | "go to cloud mode"
        | "cloud mode" => Some(("runtime_mode_cloud", RuntimeMode::Cloud)),
        _ => None,
    }
}

/// An explicit transport command can name a player. Do not treat a song,
/// a search, a URL, or a request for a specific track as a generic Play.
pub(crate) fn transport_for(request: &str, player: &str) -> Option<RouterDecision> {
    let rest = request.strip_suffix(player)?.strip_suffix(' ')?;
    let transport = [" on", " in", " using", " with"]
        .iter()
        .find_map(|preposition| rest.strip_suffix(preposition))
        .unwrap_or(rest);
    let mut action = match_exact_actions(transport)?;
    let RouterDecision::Action { tool_call, .. } = &mut action else {
        return None;
    };
    if tool_call.name != "media_control" {
        return None;
    }
    tool_call.args["player"] = json!(player);
    Some(action)
}

fn named_transport(request: &str) -> Option<RouterDecision> {
    let (_, player) = request.rsplit_once(' ')?;
    if matches!(
        player,
        "spotify"
            | "vlc"
            | "mpv"
            | "elisa"
            | "rhythmbox"
            | "audacious"
            | "strawberry"
            | "clementine"
    ) {
        transport_for(request, player)
    } else {
        None
    }
}

fn match_exact_actions(norm: &str) -> Option<RouterDecision> {
    match norm {
        // Direct app focus aliases (resolved against live open apps in actions.rs)
        "focus terminal"
        | "focus my terminal"
        | "focus the terminal"
        | "focus on terminal"
        | "focus on my terminal"
        | "switch to terminal"
        | "switch to my terminal"
        | "go to terminal"
        | "go to my terminal" => Some(action(
            "focus_terminal",
            "window_focus_app",
            json!({ "app_name": "terminal" }),
        )),

        "focus browser"
        | "focus my browser"
        | "focus the browser"
        | "focus on browser"
        | "focus on my browser"
        | "switch to browser"
        | "switch to my browser"
        | "go to browser"
        | "go to my browser" => Some(action(
            "focus_browser",
            "window_focus_app",
            json!({ "app_name": "browser" }),
        )),

        "focus files"
        | "focus my files"
        | "focus the files"
        | "focus file manager"
        | "focus my file manager"
        | "focus the file manager"
        | "switch to files"
        | "switch to file manager" => Some(action(
            "focus_files",
            "window_focus_app",
            json!({ "app_name": "files" }),
        )),

        "focus editor"
        | "focus my editor"
        | "focus the editor"
        | "switch to editor"
        | "switch to my editor" => Some(action(
            "focus_editor",
            "window_focus_app",
            json!({ "app_name": "editor" }),
        )),

        // Direct allowlisted app launches (<5ms local T0)
        "open terminal" | "open a terminal" | "open my terminal" | "open the terminal"
        | "launch terminal" | "launch a terminal" | "new terminal" => Some(action(
            "launch_terminal",
            "launch_app",
            json!({ "app": "terminal" }),
        )),

        "open browser" | "open a browser" | "open my browser" | "open the browser"
        | "launch browser" | "launch a browser" => Some(action(
            "launch_browser",
            "launch_app",
            json!({ "app": "browser" }),
        )),

        "open files"
        | "open my files"
        | "open the files"
        | "open file manager"
        | "open my file manager"
        | "open the file manager"
        | "launch files"
        | "launch file manager" => Some(action(
            "launch_files",
            "launch_app",
            json!({ "app": "files" }),
        )),

        "open editor" | "open my editor" | "open the editor" | "launch editor" => Some(action(
            "launch_editor",
            "launch_app",
            json!({ "app": "editor" }),
        )),

        // Windows & Layout
        "fullscreen" | "full screen" | "toggle fullscreen" | "toggle full screen" => Some(action(
            "window_toggle_fullscreen",
            "window_toggle_fullscreen",
            json!({ "action": "toggle" }),
        )),

        "enter fullscreen"
        | "enter full screen"
        | "go fullscreen"
        | "go full screen"
        | "make fullscreen"
        | "make full screen"
        | "make this fullscreen"
        | "make this full screen" => Some(action(
            "window_enter_fullscreen",
            "window_toggle_fullscreen",
            json!({ "action": "set" }),
        )),

        "exit fullscreen" | "exit full screen" | "leave fullscreen" | "leave full screen"
        | "unfullscreen" | "un-fullscreen" => Some(action(
            "window_exit_fullscreen",
            "window_toggle_fullscreen",
            json!({ "action": "unset" }),
        )),

        "maximize"
        | "maximize window"
        | "maximize this window"
        | "maximize the window"
        | "full width"
        | "make full width"
        | "make this full width" => Some(action(
            "window_toggle_maximized",
            "window_toggle_fullscreen",
            json!({ "mode": "maximized" }),
        )),

        "toggle layout"
        | "switch layout"
        | "change layout"
        | "next layout"
        | "cycle layout"
        | "toggle workspace layout" => Some(action(
            "workspace_layout_toggle",
            "workspace_layout_toggle",
            json!({}),
        )),

        // Implicit volume requests. With an active browser, the daemon
        // asks which sound source to change instead of choosing one.
        "make it louder"
        | "make it a little louder"
        | "make the sound a little louder"
        | "make the sound a bit louder"
        | "turn the sound up"
        | "make it a bit louder"
        | "make it a little bit louder"
        | "a little louder"
        | "a bit louder"
        | "a little bit louder"
        | "turn it up"
        | "turn it up a bit"
        | "turn it up a little"
        | "turn it up a notch"
        | "louder" => Some(volume_step(true)),

        "make it quieter"
        | "make it softer"
        | "make it a little quieter"
        | "make the sound a little quieter"
        | "make the sound a bit quieter"
        | "turn the sound down"
        | "make it a bit quieter"
        | "make it a little bit quieter"
        | "a little quieter"
        | "a bit quieter"
        | "a little bit quieter"
        | "turn it down"
        | "turn it down a bit"
        | "turn it down a little"
        | "turn it down a notch"
        | "quieter"
        | "softer" => Some(volume_step(false)),

        "mute" | "mute audio" | "mute sound" | "mute volume" | "mute speakers"
        | "mute the audio" | "mute the sound" | "mute the volume" | "mute the speakers"
        | "mute my speakers" => Some(action(
            "volume_mute",
            "volume_mute_toggle",
            json!({ "action": "mute" }),
        )),

        "unmute"
        | "unmute audio"
        | "unmute sound"
        | "unmute volume"
        | "unmute speakers"
        | "unmute the audio"
        | "unmute the sound"
        | "unmute the volume"
        | "unmute the speakers"
        | "unmute my speakers" => Some(action(
            "volume_unmute",
            "volume_mute_toggle",
            json!({ "action": "unmute" }),
        )),

        "toggle mute" | "toggle audio mute" => Some(action(
            "volume_mute_toggle",
            "volume_mute_toggle",
            json!({ "action": "toggle" }),
        )),

        // Mic mute
        "mute mic"
        | "mute the mic"
        | "mute my mic"
        | "mute microphone"
        | "mute the microphone"
        | "mute my microphone" => Some(action(
            "mic_mute_toggle",
            "mic_mute_toggle",
            json!({"action":"mute"}),
        )),
        "unmute mic"
        | "unmute the mic"
        | "unmute my mic"
        | "unmute microphone"
        | "unmute the microphone"
        | "unmute my microphone" => Some(action(
            "mic_mute_toggle",
            "mic_mute_toggle",
            json!({"action":"unmute"}),
        )),
        "toggle mic" | "toggle mic mute" | "toggle microphone" | "toggle microphone mute" => {
            Some(action(
                "mic_mute_toggle",
                "mic_mute_toggle",
                json!({"action":"toggle"}),
            ))
        }

        // Media playback (MPRIS)
        "play"
        | "resume"
        | "play music"
        | "resume music"
        | "resume playback"
        | "play playback"
        | "play the music"
        | "resume the music"
        | "resume my music"
        | "play my music"
        | "play media"
        | "resume media"
        | "resume the playback" => Some(action(
            "media_play",
            "media_control",
            json!({ "action": "play" }),
        )),
        "pause" | "pause music" | "pause media" | "pause playback" | "pause the music"
        | "pause my music" | "pause the playback" => Some(action(
            "media_pause",
            "media_control",
            json!({ "action": "pause" }),
        )),
        "play pause" | "play/pause" | "toggle playback" | "toggle music" => Some(action(
            "media_play_pause",
            "media_control",
            json!({ "action": "play_pause" }),
        )),
        "next track"
        | "next song"
        | "skip track"
        | "skip song"
        | "next media"
        | "skip to the next track"
        | "skip this track"
        | "skip this song" => Some(action(
            "media_next",
            "media_control",
            json!({ "action": "next" }),
        )),
        "previous track" | "previous song" | "prev track" | "last track" | "last song"
        | "previous media" => Some(action(
            "media_previous",
            "media_control",
            json!({ "action": "previous" }),
        )),

        // Display brightness
        "brightness up"
        | "turn brightness up"
        | "turn the brightness up"
        | "turn up brightness"
        | "turn up the brightness"
        | "increase brightness"
        | "increase the brightness"
        | "raise brightness"
        | "raise the brightness"
        | "brighter"
        | "make the screen brighter"
        | "make my screen brighter"
        | "make the display brighter"
        | "screen brighter" => Some(action(
            "brightness_up",
            "brightness_adjust",
            json!({ "value": "+10%" }),
        )),

        "brightness down"
        | "turn brightness down"
        | "turn the brightness down"
        | "turn down brightness"
        | "turn down the brightness"
        | "decrease brightness"
        | "decrease the brightness"
        | "lower brightness"
        | "lower the brightness"
        | "make the screen dimmer"
        | "make my screen dimmer"
        | "make the display dimmer"
        | "dimmer" => Some(action(
            "brightness_down",
            "brightness_adjust",
            json!({ "value": "10%-" }),
        )),

        "dim screen" | "dim the screen" | "dim display" | "dim the display" => Some(action(
            "brightness_dim",
            "brightness_adjust",
            json!({ "value": "15%-" }),
        )),

        "brighten screen" | "brighten the screen" | "brighten display" | "brighten the display" => {
            Some(action(
                "brightness_brighten",
                "brightness_adjust",
                json!({ "value": "+15%" }),
            ))
        }

        "max brightness"
        | "full brightness"
        | "maximum brightness"
        | "set brightness to max"
        | "set brightness to full"
        | "brightness max"
        | "brightness full" => Some(action(
            "brightness_max",
            "brightness_adjust",
            json!({ "value": "100%" }),
        )),

        "half brightness" | "set brightness to half" | "brightness half" => Some(action(
            "brightness_half",
            "brightness_adjust",
            json!({ "value": "50%" }),
        )),

        "minimum brightness"
        | "min brightness"
        | "lowest brightness"
        | "set brightness to minimum"
        | "set brightness to min"
        | "brightness min"
        | "brightness minimum" => Some(action(
            "brightness_min",
            "brightness_adjust",
            json!({ "value": "10%" }),
        )),

        // Everyday Omarchy / Monitor / Window / Audio T0 reflexes
        "next wallpaper"
        | "change wallpaper"
        | "change the wallpaper"
        | "switch wallpaper"
        | "new wallpaper" => Some(action(
            "wallpaper_next",
            "omarchy_utility",
            json!({ "action": "wallpaper_next" }),
        )),

        "switch audio output"
        | "switch audio"
        | "next audio output"
        | "cycle audio output"
        | "switch sound output" => Some(action(
            "audio_switch_next",
            "audio_device",
            json!({ "action": "switch_next" }),
        )),

        "what's the weather"
        | "whats the weather"
        | "what is the weather"
        | "weather"
        | "local weather"
        | "check weather"
        | "check the weather" => Some(action(
            "weather_status",
            "omarchy_utility",
            json!({ "action": "weather" }),
        )),

        "start screen recording"
        | "start recording screen"
        | "record screen"
        | "record the screen" => Some(action(
            "screenrecord_start",
            "omarchy_utility",
            json!({ "action": "screenrecord", "mode": "start" }),
        )),

        "stop screen recording" | "stop recording screen" | "stop recording" => Some(action(
            "screenrecord_stop",
            "omarchy_utility",
            json!({ "action": "screenrecord", "mode": "stop" }),
        )),

        "toggle screen recording" | "screen recording" => Some(action(
            "screenrecord_toggle",
            "omarchy_utility",
            json!({ "action": "screenrecord", "mode": "toggle" }),
        )),

        "swap monitors"
        | "swap the monitors"
        | "swap monitor sides"
        | "switch monitor layout"
        | "switch monitor layout from left to right"
        | "flip monitors"
        | "flip monitor sides" => Some(action(
            "monitor_swap_sides",
            "monitor_control",
            json!({ "action": "swap_sides" }),
        )),

        "toggle gaps" | "toggle window gaps" => Some(action(
            "window_toggle_gaps",
            "window_arrange",
            json!({ "action": "toggle_gaps" }),
        )),

        "float this window"
        | "float window"
        | "float the window"
        | "floating mode"
        | "switch to floating mode"
        | "window to floating mode" => Some(action(
            "window_set_floating",
            "window_arrange",
            json!({ "action": "set_floating" }),
        )),

        "tiling mode"
        | "switch to tiling mode"
        | "window to tiling mode"
        | "tile this window"
        | "unfloat window"
        | "unfloat this window" => Some(action(
            "window_set_tiled",
            "window_arrange",
            json!({ "action": "set_tiled" }),
        )),

        "toggle floating" | "toggle window floating" => Some(action(
            "window_toggle_floating",
            "window_arrange",
            json!({ "action": "toggle_floating" }),
        )),

        "pop out window" | "pop out this window" | "pop out the window" | "pop this window out" => {
            Some(action(
                "window_pop_out",
                "window_arrange",
                json!({ "action": "pop_out" }),
            ))
        }

        // Explicit-only system suspend (never exposed to LLM)
        "suspend computer"
        | "suspend the computer"
        | "suspend my computer"
        | "suspend system"
        | "suspend the system"
        | "put computer to sleep"
        | "put the computer to sleep"
        | "put my computer to sleep" => Some(action("system_suspend", "system_suspend", json!({}))),

        // Only explicit toggles invert a setting. Repeating an on/off
        // request should leave notifications and the display unchanged.
        "toggle nightlight" | "toggle night light" => {
            Some(action("nightlight_toggle", "nightlight_toggle", json!({})))
        }
        "nightlight"
        | "night light"
        | "turn on nightlight"
        | "turn on night light"
        | "turn on the night light"
        | "turn on the nightlight"
        | "nightlight on"
        | "night light on"
        | "turn nightlight on"
        | "turn night light on"
        | "enable nightlight"
        | "enable night light" => Some(action(
            "nightlight_toggle",
            "nightlight_toggle",
            json!({"state":"on"}),
        )),
        "turn off nightlight"
        | "turn off night light"
        | "turn off the night light"
        | "turn off the nightlight"
        | "nightlight off"
        | "night light off"
        | "turn nightlight off"
        | "turn night light off"
        | "disable nightlight"
        | "disable night light" => Some(action(
            "nightlight_toggle",
            "nightlight_toggle",
            json!({"state":"off"}),
        )),

        "toggle do not disturb" | "toggle dnd" | "toggle notifications" => {
            Some(action("dnd_toggle", "dnd_toggle", json!({})))
        }
        "do not disturb"
        | "dnd"
        | "turn on do not disturb"
        | "turn do not disturb on"
        | "turn on dnd"
        | "turn dnd on"
        | "enable do not disturb"
        | "enable dnd"
        | "dnd on"
        | "do not disturb on"
        | "silence notifications"
        | "mute notifications"
        | "mute my notifications"
        | "silence my notifications" => {
            Some(action("dnd_toggle", "dnd_toggle", json!({"state":"on"})))
        }
        "turn off do not disturb"
        | "turn do not disturb off"
        | "turn off dnd"
        | "turn dnd off"
        | "disable do not disturb"
        | "disable dnd"
        | "dnd off"
        | "do not disturb off"
        | "unsilence notifications"
        | "unmute notifications"
        | "unmute my notifications"
        | "unsilence my notifications" => {
            Some(action("dnd_toggle", "dnd_toggle", json!({"state":"off"})))
        }

        // Screenshots
        "screenshot"
        | "take screenshot"
        | "take a screenshot"
        | "capture screen"
        | "capture screenshot"
        | "fullscreen screenshot"
        | "take a fullscreen screenshot" => Some(action(
            "screenshot_fullscreen",
            "screenshot_take",
            json!({ "mode": "fullscreen" }),
        )),

        "region screenshot"
        | "screenshot region"
        | "take a region screenshot"
        | "capture region" => Some(action(
            "screenshot_region",
            "screenshot_take",
            json!({ "mode": "region" }),
        )),

        "window screenshot"
        | "screenshot window"
        | "screenshot windows"
        | "take a window screenshot" => Some(action(
            "screenshot_windows",
            "screenshot_take",
            json!({ "mode": "windows" }),
        )),

        // Lock screen
        "lock screen" | "lock the screen" | "lock my screen" | "lock computer"
        | "lock the computer" | "lock my computer" | "lock system" => {
            Some(action("system_lock", "system_lock", json!({})))
        }

        // Native browser voice controls (low-ambiguity T0 fast path)
        "show numbers" | "show browser numbers" | "show badges" | "show browser badges" => {
            Some(action(
                "browser_badges_show",
                "browser_badges",
                json!({ "action": "show" }),
            ))
        }

        "hide numbers" | "hide browser numbers" | "hide badges" | "hide browser badges" => {
            Some(action(
                "browser_badges_hide",
                "browser_badges",
                json!({ "action": "hide" }),
            ))
        }

        "preview this page" | "show me the page text" | "show this page in orca" => {
            Some(action("page_preview", "browser_read_page", json!({})))
        }

        "list browser tabs"
        | "list open browser tabs"
        | "what tabs are open"
        | "what browser tabs are open"
        | "which tabs are open" => {
            Some(action("browser_list_tabs", "browser_list_tabs", json!({})))
        }

        // M5: Usage metrics, personal memories, timers & local routines ($0 instant T0)
        "show my usage"
        | "show usage"
        | "usage stats"
        | "usage metrics"
        | "my usage"
        | "usage"
        | "today's usage"
        | "todays usage"
        | "daily usage"
        | "how much did i spend today"
        | "how much have i spent today"
        | "how much did i spend" => Some(action(
            "usage_metrics_today",
            "get_usage_metrics",
            json!({ "window": "today" }),
        )),

        "weekly usage"
        | "usage this week"
        | "7 day usage"
        | "seven day usage"
        | "how much did i spend this week" => Some(action(
            "usage_metrics_7d",
            "get_usage_metrics",
            json!({ "window": "7d" }),
        )),

        "monthly usage"
        | "usage this month"
        | "30 day usage"
        | "thirty day usage"
        | "how much did i spend this month" => Some(action(
            "usage_metrics_30d",
            "get_usage_metrics",
            json!({ "window": "30d" }),
        )),

        "all time usage" | "all-time usage" | "total usage" => Some(action(
            "usage_metrics_all",
            "get_usage_metrics",
            json!({ "window": "all" }),
        )),

        _ if crate::memory_intent::list_request(norm) => {
            Some(action("memory_list", "memory_list", json!({})))
        }

        "show timers"
        | "show my timers"
        | "list timers"
        | "list my timers"
        | "active timers"
        | "what timers are running"
        | "check timers"
        | "check my timers"
        | "my timers" => Some(action("timer_list", "timer_list", json!({}))),

        "cancel timer"
        | "cancel my timer"
        | "cancel the timer"
        | "cancel active timer"
        | "stop timer"
        | "stop my timer"
        | "stop the timer" => Some(action("timer_cancel", "timer_cancel", json!({}))),

        "cancel all timers" | "cancel timers" | "cancel my timers" | "stop all timers"
        | "clear all timers" | "clear timers" => Some(action(
            "timer_cancel_all",
            "timer_cancel",
            json!({ "target": "all" }),
        )),

        "list my routines"
        | "show my routines"
        | "list routines"
        | "show routines"
        | "what are my routines"
        | "my routines" => Some(action("routine_list", "routine_list", json!({}))),

        // M7B: Local file index status & progress ($0 instant T0; exact-matched to avoid
        // false positives on git/stock/array/database index questions).
        "file index status"
        | "show file index"
        | "show my file index"
        | "show the file index"
        | "show file index status"
        | "how is my file index"
        | "how's my file index"
        | "hows my file index"
        | "is file indexing done"
        | "is the file index done"
        | "is my file index done"
        | "is file indexing ready"
        | "is the file index ready"
        | "is my file index ready"
        | "file indexing progress"
        | "file index progress"
        | "file indexing status"
        | "check file index"
        | "check my file index"
        | "check the file index"
        | "check file index status"
        | "index status" => Some(action("file_index_status", "file_index_status", json!({}))),

        _ => None,
    }
}

/// A closed set shared by the local router and Live speech. The target and
/// operation come from this utterance only, never a tool argument or history.
pub(crate) fn focused_control(transcript: &str) -> Option<ToolCall> {
    let raw = strip_wake_prefix(transcript);
    if withholds_action(raw) {
        return None;
    }
    let normalized = normalize_command(raw).replace("you tube", "youtube");
    let mut request = normalized.as_str();
    for prefix in [
        "okay, ",
        "okay ",
        "ok, ",
        "now ",
        "please ",
        "go ahead and ",
    ] {
        request = request.strip_prefix(prefix).unwrap_or(request);
    }
    let request = polite_request(request);
    let mut args = json!({});
    let name = match request {
        "close window"
        | "close this window"
        | "close the window"
        | "close active window"
        | "close the active window"
        | "close current window"
        | "close the current window"
        | "close this app"
        | "close the current app"
        | "close the active app"
        | "kill window"
        | "kill active window"
        | "press super q"
        | "press super plus q"
        | "press super+q"
        | "super plus q"
        | "super+q" => "window_close_active",
        "press escape"
        | "press esc"
        | "hit escape"
        | "hit esc"
        | "press the escape key"
        | "send escape"
        | "press the esc key" => "window_press_escape",
        "close video"
        | "close this video"
        | "close the video"
        | "close that video"
        | "close the current video"
        | "close the video player"
        | "close video player"
        | "close the movie"
        | "close this movie"
        | "close the media player"
        | "close this video player" => "close_video_player",
        "close the video tab" | "close this video tab" => {
            args["tab"] = json!(true);
            "close_video_player"
        }
        "close the youtube video"
        | "close this youtube video"
        | "close youtube video"
        | "close the video on youtube"
        | "close the youtube player" => {
            args["youtube"] = json!(true);
            "close_video_player"
        }
        _ => return None,
    };
    Some(ToolCall {
        name: name.into(),
        args,
    })
}

/// Only remove permissions here. Speech can lose quotation marks or
/// substitute a single letter for a word. The same names remain available
/// when the user types them explicitly.
pub fn spoken_clarification(transcript: &str) -> Option<&'static str> {
    let norm = normalize_command(strip_wake_prefix(transcript));
    let mut request = norm.as_str();
    while let Some(rest) = ["please ", "could you ", "would you ", "can you "]
        .iter()
        .find_map(|prefix| request.strip_prefix(prefix))
    {
        request = rest.trim_start();
    }
    if request.contains("timer") || request.contains("countdown") {
        // Use the actual grammar, including corrections and politeness.
        // Never infer which word a spoken letter was supposed to be.
        if let RouterDecision::Action { tool_call, .. } = route(transcript) {
            if tool_call.name == "timer_set"
                && tool_call
                    .args
                    .get("label")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|label| {
                        let name = trim_outer_punctuation(label);
                        name.len() == 1 && name.as_bytes()[0].is_ascii_alphabetic()
                    })
            {
                return Some("I heard just one letter for the name. I haven’t started a timer. Try the full request with a longer name, or type it.");
            }
        }
    }
    matches!(
        request,
        "close tab" | "close the tab" | "close my tab" | "close that tab"
    )
    .then_some("I kept the tab open. To close the active one, say “close this tab.”")
}

/// The only permissions of a wake listener without full access. Do not
/// return an action, even if the general router knows how to execute it.
pub fn hands_free_clock(input: &str) -> RouterDecision {
    let text = strip_wake_prefix(input);
    if withholds_action(text) {
        return RouterDecision::DirectReply {
            rule_id: "no_action".into(),
            reply: "Okay, I won’t do that.".into(),
        };
    }
    match route(text) {
        RouterDecision::DirectReply { rule_id, reply }
            if matches!(rule_id.as_str(), "time_now" | "date_today") =>
        {
            RouterDecision::DirectReply { rule_id, reply }
        }
        _ => RouterDecision::DirectReply {
            rule_id: "wake_clock_only".into(),
            reply:
                "Hands-free is set to time and date. Use push-to-talk or type for other requests."
                    .into(),
        },
    }
}

// Both sides must independently parse as complete, read-only clock
// questions. Never cut off part of an instruction to make it executable.
fn clock_correction(request: &str, now: DateTime<Local>) -> Option<RouterDecision> {
    for marker in ["actually", "i mean", "sorry"] {
        let Some((before, after)) = request.split_once(marker) else {
            continue;
        };
        if !before.ends_with([' ', ',', '.', '?', '!', '…', '-'])
            || !after.starts_with([' ', ',', '.', ':', '-'])
        {
            continue;
        }
        let trim = |c: char| c.is_whitespace() || ",.?!…:-".contains(c);
        let original = before.trim_end_matches(trim);
        let revised = after.trim_start_matches(trim);
        clock_reply(original, now)?;
        return clock_reply(polite_request(revised), now);
    }
    None
}

fn clock_reply(clock: &str, now: DateTime<Local>) -> Option<RouterDecision> {
    if matches!(
        clock
            .strip_suffix(" right now")
            .or_else(|| clock.strip_suffix(" now"))
            .or_else(|| clock.strip_suffix(" here"))
            .unwrap_or(clock),
        "what time is it"
            | "tell me what time it is"
            | "do you know what time it is"
            | "do you know the time"
            | "what's the current time"
            | "whats the current time"
            | "what is the current time"
            | "what's the local time"
            | "what is the local time"
            | "tell me the current time"
            | "give me the time"
            | "give me the current time"
            | "what time do you have"
            | "do you have the time"
            | "what's the time"
            | "whats the time"
            | "what is the time"
            | "tell me the time"
            | "current time"
            | "time"
    ) {
        return Some(RouterDecision::DirectReply {
            rule_id: "time_now".to_string(),
            reply: format!("It's {}.", now.format("%-I:%M %p")),
        });
    }

    // Some recognizers hyphenate “today”. Keep this spelling change
    // local to date questions so we never alter a name or a timer label.
    let date;
    let calendar = if clock.contains("to-day") {
        date = clock.replace("to-day", "today");
        date.as_str()
    } else {
        clock
    };
    if matches!(
        calendar,
        "what day is it"
            | "what today is it"
            | "what day is it today"
            | "what day is today"
            | "what day today"
            | "what's the current date"
            | "what is the current date"
            | "what's the date today"
            | "what is the date today"
            | "what's the date for today"
            | "what is the date for today"
            | "give me the date"
            | "tell me what day it is"
            | "do you know what day it is"
            | "what weekday is it"
            | "what's the day"
            | "whats the day"
            | "what is the day"
            | "what day of the week is it"
            | "what day of the week is today"
            | "what day of the week is it today"
            | "what's the date"
            | "whats the date"
            | "what is the date"
            | "what's today's date"
            | "what's todays date"
            | "whats today's date"
            | "whats todays date"
            | "what is today's date"
            | "what is todays date"
            | "what date is it"
            | "what date is today"
            | "what date is it today"
            | "what date today"
            | "today's date"
            | "todays date"
            | "current date"
            | "tell me the date"
            | "tell me today's date"
            | "tell me todays date"
    ) {
        return Some(RouterDecision::DirectReply {
            rule_id: "date_today".to_string(),
            reply: format!("Today is {}.", now.format("%A, %B %-d, %Y")),
        });
    }

    None
}

fn polite_request(norm: &str) -> &str {
    for prefix in ["could you ", "would you ", "can you "] {
        if let Some(rest) = norm.strip_prefix(prefix) {
            return rest.strip_prefix("please ").unwrap_or(rest);
        }
    }
    norm
}

pub fn is_more_request(transcript: &str) -> bool {
    let raw = strip_wake_prefix(transcript);
    !withholds_action(raw)
        && matches!(
            normalize_command(raw).as_str(),
            "a little more"
                | "a bit more"
                | "a little bit more"
                | "just a bit more"
                | "just a little more"
                | "one more notch"
        )
}

/// Match only a complete answer to "Which one should I open?".
/// This parser does not authorize opening anything by itself.
pub fn file_ordinal_reply(transcript: &str) -> Option<String> {
    let raw = strip_wake_prefix(transcript);
    if withholds_action(raw) {
        return None;
    }
    let text = normalize_command(raw);
    if !(text.ends_with(" one")
        || text.ends_with(" file")
        || text.starts_with("number ")
        || text.starts_with("the "))
    {
        return None;
    }
    is_direct_file_pick(&format!("open {text}")).then_some(text)
}

/// Only a whole, explicit selection can open an item directly from a recent list.
pub fn is_direct_file_pick(transcript: &str) -> bool {
    let raw = strip_wake_prefix(transcript);
    if withholds_action(raw) {
        return false;
    }
    let norm = normalize_command(raw);
    let request = polite_request(&norm);
    let Some(target) = request
        .strip_prefix("open ")
        .or_else(|| request.strip_prefix("play "))
    else {
        return false;
    };
    let target = target.strip_prefix("the ").unwrap_or(target);
    if let Some(number) = target.strip_prefix("number ") {
        return matches!(
            number,
            "one" | "two" | "three" | "four" | "five" | "1" | "2" | "3" | "4" | "5"
        );
    }
    let ordinal = target
        .strip_suffix(" one")
        .or_else(|| target.strip_suffix(" file"))
        .unwrap_or(target);
    matches!(
        ordinal,
        "first"
            | "second"
            | "third"
            | "fourth"
            | "fifth"
            | "last"
            | "1st"
            | "2nd"
            | "3rd"
            | "4th"
            | "5th"
    )
}

fn parse_workspace_token(token: &str) -> Option<u8> {
    // Handle common ASR homophones right after "workspace" ("workspace to" -> 2, "workspace for" -> 4).
    let n = match token {
        "to" | "too" => 2,
        "for" => 4,
        other => parse_spoken_number(other)?,
    };
    if (1..=10).contains(&n) {
        Some(n as u8)
    } else {
        None
    }
}

fn parse_duration_minutes(num_token: &str, unit: &str) -> Option<u32> {
    let amount = match num_token {
        "a" | "an" => 1,
        other => u32::try_from(cardinal(other)?).ok()?,
    };
    let minutes = match unit {
        "minute" | "minutes" | "min" | "mins" => amount,
        "hour" | "hours" | "hr" | "hrs" => amount.checked_mul(60)?,
        _ => return None,
    };
    if (1..=1440).contains(&minutes) {
        Some(minutes)
    } else {
        None
    }
}

// An ASR error can spoil the verb ("said a timer") or the label
// separator ("cold" for "called"). If a short request still has a
// countdown and a unit, keep it local. Never fix the words by guessing.
// Only run this check *after* matching the complete command grammar.
fn unclear_countdown(request: &str) -> bool {
    let Some((prefix, tail)) = request.split_once("timer for ") else {
        return false;
    };
    if !prefix.is_empty() && !prefix.ends_with(' ') {
        return false;
    }
    let mut head = prefix.split_whitespace();
    head.next();
    matches!(head.next(), None | Some("a" | "the" | "my"))
        && head.next().is_none()
        && tail
            .split_whitespace()
            .take(7)
            .any(|word| timer_unit_secs(trim_outer_punctuation(word)).is_some())
}

// This reply must not arm a duration-only follow-up. A fresh request
// must supply the permission, the name and the length together.
fn repeat_countdown() -> RouterDecision {
    RouterDecision::DirectReply {
        rule_id: "timer_restate".into(),
        reply: "I haven’t started a timer. Please ask again with one duration between 5 seconds and 24 hours and an optional short name.".into(),
    }
}

// Do not swallow a revision or a second request as an arbitrary name.
// A title can still include ordinary prose, such as "actually cooking".
fn timer_label_clarification(raw: &str) -> Option<RouterDecision> {
    let tokens: Vec<_> = raw
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let multiple = tokens
        .iter()
        .any(|w| matches!(*w, "timer" | "timers" | "countdown"))
        || tokens.windows(2).any(|pair| {
            matches!(
                pair,
                [
                    "and" | "then",
                    "set"
                        | "add"
                        | "start"
                        | "create"
                        | "stop"
                        | "cancel"
                        | "open"
                        | "close"
                        | "send"
                        | "delete"
                ]
            )
        });
    // Only a correction to a single timer can arm a bare-duration reply.
    if multiple {
        return Some(RouterDecision::DirectReply {
            rule_id: "timer_label_clarify".into(),
            reply: "I haven’t started anything. Please give one timer name and one duration."
                .into(),
        });
    }
    let repaired = tokens
        .iter()
        .skip(1)
        .any(|w| matches!(*w, "actually" | "sorry" | "instead" | "wait"))
        || tokens.windows(2).any(|pair| {
            matches!(
                pair,
                ["make", "it" | "that"] | ["i", "mean"] | ["no", "wait"]
            ) || (timer_unit_secs(pair[1]).is_some() && cardinal(pair[0]).is_some())
        });
    if repaired {
        return Some(timer_clarify());
    }
    crate::utterance::ambiguous_write_detail(raw).then(repeat_countdown)
}

fn timer_clarify() -> RouterDecision {
    RouterDecision::DirectReply {
        rule_id: "timer_clarify".into(),
        reply: "How long should I set the timer for?".into(),
    }
}

fn timer_unit_secs(unit: &str) -> Option<u64> {
    match unit {
        "second" | "seconds" | "sec" | "secs" => Some(1),
        "minute" | "minutes" | "min" | "mins" => Some(60),
        "hour" | "hours" | "hr" | "hrs" => Some(3600),
        _ => None,
    }
}

fn valid_timer_secs(total: u64) -> Option<u64> {
    (crate::tool_policy::MIN_TIMER_DURATION_SECS..=crate::tool_policy::MAX_TIMER_DURATION_SECS)
        .contains(&total)
        .then_some(total)
}

// parse_spoken_number also accepts ordinals, needed for workspaces and file
// picks. Do not interpret “second” as 2 on a duration clarification.
fn cardinal(input: &str) -> Option<u64> {
    if input.is_empty() || input.starts_with('-') || input.ends_with('-') || input.contains("--") {
        return None;
    }
    if input.bytes().all(|c| c.is_ascii_digit()) {
        return input.parse().ok();
    }
    if input.split([' ', '-']).any(|word| {
        word.is_empty()
            || !word.bytes().all(|c| c.is_ascii_alphabetic())
            || matches!(word, "first" | "second" | "third")
            || word.ends_with("th")
    }) {
        return None;
    }
    parse_spoken_number(input).map(u64::from)
}

/// Only a whole number from an unfinished timer request may be carried
/// forward. Never remember a number from a label, a compound task or an edit.
pub fn timer_prompt_number(transcript: &str) -> Option<u64> {
    let raw = strip_wake_prefix(transcript);
    if withholds_action(raw) {
        return None;
    }
    let norm = normalize_command(raw);
    let parts = patterns().timer_set_for.captures(polite_request(&norm))?;
    if parts.get(2).is_some() {
        return None;
    }
    cardinal(&parts[1]).filter(|n| (1..=crate::tool_policy::MAX_TIMER_DURATION_SECS).contains(n))
}

/// Parse only an answer to an active, single-use timer question. A complete
/// duration replaces the earlier amount. A lone unit requires that amount.
pub fn timer_duration_reply(transcript: &str, prompt_number: Option<u64>) -> Option<u64> {
    let raw = strip_wake_prefix(transcript);
    if withholds_action(raw) {
        return None;
    }
    let norm = normalize_command(raw);
    if let Some(factor) = timer_unit_secs(&norm) {
        return valid_timer_secs(prompt_number?.checked_mul(factor)?);
    }
    parse_duration(&norm)
}

/// Match the entire duration, including common mixed units. Require strictly
/// descending components, so two conflicting lengths never become one timer.
fn parse_duration(raw: &str) -> Option<u64> {
    if raw.len() > 128
        || raw.starts_with('-')
        || raw.ends_with('-')
        || raw.contains("--")
        || raw.contains(" -")
        || raw.contains("- ")
    {
        return None;
    }
    let normalized = raw.replace('-', " ").replace(", ", " ");
    match normalized.as_str() {
        "half a minute" => return Some(30),
        "half an hour" | "half hour" => return Some(1800),
        "a quarter of an hour" | "a quarter hour" => return Some(900),
        "a minute and a half"
        | "one minute and a half"
        | "one and a half minutes"
        | "1 and a half minutes" => return Some(90),
        "an hour and a half"
        | "one hour and a half"
        | "one and a half hours"
        | "1 and a half hours" => return Some(5400),
        _ => {}
    }

    let mut total = 0u64;
    let mut previous = u64::MAX;
    let mut rest = normalized.as_str();
    loop {
        let (unit, factor) = rest
            .split(' ')
            .find_map(|s| timer_unit_secs(s).map(|v| (s, v)))?;
        if factor >= previous {
            return None;
        }
        // Match a whole token. The abbreviation "hr" also occurs in "three".
        let (amount, tail) = rest.split_once(&format!(" {unit}"))?;
        let n = match amount {
            "a" | "an" => 1,
            _ => cardinal(amount)?,
        };
        if n == 0 || (total > 0 && n >= 60) {
            return None;
        }
        total = total.checked_add(n.checked_mul(factor)?)?;
        if tail.is_empty() {
            return valid_timer_secs(total);
        }
        previous = factor;
        let tail = tail.strip_prefix(' ')?;
        rest = tail.strip_prefix("and ").unwrap_or(tail);
    }
}

/// Parse a single self-correction inside a countdown request. Never take a
/// number from a label, a negation or an unrelated second instruction.
fn timer_correction(rest: &str) -> Option<RouterDecision> {
    let trim_break = |s: &str| s.trim_end_matches([' ', ',', '.', '…', '-']).to_string();
    if cardinal(&trim_break(rest)).is_some() {
        return Some(timer_clarify());
    }
    for phrase in ["actually", "make that", "i mean", "sorry"] {
        let Some((before, after)) = rest.split_once(phrase) else {
            continue;
        };
        if !before.ends_with([' ', ',', '.', '…', '-'])
            || (!after.is_empty() && !after.starts_with([' ', ',']))
        {
            continue;
        }
        let previous = trim_break(before);
        if cardinal(&previous).is_none() && parse_duration(&previous).is_none() {
            continue;
        }
        let revised = after.trim_start_matches([' ', ',']);
        let revised = revised.strip_prefix("make it ").unwrap_or(revised);
        return Some(match parse_duration(revised) {
            Some(duration_secs) => action(
                "timer_set",
                "timer_set",
                json!({"duration_secs": duration_secs}),
            ),
            None => timer_clarify(),
        });
    }
    None
}

fn extract_original_timer_target(cleaned_original: &str, normalized_target: &str) -> String {
    let lower_orig = cleaned_original.to_ascii_lowercase();
    if let Some(pos) = lower_orig.find(normalized_target) {
        let end = pos + normalized_target.len();
        if end <= cleaned_original.len()
            && cleaned_original.is_char_boundary(pos)
            && cleaned_original.is_char_boundary(end)
        {
            return trim_outer_punctuation(&cleaned_original[pos..end]).to_string();
        }
    }
    normalized_target.to_string()
}

fn extract_original_reminder_tail(cleaned_original: &str, normalized_tail: &str) -> String {
    let orig_lower = cleaned_original.to_ascii_lowercase();
    if let Some(idx) = orig_lower.rfind(normalized_tail) {
        let slice = &cleaned_original[idx..idx + normalized_tail.len()];
        let trimmed = trim_outer_punctuation(slice).trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    normalized_tail.to_string()
}

fn is_plausible_focus_app_target(candidate: &str) -> bool {
    let words: Vec<&str> = candidate.split_whitespace().collect();
    if words.is_empty() || words.len() > 2 {
        return false;
    }
    // Avoid stealing natural-language sentences like "focus on my work" or "focus on the theme".
    const DISALLOWED_WORDS: &[&str] = &[
        "my", "the", "this", "that", "your", "our", "their", "a", "an", "work", "homework", "task",
        "tasks", "theme", "what", "how", "why", "when", "where", "who",
    ];
    !words.iter().any(|w| DISALLOWED_WORDS.contains(w))
}

/// Returns `true` when the normalized utterance mentions a web media site or in-page player
/// so Tier-0 system volume rules NEVER greedily hijack `browser_media` commands.
fn mentions_web_media_player(norm: &str) -> bool {
    const MEDIA_TOKENS: &[&str] = &[
        "youtube",
        "yt",
        "spotify",
        "twitch",
        "vimeo",
        "soundcloud",
        "netflix",
        "video",
        "player",
        "browser",
        "tab",
    ];
    norm.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| MEDIA_TOKENS.contains(&tok))
}

/// Deterministic Tier-0 local file lookup router (`$0`, `<2ms`, zero false positives on
/// web/code/desktop/physical-object questions). Leaves compound intents like *"find and open"*
/// to Gemini Flash so multi-step tool orchestration stays clean.
fn match_local_file_find(norm: &str) -> Option<RouterDecision> {
    if has_file_find_negative_guard(norm) {
        return None;
    }

    // 1. Explicit file/media search verbs (longest prefixes first).
    const EXPLICIT_PREFIXES: &[(&str, Option<&str>)] = &[
        ("search local files for ", None),
        ("search my files for ", None),
        ("search files for ", None),
        ("find my document ", Some("document")),
        ("find the document ", Some("document")),
        ("find document ", Some("document")),
        ("locate my document ", Some("document")),
        ("locate document ", Some("document")),
        ("find my pdf ", Some("document")),
        ("find the pdf ", Some("document")),
        ("find pdf ", Some("document")),
        ("locate my pdf ", Some("document")),
        ("locate pdf ", Some("document")),
        ("find my movie ", Some("video")),
        ("find the movie ", Some("video")),
        ("find movie ", Some("video")),
        ("locate movie ", Some("video")),
        ("find my video ", Some("video")),
        ("find the video ", Some("video")),
        ("find video ", Some("video")),
        ("locate video ", Some("video")),
        ("find my folder ", Some("folder")),
        ("find the folder ", Some("folder")),
        ("find folder ", Some("folder")),
        ("locate folder ", Some("folder")),
        ("find my file ", None),
        ("find the file ", None),
        ("find file ", None),
        ("locate my file ", None),
        ("locate the file ", None),
        ("locate file ", None),
    ];

    let mut matched: Option<(String, Option<&'static str>)> = None;
    for &(prefix, explicit_kind) in EXPLICIT_PREFIXES {
        if let Some(rest) = norm.strip_prefix(prefix) {
            let trimmed = strip_explicit_file_query_fillers(rest);
            matched = Some((trimmed, explicit_kind));
            break;
        }
    }

    // 2. Possessive lookup ("where is my <q>" / "find my <q>") ONLY when <q> contains a strong
    //    human-artifact noun.
    if matched.is_none() {
        const POSSESSIVE_PREFIXES: &[&str] = &[
            "where is my ",
            "where's my ",
            "wheres my ",
            "where are my ",
            "find my ",
            "locate my ",
        ];
        for &prefix in POSSESSIVE_PREFIXES {
            if let Some(rest) = norm.strip_prefix(prefix) {
                let cleaned = strip_trailing_location_fillers(rest);
                if contains_human_artifact_noun(&cleaned) {
                    matched = Some((cleaned, None));
                }
                break;
            }
        }
    }

    let (raw_query, explicit_kind) = matched?;
    let query = trim_outer_punctuation(&raw_query).trim();
    if query.is_empty()
        || query.starts_with('-')
        || matches!(
            query,
            "on my computer" | "on my laptop" | "on my machine" | "on disk" | "locally"
        )
    {
        return None;
    }
    let char_len = query.chars().count();
    if !(2..=96).contains(&char_len) {
        return None;
    }

    // Standard top-level root folder questions ("downloads folder", "documents folder", bare
    // "downloads") do not match landmark Folder rows in FileIndex (which only indexes subdirs
    // at depth > 0); escalate to Gemini Flash so it can answer or open the folder cleanly.
    if is_standard_root_folder_query(query, explicit_kind == Some("folder")) {
        return None;
    }

    let kind = explicit_kind.or_else(|| infer_local_file_kind(query));
    let mut args = serde_json::Map::new();
    args.insert("query".to_string(), json!(query));
    if let Some(k) = kind {
        args.insert("kind".to_string(), json!(k));
    }
    Some(action(
        "file_find",
        "file_find",
        serde_json::Value::Object(args),
    ))
}

fn is_standard_root_folder_query(query: &str, explicit_folder_prefix: bool) -> bool {
    const STANDARD_ROOTS: &[&str] = &[
        "home",
        "desktop",
        "documents",
        "document",
        "downloads",
        "download",
        "videos",
        "video",
        "music",
        "pictures",
        "picture",
        "photos",
        "work",
    ];
    let stripped = query
        .strip_suffix(" folder")
        .or_else(|| query.strip_suffix(" directory"))
        .or_else(|| query.strip_suffix(" dir"))
        .unwrap_or(query)
        .trim();
    if explicit_folder_prefix || stripped != query {
        return STANDARD_ROOTS.contains(&stripped);
    }
    matches!(
        query,
        "home" | "desktop" | "downloads" | "download" | "documents"
    )
}

fn has_file_find_negative_guard(norm: &str) -> bool {
    // Multi-step compound intents ("find X and open/play/read/preview it") belong to Gemini Flash.
    const COMPOUND_INTENT_PHRASES: &[&str] = &[
        " and open",
        " and play",
        " and read",
        " and preview",
        " and launch",
        " and reveal",
        " and show",
        " and edit",
        " and summarize",
        " and send",
        " and email",
        " and share",
        " and print",
        " and copy",
        " and delete",
        " and remove",
        " and rename",
        " and move",
        " and compress",
        " and zip",
        " then open",
        " then play",
        " then read",
        " then preview",
        " then print",
        " then email",
        " then send",
        " then share",
        " then copy",
        " then delete",
        " then remove",
        " then rename",
        " then move",
        " then edit",
        " then summarize",
        " then compress",
        " then zip",
    ];
    if COMPOUND_INTENT_PHRASES.iter().any(|p| norm.contains(p)) {
        return true;
    }

    // Explicit web/browser/code/place/non-file compound phrases.
    const NEGATIVE_PHRASES: &[&str] = &[
        "on the web",
        "on the internet",
        "on youtube",
        "on github",
        "in brave",
        "in chrome",
        "in firefox",
        "in browser",
        "on google",
        "on spotify",
        "on netflix",
        "on reddit",
        "on amazon",
        "in src",
        "src/",
        "http://",
        "https://",
        "www.",
        "near me",
        "nearby",
        "movie times",
        "movie showtimes",
        "movie theater",
        "movie theaters",
        "movie theatre",
        "movie theatres",
        "movie ticket",
        "movie tickets",
        "movie review",
        "movie reviews",
        "movie trailer",
        "movie trailers",
        "movie rating",
        "movie ratings",
        "video game",
        "video games",
        "video tutorial",
        "video tutorials",
        "video course",
        "video courses",
        "video editor",
        "video editors",
        "video editing",
        "video call",
        "video calls",
        "document template",
        "document templates",
        "document scanner",
        "document scanners",
        "pdf template",
        "pdf templates",
        "pdf converter",
        "pdf editor",
        "pdf reader",
        "pdf viewer",
        "tax refund",
        "refund status",
    ];
    if NEGATIVE_PHRASES.iter().any(|p| norm.contains(p)) {
        return true;
    }

    // Whole-word negative indicators (web, places, Orca controls, code/debugging, physical items).
    const NEGATIVE_TOKENS: &[&str] = &[
        "online",
        "internet",
        "website",
        "webpage",
        "url",
        "youtube",
        "github",
        "google",
        "brave",
        "chrome",
        "firefox",
        "browser",
        "netflix",
        "spotify",
        "twitch",
        "reddit",
        "wikipedia",
        "restaurant",
        "restaurants",
        "coffee",
        "cafe",
        "hotel",
        "flight",
        "flights",
        "shop",
        "store",
        "weather",
        "forecast",
        "showtime",
        "showtimes",
        "theater",
        "theaters",
        "theatre",
        "theatres",
        "tickets",
        "tutorial",
        "tutorials",
        "template",
        "templates",
        "converter",
        "scanner",
        "scanners",
        "reviews",
        "trailers",
        "recommendations",
        "refund",
        "refunds",
        "package",
        "delivery",
        "shipment",
        "battery",
        "timer",
        "timers",
        "reminder",
        "reminders",
        "memory",
        "memories",
        "routine",
        "routines",
        "usage",
        "tab",
        "tabs",
        "workspace",
        "monitor",
        "monitors",
        "volume",
        "brightness",
        "wallpaper",
        "bug",
        "bugs",
        "error",
        "errors",
        "crash",
        "crashes",
        "function",
        "functions",
        "struct",
        "structs",
        "enum",
        "trait",
        "impl",
        "method",
        "compiler",
        "clippy",
        "cargo",
        "git",
        "src",
        "cursor",
        "mouse",
        "keyboard",
        "phone",
        "car",
        "keys",
        "wallet",
        "glasses",
        "charger",
        "headphones",
        "airpods",
    ];
    norm.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| NEGATIVE_TOKENS.contains(&tok))
}

fn strip_explicit_file_query_fillers(rest: &str) -> String {
    let mut s = rest.trim();
    for filler in ["named ", "called ", "about ", "for "] {
        if let Some(after) = s.strip_prefix(filler) {
            s = after.trim();
            break;
        }
    }
    strip_trailing_location_fillers(s)
}

fn strip_trailing_location_fillers(rest: &str) -> String {
    let mut s = rest.trim();
    const TRAILING_FILLERS: &[&str] = &[
        " on my computer",
        " on my laptop",
        " on my machine",
        " on disk",
        " locally",
        " located",
        " saved",
        " stored",
    ];
    loop {
        let mut stripped_any = false;
        for filler in TRAILING_FILLERS {
            if let Some(before) = s.strip_suffix(filler) {
                s = before.trim();
                stripped_any = true;
            }
        }
        if !stripped_any {
            break;
        }
    }
    s.to_string()
}

fn contains_human_artifact_noun(query: &str) -> bool {
    const ARTIFACT_NOUNS: &[&str] = &[
        "resume",
        "resumes",
        "résumé",
        "résumés",
        "resumé",
        "cv",
        "pdf",
        "pdfs",
        "document",
        "documents",
        "doc",
        "docs",
        "invoice",
        "invoices",
        "receipt",
        "receipts",
        "contract",
        "contracts",
        "tax",
        "taxes",
        "notes",
        "note",
        "spreadsheet",
        "spreadsheets",
        "slides",
        "presentation",
        "presentations",
        "movie",
        "movies",
        "video",
        "videos",
        "film",
        "films",
        "screenshot",
        "screenshots",
        "photo",
        "photos",
        "picture",
        "pictures",
        "image",
        "images",
        "song",
        "songs",
        "folder",
        "folders",
        "ebook",
        "ebooks",
        "report",
        "reports",
        "download",
        "downloads",
    ];
    query
        .split(|c: char| !c.is_alphanumeric())
        .any(|tok| ARTIFACT_NOUNS.contains(&tok))
}

fn infer_local_file_kind(query: &str) -> Option<&'static str> {
    let tokens: Vec<&str> = query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();

    // Check explicit file extensions first (e.g. "report.mp4" -> video, "budget.xlsx" -> document).
    for word in query.split_whitespace() {
        if let Some((_, ext)) = word.rsplit_once('.') {
            let ext_clean = trim_outer_punctuation(ext);
            match ext_clean {
                "mp4" | "mkv" | "mov" | "webm" | "avi" | "m4v" => return Some("video"),
                "mp3" | "flac" | "wav" | "ogg" | "m4a" | "opus" => return Some("audio"),
                "png" | "jpg" | "jpeg" | "webp" | "heic" | "gif" | "svg" => return Some("image"),
                "zip" | "gz" | "tgz" | "zst" | "xz" | "7z" | "iso" => return Some("archive"),
                "pdf" | "docx" | "doc" | "odt" | "rtf" | "xlsx" | "xls" | "ods" | "csv"
                | "pptx" | "ppt" | "odp" | "epub" | "md" | "markdown" | "txt" => {
                    return Some("document");
                }
                _ => {}
            }
        }
    }

    // Folder takes precedence when explicitly requested ("downloads folder", "resume folder").
    if tokens.iter().any(|t| matches!(*t, "folder" | "folders")) {
        return Some("folder");
    }
    if tokens.iter().any(|t| {
        matches!(
            *t,
            "movie" | "movies" | "video" | "videos" | "film" | "films"
        )
    }) {
        return Some("video");
    }
    if tokens.iter().any(|t| {
        matches!(
            *t,
            "photo"
                | "photos"
                | "picture"
                | "pictures"
                | "image"
                | "images"
                | "screenshot"
                | "screenshots"
        )
    }) {
        return Some("image");
    }
    if tokens
        .iter()
        .any(|t| matches!(*t, "song" | "songs" | "audio" | "music"))
    {
        return Some("audio");
    }
    if tokens.iter().any(|t| {
        matches!(
            *t,
            "pdf"
                | "pdfs"
                | "resume"
                | "resumes"
                | "résumé"
                | "résumés"
                | "resumé"
                | "cv"
                | "doc"
                | "docs"
                | "document"
                | "documents"
                | "invoice"
                | "invoices"
                | "receipt"
                | "receipts"
                | "contract"
                | "contracts"
                | "notes"
                | "note"
                | "spreadsheet"
                | "spreadsheets"
                | "slides"
                | "presentation"
                | "presentations"
                | "report"
                | "reports"
                | "ebook"
                | "ebooks"
                | "book"
                | "books"
                | "tax"
                | "taxes"
        )
    }) {
        return Some("document");
    }
    None
}

fn parse_percent_phrase(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    let stripped = if let Some(rest) = trimmed.strip_suffix("percent") {
        // Require whitespace before "percent" (or digit directly preceding it) to avoid stripping unrelated words.
        if rest.is_empty()
            || rest.ends_with(char::is_whitespace)
            || rest.ends_with(|c: char| c.is_ascii_digit())
        {
            rest.trim()
        } else {
            trimmed
        }
    } else if let Some(rest) = trimmed.strip_suffix('%') {
        rest.trim()
    } else {
        trimmed
    };
    cardinal(stripped)?.try_into().ok()
}

fn parse_badge_number(input: &str) -> Option<u32> {
    let cleaned = input.trim().to_ascii_lowercase();
    if cleaned.is_empty() {
        return None;
    }
    if cleaned.bytes().all(|b| b.is_ascii_digit()) {
        let n = cleaned.parse::<u32>().ok()?;
        return (1..=200).contains(&n).then_some(n);
    }
    if let Some(n) = parse_spoken_number(&cleaned) {
        return (1..=200).contains(&n).then_some(n);
    }
    let normalized = cleaned.replace('-', " ");
    let words: Vec<&str> = normalized.split_whitespace().collect();
    match words.as_slice() {
        ["two", "hundred"] => Some(200),
        ["one", "hundred", rest @ ..] | ["a", "hundred", rest @ ..] if !rest.is_empty() => {
            let trimmed = rest.strip_prefix(&["and"]).unwrap_or(rest);
            let tail = parse_spoken_number(&trimmed.join(" "))?;
            let total = 100 + tail;
            (1..=200).contains(&total).then_some(total)
        }
        _ => None,
    }
}

/// Parses digits, ordinals, or spoken English numbers from `0` to `100` (plus `"a"`/`"one"`).
pub fn parse_spoken_number(input: &str) -> Option<u32> {
    let cleaned = input.trim().to_ascii_lowercase();
    if cleaned.is_empty() {
        return None;
    }

    // Numeric digits or numeric ordinals ("1", "2nd", "10th", "50").
    let digit_part = cleaned
        .strip_suffix("st")
        .or_else(|| cleaned.strip_suffix("nd"))
        .or_else(|| cleaned.strip_suffix("rd"))
        .or_else(|| cleaned.strip_suffix("th"))
        .unwrap_or(&cleaned);
    if !digit_part.is_empty() && digit_part.bytes().all(|b| b.is_ascii_digit()) {
        return digit_part.parse::<u32>().ok();
    }

    let normalized = cleaned.replace('-', " ");
    let words: Vec<&str> = normalized.split_whitespace().collect();

    match words.as_slice() {
        [single] => parse_single_word_number(single),
        ["one", "hundred"] | ["a", "hundred"] => Some(100),
        [tens, ones] => {
            let t = parse_tens_word(tens)?;
            let o = parse_ones_word(ones)?;
            Some(t + o)
        }
        _ => None,
    }
}

fn parse_single_word_number(w: &str) -> Option<u32> {
    match w {
        "zero" => Some(0),
        "one" | "first" => Some(1),
        "two" | "second" => Some(2),
        "three" | "third" => Some(3),
        "four" | "fourth" => Some(4),
        "five" | "fifth" => Some(5),
        "six" | "sixth" => Some(6),
        "seven" | "seventh" => Some(7),
        "eight" | "eighth" => Some(8),
        "nine" | "ninth" => Some(9),
        "ten" | "tenth" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        "thirteen" => Some(13),
        "fourteen" => Some(14),
        "fifteen" => Some(15),
        "sixteen" => Some(16),
        "seventeen" => Some(17),
        "eighteen" => Some(18),
        "nineteen" => Some(19),
        "hundred" => Some(100),
        other => parse_tens_word(other),
    }
}

fn parse_tens_word(w: &str) -> Option<u32> {
    match w {
        "twenty" => Some(20),
        "thirty" => Some(30),
        "forty" | "fourty" => Some(40),
        "fifty" => Some(50),
        "sixty" => Some(60),
        "seventy" => Some(70),
        "eighty" => Some(80),
        "ninety" => Some(90),
        _ => None,
    }
}

fn parse_ones_word(w: &str) -> Option<u32> {
    match w {
        "one" => Some(1),
        "two" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    fn assert_action(transcript: &str, expected_tool: &str, expected_args: serde_json::Value) {
        match route(transcript) {
            RouterDecision::Action { tool_call, .. } => {
                assert_eq!(
                    tool_call.name, expected_tool,
                    "wrong tool for '{transcript}'"
                );
                assert_eq!(
                    tool_call.args, expected_args,
                    "wrong args for '{transcript}'"
                );
            }
            other => panic!("expected Action({expected_tool}) for '{transcript}', got {other:?}"),
        }
    }

    #[test]
    fn strips_wake_prefixes_safely() {
        assert_eq!(
            strip_wake_prefix("Hey Orca, mute the mic."),
            "mute the mic."
        );
        assert_eq!(strip_wake_prefix("Hey, Orca, open Firefox"), "open Firefox");
        assert_eq!(strip_wake_prefix("Hey Orka! Volume up"), "Volume up");
        assert_eq!(strip_wake_prefix("OK, Orca: lock screen"), "lock screen");
        assert_eq!(
            strip_wake_prefix("Okay Orca, what time is it?"),
            "what time is it?"
        );
        assert_eq!(
            strip_wake_prefix("Hi Orca, battery status"),
            "battery status"
        );
        assert_eq!(strip_wake_prefix("Yo, Orca - stop"), "stop");
        assert_eq!(
            strip_wake_prefix("Hello, Orca. Open terminal"),
            "Open terminal"
        );
        assert_eq!(strip_wake_prefix("Hey Arca, mute"), "mute");
        assert_eq!(strip_wake_prefix("Hey Aorca, stop"), "stop");
        assert_eq!(strip_wake_prefix("Hey Aurca, workspace 3"), "workspace 3");
        assert_eq!(strip_wake_prefix("orca workspace 2"), "workspace 2");
        assert_eq!(strip_wake_prefix("Hey Jarvis! Lock screen"), "Lock screen");
        // Must not strip mid-word, possessives, or unrelated phrases.
        assert_eq!(strip_wake_prefix("orcas are whales"), "orcas are whales");
        assert_eq!(strip_wake_prefix("Orca's memory"), "Orca's memory");
        assert_eq!(
            strip_wake_prefix("Hey worker, check logs"),
            "Hey worker, check logs"
        );
        assert_eq!(strip_wake_prefix("Arca songs"), "Arca songs");
    }

    #[test]
    fn detects_bare_wake_transcripts_precisely() {
        for bare in [
            "Hey Orca",
            "Hey, Orca!",
            "Hey, Orca...",
            "Hey, Orca…",
            "Okay Orca.",
            "OK, Orca?",
            "Hey Orka?",
            "Hey Aurca",
            "Hey Arca.",
            "Hey Aorca!",
            "Hi Orca",
            "Hello, Orca!",
            "Yo Orca",
            "Orca.",
            "Orca?",
            "Orka!",
            "Hey Jarvis.",
            "Hey Orca, Hey Orca!",
            "  \"Hey, Orca!\"  ",
        ] {
            assert!(
                is_bare_wake_transcript(bare),
                "expected bare wake transcript for '{bare}'"
            );
        }

        for not_bare in [
            "",
            "   ",
            "...",
            "?!",
            "Hey Orca, open Firefox",
            "Hey Orca what time is it",
            "Hey, Orca, mute the mic",
            "Orca, workspace 2",
            "open downloads",
            "hello",
            "yes",
            "order",
            "Hey",
            "Okay",
            "Hey worker",
            "Orcas",
            "Orca's",
            "Arca",
        ] {
            assert!(
                !is_bare_wake_transcript(not_bare),
                "expected non-bare transcript for '{not_bare}'"
            );
        }
    }

    #[test]
    fn named_countdowns_do_not_hide_revisions_or_second_requests() {
        for text in [
            "Could you please start a five minute timer, labeled Tea?",
            "Set a timer for five minutes labelled Tea.",
            "Set a 5-minute timer labeled Tea.",
            "Timer for 5 minutes, called Tea.",
        ] {
            assert_action(
                text,
                "timer_set",
                json!({"duration_secs":300, "label":"Tea"}),
            );
        }
        for text in [
            "Set a timer for five minutes, labeled tea, actually ten minutes.",
            "Set a timer for five minutes labeled Tea; actually, make it ten minutes.",
            "Set a timer for five minutes called Tea and a timer for ten minutes called Rice.",
            "Set a timer for five minutes, named Tea, no wait, ten.",
            "Set a timer for five minutes labeled Tea and open settings.",
            "Set a timer for five minutes, labeled Tea, cancel.",
            "Set a timer for five minutes labeled Tea and ten minutes for pasta.",
        ] {
            assert!(
                !matches!(route(text), RouterDecision::Action { .. }),
                "{text}"
            );
        }
    }

    #[test]
    fn timer_repairs_replace_only_a_duration() {
        for phrase in [
            "Set a timer for ten… actually, five minutes.",
            "Timer for 10, actually 5 minutes",
            "Could you start a timer for ten minutes — make that five minutes?",
            "Set a timer for ten. I mean five minutes.",
            "Start a timer for 10 seconds actually 5 minutes",
        ] {
            assert_action(phrase, "timer_set", json!({"duration_secs":300}));
        }
        for phrase in [
            "set a timer for ten",
            "start a timer for 10 minutes, actually",
            "timer for ten… actually, five minutes and close the tab",
            "timer for ten actually five minutes actually two minutes",
            "timer for ten actually -5 minutes",
            "timer for ten actually zero seconds",
        ] {
            assert!(
                matches!(route(phrase),RouterDecision::DirectReply { rule_id,.. } if rule_id == "timer_clarify"),
                "{phrase}"
            );
        }
        assert_action(
            "timer for five minutes called actually cooking",
            "timer_set",
            json!({"duration_secs":300, "label":"actually cooking"}),
        );
        assert_action(
            "make it a little quieter",
            "volume_adjust",
            json!({"delta":"lower"}),
        );
    }

    #[test]
    fn limited_wake_never_escalates_or_runs_an_action() {
        assert!(!crate::types::WakeConfig::default().full_assistant);
        for (text, expected) in [
            ("Hey Jarvis, what time is it?", "time_now"),
            ("Hey Jarvis what today is it", "date_today"),
            (
                "What time is it? Actually, what day is it today?",
                "date_today",
            ),
            ("Don't set a timer for five minutes.", "no_action"),
            ("Remember that I prefer tea.", "wake_clock_only"),
            ("Set a timer for five minutes.", "wake_clock_only"),
            ("Read my draft.", "wake_clock_only"),
            ("Find my résumé.", "wake_clock_only"),
            ("What do you think?", "wake_clock_only"),
            ("Switch to cloud mode.", "wake_clock_only"),
            ("Show me the Export button.", "wake_clock_only"),
        ] {
            assert!(
                matches!(hands_free_clock(text),
                RouterDecision::DirectReply {rule_id, ..} if rule_id == expected),
                "{text}"
            );
        }
    }

    #[test]
    fn self_correction_can_change_only_a_complete_local_clock_question() {
        for (phrase, expected) in [
            (
                "Hey Jarvis, what time is it? Actually, what day is it today?",
                "date_today",
            ),
            ("Current time… sorry, what's today's date?", "date_today"),
            ("What day is it, I mean, what time is it?", "time_now"),
        ] {
            assert!(
                matches!(route(phrase),RouterDecision::DirectReply{rule_id,..} if rule_id == expected),
                "{phrase}"
            );
        }
        for phrase in [
            "What time is it? Actually close the tab.",
            "Delete the file, I mean what time is it?",
            "Tell me the time, actually what time is it in Tokyo?",
            "What time is it? Actually, don't answer.",
            "What time is it? Actually, what day is it? Actually, what time is it?",
        ] {
            assert!(
                matches!(route(phrase), RouterDecision::EscalateToLlm),
                "{phrase}"
            );
        }
    }

    #[test]
    fn countdowns_use_the_same_duration_and_correction_rules() {
        for input in [
            "Count down for two minutes",
            "Please count down 120 seconds",
            "Start a countdown for three minutes, make that two minutes",
            "Could you set a countdown for two minutes?",
        ] {
            assert_action(input, "timer_set", json!({"duration_secs":120}));
        }
        assert_action(
            "Count down two minutes for Tea",
            "timer_set",
            json!({"duration_secs":120,"label":"Tea"}),
        );
        assert_eq!(timer_prompt_number("Start a countdown for six"), Some(6));
        for input in [
            "How do you count down for two minutes?",
            "Do not count down two minutes.",
            "What is the countdown for two minutes?",
            "Count down two minutes, actually cancel it.",
            "Set a countdown for 5 minutes. No cancel that.",
        ] {
            assert!(
                !matches!(route(input), RouterDecision::Action { .. }),
                "{input}"
            );
        }
        assert_action(
            "Make the sound a little louder",
            "volume_adjust",
            json!({"delta":"raise"}),
        );
        assert_action(
            "Turn the sound down",
            "volume_adjust",
            json!({"delta":"lower"}),
        );
    }

    #[test]
    fn natural_requests_are_local_and_bounded() {
        assert!(
            matches!(route("What's the date to-day?"),RouterDecision::DirectReply{rule_id,..} if rule_id=="date_today")
        );
        for phrase in [
            "Could you tell me the time?",
            "What’s the time right now?",
            "Hey Orca, can you please tell me what time it is?",
        ] {
            assert!(
                matches!(route(phrase), RouterDecision::DirectReply { rule_id, .. } if rule_id == "time_now")
            );
        }
        for phrase in [
            "Set a five-minute timer",
            "Could you start a 5-minute timer, please?",
            "Timer for five minutes",
        ] {
            assert_action(phrase, "timer_set", json!({"duration_secs":300}));
        }
        assert_action(
            "Would you turn the volume down?",
            "volume_adjust",
            json!({"delta":"lower"}),
        );
        assert_action("A little louder", "volume_adjust", json!({"delta":"raise"}));
        assert_action(
            "Can you set the volume to fifty percent?",
            "volume_adjust",
            json!({"delta":"50%"}),
        );
        for phrase in [
            "don't set a five-minute timer",
            "could you not set a timer for five minutes",
            "“set a five-minute timer”",
            "can you close this window if the file is saved",
            "tell me what time it is in Tokyo",
            "turn the video volume down",
        ] {
            assert!(
                matches!(route(phrase), RouterDecision::EscalateToLlm),
                "{phrase}"
            );
        }
    }

    #[test]
    fn explicit_file_selection_is_not_a_substring_match() {
        for phrase in [
            "Open the first one",
            "Play the last one.",
            "Could you please open the second file?",
            "open number three",
        ] {
            assert!(is_direct_file_pick(phrase), "{phrase}");
        }
        for phrase in [
            "don't open the first one",
            "open the first or second one",
            "open the first one on YouTube",
            "“open the first one”",
            "first one",
            "open the first one then delete it",
        ] {
            assert!(!is_direct_file_pick(phrase), "{phrase}");
        }
    }

    #[test]
    fn a_letter_is_not_a_confident_spoken_timer_name() {
        for text in [
            "Set a timer for five minutes called T.",
            "Start a five-minute timer for b.",
            "Could you set a timer for 5 minutes labeled “C”?",
        ] {
            assert!(spoken_clarification(text).is_some(), "{text}");
            assert!(
                matches!(route(text), RouterDecision::Action { .. }),
                "{text}"
            );
        }
        for text in [
            "Set a timer for five minutes.",
            "Set a timer for five minutes called Green Tea.",
            "Start a five-minute timer named letter T.",
            "Explain the timer in the novel called T.",
        ] {
            assert!(spoken_clarification(text).is_none(), "{text}");
        }
    }

    #[test]
    fn a_misheard_timer_never_falls_through_to_a_planner() {
        for phrase in [
            "Said a timer for four minutes called lunch, only if I say yes.",
            "Set a timer for five minutes cold tea.",
            "A timer for 6 minutes called blue if I agree.",
            "Set a timer for ten minutes called Lavender start right there.",
        ] {
            assert!(
                matches!(route(phrase), RouterDecision::DirectReply {
                rule_id, .. } if rule_id == "timer_restate"),
                "{phrase}"
            );
        }
        assert_eq!(route("What is a timer for?"), RouterDecision::EscalateToLlm);
        assert_eq!(
            route("Explain why people use a timer for ten minutes"),
            RouterDecision::EscalateToLlm
        );
    }

    #[test]
    fn qualifications_cannot_be_saved_as_part_of_a_label_or_a_fact() {
        for suffix in [
            "if I agree",
            "only after I confirm",
            "unless I change my mind",
            "when I get home",
            "but ask me first",
            "once I tell you",
        ] {
            for sep in [", ", " ", ". "] {
                let detail = format!("Lavender{sep}{suffix}.");
                for request in [
                    format!("Set a timer for ten minutes called {detail}"),
                    format!("Remind me in ten minutes to water {detail}"),
                ] {
                    assert!(
                        matches!(route(&request), RouterDecision::DirectReply { .. }),
                        "{request}"
                    );
                }
                for request in [
                    format!("Remember that my label is {detail}"),
                    format!("Forget the saved memory about {detail}"),
                    format!("For this chat, remember that my label is {detail}"),
                ] {
                    assert!(chat_note_request(&request).is_none(), "{request}");
                    assert!(
                        matches!(
                            personal_memory_request(&request),
                            Some(RouterDecision::DirectReply { .. })
                        ),
                        "{request}"
                    );
                }
            }
        }
        for suffix in [
            "till tomorrow",
            "only while we're talking",
            "only as long as I'm online",
            "for a couple of days",
            "for another two hours at most",
            "without storing it",
            "for the moment",
            "but not permanently",
            "until noon",
        ] {
            let request = format!("Remember that I work in Brighton {suffix}");
            assert!(
                matches!(
                    personal_memory_request(&request),
                    Some(RouterDecision::DirectReply { .. })
                ),
                "{request}"
            );
        }
        assert_action(
            "Start a ten minute timer called Blue-green Tea",
            "timer_set",
            json!({"duration_secs":600, "label":"Blue-green Tea"}),
        );
        assert_action(
            "Remind me in five minutes to stop the recording",
            "reminder_set",
            json!({"minutes":5, "message":"stop the recording"}),
        );
    }

    #[test]
    fn a_free_form_name_or_fact_cannot_swallow_a_withdrawal() {
        for ending in [
            "I take that back!",
            "I’ve changed my mind.",
            "Oh, wait!",
            "Don’t set it, thanks.",
            "Don't do anything just yet.",
            "actually wait a second",
            "No, stop.",
            "please don't, thank you",
            "never mind…",
            "Disregard that.",
            "No, thank you.",
            "Stop right there.",
            "Stop now.",
            "On second thought, don't bother.",
            "Actually I'd rather you didn't.",
            "I didn't mean that.",
            "Hang on a moment.",
            "Stop, wait, I'm thinking.",
            "Drop that request.",
        ] {
            let fact = format!("Remember that I live in Brighton. {ending}");
            let label = format!("Set a timer for ten minutes called biscuits, {ending}");
            for request in [&fact, &label] {
                assert!(withholds_action(request), "{request}");
                assert!(crate::endpointing::ends_in_withdrawal(request), "{request}");
                assert!(personal_memory_request(request).is_none(), "{request}");
                assert!(
                    !matches!(route(request), RouterDecision::Action { .. }),
                    "{request}"
                );
            }
        }
        for fact in [
            "I don’t like coffee",
            "I never drink tea",
            "I do not use Windows",
            "I call my train stop Brixton",
            "my cat is named Don",
        ] {
            let input = format!("Remember that {fact}.");
            assert!(
                matches!(personal_memory_request(&input),
                Some(RouterDecision::Action { tool_call, .. }) if tool_call.name == "memory_save"
                  && tool_call.args["content"] == format!("{fact}.")),
                "{input}"
            );
        }
    }

    #[test]
    fn matches_cancel_commands() {
        for phrase in [
            "stop",
            "Stop.",
            "Hey Orca, stop!",
            "shut up",
            "Cancel",
            "never mind",
            "actually, never mind",
            "stop listening",
            "nevermind",
            "Hey Jarvis, cancel that.",
        ] {
            assert!(
                matches!(route(phrase), RouterDecision::Cancel { .. }),
                "expected Cancel for '{phrase}'"
            );
        }
    }

    #[test]
    fn matches_reset_thread_commands() {
        for phrase in [
            "new topic",
            "New topic.",
            "Hey Orca, new topic!",
            "reset conversation",
            "reset the conversation",
            "start over",
            "forget that",
            "clear history",
        ] {
            assert!(
                matches!(route(phrase), RouterDecision::ResetThread { .. }),
                "expected ResetThread for '{phrase}'"
            );
        }

        // Multi-clause reset + actual question MUST escalate to LLM so discourse resets and answers.
        assert_eq!(
            route("new topic, what is the weather in Tokyo?"),
            RouterDecision::EscalateToLlm
        );
    }

    #[test]
    fn matches_conversation_mode_toggles_without_false_positives() {
        for phrase in [
            "conversation mode",
            "Conversation mode.",
            "Hey Orca, start conversation mode",
            "enable conversation mode",
            "duplex mode",
            "full duplex mode",
        ] {
            assert_eq!(
                route(phrase),
                RouterDecision::SetConversationMode {
                    rule_id: "conversation_mode_on".to_string(),
                    enabled: true,
                },
                "expected conversation_mode_on for '{phrase}'"
            );
        }

        for phrase in [
            "exit conversation mode",
            "stop conversation mode",
            "disable conversation mode",
            "Hey Orca, exit conversation mode!",
            "stop duplex mode",
        ] {
            assert_eq!(
                route(phrase),
                RouterDecision::SetConversationMode {
                    rule_id: "conversation_mode_off".to_string(),
                    enabled: false,
                },
                "expected conversation_mode_off for '{phrase}'"
            );
        }

        // Natural language mentioning conversation mode must escalate.
        assert_eq!(
            route("how does conversation mode work?"),
            RouterDecision::EscalateToLlm
        );
    }

    #[test]
    fn matches_runtime_mode_switching_without_false_positives() {
        for phrase in [
            "switch to local mode",
            "Hey Orca, switch to local mode.",
            "use local mode",
            "enable local mode",
            "local mode",
        ] {
            assert_eq!(
                route(phrase),
                RouterDecision::SetRuntimeMode {
                    rule_id: "runtime_mode_local".to_string(),
                    mode: RuntimeMode::Local,
                },
                "expected runtime_mode_local for '{phrase}'"
            );
        }

        for phrase in [
            "switch to hybrid mode",
            "Hey Orca, switch to hybrid mode!",
            "use hybrid mode",
            "enable hybrid mode",
            "hybrid mode",
        ] {
            assert_eq!(
                route(phrase),
                RouterDecision::SetRuntimeMode {
                    rule_id: "runtime_mode_hybrid".to_string(),
                    mode: RuntimeMode::Hybrid,
                },
                "expected runtime_mode_hybrid for '{phrase}'"
            );
        }

        for phrase in [
            "switch to cloud mode",
            "Hey Orca, switch to cloud mode.",
            "use cloud mode",
            "enable cloud mode",
            "cloud mode",
        ] {
            assert_eq!(
                route(phrase),
                RouterDecision::SetRuntimeMode {
                    rule_id: "runtime_mode_cloud".to_string(),
                    mode: RuntimeMode::Cloud,
                },
                "expected runtime_mode_cloud for '{phrase}'"
            );
        }

        for natural in [
            "what is local mode?",
            "how does cloud mode work?",
            "tell me about hybrid mode",
            "switch to dark mode",
        ] {
            assert_eq!(
                route(natural),
                RouterDecision::EscalateToLlm,
                "expected EscalateToLlm for '{natural}'"
            );
        }
    }

    #[test]
    fn matches_workspace_and_window_commands() {
        assert_action("workspace 2", "workspace_switch", json!({ "workspace": 2 }));
        assert_action(
            "Hey Orca, switch to workspace two.",
            "workspace_switch",
            json!({ "workspace": 2 }),
        );
        assert_action(
            "go to workspace ten",
            "workspace_switch",
            json!({ "workspace": 10 }),
        );
        assert_action(
            "workspace to",
            "workspace_switch",
            json!({ "workspace": 2 }),
        );
        assert_action(
            "move this window to workspace 4",
            "window_move_workspace",
            json!({ "workspace": 4 }),
        );
        assert_action(
            "move window to workspace three",
            "window_move_workspace",
            json!({ "workspace": 3 }),
        );
        assert_action("close window", "window_close_active", json!({}));
        assert_action(
            "Hey Orca, close this window.",
            "window_close_active",
            json!({}),
        );
        assert_action(
            "fullscreen",
            "window_toggle_fullscreen",
            json!({ "action": "toggle" }),
        );
        assert_action("toggle layout", "workspace_layout_toggle", json!({}));
        assert_action(
            "focus Firefox",
            "window_focus_app",
            json!({ "app_name": "firefox" }),
        );
        assert_action(
            "Hey Orca, focus Slack!",
            "window_focus_app",
            json!({ "app_name": "slack" }),
        );
        assert_action(
            "focus terminal",
            "window_focus_app",
            json!({ "app_name": "terminal" }),
        );
        assert_action(
            "focus my terminal",
            "window_focus_app",
            json!({ "app_name": "terminal" }),
        );
        assert_action(
            "focus browser",
            "window_focus_app",
            json!({ "app_name": "browser" }),
        );
        assert_action(
            "focus my browser",
            "window_focus_app",
            json!({ "app_name": "browser" }),
        );
        assert_action(
            "focus files",
            "window_focus_app",
            json!({ "app_name": "files" }),
        );
        assert_action(
            "focus file manager",
            "window_focus_app",
            json!({ "app_name": "files" }),
        );
        assert_action(
            "focus my editor",
            "window_focus_app",
            json!({ "app_name": "editor" }),
        );
        assert_action("open terminal", "launch_app", json!({ "app": "terminal" }));
        assert_action(
            "open my terminal",
            "launch_app",
            json!({ "app": "terminal" }),
        );
        assert_action("open browser", "launch_app", json!({ "app": "browser" }));
        assert_action("open my browser", "launch_app", json!({ "app": "browser" }));
        assert_action("open files", "launch_app", json!({ "app": "files" }));
        assert_action("open my editor", "launch_app", json!({ "app": "editor" }));
    }

    #[test]
    fn matches_audio_media_display_and_system_commands() {
        assert_action("volume up", "volume_adjust", json!({ "delta": "raise" }));
        assert_action(
            "Turn the volume up!",
            "volume_adjust",
            json!({ "delta": "raise" }),
        );
        assert_action("volume down", "volume_adjust", json!({ "delta": "lower" }));
        assert_action("volume up 15", "volume_adjust", json!({ "delta": "+15" }));
        assert_action(
            "turn volume down ten percent",
            "volume_adjust",
            json!({ "delta": "-10" }),
        );
        assert_action("set volume 40", "volume_adjust", json!({ "delta": "40%" }));
        assert_action(
            "set volume to fifty percent",
            "volume_adjust",
            json!({ "delta": "50%" }),
        );
        assert_action(
            "set volume to one hundred percent",
            "volume_adjust",
            json!({ "delta": "100%" }),
        );
        assert_action("mute", "volume_mute_toggle", json!({ "action": "mute" }));
        assert_action(
            "unmute",
            "volume_mute_toggle",
            json!({ "action": "unmute" }),
        );
        for (phrase, verb) in [
            ("mute the mic", "mute"),
            ("mute my microphone", "mute"),
            ("unmute my mic", "unmute"),
            ("toggle microphone mute", "toggle"),
        ] {
            assert_action(phrase, "mic_mute_toggle", json!({"action":verb}));
        }
        assert_action("play", "media_control", json!({ "action": "play" }));
        assert_action(
            "Can you pause playback on Spotify?",
            "media_control",
            json!({"action":"pause", "player":"spotify"}),
        );
        assert_action(
            "Resume VLC",
            "media_control",
            json!({"action":"play", "player":"vlc"}),
        );
        assert_action("pause", "media_control", json!({ "action": "pause" }));
        assert_action(
            "Please pause the music on Spotify.",
            "media_control",
            json!({"action":"pause","player":"spotify"}),
        );
        assert_action(
            "Resume playback in mpv.",
            "media_control",
            json!({"action":"play","player":"mpv"}),
        );
        assert_action(
            "Skip to the next track",
            "media_control",
            json!({"action":"next"}),
        );
        assert_action("next track", "media_control", json!({ "action": "next" }));
        assert_action(
            "previous track",
            "media_control",
            json!({ "action": "previous" }),
        );

        assert_action(
            "brightness up",
            "brightness_adjust",
            json!({ "value": "+10%" }),
        );
        assert_action(
            "brightness down",
            "brightness_adjust",
            json!({ "value": "10%-" }),
        );
        assert_action(
            "brightness 80 percent",
            "brightness_adjust",
            json!({ "value": "80%" }),
        );
        assert_action(
            "brightness fifty percent",
            "brightness_adjust",
            json!({ "value": "50%" }),
        );
        assert_action(
            "set brightness to twenty five percent",
            "brightness_adjust",
            json!({ "value": "25%" }),
        );

        assert_action("toggle nightlight", "nightlight_toggle", json!({}));
        assert_action("toggle do not disturb", "dnd_toggle", json!({}));
        for (input, tool, state) in [
            ("do not disturb", "dnd_toggle", "on"),
            ("silence notifications", "dnd_toggle", "on"),
            ("unmute my notifications", "dnd_toggle", "off"),
            ("turn off do not disturb", "dnd_toggle", "off"),
            ("turn on nightlight", "nightlight_toggle", "on"),
            ("night light off", "nightlight_toggle", "off"),
        ] {
            assert_action(input, tool, json!({"state":state}));
        }
        assert_action(
            "take a screenshot",
            "screenshot_take",
            json!({ "mode": "fullscreen" }),
        );
        assert_action(
            "screenshot region",
            "screenshot_take",
            json!({ "mode": "region" }),
        );
        assert_action("lock screen", "system_lock", json!({}));
    }

    #[test]
    fn matches_reminders_time_and_battery() {
        for query in [
            "What reminders do I have?",
            "List my reminders",
            "How many active reminders do I have?",
        ] {
            assert!(
                matches!(route(query), RouterDecision::Action { rule_id, tool_call, .. }
                if matches!(rule_id.as_str(), "reminder_list" | "reminder_count") && tool_call.name == "reminder_list" && tool_call.args == json!({}))
            );
        }
        assert_action(
            "Hey Orca, remind me in 15 minutes to check the oven.",
            "reminder_set",
            json!({ "minutes": 15, "message": "check the oven" }),
        );
        assert_action(
            "Remind me in five minutes to stretch",
            "reminder_set",
            json!({ "minutes": 5, "message": "stretch" }),
        );
        assert_action(
            "remind me in a minute",
            "reminder_set",
            json!({ "minutes": 1, "message": "" }),
        );
        assert_action(
            "battery status",
            "get_desktop_status",
            json!({ "section": "battery" }),
        );

        let fixed_time = Local.with_ymd_and_hms(2026, 11, 28, 18, 5, 0).unwrap();
        match route_at("Hey Orca, what time is it?", fixed_time) {
            RouterDecision::DirectReply { rule_id, reply } => {
                assert_eq!(rule_id, "time_now");
                assert_eq!(reply, "It's 6:05 PM.");
            }
            other => panic!("expected DirectReply, got {other:?}"),
        }

        let fixed_date = Local.with_ymd_and_hms(2026, 11, 29, 23, 33, 0).unwrap();
        for phrase in [
            "What day today?",
            "What's the date?",
            "What day is it?",
            "Hey Orca, what's today's date?",
            "what day of the week is today",
            "tell me the date",
            "current date",
        ] {
            match route_at(phrase, fixed_date) {
                RouterDecision::DirectReply { rule_id, reply } => {
                    assert_eq!(rule_id, "date_today", "wrong rule_id for '{phrase}'");
                    assert_eq!(
                        reply, "Today is Sunday, November 29, 2026.",
                        "wrong reply for '{phrase}'"
                    );
                }
                other => panic!("expected DirectReply(date_today) for '{phrase}', got {other:?}"),
            }
        }

        let single_digit_day = Local.with_ymd_and_hms(2026, 11, 5, 9, 0, 0).unwrap();
        match route_at("what is the date", single_digit_day) {
            RouterDecision::DirectReply { rule_id, reply } => {
                assert_eq!(rule_id, "date_today");
                assert_eq!(reply, "Today is Thursday, November 5, 2026.");
            }
            other => panic!("expected DirectReply(date_today), got {other:?}"),
        }
    }

    #[test]
    fn escalates_non_fixed_and_ambiguous_requests_to_llm() {
        let must_escalate = [
            "",
            "   ",
            "Hey Orca",
            "Orca!",
            "what time is it in Tokyo?",
            "what day of the week is tomorrow?",
            "how many days until December 5th?",
            "why is my battery draining so fast?",
            "switch theme to Tokyo Night",
            "open https://github.com",
            "launch spotify",
            "how do reminders work?",
            "summarize my clipboard",
            "explain how PipeWire echo cancellation works",
            "workspace 15",
            "workspace 0",
            "set volume 150",
            "brightness 200 percent",
            "focus on my homework please",
            "close chrome",
            "stop the docker container",
            "play jazz on Spotify",
            "remind me tomorrow to call mom",
            "orcas are cool marine mammals",
        ];

        for phrase in must_escalate {
            assert_eq!(
                route(phrase),
                RouterDecision::EscalateToLlm,
                "phrase '{phrase}' MUST escalate to Gemini Flash"
            );
        }
    }

    #[test]
    fn parses_sub_2ms_latency() {
        // Warm up OnceLock regexes first.
        let _ = route("workspace 1");

        let start = std::time::Instant::now();
        for _ in 0..100 {
            let _ = route("Hey Orca, remind me in twenty five minutes to check the build");
            let _ = route("Hey Orca, what is the capital of Japan?");
        }
        let avg_micros = start.elapsed().as_micros() / 200;
        assert!(
            avg_micros < 2000,
            "Tier-0 parse average took {avg_micros}us (>2ms budget)"
        );
    }

    #[test]
    fn matches_browser_badges_tabs_read_page_and_context_scroll() {
        assert_action(
            "show numbers",
            "browser_badges",
            json!({ "action": "show" }),
        );
        assert_action(
            "Hey Orca, show browser numbers.",
            "browser_badges",
            json!({ "action": "show" }),
        );
        assert_action(
            "hide numbers",
            "browser_badges",
            json!({ "action": "hide" }),
        );
        assert_action(
            "click 14",
            "browser_badges",
            json!({ "action": "click", "num": 14 }),
        );
        assert_action(
            "click number fourteen",
            "browser_badges",
            json!({ "action": "click", "num": 14 }),
        );
        assert_action(
            "click one hundred twenty",
            "browser_badges",
            json!({ "action": "click", "num": 120 }),
        );
        assert_action("list browser tabs", "browser_list_tabs", json!({}));
        assert_action("what tabs are open", "browser_list_tabs", json!({}));

        // "read this page" / "what's on this page?" MUST escalate to Gemini so it calls
        // `browser_read_page` and summarizes the page text naturally instead of speaking only the title.
        assert_eq!(route("read this page"), RouterDecision::EscalateToLlm);
        assert_eq!(route("what's on this page?"), RouterDecision::EscalateToLlm);

        // Out-of-range or non-numeric click MUST escalate to LLM.
        assert_eq!(route("click 0"), RouterDecision::EscalateToLlm);
        assert_eq!(route("click 201"), RouterDecision::EscalateToLlm);
        assert_eq!(route("click sign in"), RouterDecision::EscalateToLlm);

        // Context-aware scroll down/up ONLY matches when active window is a browser!
        let browser_ctx = DesktopContext {
            active_window_class: Some("brave-origin".to_string()),
            ..DesktopContext::default()
        };
        let terminal_ctx = DesktopContext {
            active_window_class: Some("foot".to_string()),
            ..DesktopContext::default()
        };
        match route_with_context("scroll down", &browser_ctx) {
            RouterDecision::Action { tool_call, .. } => {
                assert_eq!(tool_call.name, "browser_act");
                assert_eq!(tool_call.args, json!({ "goal": "scroll down" }));
            }
            other => panic!("expected browser_act scroll down, got {other:?}"),
        }
        match route_with_context("scroll up", &browser_ctx) {
            RouterDecision::Action { tool_call, .. } => {
                assert_eq!(tool_call.name, "browser_act");
                assert_eq!(tool_call.args, json!({ "goal": "scroll up" }));
            }
            other => panic!("expected browser_act scroll up, got {other:?}"),
        }
        assert_eq!(
            route_with_context("scroll down", &terminal_ctx),
            RouterDecision::EscalateToLlm
        );

        // Milestone 2.5: instant smooth scroll_top / scroll_bottom & copy-page shortcuts in browser.
        for phrase in [
            "scroll to top",
            "scroll to the top",
            "go to top",
            "top of the page",
        ] {
            match route_with_context(phrase, &browser_ctx) {
                RouterDecision::Action {
                    rule_id, tool_call, ..
                } => {
                    assert_eq!(rule_id, "browser_scroll_top");
                    assert_eq!(tool_call.name, "browser_act");
                    assert_eq!(tool_call.args, json!({ "goal": "scroll to top" }));
                }
                other => panic!("expected scroll to top for '{phrase}', got {other:?}"),
            }
            assert_eq!(
                route_with_context(phrase, &terminal_ctx),
                RouterDecision::EscalateToLlm
            );
        }

        for phrase in [
            "scroll to bottom",
            "scroll to the bottom",
            "scroll to the end",
            "scroll to end",
            "bottom of the page",
        ] {
            match route_with_context(phrase, &browser_ctx) {
                RouterDecision::Action {
                    rule_id, tool_call, ..
                } => {
                    assert_eq!(rule_id, "browser_scroll_bottom");
                    assert_eq!(tool_call.name, "browser_act");
                    assert_eq!(tool_call.args, json!({ "goal": "scroll to bottom" }));
                }
                other => panic!("expected scroll to bottom for '{phrase}', got {other:?}"),
            }
            assert_eq!(
                route_with_context(phrase, &terminal_ctx),
                RouterDecision::EscalateToLlm
            );
        }

        for phrase in [
            "copy this page",
            "copy this document",
            "copy the page",
            "copy page content",
        ] {
            match route_with_context(phrase, &browser_ctx) {
                RouterDecision::Action {
                    rule_id, tool_call, ..
                } => {
                    assert_eq!(rule_id, "browser_copy_page");
                    assert_eq!(tool_call.name, "browser_copy_page");
                    assert_eq!(tool_call.args, json!({}));
                }
                other => panic!("expected browser_copy_page for '{phrase}', got {other:?}"),
            }
            assert_eq!(
                route_with_context(phrase, &terminal_ctx),
                RouterDecision::EscalateToLlm
            );
        }
    }

    #[test]
    fn m27_web_media_player_commands_escalate_cleanly_without_system_volume_hijack() {
        let browser_ctx = DesktopContext {
            active_window_class: Some("brave-origin".to_string()),
            ..DesktopContext::default()
        };
        let web_player_phrases = [
            "max volume in the YouTube player",
            "max volume in YouTube player",
            "max the YouTube player volume",
            "set YouTube volume to 100 percent",
            "volume 100 in YouTube",
            "turn volume down 20 percent on YouTube",
            "turn down the video",
            "turn up the video volume",
            "mute YouTube",
            "unmute YouTube",
            "mute the video",
            "pause YouTube",
            "play YouTube",
            "Spotify volume 50 percent",
            "skip forward 10 seconds",
            "set playback speed to 1.5x",
        ];
        for phrase in web_player_phrases {
            assert_eq!(
                route(phrase),
                RouterDecision::EscalateToLlm,
                "T0 must NOT intercept web media command '{phrase}'"
            );
            assert_eq!(
                route_with_context(phrase, &browser_ctx),
                RouterDecision::EscalateToLlm,
                "T0 with browser context must NOT intercept web media command '{phrase}'"
            );
        }

        // Plain system speaker commands still route via T0!
        assert_action("mute", "volume_mute_toggle", json!({ "action": "mute" }));
        assert_action("volume up 10", "volume_adjust", json!({ "delta": "+10" }));
        assert_action(
            "set volume to 80 percent",
            "volume_adjust",
            json!({ "delta": "80%" }),
        );
    }

    #[test]
    fn m4_exact_brightness_and_everyday_t0_reflexes() {
        // 1. Expanded natural brightness phrasings
        assert_action(
            "brightness to 50%",
            "brightness_adjust",
            json!({ "value": "50%" }),
        );
        assert_action(
            "brightness 50%",
            "brightness_adjust",
            json!({ "value": "50%" }),
        );
        assert_action(
            "set brightness to 100%",
            "brightness_adjust",
            json!({ "value": "100%" }),
        );
        assert_action(
            "set screen brightness to 50 percent",
            "brightness_adjust",
            json!({ "value": "50%" }),
        );
        assert_action(
            "make brightness 100 percent",
            "brightness_adjust",
            json!({ "value": "100%" }),
        );
        assert_action(
            "put display brightness at 75%",
            "brightness_adjust",
            json!({ "value": "75%" }),
        );
        assert_action(
            "max brightness",
            "brightness_adjust",
            json!({ "value": "100%" }),
        );
        assert_action(
            "full brightness",
            "brightness_adjust",
            json!({ "value": "100%" }),
        );
        assert_action(
            "half brightness",
            "brightness_adjust",
            json!({ "value": "50%" }),
        );
        assert_action(
            "minimum brightness",
            "brightness_adjust",
            json!({ "value": "10%" }),
        );
        assert_action(
            "min brightness",
            "brightness_adjust",
            json!({ "value": "10%" }),
        );
        assert_action(
            "dim the screen",
            "brightness_adjust",
            json!({ "value": "15%-" }),
        );
        assert_action(
            "dim screen",
            "brightness_adjust",
            json!({ "value": "15%-" }),
        );
        assert_action(
            "brighten the screen",
            "brightness_adjust",
            json!({ "value": "+15%" }),
        );
        assert_action(
            "brighten screen",
            "brightness_adjust",
            json!({ "value": "+15%" }),
        );

        // Keyboard brightness MUST NOT be hijacked into display brightness_adjust!
        assert_eq!(
            route("set keyboard brightness to 50%"),
            RouterDecision::EscalateToLlm
        );
        assert_eq!(
            route("keyboard brightness 100%"),
            RouterDecision::EscalateToLlm
        );

        // 2. Fullscreen vs Maximized (Super+F vs Super+Alt+F)
        assert_action(
            "fullscreen",
            "window_toggle_fullscreen",
            json!({ "action": "toggle" }),
        );
        assert_action(
            "toggle fullscreen",
            "window_toggle_fullscreen",
            json!({ "action": "toggle" }),
        );
        assert_action(
            "exit fullscreen",
            "window_toggle_fullscreen",
            json!({ "action": "unset" }),
        );
        assert_action(
            "maximize",
            "window_toggle_fullscreen",
            json!({ "mode": "maximized" }),
        );
        assert_action(
            "maximize window",
            "window_toggle_fullscreen",
            json!({ "mode": "maximized" }),
        );
        assert_action(
            "full width",
            "window_toggle_fullscreen",
            json!({ "mode": "maximized" }),
        );

        // 3. Everyday OS reflexes
        assert_action(
            "next wallpaper",
            "omarchy_utility",
            json!({ "action": "wallpaper_next" }),
        );
        assert_action(
            "change wallpaper",
            "omarchy_utility",
            json!({ "action": "wallpaper_next" }),
        );
        assert_action(
            "switch audio output",
            "audio_device",
            json!({ "action": "switch_next" }),
        );
        assert_action(
            "switch audio",
            "audio_device",
            json!({ "action": "switch_next" }),
        );
        assert_action(
            "next audio output",
            "audio_device",
            json!({ "action": "switch_next" }),
        );
        assert_action(
            "what's the weather",
            "omarchy_utility",
            json!({ "action": "weather" }),
        );
        assert_action(
            "whats the weather",
            "omarchy_utility",
            json!({ "action": "weather" }),
        );
        assert_action(
            "what is the weather",
            "omarchy_utility",
            json!({ "action": "weather" }),
        );
        assert_action("weather", "omarchy_utility", json!({ "action": "weather" }));
        assert_action(
            "start screen recording",
            "omarchy_utility",
            json!({ "action": "screenrecord", "mode": "start" }),
        );
        assert_action(
            "stop screen recording",
            "omarchy_utility",
            json!({ "action": "screenrecord", "mode": "stop" }),
        );
        assert_action(
            "toggle screen recording",
            "omarchy_utility",
            json!({ "action": "screenrecord", "mode": "toggle" }),
        );
        assert_action(
            "swap monitors",
            "monitor_control",
            json!({ "action": "swap_sides" }),
        );
        assert_action(
            "swap monitor sides",
            "monitor_control",
            json!({ "action": "swap_sides" }),
        );
        assert_action(
            "switch monitor layout",
            "monitor_control",
            json!({ "action": "swap_sides" }),
        );
        assert_action(
            "switch monitor layout from left to right",
            "monitor_control",
            json!({ "action": "swap_sides" }),
        );
        assert_action(
            "toggle gaps",
            "window_arrange",
            json!({ "action": "toggle_gaps" }),
        );
        assert_action(
            "toggle window gaps",
            "window_arrange",
            json!({ "action": "toggle_gaps" }),
        );
        for phrase in [
            "float this window",
            "float window",
            "float the window",
            "floating mode",
            "switch to floating mode",
            "window to floating mode",
            "Hey Orca, switch to floating mode",
        ] {
            assert_action(
                phrase,
                "window_arrange",
                json!({ "action": "set_floating" }),
            );
        }
        for phrase in [
            "tiling mode",
            "switch to tiling mode",
            "window to tiling mode",
            "tile this window",
            "unfloat window",
            "unfloat this window",
            "Hey Orca, tile this window.",
        ] {
            assert_action(phrase, "window_arrange", json!({ "action": "set_tiled" }));
        }
        for phrase in ["toggle floating", "toggle window floating"] {
            assert_action(
                phrase,
                "window_arrange",
                json!({ "action": "toggle_floating" }),
            );
        }
        assert_action(
            "pop out window",
            "window_arrange",
            json!({ "action": "pop_out" }),
        );
        assert_action(
            "pop out this window",
            "window_arrange",
            json!({ "action": "pop_out" }),
        );
        assert_action("suspend computer", "system_suspend", json!({}));

        // 4. Browser-focused-only tab control reflexes
        let browser_ctx = DesktopContext {
            active_window_class: Some("brave-origin".to_string()),
            ..DesktopContext::default()
        };
        let terminal_ctx = DesktopContext {
            active_window_class: Some("com.mitchellh.ghostty".to_string()),
            ..DesktopContext::default()
        };
        for (phrase, expected_action) in [
            ("go back", "go_back"),
            ("go forward", "go_forward"),
            ("refresh page", "reload_tab"),
            ("reload page", "reload_tab"),
            ("close this tab", "close_tab"),
            ("close tab", "close_tab"),
        ] {
            match route_with_context(phrase, &browser_ctx) {
                RouterDecision::Action { tool_call, .. } => {
                    assert_eq!(tool_call.name, "browser_tab_control");
                    assert_eq!(tool_call.args, json!({ "action": expected_action }));
                }
                other => panic!(
                    "expected browser_tab_control({expected_action}) for '{phrase}', got {other:?}"
                ),
            }
            assert_eq!(
                route_with_context(phrase, &terminal_ctx),
                RouterDecision::EscalateToLlm,
                "non-browser window must NOT fire browser_tab_control for '{phrase}'"
            );
        }
    }

    #[test]
    fn m5_usage_memory_timer_and_routine_t0_reflexes() {
        // 1. Usage stats
        assert_action(
            "show my usage",
            "get_usage_metrics",
            json!({ "window": "today" }),
        );
        assert_action(
            "Hey Orca, usage stats",
            "get_usage_metrics",
            json!({ "window": "today" }),
        );
        assert_action(
            "usage metrics",
            "get_usage_metrics",
            json!({ "window": "today" }),
        );
        assert_action(
            "how much did I spend today?",
            "get_usage_metrics",
            json!({ "window": "today" }),
        );
        assert_action(
            "usage this week",
            "get_usage_metrics",
            json!({ "window": "7d" }),
        );
        assert_action(
            "30 day usage",
            "get_usage_metrics",
            json!({ "window": "30d" }),
        );
        assert_action(
            "all time usage",
            "get_usage_metrics",
            json!({ "window": "all" }),
        );

        // 2. Memory list (saving/forgetting still escalates to LLM!)
        assert_action("what did I ask you to remember?", "memory_list", json!({}));
        assert_action("show my memories", "memory_list", json!({}));
        assert_action("list my memories", "memory_list", json!({}));
        assert_eq!(
            route("remember that I prefer Rust"),
            RouterDecision::EscalateToLlm
        );
        assert_eq!(
            route("forget my Rust preference"),
            RouterDecision::EscalateToLlm
        );

        // 3. Countdown timers
        assert_action(
            "set a 5 minute timer",
            "timer_set",
            json!({ "duration_secs": 300 }),
        );
        assert_action(
            "set a 10 minute timer for pasta",
            "timer_set",
            json!({ "duration_secs": 600, "label": "pasta" }),
        );
        assert_action(
            "start a thirty second timer for tea",
            "timer_set",
            json!({ "duration_secs": 30, "label": "tea" }),
        );
        assert_action(
            "set a timer for 2 minutes",
            "timer_set",
            json!({ "duration_secs": 120 }),
        );
        assert_action("show timers", "timer_list", json!({}));
        assert_action("list my timers", "timer_list", json!({}));
        assert_action("cancel timer", "timer_cancel", json!({}));
        assert_action("cancel my timer", "timer_cancel", json!({}));
        assert_action(
            "cancel all timers",
            "timer_cancel",
            json!({ "target": "all" }),
        );
        assert_action(
            "cancel the pasta timer",
            "timer_cancel",
            json!({ "target": "pasta" }),
        );
        // The local countdown limits also apply when the duration comes first.
        assert!(
            matches!(route("set a 2 second timer"), RouterDecision::DirectReply {
            rule_id, reply
        } if rule_id == "timer_restate" && reply.contains("5 seconds") && reply.contains("24 hours"))
        );

        // 4. Routines list
        assert_action("list my routines", "routine_list", json!({}));
        assert_action("show my routines", "routine_list", json!({}));
    }

    #[test]
    fn open_project_by_voice() {
        assert_action(
            "Hey Orca, open my project B E L",
            "project_open",
            json!({"name":"b e l"}),
        );
        assert_action(
            "open my whale project",
            "project_open",
            json!({"name":"whale"}),
        );
    }

    #[test]
    fn m7a_local_file_find_t0_positive_and_zero_false_positive_guards() {
        // Positive local file lookups (possessive human-artifact nouns + explicit file/media verbs)
        assert_action(
            "where is my resume",
            "file_find",
            json!({ "query": "resume", "kind": "document" }),
        );
        assert_action(
            "Hey Orca, where's my resume?",
            "file_find",
            json!({ "query": "resume", "kind": "document" }),
        );
        assert_action(
            "where is my resume located",
            "file_find",
            json!({ "query": "resume", "kind": "document" }),
        );
        assert_action(
            "find my resume",
            "file_find",
            json!({ "query": "resume", "kind": "document" }),
        );
        assert_action(
            "find my cv",
            "file_find",
            json!({ "query": "cv", "kind": "document" }),
        );
        assert_action(
            "find movie interstellar",
            "file_find",
            json!({ "query": "interstellar", "kind": "video" }),
        );
        assert_action(
            "find video vacation",
            "file_find",
            json!({ "query": "vacation", "kind": "video" }),
        );
        assert_action(
            "find pdf kubernetes",
            "file_find",
            json!({ "query": "kubernetes", "kind": "document" }),
        );
        assert_action(
            "find my pdf kubernetes",
            "file_find",
            json!({ "query": "kubernetes", "kind": "document" }),
        );
        assert_action(
            "find document lease agreement",
            "file_find",
            json!({ "query": "lease agreement", "kind": "document" }),
        );
        assert_action(
            "find my document tax 2025",
            "file_find",
            json!({ "query": "tax 2025", "kind": "document" }),
        );
        assert_action(
            "find file quarterly_report",
            "file_find",
            json!({ "query": "quarterly_report", "kind": "document" }),
        );
        assert_action(
            "find my file budget_2026",
            "file_find",
            json!({ "query": "budget_2026" }),
        );
        assert_action(
            "find the file notes",
            "file_find",
            json!({ "query": "notes", "kind": "document" }),
        );
        assert_action(
            "search my files for invoice",
            "file_find",
            json!({ "query": "invoice", "kind": "document" }),
        );
        assert_action(
            "locate file architecture",
            "file_find",
            json!({ "query": "architecture" }),
        );
        assert_action(
            "where is my screenshot",
            "file_find",
            json!({ "query": "screenshot", "kind": "image" }),
        );
        assert_action(
            "find my vacation photo",
            "file_find",
            json!({ "query": "vacation photo", "kind": "image" }),
        );
        assert_action(
            "where is my song demo",
            "file_find",
            json!({ "query": "song demo", "kind": "audio" }),
        );
        assert_action(
            "where is my rust ebook",
            "file_find",
            json!({ "query": "rust ebook", "kind": "document" }),
        );
        assert_action(
            "where is my taxes folder",
            "file_find",
            json!({ "query": "taxes folder", "kind": "folder" }),
        );
        assert_action(
            "find folder orca",
            "file_find",
            json!({ "query": "orca", "kind": "folder" }),
        );

        // Compound multi-step intents MUST escalate to Gemini Flash (find + open/play/read/preview/
        // print/email/send/share/copy/delete/remove/rename/move/edit/summarize/compress/zip).
        let compound_traps = [
            "where is my resume and open it",
            "find my resume and open it",
            "find my resume and print it",
            "find my resume and email it",
            "find my resume and send it to Alex",
            "find my resume and share it",
            "find my resume and copy it",
            "find my resume and delete it",
            "find my resume and remove it",
            "find my resume and rename it",
            "find my resume and move it to desktop",
            "find my resume and edit it",
            "find my resume and summarize it",
            "find my resume and compress it",
            "find my resume and zip it",
            "find my resume then print it",
            "find movie interstellar and play it",
            "find my notes and read them",
            "find my document budget and preview it",
        ];
        for phrase in compound_traps {
            assert_eq!(
                route(phrase),
                RouterDecision::EscalateToLlm,
                "compound intent '{phrase}' MUST escalate to Gemini Flash"
            );
        }

        // Negative traps: web, places, physical items, non-file compound nouns, root folders,
        // Orca desktop concepts, code/debugging, bounds.
        let overlong = format!("find file {}", "a".repeat(97));
        let negative_traps = [
            "find movie times",
            "find movie theaters",
            "find video games",
            "find video tutorials",
            "find document templates",
            "where is my book",
            "where is my tax refund",
            "where is my downloads folder",
            "where is my documents folder",
            "where is my downloads",
            "find folder downloads",
            "find my desktop folder",
            "find me a coffee shop",
            "find a good restaurant nearby",
            "where is my cursor",
            "where is my mouse",
            "where is my phone",
            "where is my car",
            "where are my keys",
            "where is my motivation",
            "find videos on youtube",
            "find movie interstellar online",
            "find pdf kubernetes on the web",
            "find pdf kubernetes on google",
            "find file readme on github",
            "find my photo in brave",
            "find my document in chrome",
            "find the bug in src/main.rs",
            "find file error in function parse",
            "find file struct definition",
            "where is my battery",
            "where is my timer",
            "find my memories",
            "where is my routine",
            "find my usage report",
            "find my open tabs",
            "find my weather report",
            "find file",
            "find file a",
            "find file -rf",
            overlong.as_str(),
        ];
        for phrase in negative_traps {
            assert_eq!(
                route(phrase),
                RouterDecision::EscalateToLlm,
                "negative trap '{phrase}' MUST NOT trigger file_find T0"
            );
        }
    }

    #[test]
    fn m7b_file_index_status_t0_positive_and_zero_false_positive_guards() {
        let positive = [
            "file index status",
            "Hey Orca, file index status?",
            "show file index",
            "show my file index",
            "show the file index",
            "show file index status",
            "how is my file index",
            "Hey Orca, how is my file index?",
            "how's my file index",
            "is file indexing done",
            "is file indexing done?",
            "is the file index done",
            "is my file index ready",
            "file indexing progress",
            "file index progress",
            "file indexing status",
            "check file index",
            "check my file index",
            "check the file index",
            "check file index status",
            "index status",
            "please check file index",
        ];
        for phrase in positive {
            assert_action(phrase, "file_index_status", json!({}));
        }

        // Strict negative traps: git/stock/array/database/search-engine index questions & mutating reindex.
        let negative = [
            "git index status",
            "check git index",
            "show git index",
            "what is the git index",
            "stock index status",
            "s&p 500 index status",
            "nasdaq index status",
            "dow jones index",
            "consumer price index",
            "array index out of bounds",
            "what is an array index",
            "database index status",
            "postgres index status",
            "elasticsearch index status",
            "reindex my files",
            "rebuild file index",
            "find index.html",
            "find file index",
        ];
        for phrase in negative {
            assert_ne!(
                route(phrase),
                RouterDecision::Action {
                    rule_id: "file_index_status".to_string(),
                    tool_call: ToolCall {
                        name: "file_index_status".to_string(),
                        args: json!({}),
                    },
                    reply_override: None,
                },
                "negative trap '{phrase}' MUST NOT trigger file_index_status T0"
            );
        }
        for escalate_only in [
            "git index status",
            "check git index",
            "stock index status",
            "s&p 500 index status",
            "array index out of bounds",
            "database index status",
            "reindex my files",
        ] {
            assert_eq!(
                route(escalate_only),
                RouterDecision::EscalateToLlm,
                "phrase '{escalate_only}' MUST escalate cleanly to Gemini Flash"
            );
        }
    }

    #[test]
    fn m4_review_k18_browser_class_token_matching_and_bridged_gate() {
        // K18: Delimiter-bounded token matching NEVER matches "arc" inside "omarchy" or "edge" inside "knowledge".
        for non_browser in [
            "",
            "   ",
            "omarchy",
            "org.omarchy.agent",
            "org.omarchy.nvim",
            "org.omarchy.terminal",
            "org.omarchy.btop",
            "arch-update",
            "archive-manager",
            "knowledge-base",
            "citizen-app",
            "zenity",
            "com.mitchellh.ghostty",
            "foot",
            "Alacritty",
            "kitty",
            "code",
        ] {
            assert!(
                !is_browser_window_class(Some(non_browser)),
                "'{non_browser}' MUST NOT match is_browser_window_class"
            );
            assert!(
                !is_bridged_browser_window_class(non_browser),
                "'{non_browser}' MUST NOT match is_bridged_browser_window_class"
            );
        }
        assert!(!is_browser_window_class(None));

        // Non-bridged web browsers: classified as browsers, NEVER as bridged Chromium-family browsers.
        for non_bridged_browser in [
            "firefox",
            "firefox-esr",
            "org.mozilla.firefox",
            "zen",
            "zen-browser",
            "app.zen_browser.zen",
            "librewolf",
            "io.gitlab.librewolf-community",
            "arc",
            "arc-browser",
            "company.thebrowser.arc",
        ] {
            assert!(
                is_browser_window_class(Some(non_bridged_browser)),
                "'{non_bridged_browser}' SHOULD match is_browser_window_class"
            );
            assert!(
                !is_bridged_browser_window_class(non_bridged_browser),
                "'{non_bridged_browser}' MUST NOT match is_bridged_browser_window_class"
            );
        }

        // Bridged Chromium-family browsers (including Omarchy --app web apps): match BOTH predicates.
        for bridged in [
            "brave",
            "brave-browser",
            "brave-origin",
            "Brave-browser",
            "com.brave.Browser",
            "brave-web.whatsapp.com__-Default",
            "chromium",
            "chromium-browser",
            "org.chromium.Chromium",
            "google-chrome",
            "google-chrome-stable",
            "chrome-web.whatsapp.com__-Default",
            "vivaldi-stable",
            "microsoft-edge",
            "microsoft-edge-stable",
            "com.microsoft.Edge",
        ] {
            assert!(
                is_bridged_browser_window_class(bridged),
                "'{bridged}' SHOULD match is_bridged_browser_window_class"
            );
            assert!(
                is_browser_window_class(Some(bridged)),
                "'{bridged}' SHOULD match is_browser_window_class"
            );
        }

        // Tier-0 tab/page controls MUST escalate for org.omarchy.* and non-bridged browsers (firefox, zen, librewolf).
        for blocked_class in [
            "org.omarchy.agent",
            "org.omarchy.nvim",
            "firefox",
            "zen-browser",
            "librewolf",
            "arc",
        ] {
            let ctx = DesktopContext {
                active_window_class: Some(blocked_class.to_string()),
                ..DesktopContext::default()
            };
            for phrase in [
                "close tab",
                "close this tab",
                "reload page",
                "refresh page",
                "go back",
                "go forward",
                "scroll down",
                "copy this page",
            ] {
                assert_eq!(
                    route_with_context(phrase, &ctx),
                    RouterDecision::EscalateToLlm,
                    "focused '{blocked_class}' MUST escalate '{phrase}' instead of mutating Brave"
                );
            }
        }

        // Bridged browsers DO route close_tab / reload_tab / go_back / go_forward via Tier-0.
        for bridged_class in [
            "brave-browser",
            "brave-origin",
            "chromium",
            "google-chrome-stable",
        ] {
            let ctx = DesktopContext {
                active_window_class: Some(bridged_class.to_string()),
                ..DesktopContext::default()
            };
            for (phrase, expected_action) in [
                ("close tab", "close_tab"),
                ("reload page", "reload_tab"),
                ("go back", "go_back"),
                ("go forward", "go_forward"),
            ] {
                match route_with_context(phrase, &ctx) {
                    RouterDecision::Action { tool_call, .. } => {
                        assert_eq!(tool_call.name, "browser_tab_control");
                        assert_eq!(tool_call.args, json!({ "action": expected_action }));
                    }
                    other => panic!(
                        "expected browser_tab_control({expected_action}) for '{phrase}' in '{bridged_class}', got {other:?}"
                    ),
                }
            }
        }
    }

    #[test]
    fn m4_review_k17_pagination_escalates_while_history_nav_routes_t0() {
        let brave_ctx = DesktopContext {
            active_window_class: Some("brave-browser".to_string()),
            ..DesktopContext::default()
        };

        // K17: "next page" / "previous page" / "prev page" MUST escalate for in-page pagination!
        for pagination_phrase in [
            "next page",
            "Hey Orca, next page.",
            "previous page",
            "Hey Orca, previous page",
            "prev page",
        ] {
            assert_eq!(
                route_with_context(pagination_phrase, &brave_ctx),
                RouterDecision::EscalateToLlm,
                "pagination phrase '{pagination_phrase}' MUST escalate to LLM"
            );
        }

        // Explicit browser history navigation still routes at Tier-0.
        for (phrase, expected_action) in [
            ("go back", "go_back"),
            ("navigate back", "go_back"),
            ("back a page", "go_back"),
            ("go forward", "go_forward"),
            ("navigate forward", "go_forward"),
            ("forward a page", "go_forward"),
        ] {
            match route_with_context(phrase, &brave_ctx) {
                RouterDecision::Action { tool_call, .. } => {
                    assert_eq!(tool_call.name, "browser_tab_control");
                    assert_eq!(tool_call.args, json!({ "action": expected_action }));
                }
                other => {
                    panic!("expected browser_tab_control({expected_action}) for '{phrase}', got {other:?}")
                }
            }
        }
    }

    #[test]
    fn foreground_actions_need_a_complete_standalone_request() {
        for text in [
            "Can you close this window?",
            "close the current window",
            "Can you close the active window?",
            "Press Super plus Q",
            "Super+Q",
        ] {
            assert_action(text, "window_close_active", json!({}));
        }
        for text in [
            "Press escape",
            "Hey Orca, hit Esc.",
            "Please press the Escape key",
        ] {
            assert_action(text, "window_press_escape", json!({}));
        }
        for text in [
            "Close the video player.",
            "Close this video",
            "Could you close the video?",
        ] {
            assert_action(text, "close_video_player", json!({}));
        }
        assert_action(
            "Close the YouTube video.",
            "close_video_player",
            json!({"youtube":true}),
        );
        assert_action(
            "Close the video tab",
            "close_video_player",
            json!({"tab": true}),
        );
        for text in [
            "close it",
            "don't close this window",
            "Close the video if it's over",
            "Exit fullscreen",
            "what if I say close this window?",
            "Escape",
            "Press escape and delete",
            "press ctrl+q",
            "no I mean in the YouTube",
        ] {
            assert!(focused_control(text).is_none(), "{text}");
        }
    }

    #[test]
    fn video_fullscreen_belongs_to_the_player() {
        for phrase in [
            "Hey Orca, can you please make the YouTube video full screen?",
            "Go to You Tube and make the video full-screen",
            "I want you make the YouTube video full screen, only the video, not the whole window.",
            "Put this video on YouTube in fullscreen mode",
        ] {
            assert_action(
                phrase,
                "browser_media",
                json!({"action":"fullscreen","tab_query":"youtube"}),
            );
        }
        assert_action(
            "take this video out of full screen",
            "browser_media",
            json!({"action":"exit_fullscreen"}),
        );
        assert_action(
            "toggle fullscreen on the player",
            "browser_media",
            json!({"action":"toggle_fullscreen"}),
        );
        let yt = DesktopContext {
            active_window_class: Some("brave-browser".into()),
            active_window_title: Some("My talk - YouTube - Brave".into()),
            ..DesktopContext::default()
        };
        for phrase in ["Yeah, toggle full screen.", "fullscreen"] {
            assert!(
                matches!(route_with_context(phrase, &yt), RouterDecision::Action { tool_call, .. }
                if tool_call.name == "browser_media" && tool_call.args == json!({"action":"toggle_fullscreen"}))
            );
        }
        for phrase in [
            "don't make the YouTube video fullscreen",
            "is this video fullscreen",
            "make the browser window fullscreen",
            "make the video fullscreen and close this tab",
        ] {
            assert!(
                !matches!(route_with_context(phrase, &yt), RouterDecision::Action { tool_call, .. }
                if tool_call.name == "browser_media"),
                "{phrase}"
            );
        }
    }

    #[test]
    fn m4_review_k30_fullscreen_explicit_set_unset_toggle_routes() {
        for phrase in [
            "exit fullscreen",
            "exit full screen",
            "leave fullscreen",
            "leave full screen",
            "unfullscreen",
            "un-fullscreen",
            "Hey Orca, exit fullscreen.",
        ] {
            assert_action(
                phrase,
                "window_toggle_fullscreen",
                json!({ "action": "unset" }),
            );
        }

        for phrase in [
            "enter fullscreen",
            "enter full screen",
            "go fullscreen",
            "go full screen",
            "make fullscreen",
            "make this fullscreen",
        ] {
            assert_action(
                phrase,
                "window_toggle_fullscreen",
                json!({ "action": "set" }),
            );
        }

        for phrase in [
            "fullscreen",
            "full screen",
            "toggle fullscreen",
            "toggle full screen",
        ] {
            assert_action(
                phrase,
                "window_toggle_fullscreen",
                json!({ "action": "toggle" }),
            );
        }
    }
}
