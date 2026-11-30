use std::sync::OnceLock;

use chrono::{DateTime, Local};
use regex::Regex;
use serde_json::json;

use crate::actions::validate_app_name;
use crate::types::{DesktopContext, RouterDecision, ToolCall};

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
            r"^(?:(?:turn|raise|increase|lower|decrease)\s+(?:the\s+)?)?volume\s+(up|down)(?:\s+by)?\s+([a-z0-9%\s-]+)$",
        )
        .expect("valid volume_relative regex"),
        volume_set: Regex::new(
            r"^(?:(?:set|change)\s+(?:the\s+)?)?volume(?:\s+to)?\s+([a-z0-9%\s-]+)$",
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
            r"^(?:set|start|create|add)\s+(?:a\s+|an\s+)?([a-z0-9-]+(?:\s+[a-z0-9-]+)?)\s+(second|seconds|sec|secs|minute|minutes|min|mins|hour|hours|hr|hrs)\s+timer(?:\s+(?:for|called|named)\s+(.+))?$",
        )
        .expect("valid timer_set_prefix regex"),
        timer_set_for: Regex::new(
            r"^(?:(?:set|start|create|add)\s+(?:a\s+|an\s+)?)?timer\s+(?:for|of)\s+([a-z0-9-]+(?:\s+[a-z0-9-]+)?)\s+(second|seconds|sec|secs|minute|minutes|min|mins|hour|hours|hr|hrs)(?:\s+(?:for|called|named)\s+(.+))?$",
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

/// Returns `true` when a Hyprland window class belongs to a web browser.
pub fn is_browser_window_class(window_class: Option<&str>) -> bool {
    let Some(cls) = window_class.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let lower = cls.to_ascii_lowercase();
    const BROWSERS: &[&str] = &[
        "brave",
        "chromium",
        "chrome",
        "firefox",
        "zen",
        "vivaldi",
        "arc",
        "librewolf",
        "edge",
    ];
    BROWSERS.iter().any(|b| lower.contains(b))
}

/// Context-aware entry point matching the daemon pipeline signature.
/// Adds browser-window-scoped Tier-0 routes (`"scroll down"` / `"scroll up"`) when the active
/// Hyprland window is a web browser.
pub fn route_with_context(transcript: &str, ctx: &DesktopContext) -> RouterDecision {
    let base = route(transcript);
    if base != RouterDecision::EscalateToLlm {
        return base;
    }

    if is_browser_window_class(ctx.active_window_class.as_deref()) {
        let raw_stripped = strip_wake_prefix(transcript);
        let cleaned_original = trim_outer_punctuation(raw_stripped);
        let norm = normalize_command(cleaned_original);
        match norm.as_str() {
            "scroll to top"
            | "scroll to the top"
            | "go to top"
            | "go to the top"
            | "top of the page"
            | "top of page"
            | "back to top"
            | "back to the top" => {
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
            "copy this page"
            | "copy this document"
            | "copy the page"
            | "copy the document"
            | "copy page content"
            | "copy page text"
            | "copy entire page"
            | "copy whole page"
            | "copy full page" => {
                return action("browser_copy_page", "browser_copy_page", json!({}));
            }
            "go back" | "back a page" | "previous page" => {
                return action(
                    "browser_go_back",
                    "browser_tab_control",
                    json!({ "action": "go_back" }),
                );
            }
            "go forward" | "forward a page" | "next page" => {
                return action(
                    "browser_go_forward",
                    "browser_tab_control",
                    json!({ "action": "go_forward" }),
                );
            }
            "refresh page"
            | "refresh this page"
            | "refresh the page"
            | "reload page"
            | "reload this page"
            | "reload the page"
            | "reload tab"
            | "reload this tab" => {
                return action(
                    "browser_reload_tab",
                    "browser_tab_control",
                    json!({ "action": "reload_tab" }),
                );
            }
            "close this tab" | "close tab" | "close the tab" | "close current tab" => {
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
    let cleaned_original = trim_outer_punctuation(raw_stripped);
    if cleaned_original.is_empty() {
        return RouterDecision::EscalateToLlm;
    }

    let norm = normalize_command(cleaned_original);
    if norm.is_empty() {
        return RouterDecision::EscalateToLlm;
    }

    // 1. Playback / barge-in cancellation
    if let Some(rule_id) = match_cancel(&norm) {
        return RouterDecision::Cancel {
            rule_id: rule_id.to_string(),
        };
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

    // 2. Local clock & date (instant DirectReply without external subprocess)
    if matches!(
        norm.as_str(),
        "what time is it"
            | "what's the time"
            | "whats the time"
            | "what is the time"
            | "tell me the time"
            | "current time"
            | "time"
    ) {
        return RouterDecision::DirectReply {
            rule_id: "time_now".to_string(),
            reply: format!("It's {}.", now.format("%-I:%M %p")),
        };
    }

    if matches!(
        norm.as_str(),
        "what day is it"
            | "what day is today"
            | "what day today"
            | "what's the day"
            | "whats the day"
            | "what is the day"
            | "what day of the week is it"
            | "what day of the week is today"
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
            | "what date today"
            | "today's date"
            | "todays date"
            | "current date"
            | "tell me the date"
            | "tell me today's date"
            | "tell me todays date"
    ) {
        return RouterDecision::DirectReply {
            rule_id: "date_today".to_string(),
            reply: format!("Today is {}.", now.format("%A, %B %-d, %Y")),
        };
    }

    // 3. Battery status (read-only desktop grounding focused on battery)
    if matches!(
        norm.as_str(),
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
    if let Some(decision) = match_exact_actions(&norm) {
        return decision;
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
        if let Some(caps) = p.volume_relative.captures(&norm) {
            if let Some(n) = parse_percent_phrase(&caps[2]) {
                if (1..=100).contains(&n) {
                    let (rule, delta) = if &caps[1] == "up" {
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
        if let Some(caps) = p.volume_set.captures(&norm) {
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
    if let Some(caps) = p.brightness_set.captures(&norm) {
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

    // 10. Reminder with message ("remind me in 15 minutes to check the oven")
    if let Some(caps) = p.reminder_with_msg.captures(&norm) {
        if let Some(minutes) = parse_duration_minutes(&caps[1], &caps[2]) {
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

    // 11b. Countdown timers ("set a 5 minute timer [for pasta]", "start a 30 second timer")
    if let Some(caps) = p
        .timer_set_prefix
        .captures(&norm)
        .or_else(|| p.timer_set_for.captures(&norm))
    {
        if let Some(duration_secs) = parse_timer_duration_secs(&caps[1], &caps[2]) {
            let mut args = serde_json::Map::new();
            args.insert("duration_secs".to_string(), json!(duration_secs));
            if let Some(m) = caps.get(3) {
                let raw_label = extract_original_reminder_tail(cleaned_original, m.as_str());
                let trimmed = raw_label.trim();
                if !trimmed.is_empty() && !trimmed.starts_with('-') && trimmed.chars().count() <= 64
                {
                    args.insert("label".to_string(), json!(trimmed));
                }
            }
            return action("timer_set", "timer_set", serde_json::Value::Object(args));
        }
        return RouterDecision::EscalateToLlm;
    }

    // 11c. Cancel a named countdown timer ("cancel pasta timer", "stop the coffee timer")
    if let Some(caps) = p.timer_cancel_named.captures(&norm) {
        let candidate = caps[1].trim();
        if matches!(candidate, "all" | "every" | "all my") {
            return action("timer_cancel_all", "timer_cancel", json!({ "target": "all" }));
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

    RouterDecision::EscalateToLlm
}

fn action(rule_id: &str, tool_name: &str, args: serde_json::Value) -> RouterDecision {
    RouterDecision::Action {
        rule_id: rule_id.to_string(),
        tool_call: ToolCall {
            name: tool_name.to_string(),
            args,
        },
        reply_override: None,
    }
}

fn match_cancel(norm: &str) -> Option<&'static str> {
    match norm {
        "stop" | "stop talking" | "stop speaking" => Some("cancel_stop"),
        "shut up" | "be quiet" | "quiet" => Some("cancel_shut_up"),
        "cancel" | "cancel that" | "abort" => Some("cancel_cancel"),
        "never mind" | "nevermind" => Some("cancel_never_mind"),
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
        "open terminal"
        | "open a terminal"
        | "open my terminal"
        | "open the terminal"
        | "launch terminal"
        | "launch a terminal"
        | "new terminal" => Some(action(
            "launch_terminal",
            "launch_app",
            json!({ "app": "terminal" }),
        )),

        "open browser"
        | "open a browser"
        | "open my browser"
        | "open the browser"
        | "launch browser"
        | "launch a browser" => Some(action(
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

        "open editor"
        | "open my editor"
        | "open the editor"
        | "launch editor" => Some(action(
            "launch_editor",
            "launch_app",
            json!({ "app": "editor" }),
        )),

        // Windows & Layout
        "close window"
        | "close this window"
        | "close the window"
        | "close active window"
        | "close current window"
        | "kill window"
        | "kill active window" => Some(action(
            "window_close_active",
            "window_close_active",
            json!({}),
        )),

        "fullscreen"
        | "full screen"
        | "toggle fullscreen"
        | "toggle full screen"
        | "make fullscreen"
        | "make this fullscreen"
        | "enter fullscreen"
        | "exit fullscreen" => Some(action(
            "window_toggle_fullscreen",
            "window_toggle_fullscreen",
            json!({}),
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

        // Speaker Volume
        "volume up"
        | "turn volume up"
        | "turn the volume up"
        | "turn up volume"
        | "turn up the volume"
        | "raise volume"
        | "raise the volume"
        | "increase volume"
        | "increase the volume"
        | "louder" => Some(action(
            "volume_up",
            "volume_adjust",
            json!({ "delta": "raise" }),
        )),

        "volume down"
        | "turn volume down"
        | "turn the volume down"
        | "turn down volume"
        | "turn down the volume"
        | "lower volume"
        | "lower the volume"
        | "decrease volume"
        | "decrease the volume"
        | "quieter"
        | "softer" => Some(action(
            "volume_down",
            "volume_adjust",
            json!({ "delta": "lower" }),
        )),

        "mute"
        | "mute audio"
        | "mute sound"
        | "mute volume"
        | "mute speakers"
        | "mute the audio"
        | "mute the sound"
        | "mute the volume" => Some(action(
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
        | "unmute the volume" => Some(action(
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
        | "mute my microphone"
        | "unmute mic"
        | "unmute the mic"
        | "unmute my mic"
        | "unmute microphone"
        | "unmute the microphone"
        | "unmute my microphone"
        | "toggle mic"
        | "toggle mic mute"
        | "toggle microphone"
        | "toggle microphone mute" => Some(action("mic_mute_toggle", "mic_mute_toggle", json!({}))),

        // Media playback (MPRIS)
        "play" | "resume" | "play music" | "resume music" | "resume playback" => Some(action(
            "media_play",
            "media_control",
            json!({ "action": "play" }),
        )),
        "pause" | "pause music" | "pause media" | "pause playback" => Some(action(
            "media_pause",
            "media_control",
            json!({ "action": "pause" }),
        )),
        "play pause" | "play/pause" | "toggle playback" | "toggle music" => Some(action(
            "media_play_pause",
            "media_control",
            json!({ "action": "play_pause" }),
        )),
        "next track" | "next song" | "skip track" | "skip song" | "next media" => Some(action(
            "media_next",
            "media_control",
            json!({ "action": "next" }),
        )),
        "previous track"
        | "previous song"
        | "prev track"
        | "last track"
        | "last song"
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

        "brighten screen"
        | "brighten the screen"
        | "brighten display"
        | "brighten the display" => Some(action(
            "brightness_brighten",
            "brightness_adjust",
            json!({ "value": "+15%" }),
        )),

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
        | "toggle floating"
        | "toggle window floating" => Some(action(
            "window_toggle_floating",
            "window_arrange",
            json!({ "action": "toggle_floating" }),
        )),

        "pop out window"
        | "pop out this window"
        | "pop out the window"
        | "pop this window out" => Some(action(
            "window_pop_out",
            "window_arrange",
            json!({ "action": "pop_out" }),
        )),

        // Explicit-only system suspend (never exposed to LLM)
        "suspend computer"
        | "suspend the computer"
        | "suspend my computer"
        | "suspend system"
        | "suspend the system"
        | "put computer to sleep"
        | "put the computer to sleep"
        | "put my computer to sleep" => {
            Some(action("system_suspend", "system_suspend", json!({})))
        }

        // Nightlight
        "nightlight"
        | "night light"
        | "toggle nightlight"
        | "toggle night light"
        | "turn on nightlight"
        | "turn off nightlight"
        | "turn on night light"
        | "turn off night light"
        | "nightlight on"
        | "nightlight off"
        | "night light on"
        | "night light off" => Some(action("nightlight_toggle", "nightlight_toggle", json!({}))),

        // Do Not Disturb
        "do not disturb"
        | "dnd"
        | "toggle do not disturb"
        | "toggle dnd"
        | "turn on do not disturb"
        | "turn off do not disturb"
        | "enable do not disturb"
        | "disable do not disturb"
        | "silence notifications"
        | "mute notifications"
        | "toggle notifications" => Some(action("dnd_toggle", "dnd_toggle", json!({}))),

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
        "lock screen"
        | "lock the screen"
        | "lock my screen"
        | "lock computer"
        | "lock the computer"
        | "lock my computer"
        | "lock system" => Some(action("system_lock", "system_lock", json!({}))),

        // Native browser voice controls (low-ambiguity T0 fast path)
        "show numbers"
        | "show browser numbers"
        | "show badges"
        | "show browser badges" => Some(action(
            "browser_badges_show",
            "browser_badges",
            json!({ "action": "show" }),
        )),

        "hide numbers"
        | "hide browser numbers"
        | "hide badges"
        | "hide browser badges" => Some(action(
            "browser_badges_hide",
            "browser_badges",
            json!({ "action": "hide" }),
        )),

        "list browser tabs"
        | "list open browser tabs"
        | "what tabs are open"
        | "what browser tabs are open"
        | "which tabs are open" => Some(action("browser_list_tabs", "browser_list_tabs", json!({}))),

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

        "what did i ask you to remember"
        | "show my memories"
        | "list my memories"
        | "show memories"
        | "list memories"
        | "my memories"
        | "what do you remember"
        | "what do you remember about me" => {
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

        "cancel all timers"
        | "cancel timers"
        | "cancel my timers"
        | "stop all timers"
        | "clear all timers"
        | "clear timers" => Some(action(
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

        _ => None,
    }
}

/// Strips a leading wake-word address (`"hey orca"`, `"okay orca"`, `"orca"`, `"hey jarvis"`, `"jarvis"`)
/// along with any immediately following comma/colon/whitespace.
pub fn strip_wake_prefix(input: &str) -> &str {
    let trimmed = input.trim_start();
    let lower = trimmed.to_ascii_lowercase();

    // Order longest-first so "hey orca" matches before "orca".
    const PREFIXES: &[&str] = &[
        "hey orca",
        "okay orca",
        "ok orca",
        "yo orca",
        "orca",
        "hey jarvis",
        "okay jarvis",
        "ok jarvis",
        "jarvis",
    ];

    for prefix in PREFIXES {
        if let Some(after) = lower.strip_prefix(prefix) {
            // Require word boundary after the wake prefix.
            let next_char = after.chars().next();
            let valid_boundary = matches!(
                next_char,
                None | Some(' ' | '\t' | ',' | ':' | ';' | '.' | '!' | '?' | '-')
            );
            if valid_boundary {
                let rest = &trimmed[prefix.len()..];
                return rest.trim_start_matches(|c: char| {
                    c.is_whitespace() || matches!(c, ',' | ':' | ';' | '.' | '!' | '?' | '-')
                });
            }
        }
    }
    trimmed
}

fn trim_outer_punctuation(s: &str) -> &str {
    s.trim().trim_matches(|c: char| {
        matches!(
            c,
            '.' | ',' | '!' | '?' | ';' | ':' | '"' | '\'' | '“' | '”' | '‘' | '’'
        )
    })
}

fn normalize_command(input: &str) -> String {
    let lowered: String = input
        .chars()
        .map(|c| match c {
            '’' | '‘' => '\'',
            '—' | '–' => '-',
            other => other.to_ascii_lowercase(),
        })
        .collect();

    let collapsed = lowered
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");

    let stripped = trim_outer_punctuation(&collapsed);
    let stripped = stripped
        .strip_prefix("please ")
        .unwrap_or(stripped)
        .strip_suffix(" please")
        .unwrap_or(stripped);

    trim_outer_punctuation(stripped).to_string()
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
        other => parse_spoken_number(other)?,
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

fn parse_timer_duration_secs(num_token: &str, unit: &str) -> Option<u64> {
    let amount: u64 = match num_token {
        "a" | "an" => 1,
        other => u64::from(parse_spoken_number(other)?),
    };
    let secs = match unit {
        "second" | "seconds" | "sec" | "secs" => amount,
        "minute" | "minutes" | "min" | "mins" => amount.checked_mul(60)?,
        "hour" | "hours" | "hr" | "hrs" => amount.checked_mul(3600)?,
        _ => return None,
    };
    if (crate::memory::MIN_TIMER_DURATION_SECS..=crate::memory::MAX_TIMER_DURATION_SECS)
        .contains(&secs)
    {
        Some(secs)
    } else {
        None
    }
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
        let slice = &cleaned_original[idx..];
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
        "my", "the", "this", "that", "your", "our", "their", "a", "an", "work", "homework",
        "task", "tasks", "theme", "what", "how", "why", "when", "where", "who",
    ];
    if words.iter().any(|w| DISALLOWED_WORDS.contains(w)) {
        return false;
    }
    true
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

fn parse_percent_phrase(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    let stripped = if let Some(rest) = trimmed.strip_suffix("percent") {
        // Require whitespace before "percent" (or digit directly preceding it) to avoid stripping unrelated words.
        if rest.is_empty() || rest.ends_with(char::is_whitespace) || rest.ends_with(|c: char| c.is_ascii_digit()) {
            rest.trim()
        } else {
            trimmed
        }
    } else if let Some(rest) = trimmed.strip_suffix('%') {
        rest.trim()
    } else {
        trimmed
    };
    parse_spoken_number(stripped)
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
        assert_eq!(strip_wake_prefix("Hey Orca, mute the mic."), "mute the mic.");
        assert_eq!(strip_wake_prefix("orca workspace 2"), "workspace 2");
        assert_eq!(strip_wake_prefix("Hey Jarvis! Lock screen"), "Lock screen");
        // Must not strip mid-word like "orcas".
        assert_eq!(strip_wake_prefix("orcas are whales"), "orcas are whales");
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
        assert_action("Hey Orca, close this window.", "window_close_active", json!({}));
        assert_action("fullscreen", "window_toggle_fullscreen", json!({}));
        assert_action("toggle layout", "workspace_layout_toggle", json!({}));
        assert_action("focus Firefox", "window_focus_app", json!({ "app_name": "firefox" }));
        assert_action("Hey Orca, focus Slack!", "window_focus_app", json!({ "app_name": "slack" }));
        assert_action("focus terminal", "window_focus_app", json!({ "app_name": "terminal" }));
        assert_action("focus my terminal", "window_focus_app", json!({ "app_name": "terminal" }));
        assert_action("focus browser", "window_focus_app", json!({ "app_name": "browser" }));
        assert_action("focus my browser", "window_focus_app", json!({ "app_name": "browser" }));
        assert_action("focus files", "window_focus_app", json!({ "app_name": "files" }));
        assert_action("focus file manager", "window_focus_app", json!({ "app_name": "files" }));
        assert_action("focus my editor", "window_focus_app", json!({ "app_name": "editor" }));
        assert_action("open terminal", "launch_app", json!({ "app": "terminal" }));
        assert_action("open my terminal", "launch_app", json!({ "app": "terminal" }));
        assert_action("open browser", "launch_app", json!({ "app": "browser" }));
        assert_action("open my browser", "launch_app", json!({ "app": "browser" }));
        assert_action("open files", "launch_app", json!({ "app": "files" }));
        assert_action("open my editor", "launch_app", json!({ "app": "editor" }));
    }

    #[test]
    fn matches_audio_media_display_and_system_commands() {
        assert_action("volume up", "volume_adjust", json!({ "delta": "raise" }));
        assert_action("Turn the volume up!", "volume_adjust", json!({ "delta": "raise" }));
        assert_action("volume down", "volume_adjust", json!({ "delta": "lower" }));
        assert_action("volume up 15", "volume_adjust", json!({ "delta": "+15" }));
        assert_action(
            "turn volume down ten percent",
            "volume_adjust",
            json!({ "delta": "-10" }),
        );
        assert_action("set volume 40", "volume_adjust", json!({ "delta": "40%" }));
        assert_action("set volume to fifty percent", "volume_adjust", json!({ "delta": "50%" }));
        assert_action(
            "set volume to one hundred percent",
            "volume_adjust",
            json!({ "delta": "100%" }),
        );
        assert_action("mute", "volume_mute_toggle", json!({ "action": "mute" }));
        assert_action("unmute", "volume_mute_toggle", json!({ "action": "unmute" }));
        assert_action("mute the mic", "mic_mute_toggle", json!({}));
        assert_action("play", "media_control", json!({ "action": "play" }));
        assert_action("pause", "media_control", json!({ "action": "pause" }));
        assert_action("next track", "media_control", json!({ "action": "next" }));
        assert_action("previous track", "media_control", json!({ "action": "previous" }));

        assert_action("brightness up", "brightness_adjust", json!({ "value": "+10%" }));
        assert_action("brightness down", "brightness_adjust", json!({ "value": "10%-" }));
        assert_action("brightness 80 percent", "brightness_adjust", json!({ "value": "80%" }));
        assert_action("brightness fifty percent", "brightness_adjust", json!({ "value": "50%" }));
        assert_action(
            "set brightness to twenty five percent",
            "brightness_adjust",
            json!({ "value": "25%" }),
        );

        assert_action("toggle nightlight", "nightlight_toggle", json!({}));
        assert_action("do not disturb", "dnd_toggle", json!({}));
        assert_action("take a screenshot", "screenshot_take", json!({ "mode": "fullscreen" }));
        assert_action("screenshot region", "screenshot_take", json!({ "mode": "region" }));
        assert_action("lock screen", "system_lock", json!({}));
    }

    #[test]
    fn matches_reminders_time_and_battery() {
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
            "what reminders do I have?",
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
        assert_action("show numbers", "browser_badges", json!({ "action": "show" }));
        assert_action("Hey Orca, show browser numbers.", "browser_badges", json!({ "action": "show" }));
        assert_action("hide numbers", "browser_badges", json!({ "action": "hide" }));
        assert_action("click 14", "browser_badges", json!({ "action": "click", "num": 14 }));
        assert_action("click number fourteen", "browser_badges", json!({ "action": "click", "num": 14 }));
        assert_action("click one hundred twenty", "browser_badges", json!({ "action": "click", "num": 120 }));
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
        assert_action("set volume to 80 percent", "volume_adjust", json!({ "delta": "80%" }));
    }

    #[test]
    fn m4_exact_brightness_and_everyday_t0_reflexes() {
        // 1. Expanded natural brightness phrasings
        assert_action("brightness to 50%", "brightness_adjust", json!({ "value": "50%" }));
        assert_action("brightness 50%", "brightness_adjust", json!({ "value": "50%" }));
        assert_action("set brightness to 100%", "brightness_adjust", json!({ "value": "100%" }));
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
        assert_action("max brightness", "brightness_adjust", json!({ "value": "100%" }));
        assert_action("full brightness", "brightness_adjust", json!({ "value": "100%" }));
        assert_action("half brightness", "brightness_adjust", json!({ "value": "50%" }));
        assert_action("minimum brightness", "brightness_adjust", json!({ "value": "10%" }));
        assert_action("min brightness", "brightness_adjust", json!({ "value": "10%" }));
        assert_action("dim the screen", "brightness_adjust", json!({ "value": "15%-" }));
        assert_action("dim screen", "brightness_adjust", json!({ "value": "15%-" }));
        assert_action("brighten the screen", "brightness_adjust", json!({ "value": "+15%" }));
        assert_action("brighten screen", "brightness_adjust", json!({ "value": "+15%" }));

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
        assert_action("fullscreen", "window_toggle_fullscreen", json!({}));
        assert_action("toggle fullscreen", "window_toggle_fullscreen", json!({}));
        assert_action("exit fullscreen", "window_toggle_fullscreen", json!({}));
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
        assert_action(
            "weather",
            "omarchy_utility",
            json!({ "action": "weather" }),
        );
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
        assert_action(
            "float this window",
            "window_arrange",
            json!({ "action": "toggle_floating" }),
        );
        assert_action(
            "toggle floating",
            "window_arrange",
            json!({ "action": "toggle_floating" }),
        );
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
                other => panic!("expected browser_tab_control({expected_action}) for '{phrase}', got {other:?}"),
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
        assert_action("show my usage", "get_usage_metrics", json!({ "window": "today" }));
        assert_action("Hey Orca, usage stats", "get_usage_metrics", json!({ "window": "today" }));
        assert_action("usage metrics", "get_usage_metrics", json!({ "window": "today" }));
        assert_action(
            "how much did I spend today?",
            "get_usage_metrics",
            json!({ "window": "today" }),
        );
        assert_action("usage this week", "get_usage_metrics", json!({ "window": "7d" }));
        assert_action("30 day usage", "get_usage_metrics", json!({ "window": "30d" }));
        assert_action("all time usage", "get_usage_metrics", json!({ "window": "all" }));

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
        // Out-of-bounds timer (<5s) escalates cleanly.
        assert_eq!(route("set a 2 second timer"), RouterDecision::EscalateToLlm);

        // 4. Routines list
        assert_action("list my routines", "routine_list", json!({}));
        assert_action("show my routines", "routine_list", json!({}));
    }
}
