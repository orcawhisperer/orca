//! A model's text is not a receipt. Keep the evidence required by an
//! instruction even if no tool survives privacy or feature filtering.
use super::tool_result_minted_overlay;
use crate::types::ToolResult;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Expected {
    Timer,
    CancelTimer,
    Volume,
    Clipboard,
    ClipboardRead,
    Screen,
    Web,
    Tabs,
    Page,
    Browser,
    Media,
    Job,
    File,
    Launch,
    Device,
    Message,
}

impl Expected {
    pub(crate) fn missing(self) -> &'static str {
        match self {
            Self::Timer => {
                "I haven’t started a timer. Try saying “set a timer for” followed by a duration."
            }
            Self::CancelTimer => "I didn't cancel a timer. Which timer should I stop?",
            Self::Volume => "I didn't change the volume. Tell me the direction or level.",
            Self::Clipboard => "I didn't change the clipboard.",
            Self::ClipboardRead => "I couldn't read the clipboard. You can paste the text here.",
            Self::Screen => "I couldn't inspect the screen. Choose a window or monitor to share.",
            Self::Web => "I couldn't check a live source for that.",
            Self::Tabs => "I couldn't check your tabs. Check the browser connection.",
            Self::Page => {
                "I couldn't read that page. Check the browser connection or paste the text here."
            }
            Self::Browser => {
                "I didn't run that browser action. Check the browser connection and active tab."
            }
            Self::Media => "I didn't change playback. Which player should I control?",
            Self::Job => {
                "I didn't change any background jobs. Check Activity for their current status."
            }
            Self::File => "I couldn't access that file. Try searching for it by name.",
            Self::Launch => "I didn't launch anything. I couldn't confirm the destination.",
            Self::Device => "I didn't change any desktop settings.",
            Self::Message => "I didn't send or publish anything.",
        }
    }

    fn accepts(self, name: &str) -> bool {
        match self {
            Self::Timer => name == "timer_set",
            Self::CancelTimer => name == "timer_cancel",
            Self::Volume => matches!(
                name,
                "volume_adjust" | "volume_mute_toggle" | "browser_media"
            ),
            Self::Clipboard => matches!(name, "write_clipboard" | "browser_copy_page"),
            Self::ClipboardRead => name == "read_clipboard",
            Self::Screen => name == "screen_inspect",
            Self::Web => name == "web_search" || name == "browser_read_page",
            Self::Tabs => name == "browser_list_tabs",
            Self::Page => name == "browser_read_page",
            Self::Browser => matches!(
                name,
                "browser_act"
                    | "browser_badges"
                    | "browser_tab_control"
                    | "browser_navigate"
                    | "browser_switch_tab"
                    | "browser_media"
                    | "open_url"
            ),
            Self::Media => matches!(name, "media_control" | "browser_media" | "browser_act"),
            Self::Job => matches!(name, "delegate_task" | "control_job"),
            Self::File => matches!(name, "file_preview" | "file_find" | "file_open"),
            Self::Launch => matches!(
                name,
                "launch_app"
                    | "file_open"
                    | "open_url"
                    | "project_open"
                    | "browser_navigate"
                    | "browser_act"
                    | "browser_switch_tab"
                    | "browser_tab_control"
            ),
            Self::Device => matches!(
                name,
                "mic_mute_toggle"
                    | "brightness_adjust"
                    | "workspace_switch"
                    | "window_move_workspace"
                    | "window_focus_app"
                    | "window_toggle_fullscreen"
                    | "focused_control"
                    | "workspace_layout_toggle"
                    | "nightlight_toggle"
                    | "dnd_toggle"
                    | "theme_set"
            ),
            Self::Message => name == "browser_act",
        }
    }

    pub(crate) fn without_result(self, results: &[ToolResult]) -> bool {
        !results.iter().any(|r| self.accepts(&r.name))
    }
}

/// Format action results from the executor. Raw page contents, model-written
/// job titles, and errors from third-party programs are not user receipts.
pub(crate) fn receipt(r: &ToolResult) -> Option<&str> {
    let data = r.data.as_ref();
    if tool_result_minted_overlay(r) {
        return Some(
            "I'm waiting for your approval. Review the request in Orca or press Escape to cancel.",
        );
    }
    let summary = match (r.name.as_str(), r.ok) {
        ("volume_adjust" | "volume_mute_toggle" | "brightness_adjust" | "media_control", true) => {
            r.summary.trim()
        }
        ("write_clipboard", true) => "I copied it to the clipboard.",
        ("browser_copy_page", true) => r.summary.trim(),
        ("browser_copy_page", false) => "I couldn't copy that page.",
        ("browser_tab_control" | "browser_media" | "browser_badges", true) => r.summary.trim(),
        (
            "browser_tab_control" | "browser_media" | "browser_badges" | "browser_switch_tab",
            false,
        ) => "I couldn't confirm that browser action. Check the active tab.",
        ("browser_navigate", true) => "I sent the navigation request to the browser.",
        ("browser_navigate", false) => "I couldn't confirm the navigation. Check the browser.",
        ("browser_switch_tab", true) => "I switched to the matching tab.",
        ("browser_act", ok) => {
            let actions = data
                .and_then(|d| d["confirmed_actions"].as_array())
                .map(Vec::as_slice)
                .unwrap_or_default();
            return Some(match (ok, actions) {
                (false, _) if data.is_some_and(|d|d["status"]=="cancelled") => {
                    if actions.is_empty() {"I stopped the browser task."}
                    else {"I stopped the browser task. Earlier actions may still have taken effect."}
                }
                (false, []) => "I couldn't confirm that browser action. Check the page before retrying.",
                (false, _) => "Some browser actions ran. I couldn't confirm the rest. Check the page before retrying.",
                (true, []) => "No browser action was confirmed.",
                (true, [one]) => match one.as_str() {
                    Some("selected_page") => "I selected the page. No further action was confirmed.",
                    Some("click") => "The browser confirmed one click. Check the page for the result.",
                    Some("type_text") => "The browser confirmed text entry.",
                    Some("select") => "The browser confirmed a selection.",
                    Some("scroll") => "The browser confirmed a scroll.",
                    Some("go_back") => "The browser confirmed going back.",
                    _ => "I couldn't verify the result. Check the page.",
                },
                (true, _) => "The browser confirmed several actions. Check the page for the result.",
            });
        }
        ("delegate_task" | "control_job", false) => {
            "I couldn't confirm the background job. Check Activity."
        }
        ("delegate_task", true) if data.is_some_and(|d| d["mode"] == "plan") => {
            "I started a read-only plan. No edits were requested from the worker."
        }
        ("delegate_task", true) => "I started a background job. You can follow it in Activity.",
        ("control_job", true) => match r.args["action"].as_str() {
            Some("cancel") => "I cancelled the background job.",
            Some("open_terminal") => "I requested the job terminal.",
            Some("send_followup") => "I sent the follow-up to the worker.",
            _ => "The job controller accepted the request. Check Activity.",
        },
        ("file_open", true) => "I sent the file to the desktop launcher.",
        ("file_open", false) => "I couldn't confirm a file launch.",
        ("media_control", false) => "I couldn't control the player.",
        ("browser_read_page", false) => "I couldn't read the requested page.",
        ("browser_list_tabs", false) => "I couldn't check your open tabs.",
        ("web_search", false) => "I couldn't check a live source for that.",
        _ => return None,
    };
    Some(if summary.is_empty() {
        "I couldn't verify the result."
    } else {
        summary
    })
}
