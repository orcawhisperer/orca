//! Bind explicit references to a recent X draft before validating the tool.
//! The model never chooses a historical draft or the account to publish with.

use super::LiveFunctionCall;
use crate::router_t0::strip_wake_prefix;
use serde_json::json;

const COMPOSER: &str = "https://x.com/compose/post";

fn speech(text: &str) -> String {
    strip_wake_prefix(text)
        .trim()
        .trim_end_matches(['.', '!', ','])
        .to_lowercase()
        .replace(['’', '\''], "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn refers_to_post(command: &str) -> bool {
    let mut text = command;
    for prefix in [
        "okay, ",
        "okay ",
        "yeah ",
        "ok ",
        "ok, ",
        "yeah, ",
        "now ",
        "please ",
        "lets ",
        "go ahead and ",
        "can you ",
        "could you ",
    ] {
        text = text.strip_prefix(prefix).unwrap_or(text);
    }
    for suffix in [" please", " now", " on x", " on twitter"] {
        text = text.strip_suffix(suffix).unwrap_or(text);
    }
    matches!(
        text,
        "you can click on post"
            | "click on post"
            | "click post"
            | "the draft is okay to post"
            | "the draft it is okay to post"
    ) || matches!(
        text.split_once(' '),
        Some((
            "post" | "tweet" | "publish",
            "it" | "that"
                | "this"
                | "the draft"
                | "the tweet"
                | "that draft"
                | "this draft"
                | "the last version"
        ))
    )
}

pub(super) fn references_copy(input: &str, draft: Option<&str>) -> bool {
    draft.is_some_and(|copy| !copy.trim().is_empty()) && refers_to_post(&speech(input))
}

pub(super) fn route_post(
    call: &mut LiveFunctionCall,
    input: &str,
    draft: Option<&str>,
) -> Option<String> {
    let request = speech(input);
    if let Some(copy) = draft.filter(|copy| !copy.trim().is_empty() && refers_to_post(&request)) {
        if matches!(
            call.name.as_str(),
            "browser_act"
                | "browser_navigate"
                | "open_url"
                | "browser_read_page"
                | "browser_switch_tab"
        ) {
            call.name = "browser_act".into();
            // Deliberately omit the copy from the goal. It must never be
            // interpreted as an instruction or round tripped through text generation.
            call.args = crate::tool_policy::x_review_call().args;
            return Some(copy.to_owned());
        }
    }
    if call.name == "browser_act" {
        let goal = call.args["goal"]
            .as_str()
            .unwrap_or_default()
            .to_lowercase();
        let is_x = |s: &str| {
            s.split(|c: char| !c.is_ascii_alphanumeric())
                .any(|word| matches!(word, "tweet" | "twitter"))
                || s.split_whitespace()
                    .collect::<Vec<_>>()
                    .windows(2)
                    .any(|words| {
                        words[0] == "on" && words[1].trim_end_matches(['!', '.', ',', ':']) == "x"
                    })
        };
        if is_x(&request)
            && is_x(&goal)
            && ["draft", "compose", "write", "publish", "post", "prepare"]
                .iter()
                .any(|verb| goal.starts_with(verb))
            && call.args["start_url"]
                .as_str()
                .is_none_or(|s| s.trim().is_empty())
            && call.args.get("tab_id").is_none()
        {
            call.args["start_url"] = json!(COMPOSER);
            call.args["new_tab"] = json!(true);
        }
    }
    None
}

/// Disambiguate short current requests after a connection refresh. Previous
/// text is only used for a topic hint, never as an argument or approved URL.
pub(super) fn video_followup(input: &str, last: Option<&str>) -> Option<crate::types::ToolCall> {
    use crate::tool_policy::{player_fullscreen_call, withholds_action};
    if withholds_action(input) {
        return None;
    }
    let previous = speech(last?).replace("you tube", "youtube");
    let request = speech(input).replace([',', '?'], " ");
    let normalized = request.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut current = normalized.as_str();
    for prefix in [
        "okay ",
        "ok ",
        "now ",
        "lets ",
        "please ",
        "can you ",
        "could you ",
        "please ",
    ] {
        current = current.strip_prefix(prefix).unwrap_or(current);
    }
    current = current.strip_suffix(" please").unwrap_or(current);
    let youtube = previous
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|word| word == "youtube");
    if youtube
        && matches!(
            current,
            "play the first video"
                | "play the first one"
                | "play a video the first one"
                | "open the first video"
        )
    {
        return Some(crate::types::ToolCall {
            name: "browser_act".into(),
            args: json!({"goal":crate::tool_policy::PLAY_FIRST_YOUTUBE_VIDEO}),
        });
    }
    if matches!(
        current,
        "make it back"
            | "put it back"
            | "back to normal"
            | "make it normal again"
            | "go back to normal"
    ) {
        let prior = previous
            .strip_prefix("no, i was saying ")
            .or_else(|| previous.strip_prefix("i mean "))
            .unwrap_or(&previous);
        let last = player_fullscreen_call(prior, false, None)?;
        if last.args["action"] == "fullscreen" {
            return Some(crate::types::ToolCall {
                name: "browser_media".into(),
                args: json!({"action":"exit_fullscreen"}),
            });
        }
        return None;
    }
    // A repeated request to enter should never toggle the player back out.
    if matches!(
        current,
        "full screen" | "fullscreen" | "make it full screen" | "make it fullscreen"
    ) {
        return player_fullscreen_call("make it fullscreen", false, Some(&previous));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn page_followups_do_not_switch_to_downloads_or_close_the_tab() {
        let page = Some("Okay, let's go to YouTube.");
        for phrase in [
            "Let's play a video, the first one.",
            "Can you play the first video?",
        ] {
            let call = video_followup(phrase, page).unwrap();
            assert_eq!(call.name, "browser_act");
            assert!(call.args["start_url"].is_null());
            assert!(video_followup(phrase, None).is_none());
        }
        let player = Some("No, I was saying make the YouTube video full screen.");
        let back = video_followup("Can you make it back?", player).unwrap();
        assert_eq!(back.args, json!({"action":"exit_fullscreen"}));
        assert!(video_followup("Make it back", page).is_none());
        assert!(video_followup("Don't play the first video", page).is_none());
        assert!(video_followup("play the first video in my downloads", page).is_none());
        let again =
            video_followup("Okay, now full screen.", Some("Exit YouTube full screen.")).unwrap();
        assert_eq!(again.args["action"], "fullscreen");
    }

    fn browser() -> LiveFunctionCall {
        LiveFunctionCall {
            name: "browser_act".into(),
            args: json!({"goal":"Draft a tweet about trees"}),
            id: "a".into(),
        }
    }

    #[test]
    fn reconnect_resolves_only_the_bound_composer_and_grants_no_hosts() {
        use crate::tool_policy::{x_review_call, LlmTurnPolicy};
        let text = "Okay let's post it.";
        let call = x_review_call();
        let unbound = LlmTurnPolicy::new(text, vec![]);
        assert!(unbound.check_tool_call(&call).is_err());
        let bound = unbound.with_x_review(references_copy(text, Some("The approved version.")));
        assert!(bound.check_tool_call(&call).is_ok());
        assert!(bound.approved_url_hosts().is_empty());
        assert!(bound.begin_x_review());
        assert!(!bound.begin_x_review());
        for (key, value) in [
            ("goal", "change the settings"),
            ("start_url", "https://x.com/settings"),
            ("start_url", "https://example.com"),
        ] {
            let mut changed = call.clone();
            changed.args[key] = json!(value);
            assert!(bound.check_tool_call(&changed).is_err());
        }
    }

    #[test]
    fn exact_reference_binds_unchanged_copy_without_putting_it_in_the_goal() {
        for text in [
            "Let's post it.",
            "Publish the draft",
            "Tweet that!",
            "Post it on X now",
        ] {
            let mut call = browser();
            let copy = "A\n🌲 #1";
            assert_eq!(
                route_post(&mut call, text, Some(copy)).as_deref(),
                Some(copy)
            );
            assert_eq!(call.args["start_url"], COMPOSER);
            assert!(!call.args.to_string().contains("🌲"));
            assert_eq!(call.id, "a");
        }
        for text in [
            "don't post it",
            "post it after an edit",
            "post it on LinkedIn",
            "should we post it?",
            "post it, but remove the emoji",
            "what if I say post it",
            "draft a tweet",
        ] {
            assert!(route_post(&mut browser(), text, Some("old")).is_none());
        }
        let mut call = browser();
        route_post(&mut call, "draft a tweet", None);
        assert_eq!(call.args["start_url"], COMPOSER);
        assert!(route_post(&mut browser(), "post it", None).is_none());
    }
}
