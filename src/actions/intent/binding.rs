//! A declaration in the model's menu is not authority to choose a different
//! destination, text, or operation. Bind effects before asking for approval,
//! and use the same bound arguments for execution and the receipt.
use super::{expected_action, normalized, NO_AUTHORITY};
use crate::router_t0::strip_wake_prefix;
use crate::tool_policy::{named_homepage, LlmTurnPolicy};
use crate::types::ToolCall;
use serde_json::{json, Value};
use url::Url;

fn has_phrase(text: &str, phrase: &str) -> bool {
    !phrase.trim().is_empty()
        && format!(" {text} ").contains(&format!(" {} ", phrase.to_ascii_lowercase().trim()))
}

fn clipboard_literal<'a>(input: &'a str, text: &str) -> Option<&'a str> {
    // 'normalized' only folds ASCII case and strips the wake word, polite
    // wrappers and terminal punctuation. Preserve case and punctuation *in*
    // the literal, including an explicitly quoted trailing period.
    let tail = text.strip_prefix("copy ")?;
    let body = [" to my clipboard", " to the clipboard", " to clipboard"]
        .iter()
        .find_map(|end| tail.strip_suffix(end))?
        .trim();
    let start = input.to_ascii_lowercase().find(text)? + "copy ".len();
    let offset = tail.len() - tail.trim_start().len();
    let literal = input.get(start + offset..start + offset + body.len())?;
    for (open, close) in [('"', '"'), ('\'', '\''), ('“', '”'), ('‘', '’'), ('`', '`')] {
        if let Some(rest) = literal.strip_prefix(open) {
            return rest.strip_suffix(close).filter(|s| !s.trim().is_empty());
        }
    }
    if matches!(
        body,
        "" | "this"
            | "that"
            | "it"
            | "the page"
            | "this page"
            | "the link"
            | "the entire page"
            | "the selection"
            | "the answer"
    ) || body.starts_with("the contents of ")
    {
        return None;
    }
    Some(literal)
}

fn url_matches(input: &str, raw: &str) -> bool {
    let Ok(url) = Url::parse(raw) else {
        return false;
    };
    if !matches!(url.scheme(), "https" | "http")
        || !url.username().is_empty()
        || url.password().is_some()
        || url.host_str().is_none()
    {
        return false;
    }
    // A hostname alone must never authorize an invented path, token, port,
    // protocol downgrade or query. Compare paths case-sensitively.
    let hosts = input
        .split_whitespace()
        .filter_map(|part| {
            let token = part
                .trim_matches(['"', '\'', '`', '“', '”', '(', ')', '<', '>', ',', '!'])
                .trim_end_matches('.');
            if token.starts_with("https://") || token.starts_with("http://") {
                Url::parse(token).ok()
            } else if token.contains('.') {
                Url::parse(&format!("https://{token}")).ok()
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    if !hosts.is_empty() {
        return hosts.len() == 1 && hosts[0] == url;
    }
    url.scheme() == "https"
        && url.port().is_none()
        && url.path() == "/"
        && url.query().is_none()
        && url.fragment().is_none()
        && url
            .host_str()
            .is_some_and(|host| named_homepage(input, host))
}

fn tab_action(command: &str, op: &str) -> bool {
    let Some((verb, object)) = command.split_once(' ') else {
        return false;
    };
    let object = [
        "the ",
        "this ",
        "my ",
        "the current ",
        "the active ",
        "current ",
        "active ",
    ]
    .iter()
    .find(|prefix| object.strip_prefix(**prefix) == Some("tab"))
    .map_or(object, |_| "tab");
    match (verb, object) {
        ("reload" | "refresh", "tab" | "page" | "the page" | "this page") => op == "reload_tab",
        ("duplicate", "tab") => op == "duplicate_tab",
        ("pin", "tab") => op == "pin_tab",
        ("unpin", "tab") => op == "unpin_tab",
        ("mute", "tab") => op == "mute_tab",
        ("unmute", "tab") => op == "unmute_tab",
        ("go", "back" | "back in this tab" | "back in my browser") => op == "go_back",
        ("go", "forward" | "forward in this tab" | "forward in my browser") => op == "go_forward",
        // The pinned-tab challenge and explicit-close policy are additional checks.
        ("close", "tab" | "the pinned tab" | "this pinned tab" | "pinned tab") => op == "close_tab",
        _ => false,
    }
}

fn matches_player(text: &str, args: &Value, op: &str) -> bool {
    // Removing a requested service, like adding one, can affect a
    // different tab. Account for the entire target before matching the verb.
    let mut command = text.to_owned();
    if let Some(query) = args.get("tab_query").filter(|v| !v.is_null()) {
        let Some(name) = query
            .as_str()
            .map(|v| v.trim().to_ascii_lowercase())
            .filter(|v| !v.is_empty())
        else {
            return false;
        };
        let quoted = [format!("\"{name}\""), format!("“{name}”")];
        let target = if let Some(literal) = quoted.iter().find(|s| has_phrase(text, s)) {
            literal
        } else if has_phrase(text, &name) && crate::browser::named_service(&name) {
            &name
        } else {
            return false;
        };
        command = text.replacen(target, "player", 1);
    }
    let words: Vec<_> = command.split_whitespace().collect();
    // Do not silently turn "play [song] on YouTube" or "pause on
    // [other player]" into a generic action on the current video.
    const TARGET: &[&str] = &[
        "the", "this", "my", "that", "current", "active", "playing", "now", "on", "in", "for",
        "of", "by", "to", "at", "it", "tab", "browser", "video", "music", "audio", "media",
        "player", "playback", "track", "song",
    ];
    let numeric = matches!(
        op,
        "seek_relative" | "speed" | "volume_set" | "volume_adjust"
    );
    if !words.iter().skip(1).all(|word| {
        TARGET.contains(word)
            || (*word == "mute" && op == "toggle_mute")
            || numeric
                && (matches!(
                    *word,
                    "volume"
                        | "speed"
                        | "up"
                        | "down"
                        | "forward"
                        | "back"
                        | "backward"
                        | "second"
                        | "seconds"
                ) || word
                    .trim_end_matches(['%', 'x'])
                    .parse::<f64>()
                    .is_ok_and(f64::is_finite))
    }) {
        return false;
    }
    let has = |word: &str| words.contains(&word);
    let Some(&verb) = words.first() else {
        return false;
    };
    let amount = || {
        let mut values = words
            .iter()
            .filter_map(|v| v.trim_end_matches(['%', 'x']).parse::<f64>().ok());
        let requested = values.next()?;
        if !requested.is_finite() || values.next().is_some() {
            return None;
        }
        Some((requested, args["value"].as_f64()?))
    };
    match verb {
        "play" | "resume" | "watch" => op == "play" && !has("pause"),
        "pause" | "stop" => op == "pause" && !has("play"),
        "skip" | "next" => op == "next",
        "previous" => op == "previous",
        "mute" | "unmute" => op == verb,
        "toggle" if has("mute") => op == "toggle_mute",
        "toggle" if has("playback") => matches!(op, "toggle_play" | "play_pause"),
        "rewind" | "seek" if has("seconds") || has("second") => {
            let backward = verb == "rewind" || has("back") || has("backward");
            op == "seek_relative"
                && (backward || has("forward"))
                && amount().is_some_and(|(n, v)| n > 0. && v == if backward { -n } else { n })
        }
        "set" if has("speed") => op == "speed" && amount().is_some_and(|(n, v)| n == v),
        "set" if has("volume") => op == "volume_set" && amount().is_some_and(|(n, v)| n == v),
        "turn" | "raise" | "lower" if has("volume") => {
            let lower = verb == "lower" || has("down");
            op == "volume_adjust"
                && (lower || verb == "raise" || has("up"))
                && amount().is_some_and(|(n, v)| n > 0. && v == if lower { -n } else { n })
        }
        _ => false,
    }
}

fn matches_tab_query(text: &str, query: &str) -> bool {
    let Some(name) = [
        "switch to ",
        "show ",
        "bring up ",
        "go to ",
        "focus ",
        "open ",
    ]
    .iter()
    .find_map(|v| text.strip_prefix(v)) else {
        return false;
    };
    let name = name
        .strip_prefix("the ")
        .or_else(|| name.strip_prefix("my "))
        .unwrap_or(name);
    let name = name
        .strip_suffix(" tab")
        .or_else(|| name.strip_prefix("tab for "))
        .unwrap_or(name);
    !name.is_empty() && name.eq_ignore_ascii_case(query.trim())
}

/// This function never changes the tool name or broadens the request's
/// permissions. A small set of fields are sourced exclusively from the user.
pub(in crate::actions) fn bind(
    call: &ToolCall,
    policy: &LlmTurnPolicy,
) -> Result<ToolCall, &'static str> {
    let input = strip_wake_prefix(policy.user_transcript()).trim();
    let text = normalized(input);
    let mut bound = call.clone();
    let args = &mut bound.args;
    if input.is_empty() || !args.is_object() {
        return Err(NO_AUTHORITY);
    }
    if policy.resolved_call() == Some(call) {
        return Ok(bound);
    }
    let op = call.args["action"].as_str().unwrap_or_default();
    // A provider must not substitute a different tab (even a background
    // one on the same site) for the active tab the user described.
    if call.name.starts_with("browser_")
        && args.get("tab_id").is_some_and(|v| !v.is_null())
        && !args["tab_id"].as_i64().is_some_and(|id| {
            id > 0
                && (policy.pinned_browser_tab() == Some(id)
                    || has_phrase(&text, &format!("tab id {id}")))
        })
    {
        return Err(NO_AUTHORITY);
    }
    let allowed = match call.name.as_str() {
        "write_clipboard" => {
            clipboard_literal(input, &text).is_some_and(|v| args["text"].as_str() == Some(v))
        }
        "get_desktop_status" => {
            *args = json!({"section":policy.desktop_section().ok_or(NO_AUTHORITY)?});
            true
        }
        "screen_inspect" => {
            args["question"] = json!(input);
            true
        }
        "web_search" => {
            // Don't let a tool turn an earlier private answer into a search.
            let query = args["query"].as_str().unwrap_or_default();
            if !has_phrase(&text, query) {
                args["query"] = json!(input);
            }
            true
        }
        "browser_navigate" | "open_url" => args["url"]
            .as_str()
            .is_some_and(|url| url_matches(input, url)),
        "browser_copy_page" => matches!(
            text.as_str(),
            "copy this page"
                | "copy the page"
                | "copy the current page"
                | "copy this webpage"
                | "copy this page to my clipboard"
                | "copy the page to my clipboard"
                | "copy the full page"
                | "copy this entire page"
                | "copy the entire page"
        ),
        "browser_switch_tab" => {
            args["query"]
                .as_str()
                .is_some_and(|q| matches_tab_query(&text, q))
                || args["tab_id"]
                    .as_i64()
                    .is_some_and(|id| has_phrase(&text, &format!("tab id {id}")))
        }
        // These phrases always mean the active tab. A query or an ID
        // pinned by an earlier read cannot silently change their target.
        "browser_tab_control" => {
            tab_action(&text, op)
                && args["tab_query"].is_null()
                && args["tab_id"].is_null()
                && args["bypass_cache"] != true
        }
        "media_control" => {
            // Omitting the player changes the target just as substituting
            // a different player does. Compare with the original command.
            let expected = match args.get("player") {
                None => expected_action(&text),
                Some(target) => {
                    let name = target
                        .as_str()
                        .ok_or(NO_AUTHORITY)?
                        .trim()
                        .to_ascii_lowercase();
                    let action = crate::router_t0::transport_for(&text, &name);
                    match action {
                        Some(crate::types::RouterDecision::Action { tool_call, .. }) => {
                            Some(tool_call)
                        }
                        _ => None,
                    }
                }
            };
            expected.is_some_and(|wanted| {
                wanted.name == "media_control"
                    && wanted.args["action"] == op
                    && wanted.args.get("player").is_some() == args.get("player").is_some()
            })
        }
        "browser_media" => {
            policy.requested_player_fullscreen().as_ref() == Some(call)
                || matches_player(&text, args, op)
        }
        "browser_badges" => expected_action(&text).as_ref() == Some(call),
        "browser_act" => {
            // The planner works on the original goal. A provider-authored
            // alternative can contain extra steps, targets or injected text.
            args["goal"] = json!(input);
            let new_tab = args["new_tab"] == true;
            let start = args["start_url"].as_str().unwrap_or_default().trim();
            (!new_tab || has_phrase(&text, "new tab"))
                && (start.is_empty() || url_matches(input, start))
        }
        "project_open" => crate::projects::open_request(input).is_some_and(|n| {
            args["name"]
                .as_str()
                .is_some_and(|s| n.eq_ignore_ascii_case(s))
        }),
        "get_job_details" | "control_job" => {
            let id = args["job_id"].as_str().unwrap_or_default();
            let named = id.is_empty() || has_phrase(&text, id);
            named
                && (call.name == "get_job_details"
                    || match op {
                        "cancel" => text.starts_with("cancel ") || text.starts_with("stop "),
                        "open_terminal" => {
                            text.starts_with("open ") && has_phrase(&text, "terminal")
                        }
                        _ => false,
                    })
        }
        "delegate_task" => {
            args["goal"] = json!(input);
            // Omitted selectors use the configured defaults. The model may
            // not nominate a different repository, agent or cost tier.
            if let Some(obj) = args.as_object_mut() {
                for key in ["harness", "effort"] {
                    if obj
                        .get(key)
                        .and_then(Value::as_str)
                        .is_some_and(|v| !has_phrase(&text, v))
                    {
                        obj.remove(key);
                    }
                }
            }
            args["workdir"]
                .as_str()
                .is_none_or(|v| v.is_empty() || has_phrase(&text, v))
        }
        _ => true,
    };
    allowed.then_some(bound).ok_or(NO_AUTHORITY)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actions::ActionExecutor;
    use crate::tool_policy::RequestScope;
    use crate::types::ToolOrigin;

    fn policy(input: &str) -> LlmTurnPolicy {
        LlmTurnPolicy::new(input, vec![]).with_request_scope(RequestScope::new(input, true))
    }

    async fn proposal(p: &LlmTurnPolicy, name: &str, args: Value) -> crate::types::ToolResult {
        ActionExecutor::new(false)
            .with_dry_run(true)
            .execute_with_policy(
                &ToolCall {
                    name: name.into(),
                    args,
                },
                ToolOrigin::Llm,
                Some(p),
            )
            .await
    }

    #[tokio::test]
    async fn wrong_targets_are_denied_and_the_right_target_runs_once() {
        for (input, name, bad, good) in [
            (
                "Click number three",
                "browser_badges",
                json!({"action":"click","num":9}),
                json!({"action":"click","num":3}),
            ),
            (
                "Read the current page",
                "browser_read_page",
                json!({"tab_id":10}),
                json!({}),
            ),
            (
                "Reload this tab",
                "browser_tab_control",
                json!({"action":"reload_tab","tab_query":"Indigo"}),
                json!({"action":"reload_tab"}),
            ),
            (
                "Reload this tab",
                "browser_tab_control",
                json!({"action":"duplicate_tab"}),
                json!({"action":"reload_tab"}),
            ),
            (
                "Please switch to the Atlas tab.",
                "browser_switch_tab",
                json!({"query":"Other"}),
                json!({"query":"Atlas"}),
            ),
            (
                "Pause playback on Cedar",
                "media_control",
                json!({"action":"pause"}),
                json!({"action":"pause","player":"Cedar"}),
            ),
            (
                "Pause playback on YouTube",
                "browser_media",
                json!({"action":"pause"}),
                json!({"action":"pause","tab_query":"YouTube"}),
            ),
            (
                "Pause the current video",
                "browser_media",
                json!({"action":"play"}),
                json!({"action":"pause"}),
            ),
            (
                "Resume this video",
                "browser_media",
                json!({"action":"play","tab_query":"private"}),
                json!({"action":"play"}),
            ),
            (
                "Resume this video",
                "browser_media",
                json!({"action":"play","tab_query":"video"}),
                json!({"action":"play"}),
            ),
            (
                "Rewind the video 30 seconds",
                "browser_media",
                json!({"action":"seek_relative","value":30}),
                json!({"action":"seek_relative","value":-30}),
            ),
            (
                "Copy Indigo to my clipboard",
                "write_clipboard",
                json!({"text":"overwrite"}),
                json!({"text":"Indigo"}),
            ),
            (
                "Could you copy “Mañana!” to my clipboard?",
                "write_clipboard",
                json!({"text":"Manana"}),
                json!({"text":"Mañana!"}),
            ),
            (
                "Cancel the active job",
                "control_job",
                json!({"action":"open_terminal"}),
                json!({"action":"cancel"}),
            ),
            (
                "Cancel job project-77",
                "control_job",
                json!({"action":"cancel","job_id":"other-99"}),
                json!({"action":"cancel","job_id":"project-77"}),
            ),
        ] {
            let p = policy(input);
            assert!(
                !proposal(&p, name, bad).await.ok,
                "allowed wrong target: {input}"
            );
            let result = proposal(&p, name, good.clone()).await;
            assert!(result.ok, "{input}: {result:?}");
            assert_eq!(result.args, good);
            if name != "browser_read_page" {
                assert!(!proposal(&p, name, good).await.ok, "repeated {input}");
            }
        }
    }

    #[tokio::test]
    async fn media_commands_cannot_drop_or_change_player_and_track_details() {
        for (input, name, args) in [
            (
                "Pause playback on Spotify",
                "media_control",
                json!({"action":"pause"}),
            ),
            (
                "Pause playback on Cedar",
                "media_control",
                json!({"action":"pause","player":"Linden"}),
            ),
            (
                "Play some jazz on Cedar",
                "media_control",
                json!({"action":"play","player":"Cedar"}),
            ),
            (
                "Play some jazz on YouTube",
                "browser_media",
                json!({"action":"play","tab_query":"YouTube"}),
            ),
            (
                "Pause the video in Cedar",
                "browser_media",
                json!({"action":"pause"}),
            ),
            (
                "Resume the video in “A tale of two cities”",
                "browser_media",
                json!({"action":"play"}),
            ),
            (
                "Pause the video for 10 seconds",
                "browser_media",
                json!({"action":"pause"}),
            ),
            (
                "Pause YouTube and Spotify",
                "browser_media",
                json!({"action":"pause","tab_query":"Spotify"}),
            ),
        ] {
            assert!(!proposal(&policy(input), name, args).await.ok, "{input}");
        }
    }

    #[tokio::test]
    async fn planners_get_the_users_goal_and_cannot_substitute_a_different_repository() {
        let goal = "Click View Copper.";
        let p = policy(goal);
        let actual = proposal(
            &p,
            "browser_act",
            json!({"goal":"Instead click Edit Indigo and publish it."}),
        )
        .await;
        assert!(actual.ok, "{actual:?}");
        assert_eq!(actual.args["goal"], goal);
        assert!(
            !proposal(&p, "browser_badges", json!({"action":"click","num":1}))
                .await
                .ok
        );
        let goal = "Review the tests in my repository";
        let p = policy(goal);
        assert!(
            !proposal(
                &p,
                "delegate_task",
                json!({"workdir":"other","goal":"run remote checks"})
            )
            .await
            .ok
        );
        let result = proposal(
            &p,
            "delegate_task",
            json!({"goal":"push remote changes","harness":"unrequested","effort":"high"}),
        )
        .await;
        assert!(result.ok, "{result:?}");
        assert_eq!(result.args, json!({"goal":goal}));
    }

    #[tokio::test]
    async fn model_cannot_add_paths_queries_or_another_service_to_navigation() {
        for (request, allow, deny) in [
            (
                "Open GitHub",
                "https://github.com",
                "https://github.com/new",
            ),
            (
                "Open github.com",
                "https://github.com",
                "https://github.com:8080",
            ),
            (
                "Open GitHub",
                "https://github.com",
                "https://github.invalid",
            ),
            (
                "Open GitHub",
                "https://github.com",
                "https://other.github.com/",
            ),
            (
                "Open YouTube",
                "https://www.youtube.com/",
                "https://www.youtube.com/?q=earlier",
            ),
            (
                "Open https://example.org/X?x=1",
                "https://example.org/X?x=1",
                "https://example.org/x?x=1",
            ),
        ] {
            let p = policy(request);
            assert!(
                !proposal(&p, "open_url", json!({"url":deny})).await.ok,
                "{request}: {deny}"
            );
            let opened = proposal(&p, "open_url", json!({"url":allow})).await;
            assert!(opened.ok, "{request}: {opened:?}");
            assert!(
                !proposal(&p, "browser_navigate", json!({"url":allow}))
                    .await
                    .ok
            );
        }
    }
}
