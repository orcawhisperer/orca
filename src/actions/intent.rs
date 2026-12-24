//! Bind model proposals to the user's words at the last point before
//! dispatch. A model can propose an operation. Repeated proposals (even
//! with distinct provider call IDs) cannot grant another permission.
mod binding;
pub(super) use binding::bind;

use crate::router_t0::{route, strip_wake_prefix};
use crate::tool_policy::{
    validate_mute_action, validate_timer_set_args, validate_volume_delta, LlmTurnPolicy,
    VolumeDelta,
};
use crate::types::{RouterDecision, ToolCall};
use serde_json::Value;

const NO_AUTHORITY: &str = "Policy denied: this request does not authorize that action or target. Ask the user to clarify.";
pub(super) const DUPLICATE: &str =
    "Policy denied: that action was already attempted. Check the result before trying again.";

fn normalized(input: &str) -> String {
    let lower = strip_wake_prefix(input).trim().to_ascii_lowercase();
    let mut command = lower.trim_end_matches(['.', '!', '?', ' ']);
    while let Some(rest) = ["please ", "could you ", "can you ", "would you "]
        .into_iter()
        .find_map(|v| command.strip_prefix(v))
    {
        command = rest.trim_start();
    }
    command
        .strip_suffix(" please")
        .unwrap_or(command)
        .to_string()
}

pub(crate) fn expected_action(input: &str) -> Option<ToolCall> {
    let text = normalized(input);
    let alternate = [
        "keep track of the next ",
        "keep track of ",
        "time the next ",
    ]
    .iter()
    .find_map(|prefix| text.strip_prefix(prefix))
    .map(|tail| format!("set a timer for {tail}"));
    let request = match text.as_str() {
        "make the sound a bit stronger" => "volume up",
        "make the sound a bit softer" => "volume down",
        _ => alternate.as_deref().unwrap_or(input),
    };
    match route(request) {
        RouterDecision::Action { tool_call, .. } => Some(tool_call),
        _ => None,
    }
}

fn same_effect(input: &str, proposed: &ToolCall) -> bool {
    let Some(expected) = expected_action(input) else {
        return false;
    };
    if expected.name != proposed.name {
        return false;
    }
    let a = &expected.args;
    let b = &proposed.args;
    match proposed.name.as_str() {
        "timer_set" => {
            let (Ok((time, label)), Ok((duration, proposed_label))) =
                (validate_timer_set_args(a), validate_timer_set_args(b))
            else {
                return false;
            };
            time == duration
                && proposed_label
                    .as_ref()
                    .is_none_or(|p| label.as_ref().is_some_and(|l| p.eq_ignore_ascii_case(l)))
        }
        "timer_cancel" => {
            let target = |v: &Value| {
                v.get("target")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty())
            };
            target(a) == target(b)
        }
        "volume_adjust" => {
            let delta = |v: &Value| {
                v.get("delta")
                    .and_then(Value::as_str)
                    .and_then(|v| validate_volume_delta(v).ok())
            };
            match (delta(a), delta(b)) {
                (Some(VolumeDelta::Raise), Some(VolumeDelta::RelativePlus(1..=10)))
                | (Some(VolumeDelta::Lower), Some(VolumeDelta::RelativeMinus(1..=10))) => true,
                (Some(a), Some(b)) => a == b,
                _ => false,
            }
        }
        "volume_mute_toggle" => {
            validate_mute_action(a.get("action").and_then(Value::as_str))
                == validate_mute_action(b.get("action").and_then(Value::as_str))
        }
        _ => false,
    }
}

pub(super) fn claim(call: &ToolCall, policy: Option<&LlmTurnPolicy>) -> Result<(), &'static str> {
    // Checking an intent is repeatable. Spending it is atomic, including
    // parallel dispatch and outcomes where a tool reply was lost.
    let family = match call.name.as_str() {
        "timer_set" | "timer_cancel" => "timer",
        "volume_adjust" | "volume_mute_toggle" => "volume",
        "read_clipboard" => "read_clipboard",
        "write_clipboard" => "write_clipboard",
        "browser_act" => "browser_action",
        "browser_badges" if call.args["action"] == "click" => "browser_action",
        "browser_tab_control"
        | "browser_copy_page"
        | "browser_switch_tab"
        | "browser_badges"
        | "browser_media"
        | "browser_navigate"
        | "open_url"
        | "media_control"
        | "project_open"
        | "delegate_task"
        | "control_job"
        | "file_open"
            if policy.is_some_and(LlmTurnPolicy::is_request_scoped) =>
        {
            "effect"
        }
        _ => return Ok(()),
    };
    let policy = policy.ok_or(NO_AUTHORITY)?;
    let input = policy.user_transcript();
    let text = normalized(input);
    let allowed = match family {
        "timer" | "volume" => same_effect(input, call),
        "read_clipboard" => {
            text.split(|c: char| !c.is_alphabetic())
                .any(|w| w == "clipboard")
                || text.contains("what i copied")
                || text == "what did i copy"
        }
        "write_clipboard" => {
            text.starts_with("copy ")
                || text.contains("to my clipboard")
                || text.contains("to the clipboard")
        }
        _ => !text.is_empty(),
    };
    if !allowed {
        return Err(NO_AUTHORITY);
    }
    // Switching tool families cannot authorize an additional side effect.
    let once = if policy.is_request_scoped() && family != "read_clipboard" {
        "effect"
    } else {
        family
    };
    if !policy.claim_action(once) {
        return Err(DUPLICATE);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tool(name: &str, args: Value) -> ToolCall {
        ToolCall {
            name: name.to_owned(),
            args,
        }
    }
    #[test]
    fn only_the_requested_timer_can_run_once_per_turn() {
        let ask = LlmTurnPolicy::new(
            "Could you keep track of the next seven minutes for tea?",
            vec![],
        );
        let timer = tool("timer_set", json!({"duration_secs":420}));
        assert_eq!(claim(&timer, None), Err(NO_AUTHORITY));
        for call in [
            tool("timer_set", json!({"minutes":8})),
            tool("timer_set", json!({"minutes":7,"label":"inferred"})),
            tool("timer_cancel", json!({"target":"all"})),
        ] {
            assert_eq!(claim(&call, Some(&ask)), Err(NO_AUTHORITY));
        }
        assert!(claim(&timer, Some(&ask)).is_ok());
        assert_eq!(
            claim(&tool("timer_set", json!({"minutes":7})), Some(&ask)),
            Err(DUPLICATE)
        );
        assert!(claim(
            &timer,
            Some(&LlmTurnPolicy::new("set a timer for seven minutes", vec![]))
        )
        .is_ok());
    }
    #[test]
    fn questions_cannot_grant_unrelated_permissions_or_reverse_a_change() {
        let question = LlmTurnPolicy::new("Why do bubbles look round?", vec![]);
        for call in [
            tool("timer_set", json!({"minutes":2})),
            tool("read_clipboard", json!({})),
            tool("write_clipboard", json!({"text":"a"})),
            tool("volume_adjust", json!({"delta":"raise"})),
        ] {
            assert_eq!(claim(&call, Some(&question)), Err(NO_AUTHORITY));
        }
        let ask = LlmTurnPolicy::new("Turn the volume down", vec![]);
        for amount in ["raise", "-90", "0%"] {
            assert_eq!(
                claim(&tool("volume_adjust", json!({"delta":amount})), Some(&ask)),
                Err(NO_AUTHORITY)
            );
        }
        assert!(claim(&tool("volume_adjust", json!({"delta":"lower"})), Some(&ask)).is_ok());
    }
}
