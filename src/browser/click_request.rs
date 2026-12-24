//! Bind an explicitly named click to a single visible control. Numeric IDs
//! supplied by a planner are snapshot references, not proof of user intent.
use super::protocol::SnapshotAction;

#[derive(Debug, Clone)]
pub(super) struct ClickRequest {
    label: String,
    role: Option<&'static str>,
}

fn normalize(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn instruction(mut words: &str) -> Option<&str> {
    while let Some(rest) = [
        "please ",
        "could you ",
        "would you ",
        "can you ",
        "kindly ",
        "will you ",
        "i want you to ",
        "i'd like you to ",
        "go ahead and ",
        "on this page ",
        "in this tab ",
        "in my browser ",
        "scroll down and ",
        "scroll up and ",
    ]
    .into_iter()
    .find_map(|prefix| words.strip_prefix(prefix))
    {
        words = rest.trim_start();
    }
    ["click ", "tap ", "press "]
        .into_iter()
        .find_map(|prefix| words.strip_prefix(prefix))
}

impl ClickRequest {
    pub(super) fn sequence(goal: &str) -> Option<Vec<Self>> {
        let text = normalize(crate::router_t0::strip_wake_prefix(goal))
            .replace(", then ", " then ")
            .replace(" and then ", " then ")
            .replace("please, ", "please ")
            .replace("on this page, ", "on this page ")
            .replace("in this tab, ", "in this tab ")
            .replace("click: ", "click ")
            .replace("click, ", "click ");
        let mut parts = text.split(" then ");
        let mut start = parts.next()?;
        if matches!(
            start,
            "scroll up" | "scroll down" | "scroll to the top" | "scroll to the bottom"
        ) {
            start = parts.next()?;
        }
        let first = instruction(start)?;
        let mut steps = vec![Self::parse(first)];
        for part in parts {
            // Reject incomplete chains before the first side effect.
            let Some(rest) = instruction(part) else {
                return Some(vec![Self::parse("")]);
            };
            steps.push(Self::parse(rest));
        }
        Some(steps)
    }

    fn parse(words: &str) -> Self {
        let mut text = words.trim_end_matches(['.', '!', '?']);
        text = text.strip_prefix("on ").unwrap_or(text);
        text = text.strip_prefix("the ").unwrap_or(text);
        for suffix in [
            " please",
            " on this page",
            " on the page",
            " in this tab",
            " in my browser",
        ] {
            text = text.strip_suffix(suffix).unwrap_or(text);
        }
        // A purpose clause may follow the label. Preserve "Add to cart"
        // and other labels containing a literal "to".
        if !text.starts_with(['"', '“', '\'']) {
            for purpose in [
                " to open ",
                " to view ",
                " to read ",
                " to see ",
                " to show ",
            ] {
                if let Some((name, _)) = text.split_once(purpose) {
                    text = name;
                    break;
                }
            }
        }
        let mut role = None;
        for candidate in ["button", "link"] {
            if let Some(label) = text.strip_prefix(&format!("{candidate} ")) {
                role = Some(candidate);
                text = ["labeled ", "labelled ", "called ", "that says "]
                    .into_iter()
                    .find_map(|prefix| label.strip_prefix(prefix))
                    .unwrap_or(label);
            } else if let Some(label) = text.strip_suffix(&format!(" {candidate}")) {
                role = Some(candidate);
                text = label;
            }
        }
        for (a, b) in [('"', '"'), ('“', '”'), ('\'', '\'')] {
            if let Some(name) = text.strip_prefix(a).and_then(|s| s.strip_suffix(b)) {
                text = name;
                break;
            }
        }
        Self {
            label: text.trim().to_owned(),
            role,
        }
    }

    pub(super) fn matches_unique(
        &self,
        actions: &[SnapshotAction],
        chosen: &SnapshotAction,
    ) -> bool {
        if self.label.is_empty() || chosen.node_id.is_none() {
            return false;
        }
        let mut matches = actions.iter().filter(|a| {
            if a.kind != "click"
                || self
                    .role
                    .is_some_and(|role| a.role.as_deref() != Some(role))
            {
                return false;
            }
            let label = normalize(&a.label);
            label == self.label
                || matches!(
                    (self.label.as_str(), label.as_str()),
                    ("next", "next page") | ("previous", "previous page")
                )
        });
        matches
            .next()
            .is_some_and(|a| a.node_id == chosen.node_id && a.label == chosen.label)
            && matches.next().is_none()
    }
}
