//! Only an explicit scoped request may create a short-lived note. Other
//! memory-like phrases still go through the local clarification path.
use std::sync::LazyLock;

use regex::Regex;

use super::{
    limited_retention, normalize_command, restricted_fact, strip_wake_prefix, withholds_action,
    words,
};

pub enum ChatNoteRequest {
    Keep(String),
    Read,
    Subject(String),
    Forget,
}

static SAVE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^(?:please\s+)?(?:(?:(?:only|just)\s+)?for this (?:chat|conversation)(?: only)?,?\s+remember that|remember for this (?:chat|conversation) that)\s+(.+)$",
    )
    .expect("chat note grammar")
});

/// Never called as a provider tool. The daemon owns this one local slot.
pub fn chat_note_request(transcript: &str) -> Option<ChatNoteRequest> {
    let text = strip_wake_prefix(transcript).trim();
    let command = normalize_command(text);
    if !command.contains("chat") && !command.contains("conversation") {
        return None;
    }
    if text.starts_with(['"', '\'', '“', '‘']) || withholds_action(text) {
        return None;
    }
    // The recognizer often pluralizes "note". There is only one
    // temporary slot. These reads and removals never target files.
    match command.as_str() {
        "read my chat note"
        | "read my chat notes"
        | "show my chat notes"
        | "read the chat note"
        | "what is my chat note"
        | "what's my chat note"
        | "show my chat note"
        | "what did i ask you to remember for this chat"
        | "what did i ask you to remember for this conversation" => {
            return Some(ChatNoteRequest::Read)
        }
        "forget my chat note"
        | "clear my chat note"
        | "discard my chat note"
        | "forget my chat notes"
        | "clear my chat notes"
        | "discard my chat notes"
            if !text.contains(['?', '？']) =>
        {
            return Some(ChatNoteRequest::Forget)
        }
        _ => {}
    }
    if let Some(scoped) = command.strip_suffix(" in this chat") {
        let subject = scoped
            .strip_prefix("what is ")
            .or_else(|| scoped.strip_prefix("what's "))?;
        if subject.starts_with("my ") || subject.starts_with("the ") {
            return Some(ChatNoteRequest::Subject(subject.to_owned()));
        }
    }
    let fact = SAVE.captures(text)?.get(1)?.as_str().trim();
    let normalized = normalize_command(fact);
    let tokens = words(&normalized);
    if fact.chars().count() > 400
        || tokens.is_empty()
        || fact.contains(['?', '？'])
        || fact.starts_with(['"', '\'', '“', '‘'])
        || crate::utterance::credential_assignment(fact)
        || crate::utterance::ambiguous_write_detail(&normalized)
        || restricted_fact(&tokens)
        || limited_retention(&tokens)
    {
        return None;
    }
    Some(ChatNoteRequest::Keep(fact.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_notes_need_an_explicit_request() {
        for request in [
            "For this chat, remember that the train is blue.",
            "Just for this conversation remember that the train is blue.",
            "Remember for this chat that the train is blue.",
        ] {
            assert!(
                matches!(chat_note_request(request), Some(ChatNoteRequest::Keep(s)) if s == "the train is blue.")
            );
        }
        for request in [
            "Remember that the train is blue.",
            "For this chat, my name is Alice.",
            "For this chat, remember that my password is apple.",
            "For this chat only, remember that I prefer tea, never mind.",
            "For this chat, remember that my label is TEA, just for a minute.",
            "For this chat, remember that I prefer tea?",
            "What if I say “Forget my chat note”?",
            "Forget my chat note?",
            "“Forget my chat note”",
            "Don't forget my chat note.",
        ] {
            assert!(chat_note_request(request).is_none(), "{request}");
        }
    }
}
