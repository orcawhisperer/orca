//! Explicit personal questions have a local answer, including "I don't
//! know". Never ask a remote model to guess a fact it cannot see.
use crate::types::{action, RouterDecision};
use crate::utterance::{normalize_command, strip_wake_prefix, withholds_action};
use serde_json::json;

mod chat_note;
mod history;
pub use chat_note::{chat_note_request, ChatNoteRequest};
pub use history::{history_request, HistoryRequest};

pub(crate) fn list_request(command: &str) -> bool {
    matches!(
        command,
        "what did i ask you to remember"
            | "what have i asked you to remember"
            | "show my memories"
            | "list my memories"
            | "show memories"
            | "list memories"
            | "my memories"
            | "what do you remember"
            | "what do you remember about me"
            | "what do you know about me"
            | "what have i told you about myself"
            | "tell me what you remember about me"
            | "tell me what you know about me"
            | "what have you learned about me"
            | "show me my memories"
            | "list my saved memories"
            | "show my saved memories"
            | "show me my saved memories"
            | "read my saved memories"
            | "read my memories"
            | "what have you saved about me"
            | "what have you remembered about me"
            | "what's in my memory"
            | "what is in my memory"
            | "what's in my saved memories"
            | "what do you have saved about me"
            | "what's saved in my memory"
    )
}

// "Which tea do I prefer?" is a question about a saved preference.
// Keep this on-device even when the user adds an uncertainty instruction.
fn preference_question(command: &str) -> Option<String> {
    let question = command.split(['?', '？']).next()?.trim_end();
    let rest = question
        .strip_prefix("which ")
        .or_else(|| question.strip_prefix("what "))?;
    let subject = rest
        .strip_suffix(" do i prefer")
        .or_else(|| rest.strip_suffix(" do i like"))?;
    if subject.is_empty() || subject.contains(['.', '?', ';', '!']) {
        return None;
    }
    Some(format!("my favorite {subject}"))
}

fn topic(command: &str) -> Option<&str> {
    // Map a small set of complete questions to subjects. Never give a
    // generic model an invitation to guess an identity or a preference.
    let subject = match command {
        "who am i"
        | "do you remember who i am"
        | "do you know my name"
        | "what do you call me"
        | "tell me my name" => "my name",
        "where do i work"
        | "who do i work for"
        | "who is my employer"
        | "what company do i work for"
        | "where did i say i work" => "where i work",
        "where do i live" | "what city do i live in" | "where did i say i live" => "where i live",
        "what do i do for work" | "what is my occupation" | "what's my job" | "what is my job" => {
            "my job"
        }
        "when is my birthday" | "when's my birthday" => "my birthday",
        "what are my preferences"
        | "what do i prefer"
        | "what do i like"
        | "what are my likes and dislikes" => "my preferences",
        _ => "",
    };
    if !subject.is_empty() {
        return Some(subject);
    }
    // Longer forms first. A question is a lookup, including one starting
    // with "remember what". It never authorizes a change.
    for prefix in [
        "what do you remember about ",
        "what have you saved about ",
        "what do you have saved about ",
        "what did you save about ",
        "what did i ask you to remember about ",
        "what have i asked you to remember about ",
        "what did i tell you last time about ",
        "what did i tell you about ",
        "what have i told you about ",
        "what can you remember about my ",
        "do you remember what i told you about ",
        "remember what i told you about ",
        "do you remember anything about ",
        "do you remember about ",
        "did i tell you about ",
        "did i ever tell you about ",
        "what do you know about my ",
        "recall my notes about ",
        "check my memories for ",
        "check my saved memories for ",
        "find my memories about ",
        "what have i said about ",
        "what did i say about ",
        "do you have a memory about ",
        "show my saved facts about ",
        "retrieve my memory about ",
        "search my memories for ",
        "search my saved memories for ",
        "look in my memories for ",
        "find my saved memory about ",
        "do you still remember ",
        "do you remember ",
        "recall my ",
    ] {
        if let Some(tail) = command.strip_prefix(prefix) {
            // Preserve "my" as part of the subject (my name vs a pet's name).
            let tail = if prefix.ends_with("my ") {
                &command[prefix.len() - 3..]
            } else {
                tail
            };
            let tail = tail.strip_suffix(" last time").unwrap_or(tail);
            let tail = tail.strip_prefix("what ").unwrap_or(tail);
            return Some(tail.strip_suffix(" is").unwrap_or(tail));
        }
    }
    // Deliberately narrow. "What's my CPU usage?" and similar requests
    // about system state have other handlers.
    let question = ["what's ", "what is ", "what was "]
        .into_iter()
        .find_map(|p| command.strip_prefix(p))?;
    let item = question.strip_prefix("my ")?;
    (matches!(
        item,
        "name"
            | "first name"
            | "last name"
            | "full name"
            | "nickname"
            | "code name"
            | "codename"
            | "birthday"
            | "pronouns"
            | "hometown"
    ) || item.ends_with("'s name")
        || item.starts_with("favorite ")
        || item.starts_with("favourite ")
        || item.starts_with("preferred "))
    .then_some(question)
}

fn guidance(reply: &str) -> RouterDecision {
    RouterDecision::DirectReply {
        rule_id: "memory_clarify".into(),
        reply: reply.into(),
    }
}

fn words(command: &str) -> Vec<&str> {
    command
        .split(|ch: char| !ch.is_alphanumeric() && ch != '\'')
        .map(|word| word.trim_matches('\''))
        .filter(|s| !s.is_empty())
        .collect()
}

/// A request scoped to this conversation cannot be answered with a
/// separately saved fact. This also takes priority over a pin.
pub fn excludes_saved_context(text: &str) -> bool {
    let normalized = normalize_command(text);
    let tokens = words(&normalized);
    tokens.windows(2).any(|pair| {
        matches!(
            pair,
            [
                "this" | "current" | "our",
                "chat" | "conversation" | "session" | "exchange"
            ] | [
                "without" | "ignore" | "skip" | "exclude",
                "memories" | "memory" | "pins"
            ] | ["chat" | "conversation" | "session", "alone" | "only"]
        )
    }) || tokens.iter().enumerate().any(|(i, word)| {
        if !matches!(
            *word,
            "without" | "ignore" | "skip" | "exclude" | "don't" | "not" | "never"
        ) {
            return false;
        }
        tokens[i + 1..].iter().take(6).any(|w| {
            matches!(
                *w,
                "saved" | "pinned" | "memory" | "memories" | "pins" | "profile" | "personalization"
            )
        })
    })
}

// A permanent save does not honor a time limit. Treat ambiguous timing
// as a request for clarification, never as permission for indefinite storage.
fn limited_retention(tokens: &[&str]) -> bool {
    for start in 0..tokens.len() {
        let rest = &tokens[start..];
        if matches!(
            rest,
            ["between", "us", ..]
                | ["between", "you", "and", "me", ..]
                | [
                    "for" | "during" | "until" | "after" | "in",
                    "this" | "our" | "the",
                    "chat" | "conversation" | "session" | "call",
                    ..
                ]
                | [
                    "for",
                    "the",
                    "rest",
                    "of",
                    "this" | "our" | "the",
                    "chat" | "conversation" | "session" | "call",
                    ..
                ]
                | [
                    "for" | "until",
                    "today" | "tonight" | "tomorrow" | "later",
                    ..
                ]
                | ["until" | "till" | "while", ..]
                | ["for", "the", "moment" | "time", ..]
                | ["off", "the", "record", ..]
                | [
                    "without",
                    "saving" | "storing" | "keeping" | "recording",
                    ..
                ]
                | ["not", "permanent" | "permanently", ..]
                | ["not", "long", "term", ..]
                | ["clear" | "drop", "this" | "it" | "that", ..]
                | ["only", "as", "long", ..]
                | ["not", "after", ..]
                | ["today" | "tonight" | "tomorrow" | "session", "only", ..]
                | ["only", "in" | "during" | "until", ..]
                | ["temporarily", ..]
                | [
                    "delete" | "forget" | "erase" | "discard",
                    "it" | "this" | "that",
                    ..
                ]
        ) {
            return true;
        }
        if let ["for", duration @ ..] = rest {
            // A short phrase can include "the next", "another" or "a few".
            // A following "please" or "at most" does not remove the limit.
            if duration.iter().take(5).any(|token| {
                matches!(
                    *token,
                    "second"
                        | "seconds"
                        | "minute"
                        | "minutes"
                        | "hour"
                        | "hours"
                        | "day"
                        | "days"
                        | "week"
                        | "weeks"
                        | "month"
                        | "months"
                        | "year"
                        | "years"
                )
            }) || duration.ends_with(&["only"])
            {
                return true;
            }
        }
    }
    false
}

// A fact can precede the time limit or request. Catch those cases even
// when we cannot satisfy the requested duration. Leave ordinary questions
// about a chat and general questions about memory to the normal router.
fn temporary_intent(tokens: &[&str]) -> bool {
    matches!(
        tokens,
        ["for", "now", "call", "me", ..] | ["hold", "this", "for", ..]
    ) || (matches!(
        tokens,
        ["my", ..]
            | ["this", "is", "only" | "just", "for", ..]
            | ["i", "prefer" | "like" | "am", ..]
            | ["call", "me", ..]
            | ["hold" | "keep" | "take" | "note" | "save" | "store", ..]
    ) && limited_retention(tokens))
        || (!matches!(tokens, ["how" | "why", ..])
            && tokens.windows(2).any(|pair| {
                matches!(
                    pair,
                    ["chat" | "session", "note" | "notes"] | ["temporary", "memory" | "memories"]
                )
            }))
}

/// A local decision to ask for clarification. Never permission to read,
/// write or erase. A conversational phrasing that the strict grammar
/// cannot act on must not accidentally forward the fact to a provider.
fn memory_intent(command: &str) -> bool {
    let words = words(command);
    let tokens = words.as_slice();
    if temporary_intent(tokens)
        || history::reference(tokens)
        || tokens
            .windows(3)
            .any(|pair| matches!(pair, ["keep", "it" | "this" | "that", "private"]))
    {
        return true;
    }
    if matches!(tokens, ["forget", "that"]) {
        return false; // Dedicated topic reset.
    }
    // Include indirect requests and facts that come before the request.
    // This detector can only withhold, never authorize a read or a write.
    if matches!(
        tokens,
        ["between", "us", ..] | ["just", "between", "us", ..]
    ) || (matches!(
        tokens,
        ["for" | "during", ..] | ["only" | "just", "for", ..]
    ) && limited_retention(tokens))
        || (tokens.contains(&"keep") && tokens.windows(2).any(|pair| pair == ["in", "mind"]))
        || tokens.windows(2).any(|pair| {
            matches!(
                pair,
                [
                    "please" | "should" | "you",
                    "remember" | "memorize" | "memorise"
                ] | ["remember", "it" | "me"]
                    | ["save" | "store", "this" | "that"]
            )
        })
    {
        return true;
    }
    if matches!(
        tokens,
        [
            "remember" | "forget" | "memorize" | "memorise" | "recall",
            ..
        ] | ["did" | "have", "i", "ever", "tell" | "told", "you", ..]
            | ["did" | "have", "i", "tell" | "told", "you", ..]
            | [
                "did" | "have",
                "you",
                "save" | "saved" | "remember" | "remembered",
                ..
            ]
            | [
                "did" | "have",
                "we",
                "discuss" | "discussed" | "talk" | "talked" | "ever",
                ..
            ]
            | ["keep" | "bear", "in", "mind", ..]
            | ["keep", "this" | "that", "in" | "for", ..]
            | ["for", "future", "reference", ..]
            | ["hold", "on", "to", "this" | "that", ..]
            | ["make" | "take", "a", "note", "that" | "of", ..]
            | ["write", "that" | "this", "down", ..]
            | ["save" | "store" | "record", "that" | "this", ..]
            | ["do", "you", "have", "a", "memory", ..]
            | [
                "what",
                "did" | "have",
                "i",
                "say" | "said" | "share" | "shared" | "tell" | "told",
                ..
            ]
            | ["what", "do", "i", "like" | "prefer" | "dislike", ..]
            | ["do", "i", "prefer" | "like", ..]
            | ["what" | "who", "was", "my", "old", ..]
            | ["how", "much", "do", "you", "remember", ..]
            | ["make", "sure", "you", "remember" | "forget", ..]
            | [
                "don't" | "dont" | "never",
                "save" | "store" | "record" | "keep",
                ..
            ]
    ) {
        return true;
    }
    if matches!(
        tokens,
        ["delete" | "remove" | "erase" | "keep" | "update", ..]
    ) && tokens.contains(&"remember")
    {
        return true;
    }
    if matches!(tokens, ["save" | "store" | "keep", ..]) && tokens.ends_with(&["for", "later"]) {
        return true;
    }
    // Explicit references to personal storage outrank the framing of
    // the question. "How do I save X to memory?" also stays local.
    if tokens.windows(2).any(|pair| {
        matches!(
            pair,
            [
                "saved",
                "fact" | "facts" | "memory" | "memories" | "preferences"
            ] | ["my" | "your", "preferences" | "preference"]
                | ["to" | "from", "memory"]
                | ["my", "memories"]
                | ["remember", "my"]
        )
    }) || tokens.windows(3).any(|triple| {
        matches!(
            triple,
            ["what", "i", "told"]
                | ["know", "about", "me"]
                | ["you", "to", "remember" | "forget" | "save" | "store"]
                | ["not", "to", "remember" | "save" | "store"]
                | ["in" | "from" | "to", "my" | "your", "memory" | "memories"]
        )
    }) {
        return true;
    }
    if matches!(
        tokens,
        ["how" | "why" | "who" | "explain" | "teach", ..] | ["tell" | "show", "me", "how", ..]
    ) {
        return false;
    }
    if tokens.windows(2).any(|p| {
        matches!(
            p,
            ["remember", "that" | "this" | "to"]
                | [
                    "not" | "never" | "don't" | "dont",
                    "remember"
                        | "forget"
                        | "save"
                        | "store"
                        | "record"
                        | "storing"
                        | "saving"
                        | "remembering"
                ]
        )
    }) {
        return true;
    }
    if tokens.windows(2).any(|p| {
        matches!(
            p,
            [
                "memory",
                "usage"
                    | "consumption"
                    | "pressure"
                    | "leak"
                    | "allocation"
                    | "address"
                    | "game"
                    | "foam"
            ]
        )
    }) {
        return false;
    }
    let reference = tokens.windows(2).any(|p| {
        matches!(
            p,
            [
                "my" | "your" | "the" | "a" | "this" | "as" | "in",
                "memory" | "fact" | "preference"
            ]
        )
    });
    reference
        && tokens.iter().any(|w| {
            matches!(
                *w,
                "save"
                    | "store"
                    | "add"
                    | "put"
                    | "make"
                    | "create"
                    | "keep"
                    | "record"
                    | "commit"
                    | "log"
                    | "update"
                    | "change"
                    | "edit"
                    | "delete"
                    | "remove"
                    | "erase"
                    | "clear"
                    | "check"
                    | "search"
                    | "find"
                    | "look"
                    | "read"
                    | "recall"
                    | "retrieve"
                    | "know"
            )
        })
}

// Only a clear request to retain a fact can authorize storage. Decline
// conflicting instructions even when they refer to a named fact and not
// to "it". A negative preference ("I don't like tea") is still a fact.
fn restricted_fact(words: &[&str]) -> bool {
    for i in 0..words.len() {
        match &words[i..] {
            ["off", "the", "record", ..]
            | ["not", "really" | "permanently" | "forever", ..]
            | ["just" | "only", "for", ..]
            | ["this", "chat" | "conversation" | "session", "only"]
            | ["for", "now"]
            | ["actually" | "please", "scratch" | "delete" | "erase" | "forget", ..]
            | ["don't" | "dont" | "never" | "not", "memorize" | "memorise" | "save" | "store" | "keep" | "write" | "log" | "record"
            | "tell" | "share" | "say" | "remember" | "retain" | "add" | "put", ..] => return true,
            _ => {}
        }
    }
    false
}

/// A saved fact is a deliberate user edit. Preserve the user's casing and
/// spelling. Never use a search hit to choose a fact to edit or remove.
pub fn personal_memory_request(transcript: &str) -> Option<RouterDecision> {
    let mut text = strip_wake_prefix(transcript).trim();
    let normalized = normalize_command(text);
    if crate::utterance::credential_assignment(text) {
        return Some(guidance(
            "That sounds like a credential. I haven’t saved it as a memory. Use a password manager for secrets.",
        ));
    }
    if withholds_action(text) {
        // The turn owner separately discards complete withdrawals. Mask
        // other refusals and quoted examples even with text history on.
        return (!crate::endpointing::ends_in_withdrawal(text) && memory_intent(&normalized)).then(
            || RouterDecision::DirectReply {
                rule_id: "no_action".into(),
                reply: "I haven't changed any saved memories.".into(),
            },
        );
    }
    while let Some(prefix) = ["please ", "can you ", "could you ", "would you "]
        .into_iter()
        .find(|p| {
            text.get(..p.len())
                .is_some_and(|head| head.eq_ignore_ascii_case(p))
        })
    {
        text = text[prefix.len()..].trim_start();
    }
    let command = normalize_command(text);
    // Live and other callers of this router do not own the daemon’s
    // temporary note. Never translate one of its commands to a saved fact.
    if chat_note_request(text).is_some() {
        return Some(guidance(
            "For a temporary chat note, type the request in Now.",
        ));
    }
    // A reference to an earlier conversation cannot by itself grant
    // access to it, to saved facts or to files. The daemon separately
    // recognizes the narrow, explicit history search below.
    if history::reference(&words(&command)) {
        return Some(guidance(history::HELP));
    }
    if list_request(&command) {
        return Some(action("memory_list", "memory_list", json!({})));
    }
    if matches!(
        command.as_str(),
        "what do i work" | "where do i works" | "do you remember where i works"
    ) {
        return Some(guidance("Do you mean your job title or where you work?"));
    }
    let preference = preference_question(&command);
    if let Some(query) = preference.as_deref().or_else(|| topic(&command)) {
        if excludes_saved_context(&command) {
            return Some(guidance(
                "I can’t verify that from this chat alone. I haven’t read your saved memories.",
            ));
        }
        let query = query.trim();
        if query.is_empty() || query.chars().count() > 200 {
            return Some(guidance(
                "Give me a short topic to look for in saved memories.",
            ));
        }
        return Some(action(
            "memory_recall",
            "memory_recall",
            json!({"query":query,"include_turns":false,"limit":3}),
        ));
    }

    let lower = text.to_ascii_lowercase();
    for (name, prefix) in [
        ("memory_save", "remember that "),
        ("memory_save", "remember this: "),
        ("memory_save", "remember: "),
        ("memory_save", "save a memory: "),
        ("memory_save", "save this in memory: "),
        ("memory_save", "save this memory: "),
        ("memory_save", "save to memory: "),
        ("memory_forget", "forget the saved memory about "),
        ("memory_forget", "forget my saved memory about "),
        ("memory_forget", "forget the memory about "),
        ("memory_forget", "forget that i "),
        ("memory_forget", "forget that my "),
    ] {
        if !lower.starts_with(prefix) {
            continue;
        }
        // Keep the whole first-person statement for exact-match deletion.
        let start = if prefix.starts_with("forget that ") {
            "forget that ".len()
        } else {
            prefix.len()
        };
        let value = text[start..].trim();
        if value.is_empty() || value.starts_with(['"', '“', '‘', '\'']) {
            break;
        }
        // “Remember that movie we watched?” asks about a shared experience.
        // ASR sometimes drops the question mark or a sentence boundary.
        let detail = normalize_command(value);
        let parts = words(&detail);
        if value.contains(['?', '？'])
            || (prefix == "remember that "
                && matches!(
                    parts.as_slice(),
                    [
                        "movie"
                            | "show"
                            | "cafe"
                            | "trip"
                            | "restaurant"
                            | "song"
                            | "time"
                            | "thing"
                            | "place"
                            | "story"
                            | "meeting"
                            | "one",
                        ..
                    ] | [_, "we" | "you" | "i", ..]
                ))
        {
            return Some(guidance(
                "I haven’t changed any memories. Ask “What do you remember about” followed by a topic to search.",
            ));
        }
        if limited_retention(&parts) || temporary_intent(&parts) {
            return Some(guidance(
                "I haven’t saved that. For a short local note, try “For this chat, remember that” followed by one fact.",
            ));
        }
        // A known, complete format such as “short, direct updates” has
        // an internal comma. No trailing words or second clause are allowed.
        if crate::utterance::ambiguous_write_detail(&detail)
            && !(name == "memory_save" && crate::memory::UpdateFormat::preference(value).is_some())
        {
            return Some(guidance(
                "I haven’t changed your memories. Give me one fact without conditions, or edit it in Memories.",
            ));
        }
        if restricted_fact(&parts) {
            return Some(guidance(
                "I haven’t changed your saved memories. You can review them under Memories in Now.",
            ));
        }
        if name == "memory_save" {
            return Some(action(
                name,
                name,
                json!({"content": value, "pinned": false}),
            ));
        }
        let query = value.trim_end_matches(['.', '?', '!', ' ', '…']);
        return Some(action(name, name, json!({"query":query})));
    }
    if !memory_intent(&command) {
        return None;
    }
    if temporary_intent(&words(&command)) {
        return Some(guidance(
            "I haven’t saved anything. Try “For this chat, remember that” followed by one fact.",
        ));
    }
    if command.starts_with("forget ")
        || command.starts_with("delete ")
        || command.starts_with("erase ")
        || command.starts_with("remove ")
    {
        return Some(guidance(
            "I haven’t removed anything. Open Now, then Memories, and choose the fact to forget.",
        ));
    }
    if command.starts_with("remember to ") {
        return Some(guidance(
            "I haven’t scheduled anything. Try “Remind me” with a time.",
        ));
    }
    Some(guidance(
        "I haven’t changed any memories. Say “Remember that” followed by a fact, or open Memories in Now.",
    ))
}
