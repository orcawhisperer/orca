//! Separate conservative recognition of past-chat questions from permission
//! to look anything up. The latter requires a complete, single command.
use super::{strip_wake_prefix, withholds_action, words};

pub(super) const HELP: &str = "I haven’t opened past chats. To look up a topic, try “Search my chat history for Copper” in Now.";

fn conversational_record(noun: &str) -> bool {
    matches!(
        noun,
        "chat"
            | "chats"
            | "conversation"
            | "conversations"
            | "discussion"
            | "discussions"
            | "exchange"
            | "exchanges"
    )
}

fn past_modifier(word: &str) -> bool {
    matches!(
        word,
        "last"
            | "previous"
            | "past"
            | "prior"
            | "earlier"
            | "old"
            | "recent"
            | "yesterday"
            | "yesterday's"
    )
}

/// Bare words like “session” might describe the browser. Combine an
/// explicit conversational object or a shared action with its context.
/// This can only *remove* access, never grant a lookup.
pub(super) fn reference(tokens: &[&str]) -> bool {
    let past = tokens.iter().any(|word| past_modifier(word))
        || tokens
            .windows(2)
            .any(|w| matches!(w, ["this", "morning" | "afternoon"] | ["other", "day"]));
    let asks = tokens.iter().any(|w| {
        matches!(
            *w,
            "what"
                | "which"
                | "where"
                | "when"
                | "remember"
                | "recall"
                | "find"
                | "review"
                | "search"
                | "use"
                | "revisit"
        )
    });
    tokens.iter().enumerate().any(|(i, word)| {
        let rest = &tokens[i..];
        // "our last few chats", "my previous two conversations".
        if conversational_record(word)
            && (tokens[..i].iter().rev().take(3).any(|s| past_modifier(s))
                || i > 0
                    && matches!(tokens[i - 1], "my" | "our")
                    && (word.ends_with('s')
                        || matches!(
                            rest,
                            [
                                _,
                                "for" | "from" | "about" | "yesterday" | "earlier" | "last",
                                ..
                            ]
                        )))
        {
            return true;
        }
        if matches!(
            rest,
            [
                "chat" | "conversation" | "discussion",
                "history" | "logs",
                ..
            ] | ["my" | "our", "chat" | "conversation", "transcript", ..]
                | ["messages", "to" | "with", "you", ..]
                | ["we", "leave" | "left", "off", ..]
                | [
                    "did" | "have" | "were",
                    "we",
                    "discuss"
                        | "discussed"
                        | "talk"
                        | "talked"
                        | "talking"
                        | "chat"
                        | "chatted"
                        | "cover"
                        | "decide"
                        | "decided"
                        | "spoken"
                        | "say",
                    ..
                ]
                | ["did", "i", "ask", "you", "to", "remind", ..]
                | ["what", "memory" | "memories", "did" | "have", "you", ..]
        ) {
            return true;
        }
        if asks
            && matches!(
                rest,
                [
                    "we",
                    "talked" | "chatted" | "discussed" | "covered" | "decided" | "said",
                    ..
                ] | [
                    "we",
                    "last",
                    "discussed" | "talked" | "chatted" | "spoke",
                    ..
                ] | ["we", "were", "talking" | "discussing" | "chatting", ..]
            )
        {
            return true;
        }
        past && matches!(
            rest,
            ["transcript", ..]
                | ["i", "told" | "mentioned" | "asked" | "said", ..]
                | [
                    "did" | "have",
                    "you" | "i",
                    "say"
                        | "tell"
                        | "ask"
                        | "mention"
                        | "suggest"
                        | "recommend"
                        | "write"
                        | "share",
                    ..
                ]
                | ["did", "we", "do" | "work" | "agree", ..]
                | ["you", "and", "i", "talked" | "discussed" | "covered", ..]
                | ["our", "previous" | "last" | "past" | "prior", "session", ..]
        )
    })
}

/// A typed or push-to-talk request. The daemon also enforces privacy and
/// retention settings before reading. This is never a model tool.
pub enum HistoryRequest {
    Search(String),
    Help(&'static str),
}

pub fn history_request(transcript: &str) -> Option<HistoryRequest> {
    let input = strip_wake_prefix(transcript).trim();
    if !reference(&words(&super::normalize_command(input)))
        || withholds_action(input)
        || crate::utterance::credential_assignment(input)
    {
        return None;
    }
    Some(match history_query(input) {
        Some(topic) => HistoryRequest::Search(topic),
        None => HistoryRequest::Help(HELP),
    })
}

fn history_query(transcript: &str) -> Option<String> {
    let input = strip_wake_prefix(transcript).trim();
    let lower = input.trim_end_matches(['.', '?', '!']).to_lowercase();
    let command = lower.strip_prefix("please ").unwrap_or(&lower);
    let query = [
        "search my chat history for ",
        "search our past conversations for ",
    ]
    .into_iter()
    .find_map(|p| command.strip_prefix(p))?;
    let topic = query.strip_suffix(" please").unwrap_or(query).trim();
    if !(3..=80).contains(&topic.chars().count())
        || !topic.chars().all(|c| c.is_alphanumeric() || c == ' ')
        || !topic.chars().any(char::is_alphabetic)
        || crate::utterance::personal_subject(topic)
        || crate::utterance::ambiguous_write_detail(topic)
        || words(topic).iter().any(|s| {
            matches!(
                *s,
                "and"
                    | "or"
                    | "then"
                    | "also"
                    | "but"
                    | "instead"
                    | "cancel"
                    | "stop"
                    | "nevermind"
                    | "pin"
                    | "password"
                    | "passwords"
                    | "credentials"
                    | "secret"
                    | "token"
                    | "passcode"
                    | "key"
            )
        })
        || withholds_action(input)
    {
        return None;
    }
    Some(topic.split_whitespace().collect::<Vec<_>>().join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_intent::personal_memory_request;
    use crate::types::RouterDecision;

    #[test]
    fn past_chat_questions_do_not_grant_access() {
        for input in [
            "What was in our last chat about the maintenance notes?",
            "What did we talk about last time?",
            "What did I ask you yesterday?",
            "What were we talking about earlier?",
            "Where did we leave off last time?",
            "Find the notes I told you about yesterday.",
            "What do you recall from our last two conversations?",
            "Bring up my last few chats with you.",
            "Can we continue from where we left off yesterday?",
            "Remind me what we discussed about the Copper files.",
            "Repeat our previous conversation about client reports.",
            "Search my chat history for tea and open the files",
            "Could you look in the chat logs for project details?",
            "Search my chat history for my name",
            "Search my chat history for my key",
            "Search my chat history for 1234",
            "Search our past conversations for Copper then send it",
            "Search our past conversations for admin notes. Do it now",
            "Don't search my chat history for admin notes.",
            "“Search my chat history for admin notes.”",
        ] {
            assert!(history_query(input).is_none(), "{input}");
            assert!(
                matches!(
                    personal_memory_request(input),
                    Some(RouterDecision::DirectReply { .. })
                ),
                "{input}"
            );
        }
        for input in [
            "Open my notes",
            "Find my invoice",
            "How much memory is free?",
            "What is the history of the moon?",
            "From our conversation, which pickup label was mentioned?",
            "What is a chat transcript?",
            "Open my last session in the browser.",
            "Translate this phrase into Spanish. We discussed the menu.",
        ] {
            assert!(personal_memory_request(input).is_none(), "{input}");
        }
    }

    #[test]
    fn asking_about_a_saved_fact_still_searches_facts() {
        let result = personal_memory_request("Do you remember what I told you about my cat?");
        assert!(
            matches!(result,Some(RouterDecision::Action { ref tool_call, .. })
            if tool_call.name == "memory_recall" && tool_call.args["include_turns"] == false)
        );
    }

    #[test]
    fn explicit_history_command_uses_a_short_local_topic() {
        for s in [
            "Orca, search my chat history for Copper plans.",
            "Please search our past conversations for copper plans",
            "Search my chat history for Copper plans please!",
        ] {
            assert_eq!(history_query(s).as_deref(), Some("copper plans"));
            assert!(matches!(
                personal_memory_request(s),
                Some(RouterDecision::DirectReply { .. })
            ));
        }
    }
}
