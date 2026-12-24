//! Narrow references to work in the drawer. None of these phrases authorizes
//! a disclosure, a file launch, or a change to the source. Resolve them only
//! against a live selection or draft, never an older conversation.
use orca::router_t0::strip_wake_prefix;

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Reference {
    Number(u8),
    Other,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Intent {
    Resume,
    Source,
    Choose(Reference),
    Decline,
    Clarify,
    Shorten,
    Format { explicit_draft: bool },
}

fn ordinal(word: &str) -> Option<u8> {
    Some(match word {
        "first" | "1st" => 1,
        "second" | "2nd" => 2,
        "third" | "3rd" => 3,
        "fourth" | "4th" => 4,
        "fifth" | "5th" => 5,
        _ => return None,
    })
}

fn cardinal(word: &str) -> Option<u8> {
    Some(match word {
        "one" | "1" => 1,
        "two" | "2" => 2,
        "three" | "3" => 3,
        "four" | "4" => 4,
        "five" | "5" => 5,
        _ => return None,
    })
}

fn choice(words: &[&str]) -> Option<Reference> {
    let words = words.strip_suffix(&["instead"]).unwrap_or(words);
    let words = words.strip_prefix(&["the"]).unwrap_or(words);
    match words {
        ["other", "one" | "file" | "note" | "document" | "result"] => Some(Reference::Other),
        ["number" | "result" | "file" | "note" | "document", n]
        | ["result" | "file" | "note" | "document", "number", n] => {
            cardinal(n).map(Reference::Number)
        }
        [n] | [n, "one" | "file" | "note" | "document" | "result"] => {
            ordinal(n).map(Reference::Number)
        }
        _ => None,
    }
}

pub(super) fn intent(text: &str) -> Option<Intent> {
    // Retain all words. Never turn "the first or the second" into one
    // reference by silently dropping a conjunction or a condition.
    let lower = strip_wake_prefix(text)
        .trim()
        .trim_end_matches(['.', '!', '?', '…'])
        .to_ascii_lowercase()
        .replace('’', "'")
        .replace([',', '—'], " ");
    let tokens: Vec<_> = lower.split_whitespace().collect();
    let mut words = tokens.strip_suffix(&["please"]).unwrap_or(&tokens);
    while let ["please" | "actually" | "sorry" | "wait", rest @ ..]
    | ["can" | "could" | "would", "you" | "we", rest @ ..] = words
    {
        words = rest;
    }
    match words {
        ["where", "were", "we"]
        | ["where", "did", "we" | "i", "leave", "off"]
        | ["what", "was", "i", "working", "on"]
        | ["what", "were", "we", "working", "on"]
        | ["what", "do", "i", "still", "need", "to", "review"]
        | ["what", "do", "i", "need", "to", "review"]
        | ["what's", "left", "to", "do"]
        | ["what's", "next"]
        | ["what's", "the", "next", "step"]
        | ["what", "is", "the", "next", "step"]
        | ["pick", "up", "where", "we", "left", "off"]
        | ["pick", "that" | "this" | "it", "back", "up"]
        | ["get", "back", "to", "the" | "my", "draft"]
        | ["resume", "the" | "my", "draft"] => return Some(Intent::Resume),
        ["which" | "what", "note" | "file", "did", "you", "use" | "choose" | "select"]
        | ["which" | "what", "note" | "file", "did", "that" | "it" | "this", "come", "from"]
        | ["which" | "what", "note" | "file", "are", "you" | "we", "using"]
        | ["which" | "what", "note" | "file", "is", "this" | "that" | "it", "from"]
        | ["where", "did", "the" | "my", "draft", "come", "from"] => return Some(Intent::Source),
        ["use" | "apply", "my", "usual" | "saved" | "preferred", "format" | "style", "on" | "for" | "to", "this" | "the" | "my", "draft"]
        | ["put" | "write" | "format", "the" | "my" | "this", "draft", "in" | "into", "my", "usual" | "saved" | "preferred", "format" | "style"] => {
            return Some(Intent::Format {
                explicit_draft: true,
            })
        }
        ["use" | "apply", "my", "usual" | "saved" | "preferred", "format" | "style"]
        | ["put" | "write" | "format", "that" | "this" | "it", "in" | "into", "my", "usual" | "saved" | "preferred", "format" | "style"] => {
            return Some(Intent::Format {
                explicit_draft: false,
            })
        }
        ["shorten", "it" | "that" | "this"] | ["make", "it" | "that" | "this", "shorter"] => {
            return Some(Intent::Shorten)
        }
        ["neither"]
        | ["not", "that" | "this", "one"]
        | ["wrong", "one" | "file" | "note" | "document"]
        | ["that's", "the", "wrong", "one" | "file" | "note" | "document"]
        | ["don't", "use", "it" | "that" | "this"]
        | ["don't", "use", "that" | "this", "one"]
        | ["discard" | "cancel", "the" | "this", "preview" | "excerpt" | "selection"]
        | ["no"]
        | ["neither", "of", "them"] => return Some(Intent::Decline),
        _ => {}
    }
    let words = words.strip_prefix(&["no"]).unwrap_or(words);
    let (target, direct) = match words {
        ["make", "it" | "that", rest @ ..]
        | ["i", "meant" | "mean", rest @ ..]
        | ["switch" | "change", "to", rest @ ..]
        | ["go", "with", rest @ ..]
        | ["use" | "select" | "choose" | "pick" | "try", rest @ ..] => (rest, true),
        _ => (words, false),
    };
    if let Some(item) = choice(target) {
        return Some(Intent::Choose(item));
    }
    // Narrow refusal for unresolved corrections. A question about a different
    // subject must leave a valid review available.
    if (direct
        || matches!(
            target.first(),
            Some(&("the" | "not" | "don't" | "do" | "instead"))
        ))
        && target.iter().any(|w| {
            ordinal(w).is_some()
                || matches!(
                    *w,
                    "different" | "other" | "file" | "note" | "result" | "number" | "document"
                )
        })
    {
        return Some(Intent::Clarify);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_requires_the_whole_short_correction() {
        for (request, n) in [
            ("Actually, make it the first one.", 1),
            ("Sorry, I meant number two", 2),
            ("No, the third file instead!", 3),
            ("Use result number four, please.", 4),
            ("Can we go with the fifth?", 5),
        ] {
            assert_eq!(
                intent(request),
                Some(Intent::Choose(Reference::Number(n))),
                "{request}"
            );
        }
        assert_eq!(
            intent("I meant the other one."),
            Some(Intent::Choose(Reference::Other))
        );
        for request in [
            "Make it the first or the second.",
            "Use number two if it's ready.",
            "Not the first one.",
            "Use the third and send it.",
            "Use note six.",
        ] {
            assert_eq!(intent(request), Some(Intent::Clarify), "{request}");
        }
        for request in [
            "Where were we yesterday?",
            "How many seconds?",
            "How do I pick the first one?",
            "Make it one minute",
            "Play the second song.",
            "What time is it?",
        ] {
            assert_eq!(intent(request), None, "{request}");
        }
    }
}
