//! Short requests that leave out the thing to explain, restate or
//! calculate. Only a complete utterance can match. These continuations
//! may reuse the active conversation, never its authority to use tools.

use crate::router_t0::parse_spoken_number;

fn number(words: &[&str]) -> bool {
    (1..=3).contains(&words.len()) && parse_spoken_number(&words.join(" ")).is_some()
}

// An operation on a missing operand. "Add two and three" and "add a
// timer" have their own subjects and do not extend a calculation.
fn calculation(words: &[&str]) -> bool {
    match words {
        ["add" | "subtract", "another", n @ ..]
        | ["plus" | "minus" | "times" | "add" | "subtract", n @ ..]
        | ["take", "away", n @ ..]
        | ["multiply" | "divide" | "multiplied" | "divided", "by", n @ ..] => number(n),
        ["round", "to", n @ .., "decimal", "places" | "place"] => number(n),
        ["what", "if", "we" | "i", "had" | "have", n @ .., "more" | "less" | "fewer"] => number(n),
        ["what", "would", "i" | "we", "have", "left", "if", "i" | "we", "spent", n @ .., "more"] => {
            number(n)
        }
        _ => false,
    }
}

// A language or format without anything to translate / summarize.
// “In Spanish” needs the previous text. “How do I say hello in
// Spanish?” has an object and should not receive a previous answer.
fn format_change(words: &[&str]) -> bool {
    match words {
        ["in", "detail" | "full" | "short" | "brief" | "summary" | "markdown" | "json"] => true,
        _ if changes_language(words) => true,
        ["in", "plain" | "simple" | "simpler", "terms" | "language" | "words" | "english"]
        | ["in", "bullet", "points"]
        | ["as", "a", "percentage" | "fraction" | "table" | "list"]
        | ["just", "the", "number" | "answer" | "result"]
        | ["simplify" | "shorter" | "longer" | "briefer" | "summarize" | "elaborate"]
        | ["more", "briefly" | "simply" | "concisely" | "detail"] => true,
        ["in", n @ .., "words" | "sentences" | "lines" | "points"] => number(n),
        _ => false,
    }
}

fn prior_detail(words: &[&str]) -> bool {
    let tail = match words {
        ["what", "was", tail @ ..]
        | ["explain" | "repeat" | "expand" | "clarify", tail @ ..]
        | ["i", "didn't", "catch" | "get" | "understand", tail @ ..] => tail,
        _ => return false,
    };
    matches!(
        tail.strip_prefix(&["on"]).unwrap_or(tail),
        [
            "the" | "your",
            "first" | "second" | "third" | "last" | "previous",
            "point" | "part" | "sentence" | "answer" | "step" | "example" | "word"
        ] | ["the", "first" | "last", "thing", "you", "said"]
    )
}

fn request<'a>(words: &'a [&'a str]) -> &'a [&'a str] {
    let mut words = words.strip_suffix(&["please"]).unwrap_or(words);
    loop {
        words = match words {
            ["please" | "now" | "okay" | "ok", tail @ ..]
            | ["can" | "could" | "would" | "will", "you", tail @ ..] => tail,
            _ => break,
        };
    }
    words
}

// A language switch refers to the last answer, even if earlier turns
// contained other requests or constraints on the original answer.
pub(super) fn changes_language(words: &[&str]) -> bool {
    match request(words) {
        ["translate", "to" | "into", lang] => {
            lang.len() > 1 && lang.chars().all(char::is_alphabetic)
        }
        // A bare "In Chrome" or "In Markdown" isn't a language switch.
        // Keep the inferred form conservative. An explicit translation
        // request can name languages outside this list.
        ["in", lang] => matches!(
            *lang,
            "afrikaans"
                | "arabic"
                | "assamese"
                | "bengali"
                | "bangla"
                | "bulgarian"
                | "cantonese"
                | "catalan"
                | "chinese"
                | "croatian"
                | "czech"
                | "danish"
                | "dutch"
                | "english"
                | "farsi"
                | "filipino"
                | "finnish"
                | "french"
                | "german"
                | "greek"
                | "gujarati"
                | "hebrew"
                | "hindi"
                | "hungarian"
                | "indonesian"
                | "irish"
                | "italian"
                | "japanese"
                | "kannada"
                | "korean"
                | "latin"
                | "malay"
                | "malayalam"
                | "mandarin"
                | "marathi"
                | "nepali"
                | "norwegian"
                | "odia"
                | "persian"
                | "polish"
                | "portuguese"
                | "punjabi"
                | "romanian"
                | "russian"
                | "sanskrit"
                | "serbian"
                | "sinhala"
                | "slovak"
                | "spanish"
                | "swahili"
                | "swedish"
                | "tagalog"
                | "tamil"
                | "telugu"
                | "thai"
                | "turkish"
                | "ukrainian"
                | "urdu"
                | "vietnamese"
                | "welsh"
        ),
        _ => false,
    }
}

pub(super) fn answer(words: &[&str]) -> bool {
    let words = request(words);
    if calculation(words) || format_change(words) || prior_detail(words) {
        return true;
    }
    let shorter = match words {
        ["write" | "give", "a", "summary", tail @ ..]
        | ["give" | "repeat", "the", "answer" | "result", tail @ ..]
        | ["say" | "explain" | "answer", tail @ ..] => tail,
        _ => &[],
    };
    format_change(shorter)
        || matches!(
            words,
            ["why" | "how" | "source" | "sources" | "again"]
                | ["how", "so"]
                | ["are", "you", "sure"]
                | ["what", "do", "you", "mean"]
                | ["go" | "carry", "on"]
                | ["another", "one"]
                | ["what", "would", "happen", "next"]
                | ["explain" | "say", "more"]
                | ["explain", "a", "little", "more"]
                | ["explain", "like", "i", "am" | "was", "five"]
                | ["explain", "like", "i'm", "five" | "5"]
                | ["compare", "the", "two"]
                | ["compare", "both"]
                | ["check", "your", "math" | "answer" | "work" | "calculation"]
                | ["show", "your" | "the", "working" | "work" | "steps"]
                | ["for", "example"]
                | ["give", "a", "counterexample"]
                | ["give", "an", "example"]
                | ["give", "me", "an", "example"]
                | ["give", "me", "a", "counterexample"]
                | ["give", "me", "a", "real", "world", "example"]
                | [
                    "what",
                    "are",
                    "the",
                    "risks" | "benefits" | "disadvantages" | "alternatives"
                ]
                | ["where", "else", "do", "you", "see", "this"]
                | ["tell", "me", "what", "you", "just", "said"]
                | ["why" | "how", "exactly"]
                | ["what", "next"]
                | ["tell" | "show", "me", "more"]
                | ["an" | "another", "example"]
                | ["give", "me", "another", "example" | "one"]
                | ["explain", "a", "bit", "more"]
                | ["try", "again"]
        )
}
