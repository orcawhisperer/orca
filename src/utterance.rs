//! Text guards shared by the router, permission checks and local storage.

/// Guard explicit assignments in personal memory. This only detects
/// recognizable labels. It cannot identify arbitrary unlabelled secrets.
pub fn credential_assignment(text: &str) -> bool {
    static ASSIGNMENT: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(concat!(
            r"(?i)\b(?:password|passcode|passphrase|pin|otp|ssn|social[\s_-]+security[\s_-]+number|",
            r"(?:api|secret|private|access)[\s_-]*(?:key|token)|",
            r"(?:access|door|login|security|verification|recovery)[\s_-]+code)",
            r"(?:[\s,]+(?:is|equals|was)\b\s*|['’]s\s+|\s*[:=]\s*)\S"
        )).expect("credential assignment")
    });
    ASSIGNMENT.is_match(text)
}

fn is_wake_boundary_char(c: char) -> bool {
    c.is_whitespace() || matches!(c, ',' | ':' | ';' | '.' | '!' | '?' | '-' | '—' | '–' | '…')
}

fn is_greeting_wake_sep(c: char) -> bool {
    c.is_whitespace() || matches!(c, ',' | ':' | '.' | '!' | '-' | '—' | '–')
}

fn strip_ascii_prefix_ci<'a>(s: &'a str, ascii_lower_prefix: &str) -> Option<&'a str> {
    let prefix_len = ascii_lower_prefix.len();
    if s.len() < prefix_len || !s.is_char_boundary(prefix_len) {
        return None;
    }
    if s.as_bytes()[..prefix_len].eq_ignore_ascii_case(ascii_lower_prefix.as_bytes()) {
        Some(&s[prefix_len..])
    } else {
        None
    }
}

fn has_wake_word_boundary(after: &str) -> bool {
    match after.chars().next() {
        None => true,
        Some(c) => is_wake_boundary_char(c),
    }
}

fn strip_single_wake_prefix(input: &str) -> Option<&str> {
    let trimmed = input.trim_start();
    if trimmed.is_empty() {
        return None;
    }

    const GREETINGS: &[&str] = &["hello", "okay", "hey", "ok", "hi", "yo"];
    // Phonetic/spelling ASR variants paired with an explicit greeting word.
    const GREETING_NAMES: &[&str] = &["aorca", "aurca", "jarvis", "orca", "orka", "arca"];
    // Bare wake names without a greeting (omits "arca" so unrelated phrases like "Arca songs"
    // are never stripped).
    const BARE_NAMES: &[&str] = &["aorca", "aurca", "jarvis", "orca", "orka"];

    // 1. Try `<greeting><sep><wake_name>` first so `"Hey, Orca"` matches before bare `"Orca"`.
    for greeting in GREETINGS {
        if let Some(after_greeting) = strip_ascii_prefix_ci(trimmed, greeting) {
            let after_sep = after_greeting.trim_start_matches(is_greeting_wake_sep);
            if after_sep.len() < after_greeting.len() {
                for name in GREETING_NAMES {
                    if let Some(after_name) = strip_ascii_prefix_ci(after_sep, name) {
                        if has_wake_word_boundary(after_name) {
                            return Some(after_name.trim_start_matches(is_wake_boundary_char));
                        }
                    }
                }
            }
        }
    }

    // 2. Try bare `<wake_name>` (e.g. `"Orca, mute the mic"` or `"Orca."`).
    for name in BARE_NAMES {
        if let Some(after_name) = strip_ascii_prefix_ci(trimmed, name) {
            if has_wake_word_boundary(after_name) {
                return Some(after_name.trim_start_matches(is_wake_boundary_char));
            }
        }
    }

    None
}

/// Strips one or more leading wake-word addresses (`"hey orca"`, `"hey, orca"`, `"okay orca"`,
/// `"ok orca"`, `"hi orca"`, `"yo orca"`, `"hello orca"`, phonetic ASR variants `"orka"` /
/// `"aurca"` / `"arca"` / `"aorca"`, bare `"orca"`, or `"jarvis"`) along with any immediately
/// following separator punctuation/whitespace.
pub fn strip_wake_prefix(input: &str) -> &str {
    let mut current = input.trim_start();
    while let Some(next) = strip_single_wake_prefix(current) {
        current = next;
    }
    current
}

/// Returns `true` ONLY when `raw` is non-empty and consists solely of wake-phrase address(es)
/// plus optional punctuation/whitespace (e.g. `"Hey Orca."`, `"Hey, Orca?"`, `"Okay Orca!"`,
/// `"Hey Orka"`, `"Orca."`), with zero remaining command text.
///
/// Returns `false` for empty strings, normal commands (`"Hey Orca, open Firefox"`), and
/// unrelated short words (`"hello"`, `"yes"`, `"order"`).
pub fn is_bare_wake_transcript(raw: &str) -> bool {
    let cleaned = trim_outer_punctuation(raw);
    if cleaned.is_empty() {
        return false;
    }
    let mut rest = cleaned;
    let mut stripped_any = false;
    while let Some(next) = strip_single_wake_prefix(rest) {
        stripped_any = true;
        rest = trim_outer_punctuation(next);
        if rest.is_empty() {
            break;
        }
    }
    stripped_any && rest.is_empty()
}

pub(crate) fn trim_outer_punctuation(s: &str) -> &str {
    s.trim().trim_matches(|c: char| {
        matches!(
            c,
            '.' | ',' | '!' | '?' | ';' | ':' | '"' | '\'' | '“' | '”' | '‘' | '’' | '…'
        )
    })
}

/// The free text of a write must describe one thing. Do not fold another
/// clause into the name of a timer, a reminder or a saved fact. Speech
/// recognition can omit all punctuation, so also check for qualifications
/// inside a flat transcript. This only removes permission, never grants it.
/// Input is a normalized, lower-case detail without the command prefix.
pub(crate) fn ambiguous_write_detail(detail: &str) -> bool {
    let text = trim_outer_punctuation(detail);
    if text.contains([',', ';', '…', '，', '。', '；', '—', '–'])
        || [". ", "? ", "! ", " - ", "--"]
            .iter()
            .any(|sep| text.contains(sep))
    {
        return true;
    }
    let words: Vec<_> = text
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|s| !s.is_empty())
        .collect();
    (0..words.len()).any(|i| {
        matches!(
            &words[i..],
            ["if" | "unless" | "provided" | "assuming" | "pending", ..]
                | ["ask" | "check", "me" | "first" | "before", ..]
                | ["check", "with", "me", ..]
                | [
                    "after" | "when" | "once" | "before",
                    "i" | "we" | "you" | "the" | "my",
                    ..
                ]
                | ["only", "after" | "before" | "when" | "once" | "with", ..]
                | ["oops" | "whoops" | "nah" | "nope", ..]
                | ["hold", "on" | "off" | "up", ..]
                | ["start" | "stop", "right", "there" | "here" | "now", ..]
                | ["wait", "until" | "till" | "for", ..]
                | ["and" | "then" | "or", "don't" | "dont" | "do", ..]
        ) || (i > 0
            && matches!(
                &words[i..],
                [
                    "but" | "instead" | "actually" | "sorry" | "cancel" | "wait",
                    ..
                ] | ["i", "mean" | "meant", ..]
                    | ["no", "no" | "not" | "actually", ..]
                    | ["can" | "could" | "would" | "will", "you", ..]
            ))
    })
}

/// Recognize a withdrawal inside a request before an unbounded label or
/// fact can swallow it. The caller normalizes case and apostrophes. The
/// permission check leaves standalone commands like "cancel the timer"
/// to the router. Endpointing also recognizes a withdrawal on its own.
pub(crate) fn withdrawal_suffix(text: &str, standalone: bool) -> bool {
    let mut words = text
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .map(|s| s.trim_matches('\''))
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>();
    // A courtesy can come after another courtesy or a hesitation.
    loop {
        match words.as_slice() {
            [.., "no", "thanks"] | [.., "no", "thank", "you"] => break,
            [.., "please" | "thanks" | "actually"] => {
                words.pop();
            }
            [.., "thank", "you"] => {
                words.truncate(words.len() - 2);
            }
            _ => break,
        }
    }
    // Keep "where is the bus stop?" a question. A one-word stop at the
    // end of a possible write is ambiguous, so the write must wait.
    let possible_write = words.iter().take(5).any(|w| {
        matches!(
            *w,
            "timer" | "remind" | "remember" | "draft" | "note" | "type" | "fill"
        ) || action_verb(w)
    });
    let first = usize::from(!standalone);
    for i in first..words.len() {
        let rest = &words[i..];
        // "Cancel a timer" and "do not start a timer" are complete
        // instructions in their own right. Only a *later* veto withdraws
        // the first request. Direct prohibitions still go through the
        // negative-command policy even when they aren't withdrawals.
        if i == 0
            && matches!(
                rest,
                ["cancel" | "stop" | "don't" | "dont", _, ..] | ["do", "not", ..]
            )
        {
            continue;
        }
        let prior = i.checked_sub(1).map(|n| words[n]);
        let interjection = matches!(
            prior,
            Some("actually" | "no" | "oh" | "please" | "just" | "wait")
        );
        match rest {
            // Clear changes of mind take priority even with a trailing
            // explanation, e.g. "never mind, I figured it out".
            ["never", "mind", ..]
            | ["nevermind", ..]
            | ["changed", "my", "mind", ..]
            | ["strike", "that", ..]
            | ["stop", "now" | "there" | "here" | "immediately", ..]
            | ["stop", "right", "there" | "now", ..]
            | ["didn't" | "didnt", "mean", "that" | "it", ..]
            | ["rather", "you", "didn't" | "didnt", ..]
            | ["don't" | "dont", "bother", ..]
            | ["hang", "on", "a" | "one", "sec" | "second" | "minute" | "moment", ..]
            | ["hold", "your", "horses", ..]
            | ["on", "second", "thought" | "thoughts", ..]
            | ["pretend", "i", "never", "asked", ..]
            | ["not", "what", "i", "wanted", ..]
            | ["wrong", "request", ..]
            | ["take", "that" | "it", "back", ..]
            | ["forget", "about", "it" | "that", ..]
            | ["forget", "i", "said", "that", ..]
            | ["forget", "what", "i", "said", ..]
            | ["forget", "what", "i", "just", "said", ..]
            | ["forget", "about", "doing", "that" | "it", ..]
            | ["forget", "it" | "that"]
            | ["no", "need", ..]
            | ["no", "thanks"]
            | ["no", "thank", "you"]
            | ["just" | "only", "kidding" | "joking"]
            | ["do", "nothing", ..]
            | ["let's" | "lets", "not", ..]
            | ["hold", "that", "thought"]
            | ["hold", "on" | "off" | "up"]
            | ["hang", "on"]
            | ["wait" | "hold", "a" | "one", "sec" | "second" | "minute" | "moment"]
            | ["hold", "on", "a" | "one", "sec" | "second" | "minute" | "moment"] => return true,
            ["stop" | "wait" | "abort" | "nope" | "no"] if possible_write || interjection => {
                return true
            }
            ["cancel" | "canceled" | "cancelled"] => return true,
            ["not", "yet"]
            | ["maybe", "not"]
            | ["was", "a", "mistake"]
            | ["just", "practicing" | "practising"]
            | ["meant", "something", "else"]
            | ["hang", "on", ..]
            | ["i'm" | "im", "thinking"]
            | ["belay", "my", "last"]
                if possible_write || interjection =>
            {
                return true
            }
            ["cancel" | "stop" | "undo" | "abort" | "scratch" | "disregard" | "ignore" | "belay"
            | "leave" | "drop" | "skip", object @ ..]
                if reference(object) =>
            {
                return true
            }
            ["don't" | "dont", tail @ ..] | ["do", "not", tail @ ..] if negative_command(tail) => {
                return true
            }
            ["never", tail @ ..] if !tail.is_empty() && negative_command(tail) => return true,
            _ => {}
        }
    }
    false
}

fn action_verb(word: &str) -> bool {
    matches!(
        word,
        "start"
            | "create"
            | "set"
            | "run"
            | "send"
            | "share"
            | "submit"
            | "save"
            | "store"
            | "put"
            | "log"
            | "retain"
            | "memorise"
            | "memorize"
            | "keep"
            | "remember"
            | "open"
            | "close"
            | "click"
            | "delete"
            | "change"
            | "touch"
            | "execute"
            | "apply"
            | "post"
            | "write"
            | "make"
            | "schedule"
            | "add"
            | "forget"
            | "launch"
            | "record"
            | "repeat"
            | "proceed"
            | "publish"
            | "paste"
            | "move"
            | "copy"
    )
}

/// A reference to the preceding instruction can have modifiers both
/// before and after its object. Keep "I don't like coffee" a valid fact.
fn reference(words: &[&str]) -> bool {
    let mut tail = words;
    while let ["the" | "a" | "my" | "your" | "last" | "whole" | "previous" | "new", rest @ ..] =
        tail
    {
        tail = rest;
    }
    matches!(
        tail,
        [
            "it" | "this"
                | "that"
                | "anything"
                | "everything"
                | "thing"
                | "timer"
                | "countdown"
                | "memory"
                | "memories"
                | "fact"
                | "request"
                | "command"
                | "action"
                | "message"
                | "file"
                | "tab"
                | "window"
                | "volume"
                | "note"
                | "draft"
                | "changes"
                | "reminder"
                | "bit"
                | "one",
            ..
        ] | ["any", "of", "this" | "that", ..]
    )
}

fn negative_command(words: &[&str]) -> bool {
    let tail = match words {
        ["want" | "need", "you", "to", rest @ ..] | ["want" | "need", "to", rest @ ..] => rest,
        ["want" | "need", rest @ ..] => return reference(rest),
        _ => words,
    };
    let mut tail = tail;
    while let ["actually" | "really" | "ever" | "even" | "please" | "just" | "go", rest @ ..] = tail
    {
        tail = rest;
    }
    match tail {
        [] | ["ahead", ..] => true,
        [verb, object @ ..] if *verb == "do" || action_verb(verb) => {
            object.is_empty()
                || reference(object)
                || matches!(
                    object,
                    ["now" | "yet" | "anymore"] | ["after", "all"] | ["just", "yet"]
                )
        }
        _ => false,
    }
}

pub(crate) fn normalize_command(input: &str) -> String {
    let lowered: String = input
        .chars()
        .map(|c| match c {
            '’' | '‘' => '\'',
            '—' | '–' => '-',
            other => other.to_ascii_lowercase(),
        })
        .collect();

    let collapsed = lowered.split_whitespace().collect::<Vec<_>>().join(" ");

    let stripped = trim_outer_punctuation(&collapsed);
    let stripped = stripped
        .strip_prefix("please ")
        .or_else(|| stripped.strip_prefix("please, "))
        .unwrap_or(stripped);
    let stripped = stripped.strip_suffix(" please").unwrap_or(stripped);

    trim_outer_punctuation(stripped).to_string()
}

/// Requests that describe a command or explicitly withhold permission are
/// never a tool invocation. Check both the fast path and model-proposed calls.
pub fn withholds_action(transcript: &str) -> bool {
    let lower = transcript
        .trim_end_matches(['!', '?', '.', '…', ' '])
        .to_ascii_lowercase()
        .replace('’', "'")
        .replace([',', ':', ';', '…', '—', '–'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let mut text = lower.as_str();
    // Both the Live model and the local router may see filler words, repeated
    // wake names and punctuation before the actual command or correction.
    while let Some(rest) = [
        "ok ",
        "okay ",
        "um ",
        "uh ",
        "hey orca ",
        "hey arca ",
        "hey orka ",
        "hey jarvis ",
        "orca ",
        "jarvis ",
        "will you ",
        "could you ",
        "would you ",
        "can you ",
        "please ",
        "actually ",
        "wait ",
        "no ",
    ]
    .iter()
    .find_map(|prefix| text.strip_prefix(prefix))
    {
        text = rest;
    }
    // Unknown wake-word pronunciations must not disarm a clear negative.
    // Only skip the unknown word before a refusal, never to grant authority.
    if let Some((_, tail)) = text.strip_prefix("hey ").and_then(|s| s.split_once(' ')) {
        let command = tail.strip_prefix("please ").unwrap_or(tail);
        if ["don't ", "dont ", "do not ", "never ", "not "]
            .iter()
            .any(|p| command.starts_with(p))
        {
            text = command;
        }
    }
    if text.starts_with(['"', '“', '‘', '\''])
        || [
            "quote ",
            "open quote ",
            "begin quote ",
            "the command is ",
            "the phrase is ",
            "read the words ",
            "repeat the words ",
            "what happened if i say ",
            "what happens if i say ",
            "what would happen if i said ",
            "what would happen if i say ",
            "what happens when i say ",
            "what would you do if i said ",
            "what if i said ",
            "what if i say ",
            "what does the command ",
        ]
        .iter()
        .any(|prefix| text.starts_with(prefix))
    {
        return true;
    }
    // A final withdrawal cancels even a syntactically complete command.
    // Normalize the polite ending without making a matching prefix decisive.
    let end = text.strip_suffix(" please").unwrap_or(text);
    // The last word after “no, cancel …” is often mistranscribed.
    // A withdrawal disarms the preceding request even with a noisy tail.
    let mut previous = "";
    for word in text
        .split(|c: char| !c.is_alphabetic())
        .filter(|w| !w.is_empty())
    {
        if matches!(previous, "no" | "actually")
            && matches!(word, "cancel" | "canceled" | "cancelled")
        {
            return true;
        }
        previous = word;
    }
    if withdrawal_suffix(end, false) {
        return true;
    }
    [
        "don't ",
        "do not ",
        "dont ",
        "never ",
        "not ",
        "avoid ",
        "i don't want you to ",
        "i don't want to ",
    ]
    .iter()
    .filter_map(|prefix| text.strip_prefix(prefix))
    .any(|rest| {
        matches!(
            rest.split_whitespace().next(),
            Some(
                "open"
                    | "close"
                    | "start"
                    | "set"
                    | "launch"
                    | "run"
                    | "delete"
                    | "send"
                    | "submit"
                    | "turn"
                    | "switch"
                    | "play"
                    | "stop"
                    | "change"
                    | "cancel"
                    | "mute"
                    | "unmute"
                    | "post"
                    | "publish"
                    | "tweet"
                    | "draft"
                    | "write"
                    | "tap"
                    | "select"
                    | "scroll"
                    | "navigate"
                    | "refresh"
                    | "reload"
                    | "duplicate"
                    | "pin"
                    | "unpin"
                    | "copy"
                    | "paste"
                    | "pause"
                    | "resume"
                    | "click"
                    | "press"
                    | "type"
                    | "raise"
                    | "lower"
                    | "increase"
                    | "decrease"
                    | "adjust"
                    | "make"
                    | "create"
                    | "add"
                    | "find"
                    | "search"
                    | "read"
                    | "share"
                    | "save"
                    | "store"
                    | "record"
                    | "memorize"
                    | "memorise"
                    | "remember"
                    | "forget"
                    | "count"
                    | "track"
                    | "remove"
                    | "clear"
            )
        )
    })
}

/// A personal question has a narrower source than a project search.
/// The caller must not fill a missing answer from unrelated work history.
pub fn personal_subject(query: &str) -> bool {
    query.starts_with("my ") || matches!(query, "where i work" | "where i live" | "who i work for")
}
