//! Pure Layer-1 adaptive acoustic patience and semantic end-of-turn (turn-completion) engine.
//!
//! Zero async, zero I/O, zero crate-internal dependencies (`Out = 0` in the module DAG) so
//! `duplex`, `wake`, and `orcad` can evaluate turn completeness in `< 0.1 ms` with zero added
//! latency on complete utterances and seamless live-mic continuation on mid-sentence pauses.

/// Duration of one 512-sample Silero VAD frame at 16 kHz (`32 ms`).
pub const ENDPOINT_VAD_FRAME_MS: u64 = 32;
/// Default extra wait window (ms) held on an open mic stream when a transcript looks incomplete.
pub const DEFAULT_SEMANTIC_EXTRA_WAIT_MS: u64 = 2_200;
/// Default maximum number of semantic continuation extensions per single spoken turn.
pub const DEFAULT_SEMANTIC_MAX_EXTENSIONS: u8 = 2;
/// Extra grace (ms) added on top of `base_extra_wait_ms` for explicit hesitation/filler tails.
pub const HESITATION_EXTRA_WAIT_BONUS_MS: u64 = 200;
/// Extra grace (ms) added on top of `base_extra_wait_ms` for open PNR/code/number dictation.
pub const CODE_DICTATION_EXTRA_WAIT_BONUS_MS: u64 = 300;

/// Default VAD speech hangover in 32 ms frames (`2` frames = `64 ms`) so single-frame stop
/// consonant dips never falsely accumulate silence.
pub const DEFAULT_VAD_HANGOVER_FRAMES: usize = 2;
/// Minimum internal dip duration (ms) followed by resumed speech counted as a mid-sentence pause.
pub const INTERNAL_PAUSE_MIN_MS: u64 = 250;
/// Active speech duration (ms) below which crisp turns (with 0 pauses) use exact `base_silence_ms`.
pub const SHORT_SPEECH_THRESHOLD_MS: u64 = 1_100;
/// Active speech duration (ms) at or above which adaptive acoustic patience stretches automatically.
pub const LONG_SPEECH_THRESHOLD_MS: u64 = 1_500;
/// Default hard cap (ms) on adaptive acoustic silence stretching (never shrinks a higher base).
pub const DEFAULT_ADAPTIVE_MAX_SILENCE_MS: u64 = 1_600;

/// Converts a millisecond duration to whole 32 ms VAD frames (ceiling, minimum 1).
#[inline]
pub fn ms_to_endpoint_frames(ms: u64) -> usize {
    ms.div_ceil(ENDPOINT_VAD_FRAME_MS).max(1) as usize
}

/// Result of evaluating whether a spoken transcript is semantically complete or still mid-thought.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnCompleteness {
    /// Utterance is semantically complete — commit immediately with 0 ms added latency.
    Complete,
    /// Utterance appears mid-sentence, hesitant, or mid-dictation — wait up to `extra_wait_ms`
    /// on the live microphone stream for the speaker to finish before committing.
    Incomplete {
        extra_wait_ms: u64,
        reason: &'static str,
    },
}

/// Extension point for turn-completion detection (defaults to [`HeuristicTurnCompleteness`];
/// ready for future local ONNX Smart-Turn models without changing callers).
pub trait TurnCompletenessEvaluator: Send + Sync {
    fn evaluate(
        &self,
        transcript: &str,
        speech_duration_ms: u64,
        extensions_used: u8,
    ) -> TurnCompleteness;
}

/// Zero-dependency local semantic turn-completeness evaluator (`< 0.1 ms` runtime).
///
/// Fast-completes crisp commands and well-formed questions with `0 ms` extra wait while holding
/// the live microphone open when the speaker pauses on:
/// 1. Dangling grammatical endings (conjunctions, determiners, prepositions, auxiliaries, open
///    verb/clause bigrams),
/// 2. Hesitation / filler tails (`"uh"`, `"um"`, `"hold on"`, `"one second"`, `"let me see"`, …),
/// 3. Open code / PNR / number / spelling dictation (e.g. `"Booking reference number is AB12"` or
///    `"The code is 4 8"`),
/// 4. Unfinished imperative framing (`"can you"`, `"i want you to"`, `"open"`, `"check"`, …).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeuristicTurnCompleteness {
    base_extra_wait_ms: u64,
    max_extensions: u8,
}

impl Default for HeuristicTurnCompleteness {
    fn default() -> Self {
        Self::new()
    }
}

impl HeuristicTurnCompleteness {
    /// Creates a heuristic evaluator with default patience (`2200 ms`, max `2` extensions).
    pub fn new() -> Self {
        Self {
            base_extra_wait_ms: DEFAULT_SEMANTIC_EXTRA_WAIT_MS,
            max_extensions: DEFAULT_SEMANTIC_MAX_EXTENSIONS,
        }
    }

    /// Creates a heuristic evaluator with explicit grace wait and extension cap.
    pub fn with_limits(base_extra_wait_ms: u64, max_extensions: u8) -> Self {
        Self {
            base_extra_wait_ms,
            max_extensions,
        }
    }

    pub fn base_extra_wait_ms(&self) -> u64 {
        self.base_extra_wait_ms
    }

    pub fn max_extensions(&self) -> u8 {
        self.max_extensions
    }
}

impl TurnCompletenessEvaluator for HeuristicTurnCompleteness {
    fn evaluate(
        &self,
        transcript: &str,
        _speech_duration_ms: u64,
        extensions_used: u8,
    ) -> TurnCompleteness {
        if extensions_used >= self.max_extensions || self.base_extra_wait_ms == 0 {
            return TurnCompleteness::Complete;
        }

        let trimmed = transcript.trim();
        if trimmed.is_empty() {
            return TurnCompleteness::Complete;
        }

        let has_question_mark = trimmed.ends_with('?');
        let has_trailing_ellipsis = trimmed.ends_with("...") || trimmed.ends_with('\u{2026}');

        let raw_tokens = extract_tokens(trimmed);
        if raw_tokens.is_empty() {
            return TurnCompleteness::Complete;
        }

        let tokens = strip_leading_wake_tokens(&raw_tokens);
        if tokens.is_empty() {
            return TurnCompleteness::Complete;
        }

        let norm_words: Vec<&str> = tokens.iter().map(|t| t.norm.as_str()).collect();
        let joined = norm_words.join(" ");

        // Fast-complete whitelist: crisp standalone commands/confirmations get 0 ms extra wait.
        if is_fast_complete_phrase(&joined) {
            return TurnCompleteness::Complete;
        }

        let n = norm_words.len();
        let last = norm_words[n - 1];
        let prev = if n >= 2 {
            Some(norm_words[n - 2])
        } else {
            None
        };
        let prev2 = if n >= 3 {
            Some(norm_words[n - 3])
        } else {
            None
        };

        // A bare timer number has no unit yet. Keep the current stream
        // available for "…actually, five minutes" within the usual budget.
        if let Some(index) = norm_words
            .windows(2)
            .position(|pair| pair == ["timer", "for"])
        {
            let tail = &norm_words[index + 2..];
            if (1..=2).contains(&tail.len()) && tail.iter().all(|word| is_timer_number_word(word)) {
                return TurnCompleteness::Incomplete {
                    extra_wait_ms: self.base_extra_wait_ms,
                    reason: "timer_missing_unit",
                };
            }
        }

        // 1. Hesitation / filler tails (always checked, even if ASR appended '?').
        if is_hesitation_tail(prev2, prev, last, has_question_mark) {
            return TurnCompleteness::Incomplete {
                extra_wait_ms: self
                    .base_extra_wait_ms
                    .saturating_add(HESITATION_EXTRA_WAIT_BONUS_MS),
                reason: "hesitation_filler",
            };
        }

        // Give a hesitation such as "hold on" its normal continuation
        // window. If nothing follows, final dispatch still disarms the
        // preceding request. Explicit withdrawals need no extra wait.
        if final_withdrawal(&joined) {
            return TurnCompleteness::Complete;
        }

        if has_trailing_ellipsis {
            return TurnCompleteness::Incomplete {
                extra_wait_ms: self
                    .base_extra_wait_ms
                    .saturating_add(HESITATION_EXTRA_WAIT_BONUS_MS),
                reason: "trailing_ellipsis",
            };
        }

        // 2. Open code / PNR / number / spelling dictation.
        if is_open_code_dictation(tokens) {
            return TurnCompleteness::Incomplete {
                extra_wait_ms: self
                    .base_extra_wait_ms
                    .saturating_add(CODE_DICTATION_EXTRA_WAIT_BONUS_MS),
                reason: "partial_code_dictation",
            };
        }

        // 3. Explicit '?' on a full well-formed question (>= 3 words) is Complete UNLESS the tail
        //    itself ends in a strict dangling connector (conjunction, determiner, or open bigram).
        if has_question_mark && n >= 3 {
            if is_strict_question_dangling_connector(prev, last) {
                return TurnCompleteness::Incomplete {
                    extra_wait_ms: self.base_extra_wait_ms,
                    reason: "dangling_connector",
                };
            }
            return TurnCompleteness::Complete;
        }

        // 4. Dangling grammatical endings (open bigrams, conjunctions, determiners, prepositions,
        //    auxiliaries/modals).
        if let Some(reason) = detect_dangling_ending(&norm_words) {
            return TurnCompleteness::Incomplete {
                extra_wait_ms: self.base_extra_wait_ms,
                reason,
            };
        }

        // 5. Unfinished imperative framing (short opener with no completed object).
        if is_unfinished_imperative(&norm_words) {
            return TurnCompleteness::Incomplete {
                extra_wait_ms: self.base_extra_wait_ms,
                reason: "unfinished_imperative",
            };
        }

        TurnCompleteness::Complete
    }
}

#[derive(Debug, Clone)]
struct Token {
    raw: String,
    norm: String,
}

fn extract_tokens(input: &str) -> Vec<Token> {
    let mut out = Vec::new();
    let mut raw_cur = String::new();
    let mut norm_cur = String::new();

    for ch in input.chars() {
        match ch {
            '\u{2018}' | '\u{2019}' => {
                raw_cur.push('\'');
                norm_cur.push('\'');
            }
            c if c.is_alphanumeric() || c == '\'' => {
                raw_cur.push(c);
                for lc in c.to_lowercase() {
                    norm_cur.push(lc);
                }
            }
            _ => {
                flush_token(&mut out, &mut raw_cur, &mut norm_cur);
            }
        }
    }
    flush_token(&mut out, &mut raw_cur, &mut norm_cur);
    out
}

fn flush_token(out: &mut Vec<Token>, raw_cur: &mut String, norm_cur: &mut String) {
    if raw_cur.is_empty() {
        return;
    }
    let raw_trimmed = raw_cur.trim_matches('\'');
    let norm_trimmed = norm_cur.trim_matches('\'');
    if !norm_trimmed.is_empty() {
        out.push(Token {
            raw: raw_trimmed.to_string(),
            norm: norm_trimmed.to_string(),
        });
    }
    raw_cur.clear();
    norm_cur.clear();
}

fn strip_leading_wake_tokens(tokens: &[Token]) -> &[Token] {
    if tokens.len() >= 3
        && matches!(
            (tokens[0].norm.as_str(), tokens[1].norm.as_str()),
            ("hey", "orca") | ("ok", "orca") | ("okay", "orca") | ("hi", "orca")
        )
    {
        return &tokens[2..];
    }
    if tokens.len() >= 2 && tokens[0].norm == "orca" {
        return &tokens[1..];
    }
    tokens
}

/// A revoked request must not open a new microphone window. The permission
/// check still runs independently on the final, complete transcript.
pub fn ends_in_withdrawal(transcript: &str) -> bool {
    let words = extract_tokens(transcript);
    let norm = words
        .iter()
        .map(|t| t.norm.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    final_withdrawal(&norm)
}

fn final_withdrawal(norm: &str) -> bool {
    crate::utterance::withdrawal_suffix(norm, true)
}

fn is_fast_complete_phrase(norm: &str) -> bool {
    matches!(
        norm,
        "mute"
            | "unmute"
            | "cancel"
            | "stop"
            | "pause"
            | "play"
            | "resume"
            | "next"
            | "previous"
            | "prev"
            | "volume up"
            | "volume down"
            | "brightness up"
            | "brightness down"
            | "what time is it"
            | "what's the time"
            | "whats the time"
            | "yes"
            | "no"
            | "yeah"
            | "yep"
            | "nope"
            | "okay"
            | "ok"
            | "sure"
            | "thanks"
            | "thank you"
            | "thanks a lot"
            | "thank you so much"
            | "allow"
            | "deny"
            | "approve"
            | "reject"
            | "go ahead"
            | "do it"
            | "yes go ahead"
            | "yeah go ahead"
            | "ok go ahead"
            | "okay go ahead"
            | "yes please"
            | "no thanks"
            | "no thank you"
            | "never mind"
            | "nevermind"
            | "that's all"
            | "thats all"
            | "that is all"
            | "all good"
            | "all set"
            | "i'm done"
            | "im done"
            | "we're done"
            | "were done"
            | "done"
            | "stop listening"
            | "goodbye"
            | "bye"
    )
}

fn is_hesitation_tail(
    prev2: Option<&str>,
    prev: Option<&str>,
    last: &str,
    has_question_mark: bool,
) -> bool {
    if let (Some(w0), Some(w1)) = (prev2, prev) {
        let matched_trigram = matches!(
            (w0, w1, last),
            ("just", "a", "second")
                | ("just", "a", "sec")
                | ("just", "a", "moment")
                | ("wait", "a", "second")
                | ("wait", "a", "sec")
                | ("wait", "a", "minute")
                | ("let", "me", "see")
                | ("let", "me", "check")
                | ("let", "me", "think")
                | ("give", "me", "a")
                | ("hold", "on", "a")
        );
        if matched_trigram {
            return true;
        }
    }

    if prev.is_some_and(|w1| {
        matches!(
            (w1, last),
            ("hold", "on")
                | ("hang", "on")
                | ("one", "second")
                | ("one", "sec")
                | ("one", "moment")
                | ("just", "sec")
                | ("let's", "see")
                | ("lets", "see")
                | ("wait", "a")
        )
    }) {
        return true;
    }

    if last == "like" {
        // Avoid false delays on complete questions/predicates such as "what's the weather like?"
        // or "what does it look like?".
        if has_question_mark {
            return false;
        }
        if matches!(
            prev,
            Some(
                "look"
                    | "looks"
                    | "looked"
                    | "sound"
                    | "sounds"
                    | "feel"
                    | "feels"
                    | "taste"
                    | "tastes"
                    | "smell"
                    | "smells"
                    | "seem"
                    | "seems"
                    | "weather"
                    | "something"
                    | "anything"
                    | "nothing"
            )
        ) {
            return false;
        }
        return true;
    }

    matches!(
        last,
        "uh" | "um"
            | "umm"
            | "uhh"
            | "er"
            | "erm"
            | "hmm"
            | "hm"
            | "wait"
            | "actually"
            | "basically"
    )
}

fn has_code_dictation_cue(tokens: &[Token]) -> bool {
    for (i, tok) in tokens.iter().enumerate() {
        if matches!(
            tok.norm.as_str(),
            "reference"
                | "booking"
                | "pnr"
                | "code"
                | "pin"
                | "number"
                | "id"
                | "flight"
                | "otp"
                | "confirmation"
                | "letter"
                | "letters"
                | "digit"
                | "digits"
                | "suffix"
                | "prefix"
                | "passcode"
                | "verification"
                | "spelled"
                | "spell"
        ) {
            return true;
        }
        if i + 1 < tokens.len()
            && matches!(
                (tok.norm.as_str(), tokens[i + 1].norm.as_str()),
                ("starts", "with") | ("ends", "with") | ("begins", "with") | ("spelled", "as")
            )
        {
            return true;
        }
    }
    false
}

fn is_common_short_english_word(word: &str) -> bool {
    matches!(
        word,
        "now"
            | "here"
            | "there"
            | "today"
            | "soon"
            | "fast"
            | "check"
            | "open"
            | "show"
            | "find"
            | "list"
            | "help"
            | "info"
            | "page"
            | "site"
            | "email"
            | "mail"
            | "text"
            | "done"
            | "ok"
            | "okay"
            | "yes"
            | "no"
            | "yep"
            | "nope"
            | "code"
            | "pin"
            | "id"
            | "pnr"
            | "otp"
            | "time"
            | "date"
            | "gate"
            | "seat"
            | "name"
            | "last"
            | "first"
            | "next"
            | "again"
            | "ready"
            | "valid"
            | "wrong"
            | "right"
            | "good"
            | "fine"
            | "work"
            | "home"
            | "room"
            | "form"
            | "tab"
            | "link"
            | "file"
            | "pdf"
            | "app"
            | "web"
    )
}

fn is_open_code_dictation(tokens: &[Token]) -> bool {
    if tokens.len() < 2 || !has_code_dictation_cue(tokens) {
        return false;
    }

    let last = &tokens[tokens.len() - 1];
    let last_norm = last.norm.as_str();
    let last_raw = last.raw.as_str();

    if last_norm.is_empty()
        || last_norm.len() > 5
        || !last_norm.bytes().all(|b| b.is_ascii_alphanumeric())
    {
        return false;
    }

    // Never treat the cue noun itself ("check my booking code", "read the pin") as partial dictation.
    if is_common_short_english_word(last_norm) {
        return false;
    }

    // 1. Single spelled ASCII letter or digit (e.g. "the code is 4 8", "starts with A", "pnr is X 9 K").
    if last_norm.len() == 1 {
        return true;
    }

    // 2. Short 2..=5 char alphanumeric token containing at least one digit (e.g. "AB12", "6E", "482").
    if last_norm.bytes().any(|b| b.is_ascii_digit()) {
        return true;
    }

    // 3. Short 2..=5 char ALL-CAPS spelled letter chunk (e.g. "confirmation code is AB").
    if (2..=5).contains(&last_raw.len()) && last_raw.bytes().all(|b| b.is_ascii_uppercase()) {
        return true;
    }

    // 4. Short 2-char token immediately preceded by a 1-2 char spelled token (e.g. "a b c").
    let prev = &tokens[tokens.len() - 2];
    last_norm.len() <= 2
        && prev.norm.len() <= 2
        && prev.norm.bytes().all(|b| b.is_ascii_alphanumeric())
        && !is_common_short_english_word(prev.norm.as_str())
}

fn is_strict_question_dangling_connector(prev: Option<&str>, last: &str) -> bool {
    if prev.is_some_and(|p| is_open_clause_bigram(p, last)) {
        return true;
    }
    matches!(
        last,
        "and"
            | "or"
            | "but"
            | "so"
            | "because"
            | "although"
            | "though"
            | "while"
            | "if"
            | "when"
            | "whenever"
            | "unless"
            | "until"
            | "then"
            | "than"
            | "the"
            | "a"
            | "an"
            | "my"
            | "your"
            | "our"
            | "their"
            | "its"
            | "some"
            | "any"
            | "every"
            | "each"
    )
}

fn is_open_clause_bigram(prev: &str, last: &str) -> bool {
    matches!(
        (prev, last),
        ("give", "you")
            | ("tell", "you")
            | ("show", "you")
            | ("let", "me")
            | ("going", "to")
            | ("want", "to")
            | ("need", "to")
            | ("trying", "to")
            | ("looking", "for")
            | ("looking", "to")
            | ("check", "my")
            | ("open", "up")
            | ("search", "for")
            | ("ask", "you")
            | ("add", "the")
            | ("enter", "the")
            | ("by", "then")
            | ("type", "in")
            | ("go", "to")
            | ("send", "a")
            | ("set", "a")
    )
}

fn is_complete_phrasal_tail(words: &[&str]) -> bool {
    let n = words.len();
    if n < 2 {
        return false;
    }
    let last = words[n - 1];
    let prev = words[n - 2];

    // Complete desktop/browser phrasal commands ending in "in" or "on" (0 ms added latency).
    if last == "in" && matches!(prev, "zoom" | "log" | "sign" | "check" | "plug" | "tune") {
        return true;
    }
    if last == "on"
        && n >= 3
        && words[..n - 1]
            .iter()
            .any(|&w| matches!(w, "turn" | "switch"))
    {
        return true;
    }
    false
}

fn is_timer_number_word(word: &str) -> bool {
    const NUMBERS: &[&str] = &[
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
        "hundred",
    ];
    word.bytes().all(|b| b.is_ascii_digit()) || NUMBERS.contains(&word)
}

fn detect_dangling_ending(words: &[&str]) -> Option<&'static str> {
    let n = words.len();
    if n == 0 {
        return None;
    }
    let last = words[n - 1];
    let prev = if n >= 2 { Some(words[n - 2]) } else { None };

    if prev.is_some_and(|p| is_open_clause_bigram(p, last)) {
        return Some("open_clause_bigram");
    }

    if matches!(
        last,
        "and"
            | "or"
            | "but"
            | "so"
            | "because"
            | "although"
            | "though"
            | "while"
            | "if"
            | "when"
            | "whenever"
            | "unless"
            | "until"
            | "then"
            | "than"
            | "that"
            | "which"
            | "who"
            | "whose"
            | "where"
    ) {
        return Some("dangling_conjunction");
    }

    if matches!(
        last,
        "the"
            | "a"
            | "an"
            | "this"
            | "these"
            | "those"
            | "my"
            | "your"
            | "our"
            | "their"
            | "its"
            | "some"
            | "any"
            | "every"
            | "each"
    ) {
        return Some("dangling_determiner");
    }

    if matches!(
        last,
        "to" | "for"
            | "of"
            | "in"
            | "on"
            | "at"
            | "by"
            | "with"
            | "from"
            | "into"
            | "onto"
            | "about"
            | "over"
            | "under"
            | "between"
            | "through"
            | "without"
            | "against"
            | "toward"
            | "towards"
    ) {
        if is_complete_phrasal_tail(words) {
            return None;
        }
        return Some("dangling_preposition");
    }

    if matches!(
        last,
        "have"
            | "has"
            | "had"
            | "will"
            | "would"
            | "shall"
            | "should"
            | "can"
            | "could"
            | "may"
            | "might"
            | "must"
            | "am"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "do"
            | "does"
            | "did"
            | "i'll"
            | "we'll"
            | "you'll"
            | "he'll"
            | "she'll"
            | "they'll"
            | "i'm"
            | "we're"
            | "you're"
            | "it's"
            | "that's"
            | "there's"
            | "i've"
            | "we've"
            | "you've"
            | "they've"
            | "i'd"
            | "we'd"
            | "you'd"
            | "they'd"
    ) {
        return Some("dangling_auxiliary");
    }

    None
}

fn is_unfinished_imperative(words: &[&str]) -> bool {
    // Strip optional conversational lead-in ("yeah", "okay", "ok", "so", "well") before checking.
    let trimmed =
        if words.len() >= 2 && matches!(words[0], "yeah" | "yes" | "okay" | "ok" | "so" | "well") {
            &words[1..]
        } else {
            words
        };
    if trimmed.is_empty() || trimmed.len() > 4 {
        return false;
    }

    let joined = trimmed.join(" ");
    matches!(
        joined.as_str(),
        "can you"
            | "could you"
            | "would you"
            | "will you"
            | "please"
            | "can you please"
            | "could you please"
            | "would you please"
            | "i want to"
            | "i want you to"
            | "i need to"
            | "i need you to"
            | "i would like to"
            | "i'd like to"
            | "go ahead and"
            | "go and"
            | "let me"
            | "open"
            | "check"
            | "search"
            | "find"
            | "show"
            | "show me"
            | "tell"
            | "tell me"
            | "send"
            | "book"
            | "set"
            | "launch"
            | "close"
            | "focus"
            | "switch to"
            | "navigate to"
            | "type"
            | "click"
    )
}

/// Joins an incomplete opening transcript segment with a resumed continuation transcript cleanly.
pub fn merge_transcript_segments(initial: &str, continuation: &str) -> String {
    let head = initial
        .trim()
        .trim_end_matches("...")
        .trim_end_matches('\u{2026}')
        .trim_end();
    let tail = continuation.trim();
    if head.is_empty() {
        return tail.to_string();
    }
    if tail.is_empty() {
        return head.to_string();
    }
    format!("{head} {tail}")
}

/// Dynamic acoustic endpointing silence budget with a 2-frame (`64 ms`) VAD speech hangover.
///
/// - Short crisp utterances (`< 1100 ms` active speech, `0` internal pauses) use exact
///   `base_silence_ms`.
/// - Longer utterances (`>= 1500 ms`) or utterances containing `>= 1` internal mid-sentence pause
///   (`>= 250 ms` silent dip followed by resumed speech) dynamically extend silence patience by
///   `+400..550 ms` (capped cleanly at `max_silence_ms`, default `1600 ms`).
/// - Applies a `hangover_frames` (`2` frames = `64 ms` default) speech hangover so brief
///   1–2 frame stop-consonant dips never falsely accumulate silence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdaptiveSilenceBudget {
    base_silence_ms: u64,
    max_silence_ms: u64,
    hangover_frames: usize,
    active_speech_frames: usize,
    internal_pause_count: usize,
    raw_silence_frames: usize,
}

impl AdaptiveSilenceBudget {
    /// Creates an adaptive silence budget with default 2-frame (`64 ms`) hangover and
    /// `1600 ms` adaptive cap (never shrinking an explicitly larger `base_silence_ms`).
    pub fn new(base_silence_ms: u64) -> Self {
        Self::with_limits(
            base_silence_ms,
            base_silence_ms.max(DEFAULT_ADAPTIVE_MAX_SILENCE_MS),
            DEFAULT_VAD_HANGOVER_FRAMES,
        )
    }

    /// Creates an adaptive silence budget with explicit cap and VAD hangover frame count.
    pub fn with_limits(base_silence_ms: u64, max_silence_ms: u64, hangover_frames: usize) -> Self {
        let base = base_silence_ms.max(ENDPOINT_VAD_FRAME_MS);
        let max_cap = max_silence_ms.max(base);
        Self {
            base_silence_ms: base,
            max_silence_ms: max_cap,
            hangover_frames,
            active_speech_frames: 0,
            internal_pause_count: 0,
            raw_silence_frames: 0,
        }
    }

    /// Seeds the budget with prior active speech duration and pause count (used when resuming
    /// recording on a live continuation stream so patience stays elevated across pauses).
    pub fn with_prior_context(
        mut self,
        prior_speech_ms: u64,
        prior_internal_pauses: usize,
    ) -> Self {
        self.active_speech_frames = (prior_speech_ms / ENDPOINT_VAD_FRAME_MS) as usize;
        self.internal_pause_count = prior_internal_pauses;
        self
    }

    /// Feeds one 32 ms VAD decision (`is_speech = vad_prob >= vad_threshold`).
    pub fn observe_frame(&mut self, is_speech: bool) {
        let pause_min_frames = ms_to_endpoint_frames(INTERNAL_PAUSE_MIN_MS);
        if is_speech {
            if self.active_speech_frames > 0 && self.raw_silence_frames >= pause_min_frames {
                self.internal_pause_count = self.internal_pause_count.saturating_add(1);
            }
            self.active_speech_frames = self.active_speech_frames.saturating_add(1);
            self.raw_silence_frames = 0;
        } else {
            self.raw_silence_frames = self.raw_silence_frames.saturating_add(1);
        }
    }

    /// Clears current trailing silence counters while preserving accumulated speech/pause prosody.
    pub fn reset_silence(&mut self) {
        self.raw_silence_frames = 0;
    }

    /// Returns accumulated silence frames past the VAD speech hangover grace (`0` during 1–2 frame
    /// consonant dips).
    #[inline]
    pub fn effective_silence_frames(&self) -> usize {
        self.raw_silence_frames.saturating_sub(self.hangover_frames)
    }

    /// Returns raw consecutive unvoiced frames observed since the last voiced frame.
    #[inline]
    pub fn raw_silence_frames(&self) -> usize {
        self.raw_silence_frames
    }

    /// Returns total voiced speech duration observed so far in milliseconds.
    #[inline]
    pub fn active_speech_ms(&self) -> u64 {
        self.active_speech_frames as u64 * ENDPOINT_VAD_FRAME_MS
    }

    /// Returns the number of internal mid-sentence pauses (`>= 250 ms`) followed by resumed speech.
    #[inline]
    pub fn internal_pause_count(&self) -> usize {
        self.internal_pause_count
    }

    /// Returns the current dynamic trailing silence threshold in milliseconds.
    pub fn required_silence_ms(&self) -> u64 {
        let speech_ms = self.active_speech_ms();
        let bonus_ms = if self.internal_pause_count >= 2 {
            550
        } else if self.internal_pause_count >= 1 && speech_ms >= LONG_SPEECH_THRESHOLD_MS {
            500
        } else if self.internal_pause_count >= 1 {
            450
        } else if speech_ms >= LONG_SPEECH_THRESHOLD_MS {
            400
        } else if speech_ms >= SHORT_SPEECH_THRESHOLD_MS {
            200
        } else {
            0
        };
        self.base_silence_ms
            .saturating_add(bonus_ms)
            .min(self.max_silence_ms)
    }

    /// Returns the current dynamic trailing silence threshold in 32 ms frames (ceiling).
    #[inline]
    pub fn required_silence_frames(&self) -> usize {
        ms_to_endpoint_frames(self.required_silence_ms())
    }

    /// Returns `true` once hangover-adjusted silence reaches the current adaptive budget.
    #[inline]
    pub fn should_endpoint(&self) -> bool {
        self.effective_silence_frames() >= self.required_silence_frames()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incomplete_dangling_clauses_fillers_codes_and_imperatives_request_extra_wait() {
        let eval = HeuristicTurnCompleteness::new();

        let dangling_cases = [
            "Yeah, I'll go do that. By then, I'll have",
            "Yeah, go and check my booking status. I will give you the",
            "Open Google Flights and",
            "Set a timer for",
            "Set a timer for ten",
            "Timer for 10.",
            "Start a timer for twenty five",
            "Check the status of",
            "Book a flight to",
            "I think I'm going to",
            "Let me",
            "Can you tell me if",
            "Please search for",
            "Open the file that",
            "Hey Orca, open Google Flights and",
            "We'll",
            "It's",
            "I'm",
            "Open up",
            "Check my",
            "I will give you",
        ];
        for text in dangling_cases {
            match eval.evaluate(text, 1_800, 0) {
                TurnCompleteness::Incomplete {
                    extra_wait_ms,
                    reason,
                } => {
                    assert!(
                        extra_wait_ms >= 2_200,
                        "expected >= 2200 ms for {text:?}, got {extra_wait_ms} ({reason})"
                    );
                }
                TurnCompleteness::Complete => {
                    panic!("expected Incomplete for dangling utterance {text:?}");
                }
            }
        }

        let filler_cases = [
            "Can you uh",
            "Open um",
            "Wait",
            "Hold on",
            "Set a timer for two minutes, hold on.",
            "Remember that I prefer red, wait a second.",
            "One second",
            "Just a second",
            "Let's see",
            "Let me see",
            "Let me check",
            "Actually",
            "Open flights, like",
            "Check booking...",
        ];
        for text in filler_cases {
            match eval.evaluate(text, 1_200, 0) {
                TurnCompleteness::Incomplete {
                    extra_wait_ms,
                    reason,
                } => {
                    assert!(
                        extra_wait_ms >= 2_400,
                        "expected >= 2400 ms for filler {text:?}, got {extra_wait_ms} ({reason})"
                    );
                }
                TurnCompleteness::Complete => {
                    panic!("expected Incomplete for hesitation/filler {text:?}");
                }
            }
        }

        let code_cases = [
            "Booking reference number is AB12",
            "The code is 4 8",
            "My PNR is X 9 K",
            "Confirmation code starts with A B",
            "Flight number is 6E",
            "The OTP is 482",
            "Confirmation code is AB",
        ];
        for text in code_cases {
            match eval.evaluate(text, 2_000, 0) {
                TurnCompleteness::Incomplete {
                    extra_wait_ms,
                    reason,
                } => {
                    assert_eq!(reason, "partial_code_dictation", "for {text:?}");
                    assert!(
                        extra_wait_ms >= 2_500,
                        "expected >= 2500 ms for code dictation {text:?}, got {extra_wait_ms}"
                    );
                }
                TurnCompleteness::Complete => {
                    panic!("expected Incomplete for partial code dictation {text:?}");
                }
            }
        }

        let imperative_cases = [
            "Can you",
            "Could you",
            "Would you please",
            "Please",
            "I want you to",
            "I need you to",
            "Open",
            "Check",
            "Search",
            "Find",
            "Show me",
            "Tell me",
            "Book",
            "Set",
        ];
        for text in imperative_cases {
            assert!(
                matches!(
                    eval.evaluate(text, 800, 0),
                    TurnCompleteness::Incomplete { .. }
                ),
                "expected Incomplete for unfinished imperative {text:?}"
            );
        }
    }

    #[test]
    fn explicit_withdrawal_does_not_reopen_capture_for_a_dangling_that() {
        let eval = HeuristicTurnCompleteness::new();
        for phrase in [
            "What time is it? Never mind, don’t do that.",
            "Set a timer for ten minutes. No, cancel that.",
            "Turn it up, actually don't.",
            "Scratch that, please.",
        ] {
            assert!(ends_in_withdrawal(phrase));
            assert_eq!(eval.evaluate(phrase, 2200, 0), TurnCompleteness::Complete);
        }
        for phrase in [
            "Set a timer for ten, actually",
            "I read that",
            "Don't do that until",
            "cancel a timer",
            "Do not set a timer for five minutes.",
            "Cancel the timer.",
            "Where is the bus stop?",
        ] {
            assert!(!ends_in_withdrawal(phrase));
        }
    }

    #[test]
    fn complete_commands_questions_and_replies_have_zero_extra_wait() {
        let eval = HeuristicTurnCompleteness::new();

        let complete_cases = [
            "",
            "   ",
            "Mute",
            "Unmute",
            "Cancel",
            "Stop",
            "Pause",
            "Play",
            "Resume",
            "Next",
            "Previous",
            "Volume up",
            "Volume down",
            "Brightness up",
            "Brightness down",
            "What time is it?",
            "What is the weather like?",
            "What is that?",
            "Who is this from?",
            "Yes",
            "No",
            "Yeah",
            "Nope",
            "Okay",
            "Sure",
            "Thanks",
            "Thank you",
            "Allow",
            "Deny",
            "Go ahead",
            "Yes, go ahead",
            "Do it",
            "Never mind",
            "That's all",
            "Goodbye",
            "Open Google Flights",
            "Check flights from Delhi to Bangalore next Friday",
            "Booking reference number is AB12CD",
            "Check my booking status",
            "Zoom in",
            "Turn Bluetooth on",
            "Hey Orca, mute",
            "Hey Orca, what time is it?",
        ];
        for text in complete_cases {
            assert_eq!(
                eval.evaluate(text, 1_400, 0),
                TurnCompleteness::Complete,
                "complete utterance {text:?} must NOT incur extra wait"
            );
        }
    }

    #[test]
    fn question_mark_with_dangling_connector_still_waits() {
        let eval = HeuristicTurnCompleteness::new();
        assert!(matches!(
            eval.evaluate("Can you check my flights and?", 1_500, 0),
            TurnCompleteness::Incomplete { .. }
        ));
        assert!(matches!(
            eval.evaluate("Can you open the?", 1_200, 0),
            TurnCompleteness::Incomplete { .. }
        ));
    }

    #[test]
    fn max_extensions_cap_and_zero_wait_force_complete() {
        let eval = HeuristicTurnCompleteness::new();
        let incomplete = "Yeah, go and check my booking status. I will give you the";
        assert!(matches!(
            eval.evaluate(incomplete, 2_000, 0),
            TurnCompleteness::Incomplete { .. }
        ));
        assert!(matches!(
            eval.evaluate(incomplete, 3_500, 1),
            TurnCompleteness::Incomplete { .. }
        ));
        assert_eq!(
            eval.evaluate(incomplete, 5_000, 2),
            TurnCompleteness::Complete,
            "extensions_used >= max_extensions must commit immediately"
        );

        let disabled = HeuristicTurnCompleteness::with_limits(0, 2);
        assert_eq!(
            disabled.evaluate(incomplete, 2_000, 0),
            TurnCompleteness::Complete
        );
    }

    #[test]
    fn adaptive_silence_budget_hangover_and_mid_sentence_pause_stretching() {
        // 1. Short crisp speech (< 1100 ms, 0 pauses) uses exact base_silence_ms (900 ms)
        //    AND absorbs 1-2 frame consonant dips with 0 accumulated silence!
        let mut short = AdaptiveSilenceBudget::new(900);
        for _ in 0..10 {
            short.observe_frame(true); // 320 ms speech
        }
        assert_eq!(short.required_silence_ms(), 900);

        // 1-frame and 2-frame consonant dips MUST accumulate 0 effective silence!
        short.observe_frame(false);
        assert_eq!(short.effective_silence_frames(), 0);
        assert!(!short.should_endpoint());
        short.observe_frame(false);
        assert_eq!(short.effective_silence_frames(), 0);
        assert!(!short.should_endpoint());

        // Speech resumes right after 2-frame dip: NOT an internal pause (< 250 ms).
        short.observe_frame(true);
        assert_eq!(short.internal_pause_count(), 0);
        assert_eq!(short.required_silence_ms(), 900);

        // 2. Internal mid-sentence pause (>= 250 ms = 8 frames) followed by resumed speech
        //    stretches silence patience by +450 ms (900 -> 1350 ms)!
        let mut paused = AdaptiveSilenceBudget::new(900);
        for _ in 0..15 {
            paused.observe_frame(true); // 480 ms speech
        }
        for _ in 0..9 {
            paused.observe_frame(false); // 288 ms internal thinking pause
        }
        assert!(!paused.should_endpoint());
        for _ in 0..5 {
            paused.observe_frame(true); // user resumes speaking!
        }
        assert_eq!(paused.internal_pause_count(), 1);
        assert_eq!(paused.required_silence_ms(), 1_350);

        // A second internal pause pushes patience to +550 ms (1450 ms, <= 1600 ms cap).
        for _ in 0..9 {
            paused.observe_frame(false);
        }
        paused.observe_frame(true);
        assert_eq!(paused.internal_pause_count(), 2);
        assert_eq!(paused.required_silence_ms(), 1_450);

        // 3. Long continuous speech (>= 1500 ms = 47+ frames) stretches patience by +400 ms,
        //    and high bases cap cleanly at 1600 ms!
        let mut long_turn = AdaptiveSilenceBudget::new(1_050);
        for _ in 0..50 {
            long_turn.observe_frame(true); // 1600 ms active speech
        }
        assert_eq!(long_turn.internal_pause_count(), 0);
        assert_eq!(long_turn.required_silence_ms(), 1_450);

        // With 1 pause on a long turn (+500 ms -> 1550 ms) and 2 pauses (+550 ms -> capped 1600 ms).
        for _ in 0..9 {
            long_turn.observe_frame(false);
        }
        long_turn.observe_frame(true);
        assert_eq!(long_turn.required_silence_ms(), 1_550);
        for _ in 0..9 {
            long_turn.observe_frame(false);
        }
        long_turn.observe_frame(true);
        assert_eq!(long_turn.required_silence_ms(), 1_600);
    }

    #[test]
    fn merge_transcript_segments_cleans_whitespace_and_ellipsis() {
        assert_eq!(
            merge_transcript_segments("Open Google Flights and", "check Delhi to Bangalore"),
            "Open Google Flights and check Delhi to Bangalore"
        );
        assert_eq!(
            merge_transcript_segments("Booking reference is AB12...", "CD"),
            "Booking reference is AB12 CD"
        );
        assert_eq!(merge_transcript_segments("  ", "mute"), "mute");
        assert_eq!(merge_transcript_segments("mute", "  "), "mute");
    }
}
