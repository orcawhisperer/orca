//! Exact arithmetic for a whole, unambiguous two-number request. The
//! scratch value holds only the last step. It is never a model hint or
//! the result of parsing a prior model answer.
use std::{sync::LazyLock, time::Duration};

use orca::{boottime::BootInstant, router_t0::parse_spoken_number};
use regex::Regex;

// Bound each input to i64. A single operation with an integer operand then
// fits i128, including the sum of two cross products. Reduce before storing.
#[derive(Copy, Clone, Debug, PartialEq)]
struct Value(i64, i64);

impl Value {
    fn apply(self, op: &str, right: i64) -> Option<Self> {
        let (n, d, b) = (i128::from(self.0), i128::from(self.1), i128::from(right));
        let (n, d) = match op {
            "plus" => (n + d * b, d),
            "minus" => (n - d * b, d),
            "times" => (n * b, d),
            "divided by" if b > 0 => (n, d * b),
            _ => return None,
        };
        let (mut a, mut b) = (n.abs(), d);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        Some(Self((n / a).try_into().ok()?, (d / a).try_into().ok()?))
    }
}

impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self(n, d) = *self;
        if d == 1 {
            return write!(f, "{n}");
        }
        // Use short terminating decimals. Never round the result mid-chain.
        if 1_000_000 % d == 0 {
            let scaled = i128::from(n).abs() * (1_000_000 / i128::from(d));
            let sign = if n < 0 { "-" } else { "" };
            let digits = format!("{:06}", scaled % 1_000_000);
            return write!(
                f,
                "{sign}{}.{}",
                scaled / 1_000_000,
                digits.trim_end_matches('0')
            );
        }
        write!(f, "{n}/{d}")
    }
}

pub(crate) struct Calculation {
    at: BootInstant,
    left: Value,
    op: &'static str,
    right: i64,
    answer: Value,
}

fn number(s: &str) -> Option<i64> {
    if s.bytes().all(|c| c.is_ascii_digit()) {
        return s.parse().ok();
    }
    // The general router also accepts ordinals for file selection.
    if !s
        .bytes()
        .all(|c| c.is_ascii_lowercase() || matches!(c, b'-' | b' '))
        || s.starts_with('-')
        || s.ends_with('-')
        || s.contains("--")
        || ["st", "nd", "rd", "th"]
            .iter()
            .any(|suffix| s.ends_with(suffix))
    {
        return None;
    }
    parse_spoken_number(s).map(i64::from)
}

static EXPRESSION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"^",
        r"([a-z]+(?:[ -][a-z]+)?|[0-9]+)",
        r"( (?:plus|minus|times|multiplied by|divided by|[-/]) | *[+*×÷] *)",
        r"([a-z]+(?:[ -][a-z]+)?|[0-9]+)$",
    ))
    .unwrap()
});

fn operation(op: &str) -> Option<&'static str> {
    Some(match op {
        "add" | "plus" | "+" => "plus",
        "minus" | "subtract" | "-" => "minus",
        "times" | "multiplied by" | "*" | "×" | "x" => "times",
        "divided by" | "÷" | "/" => "divided by",
        _ => return None,
    })
}

fn parse(text: &str, prior: Option<&Calculation>) -> Option<(Value, &'static str, i64)> {
    let expression = ["what is ", "what's ", "whats ", "calculate ", "compute "]
        .iter()
        .find_map(|prefix| text.strip_prefix(prefix))
        .unwrap_or(text);
    // Require digits on both sides of a compact hyphen. "Twenty-one"
    // is a number, not an expression.
    static COMPACT: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^([0-9]+) *([x/-]) *([0-9]+)$").unwrap());
    if let Some(c) = COMPACT
        .captures(expression)
        .or_else(|| EXPRESSION.captures(expression))
    {
        return Some((
            Value(number(&c[1])?, 1),
            operation(c[2].trim())?,
            number(&c[3])?,
        ));
    }
    let value = prior?.answer;
    // Speech recognition can render "plus eight" as "+8" or "+ 8".
    if let Some(sign @ ('+' | '-' | '*' | '×' | '÷' | '/')) = text.chars().next() {
        let n = text[sign.len_utf8()..].trim();
        return Some((value, operation(&text[..sign.len_utf8()])?, number(n)?));
    }
    let words = text.split_whitespace().collect::<Vec<_>>();
    let (op, rest) = match words.as_slice() {
        [op @ ("plus" | "minus" | "add" | "subtract" | "times"), rest @ ..] => {
            (operation(op)?, rest)
        }
        ["multiply" | "multiplied", "by", rest @ ..] => ("times", rest),
        ["divide" | "divided", "by", rest @ ..] => ("divided by", rest),
        ["take", "away", rest @ ..] => ("minus", rest),
        ["and", "another", rest @ ..] => ("plus", rest),
        ["double", "it" | "that"] | ["double", "the", "result"] => {
            return Some((value, "times", 2))
        }
        _ => return None,
    };
    let rest = rest.strip_prefix(&["another"]).unwrap_or(rest);
    Some((value, op, number(&rest.join(" "))?))
}

// Any attempt, even an unrelated request, consumes the preceding offer.
pub(super) fn respond(
    slot: &mut Option<Calculation>,
    text: &str,
    idle_secs: u64,
    spoken: bool,
) -> Option<String> {
    let last = slot
        .take()
        .filter(|v| v.at.elapsed() < Duration::from_secs(idle_secs.min(60)));
    if text.len() > 180 {
        return None;
    }
    let clean = text
        .trim()
        .to_ascii_lowercase()
        .replace('’', "'")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    // Some transcribers hyphenate spoken words on either side of an
    // operator. Only word boundaries are affected. Keep numeric signs.
    static HYPHEN: LazyLock<Regex> = LazyLock::new(|| Regex::new("([a-z])-([a-z])").unwrap());
    let clean = HYPHEN.replace_all(&clean, "$1 $2");
    if clean.contains('!')
        && clean
            .as_bytes()
            .windows(2)
            .any(|w| w[0].is_ascii_digit() && w[1] == b'!')
    {
        return None;
    }
    let punctuation = |c: char| matches!(c, ' ' | '?' | '.' | ',' | '!');
    let mut request = clean.trim_end_matches(punctuation);
    for prefix in ["please ", "could you ", "can you ", "now ", "okay "] {
        request = request.strip_prefix(prefix).unwrap_or(request);
    }
    for suffix in [
        " please",
        " say just the number",
        " reply with the number only",
        " just the number",
    ] {
        request = request
            .strip_suffix(suffix)
            .unwrap_or(request)
            .trim_end_matches(punctuation);
    }
    if let Some(v) = &last {
        // The only operation permitted by a request for the working is
        // to restate this exact step. Never treat a similar-sounding verb
        // with this object as an action on the computer.
        let words = request.split_whitespace().collect::<Vec<_>>();
        let heard_working = spoken
            && matches!(
                words.as_slice(),
                ["sew" | "sell", "the", "working" | "workings"]
            );
        if heard_working
            || matches!(
                words.as_slice(),
                [
                    "show" | "repeat" | "explain" | "check" | "verify",
                    "the" | "your",
                    "work" | "working" | "workings" | "steps" | "math" | "calculation"
                ]
            )
            || matches!(
                request,
                "why" | "how" | "are you sure" | "how did you get that"
            )
        {
            let explanation = format!("{} {} {} equals {}.", v.left, v.op, v.right, v.answer);
            *slot = last;
            return Some(explanation);
        }
    }
    let Some((left, op, right)) = parse(request, last.as_ref()) else {
        // A misheard name or unit after an operator is not a number.
        // Do not forward the fragment, invent a value or silently continue
        // with a stale operand. Supply the starting value for a full retry.
        let previous = last?;
        let mut words = request.split_whitespace();
        let operator = matches!(words.next(), Some("plus" | "minus" | "times" | "subtract"))
            || request.starts_with("divide by ")
            || request.starts_with("multiply by ");
        return (operator && words.count() <= 3).then(|| format!(
            "I couldn’t tell which number you meant. Please repeat the calculation starting with {}.",
            previous.answer
        ));
    };
    if op == "divided by" && right == 0 {
        return Some("Division by zero is undefined.".into());
    }
    let Some(answer) = left.apply(op, right) else {
        return Some("That result is too large for my local calculator.".into());
    };
    *slot = Some(Calculation {
        at: BootInstant::now(),
        left,
        op,
        right,
        answer,
    });
    Some(answer.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn answer(slot: &mut Option<Calculation>, text: &str, idle_secs: u64) -> Option<String> {
        respond(slot, text, idle_secs, true)
    }

    #[test]
    fn written_text_is_never_a_sound_alike() {
        let mut last = None;
        answer(&mut last, "2 + 2", 60);
        assert!(respond(&mut last, "Can you sew the working?", 60, false).is_none());
    }

    #[test]
    fn exact_carry_and_explanation() {
        let mut last = None;
        for (text, expected) in [
            (
                "What is twenty plus forty? Reply with the number only.",
                "60",
            ),
            ("Now subtract two.", "58"),
            ("Plus eight.", "66"),
            ("Now divide by three.", "22"),
            ("Can you show the working?", "66 divided by 3 equals 22."),
            ("Subtract twenty-three.", "-1"),
            ("Divide by three.", "-1/3"),
            ("times three", "-1"),
            ("Divide by eight", "-0.125"),
            ("multiply by 8", "-1"),
            (
                "What is twenty-plus forty, reply with the number only.",
                "60",
            ),
            ("What is fifty-eight plus-eight?", "66"),
            ("Can you sew the working?", "58 plus 8 equals 66."),
            ("What’s twenty-one times 4?", "84"),
            ("Double the result.", "168"),
            ("Calculate 81/9", "9"),
            ("2-5", "-3"),
            ("14 × 3", "42"),
            ("+8", "50"),
            ("+ 8", "58"),
            ("7x6", "42"),
            ("7 ÷ 0", "Division by zero is undefined."),
        ] {
            assert_eq!(
                answer(&mut last, text, 60).as_deref(),
                Some(expected),
                "{text}"
            );
        }
        assert!(answer(&mut last, "Plus one", 60).is_none());
    }

    #[test]
    fn uncertain_number_requires_a_fresh_request() {
        for text in [
            "Plus Violet.",
            "Plus -two.",
            "Now divide by 3s.",
            "Times four minutes.",
        ] {
            let mut last = None;
            answer(&mut last, "18 + 4", 60);
            let reply = answer(&mut last, text, 60).unwrap();
            assert!(reply.ends_with("starting with 22."));
            assert!(answer(&mut last, "times three", 60).is_none());
        }
    }

    #[test]
    fn never_guess_at_other_intents_or_older_results() {
        for input in [
            "Add three minutes to my timer",
            "twenty-one",
            "What is 3 + 2!?",
            "No, not 3 times 2",
            "once",
            "2nd plus 4",
            "first plus two",
            "0.5 times 8",
            "I have 20 plus 8 apples",
            "What if I say three times five?",
            "What is the time plus 3?",
            "Set volume to seven times six.",
            "2+3×4",
            "What's 30 degrees Celsius in Fahrenheit?",
            "One plus two. Don't answer.",
        ] {
            let mut last = None;
            assert_eq!(answer(&mut last, "2+6", 60).as_deref(), Some("8"));
            assert!(answer(&mut last, input, 60).is_none(), "{input}");
            assert!(answer(&mut last, "plus four", 60).is_none());
        }
        let mut last = None;
        answer(&mut last, "6 * 4", 60);
        assert!(answer(&mut last, "plus one", 0).is_none());
        assert!(answer(&mut last, "9223372036854775807 plus 1", 60)
            .unwrap()
            .contains("too large"));
        assert!(last.is_none());
    }
}
