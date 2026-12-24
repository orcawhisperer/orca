//! Read-back for explicit local questions. Never use a ranking to alter
//! or remove a fact. Manual search can still show broader suggestions.
use super::schema::{extract_fts_tokens, is_fts_stopword};
use super::{Ledger, LedgerError, MemoryItem, MAX_STORED_MEMORIES};

pub use crate::utterance::personal_subject;

fn wording(raw: &str) -> String {
    raw.split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| match s.to_ascii_lowercase().as_str() {
            "colour" => "color".into(),
            "favourite" | "preferred" => "favorite".into(),
            _ => s.to_lowercase(),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

// For common personal questions check the relationship as well as the
// noun. "My work phone" and "my sister lives in ..." are not answers to
// "Where do I work?" and "Where do I live?".
fn direct_answer(subject: &str, content: &str) -> bool {
    let fact = wording(content);
    let starts = |forms: &[&str]| forms.iter().any(|s| fact.starts_with(s));
    // Require an actual value for this attribute. “My name tag is ...”
    // and “My favorite tea shop is ...” describe different things.
    let defines = |key: &str| {
        fact.strip_prefix(key).is_some_and(|rest| {
            [" is ", " are ", " was ", " s "]
                .iter()
                .any(|form| rest.starts_with(form))
        })
    };
    match subject {
        "where i work" | "who i work for" => starts(&[
            "i work at ",
            "i work for ",
            "i work in ",
            "my employer is ",
            "my workplace is ",
        ]),
        "where i live" => starts(&["i live in ", "i live at ", "my home is in ", "my city is "]),
        "my job" => starts(&[
            "i work as ",
            "my job is ",
            "my occupation is ",
            "my job title is ",
        ]),
        "my preferences" => starts(&[
            "i like ",
            "i love ",
            "i prefer ",
            "i enjoy ",
            "my favorite ",
            "i dislike ",
            "i do not like ",
            "i don t like ",
            "i avoid ",
            "i hate ",
        ]),
        "my name" => defines(subject) || starts(&["i go by ", "call me "]),
        "my code name" | "my codename" => defines("my code name") || defines("my codename"),
        "my first name" | "my last name" | "my full name" | "my nickname" | "my birthday"
        | "my pronouns" | "my hometown" => defines(subject),
        _ if subject.starts_with("my favorite ") => defines(subject),
        _ => supports_answer(subject, content),
    }
}

/// Spoken answers have a higher relevance bar than a list of suggestions
/// the user can inspect silently. A document about a dog's name cannot
/// answer a question about a parrot's name, even if it ranks first.
fn supports_answer(query: &str, content: &str) -> bool {
    let words: Vec<_> = content
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect();
    let normalized = query.to_lowercase();
    if matches!(
        normalized.as_str(),
        "my name"
            | "my first name"
            | "my last name"
            | "my full name"
            | "my nickname"
            | "my birthday"
    ) {
        let personal: Vec<_> = normalized.split_whitespace().collect();
        return words
            .windows(personal.len())
            .any(|w| w == personal.as_slice());
    }
    let tokens = extract_fts_tokens(&normalized);
    let topics: Vec<_> = tokens
        .iter()
        .map(String::as_str)
        .filter(|t| {
            !is_fts_stopword(t)
                && !matches!(
                    *t,
                    "s" | "name" | "named" | "birthday" | "favorite" | "favourite" | "preferred"
                )
        })
        .collect();
    if topics.is_empty() {
        return !normalized.is_empty() && content.to_lowercase().contains(&normalized);
    }
    // Specific attributes and short topics need a subject match. Extra
    // words in longer natural questions should not prevent a lookup.
    let needed = topics.len().min(2);
    topics
        .into_iter()
        .filter(|topic| words.iter().any(|w| w == topic))
        .take(needed)
        .count()
        == needed
}

#[test]
fn direct_answers_do_not_mix_owners_or_topics() {
    for (query, content, expected) in [
        ("where i work", "I work at Linden.", true),
        ("where i work", "My work phone is green.", false),
        ("where i live", "I live in Oak City.", true),
        (
            "where i live",
            "My friend and I live in different cities.",
            false,
        ),
        ("my name", "My sister and I used my name.", false),
        ("my name", "My code name is Violet.", false),
        ("my name", "My name tag is Violet.", false),
        ("my name", "My name’s Robin.", true),
        ("my favorite tea", "My favorite tea shop is in Port.", false),
        ("my pronouns", "My pronouns are they/them.", true),
        ("my favorite color", "My favourite colour is purple.", true),
        (
            "my favorite color",
            "My dog’s favorite color is blue.",
            false,
        ),
        ("my preferences", "I don’t like coffee.", true),
        ("my preferences", "My cat likes cheese.", false),
    ] {
        assert_eq!(
            direct_answer(query, content),
            expected,
            "{query}: {content}"
        );
    }
}

#[test]
fn spoken_matches_require_a_subject_in_common() {
    for (query, fact, expected) in [
        ("my name", "My name is Lapis.", true),
        ("my name", "My dog’s name is Copper.", false),
        ("my birthday", "My aunt's birthday is in April.", false),
        ("my cat's name", "My cat is Mochi.", true),
        ("my cat’s name", "My cat's name is Mochi.", true),
        ("my bird's name", "My cat's name is Mochi.", false),
        ("my favorite park", "My favorite drink is tea.", false),
        ("my favourite park", "I love Central Park.", true),
        ("work phone", "My home phone is blue.", false),
        ("cat", "My car is a Caterham.", false),
        ("C++", "I use C++.", true),
    ] {
        assert_eq!(supports_answer(query, fact), expected, "{query} / {fact}");
    }
}

impl Ledger {
    /// Deliberate read-back for voice or chat. Keep the broader suggestions
    /// in manual search, where people can correct or reject a near match.
    pub fn search_memory_answers(
        &self,
        query: &str,
        limit: usize,
        embedder: Option<&std::sync::Arc<dyn crate::embed::EmbeddingBackend>>,
    ) -> Result<Vec<MemoryItem>, LedgerError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        if personal_subject(query) {
            // At most 200 saved facts. Look across the complete set so
            // pins or unrelated search scores cannot hide a correction.
            let subject = wording(query);
            let mut hits = self.list_memories(MAX_STORED_MEMORIES)?;
            hits.retain(|m| direct_answer(&subject, &m.content));
            hits.sort_by(|a, b| b.updated_ts_utc.cmp(&a.updated_ts_utc));
            hits.truncate(limit);
            return Ok(hits);
        }
        let hits = self.search_requested_memories(query, limit.max(24), embedder)?;
        Ok(hits
            .into_iter()
            .filter(|m| supports_answer(query, &m.content))
            .take(limit)
            .collect())
    }
}
