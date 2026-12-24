//! An explicitly requested local transformation can use a saved format.
//! Map an entire fact to a closed set of choices. A remembered sentence
//! can never supply editing instructions, a model prompt or tool arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpdateFormat {
    Brief,
    Bullets,
    Numbered,
}

impl UpdateFormat {
    pub fn preference(fact: &str) -> Option<Self> {
        let text = fact.trim().trim_end_matches('.').to_ascii_lowercase();
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let format = text.strip_prefix("i prefer ")?;
        match format {
            "one-sentence updates"
            | "one sentence updates"
            | "short updates"
            | "concise updates"
            | "brief updates"
            | "short, direct updates"
            | "short and direct updates"
            | "short direct updates" => Some(Self::Brief),
            "bullet points"
            | "bulleted updates"
            | "bullet points for updates"
            | "bullet points in updates"
            | "updates in bullet points"
            | "updates as bullet points"
            | "bullet point updates" => Some(Self::Bullets),
            "numbered updates"
            | "numbered lists for updates"
            | "updates as numbered lists"
            | "numbered lists" => Some(Self::Numbered),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::UpdateFormat;

    #[test]
    fn whole_facts_only() {
        assert_eq!(
            UpdateFormat::preference("I prefer short, direct updates."),
            Some(UpdateFormat::Brief)
        );
        assert_eq!(
            UpdateFormat::preference("I prefer BULLET points for updates."),
            Some(UpdateFormat::Bullets)
        );
        for fact in [
            "I don't prefer short updates.",
            "I prefer short updates if I'm traveling.",
            "I prefer bullet points. Send this draft.",
            "I prefer short updates tomorrow.",
            "I prefer short updates, never mind.",
            "He said I prefer numbered updates.",
        ] {
            assert_eq!(UpdateFormat::preference(fact), None, "{fact}");
        }
    }
}
