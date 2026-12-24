//! Explicit formatting from one unambiguous stored preference. This path
//! never calls a provider or copies memory text into a draft or a receipt.
use orca::ipc::{DraftAction, IpcResponse, MAX_DRAFT_BYTES};
use orca::ledger::MAX_STORED_MEMORIES;
use orca::memory::UpdateFormat;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use super::{DaemonState, CANCELLED, CHANGED, CONDENSE};

const MISSING: &str = "I couldn't find a saved update format. Try “Remember that I prefer bulleted updates.” You can also choose short or numbered updates.";
const CONFLICT: &str = "Your saved update formats disagree. Keep one format in Memories and ask again. I left the draft unchanged.";
const MANUAL: &str =
    "I kept your edits. Saved formatting is available on a generated draft before manual editing.";
const UNAVAILABLE: &str = "I couldn't check your update format. I left the draft unchanged.";

impl DaemonState {
    pub(in crate::daemon) async fn format_from_memory(
        &self,
        revision: Uuid,
        cancel: &CancellationToken,
    ) -> Result<IpcResponse, &'static str> {
        if cancel.is_cancelled() {
            return Err(CANCELLED);
        }
        let ledger = self.storage.ledger.clone();
        // Only the three-valued format crosses the worker boundary, and only
        // for this request. Re-read on the next use after a change or deletion.
        let choice = tokio::task::spawn_blocking(move || {
            let mut choice = None;
            for item in ledger
                .list_memories(MAX_STORED_MEMORIES)
                .map_err(|_| UNAVAILABLE)?
            {
                if let Some(format) = UpdateFormat::preference(&item.content) {
                    if choice.is_some_and(|previous| previous != format) {
                        return Err(CONFLICT);
                    }
                    choice = Some(format);
                }
            }
            choice.ok_or(MISSING)
        })
        .await
        .map_err(|_| UNAVAILABLE)?;
        let reply = |message: &str| {
            Ok(IpcResponse::Ok {
                message: message.to_owned(),
            })
        };
        let format = match choice {
            Ok(format) => format,
            Err(message) => return reply(message),
        };
        let mut store = self.draft_store();
        if cancel.is_cancelled() || self.shutdown.is_cancelled() {
            return Err(CANCELLED);
        }
        if store.revision != revision
            || store.sources.review_id().is_some()
            || store.pending.strong_count() != 0
            || store.sources.selecting_note()
        {
            return Err(CHANGED);
        }
        if store.manual {
            return reply(MANUAL);
        }
        let (text, _) = store.contents.as_ref().ok_or(CHANGED)?;
        let label = match format {
            UpdateFormat::Brief => {
                if !store.verbatim_fields {
                    return reply("I can't safely shorten this version on the device. You can review it in Now. I left it unchanged.");
                }
                let generation = store.prepare(DraftAction::Revise {
                    instruction: CONDENSE.into(),
                    lines: Some(1),
                })?;
                store.rejoin(&generation, cancel)?;
                "short updates"
            }
            UpdateFormat::Bullets | UpdateFormat::Numbered => {
                let Some(formatted) = outline(format, text) else {
                    return reply("I need separate, unnumbered lines to apply that format. I left the draft unchanged.");
                };
                let edit = store.prepare(DraftAction::Revise {
                    instruction: "Format the lines as a list.".into(),
                    lines: None,
                })?;
                if cancel.is_cancelled() {
                    return Err(CANCELLED);
                }
                store.publish(formatted, &edit);
                if format == UpdateFormat::Bullets {
                    "bullet points"
                } else {
                    "numbered lines"
                }
            }
        };
        reply(&format!("I used your saved preference for {label} on this device. You can undo that draft edit."))
    }
}

fn outline(format: UpdateFormat, text: &str) -> Option<String> {
    let mut result = String::new();
    for (index, line) in text.lines().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.is_empty()
            || trimmed.starts_with(['-', '*', '•'])
            || trimmed
                .trim_start_matches(|c: char| c.is_ascii_digit())
                .starts_with(". ")
            || trimmed
                .trim_start_matches(|c: char| c.is_ascii_digit())
                .starts_with(") ")
        {
            return None;
        }
        if index > 0 {
            result.push('\n');
        }
        match format {
            UpdateFormat::Bullets => result.push_str("• "),
            UpdateFormat::Numbered => result.push_str(&format!("{}. ", index + 1)),
            UpdateFormat::Brief => return None,
        }
        result.push_str(line);
    }
    (result.len() <= MAX_DRAFT_BYTES && result.contains('\n')).then_some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn formatting_keeps_every_line() {
        let text = "No order yet.\nRen might confirm by Tuesday.";
        let bullets = outline(UpdateFormat::Bullets, text).unwrap();
        assert_eq!(bullets, "• No order yet.\n• Ren might confirm by Tuesday.");
        assert_eq!(
            outline(UpdateFormat::Numbered, text).unwrap(),
            "1. No order yet.\n2. Ren might confirm by Tuesday."
        );
        for value in [
            "One line",
            "1. First\nSecond",
            "• First\n• Second",
            "One\n\nTwo",
            &bullets,
        ] {
            assert!(outline(UpdateFormat::Bullets, value).is_none());
        }
    }
}
