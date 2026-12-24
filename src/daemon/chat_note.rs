//! One deliberately short, local-only note. It is never a model tool,
//! history entry, draft, automatic prompt or saved-memory search result.
use std::{sync::MutexGuard, time::Duration};

use orca::{boottime::BootInstant, router_t0::ChatNoteRequest};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use super::state::DaemonState;

struct Note {
    text: String,
    until: BootInstant,
}

pub(crate) struct ChatSlot {
    // Lets the initiating panel discard a late reply after a reset without
    // writing the note, or an identifier for it, to the shell snapshot.
    revision: Uuid,
    note: Option<Note>,
}

impl Default for ChatSlot {
    fn default() -> Self {
        Self {
            revision: Uuid::new_v4(),
            note: None,
        }
    }
}

impl ChatSlot {
    fn expire(&mut self, now: BootInstant) -> bool {
        if self.note.as_ref().is_some_and(|n| n.until <= now) {
            *self = Self::default();
            true
        } else {
            false
        }
    }

    fn request(
        &mut self,
        request: ChatNoteRequest,
        now: BootInstant,
        seconds: u64,
    ) -> Result<String, &'static str> {
        self.expire(now);
        match request {
            ChatNoteRequest::Keep(text) => {
                if self.note.is_some() {
                    return Err("I kept your existing chat note. Say “Forget my chat note” before adding another.");
                }
                if seconds == 0 {
                    return Err("Chat notes are off because the conversation lifetime is zero.");
                }
                if text.chars().any(super::draft::unsafe_character) {
                    return Err("Remove formatting controls from the chat note.");
                }
                let ttl = seconds.min(120);
                self.note = Some(Note {
                    text,
                    until: now + Duration::from_secs(ttl),
                });
                let duration = if ttl == 120 {
                    "two minutes".into()
                } else {
                    format!("{ttl} seconds")
                };
                Ok(format!("I’ll keep that on this device for up to {duration}. Say “Read my chat note” to hear it."))
            }
            ChatNoteRequest::Forget => {
                if self.note.is_none() {
                    return Ok("There’s no active chat note.".into());
                }
                *self = Self::default();
                Ok("I cleared the temporary chat note.".into())
            }
            ChatNoteRequest::Read | ChatNoteRequest::Subject(_) => {
                let Some(note) = &self.note else {
                    return Ok("There’s no active chat note.".into());
                };
                // Access by subject requires an exact statement. A wrong
                // guess must not reveal a different fact or search the disk.
                if let ChatNoteRequest::Subject(subject) = request {
                    if !note
                        .text
                        .to_ascii_lowercase()
                        .starts_with(&format!("{subject} is "))
                    {
                        return Ok("I couldn’t match that to your chat note.".into());
                    }
                }
                Ok(format!("Your chat note says “{}”", note.text))
            }
        }
    }
}

impl DaemonState {
    fn chat_slot(&self) -> MutexGuard<'_, ChatSlot> {
        self.brain
            .chat_note
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn clear_chat_note(&self) {
        *self.chat_slot() = ChatSlot::default();
    }

    pub(super) fn expire_chat_note(&self) {
        if self.chat_slot().expire(BootInstant::now()) {
            self.ui.publisher.invalidate_draft();
        }
    }

    pub(super) fn chat_status(&self) -> (String, u64) {
        let mut slot = self.chat_slot();
        let now = BootInstant::now();
        slot.expire(now);
        let ms = slot.note.as_ref().map_or(0, |note| {
            note.until.saturating_duration_since(now).as_millis() as u64
        });
        (slot.revision.to_string(), ms)
    }

    pub(super) fn chat_note(
        &self,
        request: ChatNoteRequest,
        seconds: u64,
        cancel: &CancellationToken,
    ) -> Result<String, &'static str> {
        let _config = self
            .config_swap_lock
            .try_lock()
            .map_err(|_| "Configuration is changing. Try again.")?;
        let mut slot = self.chat_slot();
        if cancel.is_cancelled() || self.shutdown.is_cancelled() {
            return Err("Cancelled.");
        }
        let answer = slot.request(request, BootInstant::now(), seconds);
        drop(slot);
        self.ui.publisher.invalidate_draft();
        answer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ChatNoteRequest::*;

    #[test]
    fn reading_never_renews_or_replaces_a_note() {
        let mut slot = ChatSlot::default();
        let now = BootInstant::now();
        let keep = || Keep("My label is Violet.".into());
        assert!(slot.request(keep(), now, 0).is_err());
        slot.request(keep(), now, 7200).unwrap();
        let revision = slot.revision;
        assert!(slot.request(Keep("Red".into()), now, 20).is_err());
        assert!(!slot
            .request(Subject("my name".into()), now, 20)
            .unwrap()
            .contains("Violet"));
        let later = now + Duration::from_secs(119);
        assert!(slot.request(Read, later, 7200).unwrap().contains("Violet"));
        assert!(!slot
            .request(Read, later + Duration::from_secs(1), 7200)
            .unwrap()
            .contains("Violet"));
        assert_ne!(slot.revision, revision);
    }
}
