//! Source review is separate from the one-use invitation to open a file.
//! A file excerpt requires a delivered local search. A manual edit comes
//! only from this draft. Approval binds the exact content, edit instruction,
//! draft revision, source identity and provider instance.
use orca::boottime::BootInstant;
use std::sync::Arc;
use std::time::Duration;

use orca::brain::BrainProvider;
use orca::files::{expand_tilde_path, FilePreview};
use orca::ipc::{DraftAction, IpcResponse, MAX_DRAFT_BYTES, MAX_DRAFT_LINES};
use orca::types::RuntimeMode;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use super::continuity::{self, Intent, Reference};
use super::{clean_input, DraftStore, Generation, CANCELLED, CHANGED};
use crate::daemon::file_surfaces::{FileOffer, RecentFileSearchContext};
use crate::daemon::state::DaemonState;

const LIST_LIFETIME: Duration = Duration::from_secs(120);
const REVIEW_LIFETIME: Duration = Duration::from_secs(120);
const NEED_LIST: &str = "Find the notes again so I can use a current numbered list.";
const NEED_REVIEW: &str = "This request expired or changed. Review it again before continuing.";
const SOURCE_CHANGED: &str = "The file or list changed. Please find the notes again.";
const UNREADABLE: &str = "I couldn't preview that file safely. Select a plain text note.";
const NO_FILES: &str = "File search is unavailable. You can provide the notes directly.";

#[derive(Default)]
pub(super) struct Sources {
    list: Option<Arc<NoteList>>,
    selecting: Option<Uuid>,
    review: Option<Review>,
    activity: Activity,
}

// Capture the list and revision under the same lock as the correction.
// An intervening edit, new search or another selection wins over a late read.
pub(in crate::daemon) struct PendingSelection {
    list: Arc<NoteList>,
    revision: Uuid,
    id: Uuid,
    item: u8,
    lines: u8,
}

pub(in crate::daemon) enum Followup {
    Reply(String),
    Select(PendingSelection),
    Shorten(Uuid),
    Format(Uuid),
}

struct NoteList {
    revoked: CancellationToken,
    recent: RecentFileSearchContext,
    identities: FileOffer,
    shown: BootInstant,
}

pub(super) struct Review {
    id: Uuid,
    approval: Uuid,
    source: Source,
    excerpt: String,
    lines: u8,
    provider: Arc<dyn BrainProvider>,
    revision: Uuid,
    created: BootInstant,
}

enum Source {
    Note {
        list: Arc<NoteList>,
        item: u8,
        path: String,
        truncated: bool,
    },
    Manual {
        instruction: String,
    },
}

impl Review {
    pub(super) fn item(&self) -> Option<u8> {
        match &self.source {
            Source::Note { item, .. } => Some(*item),
            Source::Manual { .. } => None,
        }
    }

    fn current(&self, token: &str, revision: Uuid) -> bool {
        self.created.elapsed() < REVIEW_LIFETIME
            && !matches!(&self.source, Source::Note { list, .. } if list.revoked.is_cancelled())
            && self.revision == revision
            && Uuid::parse_str(token).ok() == Some(self.approval)
    }

    fn view(&self) -> IpcResponse {
        let remaining = REVIEW_LIFETIME.saturating_sub(self.created.elapsed());
        let (item, path, truncated, edit_instruction) = match &self.source {
            Source::Note {
                item,
                path,
                truncated,
                ..
            } => (Some(*item), Some(path.clone()), *truncated, None),
            Source::Manual { instruction } => (None, None, false, Some(instruction.clone())),
        };
        IpcResponse::DraftPreview {
            origin: self.provider.endpoint_origin(),
            review_id: self.id.to_string(),
            approval: self.approval.to_string(),
            item,
            path,
            truncated,
            edit_instruction,
            excerpt: self.excerpt.clone(),
            provider: self.provider.provider_id().into(),
            model: self.provider.model_id().into(),
            local: self.provider.capabilities().is_local,
            lines: self.lines,
            remaining_ms: remaining.as_millis() as u64,
        }
    }
}

#[derive(Default)]
struct Activity {
    at: Option<BootInstant>,
    opened: Option<usize>,
    read: Option<u8>,
    approved: Option<u8>,
    remote: bool,
    generated: bool,
    revised: bool,
    restored: bool,
    manual: bool,
}

impl Activity {
    fn touch(&mut self) {
        self.at = Some(BootInstant::now());
    }

    fn spoken(&self) -> String {
        let mut lines = Vec::new();
        if let Some(item) = self.opened {
            lines.push(format!("I requested opening result {item}."));
        }
        if let Some(item) = self.read.filter(|item| Some(*item) != self.approved) {
            lines.push(format!("I previewed result {item} locally."));
        }
        if let Some(item) = self.approved {
            let model = if self.remote { "cloud" } else { "local" };
            if self.generated {
                lines.push(format!(
                    "The {model} model drafted from result {item} with your approval."
                ));
            } else {
                lines.push(format!(
                    "I tried the {model} model with result {item}. No new draft was confirmed."
                ));
            }
        } else if self.generated {
            lines.push("I drafted from your notes.".into());
        }
        if self.restored {
            lines.push("I undid the last AI edit.".into());
        } else if self.revised {
            lines.push("I revised it.".into());
        }
        if self.manual {
            lines.push("Your edit is in place.".into());
        }
        if lines.is_empty() {
            return "There’s an unsent draft.".into();
        }
        lines.push("I didn't publish the draft.".into());
        lines.join(" ")
    }

    fn summary(&self, has_draft: bool) -> String {
        let mut log = vec!["For this drafting task,".to_owned()];
        if let Some(item) = self.opened {
            log.push(format!("I asked the desktop to open result {item}."));
        }
        if let Some(item) = self.read {
            log.push(format!("I previewed result {item} on this device."));
        }
        if let Some(item) = self.approved {
            let where_ = if self.remote { "cloud" } else { "local" };
            if self.generated {
                log.push(format!(
                    "The {where_} model drafted from the approved excerpt of result {item}."
                ));
            } else {
                log.push(format!("I tried the {where_} model with the approved excerpt of result {item}. No new draft was confirmed."));
            }
        } else if self.generated {
            log.push("I prepared a draft from the notes you provided.".to_owned());
        }
        if self.revised {
            log.push("I revised the draft.".to_owned());
        }
        if self.restored {
            log.push("I restored the version before the last AI edit.".to_owned());
        }
        if self.manual {
            log.push("Your manual edit is in place.".to_owned());
        }
        if log.len() == 1 {
            return if has_draft {
                "There is an unsent draft. I have no other recent draft activity to report.".into()
            } else {
                "I have no recent draft activity to report.".into()
            };
        }
        log.push("I didn't change the source files or publish a draft.".to_owned());
        log.join(" ")
    }
}

impl Sources {
    pub(super) fn expire(&mut self) {
        if self
            .list
            .as_ref()
            .is_some_and(|l| l.shown.elapsed() >= LIST_LIFETIME)
        {
            self.list = None;
        }
        if self
            .review
            .as_ref()
            .is_some_and(|r| r.created.elapsed() >= REVIEW_LIFETIME)
        {
            self.review = None;
        }
        if self
            .activity
            .at
            .is_some_and(|at| at.elapsed() >= super::EXPIRY)
        {
            self.activity = Activity::default();
        }
    }

    pub(super) fn selecting_note(&self) -> bool {
        self.selecting.is_some()
    }

    pub(super) fn review_id(&self) -> Option<String> {
        self.review.as_ref().map(|r| r.id.to_string())
    }

    pub(super) fn review_edit(&self) -> bool {
        self.review
            .as_ref()
            .is_some_and(|r| matches!(r.source, Source::Manual { .. }))
    }

    pub(super) fn review_ms(&self) -> u64 {
        self.review.as_ref().map_or(0, |r| {
            REVIEW_LIFETIME
                .saturating_sub(r.created.elapsed())
                .as_millis() as u64
        })
    }

    pub(super) fn discard_preview(&mut self) {
        self.selecting = None;
        self.review = None;
    }

    pub(super) fn manual_edit(&mut self) {
        self.activity.touch();
        self.activity.manual = true;
        self.activity.restored = false;
    }

    pub(super) fn restored(&mut self, manual: bool) {
        self.activity.touch();
        self.activity.manual = manual;
        self.activity.restored = true;
    }

    pub(super) fn completed(&mut self, generation: &Generation) {
        let log = &mut self.activity;
        if generation.revision_instruction.is_some() {
            log.revised = true;
        } else {
            if generation.review.is_none() {
                *log = Activity::default();
            }
            log.generated = true;
        }
        log.touch();
        log.manual = false;
        log.restored = false;
    }
}

impl DraftStore {
    fn reserve_selection(&mut self, source: DraftAction) -> Result<PendingSelection, &'static str> {
        self.sources.discard_preview();
        let list = self.sources.list.clone().ok_or(NEED_LIST)?;
        let (item, lines) = match source {
            DraftAction::Select { item, lines } => (item, lines),
            DraftAction::SelectNamed { path, lines } => {
                let mut matches = list
                    .recent
                    .entries
                    .iter()
                    .enumerate()
                    .filter(|(_, entry)| entry.display_path == path);
                let (index, _) = matches.next().ok_or(NEED_LIST)?;
                if matches.next().is_some() {
                    return Err(NEED_LIST);
                }
                ((index + 1) as u8, lines)
            }
            _ => return Err(NEED_LIST),
        };
        if !(1..=MAX_DRAFT_LINES).contains(&lines) {
            return Err("Choose between 1 and 12 lines.");
        }
        let id = Uuid::new_v4();
        self.sources.selecting = Some(id);
        Ok(PendingSelection {
            list,
            revision: self.revision,
            id,
            item,
            lines,
        })
    }

    /// State, not model output, supplies the next step. Give no file name,
    /// path or draft text to the speaker. Do not infer the source from an
    /// activity receipt, which could refer to a different, failed generation.
    fn next_step(&mut self) -> Option<String> {
        if self.pending.strong_count() != 0 {
            return Some("I'm working on an unsent draft. You can stop me.".into());
        }
        if let Some(review) = self.sources.review.as_ref() {
            let destination = if review.provider.capabilities().is_local {
                "the local model"
            } else {
                "the cloud model"
            };
            let subject = match review.item() {
                Some(item) => format!("Result {item} is selected for a draft"),
                None => "An edit to your draft is waiting".to_owned(),
            };
            return Some(format!(
                "{subject}. Review the text in Now before I use {destination}."
            ));
        }
        if self.contents.is_some() {
            self.pointed = Some(BootInstant::now());
            let what = match (self.original_item, self.manual) {
                (_, true) => "Your manual edit is in the unsent draft.".to_owned(),
                (Some(item), false) => {
                    format!("Your unsent draft started from result {item} in the original search.")
                }
                _ => "You have an unsent draft.".to_owned(),
            };
            return Some(format!("{what} Say “read my draft” or open it in Now."));
        }
        self.sources.list.as_ref().map(|list| {
            let count = list.recent.entries.len();
            let label = if count == 1 { "result" } else { "results" };
            format!(
                "I have {count} file {label}. Choose a note by number to preview it for a draft."
            )
        })
    }

    fn retarget(&mut self, intent: Intent, blocked: bool) -> Option<Followup> {
        let review = self.sources.review.as_ref()?;
        let current = review.item();
        let lines = review.lines;
        let other = match &review.source {
            Source::Note { item, list, .. }
                if list.recent.total_count == 2
                    && list.recent.entries.len() == 2
                    && (1..=2).contains(item) =>
            {
                Some(3 - *item)
            }
            _ => None,
        };
        // Reject the OLD approval now, even if the correction is incomplete,
        // cannot be resolved or points to a file which has since disappeared.
        self.sources.discard_preview();
        if blocked || intent == Intent::Decline {
            return Some(Followup::Reply(
                "I discarded the preview. That approval can no longer be used.".into(),
            ));
        }
        let target = match intent {
            Intent::Choose(Reference::Number(item)) => Some(item),
            Intent::Choose(Reference::Other) => other,
            _ => None,
        };
        if let (Some(_), Some(item)) = (current, target) {
            if let Ok(selection) = self.reserve_selection(DraftAction::Select { item, lines }) {
                return Some(Followup::Select(selection));
            }
        }
        Some(Followup::Reply(
            "I discarded the preview. Choose one numbered result for a new draft preview.".into(),
        ))
    }

    pub(super) fn activity_summary(&self) -> Option<(String, String, bool)> {
        let activity = &self.sources.activity;
        (activity.at.is_some() || self.contents.is_some()).then(|| {
            (
                activity.summary(self.contents.is_some()),
                activity.spoken(),
                activity.opened.is_some(),
            )
        })
    }

    pub(super) fn receipt(&self) -> IpcResponse {
        IpcResponse::Ok {
            message: self.sources.activity.summary(self.contents.is_some()),
        }
    }

    pub(super) fn preview(&self) -> Result<IpcResponse, &'static str> {
        self.sources
            .review
            .as_ref()
            .map(Review::view)
            .ok_or(NEED_REVIEW)
    }

    pub(super) fn preview_edit(
        &mut self,
        instruction: &str,
        lines: u8,
        provider: Arc<dyn BrainProvider>,
    ) -> Result<IpcResponse, &'static str> {
        let (text, _) = self.contents.as_ref().ok_or(CHANGED)?;
        let review = Review {
            id: Uuid::new_v4(),
            approval: Uuid::new_v4(),
            source: Source::Manual {
                instruction: instruction.to_owned(),
            },
            excerpt: text.clone(),
            lines,
            provider,
            revision: self.revision,
            created: BootInstant::now(),
        };
        let view = review.view();
        self.sources.selecting = None;
        self.sources.review = Some(review);
        Ok(view)
    }

    pub(super) fn consume_review(&mut self, token: &str) -> Result<Review, &'static str> {
        if !self
            .sources
            .review
            .as_ref()
            .is_some_and(|r| r.current(token, self.revision))
        {
            return Err(NEED_REVIEW);
        }
        self.sources.review.take().ok_or(NEED_REVIEW)
    }

    pub(super) fn approve(
        &mut self,
        token: &str,
        provider: &Arc<dyn BrainProvider>,
    ) -> Result<Generation, &'static str> {
        let review = self.consume_review(token)?;
        if !Arc::ptr_eq(provider, &review.provider) {
            return Err(NEED_REVIEW);
        }
        let mut request = self.prepare(match &review.source {
            Source::Note { .. } => DraftAction::Create {
                source: review.excerpt.clone(),
                lines: review.lines,
            },
            Source::Manual { instruction } => DraftAction::Revise {
                instruction: instruction.clone(),
                lines: Some(review.lines),
            },
        })?;
        request.review = Some(review);
        Ok(request)
    }
}

impl DaemonState {
    pub(in crate::daemon) fn draft_followup(
        &self,
        raw: &str,
        blocked: bool,
        explicit: bool,
    ) -> Option<Followup> {
        let mut store = self.draft_store();
        let recent = store
            .pointed
            .take()
            .is_some_and(|at| at.elapsed() < REVIEW_LIFETIME);
        if explicit
            || (store.contents.is_none()
                && store.sources.review.is_none()
                && store.sources.list.is_none())
        {
            return None;
        }
        let intent = continuity::intent(raw)?;
        match intent {
            Intent::Resume | Intent::Source => {
                if blocked {
                    return None;
                }
                store.next_step().map(Followup::Reply)
            }
            Intent::Format { explicit_draft } => {
                if blocked {
                    return None;
                }
                if (!recent && !explicit_draft)
                    || store.contents.is_none()
                    || store.sources.review.is_some()
                {
                    return Some(Followup::Reply("Open the finished draft first, then ask “use my saved format on the draft.”".into()));
                }
                Some(Followup::Format(store.revision))
            }
            Intent::Shorten => {
                if blocked || !recent || store.contents.is_none() {
                    return None;
                }
                if store.verbatim_fields
                    && !store.manual
                    && store.sources.review.is_none()
                    && store.pending.strong_count() == 0
                {
                    Some(Followup::Shorten(store.revision))
                } else {
                    Some(Followup::Reply("If you mean the unsent draft, say “shorten my draft.” I left it unchanged.".into()))
                }
            }
            correction => store.retarget(correction, blocked),
        }
    }

    pub(crate) fn revoke_note_list(&self) -> bool {
        let mut store = self.draft_store();
        if let Some(list) = store.sources.list.take() {
            list.revoked.cancel();
        }
        store.sources.selecting = None;
        let dismissed = if let Some(review) = store.sources.review.take() {
            if let Source::Note { list, .. } = review.source {
                list.revoked.cancel();
            }
            true
        } else {
            false
        };
        drop(store);
        if dismissed {
            self.ui.publisher.invalidate_draft();
        }
        dismissed
    }

    pub(crate) fn remember_note_list(
        &self,
        recent: &RecentFileSearchContext,
        identities: &FileOffer,
        cancel: &CancellationToken,
    ) {
        let mut store = self.draft_store();
        if cancel.is_cancelled() {
            return;
        }
        store.sources = Sources {
            list: Some(Arc::new(NoteList {
                revoked: CancellationToken::new(),
                recent: recent.clone(),
                identities: identities.clone(),
                shown: BootInstant::now(),
            })),
            ..Sources::default()
        };
    }

    pub(crate) fn record_note_open_request(&self, path: &str) {
        let mut store = self.draft_store();
        if let Some(item) = store.sources.list.as_ref().and_then(|list| {
            list.recent
                .entries
                .iter()
                .position(|e| expand_tilde_path(&e.display_path) == expand_tilde_path(path))
        }) {
            store.sources.activity.opened = Some(item + 1);
            store.sources.activity.touch();
        }
    }

    async fn read_source(
        &self,
        list: Arc<NoteList>,
        item: u8,
    ) -> Result<FilePreview, &'static str> {
        let index = self.storage.file_index.clone().ok_or(NO_FILES)?;
        let embedder = self.active_embedder().cloned();
        tokio::task::spawn_blocking(move || {
            let idx = item.checked_sub(1).ok_or(NEED_LIST)? as usize;
            let entry = list
                .recent
                .entries
                .get(idx)
                .ok_or("That result wasn't on the list.")?;
            let path = expand_tilde_path(&entry.display_path);
            if !list
                .identities
                .matches_list(&list.recent, &index, embedder.as_ref())
            {
                return Err(SOURCE_CHANGED);
            }
            let mut preview = index.preview_path(&path).map_err(|_| UNREADABLE)?;
            if preview.path != path || !list.identities.matches_files(&list.recent, &index) {
                return Err(SOURCE_CHANGED);
            }
            if preview.content.len() > MAX_DRAFT_BYTES {
                let mut end = MAX_DRAFT_BYTES;
                while !preview.content.is_char_boundary(end) {
                    end -= 1;
                }
                preview.content.truncate(end);
                preview.truncated = true;
            }
            preview.content = clean_input(&preview.content)?;
            Ok(preview)
        })
        .await
        .map_err(|_| UNREADABLE)?
    }

    pub(super) async fn select_note(
        &self,
        source: DraftAction,
        expected: Option<&str>,
        cancel: Option<&CancellationToken>,
    ) -> Result<IpcResponse, &'static str> {
        let selection = {
            let mut store = self.draft_store();
            store.check(expected)?;
            store.reserve_selection(source)?
        };
        self.finish_selection(selection, cancel).await
    }

    pub(in crate::daemon) async fn finish_selection(
        &self,
        selection: PendingSelection,
        cancel: Option<&CancellationToken>,
    ) -> Result<IpcResponse, &'static str> {
        let PendingSelection {
            list,
            revision,
            id,
            item,
            lines,
        } = selection;
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(CANCELLED);
        }
        let preview = self.read_source(list.clone(), item).await?;
        let _config = self.config_swap_lock.try_lock().map_err(|_| NEED_REVIEW)?;
        let provider = self.current_brain_provider();
        let cfg = self.config_snapshot();
        if !cfg.files.enabled {
            return Err(NO_FILES);
        }
        if !provider.capabilities().is_local
            && (cfg.runtime.mode == RuntimeMode::Local
                || orca::tool_policy::asks_to_stay_local(&preview.content))
        {
            return Err("Keep this note on this device. Set up a local model and switch to Local.");
        }
        let mut store = self.draft_store();
        if store.revision != revision
            || store.sources.selecting != Some(id)
            || store.pending.strong_count() != 0
            || cancel.is_some_and(CancellationToken::is_cancelled)
            || !store
                .sources
                .list
                .as_ref()
                .is_some_and(|l| Arc::ptr_eq(l, &list))
        {
            return Err(CHANGED);
        }
        let review = Review {
            id: Uuid::new_v4(),
            approval: Uuid::new_v4(),
            source: Source::Note {
                item,
                path: preview.display_path,
                truncated: preview.truncated,
                list,
            },
            excerpt: preview.content,
            lines,
            provider,
            revision,
            created: BootInstant::now(),
        };
        store.sources.activity.read = Some(item);
        store.sources.activity.touch();
        let view = review.view();
        store.sources.selecting = None;
        store.sources.review = Some(review);
        Ok(view)
    }

    pub(super) async fn verify_review_for_generation(
        &self,
        review: &Review,
        cancel: &CancellationToken,
    ) -> Result<(), &'static str> {
        if let Source::Note {
            list,
            item,
            path,
            truncated,
        } = &review.source
        {
            let preview = self.read_source(list.clone(), *item).await?;
            if list.revoked.is_cancelled()
                || preview.content != review.excerpt
                || preview.truncated != *truncated
                || preview.display_path != *path
            {
                return Err(SOURCE_CHANGED);
            }
        }
        let mut store = self.draft_store();
        if cancel.is_cancelled()
            || self.shutdown.is_cancelled()
            || store.revision != review.revision
            || review.created.elapsed() >= REVIEW_LIFETIME
        {
            return Err(CANCELLED);
        }
        let Source::Note { item, .. } = &review.source else {
            return if store.manual
                && store
                    .contents
                    .as_ref()
                    .is_some_and(|(text, _)| *text == review.excerpt)
            {
                Ok(())
            } else {
                Err(CHANGED)
            };
        };
        let log = &mut store.sources.activity;
        log.touch();
        log.approved = Some(*item);
        log.remote = !review.provider.capabilities().is_local;
        log.generated = false;
        log.revised = false;
        Ok(())
    }
}
