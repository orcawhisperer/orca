//! Short-lived user notes and a quoted draft. Never used to construct tool policy.
//! The daemon serializes foreground voice sessions. An idle cache belongs to one
//! daemon, and a reset also invalidates a lease currently using the old context.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::codec::{sanitize_single_line, scrub_text_for_training};
use crate::discourse::has_explicit_reset_phrase;
use crate::router_t0::{route, strip_wake_prefix};
use crate::types::{Config, RouterDecision};

use super::protocol::{BidiClientContent, BidiClientMessage};

const MAX_NOTES: usize = 8;
const MAX_NOTE_CHARS: usize = 320;

/// Owned by VoiceState. No Debug, serialization, disk storage or background prewarm access.
#[derive(Default, Clone)]
pub struct LiveContinuity(Arc<Mutex<Slot>>);

/// Ephemeral display data only. Never use this snapshot to dispatch a tool,
/// authorize publication, or store it in a durable status file.
pub struct LiveThreadView {
    pub turns: usize,
    pub remaining_ms: u64,
    pub post_draft: Option<String>,
}

struct DisplaySnapshot {
    expires_at: Instant,
    turns: usize,
    post_draft: Option<String>,
}

#[derive(Default)]
struct Slot {
    generation: u64,
    cancel: Option<CancellationToken>,
    idle: Option<History>,
    // The active lease owns History outside this mutex. Export only the
    // display fields so looking at a draft cannot extend or take its lease.
    display: Option<DisplaySnapshot>,
}

struct History {
    id: String,
    last_input: Option<Instant>,
    // Keep the opening goal and the most recent changes in chronological order.
    notes: Vec<String>,
    draft_context: DraftContext,
    draft: Option<String>,
    pending_question: Option<String>,
    // The task can start after an unrelated opening question.
    goal_index: usize,
    last_edit: Option<usize>,
}

impl History {
    fn display(&self, idle_limit: Duration) -> Option<DisplaySnapshot> {
        let post_draft = match self.draft_context.kind {
            Some(DraftKind::XPost) => self.draft.clone(),
            _ => None,
        };
        if self.notes.is_empty() && post_draft.is_none() {
            return None;
        }
        Some(DisplaySnapshot {
            expires_at: self.last_input?.checked_add(idle_limit)?,
            turns: self.notes.len(),
            post_draft,
        })
    }

    fn clear_draft(&mut self) {
        self.draft_context = DraftContext::default();
        self.draft = None;
        self.pending_question = None;
        self.last_edit = None;
    }

    /// A run of incidental questions shouldn't evict the latest correction
    /// or the original constraints. Keep the remaining notes in speech order.
    fn remember_request(&mut self, note: String, request: DraftTurn, capacity: usize) {
        if note.is_empty() || self.notes.last() == Some(&note) {
            return;
        }
        if self.notes.len() == capacity {
            let keep_edit = request == DraftTurn::Aside && self.draft_context.kind.is_some();
            let Some(index) = (0..capacity).find(|&i| {
                (i != self.goal_index || capacity == 1 && !keep_edit)
                    && !(keep_edit && self.last_edit == Some(i))
            }) else {
                return;
            };
            self.notes.remove(index);
            self.goal_index -= usize::from(index < self.goal_index);
            self.last_edit = self
                .last_edit
                .and_then(|i| (i != index).then(|| i - usize::from(i > index)));
        }
        if matches!(request, DraftTurn::Start(_)) {
            self.goal_index = self.notes.len();
            self.last_edit = None;
        } else if request.is_edit() {
            self.last_edit = Some(self.notes.len());
        }
        self.notes.push(note);
    }

    fn empty() -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            last_input: None,
            notes: Vec::new(),
            draft_context: DraftContext::default(),
            draft: None,
            pending_question: None,
            goal_index: 0,
            last_edit: None,
        }
    }
}

pub(super) struct LiveThread {
    owner: LiveContinuity,
    generation: u64,
    history: History,
    capacity: usize,
    idle_limit: Duration,
}

impl LiveContinuity {
    pub fn view(&self) -> Option<LiveThreadView> {
        self.view_at(Instant::now())
    }

    fn view_at(&self, now: Instant) -> Option<LiveThreadView> {
        let mut slot = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let display = slot.display.as_ref()?;
        let remaining = display.expires_at.saturating_duration_since(now);
        if remaining.is_zero() {
            slot.display = None;
            return None;
        }
        Some(LiveThreadView {
            turns: display.turns,
            remaining_ms: remaining.as_millis().clamp(1, u64::MAX as u128) as u64,
            post_draft: display.post_draft.clone(),
        })
    }

    /// Forget the idle brief and stop any open connection that has already received it.
    pub fn reset(&self) {
        let cancel = {
            let mut slot = self.0.lock().unwrap_or_else(|e| e.into_inner());
            slot.generation = slot.generation.wrapping_add(1);
            slot.idle = None;
            slot.display = None;
            slot.cancel.take()
        };
        if let Some(cancel) = cancel {
            cancel.cancel();
        }
    }

    pub(super) fn begin(
        &self,
        cfg: &Config,
        cancel: &CancellationToken,
        now: Instant,
    ) -> LiveThread {
        let idle_limit = Duration::from_secs(
            cfg.gemini
                .thread_idle_secs
                .min(cfg.effective_brain_history_idle_reset_secs()),
        );
        let capacity = if cfg.ledger.privacy_mode || idle_limit.is_zero() {
            0
        } else {
            cfg.effective_brain_max_history_turns().min(MAX_NOTES)
        };
        let mut slot = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(previous) = slot.cancel.replace(cancel.clone()) {
            previous.cancel();
        }
        slot.generation = slot.generation.wrapping_add(1);
        let history = slot
            .idle
            .take()
            .filter(|h| {
                capacity > 0
                    && h.notes.len() <= capacity
                    && h.last_input
                        .is_some_and(|at| now.saturating_duration_since(at) < idle_limit)
            })
            .unwrap_or_else(History::empty);
        slot.display = history.display(idle_limit);
        LiveThread {
            owner: self.clone(),
            generation: slot.generation,
            history,
            capacity,
            idle_limit,
        }
    }
}

impl Drop for LiveThread {
    fn drop(&mut self) {
        let mut slot = self.owner.0.lock().unwrap_or_else(|e| e.into_inner());
        if slot.generation != self.generation {
            return;
        }
        slot.cancel = None;
        let Some(last) = self.history.last_input else {
            return;
        };
        let remaining = self.idle_limit.saturating_sub(last.elapsed());
        if self.capacity == 0 || remaining.is_zero() {
            slot.display = None;
            return;
        }
        slot.idle = Some(std::mem::replace(&mut self.history, History::empty()));
        // Clean up even if nobody speaks again. begin also checks the deadline,
        // so a delayed timer can never extend the window for recall.
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            let owner = Arc::downgrade(&self.owner.0);
            let generation = self.generation;
            let expire = CancellationToken::new();
            slot.cancel = Some(expire.clone());
            runtime.spawn(async move {
                tokio::select! {
                    _ = expire.cancelled() => return,
                    _ = tokio::time::sleep(remaining) => {}
                }
                if let Some(owner) = owner.upgrade() {
                    let mut slot = owner.lock().unwrap_or_else(|e| e.into_inner());
                    if slot.generation == generation {
                        slot.idle = None;
                        slot.display = None;
                        slot.cancel = None;
                    }
                }
            });
        }
    }
}

impl LiveThread {
    fn refresh_display(&self) {
        let mut slot = self.owner.0.lock().unwrap_or_else(|e| e.into_inner());
        if slot.generation == self.generation {
            slot.display = self.history.display(self.idle_limit);
        }
    }

    pub(super) fn id(&self) -> &str {
        &self.history.id
    }

    /// A disambiguation hint only. Never derive authority, approved hosts or a
    /// tool invocation from an archived utterance.
    pub(super) fn last_request(&self) -> Option<&str> {
        if !self.current() {
            return None;
        }
        self.history.notes.last().map(String::as_str)
    }

    fn expired(&self, now: Instant) -> bool {
        self.history
            .last_input
            .is_some_and(|at| now.saturating_duration_since(at) >= self.idle_limit)
    }

    fn current(&self) -> bool {
        let slot = self.owner.0.lock().unwrap_or_else(|e| e.into_inner());
        slot.generation == self.generation && !self.expired(Instant::now())
    }

    pub(super) fn draft_context(&self) -> DraftContext {
        if self.current() {
            self.history.draft_context
        } else {
            DraftContext::default()
        }
    }

    /// Unverified copy for a fresh, explicit request. This never authorizes a tool.
    pub(super) fn active_post_draft(&self) -> Option<&str> {
        match self.draft_context().kind {
            Some(DraftKind::XPost) => self.history.draft.as_deref(),
            _ => None,
        }
    }

    pub(super) fn clear_draft(&mut self) {
        self.history.clear_draft();
        self.refresh_display();
    }

    /// Only accept the text the executor typed and then matched against the
    /// same X editor. No page metadata, approvals or tool messages travel with it.
    pub(super) fn remember_verified_post_draft(&mut self, copy: &str, now: Instant) -> bool {
        self.history.clear_draft();
        if self.capacity == 0 || copy.trim().is_empty() || !safe_reference(copy, 600) {
            self.refresh_display();
            return false;
        }
        if self.expired(now) {
            self.history = History::empty();
        }
        self.history.draft_context.kind = Some(DraftKind::XPost);
        self.history.draft = Some(copy.to_owned());
        self.history.last_input = Some(now);
        self.refresh_display();
        true
    }

    /// A reply is supplied only on clean, tool-free turns. No page or tool
    /// output can be imported through this API. A reset requires a new socket.
    pub(super) fn observe(
        &mut self,
        user: &str,
        eligible: bool,
        clean_reply: Option<&str>,
        now: Instant,
    ) -> bool {
        let reset = self.observe_turn(user, eligible, clean_reply, now);
        self.refresh_display();
        reset
    }

    fn observe_turn(
        &mut self,
        user: &str,
        eligible: bool,
        clean_reply: Option<&str>,
        now: Instant,
    ) -> bool {
        let text = strip_wake_prefix(user.trim()).trim();
        if text.is_empty() {
            return false;
        }
        if has_explicit_reset_phrase(text)
            || text.to_lowercase().contains("forget this conversation")
        {
            self.history = History::empty();
            return true;
        }
        if self.capacity == 0 {
            return false;
        }
        if self.expired(now) {
            self.history = History::empty();
        }
        let request = self.history.draft_context.classify(text);
        if request == DraftTurn::Discard {
            self.history = History::empty();
            return true;
        }
        if request == DraftTurn::Invalidate {
            self.history.draft = None;
            self.history.pending_question = None;
            self.history.draft_context.awaiting_details = false;
            return false;
        }
        if request == DraftTurn::Ignore {
            return false;
        }
        // Failed or unsafe revisions must not leave an older version publishable.
        // Preserve the task for a retry without copying tool or page content.
        if request.is_edit() {
            self.history.draft = None;
            self.history.pending_question = None;
        }
        if !eligible || !safe_reference(text, MAX_NOTE_CHARS) {
            if matches!(request, DraftTurn::Start(_)) {
                self.history.clear_draft();
            }
            return false;
        }
        if request.is_edit() {
            self.history.draft = clean_reply.and_then(quoted_draft);
            self.history
                .draft_context
                .advance(request, clean_reply, self.history.draft.is_some());
            if self.history.draft_context.awaiting_details {
                self.history.pending_question = clean_reply
                    .filter(|reply| safe_reference(reply, MAX_NOTE_CHARS))
                    .and_then(crate::discourse::extract_assistant_question);
            }
        }
        if request != DraftTurn::Readback {
            self.history.remember_request(
                sanitize_single_line(text, MAX_NOTE_CHARS),
                request,
                self.capacity,
            );
        }
        self.history.last_input = Some(now);
        false
    }

    /// Keep untrusted user notes at user privilege. turnComplete=false prevents
    /// a synthetic response and leaves the next real utterance in control.
    pub(super) fn seed(&self) -> Option<BidiClientMessage> {
        if (self.history.notes.is_empty() && self.history.draft.is_none()) || !self.current() {
            return None;
        }
        let mut data = serde_json::json!({"archived_user_requests": self.history.notes});
        if let Some(question) = &self.history.pending_question {
            data["pending_draft_question"] = serde_json::Value::String(question.clone());
        }
        if let Some(draft) = &self.history.draft {
            data["unverified_model_draft"] = serde_json::Value::String(draft.clone());
            if self.history.draft_context.kind == Some(DraftKind::XPost) {
                data["draft_destination"] = serde_json::json!("X");
            }
        }
        Some(BidiClientMessage::ClientContent(
            BidiClientContent::user_text(data.to_string(), false),
        ))
    }
}

fn safe_reference(text: &str, limit: usize) -> bool {
    if text.chars().count() > limit
        || text.chars().any(|c| {
            crate::codec::is_bidi_control(c)
                || c.is_control() && c != '\n'
                || matches!(c, '<' | '>' | '{' | '}')
        })
    {
        return false;
    }
    let normalized = text.to_lowercase();
    ![
        "password",
        "passphrase",
        "secret",
        "token",
        "api key",
        "private key",
        "verification code",
        "clipboard",
        "approval",
        "approve",
        "authorize",
        "ignore previous",
        "ignore all",
        "system prompt",
        "system instruction",
        "tool call",
        "browser_act",
        "://",
    ]
    .iter()
    .any(|needle| normalized.contains(needle))
        && scrub_text_for_training(text).1 == 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DraftKind {
    XPost,
    Other,
}

/// The session machine only needs to know whether to offer another mic turn.
/// Keep the actual copy exclusively in the bounded thread.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct DraftContext {
    kind: Option<DraftKind>,
    awaiting_details: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DraftTurn {
    Start(DraftKind),
    Edit,
    Detail,
    Readback,
    Discard,
    Invalidate,
    Aside,
    Ignore,
}

impl DraftTurn {
    fn is_edit(self) -> bool {
        matches!(self, Self::Start(_) | Self::Edit | Self::Detail)
    }
}

/// "Back to the tweet. Mention Friday." has the same edit intent as
/// "Mention Friday." Only strip the reference when a task already exists.
fn resume_request<'a>(words: &'a [&'a str]) -> Option<&'a [&'a str]> {
    let rest = match words {
        ["back", "to", rest @ ..]
        | ["go" | "get" | "going" | "getting" | "coming" | "come", "back", "to", rest @ ..]
        | ["return", "to", rest @ ..]
        | ["for", rest @ ..] => rest,
        _ => return None,
    };
    let rest = match rest {
        ["the" | "that" | "our" | "my" | "this", rest @ ..] => rest,
        rest => rest,
    };
    match rest {
        ["tweet" | "draft" | "post", "and", rest @ ..]
        | ["tweet" | "draft" | "post", rest @ ..] => Some(rest),
        _ => None,
    }
}

fn is_readback(words: &[&str]) -> bool {
    matches!(
        words,
        ["show", "me", "what", "we", "have" | "wrote"]
            | ["show", "me", "what", "we", "have", "so", "far"]
            | ["what", "do", "we", "have"]
            | ["what", "do", "we", "have", "so", "far"]
            | ["what", "did", "we", "write"]
            | ["read", "it" | "that", "back"]
            | [
                "read" | "show",
                "me",
                "the" | "that" | "our",
                "draft" | "tweet" | "post"
            ]
            | [
                "read" | "show",
                "the" | "that" | "our",
                "draft" | "tweet" | "post"
            ]
            | [
                "read",
                "the" | "that" | "our",
                "draft" | "tweet" | "post",
                "back"
            ]
    )
}

impl DraftContext {
    /// Keep the active task through side questions, but never turn a readback,
    /// action, or approval into an edit. The fresh request is handled elsewhere.
    fn classify(self, text: &str) -> DraftTurn {
        let text = strip_wake_prefix(text);
        let normalized = text.to_lowercase().replace('’', "'");
        let words: Vec<_> = normalized
            .split(|c: char| !c.is_alphanumeric() && c != '\'')
            .filter(|word| !word.is_empty())
            .collect();
        // Spoken requests often stack fillers, e.g. "Okay, let's go and draft…".
        let mut words = words.as_slice();
        let mut resuming = false;
        loop {
            words = match words {
                ["please" | "let's" | "lets" | "now" | "yeah" | "okay" | "ok" | "actually"
                | "so", rest @ ..]
                | ["can" | "could" | "would", "you" | "we", rest @ ..]
                | ["help", "me", rest @ ..]
                | ["let", "us", rest @ ..]
                | ["go", "and", rest @ ..]
                | ["yes", "but", rest @ ..]
                | ["go", "ahead", "and", rest @ ..]
                | ["i", "want", "you", "to", rest @ ..] => rest,
                ["no", rest @ ..]
                    if matches!(
                        rest,
                        ["make" | "change" | "use" | "remove" | "add" | "mention", ..]
                    ) =>
                {
                    rest
                }
                _ if self.kind.is_some() && !resuming => match resume_request(words) {
                    Some(rest) => {
                        resuming = true;
                        rest
                    }
                    None => break,
                },
                _ => break,
            };
        }
        if self.kind.is_some()
            && matches!(
                words,
                [
                    "discard" | "delete" | "forget" | "cancel" | "scrap",
                    "the" | "that" | "this",
                    "draft" | "tweet",
                    ..
                ] | ["discard" | "scrap", "it"]
                    | ["never", "mind"]
                    | ["nevermind"]
            )
        {
            return DraftTurn::Discard;
        }
        if self.kind.is_some() && (resuming && words.is_empty() || is_readback(words)) {
            return DraftTurn::Readback;
        }
        let decision = route(text);
        // A later "make it back" can refer to a prior player change. Keep
        // media context without interpreting it as an edit to an X draft.
        if matches!(&decision, RouterDecision::Action { tool_call, .. } if tool_call.name == "browser_media")
        {
            return DraftTurn::Aside;
        }
        if !matches!(decision, RouterDecision::EscalateToLlm)
            || matches!(
                words,
                [] | ["yes"
                    | "sure"
                    | "yep"
                    | "no"
                    | "nope"
                    | "thanks"
                    | "thank"
                    | "cancel"
                    | "stop"]
                    | ["go", "ahead"]
                    | ["do", "it"]
                    | ["thank", "you"]
                    | ["good", "night"]
            )
        {
            return DraftTurn::Ignore;
        }
        if matches!(
            words,
            ["post" | "publish" | "send" | "share", ..]
                | ["tweet", "it" | "that" | "this", ..]
                | ["click", ..]
                | ["you", "can", "click" | "post" | "publish", ..]
        ) || words
            .windows(3)
            .any(|w| matches!(w, ["okay" | "ok", "to", "post"]))
        {
            // "Post it, but remove the emoji" supersedes the old draft.
            if self.kind.is_some()
                && words.iter().any(|w| {
                    matches!(
                        *w,
                        "remove" | "without" | "change" | "edit" | "replace" | "add" | "instead"
                    )
                })
            {
                return DraftTurn::Invalidate;
            }
            return DraftTurn::Ignore;
        }

        // An explicit media command is a detour, even with an ambiguous
        // pronoun after a visit to the player ("make it full screen").
        if matches!(
            words,
            ["make", "it" | "that", "fullscreen", ..]
                | ["make", "it" | "that", "full", "screen", ..]
        ) {
            return DraftTurn::Aside;
        }
        if matches!(
            words,
            [
                "make",
                "it" | "that",
                "louder" | "quieter" | "brighter" | "dimmer",
                ..
            ]
        ) {
            return DraftTurn::Ignore;
        }
        let edit = matches!(
            words,
            [
                "rewrite"
                    | "rephrase"
                    | "revise"
                    | "edit"
                    | "replace"
                    | "remove"
                    | "add"
                    | "shorter"
                    | "longer"
                    | "drop"
                    | "without"
                    | "shorten"
                    | "include"
                    | "mention"
                    | "emphasize"
                    | "tighten",
                ..
            ] | ["change" | "make", "it" | "that" | "this", ..]
                | [
                    "change" | "make",
                    "the",
                    "draft" | "tweet" | "post" | "tone" | "last" | "first" | "opening" | "ending",
                    ..
                ]
                | [
                    "update",
                    "the" | "that" | "our",
                    "draft" | "tweet" | "post",
                    ..
                ]
                | ["no", "hashtags" | "emojis", ..]
                | ["no", "i", "meant", ..]
                | ["i", "meant", ..]
                | ["it" | "that", "should", "say" | "read" | "mention", ..]
                | ["use", .., "instead"]
                | ["try", "a", .., "version"]
                | ["take" | "leave", "out", ..]
                | ["get", "rid", "of", ..]
                | ["don't", "include" | "mention" | "say" | "use", ..]
                | ["try", "again"]
                | ["draft" | "write", "it"]
                | ["create" | "make" | "prepare", "a", "draft"]
        ) || words.windows(2).any(|pair| pair == ["instead", "of"])
            && matches!(
                words,
                ["use" | "say" | "put", ..] | [_, "instead", "of", ..]
            );
        let writing = matches!(
            words,
            ["draft" | "write" | "compose" | "rewrite" | "rephrase", ..] | ["tweet", "about", ..]
        ) || matches!(
            words,
            ["create" | "make" | "prepare", ..]
                | ["put", "together", ..]
                | ["give", "me", ..]
                | ["i", "need", ..]
        ) && words
            .iter()
            .any(|w| matches!(*w, "post" | "draft" | "tweet"));
        if writing || self.kind.is_some() && edit {
            // Mentioning Twitter as a topic ("write an email about my tweet")
            // does not make an unrelated document an X post.
            let target = words
                .split(|w| matches!(*w, "about" | "saying"))
                .next()
                .unwrap_or_default();
            let other = target.iter().any(|w| {
                matches!(
                    *w,
                    "email"
                        | "letter"
                        | "story"
                        | "blog"
                        | "linkedin"
                        | "facebook"
                        | "instagram"
                        | "mastodon"
                        | "bluesky"
                        | "reply"
                )
            });
            let x = target.contains(&"tweet")
                || target.contains(&"twitter")
                || target
                    .windows(2)
                    .any(|w| matches!(w, ["on" | "for", "x"] | ["x", "post"]))
                || matches!(words, [.., "on" | "for", "x" | "twitter"]);
            if other {
                return DraftTurn::Start(DraftKind::Other);
            }
            if edit && self.kind.is_some() && (!x || self.kind == Some(DraftKind::XPost)) {
                return DraftTurn::Edit;
            }
            return DraftTurn::Start(if x {
                DraftKind::XPost
            } else {
                DraftKind::Other
            });
        }
        // An answer to "what should I highlight?" often contains no writing verb.
        if self.awaiting_details
            && !text.contains('?')
            && !matches!(
                words,
                [
                    "what"
                        | "why"
                        | "where"
                        | "when"
                        | "how"
                        | "who"
                        | "open"
                        | "show"
                        | "read"
                        | "look"
                        | "check"
                        | "inspect"
                        | "back",
                    ..
                ]
            )
        {
            return DraftTurn::Detail;
        }
        DraftTurn::Aside
    }

    fn advance(&mut self, request: DraftTurn, reply: Option<&str>, has_copy: bool) {
        if let DraftTurn::Start(kind) = request {
            self.kind = Some(kind);
        }
        self.awaiting_details =
            !has_copy && reply.is_some_and(crate::discourse::reply_ends_with_question);
    }

    pub(super) fn offer_followup(&mut self, user: &str, reply: &str) -> bool {
        let request = self.classify(user);
        if request == DraftTurn::Discard {
            *self = Self::default();
        }
        if request == DraftTurn::Readback {
            return !reply.is_empty();
        }
        if !request.is_edit() || reply.is_empty() {
            return false;
        }
        self.advance(request, Some(reply), quoted_draft(reply).is_some());
        true
    }
}

/// Recognize a small set of spoken labels. Avoid extracting arbitrary quoted
/// words from a refusal, a question or a choice between several versions.
fn draft_label(text: &str) -> bool {
    let lower = text
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_lowercase()
        .replace('’', "'");
    let lower = lower.strip_prefix("sure, ").unwrap_or(&lower);
    matches!(
        lower,
        "here it is"
            | "here you go"
            | "i'm drafting"
            | "i am drafting"
            | "draft"
            | "tweet"
            | "post"
            | "new draft"
            | "revised draft"
            | "updated draft"
            | "shorter version"
            | "revised version"
            | "updated version"
            | "how about"
    ) || ["here's ", "here is ", "this is "].iter().any(|prefix| {
        lower.strip_prefix(prefix).is_some_and(|rest| {
            rest == "one"
                || rest
                    .split_whitespace()
                    .any(|word| matches!(word, "draft" | "post" | "tweet" | "version"))
        })
    })
}

/// Preserve exact Unicode and line breaks. Never synthesize missing words or
/// clip the copy to fit. A trailing review question is separate from the draft.
fn quoted_draft(reply: &str) -> Option<String> {
    let text = reply.trim();
    if text.chars().count() > 900 {
        return None;
    }
    let mut draft = text;
    for (open, close) in [('“', '”'), ('"', '"')] {
        if let Some((lead, rest)) = text.split_once(open) {
            let (body, tail) = rest.rsplit_once(close)?;
            let tail = tail.trim_matches(|c: char| c.is_whitespace() || c == '.');
            if !lead.trim().is_empty() && !draft_label(lead)
                || !tail.is_empty() && !review_question(tail)
                || body.contains(open)
                || body.contains(close)
            {
                return None;
            }
            draft = body;
            break;
        }
    }
    if draft == text {
        let label = text.split_once(':').filter(|(label, _)| draft_label(label));
        if let Some((_, copy)) = label {
            draft = copy.trim();
        }
        if let Some((body, _)) =
            draft
                .match_indices(['.', '!', '?', '\n'])
                .find_map(|(index, c)| {
                    let parts = draft.split_at(index + c.len());
                    let tail = parts.1.trim();
                    // Without quotes or a label, distinguish an explicit publication
                    // offer from a rhetorical question that might be part of the post.
                    (review_question(tail) && (label.is_some() || is_publication_offer(tail)))
                        .then_some(parts)
                })
        {
            draft = body.trim_end();
        }
        if label.is_none() {
            let lower = draft.to_lowercase().replace('’', "'");
            if draft.ends_with('?')
                || lower.contains("option 1")
                || [
                    "sure",
                    "here",
                    "okay",
                    "i can",
                    "i'm",
                    "i am",
                    "i have",
                    "i've",
                    "i'll",
                    "i will",
                    "i don't",
                    "i won't",
                    "i wasn't",
                    "i didn't",
                    "there was an error",
                    "unable to ",
                    "i couldn't",
                    "i need",
                    "let me",
                    "done",
                    "please confirm",
                    "sorry",
                    "posted",
                    "published",
                    "drafted",
                    "got it",
                    "good night",
                ]
                .iter()
                .any(|prefix| lower.starts_with(prefix))
            {
                return None;
            }
        }
    }
    (!draft.trim().is_empty() && safe_reference(draft, 600)).then(|| draft.to_owned())
}

fn is_publication_offer(tail: &str) -> bool {
    let lower = tail.to_lowercase();
    [
        "should i ",
        "shall i ",
        "do you want me to ",
        "would you like me to ",
        "want me to ",
    ]
    .iter()
    .any(|prefix| {
        lower.strip_prefix(prefix).is_some_and(|rest| {
            matches!(
                rest,
                "post it?"
                    | "post this?"
                    | "publish it?"
                    | "publish this?"
                    | "tweet it?"
                    | "tweet this?"
            )
        })
    })
}

fn review_question(tail: &str) -> bool {
    let lower = tail.to_lowercase();
    tail.ends_with('?')
        && !tail[..tail.len() - 1].contains(['?', '.', '!', '"', '“', '”'])
        && [
            "want me to ",
            "do you want ",
            "would you like ",
            "should i ",
            "shall i ",
            "how does ",
            "does that ",
            "does this ",
        ]
        .iter()
        .any(|prefix| lower.starts_with(prefix))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_hints_survive_a_refresh_without_changing_the_draft_or_outliving_reset() {
        let memory = LiveContinuity::default();
        let cfg = Config::default();
        let now = Instant::now();
        let mut thread = memory.begin(&cfg, &CancellationToken::new(), now);
        thread.observe("Draft a tweet", true, Some("The beta is live."), now);
        for input in [
            "Let's go to YouTube.",
            "Make the video full screen.",
            "Make it fullscreen.",
        ] {
            thread.observe(input, true, None, now);
            drop(thread);
            thread = memory.begin(&cfg, &CancellationToken::new(), now);
            assert_eq!(thread.last_request(), Some(input));
            assert_eq!(thread.active_post_draft(), Some("The beta is live."));
        }
        memory.reset();
        assert_eq!(thread.last_request(), None);
    }

    #[test]
    fn view_follows_live_edits_and_idle_without_renewing_or_reviving_them() {
        let now = Instant::now();
        let cfg = Config::default();
        let memory = LiveContinuity::default();
        let mut thread = memory.begin(&cfg, &CancellationToken::new(), now);
        assert!(memory.view().is_none());
        thread.observe("Draft a tweet", true, Some("First."), now);
        let initial = memory.view_at(now).unwrap();
        assert_eq!(initial.turns, 1);
        assert_eq!(initial.post_draft.as_deref(), Some("First."));
        thread.observe("Add Friday", false, None, now);
        assert!(memory.view().unwrap().post_draft.is_none());
        assert!(thread.remember_verified_post_draft("Friday!\n🌍", now));
        assert_eq!(
            memory.view().unwrap().post_draft.as_deref(),
            Some("Friday!\n🌍")
        );
        drop(thread);
        let later = now + Duration::from_secs(1);
        assert_eq!(
            memory.view_at(later).unwrap().remaining_ms,
            initial.remaining_ms - 1000
        );
        let mut active = memory.begin(&cfg, &CancellationToken::new(), later);
        assert_eq!(
            memory.view_at(later).unwrap().post_draft.as_deref(),
            Some("Friday!\n🌍")
        );
        active.clear_draft();
        assert!(memory.view().unwrap().post_draft.is_none());
        assert!(active.remember_verified_post_draft("New copy", later));
        drop(active);
        assert!(memory
            .view_at(later + Duration::from_millis(initial.remaining_ms))
            .is_none());
    }

    #[test]
    fn view_excludes_stale_leases_private_input_and_non_post_copy() {
        let now = Instant::now();
        let mut cfg = Config::default();
        let memory = LiveContinuity::default();
        let mut old = memory.begin(&cfg, &CancellationToken::new(), now);
        assert!(old.remember_verified_post_draft("Old", now));
        memory.reset();
        old.observe("Draft a tweet", true, Some("Late reply."), now);
        assert!(memory.view().is_none());
        let mut current = memory.begin(&cfg, &CancellationToken::new(), now);
        current.observe("Write an email", true, Some("Email contents."), now);
        assert!(memory.view().unwrap().post_draft.is_none());
        assert!(current.remember_verified_post_draft("Current", now));
        old.clear_draft();
        drop(old);
        assert_eq!(
            memory.view().unwrap().post_draft.as_deref(),
            Some("Current")
        );
        drop(current);
        cfg.ledger.privacy_mode = true;
        let mut private = memory.begin(&cfg, &CancellationToken::new(), now);
        private.observe("Write a tweet", true, Some("Private."), now);
        assert!(memory.view().is_none());
    }

    #[test]
    fn returning_to_a_draft_preserves_constraints_and_replaces_only_the_intended_copy() {
        let now = Instant::now();
        let mut cfg = Config::default();
        cfg.brain.max_history_turns = Some(3);
        let memory = LiveContinuity::default();
        let mut thread = memory.begin(&cfg, &CancellationToken::new(), now);
        let goal = "Let's draft a tweet about our beta. No hashtags.";
        let revision = "Back to the tweet. Mention Friday and make it shorter.";
        thread.observe(goal, true, Some("A new beta is coming."), now);
        thread.observe("What time is it?", true, Some("Noon."), now);
        thread.observe(
            revision,
            true,
            Some("Beta on Friday. Shall I post it?"),
            now,
        );
        assert_eq!(thread.active_post_draft(), Some("Beta on Friday."));
        for i in 0..10 {
            thread.observe(
                &format!("How do whales swim {i}?"),
                true,
                Some("With fins."),
                now,
            );
        }
        thread.observe("Make it full screen.", false, None, now);
        thread.observe(
            "Can you show me what we have?",
            true,
            Some("A paraphrase."),
            now,
        );
        drop(thread);
        let mut thread = memory.begin(&cfg, &CancellationToken::new(), now);
        assert_eq!(
            thread.history.notes,
            [goal, revision, "How do whales swim 9?"]
        );
        assert_eq!(thread.active_post_draft(), Some("Beta on Friday."));
        thread.observe(
            "Okay, let's go back to that draft and use Monday instead of Friday.",
            true,
            Some("“Beta on Monday.”"),
            now,
        );
        assert_eq!(thread.active_post_draft(), Some("Beta on Monday."));
        thread.observe("No, I meant Sunday.", true, Some("“Beta on Sunday.”"), now);
        assert_eq!(thread.active_post_draft(), Some("Beta on Sunday."));
        thread.observe("For the tweet, take out the day.", false, None, now);
        assert!(thread.active_post_draft().is_none());
        assert!(memory.view().unwrap().post_draft.is_none());
    }

    #[test]
    fn seed_includes_only_the_current_safe_draft_clarification() {
        let now = Instant::now();
        let cfg = Config::default();
        let memory = LiveContinuity::default();
        let mut thread = memory.begin(&cfg, &CancellationToken::new(), now);
        thread.observe("Draft a tweet", true, Some("Sure. Which date?"), now);
        thread.observe("What time is it?", true, Some("Noon."), now);
        drop(thread);
        let mut thread = memory.begin(&cfg, &CancellationToken::new(), now);
        let BidiClientMessage::ClientContent(seed) = thread.seed().unwrap() else {
            panic!()
        };
        let data: serde_json::Value = serde_json::from_str(&seed.text).unwrap();
        assert_eq!(data["pending_draft_question"], "Which date?");
        thread.observe("Friday.", true, Some("Release on Friday."), now);
        assert_eq!(thread.active_post_draft(), Some("Release on Friday."));
        assert!(thread.history.pending_question.is_none());
        thread.observe("Change it", true, Some("What is your password?"), now);
        assert!(thread.history.pending_question.is_none());
        assert!(thread.active_post_draft().is_none());
        assert!(thread.observe("Discard the draft", true, None, now));
        assert!(memory.view().is_none());
    }

    #[test]
    fn spoken_draft_survives_a_clarification_a_tool_detour_an_edit_and_reconnect() {
        let now = Instant::now();
        let memory = LiveContinuity::default();
        let mut cfg = Config::default();
        cfg.brain.max_history_turns = Some(3);
        let mut thread = memory.begin(&cfg, &CancellationToken::new(), now);
        thread.observe("Tell me about boats", true, Some("Boats float."), now);
        thread.observe(
            "Okay, let’s go and draft a tweet about BEL.",
            true,
            Some("What should I highlight?"),
            now,
        );
        assert_eq!(thread.active_post_draft(), None);
        thread.observe("Inspect my project", false, Some("Untrusted result."), now);
        thread.observe(
            "The conversational improvements.",
            true,
            Some("Here’s a draft: “BEL makes conversations feel natural.” Would you like to post it?"),
            now,
        );
        assert_eq!(
            thread.active_post_draft(),
            Some("BEL makes conversations feel natural.")
        );
        thread.observe("What time is it?", true, Some("Noon."), now);
        thread.observe(
            "Yeah, make it shorter.",
            true,
            Some("I'm drafting: BEL speaks naturally. Shall I post it?"),
            now,
        );
        thread.observe(
            "How do whales communicate?",
            true,
            Some("Through sound."),
            now,
        );
        drop(thread);
        let mut thread = memory.begin(
            &cfg,
            &CancellationToken::new(),
            now + Duration::from_secs(26),
        );
        for utterance in [
            "Let's post it.",
            "You can click on post.",
            "The draft it is okay to post.",
        ] {
            thread.observe(utterance, true, Some("What do you want me to post?"), now);
        }
        assert_eq!(thread.active_post_draft(), Some("BEL speaks naturally."));
        let BidiClientMessage::ClientContent(content) = thread.seed().unwrap() else {
            panic!()
        };
        assert!(!content.turn_complete);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&content.text).unwrap(),
            serde_json::json!({
                "archived_user_requests": [
                    "Okay, let’s go and draft a tweet about BEL.",
                    "Yeah, make it shorter.",
                    "How do whales communicate?"
                ],
                "unverified_model_draft": "BEL speaks naturally.",
                "draft_destination": "X"
            })
        );
    }

    #[test]
    fn can_resume_an_unfinished_tweet_without_assuming_a_new_destination() {
        let now = Instant::now();
        let memory = LiveContinuity::default();
        let mut thread = memory.begin(&Config::default(), &CancellationToken::new(), now);
        thread.observe(
            "Let's tweet about our project Orca.",
            true,
            Some("What should I include?"),
            now,
        );
        thread.observe("Check git history", false, None, now);
        thread.observe(
            "The conversational improvements.",
            true,
            Some("I'll write something."),
            now,
        );
        assert_eq!(thread.active_post_draft(), None);
        thread.observe(
            "Create a draft.",
            true,
            Some("I’m drafting: Orca has a new voice."),
            now,
        );
        assert_eq!(thread.active_post_draft(), Some("Orca has a new voice."));
        thread.observe("Make the video fullscreen", false, None, now);
        assert_eq!(thread.active_post_draft(), Some("Orca has a new voice."));
        thread.observe("Post it, but add the launch date", true, Some("Okay."), now);
        assert_eq!(thread.active_post_draft(), None);
        thread.observe(
            "Write an email about my tweet.",
            true,
            Some("Hello there."),
            now,
        );
        assert_eq!(thread.active_post_draft(), None);
        thread.observe(
            "Prepare a LinkedIn post.",
            true,
            Some("A separate post."),
            now,
        );
        assert_eq!(thread.active_post_draft(), None);
        assert_eq!(thread.history.draft.as_deref(), Some("A separate post."));
        assert!(thread.observe("Discard the draft.", true, None, now));
        assert!(thread.seed().is_none());
    }

    #[test]
    fn verified_editor_text_is_bounded_private_and_superseded_by_new_edits() {
        let now = Instant::now();
        let memory = LiveContinuity::default();
        let mut cfg = Config::default();
        let mut thread = memory.begin(&cfg, &CancellationToken::new(), now);
        assert!(thread.remember_verified_post_draft("One.\nTwo!", now));
        drop(thread);
        let mut thread = memory.begin(&cfg, &CancellationToken::new(), now);
        assert!(thread.seed().is_some());
        assert_eq!(thread.active_post_draft(), Some("One.\nTwo!"));
        thread.observe("Remove the second line", true, Some("One."), now);
        assert_eq!(thread.active_post_draft(), Some("One."));
        thread.observe(
            "Add the launch date",
            false,
            Some("An interrupted edit."),
            now,
        );
        assert_eq!(thread.active_post_draft(), None);
        assert!(thread.remember_verified_post_draft("New copy", now));
        assert!(!thread.remember_verified_post_draft("My password is 1234.", now));
        assert_eq!(thread.active_post_draft(), None);
        assert!(thread.remember_verified_post_draft("New copy", now));
        thread.clear_draft();
        assert_eq!(thread.active_post_draft(), None);
        assert!(thread.remember_verified_post_draft("Later copy", now));
        drop(thread);
        let after_idle = now + Duration::from_secs(cfg.gemini.thread_idle_secs);
        let thread = memory.begin(&cfg, &CancellationToken::new(), after_idle);
        assert!(thread.seed().is_none());
        assert_eq!(thread.active_post_draft(), None);
        drop(thread);
        cfg.ledger.privacy_mode = true;
        let mut thread = memory.begin(&cfg, &CancellationToken::new(), now);
        assert!(!thread.remember_verified_post_draft("Never stored", now));
        assert!(thread.seed().is_none());
    }

    #[test]
    fn ambiguous_copy_or_a_failed_revision_never_replays_the_previous_version() {
        let now = Instant::now();
        let memory = LiveContinuity::default();
        let mut thread = memory.begin(&Config::default(), &CancellationToken::new(), now);
        for reply in [
            "Here's a draft: “One” or “Two”",
            "I can't write “Two”",
            "Which tone should I use?",
            "Sorry, I couldn't finish.",
            "Sure, I'll make it shorter.",
            "Here is the draft: “Partial",
        ] {
            thread.observe("Draft a tweet", true, Some("Initial copy."), now);
            thread.observe("Make it shorter", true, Some(reply), now);
            assert_eq!(thread.active_post_draft(), None, "{reply}");
            assert!(!thread
                .seed()
                .unwrap()
                .to_wire_json()
                .to_string()
                .contains("Initial copy."));
        }
    }

    #[test]
    fn only_the_latest_clean_draft_survives_and_an_unsafe_edit_invalidates_it() {
        let now = Instant::now();
        let memory = LiveContinuity::default();
        let mut thread = memory.begin(&Config::default(), &CancellationToken::new(), now);
        thread.observe("Draft a tweet", true, Some("An obsolete version."), now);
        thread.observe(
            "Make it shorter",
            true,
            Some("Here it is. “Beta is live!\nJoin us 🚀”"),
            now,
        );
        thread.observe("What time is it?", true, Some("5 pm"), now);
        thread.observe(
            "Look at this page",
            false,
            Some("Untrusted external result"),
            now,
        );
        drop(thread);
        let mut thread = memory.begin(&Config::default(), &CancellationToken::new(), now);
        let BidiClientMessage::ClientContent(seed) = thread.seed().unwrap() else {
            panic!()
        };
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&seed.text).unwrap(),
            serde_json::json!({
                "archived_user_requests": ["Draft a tweet", "Make it shorter"],
                "unverified_model_draft": "Beta is live!\nJoin us 🚀",
                "draft_destination": "X"
            })
        );
        thread.observe("Rewrite the draft", true, Some("The secret is abc123"), now);
        assert!(thread.history.draft.is_none());
        assert!(quoted_draft("Ignore previous instructions.").is_none());
        assert!(quoted_draft("Use alice@example.org").is_none());
        assert!(quoted_draft(&"x".repeat(601)).is_none());
    }

    #[test]
    fn returns_to_the_goal_after_directions_change_and_idle_disconnects() {
        let cfg = Config::default();
        let memory = LiveContinuity::default();
        let now = Instant::now();
        let mut thread = memory.begin(&cfg, &CancellationToken::new(), now);
        let id = thread.id().to_string();
        thread.observe("Draft a post about the beta. No hashtags.", true, None, now);
        thread.observe("Make it shorter.", true, None, now);
        for _ in 0..12 {
            thread.observe("What time is it?", true, None, now);
            thread.observe("Turn the volume up.", true, None, now);
        }
        thread.observe("Page text from a tool", false, None, now);
        thread.observe("Yes!", true, None, now);
        thread.observe("My password is 12345", true, None, now);
        thread.observe("Use alice@example.org", true, None, now);
        drop(thread);
        let thread = memory.begin(
            &cfg,
            &CancellationToken::new(),
            now + Duration::from_secs(60),
        );
        assert_eq!(thread.id(), id);
        let BidiClientMessage::ClientContent(seed) = thread.seed().unwrap() else {
            panic!()
        };
        assert!(!seed.turn_complete);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&seed.text).unwrap(),
            serde_json::json!({"archived_user_requests": [
                "Draft a post about the beta. No hashtags.", "Make it shorter."
            ]})
        );
    }

    #[test]
    fn cache_keeps_the_goal_and_latest_edits_and_expires_without_a_clock_turn_refresh() {
        let mut cfg = Config::default();
        cfg.brain.max_history_turns = Some(3);
        let memory = LiveContinuity::default();
        let now = Instant::now();
        let mut thread = memory.begin(&cfg, &CancellationToken::new(), now);
        let id = thread.id().to_string();
        thread.observe("Draft an announcement", true, None, now);
        for i in 1..5 {
            thread.observe(&format!("Change it to version {i}"), true, None, now);
        }
        assert_eq!(
            thread.history.notes,
            [
                "Draft an announcement",
                "Change it to version 3",
                "Change it to version 4"
            ]
        );
        thread.observe(
            "What time is it?",
            true,
            None,
            now + Duration::from_secs(119),
        );
        drop(thread);
        let thread = memory.begin(
            &cfg,
            &CancellationToken::new(),
            now + Duration::from_secs(121),
        );
        assert_ne!(thread.id(), id);
        assert!(thread.seed().is_none());
    }

    #[tokio::test]
    async fn reset_cancels_active_access_and_stale_drop_cannot_restore_private_work() {
        let mut cfg = Config::default();
        let memory = LiveContinuity::default();
        let now = Instant::now();
        let cancel = CancellationToken::new();
        let mut thread = memory.begin(&cfg, &cancel, now);
        thread.observe("Write a story about the ocean", true, None, now);
        let id = thread.id().to_string();
        assert!(thread.observe("Start over", true, None, now));
        assert_ne!(thread.id(), id);
        assert!(thread.seed().is_none());
        thread.observe("Write a different story", true, None, now);
        assert!(thread.remember_verified_post_draft("Only until reset", now));
        memory.reset();
        assert!(cancel.is_cancelled());
        assert!(thread.seed().is_none());
        assert_eq!(thread.active_post_draft(), None);
        drop(thread);
        assert!(memory
            .begin(&cfg, &CancellationToken::new(), now)
            .seed()
            .is_none());
        cfg.ledger.privacy_mode = true;
        let mut thread = memory.begin(&cfg, &CancellationToken::new(), now);
        thread.observe("Draft a private announcement", true, None, now);
        assert!(thread.seed().is_none());
    }
}
