//! ADK-inspired `SessionService` and Discourse Boundary Tracker for Orca.
//!
//! Replaces blunt flat multi-minute chat history with explicit per-turn discourse
//! classification (`NewTopic`, `ContinueThread`, `JobFollowup`, `EphemeralT0`),
//! strict T0 isolation, idle thread expiration (default `120s`), and compact 1-line
//! `<prior_context>` hints on topic shifts.

mod followup;

use std::fmt;
use std::str::FromStr;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::router_t0::strip_wake_prefix;
use crate::types::JobStatus;

/// Default thread idle expiration timeout in seconds (configurable via `[gemini].thread_idle_secs`).
pub const DEFAULT_THREAD_IDLE_SECS: u64 = 120;

/// Immediate conversational follow-up window (seconds) after an assistant question.
pub const ASSISTANT_QUESTION_FOLLOWUP_WINDOW_SECS: u64 = 45;

/// Recency window (seconds) after a background job announcement during which follow-ups
/// classify as [`DiscourseMode::JobFollowup`].
pub const RECENT_JOB_ANNOUNCEMENT_WINDOW_SECS: u64 = 90;

/// Maximum characters kept in a sanitized `last_topic` / `<prior_context>` topic summary.
const MAX_TOPIC_CHARS: usize = 80;

/// Maximum characters kept in a sanitized `last_assistant_question` clarification tail.
const MAX_ASSISTANT_QUESTION_CHARS: usize = 160;

/// Maximum user-only transcripts retained per active thread for host allowlist matching.
const MAX_THREAD_USER_TRANSCRIPTS: usize = 8;

/// Maximum user-approved registrable URL hosts retained per active thread.
const MAX_THREAD_APPROVED_URL_HOSTS: usize = 16;

/// Maximum recent jobs serialized into a compact 1-line `<prior_context>` hint.
pub const MAX_PRIOR_CONTEXT_JOBS: usize = 3;

/// Discourse boundary classification recorded per turn and surfaced in `ui_state.json`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DiscourseMode {
    NewTopic,
    ContinueThread,
    JobFollowup,
    EphemeralT0,
}

impl DiscourseMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::NewTopic => "new_topic",
            Self::ContinueThread => "continue_thread",
            Self::JobFollowup => "job_followup",
            Self::EphemeralT0 => "ephemeral_t0",
        }
    }
}

impl fmt::Display for DiscourseMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DiscourseMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "new_topic" => Ok(Self::NewTopic),
            "continue_thread" => Ok(Self::ContinueThread),
            "job_followup" => Ok(Self::JobFollowup),
            "ephemeral_t0" => Ok(Self::EphemeralT0),
            other => Err(format!("unknown discourse_mode: {other}")),
        }
    }
}

/// Active conversational thread metadata tracked by [`SessionService`].
#[derive(Debug, Clone)]
pub struct ThreadState {
    pub thread_id: String,
    pub turn_count: usize,
    pub last_topic: Option<String>,
    pub last_turn_at: Instant,
    pub last_assistant_asked_question: bool,
    /// Sanitized short tail (`<= 160` chars) of the assistant's clarifying question when the
    /// prior reply contained `?` and was NOT tainted by untrusted web/clipboard/job content.
    pub last_assistant_question: Option<String>,
    /// Prior user-only raw transcripts from this active thread (NEVER assistant replies or
    /// untrusted web/clipboard/job outputs).
    pub user_transcripts: Vec<String>,
    /// Registrable hostnames explicitly approved by the user via Polkit `ApprovalOverlay`
    /// during this active thread (cleared automatically on `NewTopic`, reset, or idle expiry).
    pub approved_url_hosts: Vec<String>,
}

impl ThreadState {
    /// Returns `true` when the assistant's last turn in this thread asked a clarifying question.
    pub fn awaiting_clarification(&self) -> bool {
        self.last_assistant_question.is_some() || self.last_assistant_asked_question
    }
}

/// Safe metadata-only summary of a recent background job for `<prior_context>` hints.
///
/// SECURITY: Never carries untrusted job output (`summary` or `full_response`) — strictly
/// `(id, user-derived title, status)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PriorJobHint {
    pub id: String,
    pub title: String,
    pub status: JobStatus,
}

/// Detailed classification output returned by [`classify_turn_detailed_at`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurnClassification {
    pub mode: DiscourseMode,
    /// When `true` on a `NewTopic` shift (non-reset, within idle window), attach a compact
    /// 1-line `<prior_context>` hint to the fresh prompt instead of dumping raw chat history.
    pub carry_prior_context_hint: bool,
    /// `true` when the user explicitly requested a conversation reset ("new topic", "start over").
    pub explicit_reset: bool,
}

/// Preparation plan returned by [`SessionService::prepare_llm_turn`] for a single LLM turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedTurn {
    pub thread_id: String,
    pub mode: DiscourseMode,
    /// Whether `GeminiClient` should clear its sliding chat history before running this turn.
    pub clear_history: bool,
    /// Optional sanitized 1-line `<prior_context>...</prior_context>` hint for fresh prompts.
    pub prior_context_hint: Option<String>,
    /// Prior user-only transcripts carried from the active thread (empty on `NewTopic` / reset).
    pub prior_user_transcripts: Vec<String>,
    /// Thread-scoped URL hosts approved via `ApprovalOverlay` in earlier turns of this thread
    /// (empty on `NewTopic`, reset, or idle expiry).
    pub approved_url_hosts: Vec<String>,
}

/// Classifies an incoming conversational utterance against active thread state, recent job
/// announcement age, and configured idle expiry (`thread_idle_secs`).
pub fn classify_turn(
    transcript: &str,
    thread_state: Option<&ThreadState>,
    last_announced_job_age_secs: Option<u64>,
    thread_idle_secs: u64,
) -> DiscourseMode {
    classify_turn_at(
        transcript,
        thread_state,
        last_announced_job_age_secs,
        thread_idle_secs,
        Instant::now(),
    )
}

/// Deterministic timestamp variant of [`classify_turn`] for unit tests.
pub fn classify_turn_at(
    transcript: &str,
    thread_state: Option<&ThreadState>,
    last_announced_job_age_secs: Option<u64>,
    thread_idle_secs: u64,
    now: Instant,
) -> DiscourseMode {
    classify_turn_detailed_at(
        transcript,
        thread_state,
        last_announced_job_age_secs,
        thread_idle_secs,
        now,
    )
    .mode
}

/// Detailed deterministic discourse classifier driving [`SessionService`].
pub fn classify_turn_detailed_at(
    transcript: &str,
    thread_state: Option<&ThreadState>,
    last_announced_job_age_secs: Option<u64>,
    thread_idle_secs: u64,
    now: Instant,
) -> TurnClassification {
    let norm = normalize_for_discourse(transcript);
    let tokens: Vec<&str> = norm.split_whitespace().collect();

    // 1. Explicit user reset phrase ALWAYS starts a clean NewTopic with zero prior hint.
    if has_explicit_reset_phrase_norm(&norm) {
        return TurnClassification {
            mode: DiscourseMode::NewTopic,
            carry_prior_context_hint: false,
            explicit_reset: true,
        };
    }

    let recent_job_announced =
        last_announced_job_age_secs.is_some_and(|age| age < RECENT_JOB_ANNOUNCEMENT_WINDOW_SECS);
    let has_job_cue = has_job_followup_cue(&norm, &tokens);
    let has_followup = has_followup_or_anaphora_cue(&norm, &tokens);

    let active = thread_state.filter(|s| s.turn_count > 0);
    let Some(state) = active else {
        // No active conversational thread yet; still recognize immediate follow-ups to a
        // recently announced background job!
        if recent_job_announced && (has_job_cue || has_followup) {
            return TurnClassification {
                mode: DiscourseMode::JobFollowup,
                carry_prior_context_hint: true,
                explicit_reset: false,
            };
        }
        return TurnClassification {
            mode: DiscourseMode::NewTopic,
            carry_prior_context_hint: false,
            explicit_reset: false,
        };
    };

    let gap_secs = now.saturating_duration_since(state.last_turn_at).as_secs();

    // 2. Idle gap beyond `thread_idle_secs` expires the active thread cleanly, EXCEPT when a
    //    long-running background job just finished (< 90s ago) and the user is asking about it.
    if gap_secs > thread_idle_secs {
        if recent_job_announced && (has_job_cue || has_followup) {
            return TurnClassification {
                mode: DiscourseMode::JobFollowup,
                carry_prior_context_hint: true,
                explicit_reset: false,
            };
        }
        return TurnClassification {
            mode: DiscourseMode::NewTopic,
            carry_prior_context_hint: false,
            explicit_reset: false,
        };
    }

    // 3. Explicit job-related follow-up cues inside the active window -> JobFollowup.
    if has_job_cue {
        return TurnClassification {
            mode: DiscourseMode::JobFollowup,
            carry_prior_context_hint: false,
            explicit_reset: false,
        };
    }

    // "Why?" can refer to a reply even when that reply did not
    // end in a question. Never infer an unrelated job from this alone.
    if followup::answer(&tokens) {
        return TurnClassification {
            mode: DiscourseMode::ContinueThread,
            carry_prior_context_hint: false,
            explicit_reset: false,
        };
    }

    // 4. Clear follow-up / anaphora cue inside the active window (`<= thread_idle_secs`).
    if has_followup {
        let mode = if recent_job_announced {
            DiscourseMode::JobFollowup
        } else {
            DiscourseMode::ContinueThread
        };
        return TurnClassification {
            mode,
            carry_prior_context_hint: false,
            explicit_reset: false,
        };
    }

    // 5. While awaiting clarification (`last_assistant_question.is_some()` or
    //    `last_assistant_asked_question`), keep short affirmative/choice/answer replies on the
    //    same thread across the full `thread_idle_secs` window, and keep any cue-free reply
    //    within `< 45s` after an assistant question or recent job announcement (`< 90s`).
    if state.awaiting_clarification()
        && (gap_secs < ASSISTANT_QUESTION_FOLLOWUP_WINDOW_SECS
            || is_clarification_reply(&norm, &tokens))
    {
        return TurnClassification {
            mode: DiscourseMode::ContinueThread,
            carry_prior_context_hint: false,
            explicit_reset: false,
        };
    }

    if gap_secs < ASSISTANT_QUESTION_FOLLOWUP_WINDOW_SECS && recent_job_announced {
        return TurnClassification {
            mode: DiscourseMode::JobFollowup,
            carry_prior_context_hint: false,
            explicit_reset: false,
        };
    }

    // 6. Self-contained new query with no anaphora/continuation cue (notably 45..=120s gap,
    //    or an immediate topic shift with no cue/question): start a clean `NewTopic` while
    //    passing a compact 1-line `<prior_context>` hint instead of raw multi-turn history.
    TurnClassification {
        mode: DiscourseMode::NewTopic,
        carry_prior_context_hint: true,
        explicit_reset: false,
    }
}

/// Returns `true` if `transcript` contains an explicit conversation reset phrase.
pub fn has_explicit_reset_phrase(transcript: &str) -> bool {
    let norm = normalize_for_discourse(transcript);
    has_explicit_reset_phrase_norm(&norm)
}

/// Returns `true` if the assistant reply appears to end with a direct question to the user.
pub fn reply_ends_with_question(reply: &str) -> bool {
    let trimmed = reply
        .trim()
        .trim_end_matches(['"', '\'', ')', ']', '\u{201D}', '\u{2019}']);
    trimmed.ends_with('?')
}

/// Extracts a sanitized short tail (`<= 160` chars) of the assistant's clarifying question when
/// `reply` contains `?`, suitable for `ThreadState::last_assistant_question` and Decisions API
/// `prior_assistant_question` context.
pub fn extract_assistant_question(reply: &str) -> Option<String> {
    let q_idx = reply.rfind('?')?;
    let up_to_q = &reply[..=q_idx];
    // Prefer the sentence containing the final question mark.
    let sentence_start = up_to_q[..q_idx]
        .rfind(['.', '!', '\n'])
        .map(|i| i + 1)
        .unwrap_or(0);
    let candidate = up_to_q[sentence_start..].trim();
    let clean = sanitize_hint_text(if candidate.len() >= 4 {
        candidate
    } else {
        up_to_q.trim()
    });
    if clean.is_empty() || !clean.contains('?') {
        return None;
    }
    let char_count = clean.chars().count();
    if char_count <= MAX_ASSISTANT_QUESTION_CHARS {
        Some(clean)
    } else {
        // Keep the tail ending in `?` so the actual question is preserved intact.
        let tail: String = clean
            .chars()
            .skip(char_count - (MAX_ASSISTANT_QUESTION_CHARS - 1))
            .collect();
        Some(format!("…{}", tail.trim_start()))
    }
}

/// Builds a compact, strictly sanitized 1-line `<prior_context>...</prior_context>` hint
/// containing the prior topic summary and up to 3 recent job metadata tuples `[id, title, status]`.
///
/// SECURITY: Only includes sanitized user-derived topic & job metadata — NEVER untrusted
/// assistant responses, clipboard payloads, or raw delegated job output.
pub fn format_prior_context_hint(
    prior_topic: Option<&str>,
    recent_jobs: &[PriorJobHint],
) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();

    if let Some(topic) = prior_topic
        .map(sanitize_hint_text)
        .filter(|s| !s.is_empty())
    {
        parts.push(format!("prior_topic=\"{topic}\""));
    }

    let job_entries: Vec<String> = recent_jobs
        .iter()
        .take(MAX_PRIOR_CONTEXT_JOBS)
        .filter_map(|j| {
            let short_id: String =
                j.id.trim()
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
                    .take(8)
                    .collect();
            if short_id.is_empty() {
                return None;
            }
            let title = sanitize_hint_text(&j.title);
            let label = if title.is_empty() {
                "background task".to_string()
            } else {
                truncate_chars_clean(&title, 48)
            };
            Some(format!("{short_id}:\"{label}\":{}", j.status.as_str()))
        })
        .collect();

    if !job_entries.is_empty() {
        parts.push(format!("recent_jobs=[{}]", job_entries.join(", ")));
    }

    if parts.is_empty() {
        None
    } else {
        Some(format!(
            "<prior_context>{}</prior_context>",
            parts.join("; ")
        ))
    }
}

/// ADK-inspired conversational `SessionService` tracking active thread boundaries,
/// recent job announcements, and compact topic-shift hints.
///
/// Ephemeral Tier-0 commands (`EphemeralT0`) NEVER mutate `SessionService`, preserving
/// active conversational context across quick local actions like `"what time is it"` or `"mute"`.
#[derive(Debug, Clone)]
pub struct SessionService {
    thread_idle_secs: u64,
    active_thread: Option<ThreadState>,
    last_announced_job: Option<(String, Instant)>,
}

impl SessionService {
    pub fn new(thread_idle_secs: u64) -> Self {
        Self {
            thread_idle_secs,
            active_thread: None,
            last_announced_job: None,
        }
    }

    pub fn thread_idle_secs(&self) -> u64 {
        self.thread_idle_secs
    }

    /// Returns the currently active thread if it has not expired past `thread_idle_secs`.
    pub fn active_thread(&self) -> Option<&ThreadState> {
        self.active_thread_at(Instant::now())
    }

    /// Deterministic variant of [`Self::active_thread`].
    pub fn active_thread_at(&self, now: Instant) -> Option<&ThreadState> {
        self.active_thread.as_ref().filter(|s| {
            s.turn_count > 0
                && now.saturating_duration_since(s.last_turn_at).as_secs() <= self.thread_idle_secs
        })
    }

    /// Returns the number of turns in the active thread (`0` if none or idle-expired).
    pub fn active_thread_turns(&self) -> usize {
        self.active_thread_turns_at(Instant::now())
    }

    /// Deterministic variant of [`Self::active_thread_turns`].
    pub fn active_thread_turns_at(&self, now: Instant) -> usize {
        self.active_thread_at(now).map_or(0, |s| s.turn_count)
    }

    /// Records that a background job completion/failure announcement was delivered.
    pub fn note_job_announced(&mut self, job_id: &str) {
        self.note_job_announced_at(job_id, Instant::now());
    }

    /// Deterministic variant of [`Self::note_job_announced`].
    pub fn note_job_announced_at(&mut self, job_id: &str, now: Instant) {
        let trimmed = job_id.trim();
        if !trimmed.is_empty() {
            self.last_announced_job = Some((trimmed.to_string(), now));
        }
    }

    /// Returns the age in seconds of the most recent background job announcement, if any.
    pub fn last_announced_job_age_secs(&self, now: Instant) -> Option<u64> {
        self.last_announced_job
            .as_ref()
            .map(|(_, at)| now.saturating_duration_since(*at).as_secs())
    }

    /// Returns the most recently announced background job ID, if any.
    pub fn last_announced_job_id(&self) -> Option<&str> {
        self.last_announced_job.as_ref().map(|(id, _)| id.as_str())
    }

    /// Explicitly resets the active conversation thread (e.g. `"new topic"` or `orca-ctl new-topic`).
    pub fn reset_thread(&mut self) {
        self.active_thread = None;
    }

    /// Classifies an incoming LLM turn and prepares its `thread_id`, history reset flag,
    /// and optional 1-line `<prior_context>` hint without mutating committed turn counts yet.
    pub fn prepare_llm_turn(&self, transcript: &str, recent_jobs: &[PriorJobHint]) -> PreparedTurn {
        self.prepare_llm_turn_with_override_at(transcript, recent_jobs, None, Instant::now())
    }

    /// Classifies an incoming LLM turn with an optional high-confidence Decisions API
    /// discourse refinement (`ContinueThread` / `JobFollowup` / `NewTopic`).
    ///
    /// Explicit user reset phrases (e.g. `"new topic"`, `"start over"`) are never overridden.
    pub fn prepare_llm_turn_with_override(
        &self,
        transcript: &str,
        recent_jobs: &[PriorJobHint],
        discourse_override: Option<DiscourseMode>,
    ) -> PreparedTurn {
        self.prepare_llm_turn_with_override_at(
            transcript,
            recent_jobs,
            discourse_override,
            Instant::now(),
        )
    }

    /// Deterministic variant of [`Self::prepare_llm_turn`].
    pub fn prepare_llm_turn_at(
        &self,
        transcript: &str,
        recent_jobs: &[PriorJobHint],
        now: Instant,
    ) -> PreparedTurn {
        self.prepare_llm_turn_with_override_at(transcript, recent_jobs, None, now)
    }

    /// Deterministic variant of [`Self::prepare_llm_turn_with_override`].
    pub fn prepare_llm_turn_with_override_at(
        &self,
        transcript: &str,
        recent_jobs: &[PriorJobHint],
        discourse_override: Option<DiscourseMode>,
        now: Instant,
    ) -> PreparedTurn {
        let job_age = self.last_announced_job_age_secs(now);
        let mut classification = classify_turn_detailed_at(
            transcript,
            self.active_thread.as_ref(),
            job_age,
            self.thread_idle_secs,
            now,
        );

        let non_expired_thread = self.active_thread_at(now);

        if !classification.explicit_reset {
            if let Some(refined) = discourse_override {
                match refined {
                    DiscourseMode::ContinueThread => {
                        if non_expired_thread.is_some() {
                            classification.mode = DiscourseMode::ContinueThread;
                            classification.carry_prior_context_hint = false;
                        }
                    }
                    DiscourseMode::JobFollowup => {
                        classification.mode = DiscourseMode::JobFollowup;
                        classification.carry_prior_context_hint = non_expired_thread.is_none();
                    }
                    DiscourseMode::NewTopic => {
                        classification.mode = DiscourseMode::NewTopic;
                        classification.carry_prior_context_hint = non_expired_thread.is_some();
                    }
                    DiscourseMode::EphemeralT0 => {}
                }
            }
        }

        match classification.mode {
            DiscourseMode::ContinueThread => {
                let thread_id = non_expired_thread
                    .map(|s| s.thread_id.clone())
                    .unwrap_or_else(|| Uuid::new_v4().to_string());
                let prior_user_transcripts = non_expired_thread
                    .map(|s| s.user_transcripts.clone())
                    .unwrap_or_default();
                let approved_url_hosts = non_expired_thread
                    .map(|s| s.approved_url_hosts.clone())
                    .unwrap_or_default();
                PreparedTurn {
                    thread_id,
                    mode: DiscourseMode::ContinueThread,
                    clear_history: false,
                    prior_context_hint: None,
                    prior_user_transcripts,
                    approved_url_hosts,
                }
            }
            DiscourseMode::JobFollowup => {
                if let Some(existing) = non_expired_thread {
                    PreparedTurn {
                        thread_id: existing.thread_id.clone(),
                        mode: DiscourseMode::JobFollowup,
                        clear_history: false,
                        prior_context_hint: if recent_jobs.is_empty() {
                            None
                        } else {
                            format_prior_context_hint(None, recent_jobs)
                        },
                        prior_user_transcripts: existing.user_transcripts.clone(),
                        approved_url_hosts: existing.approved_url_hosts.clone(),
                    }
                } else {
                    // Active thread expired or absent, but a job was just announced (<90s ago):
                    // start a fresh thread carrying only compact recent-job metadata.
                    PreparedTurn {
                        thread_id: Uuid::new_v4().to_string(),
                        mode: DiscourseMode::JobFollowup,
                        clear_history: true,
                        prior_context_hint: format_prior_context_hint(None, recent_jobs),
                        prior_user_transcripts: Vec::new(),
                        approved_url_hosts: Vec::new(),
                    }
                }
            }
            DiscourseMode::NewTopic | DiscourseMode::EphemeralT0 => {
                let prior_hint = if classification.carry_prior_context_hint {
                    let prior_topic = non_expired_thread.and_then(|s| s.last_topic.as_deref());
                    format_prior_context_hint(prior_topic, recent_jobs)
                } else {
                    None
                };
                PreparedTurn {
                    thread_id: Uuid::new_v4().to_string(),
                    mode: DiscourseMode::NewTopic,
                    clear_history: true,
                    prior_context_hint: prior_hint,
                    prior_user_transcripts: Vec::new(),
                    approved_url_hosts: Vec::new(),
                }
            }
        }
    }

    /// Commits a completed non-cancelled LLM turn to `SessionService`, advancing `turn_count`
    /// and refreshing `last_topic`, `last_turn_at`, `last_assistant_asked_question`,
    /// `last_assistant_question`, and user-only `user_transcripts`.
    ///
    /// Returns the updated `active_thread_turns` count.
    pub fn commit_llm_turn(
        &mut self,
        thread_id: &str,
        user_transcript: &str,
        assistant_reply: &str,
    ) -> usize {
        self.commit_llm_turn_with_taint_at(
            thread_id,
            user_transcript,
            assistant_reply,
            false,
            Instant::now(),
        )
    }

    /// Taint-aware variant of [`Self::commit_llm_turn`]: when `is_tainted` is `true`
    /// (turn touched untrusted web/clipboard/job data), suppresses `last_assistant_question`
    /// so untrusted text is never persisted into thread clarification metadata.
    pub fn commit_llm_turn_with_taint(
        &mut self,
        thread_id: &str,
        user_transcript: &str,
        assistant_reply: &str,
        is_tainted: bool,
    ) -> usize {
        self.commit_llm_turn_with_taint_at(
            thread_id,
            user_transcript,
            assistant_reply,
            is_tainted,
            Instant::now(),
        )
    }

    /// Deterministic variant of [`Self::commit_llm_turn`].
    pub fn commit_llm_turn_at(
        &mut self,
        thread_id: &str,
        user_transcript: &str,
        assistant_reply: &str,
        now: Instant,
    ) -> usize {
        self.commit_llm_turn_with_taint_at(thread_id, user_transcript, assistant_reply, false, now)
    }

    /// Deterministic taint-aware variant of [`Self::commit_llm_turn_with_taint`].
    pub fn commit_llm_turn_with_taint_at(
        &mut self,
        thread_id: &str,
        user_transcript: &str,
        assistant_reply: &str,
        is_tainted: bool,
        now: Instant,
    ) -> usize {
        let topic = derive_topic_summary(user_transcript);
        let assistant_question = if is_tainted {
            None
        } else {
            extract_assistant_question(assistant_reply)
        };
        let asked_question = !is_tainted
            && (assistant_question.is_some() || reply_ends_with_question(assistant_reply));
        let clean_user = user_transcript.trim().to_string();

        if let Some(ref mut existing) = self.active_thread {
            if existing.thread_id == thread_id {
                existing.turn_count = existing.turn_count.saturating_add(1);
                if topic.is_some() {
                    existing.last_topic = topic;
                }
                existing.last_turn_at = now;
                existing.last_assistant_asked_question = asked_question;
                existing.last_assistant_question = assistant_question;
                if !clean_user.is_empty() {
                    if existing.user_transcripts.len() >= MAX_THREAD_USER_TRANSCRIPTS {
                        existing.user_transcripts.remove(0);
                    }
                    existing.user_transcripts.push(clean_user);
                }
                return existing.turn_count;
            }
        }

        let mut user_transcripts = Vec::new();
        if !clean_user.is_empty() {
            user_transcripts.push(clean_user);
        }

        self.active_thread = Some(ThreadState {
            thread_id: thread_id.to_string(),
            turn_count: 1,
            last_topic: topic,
            last_turn_at: now,
            last_assistant_asked_question: asked_question,
            last_assistant_question: assistant_question,
            user_transcripts,
            approved_url_hosts: Vec::new(),
        });
        1
    }

    /// Records user-approved registrable URL hosts onto the active thread matching `thread_id`
    /// so subsequent turns in the same thread targeting those approved sites don't re-nag.
    ///
    /// Automatically ignored if `thread_id` no longer matches the active thread (e.g. reset).
    pub fn record_approved_url_hosts(&mut self, thread_id: &str, hosts: &[String]) {
        let Some(ref mut existing) = self.active_thread else {
            return;
        };
        if existing.thread_id != thread_id {
            return;
        }
        for raw in hosts {
            let clean = raw
                .trim()
                .trim_start_matches("*.")
                .trim_start_matches('.')
                .trim_end_matches('.')
                .to_ascii_lowercase();
            if clean.is_empty() || clean.chars().any(|c| c.is_control() || c.is_whitespace()) {
                continue;
            }
            if !existing.approved_url_hosts.contains(&clean) {
                if existing.approved_url_hosts.len() >= MAX_THREAD_APPROVED_URL_HOSTS {
                    existing.approved_url_hosts.remove(0);
                }
                existing.approved_url_hosts.push(clean);
            }
        }
    }
}

fn normalize_for_discourse(raw: &str) -> String {
    let stripped = strip_wake_prefix(raw);
    let lowered: String = stripped
        .chars()
        .map(|c| match c {
            '\u{2018}' | '\u{2019}' => '\'',
            '\u{201C}' | '\u{201D}' => '"',
            c if c.is_ascii_alphanumeric() || c == '\'' => c.to_ascii_lowercase(),
            _ => ' ',
        })
        .collect();
    lowered.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn has_explicit_reset_phrase_norm(norm: &str) -> bool {
    const RESET_PHRASES: &[&str] = &[
        "new topic",
        "forget that",
        "forget it",
        "start over",
        "something else",
        "reset conversation",
        "reset the conversation",
        "reset thread",
        "clear conversation",
        "clear history",
        "different topic",
        "change the subject",
        "change subject",
        "never mind that",
    ];
    RESET_PHRASES
        .iter()
        .any(|phrase| contains_word_phrase(norm, phrase))
}

fn has_job_followup_cue(norm: &str, _tokens: &[&str]) -> bool {
    const JOB_PHRASES: &[&str] = &[
        "the result",
        "the results",
        "what happened",
        "did that finish",
        "did it finish",
        "is it done",
        "is that done",
        "the job",
        "that job",
        "last job",
        "latest job",
        "background job",
        "background task",
        "the task",
        "that task",
        "last task",
        "open it in terminal",
        "open in terminal",
        "open the terminal for it",
        "apply the changes",
        "discard the changes",
        "show the diff",
        "the diff",
        "cancel the job",
        "cancel that job",
        "cancel that task",
        "already created",
        "don't see",
        "dont see",
        "do not see",
    ];
    JOB_PHRASES
        .iter()
        .any(|phrase| contains_word_phrase(norm, phrase))
}

pub(crate) fn changes_language(text: &str) -> bool {
    let norm = normalize_for_discourse(text);
    followup::changes_language(&norm.split_whitespace().collect::<Vec<_>>())
}

pub(crate) fn answer_followup(text: &str) -> bool {
    let norm = normalize_for_discourse(text);
    followup::answer(&norm.split_whitespace().collect::<Vec<_>>())
}

fn has_followup_or_anaphora_cue(norm: &str, tokens: &[&str]) -> bool {
    // Explicit multi-word continuation & anaphora phrases.
    const FOLLOWUP_PHRASES: &[&str] = &[
        "the result",
        "the results",
        "what happened",
        "tell me more",
        "why did",
        "try again",
        "go ahead",
        "already created",
        "don't see",
        "dont see",
        "do not see",
        "what about",
        "how about",
        "the first one",
        "the second one",
        "the third one",
        "the other one",
        "the last one",
        "open it",
        "run it",
        "fix it",
        "check it",
        "cancel it",
        "do it",
        "make it",
        "about it",
        "about that",
        "keep going",
        "explain more",
        "what else",
        "and what",
        "and how",
        "and why",
    ];
    if FOLLOWUP_PHRASES
        .iter()
        .any(|phrase| contains_word_phrase(norm, phrase))
    {
        return true;
    }

    // Leading conversational continuation words.
    if let Some(&first) = tokens.first() {
        if matches!(
            first,
            "also"
                | "instead"
                | "actually"
                | "and"
                | "but"
                | "so"
                | "wait"
                | "yes"
                | "yeah"
                | "yep"
                | "no"
                | "nope"
                | "okay"
                | "ok"
                | "sure"
        ) {
            return true;
        }
    }

    // Standalone anaphora / continuation tokens anywhere in the utterance.
    for (idx, &tok) in tokens.iter().enumerate() {
        match tok {
            "that" | "that's" | "thats" | "those" | "them" | "also" | "instead" | "actually" => {
                return true;
            }
            "it" | "it's" | "its" => {
                if !is_pleonastic_it(norm, tokens, idx) {
                    return true;
                }
            }
            "they" | "their" | "theirs" => {
                return true;
            }
            _ => {}
        }
    }

    false
}

/// Filters dummy/weather/clock uses of `"it"` (e.g. `"what time is it in tokyo"`,
/// `"is it raining"`, `"how cold is it"`) so self-contained queries are not misclassified
/// as anaphoric follow-ups.
fn is_pleonastic_it(norm: &str, tokens: &[&str], idx: usize) -> bool {
    const PLEONASTIC_PHRASES: &[&str] = &[
        "what time is it",
        "what day is it",
        "what date is it",
        "what year is it",
        "is it raining",
        "is it snowing",
        "is it sunny",
        "is it cloudy",
        "is it windy",
        "is it cold",
        "is it hot",
        "is it warm",
        "will it rain",
        "will it snow",
        "going to rain",
        "how cold is it",
        "how hot is it",
        "how warm is it",
        "how windy is it",
        "how far is it",
        "how long does it take",
        "how long will it take",
    ];
    if PLEONASTIC_PHRASES
        .iter()
        .any(|p| contains_word_phrase(norm, p))
    {
        return true;
    }
    // Also catch `"it's raining"` / `"it is raining"` style weather statements.
    if idx + 1 < tokens.len()
        && matches!(
            tokens[idx + 1],
            "raining" | "snowing" | "sunny" | "cloudy" | "windy"
        )
    {
        return true;
    }
    false
}

/// Returns `true` when `norm` / `tokens` looks like a direct answer, confirmation, choice,
/// or concise specification responding to a prior clarifying question from Orca (as opposed to
/// an unrelated self-contained interrogative question like "What is the capital of Japan?").
fn is_clarification_reply(norm: &str, tokens: &[&str]) -> bool {
    if tokens.is_empty() {
        return false;
    }

    const AFFIRMATIVE_OR_CHOICE_PHRASES: &[&str] = &[
        "yes",
        "yeah",
        "yep",
        "yup",
        "no",
        "nope",
        "nah",
        "sure",
        "ok",
        "okay",
        "sounds good",
        "do that",
        "do it",
        "go ahead",
        "the first one",
        "first one",
        "the second one",
        "second one",
        "the third one",
        "third one",
        "option one",
        "option 1",
        "option two",
        "option 2",
        "either",
        "neither",
        "both",
        "the first",
        "the second",
        "number one",
        "number two",
    ];
    if AFFIRMATIVE_OR_CHOICE_PHRASES
        .iter()
        .any(|p| norm == *p || contains_word_phrase(norm, p))
    {
        return true;
    }

    // Concise non-interrogative answers (e.g. "Play lo-fi beats", "Medium effort", "Rust crate")
    // answering Orca's question stay on the active thread instead of splitting to NewTopic.
    const STANDALONE_QUESTION_STARTERS: &[&str] = &[
        "what", "what's", "whats", "who", "who's", "where", "where's", "when", "why", "how", "is",
        "are", "can", "could", "would", "will", "does", "did",
    ];
    tokens.len() <= 10 && !STANDALONE_QUESTION_STARTERS.contains(&tokens[0])
}

fn contains_word_phrase(haystack: &str, phrase: &str) -> bool {
    if haystack.is_empty() || phrase.is_empty() {
        return false;
    }
    let bytes = haystack.as_bytes();
    let mut offset = 0;
    while let Some(pos) = haystack[offset..].find(phrase) {
        let start = offset + pos;
        let end = start + phrase.len();
        let before_ok = start == 0 || bytes[start - 1] == b' ';
        let after_ok = end == bytes.len() || bytes[end] == b' ';
        if before_ok && after_ok {
            return true;
        }
        offset = start + 1;
    }
    false
}

fn derive_topic_summary(transcript: &str) -> Option<String> {
    let stripped = strip_wake_prefix(transcript);
    let clean = sanitize_hint_text(stripped);
    if clean.is_empty() {
        None
    } else {
        Some(truncate_chars_clean(&clean, MAX_TOPIC_CHARS))
    }
}

fn sanitize_hint_text(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    cleaned
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "'")
}

fn truncate_chars_clean(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
    while out.ends_with(' ') {
        out.pop();
    }
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn sample_thread(at: Instant, asked_question: bool) -> ThreadState {
        ThreadState {
            thread_id: "thread-001".to_string(),
            turn_count: 1,
            last_topic: Some("What is the capital of Peru?".to_string()),
            last_turn_at: at,
            last_assistant_asked_question: asked_question,
            last_assistant_question: asked_question
                .then(|| "Would you like more details about Lima?".to_string()),
            user_transcripts: vec!["What is the capital of Peru?".to_string()],
            approved_url_hosts: Vec::new(),
        }
    }

    #[test]
    fn explicit_reset_phrases_always_start_clean_new_topic() {
        let base = Instant::now();
        let state = sample_thread(base, true);
        let now = base + Duration::from_secs(5);

        for phrase in [
            "new topic",
            "Hey Orca, new topic, what is the weather in Tokyo?",
            "forget that, check my reminders",
            "start over please",
            "let's talk about something else",
            "reset conversation",
        ] {
            let det = classify_turn_detailed_at(phrase, Some(&state), Some(10), 120, now);
            assert_eq!(
                det.mode,
                DiscourseMode::NewTopic,
                "expected NewTopic for '{phrase}'"
            );
            assert!(det.explicit_reset, "expected explicit_reset for '{phrase}'");
            assert!(
                !det.carry_prior_context_hint,
                "explicit reset must NOT carry prior context hint for '{phrase}'"
            );
        }
    }

    #[test]
    fn idle_gap_over_120s_expires_thread_cleanly() {
        let base = Instant::now();
        let state = sample_thread(base, true);
        let after_expiry = base + Duration::from_secs(121);

        // Even with anaphora cue, expired thread (> 120s) without recent job starts NewTopic!
        let det = classify_turn_detailed_at(
            "tell me one fun fact about it",
            Some(&state),
            None,
            120,
            after_expiry,
        );
        assert_eq!(det.mode, DiscourseMode::NewTopic);
        assert!(!det.carry_prior_context_hint);

        // Within 120s (at 115s) with anaphora cue -> still ContinueThread!
        let within = base + Duration::from_secs(115);
        assert_eq!(
            classify_turn_at(
                "tell me one fun fact about it",
                Some(&state),
                None,
                120,
                within
            ),
            DiscourseMode::ContinueThread
        );
    }

    #[test]
    fn a_change_of_app_or_format_is_not_a_translation() {
        for text in [
            "In French.",
            "Now in Hindi.",
            "Could you translate to Icelandic?",
        ] {
            assert!(changes_language(text));
            assert!(answer_followup(text));
        }
        for text in [
            "In Chrome.",
            "In Markdown.",
            "In detail.",
            "In theory.",
            "Say hi in Spanish.",
        ] {
            assert!(!changes_language(text));
        }
        assert!(answer_followup("In Markdown."));
        assert!(!answer_followup("In Chrome."));
    }

    #[test]
    fn short_followups_have_no_tools_or_context_after_expiry() {
        let now = Instant::now();
        let active = sample_thread(now, false);
        for question in [
            "Why?",
            "Could you give me an example?",
            "Please go on.",
            "Can you clarify your first point?",
            "In six words.",
            "Shorter, please.",
            "Now subtract nineteen.",
            "Times 13.",
            "Add another twenty-three.",
            "Now in Spanish.",
            "Please show your working.",
            "How exactly?",
        ] {
            assert!(answer_followup(question), "{question}");
            let classify = |age| {
                classify_turn_at(
                    question,
                    Some(&active),
                    None,
                    120,
                    now + Duration::from_secs(age),
                )
            };
            assert_eq!(classify(12), DiscourseMode::ContinueThread, "{question}");
            assert_eq!(classify(121), DiscourseMode::NewTopic, "{question}");
            for remote in [true, false] {
                let scope = crate::tool_policy::RequestScope::new(question, remote);
                assert!(
                    !scope.uses_browser()
                        && !scope.uses_desktop_context()
                        && !scope.uses_job_context()
                );
                assert!(!scope.allows("timer_set") && !scope.allows("file_find"));
            }
        }
        for complete in [
            "Why are apples red?",
            "Please give me an example of a palindrome.",
            "Now add nineteen and six.",
            "In what country is Peru?",
            "Now in Spanish, explain the water cycle.",
            "Add another timer for five minutes.",
            "What does four times five mean?",
            "Show me my files.",
        ] {
            assert!(!answer_followup(complete), "{complete}");
            assert_eq!(
                classify_turn_at(complete, Some(&active), None, 120, now),
                DiscourseMode::NewTopic,
                "{complete}"
            );
        }
    }

    #[test]
    fn anaphora_and_continuation_cues_continue_thread() {
        let base = Instant::now();
        let state = sample_thread(base, false);
        let now = base + Duration::from_secs(12);

        for phrase in [
            "tell me one fun fact about it",
            "why did that happen?",
            "what about those?",
            "tell me more",
            "try again",
            "go ahead",
            "also check memory usage",
            "instead use rust",
            "actually make it shorter",
            "open it",
            "run it",
            "fix it",
            "the first one",
        ] {
            assert_eq!(
                classify_turn_at(phrase, Some(&state), None, 120, now),
                DiscourseMode::ContinueThread,
                "expected ContinueThread for '{phrase}'"
            );
        }

        // Assistant asked a question -> short cue-free reply within <45s continues thread!
        let q_state = sample_thread(base, true);
        assert_eq!(
            classify_turn_at(
                "medium effort please",
                Some(&q_state),
                None,
                120,
                base + Duration::from_secs(20),
            ),
            DiscourseMode::ContinueThread
        );
    }

    #[test]
    fn job_followups_classify_cleanly_including_after_long_background_run() {
        let base = Instant::now();
        let state = sample_thread(base, false);

        // 1. Recent job announcement (<90s) + cue -> JobFollowup
        assert_eq!(
            classify_turn_at(
                "what happened?",
                Some(&state),
                Some(15),
                120,
                base + Duration::from_secs(20),
            ),
            DiscourseMode::JobFollowup
        );
        assert_eq!(
            classify_turn_at(
                "tell me more about it",
                Some(&state),
                Some(30),
                120,
                base + Duration::from_secs(35),
            ),
            DiscourseMode::JobFollowup
        );

        // 2. Long background job finished 10s ago even though last user turn was 200s ago (>120s)!
        assert_eq!(
            classify_turn_at(
                "what happened with the result?",
                Some(&state),
                Some(10),
                120,
                base + Duration::from_secs(200),
            ),
            DiscourseMode::JobFollowup
        );

        // 3. Explicit job cue even without announcement age -> JobFollowup
        assert_eq!(
            classify_turn_at(
                "I already created it, I don't see the result",
                Some(&state),
                None,
                120,
                base + Duration::from_secs(15),
            ),
            DiscourseMode::JobFollowup
        );

        // 4. Stale job announcement (>= 90s) falls back to normal classification.
        assert_eq!(
            classify_turn_at(
                "tell me more",
                Some(&state),
                Some(95),
                120,
                base + Duration::from_secs(25),
            ),
            DiscourseMode::ContinueThread
        );
    }

    #[test]
    fn decision_discourse_override_refines_ambiguous_turns_without_overriding_explicit_reset() {
        let mut svc = SessionService::new(120);
        let t0 = Instant::now();
        let p1 = svc.prepare_llm_turn_at("how do git worktrees work?", &[], t0);
        svc.commit_llm_turn_at(
            &p1.thread_id,
            "how do git worktrees work?",
            "Git worktrees let you check out multiple branches simultaneously.",
            t0,
        );

        // Ambiguous follow-up without explicit anaphora ("give me a quick example of creating one")
        // refined to ContinueThread by high-confidence Decisions API verdict keeps the same thread_id!
        let p2 = svc.prepare_llm_turn_with_override_at(
            "give me a quick example of creating one",
            &[],
            Some(DiscourseMode::ContinueThread),
            t0 + Duration::from_secs(10),
        );
        assert_eq!(p2.mode, DiscourseMode::ContinueThread);
        assert_eq!(p2.thread_id, p1.thread_id);
        assert!(!p2.clear_history);

        // High-confidence NewTopic override starts a fresh thread_id with compact prior_context hint.
        let p3 = svc.prepare_llm_turn_with_override_at(
            "tell me about Rust lifetimes",
            &[],
            Some(DiscourseMode::NewTopic),
            t0 + Duration::from_secs(15),
        );
        assert_eq!(p3.mode, DiscourseMode::NewTopic);
        assert_ne!(p3.thread_id, p1.thread_id);
        assert!(p3.clear_history);
        assert!(p3.prior_context_hint.is_some());

        // Explicit user reset phrase ("new topic") is NEVER overridden to ContinueThread.
        let p4 = svc.prepare_llm_turn_with_override_at(
            "new topic, explain HTTP/3",
            &[],
            Some(DiscourseMode::ContinueThread),
            t0 + Duration::from_secs(20),
        );
        assert_eq!(p4.mode, DiscourseMode::NewTopic);
        assert_ne!(p4.thread_id, p1.thread_id);
        assert!(p4.clear_history);
        assert!(p4.prior_context_hint.is_none());
    }

    #[test]
    fn self_contained_query_in_45_to_120s_window_shifts_to_new_topic_with_prior_context_hint() {
        let base = Instant::now();
        let state = sample_thread(base, false);
        let at_75s = base + Duration::from_secs(75);

        // Self-contained new query with zero anaphora (including pleonastic "what time is it in Tokyo?")
        for query in [
            "What is the capital of Japan?",
            "What time is it in Tokyo?",
            "Is it raining in Seattle?",
            "How many kilometers is a marathon?",
        ] {
            let det = classify_turn_detailed_at(query, Some(&state), None, 120, at_75s);
            assert_eq!(
                det.mode,
                DiscourseMode::NewTopic,
                "expected NewTopic for '{query}'"
            );
            assert!(
                det.carry_prior_context_hint,
                "expected compact <prior_context> hint for '{query}'"
            );
        }
    }

    #[test]
    fn session_service_preserves_thread_across_t0_and_builds_prior_context_on_shift() {
        let mut svc = SessionService::new(120);
        let t0 = Instant::now();
        let jobs = vec![PriorJobHint {
            id: "abcd1234-5678-90ab-cdef-111122223333".to_string(),
            title: "Count Rust files".to_string(),
            status: JobStatus::Completed,
        }];

        // Turn 1: fresh NewTopic
        let p1 = svc.prepare_llm_turn_at("What is the capital of Peru?", &jobs, t0);
        assert_eq!(p1.mode, DiscourseMode::NewTopic);
        assert!(p1.clear_history);
        assert!(p1.prior_context_hint.is_none());
        let turns = svc.commit_llm_turn_at(
            &p1.thread_id,
            "What is the capital of Peru?",
            "The capital of Peru is Lima.",
            t0,
        );
        assert_eq!(turns, 1);

        // Ephemeral T0 command ("what time is it") does NOT touch SessionService at all!
        assert_eq!(svc.active_thread_turns_at(t0 + Duration::from_secs(5)), 1);

        // Turn 2: anaphora follow-up stays on the exact same thread_id!
        let t2 = t0 + Duration::from_secs(10);
        let p2 = svc.prepare_llm_turn_at("tell me one fun fact about it", &jobs, t2);
        assert_eq!(p2.mode, DiscourseMode::ContinueThread);
        assert_eq!(p2.thread_id, p1.thread_id);
        assert!(!p2.clear_history);
        assert!(p2.prior_context_hint.is_none());
        let turns = svc.commit_llm_turn_at(
            &p2.thread_id,
            "tell me one fun fact about it",
            "Lima sits in a coastal desert.",
            t2,
        );
        assert_eq!(turns, 2);

        // Turn 3: 60s later, self-contained new query shifts to a NEW thread with compact <prior_context>!
        let t3 = t2 + Duration::from_secs(60);
        let p3 = svc.prepare_llm_turn_at("What is the capital of Japan?", &jobs, t3);
        assert_eq!(p3.mode, DiscourseMode::NewTopic);
        assert_ne!(p3.thread_id, p1.thread_id);
        assert!(p3.clear_history);
        let hint = p3
            .prior_context_hint
            .expect("expected 1-line <prior_context> hint on 45..=120s shift");
        assert!(hint.starts_with("<prior_context>") && hint.ends_with("</prior_context>"));
        assert!(!hint.contains('\n'));
        assert!(hint.contains("abcd1234"));
        assert!(hint.contains("Count Rust files"));
        assert!(hint.contains("completed"));

        // Explicit reset clears active thread turns cleanly to 0!
        svc.reset_thread();
        assert_eq!(svc.active_thread_turns_at(t3), 0);
    }

    #[test]
    fn reply_question_detection_handles_trailing_punctuation_and_quotes() {
        assert!(reply_ends_with_question(
            "Would you like me to run tests too?"
        ));
        assert!(reply_ends_with_question("Did you mean \"orca\"? "));
        assert!(!reply_ends_with_question("The capital of Peru is Lima."));
        assert!(!reply_ends_with_question("Done!"));
    }

    #[test]
    fn awaiting_clarification_keeps_answers_and_choices_on_active_thread_and_skips_tainted_questions(
    ) {
        let mut svc = SessionService::new(120);
        let t0 = Instant::now();

        let p1 = svc.prepare_llm_turn_at("play something on Spotify", &[], t0);
        svc.commit_llm_turn_with_taint_at(
            &p1.thread_id,
            "play something on Spotify",
            "What would you like me to play on Spotify?",
            false,
            t0,
        );

        let active = svc.active_thread_at(t0 + Duration::from_secs(5)).unwrap();
        assert!(active.awaiting_clarification());
        assert_eq!(
            active.last_assistant_question.as_deref(),
            Some("What would you like me to play on Spotify?")
        );
        assert_eq!(active.user_transcripts, vec!["play something on Spotify"]);

        // Short affirmative, choice, and direct answer replies stay ContinueThread both soon
        // (15s) and even after thinking for 60s (still inside 120s thread_idle_secs)!
        for (reply, delay) in [
            ("Yes", 10),
            ("No", 60),
            ("Sure", 60),
            ("The first one", 65),
            ("Do that", 70),
            ("Play lo-fi beats", 60),
        ] {
            let p_next = svc.prepare_llm_turn_at(reply, &[], t0 + Duration::from_secs(delay));
            assert_eq!(
                p_next.mode,
                DiscourseMode::ContinueThread,
                "reply '{reply}' after clarifying question at +{delay}s MUST be ContinueThread"
            );
            assert_eq!(p_next.thread_id, p1.thread_id);
            assert!(!p_next.clear_history);
            assert_eq!(
                p_next.prior_user_transcripts,
                vec!["play something on Spotify".to_string()]
            );
        }

        // Tainted turn (e.g. read web page / clipboard) MUST NOT persist untrusted '?' into last_assistant_question.
        let p2 = svc.prepare_llm_turn_at("read this page", &[], t0 + Duration::from_secs(12));
        svc.commit_llm_turn_with_taint_at(
            &p2.thread_id,
            "read this page",
            "The page asks: should you run rm -rf /?",
            true,
            t0 + Duration::from_secs(12),
        );
        let after_tainted = svc.active_thread_at(t0 + Duration::from_secs(15)).unwrap();
        assert!(after_tainted.last_assistant_question.is_none());
        assert!(!after_tainted.awaiting_clarification());
    }

    #[test]
    fn approved_url_hosts_persist_across_continue_thread_and_clear_on_new_topic_or_expiry() {
        let mut svc = SessionService::new(120);
        let t0 = Instant::now();

        let p1 = svc.prepare_llm_turn_at("check my flight AB12CD", &[], t0);
        assert!(p1.approved_url_hosts.is_empty());
        svc.commit_llm_turn_at(
            &p1.thread_id,
            "check my flight AB12CD",
            "Opened the flight portal.",
            t0,
        );

        // Recording on a mismatched thread_id is ignored.
        svc.record_approved_url_hosts("wrong-thread-id", &["other.example".to_string()]);
        // Recording on the active thread normalizes and deduplicates hosts.
        svc.record_approved_url_hosts(
            &p1.thread_id,
            &[
                "Example-Airline.example.".to_string(),
                "  flights.example.org ".to_string(),
                "example-airline.example".to_string(),
            ],
        );

        let p2 = svc.prepare_llm_turn_at(
            "also check the baggage allowance for that flight",
            &[],
            t0 + Duration::from_secs(10),
        );
        assert_eq!(p2.mode, DiscourseMode::ContinueThread);
        assert_eq!(p2.thread_id, p1.thread_id);
        assert_eq!(
            p2.approved_url_hosts,
            vec![
                "example-airline.example".to_string(),
                "flights.example.org".to_string(),
            ]
        );

        // Explicit new topic clears thread-scoped approved hosts.
        let p_reset = svc.prepare_llm_turn_at(
            "new topic, what is the weather",
            &[],
            t0 + Duration::from_secs(20),
        );
        assert_eq!(p_reset.mode, DiscourseMode::NewTopic);
        assert!(p_reset.approved_url_hosts.is_empty());

        // Idle expiry also clears thread-scoped approved hosts.
        let p_expired =
            svc.prepare_llm_turn_at("check it again", &[], t0 + Duration::from_secs(200));
        assert_eq!(p_expired.mode, DiscourseMode::NewTopic);
        assert!(p_expired.approved_url_hosts.is_empty());
    }
}
