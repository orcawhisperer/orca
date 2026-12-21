//! Typed interpretation of the versioned X composer guard from the MV3 isolated world.
//! Page labels and model suggestions alone never create a voice-eligible review.

use super::guard::{detect_sensitive_url_path, tokenize_ascii_words};
use super::protocol::{BrowserSnapshot, PostReview, SnapshotAction};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use url::Url;

// A single action owns its copy and result. Neither enters the tool arguments,
// provider responses, the ledger or the shared browser manager.
pub(crate) enum PostOutcome {
    Prepared(String),
    Submitted,
}

tokio::task_local! {
    static POST_CONTEXT: (Option<String>, std::cell::Cell<Option<PostOutcome>>);
}

pub(crate) async fn with_post_context<T>(
    copy: Option<String>,
    action: impl std::future::Future<Output = T>,
) -> (T, Option<PostOutcome>) {
    POST_CONTEXT
        .scope((copy, Default::default()), async move {
            let result = action.await;
            (result, POST_CONTEXT.with(|(_, out)| out.take()))
        })
        .await
}

pub(super) fn requested_copy() -> Option<String> {
    POST_CONTEXT
        .try_with(|(copy, _)| copy.clone())
        .ok()
        .flatten()
}

pub(super) fn record(outcome: PostOutcome) {
    let _ = POST_CONTEXT.try_with(|(_, out)| out.set(Some(outcome)));
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Composer {
    Open,
    Edit(String),
    Submit(PostReview, u64),
    Unsupported,
}

pub(super) fn on_x(origin: &str) -> bool {
    matches!(
        origin,
        "https://x.com" | "https://twitter.com" | "https://www.x.com" | "https://www.twitter.com"
    )
}

pub(super) fn identify(snap: &BrowserSnapshot, target: &SnapshotAction) -> Option<Composer> {
    if !on_x(&snap.origin) {
        return None;
    }
    let id = target.node_id?;
    let guard = snap.guards.get(&id.to_string())?.as_array()?;
    let evidence = guard.get(14)?.as_array()?;
    if evidence.first()?.as_str()? != "x-compose-v1" {
        return None;
    }
    let url = Url::parse(&snap.url).ok()?;
    if url.origin().ascii_serialization() != snap.origin
        || detect_sensitive_url_path(&snap.url).is_some()
        || guard[0].as_u64() != Some(id)
        || guard[1].as_str() != target.role.as_deref()
    {
        return Some(Composer::Unsupported);
    }
    let kind = evidence.get(1).and_then(|x| x.as_str());
    let role = target.role.as_deref();
    Some(match (kind, role, target.kind.as_str()) {
        (Some("open"), Some("link"), "click") if guard[12] == "/compose/post" => Composer::Open,
        (Some("edit"), Some("textbox"), "click" | "type_text") => {
            let text = evidence.get(2)?.as_str()?;
            Composer::Edit(text.to_owned())
        }
        (Some("submit"), Some("button"), "click")
            if matches!(url.path(), "/home" | "/compose/post") && evidence.len() == 6 =>
        {
            let account = evidence[2].as_str().unwrap_or_default();
            let audience = evidence[3].as_str();
            let text = evidence[4].as_str().unwrap_or_default();
            let Some(editor_id) = evidence[5].as_u64() else {
                return Some(Composer::Unsupported);
            };
            let has_handle = account.strip_prefix('@').is_some_and(|handle| {
                (1..=15).contains(&handle.len())
                    && handle
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            });
            let matched_editor = snap.actions.iter().any(|editor| {
                editor.node_id == Some(editor_id)
                    && editor.kind == "type_text"
                    && editor.role.as_deref() == Some("textbox")
                    && snap.guards.get(&editor_id.to_string()).is_some_and(|g| {
                        g[14][0] == "x-compose-v1" && g[14][1] == "edit" && g[14][2] == text
                    })
            });
            if !has_handle
                || !matched_editor
                || text.trim().is_empty()
                || text.chars().count() > 1024
                || text.chars().any(|c| c.is_control() && c != '\n')
                || (!evidence[3].is_null()
                    && !audience.is_some_and(|s| {
                        !s.trim().is_empty()
                            && s.chars().count() <= 80
                            && !s.chars().any(char::is_control)
                    }))
            {
                Composer::Unsupported
            } else {
                Composer::Submit(
                    PostReview {
                        account: account.to_owned(),
                        audience: audience.map(str::to_owned),
                        text: text.to_owned(),
                    },
                    editor_id,
                )
            }
        }
        _ => Composer::Unsupported,
    })
}

/// This guard can only pause a submission. Positive results still require local approval.
pub(super) fn publish_requested(goal: &str) -> bool {
    let lower = goal.to_ascii_lowercase();
    // Keep quoted copy and phrases such as “without hashtags” out of intent matching.
    let words = tokenize_ascii_words(lower.split(['"', '“']).next().unwrap_or_default());
    let dispatch = |word: &str| matches!(word, "tweet" | "publish" | "post" | "send" | "share");
    if words.windows(2).any(|w| {
        matches!(w[0], "without" | "never" | "not" | "dont" | "t" | "no")
            && (dispatch(w[1]) || matches!(w[1], "posting" | "sending" | "publishing" | "tweeting"))
    }) {
        return false;
    }
    for (idx, word) in words.iter().enumerate() {
        if matches!(*word, "saying" | "exactly" | "containing") {
            break;
        }
        if dispatch(word)
            && (idx == 0
                || (idx == 2 && words[0] == "on" && matches!(words[1], "x" | "twitter"))
                || matches!(
                    words[idx - 1],
                    "please" | "you" | "now" | "to" | "then" | "and"
                ))
        {
            // “Write a post on X” and “compose a tweet” use nouns, not directives.
            return true;
        }
    }
    false
}

pub(super) fn receipt_matches(origin: &str, review: &PostReview, raw: &str) -> bool {
    let Some(path) = raw
        .strip_prefix(origin)
        .and_then(|rest| rest.strip_prefix('/'))
    else {
        return false;
    };
    let Some((account, id)) = path.split_once("/status/") else {
        return false;
    };
    on_x(origin)
        && account.eq_ignore_ascii_case(review.account.trim_start_matches('@'))
        && (1..=20).contains(&id.len())
        && id.bytes().all(|b| b.is_ascii_digit())
}

/// Shared by concurrent browser jobs. Never store the draft in the retry cache.
#[derive(Default, Clone)]
pub(super) struct PostAttempts(Arc<Mutex<HashMap<String, Option<Instant>>>>);

pub(super) struct Reservation {
    attempts: PostAttempts,
    key: String,
    dispatched: bool,
}

impl PostAttempts {
    pub(super) fn reserve(&self, review: &PostReview) -> Option<Reservation> {
        let key = super::guard::sha256_hex(
            format!("{}\0{}", review.account.to_ascii_lowercase(), review.text).as_bytes(),
        );
        let mut held = self.0.lock().unwrap_or_else(|e| e.into_inner());
        held.retain(|_, at| at.is_none_or(|time| time.elapsed() < Duration::from_secs(600)));
        if held.contains_key(&key) || held.len() >= 64 {
            return None;
        }
        held.insert(key.clone(), None);
        Some(Reservation {
            attempts: self.clone(),
            key,
            dispatched: false,
        })
    }
}

impl Reservation {
    /// Called before the first await on the RPC. Transport loss may hide a successful click.
    pub(super) fn dispatched(&mut self) {
        self.dispatched = true;
    }

    /// Only a definitive pre-click rejection can release a dispatched reservation.
    pub(super) fn rejected(&mut self) {
        self.dispatched = false;
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut held = self.attempts.0.lock().unwrap_or_else(|e| e.into_inner());
        if self.dispatched {
            held.insert(self.key.clone(), Some(Instant::now()));
        } else {
            held.remove(&self.key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attempt_reservations_distinguish_cancel_from_uncertain_dispatch() {
        let review = PostReview {
            account: "@river_demo".into(),
            audience: None,
            text: "Test only".into(),
        };
        let attempts = PostAttempts::default();
        let hold = attempts.reserve(&review).unwrap();
        assert!(attempts.clone().reserve(&review).is_none());
        drop(hold);
        let mut stale = attempts.reserve(&review).unwrap();
        stale.dispatched();
        stale.rejected();
        drop(stale);
        let mut sent = attempts.reserve(&review).unwrap();
        sent.dispatched();
        drop(sent);
        assert!(attempts.reserve(&review).is_none());
        let mut edited = review;
        edited.text.push('!');
        assert!(attempts.reserve(&edited).is_some());
    }

    #[test]
    fn composing_a_draft_is_not_an_instruction_to_publish() {
        for goal in [
            "Write a tweet",
            "Draft a post",
            "Draft but do not publish",
            "Compose a tweet without posting it",
            "Read a tweet",
            "Open the tweet",
            "Do not publish",
            "Write a new X post",
        ] {
            assert!(!publish_requested(goal), "{goal}");
        }
        for goal in [
            "Post this on X",
            "Tweet exactly Hello",
            "Post the draft",
            "Write a tweet and publish it",
            "Go to X and post without hashtags",
            "Post exactly “Don’t post that”",
        ] {
            assert!(publish_requested(goal), "{goal}");
        }
    }
}
