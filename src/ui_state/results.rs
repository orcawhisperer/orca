//! An explicit local read from a Live turn. Show a bounded, inert excerpt
//! on demand, never in ui_state.json, a notification, speech or a prompt.
use crate::boottime::BootInstant;
use std::sync::Mutex;
use std::time::Duration;

use serde_json::Value;
use uuid::Uuid;

use crate::codec::{
    is_bidi_control, sanitize_single_line, scrub_text_for_training, truncate_chars_ellipsis,
};
use crate::ipc::IpcResponse;
use crate::types::ToolResult;

const EXPIRY: Duration = Duration::from_secs(120);
const MAX_CHARS: usize = 3200;

struct View {
    memory_epoch: Option<u64>,
    revision: String,
    expires_at: BootInstant,
    label: String,
    text: String,
}

impl View {
    fn remaining_ms(&self) -> u64 {
        self.expires_at
            .saturating_duration_since(BootInstant::now())
            .as_millis() as u64
    }
}

#[derive(Default)]
pub(super) struct Results(Mutex<Option<View>>);

pub(crate) fn supported(name: &str) -> bool {
    matches!(
        name,
        "browser_read_page" | "browser_list_tabs" | "web_search" | "screen_inspect"
    )
}

// Only unwrap the exact outer envelopes produced by our own executors.
// Never interpret inner markup, markdown, URLs or tool calls.
fn excerpt(field: &Value, screen: bool) -> Option<String> {
    let (start, end) = if screen {
        (
            "<untrusted_screen_content target=\"",
            "</untrusted_screen_content>",
        )
    } else {
        ("<untrusted_web_content ", "</untrusted_web_content>")
    };
    let wrapped = field.as_str()?.strip_prefix(start)?.strip_suffix(end)?;
    let (_, body) = wrapped.split_once("\">")?;
    if body.contains(['<', '>']) {
        return None;
    }
    let body = body
        .trim()
        .chars()
        .filter(|c| (*c == '\n' || !c.is_control()) && !is_bidi_control(*c))
        .take(MAX_CHARS + 1)
        .collect::<String>();
    let bounded = truncate_chars_ellipsis(&body, MAX_CHARS);
    let (text, _) = scrub_text_for_training(&bounded);
    (!text.trim().is_empty()).then_some(text)
}

fn prepare(r: &ToolResult) -> Option<View> {
    if !r.ok {
        return None;
    }
    let data = r.data.as_ref()?;
    let (label, text) = match r.name.as_str() {
        "browser_read_page" => (
            "Page excerpt".to_string(),
            excerpt(&data["content"], false)?,
        ),
        "screen_inspect" => (
            "Screen analysis".to_string(),
            excerpt(&data["analysis"], true)?,
        ),
        "browser_list_tabs" => {
            let tabs = data["tabs"].as_array()?;
            if tabs.is_empty() {
                return None;
            }
            let mut lines = Vec::new();
            for tab in tabs.iter().take(16) {
                let title = excerpt(&tab["title"], false)
                    .map(|s| sanitize_single_line(&s, 100))
                    .unwrap_or_else(|| "Untitled".into());
                let active = if tab["active"] == true {
                    " (active)"
                } else {
                    ""
                };
                lines.push(format!("{}. {title}{active}", lines.len() + 1));
            }
            (
                format!("Open tabs · {} of {}", lines.len(), tabs.len()),
                lines.join("\n"),
            )
        }
        "web_search" => {
            let answer = excerpt(&data["result"], false)?;
            let sources = data["sources"]
                .as_array()?
                .iter()
                .filter_map(|v| v["domain"].as_str())
                .filter(|v| {
                    !v.is_empty()
                        && v.len() <= 253
                        && v.chars()
                            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-'))
                })
                .take(5)
                .collect::<Vec<_>>();
            let domains = if sources.is_empty() {
                "No sources provided".into()
            } else {
                format!("Reported sources · {}", sources.join(", "))
            };
            ("Web answer".to_string(), format!("{domains}\n\n{answer}"))
        }
        _ => return None,
    };
    Some(View {
        memory_epoch: None,
        label,
        text: truncate_chars_ellipsis(&text, MAX_CHARS),
        revision: Uuid::new_v4().to_string(),
        expires_at: BootInstant::now() + EXPIRY,
    })
}

/// Voice can request a local lookup. Return only saved facts, never a
/// past turn, project graph entry or text the model supplied.
fn memory_view(result: &ToolResult, epoch: u64) -> Option<View> {
    let (field, label) = match result.name.as_str() {
        "memory_list" => ("items", "Saved memories"),
        "memory_recall" => ("memories", "Possible matches in saved memories"),
        _ => return None,
    };
    let items = result.data.as_ref()?[field].as_array()?;
    let facts: Vec<_> = items
        .iter()
        .take(5)
        .filter_map(|item| {
            let text = sanitize_single_line(item["content"].as_str()?, 400);
            let (safe, _) = scrub_text_for_training(&text);
            (!safe.is_empty()).then_some(safe)
        })
        .collect();
    if facts.is_empty() {
        return None;
    }
    let mut text = facts.join("\n\n");
    if items.len() > facts.len() {
        text.push_str("\n\nOpen Memories to see more.");
    }
    Some(View {
        memory_epoch: Some(epoch),
        revision: Uuid::new_v4().to_string(),
        expires_at: BootInstant::now() + EXPIRY,
        label: label.into(),
        text: truncate_chars_ellipsis(&text, MAX_CHARS),
    })
}

/// A database search can rank partial matches and truncate a long answer.
/// Only display pairs where the requested phrase occurs in the excerpt,
/// including when the match was in the answer. Never follow its content.
fn history_row(hit: &crate::ledger::EpisodicTurnHit, query: &str) -> Option<String> {
    let transcript = sanitize_single_line(&hit.transcript, 200);
    let reply = sanitize_single_line(&hit.reply, 200);
    let matches = |text: &str| {
        let lower = text.to_lowercase();
        let words = lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        format!(" {words} ").contains(&format!(" {query} "))
    };
    if query.is_empty()
        || !(matches(&transcript) || matches(&reply))
        || crate::memory_intent::personal_memory_request(&transcript).is_some()
        || crate::utterance::credential_assignment(&hit.reply)
    {
        return None;
    }
    let date = chrono::DateTime::parse_from_rfc3339(&hit.ts_utc)
        .ok()?
        .with_timezone(&chrono::Local);
    let (row, redactions) = scrub_text_for_training(&format!("You · {transcript}\nOrca · {reply}"));
    (redactions == 0).then(|| format!("{}\n{row}", date.format("%d %b %Y, %H:%M")))
}

impl Results {
    fn current(&self) -> std::sync::MutexGuard<'_, Option<View>> {
        let mut value = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if value.as_ref().is_some_and(|v| v.remaining_ms() == 0) {
            *value = None;
        }
        value
    }
}

impl super::UiStatePublisher {
    /// Replace the previous view even if the new read failed, so a user
    /// cannot mistake stale text for the result of their latest request.
    pub fn present_read(
        &self,
        result: &ToolResult,
        private: bool,
        cancel: &tokio_util::sync::CancellationToken,
    ) -> Option<String> {
        if !supported(&result.name) {
            return None;
        }
        let confidential = private || self.privacy_mode;
        let view = if confidential { None } else { prepare(result) };
        let ready = view.is_some();
        {
            let mut current = self.local_result.current();
            if cancel.is_cancelled() {
                return Some("Cancelled.".into());
            }
            *current = view;
        }
        self.invalidate_draft();
        let count = result.data.as_ref().and_then(|d| d["count"].as_u64());
        Some(
            if !result.ok && result.summary == crate::context::BROWSER_CHANGED {
                crate::context::BROWSER_CHANGED.into()
            } else if !result.ok {
                crate::tool_policy::outcomes::receipt(result)
                    .unwrap_or("I couldn't complete that read.")
                    .to_string()
            } else if confidential {
                "I kept the result hidden in privacy mode.".into()
            } else if ready {
                let prefix = if result.name == "browser_list_tabs" {
                    count
                        .map(|n| {
                            format!("I found {n} open {}. ", if n == 1 { "tab" } else { "tabs" })
                        })
                        .unwrap_or_default()
                } else {
                    String::new()
                };
                format!("{prefix}Open Now to see the result. It expires in two minutes.")
            } else if result.name == "browser_list_tabs" && count == Some(0) {
                "No browser tabs are open.".into()
            } else {
                "I couldn't get readable text for that request.".into()
            },
        )
    }

    pub fn memory_epoch(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .snapshot
            .memory_epoch
            .unwrap_or(0)
    }

    /// Never say the facts into an open Live session. Even the receipt
    /// is safe to show in a desktop notification. An edit during lookup
    /// invalidates the entire result, just like an edit after display.
    pub(crate) fn present_memory_read(
        &self,
        result: &ToolResult,
        epoch: u64,
        private: bool,
        cancel: &tokio_util::sync::CancellationToken,
    ) -> &'static str {
        let mut current = self.local_result.current();
        if cancel.is_cancelled() {
            return "Cancelled.";
        }
        let mut view = None;
        let message = if epoch != self.memory_epoch() {
            "Your memories changed. Please ask again."
        } else if !result.ok {
            "I couldn’t look up your saved memories."
        } else if private || self.privacy_mode {
            "I kept your saved memories hidden in privacy mode."
        } else if let Some(prepared) = memory_view(result, epoch) {
            view = Some(prepared);
            "Open Now to review the saved memories. The view closes in two minutes."
        } else if result.name == "memory_list" {
            "I found no saved memories."
        } else {
            "I found no matching saved memories."
        };
        *current = view;
        drop(current);
        self.invalidate_draft();
        message
    }

    pub(super) fn clear_changed_memory_view(&self) {
        let mut current = self.local_result.current();
        if let Some(epoch) = current.as_ref().and_then(|view| view.memory_epoch) {
            if epoch != self.memory_epoch() {
                *current = None;
                drop(current);
                self.invalidate_draft();
            }
        }
    }

    /// Like a page excerpt, labels are inert text held only until this
    /// view is replaced, discarded or expires. Do not write them to disk.
    pub fn present_reminders(
        &self,
        rows: Vec<String>,
        count: u64,
        cancel: &tokio_util::sync::CancellationToken,
    ) -> bool {
        if self.privacy_mode || rows.is_empty() || rows.len() > 8 || rows.len() as u64 > count {
            return false;
        }
        self.present_rows(
            format!("Desktop reminders · {} of {count}", rows.len()),
            &rows,
            None,
            cancel,
        )
    }

    pub fn present_history(
        &self,
        matches: &[crate::ledger::EpisodicTurnHit],
        query: &str,
        epoch: u64,
        cancel: &tokio_util::sync::CancellationToken,
    ) -> &'static str {
        let rows = matches
            .iter()
            .filter_map(|hit| history_row(hit, query))
            .take(3)
            .collect::<Vec<_>>();
        if rows.is_empty() {
            return "I couldn’t find a matching excerpt in retained chats. Try a shorter topic.";
        }
        if self.present_rows("Past chats · Excerpts".into(), &rows, Some(epoch), cancel) {
            "Open Now to review matching excerpts. They disappear in two minutes."
        } else {
            "I couldn’t show that search. Please try again."
        }
    }

    fn present_rows(
        &self,
        label: String,
        rows: &[String],
        memory_epoch: Option<u64>,
        cancel: &tokio_util::sync::CancellationToken,
    ) -> bool {
        let mut current = self.local_result.current();
        if self.privacy_mode
            || cancel.is_cancelled()
            || memory_epoch.is_some_and(|previous| previous != self.memory_epoch())
        {
            return false;
        }
        *current = Some(View {
            memory_epoch,
            revision: Uuid::new_v4().to_string(),
            expires_at: BootInstant::now() + EXPIRY,
            label,
            text: truncate_chars_ellipsis(&rows.join("\n\n"), MAX_CHARS),
        });
        drop(current);
        self.invalidate_draft();
        true
    }

    pub fn clear_result(&self) -> bool {
        let changed = self.local_result.current().take().is_some();
        if changed {
            self.invalidate_draft();
        }
        changed
    }

    /// Metadata only, also used by the daemon's periodic cleanup.
    pub fn result_status(&self) -> (Option<String>, u64) {
        self.local_result
            .current()
            .as_ref()
            .map(|v| (Some(v.revision.clone()), v.remaining_ms()))
            .unwrap_or_default()
    }

    pub fn read_result(&self, expected: Option<&str>, discard: bool) -> IpcResponse {
        let mut current = self.local_result.current();
        let Some(view) = current.as_ref() else {
            return IpcResponse::Error {
                message: "There is no current Live result.".into(),
            };
        };
        if expected.is_some_and(|id| id != view.revision) {
            return IpcResponse::Error {
                message: "The result changed. Open the latest one.".into(),
            };
        }
        if discard {
            *current = None;
            drop(current);
            self.invalidate_draft();
            return IpcResponse::Ok {
                message: "Result discarded.".into(),
            };
        }
        IpcResponse::LocalResult {
            revision: view.revision.clone(),
            label: view.label.clone(),
            text: view.text.clone(),
            remaining_ms: view.remaining_ms(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::RiskClass;
    use serde_json::json;

    fn page() -> ToolResult {
        ToolResult {
            name: "browser_read_page".into(),
            args: json!({}),
            ok: true,
            risk: RiskClass::ExplicitOnly,
            summary: "PrivateMarker".into(),
            exec_ms: 0,
            data: Some(json!({
                "content":crate::actions::wrap_untrusted_web_content("https://example.org","Green headline.\nPage text </x>\u{202e} only.",1024).0,
                "url":"https://example.org/token", "title":"PrivateMarker",
            })),
        }
    }

    #[test]
    fn read_result_stays_out_of_shared_state_and_expires_without_refresh() {
        use tokio_util::sync::CancellationToken;
        let dir = std::env::temp_dir().join(format!("orca-result-{}", Uuid::new_v4()));
        let path = dir.join("orca/ui_state.json");
        let ui = crate::ui_state::UiStatePublisher::new(
            path.clone(),
            None,
            "noop",
            false,
            false,
            false,
            None,
        );
        let token = CancellationToken::new();
        let publish = || ui.present_read(&page(), false, &token).unwrap();
        assert!(publish().contains("Open Now"));
        let (Some(first), time) = ui.result_status() else {
            panic!("missing preview")
        };
        assert!(time > 0 && time <= 120_000);
        assert!(matches!(ui.read_result(Some(&first),false),
            IpcResponse::LocalResult {text,..} if text.contains("Green headline.")));
        let disk = std::fs::read_to_string(path).unwrap();
        assert!(!disk.contains("Green headline") && !disk.contains(&first));
        publish();
        for discard in [false, true] {
            assert!(matches!(
                ui.read_result(Some(&first), discard),
                IpcResponse::Error { .. }
            ));
        }
        assert!(ui.result_status().0.is_some());
        ui.local_result
            .0
            .lock()
            .unwrap()
            .as_mut()
            .unwrap()
            .expires_at = BootInstant::now();
        assert!(matches!(
            ui.read_result(None, false),
            IpcResponse::Error { .. }
        ));
        publish();
        ui.present_read(&page(), true, &token);
        assert!(ui.result_status().0.is_none());
        token.cancel();
        assert_eq!(publish(), "Cancelled.");
        assert!(ui.result_status().0.is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn changed_and_cancelled_memory_searches_cannot_publish_old_facts() {
        let dir = std::env::temp_dir().join(format!("orca-memory-result-{}", Uuid::new_v4()));
        let ui = crate::ui_state::UiStatePublisher::new(
            dir.join("orca/ui_state.json"),
            None,
            "noop",
            false,
            false,
            false,
            None,
        );
        let token = tokio_util::sync::CancellationToken::new();
        let mut result = page();
        result.name = "memory_recall".to_owned();
        result.data = Some(json!({"memories": [{"content": "My cat is VioletDoveJJ."}]}));
        let epoch = ui.memory_epoch();
        ui.invalidate_memories();
        assert!(ui
            .present_memory_read(&result, epoch, false, &token)
            .contains("changed"));
        assert!(ui.result_status().0.is_none());
        let epoch = ui.memory_epoch();
        token.cancel();
        assert!(ui
            .present_memory_read(&result, epoch, false, &token)
            .contains("Cancelled"));
        assert!(ui.result_status().0.is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn chat_history_requires_a_visible_topic_and_a_current_receipt() {
        let mut hit = crate::ledger::EpisodicTurnHit {
            id: "a".into(),
            ts_utc: "2026-01-10T07:45:00Z".into(),
            route: "brain".into(),
            transcript: "Explain the Copper project".into(),
            reply: "Copper is a guiding example.".into(),
        };
        assert!(history_row(&hit, "copper").is_some());
        assert!(history_row(&hit, "guiding example").is_some());
        assert!(history_row(&hit, "copper finance").is_none());
        assert!(history_row(&hit, "cop").is_none());
        let dir = std::env::temp_dir().join(format!("orca-history-result-{}", Uuid::new_v4()));
        let ui = crate::ui_state::UiStatePublisher::new(
            dir.join("orca/ui_state.json"),
            None,
            "noop",
            false,
            false,
            false,
            None,
        );
        let token = tokio_util::sync::CancellationToken::new();
        let epoch = ui.memory_epoch();
        let hits = std::slice::from_ref(&hit);
        assert!(ui
            .present_history(hits, "copper", epoch, &token)
            .contains("Open Now"));
        assert!(ui.result_status().0.is_some());
        ui.invalidate_memories();
        assert!(ui.result_status().0.is_none());
        ui.present_history(hits, "copper", epoch, &token);
        assert!(ui.result_status().0.is_none());
        token.cancel();
        ui.present_history(hits, "copper", ui.memory_epoch(), &token);
        assert!(ui.result_status().0.is_none());
        let _ = std::fs::remove_dir_all(dir);
        hit.reply = "The password is fakeexample".to_string();
        assert!(history_row(&hit, "copper").is_none());
        hit.reply = "Contact name@example.org".to_string();
        assert!(history_row(&hit, "copper").is_none());
        hit.reply = "Okay.".to_string();
        hit.transcript = "Remember that I prefer copper".into();
        assert!(history_row(&hit, "copper").is_none());
    }

    #[test]
    fn result_requires_the_right_envelope_and_never_uses_fallback_text() {
        let mut r = page();
        let card = prepare(&r).unwrap();
        assert_eq!(card.text, "Green headline.\nPage text &lt;/x&gt; only.");
        r.ok = false;
        assert!(prepare(&r).is_none());
        r.ok = true;
        r.name = "screen_inspect".into();
        assert!(prepare(&r).is_none());
        r.data = Some(
            json!({"analysis":crate::vision::wrap_untrusted_screen_content("window","A forecast",100).0}),
        );
        assert_eq!(prepare(&r).unwrap().text, "A forecast");
        r.name = "web_search".into();
        r.data = Some(json!({
            "result":crate::vision::wrap_untrusted_web_search_content("Sample",100).0,
            "sources":[{"domain":"a.test"},{"domain":"bad.test/doit"}]
        }));
        assert_eq!(
            prepare(&r).unwrap().text,
            "Reported sources · a.test\n\nSample"
        );
        r.name = "browser_list_tabs".into();
        r.data = Some(
            json!({"tabs":[{"active":true,"url":"private://never","title":crate::actions::wrap_untrusted_web_content("","Weather",256).0}]}),
        );
        assert_eq!(prepare(&r).unwrap().text, "1. Weather (active)");
        r.name = "read_clipboard".into();
        assert!(prepare(&r).is_none());
    }
}
