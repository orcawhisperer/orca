//! Read-only guidance never enters the browser planner. Only the requested
//! label goes to the isolated extension world. No page text comes back.
use super::{BrowserManager, RpcRequestPayload};
use crate::context::{FocusTarget, BROWSER_CHANGED};
use std::sync::{Arc, Weak};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

const UNCONFIRMED: &str =
    "I couldn't verify a highlight on the original page. I didn't click anything.";
pub const DISCONNECTED: &str = "Open the page in a browser with the Orca extension connected, then ask me to point to a control.";

impl BrowserManager {
    /// A later turn can revoke only its predecessor's marker.
    pub fn cancel_guide(&self) -> bool {
        if let Some(guide) = self
            .guide
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .and_then(|weak: Weak<CancellationToken>| weak.upgrade())
        {
            guide.cancel();
            true
        } else {
            false
        }
    }

    pub async fn guide_control(
        &self,
        label: String,
        role: Option<&'static str>,
        focus: &FocusTarget,
        cancel: &CancellationToken,
    ) -> &'static str {
        let Some(hello) = self.status().hello else {
            return DISCONNECTED;
        };
        if !hello.capabilities.iter().any(|c| c == "guide_control") {
            return "Reload the updated Orca browser extension to use the page guide.";
        }
        if !focus.browser_current().await || cancel.is_cancelled() {
            return BROWSER_CHANGED;
        }
        let manager = self.for_active_input(focus.started_ms());
        let Ok(tab) = manager.get_active_tab(cancel).await else {
            return BROWSER_CHANGED;
        };
        if !tab.active || tab.tab_id <= 0 || !focus.browser_current().await || cancel.is_cancelled()
        {
            return BROWSER_CHANGED;
        }
        let tab_id = tab.tab_id;
        let guide_id = uuid::Uuid::new_v4().to_string();
        let stop = Arc::new(cancel.child_token());
        if let Some(previous) = self
            .guide
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replace(Arc::downgrade(&stop))
            .and_then(|weak| weak.upgrade())
        {
            previous.cancel();
        }
        let (tx, rx) = tokio::sync::oneshot::channel();
        // Await the extension acknowledgement even if the user cancelled the
        // turn during injection. Send cleanup *after* creation, by exact ID.
        tokio::spawn(async move {
            if stop.is_cancelled() {
                return;
            }
            let command = RpcRequestPayload::GuideControl {
                tab_id,
                guide_id: guide_id.clone(),
                label,
                role: role.map(str::to_string),
            };
            let answer = manager
                .send_rpc_with_timeout(command, 2000, &CancellationToken::new())
                .await;
            let status = answer
                .as_ref()
                .ok()
                .filter(|data| {
                    data["tab_id"].as_i64() == Some(tab_id)
                        && data["guide_id"].as_str() == Some(&guide_id)
                })
                .and_then(|data| data["status"].as_str());
            let reply = match status {
                Some("shown")=>"I outlined the control. You can click it when you’re ready.",
                Some("multiple")=>"Several controls have that label. Try a more specific name or say “show numbers.”",
                Some("missing")=>"I couldn't find that exact label on a visible control. Try “show numbers.”",
                Some("blocked")=>"That control is covered or unavailable. I left it alone.",
                _=>UNCONFIRMED,
            };
            let listening = tx.send(reply).is_ok();
            if status == Some("shown") && listening {
                tokio::select! {
                    _=stop.cancelled()=>{},
                    _=tokio::time::sleep(Duration::from_secs(8))=>{},
                }
            } else if matches!(status, Some("multiple" | "missing" | "blocked")) {
                return;
            }
            let _ = manager
                .send_rpc_with_timeout(
                    RpcRequestPayload::ClearGuide { tab_id, guide_id },
                    750,
                    &CancellationToken::new(),
                )
                .await;
        });
        let result = tokio::select! {
            _= cancel.cancelled()=> return UNCONFIRMED,
            reply=rx=>reply.unwrap_or(UNCONFIRMED),
        };
        if !focus.browser_current().await {
            self.cancel_guide();
            return BROWSER_CHANGED;
        }
        result
    }
}
