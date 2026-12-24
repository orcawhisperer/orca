//! Explicit, local control guidance. Only describe or outline an existing
//! control. This module has no click, typing, capture or model fallback.
mod accessibility;
mod placement;
mod request;

use crate::browser::BrowserManager;
use crate::context::{FocusTarget, FOCUS_CHANGED};
pub use crate::ui_state::UiControlGuide as Marker;
use crate::ui_state::UiStatePublisher;
pub use request::{request, Guide};
use std::sync::Arc;
use std::time::Duration;
use tokio::time::{timeout, Instant};
use tokio_util::sync::CancellationToken;

const UNAVAILABLE: &str =
    "I couldn't verify the controls in this window. I need an app that exposes its accessibility labels.";
const MISSING: &str = "I couldn’t find a visible control with that exact label in this window.";
const MULTIPLE: &str =
    "Several items match. Name the control and its type, like “Point to the Export button.”";
const BLOCKED: &str = "That control is hidden, disabled or no longer in the same place.";
type Bounds = (i32, i32, i32, i32);
const LIFETIME: Duration = Duration::from_secs(8);

pub fn cancel(ui: &UiStatePublisher, browser: Option<&BrowserManager>) -> bool {
    let cleared = ui.clear_guide(None);
    browser.is_some_and(BrowserManager::cancel_guide) || cleared
}

pub async fn present(
    request: Guide,
    focus: FocusTarget,
    ui: &Arc<UiStatePublisher>,
    browser: Option<&BrowserManager>,
    token: &CancellationToken,
) -> &'static str {
    let Guide::Show {
        label,
        role,
        page_only,
    } = request
    else {
        return match request {
            Guide::Clear if cancel(ui, browser) => "I stopped the guide.",
            Guide::Clear => "There’s no active guide.",
            _ => "Name one control, like “Point to the Download button.”",
        };
    };
    if page_only || focus.began_in_browser() {
        let Some(browser) = browser else {
            return crate::browser::guide::DISCONNECTED;
        };
        return browser.guide_control(label, role, &focus, token).await;
    }
    let lookup = async {
        let (pid, title, size) = placement::window(&focus).await?;
        let target = accessibility::Target::find(pid, title, size, &label, role).await?;
        let marker = placement::locate(&focus, target.bounds, false).await?;
        Ok::<_, &'static str>((target, marker, size))
    };
    let (target, mut marker, size) = tokio::select! {
        biased;
        _=token.cancelled()=>return FOCUS_CHANGED,
        result=timeout(Duration::from_millis(1800),lookup)=>match result {
            Ok(Ok(verified))=>verified,
            Ok(Err(reason))=>return reason,
            Err(_)=>return UNAVAILABLE,
        }
    };
    if token.is_cancelled() {
        return FOCUS_CHANGED;
    }
    let reply = placement::describe(target.bounds, size);
    marker.expires_at_ms = chrono::Utc::now().timestamp_millis() + LIFETIME.as_millis() as i64;
    let id = ui.show_guide(marker.clone());
    let ui = Arc::clone(ui);
    let cancel = token.clone();
    tokio::spawn(async move {
        let end = Instant::now() + LIFETIME;
        let track = async {
            loop {
                tokio::time::sleep(Duration::from_millis(160)).await;
                if !ui.guide_current(id) {
                    break;
                }
                let verify = async {
                    if !target.current().await {
                        return false;
                    }
                    placement::locate(&focus, target.bounds, true)
                        .await
                        .is_ok_and(|mut live| {
                            live.expires_at_ms = marker.expires_at_ms;
                            live == marker
                        })
                };
                if !timeout(Duration::from_millis(230), verify)
                    .await
                    .unwrap_or(false)
                {
                    break;
                }
            }
        };
        tokio::select! {
            _=cancel.cancelled()=>{},
            _=tokio::time::sleep_until(end)=>{},
            _=track=>{},
        }
        ui.clear_guide(Some(id));
    });
    reply
}
