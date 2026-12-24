//! Native Browser Control (`orcad` <-> `orca-browser-host` <-> MV3 extension).
//!
//! Architecture & security invariants:
//! - Dedicated Unix domain socket `$XDG_RUNTIME_DIR/orca/browser.sock` (`0700` parent dir,
//!   `0600` socket file, `SO_PEERCRED` UID strictly verified against effective UID).
//! - Byte-for-byte JSON RPC contract matching `extension/orca-browser-bridge/protocol.js`
//!   plus voice-badge RPCs (`show_badges`, `hide_badges`, `inspect_badge`, `click_badge`).
//! - Restricted URL guard (`is_allowed_http_url`) enforced in Rust BEFORE any `open_tab` /
//!   `navigate` / `run_goal` step (strictly `http://` and `https://` only).
//! - Pure Sans-IO [`GoalMachine`] state transition engine (`goal_machine.rs`) driven by a thin
//!   async runner (`goal_runner.rs`) with `orca_tcb::codec::sha256_hex` semantic snapshot
//!   fingerprinting, stale-snapshot recovery, 3x loop/wait guards, prompt-injection hard abort,
//!   optional low-res screenshot safety verification, and Polkit-style A2UI `ApprovalOverlay` gating.

pub mod bridge;
mod click_request;
mod composer;
pub mod guide;
pub(crate) use composer::{with_post_context, PostOutcome};
pub mod goal_machine;
pub mod goal_runner;
pub mod guard;
pub mod protocol;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::Utc;
use serde_json::Value;
use tokio::io::AsyncWriteExt;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;
use tracing::debug;
use url::Url;

use crate::types::BrowserConfig;

pub use bridge::{ActivityCallback, BrowserBridgeServer};
pub use goal_machine::{
    GoalEvent, GoalMachine, GoalMachineConfig, GoalTransition, COMPOSER_CLICK_SETTLE_MS,
    COMPOSE_GUARD_WAIT_MS, MAX_COMPOSE_GUARD_DEFERS, MAX_STALE_RETRIES, MAX_UNCHANGED_STREAK,
    MAX_VISION_STALL_HINTS, PREMATURE_DONE_SEARCH_HINT, STALL_CONSECUTIVE_THRESHOLD,
    WAIT_OP_DELAY_MS,
};
pub use goal_runner::DisabledAuxiliaryDecisionGate;
pub use guard::{
    classify_high_risk_category, detect_high_risk_action, detect_high_risk_action_for_op,
    detect_high_risk_action_with_context, evaluate_approval_policy, goal_is_compose_or_draft,
    is_generic_confirm_click, is_prompt_injection_verdict, is_pure_menu_opener_click,
    is_search_or_ai_bar, sha256_hex, snapshot_fingerprint, ApprovalAssessment, ApprovedActionScope,
    HighRiskCategory,
};
pub use protocol::{
    install_native_host, install_native_host_in_home, is_allowed_http_url,
    is_expected_extension_id, validate_browser_media_args, validate_browser_tab_control_action,
    ActRequest, ActResult, ActionRect, BadgeItem, BrowserActionKind, BrowserApprovalRequest,
    BrowserApprovalRequester, BrowserError, BrowserGoalOptions, BrowserGoalOutcome, BrowserHello,
    BrowserIndicatorState, BrowserMediaResult, BrowserSnapshot, BrowserStatusInfo, BrowserTab,
    BrowserTabControlResult, CheckFreshRequest, CheckFreshResult, ClickBadgeResult, CloseTabResult,
    ConfirmedBrowserAction, CopyPageResult, ExtractTextResult, FocusTabResult, HideBadgesResult,
    IncomingBridgeMessage, InspectBadgeResult, InstallNativeHostReport, ListTabsResult,
    NavigateResult, OutgoingRpcEnvelope, PostReview, RpcErrorPayload, RpcRequestPayload,
    SetIndicatorResult, ShowBadgesResult, SingleTabResult, SnapshotAction, SwitchTabResult,
    ViewportInfo, CANONICAL_EXTENSION_ID, DEFAULT_EXTRACT_TEXT_MAX_CHARS, DEFAULT_MAX_ELEMENTS,
    DEFAULT_MAX_TEXT_CHARS, DEFAULT_NAVIGATE_WAIT_MS, MAX_SOCKET_LINE_BYTES, NATIVE_HOST_NAME,
    ORCA_EXPECTED_EXTENSION_ID, PROTOCOL_VERSION,
};

use bridge::{BrowserStateInner, StatusCallback};
use protocol::{
    brand_query_domains, tab_query_match_score, validate_media_result_origin,
    validate_optional_tab_origin, INDICATOR_RPC_TIMEOUT_MS, NAVIGATE_RPC_HEADROOM_MS,
    WL_COPY_TIMEOUT,
};

// Invalid responses are ambiguous, never stale snapshots. The operation
// might already have run, so they must not trigger an automatic retry.
fn unconfirmed() -> BrowserError {
    BrowserError::Rpc {
        code: "invalid_response".to_string(),
        message: "The browser didn't confirm the requested target and action. Check the tab before retrying.".to_string(),
        stale: false,
    }
}

pub(crate) fn named_service(name: &str) -> bool {
    !brand_query_domains(&name.to_lowercase()).is_empty()
}

fn ambiguous_tab() -> BrowserError {
    BrowserError::Rpc {
        code: "ambiguous_tab".into(),
        message: "Several tabs match. Give me the full title or focus the intended tab.".into(),
        stale: false,
    }
}

fn named_tab(
    tabs: Vec<BrowserTab>,
    query: &str,
    preference: impl Fn(&BrowserTab) -> (bool, bool),
) -> Result<BrowserTab, BrowserError> {
    let needle = query.to_lowercase();
    let extra_hosts = brand_query_domains(&needle);
    let mut best = None;
    let mut tied = false;
    for tab in tabs {
        let score = tab_query_match_score(&tab, &needle, extra_hosts);
        if score == 0 || is_allowed_http_url(&tab.url).is_err() {
            continue;
        }
        let rank = (score, preference(&tab));
        match &best {
            Some((top, _)) if *top > rank => continue,
            Some((top, _)) if *top == rank => tied = true,
            _ => {
                best = Some((rank, tab));
                tied = false;
            }
        }
    }
    if tied {
        return Err(ambiguous_tab());
    }
    best.map(|(_, tab)| tab).ok_or_else(|| BrowserError::Rpc {
        code: "tab_not_found".into(),
        message: format!("No open browser tab matched '{query}'."),
        stale: false,
    })
}

fn verify_tab(expected: Option<i64>, actual: i64) -> Result<(), BrowserError> {
    if actual <= 0 || expected.is_some_and(|expected| expected != actual) {
        return Err(unconfirmed());
    }
    Ok(())
}

/// RAII drop guard ensuring live browser activity (`ui_state.json`) AND the in-page
/// extension indicator overlay (`set_indicator(active: false)`) are ALWAYS torn down on
/// normal exit, early return, error, cancellation, or future abort/drop!
struct BrowserIndicatorGuard {
    manager: BrowserManager,
    tab_id: Option<i64>,
    active_indicator_shown: bool,
    cleaned_up: bool,
}

impl BrowserIndicatorGuard {
    fn new(manager: BrowserManager, tab_id: Option<i64>) -> Self {
        Self {
            manager,
            tab_id,
            active_indicator_shown: false,
            cleaned_up: false,
        }
    }

    fn set_tab_id(&mut self, tab_id: Option<i64>) {
        if tab_id.is_some() {
            self.tab_id = tab_id;
        }
    }

    async fn show(
        &mut self,
        tab_id: Option<i64>,
        label: String,
        step: Option<usize>,
        max_steps: Option<usize>,
        highlight_node_id: Option<i64>,
    ) {
        if tab_id.is_some() {
            self.tab_id = tab_id;
        }
        self.manager.emit_activity(Some(label.clone()));
        self.active_indicator_shown = true;
        self.manager
            .set_indicator_best_effort(
                self.tab_id,
                true,
                Some(label),
                step,
                max_steps,
                highlight_node_id,
            )
            .await;
    }

    async fn finish(mut self) {
        self.cleaned_up = true;
        self.manager.emit_activity(None);
        if self.active_indicator_shown {
            self.manager
                .set_indicator_best_effort(self.tab_id, false, None, None, None, None)
                .await;
        }
    }
}

impl Drop for BrowserIndicatorGuard {
    fn drop(&mut self) {
        if !self.cleaned_up {
            self.cleaned_up = true;
            self.manager.emit_activity(None);
            if self.active_indicator_shown {
                let mgr = self.manager.clone();
                let tid = self.tab_id;
                if let Ok(handle) = tokio::runtime::Handle::try_current() {
                    handle.spawn(async move {
                        mgr.set_indicator_best_effort(tid, false, None, None, None, None)
                            .await;
                    });
                }
            }
        }
    }
}

/// Async manager owning the active browser extension bridge connection, RPC correlation,
/// badge safety cache, and the `jev-ultrafast` `run_goal` execution engine.
#[derive(Clone)]
pub struct BrowserManager {
    config: BrowserConfig,
    socket_path: PathBuf,
    inner: Arc<Mutex<BrowserStateInner>>,
    next_conn_id: Arc<AtomicU64>,
    next_req_id: Arc<AtomicU64>,
    req_prefix: String,
    status_notify_lock: Arc<Mutex<()>>,
    on_status_change: Option<StatusCallback>,
    on_activity_change: Arc<Mutex<Option<ActivityCallback>>>,
    privacy_mode: Arc<AtomicBool>,
    post_attempts: composer::PostAttempts,
    active_input: Option<Arc<ActiveInput>>,
    guide: Arc<Mutex<Option<std::sync::Weak<CancellationToken>>>>,
}

// Per-operation. Clones of the main manager never inherit a prior turn.
struct ActiveInput {
    started_ms: i64,
    page_since_ms: std::sync::atomic::AtomicI64,
}

impl BrowserManager {
    /// Require continuity of the last focused browser tab since user input.
    pub fn for_active_input(&self, started_ms: i64) -> Self {
        let mut scoped = self.clone();
        scoped.active_input = Some(Arc::new(ActiveInput {
            started_ms,
            page_since_ms: std::sync::atomic::AtomicI64::new(started_ms),
        }));
        scoped
    }

    /// Creates an unbound `BrowserManager` (attach a [`BrowserBridgeServer`] via `server.serve(...)`).
    pub fn new_unbound(
        config: BrowserConfig,
        socket_path: PathBuf,
        on_status_change: Option<StatusCallback>,
    ) -> Self {
        let req_prefix = uuid::Uuid::new_v4().simple().to_string()[..8].to_string();
        Self {
            config,
            socket_path,
            inner: Arc::new(Mutex::new(BrowserStateInner {
                active_conn: None,
                pending: HashMap::new(),
                cached_badges_count: 0,
            })),
            next_conn_id: Arc::new(AtomicU64::new(1)),
            next_req_id: Arc::new(AtomicU64::new(1)),
            req_prefix,
            status_notify_lock: Arc::new(Mutex::new(())),
            on_status_change,
            on_activity_change: Arc::new(Mutex::new(None)),
            privacy_mode: Arc::new(AtomicBool::new(false)),
            post_attempts: composer::PostAttempts::default(),
            active_input: None,
            guide: Default::default(),
        }
    }

    /// Configures whether privacy mode suppresses optional visual stall screenshots.
    pub fn set_privacy_mode(&self, enabled: bool) {
        self.privacy_mode.store(enabled, Ordering::SeqCst);
    }

    /// Returns whether privacy mode is enabled on this browser manager.
    pub fn privacy_mode(&self) -> bool {
        self.privacy_mode.load(Ordering::SeqCst)
    }

    /// Registers or clears the live browser activity callback wired to `ui_state.json`
    /// (`browser_activity: Option<String>`).
    pub fn set_on_activity_change(&self, cb: Option<ActivityCallback>) {
        *self
            .on_activity_change
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = cb;
    }

    fn emit_activity(&self, activity: Option<String>) {
        let cb = self
            .on_activity_change
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(callback) = cb {
            callback(activity);
        }
    }

    /// Binds `$XDG_RUNTIME_DIR/orca/browser.sock` (or `config.socket_path`) and spawns the
    /// background bridge server task, returning the live [`BrowserManager`] handle.
    pub async fn start(
        config: BrowserConfig,
        shutdown: CancellationToken,
        on_status_change: Option<StatusCallback>,
    ) -> Result<(Self, tokio::task::JoinHandle<()>), BrowserError> {
        let socket_path = config.effective_socket_path();
        let server = BrowserBridgeServer::bind(&socket_path).await?;
        let manager = Self::new_unbound(config, socket_path, on_status_change);
        let mgr_clone = manager.clone();
        let handle = tokio::spawn(async move {
            server.serve(mgr_clone, shutdown).await;
        });
        Ok((manager, handle))
    }

    pub fn config(&self) -> &BrowserConfig {
        &self.config
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Returns `true` when an extension bridge (`orca-browser-host`) is actively connected.
    pub fn is_connected(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_conn
            .is_some()
    }

    /// Returns live status, extension metadata, capabilities, and cached badge count.
    pub fn status(&self) -> BrowserStatusInfo {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        BrowserStatusInfo {
            enabled: self.config.enabled,
            connected: guard.active_conn.is_some(),
            socket_path: self.socket_path.display().to_string(),
            hello: guard.active_conn.as_ref().and_then(|c| c.hello.clone()),
            cached_badges_count: guard.cached_badges_count,
        }
    }

    pub async fn ping(&self, cancel: &CancellationToken) -> Result<i64, BrowserError> {
        let now_ms = Utc::now().timestamp_millis();
        let val = self
            .send_rpc(RpcRequestPayload::Ping { ts_ms: now_ms }, cancel)
            .await?;
        Ok(val.get("ts_ms").and_then(Value::as_i64).unwrap_or(now_ms))
    }

    pub async fn list_tabs(
        &self,
        active_window_only: bool,
        cancel: &CancellationToken,
    ) -> Result<Vec<BrowserTab>, BrowserError> {
        let val = self
            .send_rpc(RpcRequestPayload::ListTabs { active_window_only }, cancel)
            .await?;
        let parsed: ListTabsResult = serde_json::from_value(val)?;
        Ok(parsed.tabs)
    }

    pub async fn get_active_tab(
        &self,
        cancel: &CancellationToken,
    ) -> Result<BrowserTab, BrowserError> {
        let val = self
            .send_rpc(RpcRequestPayload::GetActiveTab, cancel)
            .await?;
        let parsed: SingleTabResult = serde_json::from_value(val)?;
        Ok(parsed.tab)
    }

    /// Best-effort, bounded-latency probe returning the active browser tab's normalized
    /// `http://` or `https://` origin (e.g. `"https://www.youtube.com"`). Returns `None`
    /// immediately if disabled, disconnected, restricted (`chrome://`/`brave://`), cancelled,
    /// or timed out.
    pub async fn active_tab_origin_fast(
        &self,
        max_wait: Duration,
        cancel: &CancellationToken,
    ) -> Option<String> {
        if !self.config.enabled || !self.is_connected() || cancel.is_cancelled() {
            return None;
        }
        let tab = timeout(max_wait, self.get_active_tab(cancel))
            .await
            .ok()?
            .ok()?;
        let safe_url = is_allowed_http_url(&tab.url).ok()?;
        Url::parse(&safe_url)
            .ok()
            .map(|u| u.origin().ascii_serialization())
    }

    pub async fn open_tab(
        &self,
        url: &str,
        active: bool,
        cancel: &CancellationToken,
    ) -> Result<BrowserTab, BrowserError> {
        let wait_ms = active.then_some(DEFAULT_NAVIGATE_WAIT_MS);
        self.open_tab_with_wait(url, active, wait_ms, cancel).await
    }

    pub async fn open_tab_with_wait(
        &self,
        url: &str,
        active: bool,
        wait_complete_ms: Option<u64>,
        cancel: &CancellationToken,
    ) -> Result<BrowserTab, BrowserError> {
        let safe_url = is_allowed_http_url(url).map_err(BrowserError::RestrictedUrl)?;
        let base_timeout_ms = self.config.rpc_timeout_ms.max(200);
        let rpc_timeout_ms = match wait_complete_ms {
            Some(wait_ms) if wait_ms > 0 => {
                base_timeout_ms.max(wait_ms.saturating_add(NAVIGATE_RPC_HEADROOM_MS))
            }
            None if active => base_timeout_ms
                .max(DEFAULT_NAVIGATE_WAIT_MS.saturating_add(NAVIGATE_RPC_HEADROOM_MS)),
            _ => base_timeout_ms,
        };
        let val = self
            .send_rpc_with_timeout(
                RpcRequestPayload::OpenTab {
                    url: safe_url,
                    active,
                    wait_complete_ms,
                },
                rpc_timeout_ms,
                cancel,
            )
            .await?;
        let parsed: SingleTabResult = serde_json::from_value(val)?;
        if !parsed.tab.url.is_empty() {
            is_allowed_http_url(&parsed.tab.url).map_err(BrowserError::RestrictedUrl)?;
        }
        Ok(parsed.tab)
    }

    pub async fn focus_tab(
        &self,
        tab_id: i64,
        cancel: &CancellationToken,
    ) -> Result<FocusTabResult, BrowserError> {
        let val = self
            .send_rpc(RpcRequestPayload::FocusTab { tab_id }, cancel)
            .await?;
        let result: FocusTabResult = serde_json::from_value(val)?;
        verify_tab(Some(tab_id), result.tab_id)?;
        Ok(result)
    }

    pub async fn close_tab(
        &self,
        tab_id: i64,
        cancel: &CancellationToken,
    ) -> Result<CloseTabResult, BrowserError> {
        let val = self
            .send_rpc(RpcRequestPayload::CloseTab { tab_id }, cancel)
            .await?;
        let result: CloseTabResult = serde_json::from_value(val)?;
        verify_tab(Some(tab_id), result.tab_id)?;
        if !result.closed {
            return Err(unconfirmed());
        }
        Ok(result)
    }

    pub async fn navigate(
        &self,
        tab_id: Option<i64>,
        url: &str,
        wait_complete_ms: u64,
        cancel: &CancellationToken,
    ) -> Result<NavigateResult, BrowserError> {
        let safe_url = is_allowed_http_url(url).map_err(BrowserError::RestrictedUrl)?;
        let rpc_timeout_ms = self
            .config
            .rpc_timeout_ms
            .max(200)
            .max(wait_complete_ms.saturating_add(NAVIGATE_RPC_HEADROOM_MS));
        let val = self
            .send_rpc_with_timeout(
                RpcRequestPayload::Navigate {
                    tab_id,
                    url: safe_url,
                    wait_complete_ms,
                },
                rpc_timeout_ms,
                cancel,
            )
            .await?;
        // Clear stale badge count on navigation.
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cached_badges_count = 0;
        let result: NavigateResult = serde_json::from_value(val)?;
        verify_tab(tab_id, result.tab_id)?;
        if !matches!(result.status.as_str(), "complete" | "loading") {
            return Err(unconfirmed());
        }
        is_allowed_http_url(&result.url).map_err(BrowserError::RestrictedUrl)?;
        Ok(result)
    }

    pub async fn snapshot(
        &self,
        tab_id: Option<i64>,
        max_elements: usize,
        max_text_chars: usize,
        include_screenshot: bool,
        cancel: &CancellationToken,
    ) -> Result<BrowserSnapshot, BrowserError> {
        self.snapshot_for_job(
            tab_id,
            max_elements,
            max_text_chars,
            include_screenshot,
            None,
            cancel,
        )
        .await
    }

    async fn snapshot_for_job(
        &self,
        tab_id: Option<i64>,
        max_elements: usize,
        max_text_chars: usize,
        include_screenshot: bool,
        watch_job: Option<&str>,
        cancel: &CancellationToken,
    ) -> Result<BrowserSnapshot, BrowserError> {
        let val = self
            .send_rpc(
                RpcRequestPayload::Snapshot {
                    watch_job: watch_job.map(str::to_owned),
                    tab_id,
                    max_elements: max_elements.clamp(1, 200),
                    max_text_chars: max_text_chars.min(20_000),
                    include_screenshot,
                },
                cancel,
            )
            .await?;
        let snap: BrowserSnapshot = serde_json::from_value(val)?;
        verify_tab(tab_id, snap.tab_id)?;
        if !snap.url.is_empty() {
            is_allowed_http_url(&snap.url).map_err(BrowserError::RestrictedUrl)?;
        }
        Ok(snap)
    }

    pub async fn check_fresh(
        &self,
        req: CheckFreshRequest,
        cancel: &CancellationToken,
    ) -> Result<CheckFreshResult, BrowserError> {
        let val = self
            .send_rpc(
                RpcRequestPayload::CheckFresh {
                    tab_id: req.tab_id,
                    snapshot_epoch: req.snapshot_epoch,
                    origin: req.origin,
                    kind: req.kind,
                    node_id: req.node_id,
                    option_value: req.option_value,
                    page_key: req.page_key,
                    node_guard: req.node_guard,
                    marker: req.marker,
                },
                cancel,
            )
            .await?;
        Ok(serde_json::from_value(val)?)
    }

    pub async fn act(
        &self,
        req: ActRequest,
        cancel: &CancellationToken,
    ) -> Result<ActResult, BrowserError> {
        let val = self
            .send_rpc(
                RpcRequestPayload::Act {
                    tab_id: req.tab_id,
                    snapshot_epoch: req.snapshot_epoch,
                    origin: req.origin,
                    kind: req.kind.clone(),
                    node_id: req.node_id,
                    text: req.text,
                    option_value: req.option_value,
                    delta_y: req.delta_y,
                    page_key: req.page_key,
                    node_guard: req.node_guard,
                    marker: req.marker,
                },
                cancel,
            )
            .await?;
        let result: ActResult = serde_json::from_value(val)?;
        if result.executed_kind != req.kind || result.node_id != req.node_id {
            return Err(unconfirmed());
        }
        Ok(result)
    }

    /// Renders numbered voice badges on interactive elements in the active tab and caches the
    /// badge table locally so `click_badge` can safety-gate high-risk elements before clicking.
    pub async fn show_badges(
        &self,
        tab_id: Option<i64>,
        max_elements: usize,
        cancel: &CancellationToken,
    ) -> Result<ShowBadgesResult, BrowserError> {
        let val = self
            .send_rpc(
                RpcRequestPayload::ShowBadges {
                    tab_id,
                    max_elements: max_elements.clamp(1, 200),
                },
                cancel,
            )
            .await?;
        let res: ShowBadgesResult = serde_json::from_value(val)?;
        verify_tab(tab_id, res.tab_id)?;
        {
            if res.count != res.badges.len() || res.count > max_elements.clamp(1, 200) {
                return Err(unconfirmed());
            }
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.cached_badges_count = res.badges.len();
        }
        Ok(res)
    }

    /// Removes numbered voice badges from the active tab and clears the badge count.
    pub async fn hide_badges(
        &self,
        tab_id: Option<i64>,
        cancel: &CancellationToken,
    ) -> Result<HideBadgesResult, BrowserError> {
        let val = self
            .send_rpc(RpcRequestPayload::HideBadges { tab_id }, cancel)
            .await?;
        let res: HideBadgesResult = serde_json::from_value(val)?;
        if !res.hidden {
            return Err(unconfirmed());
        }
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cached_badges_count = 0;
        Ok(res)
    }

    /// Queries the live DOM badge target (`num`) on the active/specified tab WITHOUT clicking it,
    /// returning its live `origin`, `href`, `snapshot_epoch`, `label`, `role`, `page_key`, and
    /// `node_guard` so `click_badge` can enforce fail-closed approval and TOCTOU verification.
    pub async fn inspect_badge(
        &self,
        tab_id: Option<i64>,
        num: u32,
        cancel: &CancellationToken,
    ) -> Result<InspectBadgeResult, BrowserError> {
        if !(1..=200).contains(&num) {
            return Err(BrowserError::Rpc {
                code: "invalid_request".to_string(),
                message: format!("badge number must be between 1 and 200, got {num}"),
                stale: false,
            });
        }
        let val = self
            .send_rpc(RpcRequestPayload::InspectBadge { tab_id, num }, cancel)
            .await?;
        let res: InspectBadgeResult = serde_json::from_value(val)?;
        verify_tab(tab_id, res.tab_id)?;
        if res.num != num {
            return Err(unconfirmed());
        }
        if !res.href.is_empty() {
            is_allowed_http_url(&res.href).map_err(BrowserError::RestrictedUrl)?;
        } else if !res.origin.is_empty() {
            is_allowed_http_url(&res.origin).map_err(BrowserError::RestrictedUrl)?;
        }
        Ok(res)
    }

    /// Clicks numbered voice badge `num` (`1..=200`).
    ///
    /// Fail-closed safety invariant:
    /// 1. ALWAYS performs a live `inspect_badge(tab_id, num)` RPC first (fails closed on ANY error
    ///    such as `stale_snapshot`, `target_not_found`, `target_occluded`, or restricted URL;
    ///    never trusts a missing/stale local badge cache).
    /// 2. Evaluates `detect_high_risk_action_with_context` against the live inspected label/role;
    ///    if high-risk, requires interactive `ApprovalOverlay` confirmation (failing closed if
    ///    denied/absent).
    /// 3. Dispatches `click_badge` bound strictly to `(tab_id, num, snapshot_epoch, origin,
    ///    page_key, node_guard)` so the extension rejects any DOM mutation between inspect/approval
    ///    and execution.
    pub async fn click_badge(
        &self,
        tab_id: Option<i64>,
        num: u32,
        approval_requester: Option<&dyn BrowserApprovalRequester>,
        cancel: &CancellationToken,
    ) -> Result<ClickBadgeResult, BrowserError> {
        let inspected = self.inspect_badge(tab_id, num, cancel).await?;

        let inspected_url = if !inspected.href.is_empty() {
            Some(inspected.href.as_str())
        } else if !inspected.origin.is_empty() {
            Some(inspected.origin.as_str())
        } else {
            None
        };
        if let Some(keyword) = detect_high_risk_action_with_context(
            "click",
            &inspected.label,
            Some(&inspected.role),
            None,
            inspected_url,
        ) {
            let requester = approval_requester.ok_or_else(|| {
                BrowserError::ApprovalDenied(format!(
                    "High-risk badge #{num} ('{}') requires interactive approval.",
                    inspected.label
                ))
            })?;
            let req = BrowserApprovalRequest {
                post_review: None,
                tab_id: inspected.tab_id,
                origin: inspected.origin.clone(),
                action_summary: format!("Click badge #{num}: {}", inspected.label.trim()),
                risk_reason: format!("Badge target matches sensitive action keyword '{keyword}'"),
            };
            let approved = requester
                .request_approval(req, cancel)
                .await
                .map_err(BrowserError::ApprovalDenied)?;
            if cancel.is_cancelled() {
                return Err(BrowserError::Cancelled);
            }
            if !approved {
                return Err(BrowserError::ApprovalDenied(format!(
                    "Cancelled high-risk click on badge #{num} ('{}').",
                    inspected.label
                )));
            }
        }

        let val = self
            .send_rpc(
                RpcRequestPayload::ClickBadge {
                    tab_id: Some(inspected.tab_id),
                    num,
                    snapshot_epoch: inspected.snapshot_epoch,
                    origin: inspected.origin,
                    page_key: inspected.page_key,
                    node_guard: inspected.node_guard,
                },
                cancel,
            )
            .await?;
        let res: ClickBadgeResult = serde_json::from_value(val)?;
        if !res.clicked || res.num != num || res.node_id != Some(inspected.node_id) {
            return Err(unconfirmed());
        }
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cached_badges_count = 0;
        Ok(res)
    }

    /// Sends a live in-page active-control indicator RPC (`set_indicator`) with a short timeout.
    pub async fn set_indicator(
        &self,
        state: BrowserIndicatorState,
        cancel: &CancellationToken,
    ) -> Result<SetIndicatorResult, BrowserError> {
        let timeout_ms = self.config.rpc_timeout_ms.min(INDICATOR_RPC_TIMEOUT_MS);
        let val = self
            .send_rpc_with_timeout(
                RpcRequestPayload::SetIndicator {
                    tab_id: state.tab_id,
                    active: state.active,
                    label: state.label,
                    step: state.step,
                    max_steps: state.max_steps,
                    highlight_node_id: state.highlight_node_id,
                },
                timeout_ms,
                cancel,
            )
            .await?;
        Ok(serde_json::from_value(val)?)
    }

    /// Best-effort fire-and-ignore wrapper around [`Self::set_indicator`]: never aborts a browser
    /// task if the indicator RPC fails or is unsupported, and uses a fresh uncancelled token so
    /// teardown (`active = false`) still reaches the extension after user barge-in cancellation.
    pub async fn set_indicator_best_effort(
        &self,
        tab_id: Option<i64>,
        active: bool,
        label: Option<String>,
        step: Option<usize>,
        max_steps: Option<usize>,
        highlight_node_id: Option<i64>,
    ) {
        if !self.is_connected() {
            return;
        }
        let fresh_cancel = CancellationToken::new();
        if let Err(err) = self
            .set_indicator(
                BrowserIndicatorState {
                    tab_id,
                    active,
                    label,
                    step,
                    max_steps,
                    highlight_node_id,
                },
                &fresh_cancel,
            )
            .await
        {
            debug!(active, error = %err, "Best-effort browser set_indicator RPC failed");
        }
    }

    /// Extracts full readable text from the active/specified browser tab via `extract_text`.
    pub async fn extract_text(
        &self,
        tab_id: Option<i64>,
        max_chars: usize,
        cancel: &CancellationToken,
    ) -> Result<ExtractTextResult, BrowserError> {
        let val = self
            .send_rpc(
                RpcRequestPayload::ExtractText {
                    tab_id,
                    max_chars: max_chars.clamp(1, DEFAULT_EXTRACT_TEXT_MAX_CHARS),
                },
                cancel,
            )
            .await?;
        let res: ExtractTextResult = serde_json::from_value(val)?;
        verify_tab(tab_id, res.tab_id)?;
        if !res.url.is_empty() {
            is_allowed_http_url(&res.url).map_err(BrowserError::RestrictedUrl)?;
        }
        Ok(res)
    }

    /// Extracts readable text from the active/specified browser tab and pipes it directly to
    /// Wayland clipboard via `wl-copy` (stdin piped, 2s timeout, zero `sh -c`, zero temp files),
    /// returning safe metadata ONLY (never returning raw page text to the LLM).
    pub async fn copy_page_to_clipboard(
        &self,
        tab_id: Option<i64>,
        cancel: &CancellationToken,
    ) -> Result<CopyPageResult, BrowserError> {
        self.copy_page_to_clipboard_with_writer(tab_id, cancel, write_wayland_clipboard)
            .await
    }

    /// Testable variant of [`Self::copy_page_to_clipboard`] accepting an injectable async clipboard
    /// writer so unit tests verify end-to-end extraction without mutating the desktop clipboard.
    pub async fn copy_page_to_clipboard_with_writer<F, Fut>(
        &self,
        tab_id: Option<i64>,
        cancel: &CancellationToken,
        writer: F,
    ) -> Result<CopyPageResult, BrowserError>
    where
        F: FnOnce(String) -> Fut,
        Fut: std::future::Future<Output = Result<(), String>>,
    {
        let mut indicator = BrowserIndicatorGuard::new(self.clone(), tab_id);
        indicator
            .show(tab_id, "Copying page text…".to_string(), None, None, None)
            .await;

        let extracted = match self
            .extract_text(tab_id, DEFAULT_EXTRACT_TEXT_MAX_CHARS, cancel)
            .await
        {
            Ok(v) => v,
            Err(err) => {
                indicator.finish().await;
                return Err(err);
            }
        };
        indicator.set_tab_id(Some(extracted.tab_id));

        if extracted.text.trim().is_empty() {
            indicator.finish().await;
            return Err(BrowserError::Rpc {
                code: "empty_page".to_string(),
                message: "The active browser page has no readable text to copy.".to_string(),
                stale: false,
            });
        }

        let char_count = if extracted.char_count > 0 {
            extracted.char_count
        } else {
            extracted.text.chars().count()
        };
        let origin = if !extracted.origin.trim().is_empty() {
            extracted.origin.clone()
        } else {
            Url::parse(&extracted.url)
                .ok()
                .map(|u| u.origin().ascii_serialization())
                .unwrap_or_default()
        };

        let write_res = tokio::select! {
            biased;
            _ = cancel.cancelled() => Err(BrowserError::Cancelled),
            res = writer(extracted.text) => res.map_err(|msg| BrowserError::Io(std::io::Error::other(msg))),
        };
        indicator.finish().await;
        write_res?;

        Ok(CopyPageResult {
            copied: true,
            tab_id: extracted.tab_id,
            origin,
            title: extracted.title,
            char_count,
            truncated: extracted.truncated,
        })
    }

    /// Switches directly to an open browser tab matching `tab_id` or case-insensitive title/URL
    /// `query` (e.g. `"spotify"`, `"youtube"`, `"github"`).
    pub async fn switch_tab(
        &self,
        tab_id: Option<i64>,
        query: Option<&str>,
        cancel: &CancellationToken,
    ) -> Result<SwitchTabResult, BrowserError> {
        let tabs = self.list_tabs(false, cancel).await?;
        if tabs.is_empty() {
            return Err(BrowserError::Rpc {
                code: "tab_not_found".to_string(),
                message: "No open browser tabs were found.".to_string(),
                stale: false,
            });
        }

        let matched = if let Some(tid) = tab_id {
            tabs.into_iter()
                .find(|t| t.tab_id == tid)
                .ok_or_else(|| BrowserError::Rpc {
                    code: "tab_not_found".to_string(),
                    message: format!("No open browser tab has tab_id {tid}."),
                    stale: false,
                })?
        } else if let Some(raw_q) = query.map(str::trim).filter(|s| !s.is_empty()) {
            named_tab(tabs, raw_q, |_| (false, false))?
        } else {
            return Err(BrowserError::Rpc {
                code: "invalid_request".to_string(),
                message: "Provide either tab_id or query to switch browser tabs.".to_string(),
                stale: false,
            });
        };

        let focused = self.focus_tab(matched.tab_id, cancel).await?;
        Ok(SwitchTabResult {
            tab_id: focused.tab_id,
            window_id: focused.window_id,
            url: matched.url,
            title: matched.title,
        })
    }

    async fn send_media_control_rpc(
        &self,
        tab_id: Option<i64>,
        action: &str,
        value: Option<f64>,
        cancel: &CancellationToken,
    ) -> Result<BrowserMediaResult, BrowserError> {
        let val = self
            .send_rpc(
                RpcRequestPayload::MediaControl {
                    tab_id,
                    action: action.to_string(),
                    value,
                },
                cancel,
            )
            .await?;
        let mut res: BrowserMediaResult = serde_json::from_value(val)?;
        verify_tab(tab_id, res.tab_id)?;
        if res.action != action {
            let preview: String = res
                .action
                .chars()
                .filter(|c| !c.is_control())
                .take(32)
                .collect();
            return Err(BrowserError::Rpc {
                code: "invalid_response".to_string(),
                message: format!(
                    "Browser extension returned mismatched media_control action '{preview}' (expected '{action}')."
                ),
                stale: false,
            });
        }
        res.origin = validate_media_result_origin(&res.origin)?;
        if matches!(
            (action, res.paused, res.muted),
            ("pause", false, _) | ("play", true, _) | ("mute", _, false) | ("unmute", _, true)
        ) {
            return Err(unconfirmed());
        }
        res.volume_pct = res.volume_pct.min(100);
        res.playback_rate = if res.playback_rate.is_finite() {
            res.playback_rate.clamp(0.0625, 16.0)
        } else {
            1.0
        };
        res.current_time_secs = if res.current_time_secs.is_finite() {
            res.current_time_secs.clamp(0.0, 604_800.0)
        } else {
            0.0
        };
        res.duration_secs = res
            .duration_secs
            .filter(|d| d.is_finite())
            .map(|d| d.clamp(0.0, 604_800.0));
        Ok(res)
    }

    /// Controls an in-page HTML5 `<video>`/`<audio>` or YouTube `#movie_player` via the MV3
    /// extension's `"media_control"` RPC with smart tab targeting:
    ///
    /// - If `tab_id` is `Some(tid)`: dispatches directly to `tid`.
    /// - Else if `tab_query` is provided (e.g. `"youtube"`, `"spotify"`, `"twitch"`): lists all
    ///   open tabs across all windows (`list_tabs(false)`), ranking exact/domain matches ahead of
    ///   title/URL matches, then preferring **audible** and **active** HTTP(S) tabs, and trying up
    ///   to 4 ranked matches if the top tab returns `target_not_found` (e.g. homepage with no video).
    /// - Else (`tab_id` and `tab_query` both `None`): tries the active tab first; if the active
    ///   tab has no media (`target_not_found`) or is a restricted internal page (`chrome://`,
    ///   `brave://`), automatically falls back to an open audible HTTP(S) tab!
    pub async fn media_control(
        &self,
        tab_id: Option<i64>,
        tab_query: Option<&str>,
        action: &str,
        value: Option<f64>,
        cancel: &CancellationToken,
    ) -> Result<BrowserMediaResult, BrowserError> {
        let (canon_action, clean_value) =
            validate_browser_media_args(action, value).map_err(|message| BrowserError::Rpc {
                code: "invalid_request".to_string(),
                message,
                stale: false,
            })?;

        let video_display = matches!(
            canon_action,
            "fullscreen" | "exit_fullscreen" | "toggle_fullscreen"
        );
        if video_display
            && self.status().hello.is_some_and(|hello| {
                !hello
                    .capabilities
                    .iter()
                    .any(|name| name == "youtube_player_fullscreen")
            })
        {
            return Err(BrowserError::Rpc {
                code: "unsupported_action".into(),
                message: "Reload the Orca Browser Bridge extension on your browser's extensions page to enable video fullscreen.".into(),
                stale: false,
            });
        }
        if let Some(tid) = tab_id {
            return self
                .send_media_control_rpc(Some(tid), canon_action, clean_value, cancel)
                .await;
        }

        if let Some(raw_q) = tab_query.map(str::trim).filter(|s| !s.is_empty()) {
            let tabs = self.list_tabs(false, cancel).await?;
            let needle = raw_q.to_lowercase();
            let extra_hosts = brand_query_domains(&needle);
            let mut candidates = Vec::new();
            for tab in tabs {
                if is_allowed_http_url(&tab.url).is_err() {
                    continue;
                }
                let match_score = tab_query_match_score(&tab, &needle, extra_hosts);

                // A scoped assistant action gets either a service (matched
                // to known hosts) or a complete user-supplied title. Keep
                // substring search for the general browser API.
                if self.active_input.is_some()
                    && extra_hosts.is_empty()
                    && tab.title.trim().to_lowercase() != needle
                {
                    continue;
                }
                if match_score > 0 {
                    // Rank strictly by match_score first; break ties by audible, then active.
                    let rank = if video_display {
                        (match_score, tab.active, tab.audible, !tab.pinned)
                    } else {
                        (match_score, tab.audible, tab.active, !tab.pinned)
                    };
                    candidates.push((rank, tab));
                }
            }
            if candidates.is_empty() {
                return Err(BrowserError::Rpc {
                    code: "tab_not_found".to_string(),
                    message: format!("No open browser tab matched '{raw_q}'."),
                    stale: false,
                });
            }
            candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
            let mut last_not_found: Option<BrowserError> = None;
            for (index, (rank, target)) in candidates.iter().take(4).enumerate() {
                if candidates
                    .get(index + 1)
                    .is_some_and(|(next, _)| next == rank)
                {
                    return Err(ambiguous_tab());
                }
                match self
                    .send_media_control_rpc(Some(target.tab_id), canon_action, clean_value, cancel)
                    .await
                {
                    Ok(res) => return Ok(res),
                    Err(err) if matches!(&err, BrowserError::Rpc { code, .. } if code == "target_not_found") =>
                    {
                        last_not_found = Some(err);
                    }
                    Err(err) => return Err(err),
                }
            }
            return Err(last_not_found.unwrap_or_else(|| BrowserError::Rpc {
                code: "target_not_found".to_string(),
                message: format!("No playable media found on open '{raw_q}' tabs."),
                stale: false,
            }));
        }

        // Don't switch to an arbitrary audible tab for "make this video fullscreen".
        if video_display || self.active_input.is_some() {
            return self
                .send_media_control_rpc(None, canon_action, clean_value, cancel)
                .await;
        }
        // Neither `tab_id` nor `tab_query` supplied: try active tab first, falling back cleanly
        // to any open audible HTTP(S) tab if the active tab has no media (`target_not_found`) or
        // is a restricted internal browser page.
        match self
            .send_media_control_rpc(None, canon_action, clean_value, cancel)
            .await
        {
            Ok(res) => Ok(res),
            Err(first_err) => {
                let can_fallback = matches!(&first_err, BrowserError::RestrictedUrl(_))
                    || matches!(&first_err, BrowserError::Rpc { code, .. } if code == "target_not_found");
                if !can_fallback {
                    return Err(first_err);
                }
                let Ok(tabs) = self.list_tabs(false, cancel).await else {
                    return Err(first_err);
                };
                let mut audible_tabs: Vec<BrowserTab> = tabs
                    .into_iter()
                    .filter(|t| t.audible && is_allowed_http_url(&t.url).is_ok())
                    .collect();
                // Prefer non-active audible tabs first when active tab already returned
                // `target_not_found`, while still trying audible tabs in other windows.
                if matches!(&first_err, BrowserError::Rpc { code, .. } if code == "target_not_found")
                {
                    audible_tabs.sort_by_key(|t| u8::from(t.active));
                }
                for candidate in audible_tabs.into_iter().take(4) {
                    if let Ok(res) = self
                        .send_media_control_rpc(
                            Some(candidate.tab_id),
                            canon_action,
                            clean_value,
                            cancel,
                        )
                        .await
                    {
                        return Ok(res);
                    }
                }
                Err(first_err)
            }
        }
    }

    /// Executes a browser tab lifecycle/navigation action via the MV3 extension's `"tab_control"`
    /// RPC (`close_tab`, `go_back`, `go_forward`, `reload_tab`, `duplicate_tab`, `pin_tab`,
    /// `unpin_tab`, `mute_tab`, `unmute_tab`), with smart `tab_query` resolution via `list_tabs`.
    pub async fn tab_control(
        &self,
        action: &str,
        tab_id: Option<i64>,
        tab_query: Option<&str>,
        force_pinned: bool,
        bypass_cache: bool,
        cancel: &CancellationToken,
    ) -> Result<BrowserTabControlResult, BrowserError> {
        // Internal only. Normal browser_tab_control validation never accepts
        // this operation or a model-supplied target for it.
        if matches!(action, "close_video" | "close_youtube_video") {
            if tab_id.is_some() || tab_query.is_some() || force_pinned || bypass_cache {
                return Err(BrowserError::Rpc {
                    code: "invalid_request".into(),
                    message: "Only the focused video can be closed.".into(),
                    stale: false,
                });
            }
            if !self.status().hello.is_some_and(|hello| {
                hello
                    .capabilities
                    .iter()
                    .any(|name| name == "focused_video_close")
            }) {
                return Err(BrowserError::Rpc {
                    code: "unsupported_action".into(),
                    message: "Reload the Orca Browser Bridge extension for video controls.".into(),
                    stale: false,
                });
            }
            return self
                .tab_control_resolved(action, None, false, false, None, cancel)
                .await;
        }
        let canon_action =
            validate_browser_tab_control_action(action).map_err(|message| BrowserError::Rpc {
                code: "invalid_request".to_string(),
                message,
                stale: false,
            })?;

        if let Some(tid) = tab_id {
            if tid <= 0 {
                return Err(BrowserError::Rpc {
                    code: "invalid_request".to_string(),
                    message: format!("tab_id must be a positive integer, got {tid}"),
                    stale: false,
                });
            }
        }

        let resolved_tab_id = if let Some(tid) = tab_id {
            Some(tid)
        } else if let Some(raw_q) = tab_query.map(str::trim).filter(|s| !s.is_empty()) {
            let tabs = self.list_tabs(false, cancel).await?;
            let target = named_tab(tabs, raw_q, |tab| match canon_action {
                "mute_tab" | "unmute_tab" => (tab.audible, tab.active),
                "close_tab" => (!tab.pinned, false),
                _ => (tab.active, false),
            })?;
            Some(target.tab_id)
        } else {
            None
        };

        self.tab_control_resolved(
            canon_action,
            resolved_tab_id,
            force_pinned,
            bypass_cache,
            None,
            cancel,
        )
        .await
    }

    async fn tab_control_resolved(
        &self,
        canon_action: &str,
        resolved_tab_id: Option<i64>,
        force_pinned: bool,
        bypass_cache: bool,
        watch_job: Option<&str>,
        cancel: &CancellationToken,
    ) -> Result<BrowserTabControlResult, BrowserError> {
        let val = self
            .send_rpc(
                RpcRequestPayload::TabControl {
                    watch_job: watch_job.map(str::to_owned),
                    action: canon_action.to_string(),
                    tab_id: resolved_tab_id,
                    force_pinned,
                    bypass_cache,
                },
                cancel,
            )
            .await?;

        let mut res: BrowserTabControlResult = serde_json::from_value(val)?;
        verify_tab(resolved_tab_id, res.tab_id)?;
        if res.action != canon_action {
            let preview: String = res
                .action
                .chars()
                .filter(|c| !c.is_control())
                .take(32)
                .collect();
            return Err(BrowserError::Rpc {
                code: "invalid_response".to_string(),
                message: format!(
                    "Browser extension returned mismatched tab_control action '{preview}' (expected '{canon_action}')."
                ),
                stale: false,
            });
        }
        match canon_action {
            "pin_tab" | "unpin_tab" if res.pinned != Some(canon_action == "pin_tab") => {
                return Err(unconfirmed())
            }
            "mute_tab" | "unmute_tab" if res.muted != Some(canon_action == "mute_tab") => {
                return Err(unconfirmed())
            }
            "duplicate_tab" if !res.new_tab_id.is_some_and(|id| id > 0 && id != res.tab_id) => {
                return Err(unconfirmed())
            }
            _ => {}
        }
        res.origin = validate_optional_tab_origin(&res.origin)?;
        if let Some(ref co) = res.closed_origin {
            res.closed_origin = Some(validate_optional_tab_origin(co)?);
        }
        if matches!(
            canon_action,
            "close_video"
                | "close_youtube_video"
                | "close_tab"
                | "go_back"
                | "go_forward"
                | "reload_tab"
        ) {
            self.inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .cached_badges_count = 0;
        }
        Ok(res)
    }

    /// Zero-LLM fast scroll helper for direct Tier-0 `"scroll down"` / `"scroll up"` commands.
    pub async fn scroll_quick(
        &self,
        tab_id: Option<i64>,
        down: bool,
        cancel: &CancellationToken,
    ) -> Result<ActResult, BrowserError> {
        let kind = if down { "scroll_down" } else { "scroll_up" };
        self.scroll_quick_kind(tab_id, kind, cancel).await
    }

    /// Zero-LLM fast smooth-scroll helper supporting `"scroll_down"`, `"scroll_up"`,
    /// `"scroll_top"`, and `"scroll_bottom"` with live visual indicator + RAII teardown.
    pub async fn scroll_quick_kind(
        &self,
        tab_id: Option<i64>,
        kind: &str,
        cancel: &CancellationToken,
    ) -> Result<ActResult, BrowserError> {
        let label = match kind {
            "scroll_top" => "Scrolling to top…",
            "scroll_bottom" => "Scrolling to bottom…",
            "scroll_up" => "Scrolling up…",
            _ => "Scrolling down…",
        };
        let mut indicator = BrowserIndicatorGuard::new(self.clone(), tab_id);
        indicator
            .show(tab_id, label.to_string(), None, None, None)
            .await;

        let res = async {
            let snap = self.snapshot(tab_id, 20, 200, false, cancel).await?;
            indicator.set_tab_id(Some(snap.tab_id));
            let delta_y = match kind {
                "scroll_down" => Some(
                    snap.actions
                        .iter()
                        .find(|a| a.kind == "scroll_down")
                        .and_then(|a| a.delta_y)
                        .unwrap_or(560),
                ),
                "scroll_up" => Some(
                    snap.actions
                        .iter()
                        .find(|a| a.kind == "scroll_up")
                        .and_then(|a| a.delta_y)
                        .unwrap_or(-560),
                ),
                "scroll_top" | "scroll_bottom" => None,
                other => {
                    return Err(BrowserError::Rpc {
                        code: "invalid_request".to_string(),
                        message: format!("unsupported quick scroll kind '{other}'"),
                        stale: false,
                    });
                }
            };

            self.act(
                ActRequest {
                    tab_id: snap.tab_id,
                    snapshot_epoch: snap.snapshot_epoch,
                    origin: snap.origin,
                    kind: kind.to_string(),
                    node_id: None,
                    text: None,
                    option_value: None,
                    delta_y,
                    page_key: Some(snap.page_key),
                    node_guard: None,
                    marker: Some(snap.marker),
                },
                cancel,
            )
            .await
        }
        .await;

        indicator.finish().await;
        res
    }
}

/// Writes `text` directly to the Wayland clipboard via `wl-copy` using `--type text/plain;charset=utf-8`,
/// piped stdin, null stdout/stderr (so `wl-copy`'s background selection server never holds our pipe open),
/// `kill_on_drop(true)` (prevents orphaned children on cancel), a strict 2-second timeout, zero `sh -c`,
/// and zero temporary files.
pub async fn write_wayland_clipboard(text: String) -> Result<(), String> {
    let mut cmd = crate::proc::tokio_command("wl-copy");
    cmd.args(["--type", "text/plain;charset=utf-8"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn wl-copy: {e}"))?;

    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "wl-copy stdin pipe was not available".to_string())?;

    let io_fut = async {
        stdin
            .write_all(text.as_bytes())
            .await
            .map_err(|e| format!("failed to write to wl-copy stdin: {e}"))?;
        stdin
            .shutdown()
            .await
            .map_err(|e| format!("failed to close wl-copy stdin: {e}"))?;
        drop(stdin);

        let status = child
            .wait()
            .await
            .map_err(|e| format!("failed waiting for wl-copy: {e}"))?;
        if !status.success() {
            return Err(format!("wl-copy exited with status {status}"));
        }
        Ok(())
    };

    timeout(WL_COPY_TIMEOUT, io_fut).await.map_err(|_| {
        let _ = child.start_kill();
        "wl-copy timed out after 2s".to_string()
    })?
}
