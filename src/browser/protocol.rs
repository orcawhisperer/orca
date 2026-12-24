//! Browser bridge wire protocol DTOs, constants, URL/origin validators,
//! tab query matchers, and Chrome/Brave Native Messaging Host install helpers.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::brain::BrainError;
use crate::decisions::DecisionError;
pub use crate::tool_policy::{
    is_allowed_http_url, validate_browser_media_args, validate_browser_tab_control_action,
};
pub use crate::types::PostReview;

/// Wire protocol schema version (`"v": 1`).
pub const PROTOCOL_VERSION: u32 = 1;

/// Canonical deterministic MV3 Extension ID derived from the dev SPKI key in `manifest.json`.
pub const CANONICAL_EXTENSION_ID: &str = "impkpchfibifmcehmadlbcgchiaccean";

/// Expected MV3 Extension ID validated during every browser bridge `hello` handshake.
pub const ORCA_EXPECTED_EXTENSION_ID: &str = CANONICAL_EXTENSION_ID;

/// Returns `true` iff `extension_id` matches [`ORCA_EXPECTED_EXTENSION_ID`] exactly.
pub fn is_expected_extension_id(extension_id: &str) -> bool {
    extension_id == ORCA_EXPECTED_EXTENSION_ID
}

/// Registered Chrome/Brave Native Messaging Host manifest identifier.
pub const NATIVE_HOST_NAME: &str = "com.orca.browser_bridge";

/// Maximum NDJSON line size accepted over `browser.sock` (4 MiB).
pub const MAX_SOCKET_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Default maximum interactive elements requested per DOM snapshot.
pub const DEFAULT_MAX_ELEMENTS: usize = 200;

/// Default maximum visible text characters requested per DOM snapshot.
pub const DEFAULT_MAX_TEXT_CHARS: usize = 6000;

/// Default navigation wait timeout (ms) sent to `navigate` / `open_tab` RPCs.
pub const DEFAULT_NAVIGATE_WAIT_MS: u64 = 12_000;

/// Extra RPC headroom (ms) added above `wait_complete_ms` so Rust never times out an in-flight
/// navigation before the extension's graceful timeout commit check runs.
pub(super) const NAVIGATE_RPC_HEADROOM_MS: u64 = 3_000;

/// Timeout (ms) for best-effort live visual indicator RPCs (never stalls or aborts a task).
pub(super) const INDICATOR_RPC_TIMEOUT_MS: u64 = 750;

/// Default maximum readable characters extracted by `browser_copy_page` (`extract_text`).
pub const DEFAULT_EXTRACT_TEXT_MAX_CHARS: usize = 180_000;

/// Timeout for piping extracted page text into `wl-copy`.
pub(super) const WL_COPY_TIMEOUT: Duration = Duration::from_secs(2);

/// Canonical `jev-ultrafast` browser agent operation kinds (including smooth edge scrolls).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BrowserActionKind {
    Click,
    TypeText,
    Select,
    ScrollDown,
    ScrollUp,
    ScrollTop,
    ScrollBottom,
    Wait,
    Done,
    Blocked,
}

impl BrowserActionKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Click => "click",
            Self::TypeText => "type_text",
            Self::Select => "select",
            Self::ScrollDown => "scroll_down",
            Self::ScrollUp => "scroll_up",
            Self::ScrollTop => "scroll_top",
            Self::ScrollBottom => "scroll_bottom",
            Self::Wait => "wait",
            Self::Done => "done",
            Self::Blocked => "blocked",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "click" => Some(Self::Click),
            "type_text" => Some(Self::TypeText),
            "select" => Some(Self::Select),
            "scroll_down" => Some(Self::ScrollDown),
            "scroll_up" => Some(Self::ScrollUp),
            "scroll_top" => Some(Self::ScrollTop),
            "scroll_bottom" => Some(Self::ScrollBottom),
            "wait" => Some(Self::Wait),
            "done" => Some(Self::Done),
            "blocked" => Some(Self::Blocked),
            _ => None,
        }
    }

    pub fn is_scroll(self) -> bool {
        matches!(
            self,
            Self::ScrollDown | Self::ScrollUp | Self::ScrollTop | Self::ScrollBottom
        )
    }
}

#[derive(Debug, Error)]
pub enum BrowserError {
    #[error("browser control is disabled in config")]
    Disabled,
    #[error("browser bridge is not connected (open Brave/Chromium with the Orca Browser Bridge extension loaded)")]
    NotConnected,
    #[error("browser bridge disconnected while waiting for response")]
    Disconnected,
    #[error("browser bridge socket {0} is already bound by another process")]
    AlreadyBound(PathBuf),
    #[error("browser RPC timed out after {0}ms")]
    Timeout(u64),
    #[error("browser operation cancelled")]
    Cancelled,
    #[error("URL blocked by safety policy: {0}")]
    RestrictedUrl(String),
    #[error("browser RPC error ({code}): {message}")]
    Rpc {
        code: String,
        message: String,
        stale: bool,
    },
    #[error("browser action denied by user: {0}")]
    ApprovalDenied(String),
    #[error("browser decision error: {0}")]
    Decision(#[from] DecisionError),
    #[error("browser field-text generation error: {0}")]
    Gemini(#[from] BrainError),
    #[error("browser JSON protocol error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("browser socket frame exceeded maximum size")]
    FrameTooLarge,
    #[error("browser I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl BrowserError {
    pub fn is_stale_rpc(&self) -> bool {
        matches!(
            self,
            Self::Rpc { code, stale, .. }
                if *stale || matches!(code.as_str(), "stale_snapshot" | "target_occluded")
        )
    }
}

// ============================================================================
// Wire Protocol Envelopes & DTOs (Byte-for-Byte Match with MV3 protocol.js)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RpcErrorPayload {
    pub code: String,
    pub message: String,
    #[serde(default)]
    pub stale: bool,
}

/// Extension -> Daemon JSON envelope.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum IncomingBridgeMessage {
    Hello {
        v: u32,
        extension_id: String,
        extension_version: String,
        #[serde(default)]
        browser_user_agent: String,
        #[serde(default)]
        capabilities: Vec<String>,
    },
    Pong {
        v: u32,
        id: String,
        ts_ms: i64,
    },
    Response {
        v: u32,
        id: String,
        ok: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        result: Option<Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<RpcErrorPayload>,
    },
}

/// Daemon -> Extension JSON envelope (`"v": 1`, `"id": "<req-id>"`, flattened `"type"`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OutgoingRpcEnvelope {
    pub v: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_since_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page_since_ms: Option<i64>,
    pub id: String,
    #[serde(flatten)]
    pub payload: RpcRequestPayload,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RpcRequestPayload {
    Ping {
        ts_ms: i64,
    },
    ListTabs {
        active_window_only: bool,
    },
    GetActiveTab,
    OpenTab {
        url: String,
        active: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        wait_complete_ms: Option<u64>,
    },
    FocusTab {
        tab_id: i64,
    },
    CloseTab {
        tab_id: i64,
    },
    Navigate {
        tab_id: Option<i64>,
        url: String,
        wait_complete_ms: u64,
    },
    Snapshot {
        tab_id: Option<i64>,
        max_elements: usize,
        max_text_chars: usize,
        include_screenshot: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        watch_job: Option<String>,
    },
    CheckFresh {
        tab_id: i64,
        snapshot_epoch: u64,
        origin: String,
        kind: String,
        node_id: Option<u64>,
        option_value: Option<String>,
        page_key: Option<Value>,
        node_guard: Option<Value>,
        marker: Option<Value>,
    },
    Act {
        tab_id: i64,
        snapshot_epoch: u64,
        origin: String,
        kind: String,
        node_id: Option<u64>,
        text: Option<String>,
        option_value: Option<String>,
        delta_y: Option<i32>,
        page_key: Option<Value>,
        node_guard: Option<Value>,
        marker: Option<Value>,
    },
    GuideControl {
        tab_id: i64,
        guide_id: String,
        label: String,
        role: Option<String>,
    },
    ClearGuide {
        tab_id: i64,
        guide_id: String,
    },
    ShowBadges {
        tab_id: Option<i64>,
        max_elements: usize,
    },
    HideBadges {
        tab_id: Option<i64>,
    },
    InspectBadge {
        tab_id: Option<i64>,
        num: u32,
    },
    ClickBadge {
        tab_id: Option<i64>,
        num: u32,
        snapshot_epoch: u64,
        origin: String,
        page_key: Value,
        node_guard: Value,
    },
    SetIndicator {
        tab_id: Option<i64>,
        active: bool,
        label: Option<String>,
        step: Option<usize>,
        max_steps: Option<usize>,
        highlight_node_id: Option<i64>,
    },
    ExtractText {
        tab_id: Option<i64>,
        max_chars: usize,
    },
    #[serde(rename = "media_control")]
    MediaControl {
        tab_id: Option<i64>,
        action: String,
        value: Option<f64>,
    },
    #[serde(rename = "tab_control")]
    TabControl {
        action: String,
        tab_id: Option<i64>,
        force_pinned: bool,
        bypass_cache: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        watch_job: Option<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BrowserHello {
    pub extension_id: String,
    pub extension_version: String,
    pub browser_user_agent: String,
    pub capabilities: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BrowserStatusInfo {
    pub enabled: bool,
    pub connected: bool,
    pub socket_path: String,
    pub hello: Option<BrowserHello>,
    pub cached_badges_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BrowserTab {
    pub tab_id: i64,
    pub window_id: i64,
    #[serde(default)]
    pub index: i64,
    #[serde(default)]
    pub active: bool,
    #[serde(default)]
    pub url: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub audible: bool,
    #[serde(default)]
    pub pinned: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ListTabsResult {
    #[serde(default)]
    pub tabs: Vec<BrowserTab>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SingleTabResult {
    pub tab: BrowserTab,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FocusTabResult {
    pub tab_id: i64,
    pub window_id: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CloseTabResult {
    pub closed: bool,
    pub tab_id: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NavigateResult {
    pub tab_id: i64,
    pub url: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub status: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ViewportInfo {
    #[serde(default)]
    pub w: f64,
    #[serde(default)]
    pub h: f64,
    #[serde(default)]
    pub scroll_x: f64,
    #[serde(default)]
    pub scroll_y: f64,
    #[serde(default)]
    pub scroll_height: f64,
    #[serde(default)]
    pub scroll_pct: Option<u8>,
    #[serde(default)]
    pub at_top: Option<bool>,
    #[serde(default)]
    pub at_bottom: Option<bool>,
}

impl ViewportInfo {
    /// Returns whether the viewport is currently at the top edge (`scroll_y <= 2` fallback).
    pub fn is_at_top(&self) -> bool {
        self.at_top.unwrap_or(self.scroll_y <= 2.0)
    }

    /// Returns whether the viewport is currently at the bottom edge.
    pub fn is_at_bottom(&self) -> bool {
        self.at_bottom.unwrap_or_else(|| {
            let max_y = (self.scroll_height - self.h).max(0.0);
            max_y <= 2.0 || self.scroll_y >= max_y - 2.0
        })
    }

    /// Returns scroll progress percentage `0..=100`.
    pub fn effective_scroll_pct(&self) -> u8 {
        self.scroll_pct.unwrap_or_else(|| {
            let max_y = (self.scroll_height - self.h).max(0.0);
            if max_y <= 1.0 {
                100
            } else {
                ((self.scroll_y / max_y).clamp(0.0, 1.0) * 100.0).round() as u8
            }
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ActionRect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SnapshotAction {
    pub id: String,
    pub kind: String,
    #[serde(default)]
    pub node_id: Option<u64>,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub context: Option<String>,
    #[serde(default)]
    pub value: String,
    #[serde(default)]
    pub current_value: Option<String>,
    #[serde(default)]
    pub option_value: Option<String>,
    #[serde(default)]
    pub checked: Option<bool>,
    #[serde(default)]
    pub selected: Option<bool>,
    #[serde(default)]
    pub expanded: Option<bool>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub focused: bool,
    #[serde(default)]
    pub delta_y: Option<i32>,
    #[serde(default)]
    pub rect: Option<ActionRect>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BrowserSnapshot {
    pub tab_id: i64,
    #[serde(default)]
    pub window_id: i64,
    pub url: String,
    pub origin: String,
    #[serde(default)]
    pub title: String,
    pub snapshot_epoch: u64,
    #[serde(default)]
    pub time_origin: f64,
    #[serde(default)]
    pub viewport: ViewportInfo,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub omitted_actions: usize,
    #[serde(default)]
    pub actions: Vec<SnapshotAction>,
    #[serde(default)]
    pub page_key: Value,
    #[serde(default)]
    pub guards: BTreeMap<String, Value>,
    #[serde(default)]
    pub marker: Value,
    #[serde(default)]
    pub screenshot_b64: Option<String>,
    #[serde(default)]
    pub screenshot_mime_type: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CheckFreshRequest {
    pub tab_id: i64,
    pub snapshot_epoch: u64,
    pub origin: String,
    pub kind: String,
    pub node_id: Option<u64>,
    pub option_value: Option<String>,
    pub page_key: Option<Value>,
    pub node_guard: Option<Value>,
    pub marker: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckFreshResult {
    pub fresh: bool,
    #[serde(default)]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ActRequest {
    pub tab_id: i64,
    pub snapshot_epoch: u64,
    pub origin: String,
    pub kind: String,
    pub node_id: Option<u64>,
    pub text: Option<String>,
    pub option_value: Option<String>,
    pub delta_y: Option<i32>,
    pub page_key: Option<Value>,
    pub node_guard: Option<Value>,
    pub marker: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ActResult {
    pub executed_kind: String,
    #[serde(default)]
    pub node_id: Option<u64>,
    #[serde(default)]
    pub url: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub settled_ms: u64,
    /// New, matching X status receipt observed after this dispatch. Missing means unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_url: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BadgeItem {
    pub num: u32,
    pub node_id: u64,
    pub kind: String,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ShowBadgesResult {
    pub tab_id: i64,
    #[serde(default)]
    pub origin: String,
    #[serde(default)]
    pub snapshot_epoch: u64,
    #[serde(default)]
    pub count: usize,
    #[serde(default)]
    pub badges: Vec<BadgeItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HideBadgesResult {
    pub hidden: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InspectBadgeResult {
    pub tab_id: i64,
    #[serde(default)]
    pub origin: String,
    #[serde(default)]
    pub href: String,
    pub snapshot_epoch: u64,
    pub num: u32,
    pub node_id: u64,
    pub kind: String,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub page_key: Value,
    #[serde(default)]
    pub node_guard: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ClickBadgeResult {
    pub clicked: bool,
    pub num: u32,
    #[serde(default)]
    pub node_id: Option<u64>,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SetIndicatorResult {
    #[serde(default)]
    pub active: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExtractTextResult {
    pub tab_id: i64,
    #[serde(default)]
    pub url: String,
    #[serde(default)]
    pub origin: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub char_count: usize,
    #[serde(default)]
    pub truncated: bool,
}

/// Safe metadata returned by [`super::BrowserManager::copy_page_to_clipboard`] (never returns raw page text).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CopyPageResult {
    pub copied: bool,
    pub tab_id: i64,
    pub origin: String,
    pub title: String,
    pub char_count: usize,
    pub truncated: bool,
}

/// Result returned by [`super::BrowserManager::switch_tab`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SwitchTabResult {
    pub tab_id: i64,
    pub window_id: i64,
    pub url: String,
    pub title: String,
}

fn default_playback_rate() -> f64 {
    1.0
}

/// Structured state returned by the MV3 extension's `"media_control"` RPC (strictly origin +
/// playback telemetry — zero untrusted webpage titles or URL paths).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BrowserMediaResult {
    pub tab_id: i64,
    #[serde(default)]
    pub origin: String,
    #[serde(default)]
    pub action: String,
    #[serde(default)]
    pub volume_pct: u8,
    #[serde(default)]
    pub muted: bool,
    #[serde(default)]
    pub paused: bool,
    #[serde(default = "default_playback_rate")]
    pub playback_rate: f64,
    #[serde(default)]
    pub current_time_secs: f64,
    #[serde(default)]
    pub duration_secs: Option<f64>,
    #[serde(default)]
    pub used_youtube_api: bool,
    /// Native fullscreen and an in-tab expansion are distinct outcomes.
    #[serde(default)]
    pub fullscreen: Option<bool>,
    #[serde(default)]
    pub expanded: bool,
}

/// Structured state returned by the MV3 extension's `"tab_control"` RPC.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BrowserTabControlResult {
    #[serde(default)]
    pub action: String,
    pub tab_id: i64,
    #[serde(default)]
    pub origin: String,
    #[serde(default)]
    pub closed_origin: Option<String>,
    #[serde(default)]
    pub remaining_tabs: Option<usize>,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub bypass_cache: Option<bool>,
    #[serde(default)]
    pub new_tab_id: Option<i64>,
    #[serde(default)]
    pub window_id: Option<i64>,
    #[serde(default)]
    pub tab: Option<BrowserTab>,
    #[serde(default)]
    pub pinned: Option<bool>,
    #[serde(default)]
    pub muted: Option<bool>,
}

/// Optional execution parameters for [`super::BrowserManager::run_goal_with_options`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BrowserGoalOptions {
    pub tab_id: Option<i64>,
    pub start_url: Option<String>,
    pub new_tab: Option<bool>,
    pub privacy_mode: bool,
}

/// Request sent to the A2UI `ApprovalOverlay` requester when a browser action or badge click
/// is flagged high-risk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrowserApprovalRequest {
    pub tab_id: i64,
    pub origin: String,
    pub action_summary: String,
    pub risk_reason: String,
    /// Only present for a verified, original plain-text post on X.
    pub post_review: Option<PostReview>,
}

/// Async approval gate implemented by `orcad` (minting `ApprovalOverlay` + awaiting
/// `oneshot::Receiver<bool>`) and mocked in unit tests.
#[async_trait]
pub trait BrowserApprovalRequester: Send + Sync {
    async fn request_approval(
        &self,
        req: BrowserApprovalRequest,
        cancel: &CancellationToken,
    ) -> Result<bool, String>;
}

/// Final outcome of a `jev-ultrafast` `run_goal` execution.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BrowserGoalOutcome {
    /// `"done"` | `"blocked"` | `"denied"` | `"injection_aborted"` | `"cancelled"`
    pub status: String,
    pub summary: String,
    /// Budget consumed, including waits and retries.
    pub steps: usize,
    /// Confirmed operations only. A selected page may have been open already.
    #[serde(default)]
    pub confirmed_actions: Vec<ConfirmedBrowserAction>,
    pub decisions_made: usize,
    #[serde(default)]
    pub final_url: Option<String>,
    #[serde(default)]
    pub final_title: Option<String>,
    pub approval_requested: bool,
    pub aborted_injection: bool,
    #[serde(default)]
    pub action_log: Vec<String>,
}

/// A browser acknowledgement does not prove an external business outcome.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ConfirmedBrowserAction {
    SelectedPage,
    Click,
    TypeText,
    Select,
    Scroll,
    GoBack,
}

/// In-page active-control indicator state sent via [`super::BrowserManager::set_indicator`].
#[derive(Debug, Clone, Default)]
pub struct BrowserIndicatorState {
    pub tab_id: Option<i64>,
    pub active: bool,
    pub label: Option<String>,
    pub step: Option<usize>,
    pub max_steps: Option<usize>,
    pub highlight_node_id: Option<i64>,
}

// ============================================================================
// Origin, URL, Tab-Query & Formatting Validators
// ============================================================================

/// Strictly validates and canonicalizes `BrowserMediaResult.origin` returned by the extension
/// so spoofed schemes, control characters, whitespace, embedded credentials, or path payloads
/// from untrusted page contexts can never reach `ToolResult.summary` / LLM / TTS.
pub(crate) fn validate_media_result_origin(raw: &str) -> Result<String, BrowserError> {
    if raw.is_empty() || raw.len() > 256 || raw.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return Err(BrowserError::RestrictedUrl(
            "invalid media_control origin".to_string(),
        ));
    }
    let lower = raw.to_ascii_lowercase();
    if !lower.starts_with("http://") && !lower.starts_with("https://") {
        return Err(BrowserError::RestrictedUrl(
            "media_control origin must start with http:// or https://".to_string(),
        ));
    }
    is_allowed_http_url(raw).map_err(BrowserError::RestrictedUrl)?;
    let parsed = Url::parse(raw)
        .map_err(|_| BrowserError::RestrictedUrl("malformed media_control origin".to_string()))?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(BrowserError::RestrictedUrl(
            "media_control origin must not contain credentials".to_string(),
        ));
    }
    let canonical = parsed.origin().ascii_serialization();
    if !canonical.starts_with("http://") && !canonical.starts_with("https://") {
        return Err(BrowserError::RestrictedUrl(
            "non-network media_control origin rejected".to_string(),
        ));
    }
    Ok(canonical)
}

pub(crate) fn validate_optional_tab_origin(raw: &str) -> Result<String, BrowserError> {
    if raw.is_empty() {
        return Ok(String::new());
    }
    validate_media_result_origin(raw)
}

pub(super) fn format_preview_text(raw: &str, max_chars: usize) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = collapsed.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{prefix}...")
    } else {
        prefix
    }
}

pub(super) fn detect_screenshot_mime(b64: &str, explicit: Option<&str>) -> String {
    if let Some(m) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return m.to_string();
    }
    let trimmed = b64.trim();
    if trimmed.starts_with("/9j/") {
        "image/jpeg".to_string()
    } else if trimmed.starts_with("UklGR") {
        "image/webp".to_string()
    } else {
        "image/png".to_string()
    }
}

/// Decodes standard RFC-4648 base64 payloads (ignoring ASCII whitespace) into raw bytes.
/// Returns `None` on invalid characters, invalid length, or invalid padding.
pub(super) fn decode_base64_strict(raw: &str) -> Option<Vec<u8>> {
    let cleaned: Vec<u8> = raw.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if cleaned.is_empty() || !cleaned.len().is_multiple_of(4) {
        return None;
    }
    let decode_char = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let (chunks, remainder) = cleaned.as_chunks::<4>();
    if !remainder.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(chunks.len() * 3);
    let total_chunks = chunks.len();
    for (idx, chunk) in chunks.iter().enumerate() {
        let is_last = idx + 1 == total_chunks;
        let a = decode_char(chunk[0])?;
        let b = decode_char(chunk[1])?;
        let pad2 = chunk[2] == b'=';
        let pad3 = chunk[3] == b'=';
        if (pad2 || pad3) && !is_last {
            return None;
        }
        if pad2 && !pad3 {
            return None;
        }
        let c = if pad2 { 0 } else { decode_char(chunk[2])? };
        let d = if pad3 { 0 } else { decode_char(chunk[3])? };
        out.push((a << 2) | (b >> 4));
        if !pad2 {
            out.push((b << 4) | (c >> 2));
        }
        if !pad3 {
            out.push((c << 6) | d);
        }
    }
    Some(out)
}

pub(super) fn host_label_from_url(raw_url: &str) -> String {
    Url::parse(raw_url)
        .ok()
        .and_then(|u| u.host_str().map(str::to_string))
        .map(|h| h.strip_prefix("www.").unwrap_or(&h).to_string())
        .filter(|h| !h.is_empty())
        .unwrap_or_else(|| "page".to_string())
}

pub(super) fn normalize_host_for_match(url_str: &str) -> Option<String> {
    let host = Url::parse(url_str)
        .ok()?
        .host_str()?
        .trim_end_matches('.')
        .to_ascii_lowercase();
    Some(host.strip_prefix("www.").unwrap_or(&host).to_string())
}

pub(super) fn same_host_family(url_a: &str, url_b: &str) -> bool {
    let (Some(a), Some(b)) = (
        normalize_host_for_match(url_a),
        normalize_host_for_match(url_b),
    ) else {
        return false;
    };
    if a == b {
        return true;
    }
    matches!(
        (a.as_str(), b.as_str()),
        ("x.com", "twitter.com")
            | ("twitter.com", "x.com")
            | ("gmail.com", "mail.google.com")
            | ("mail.google.com", "gmail.com")
    )
}

/// Returns `true` ONLY when `committed_url` matches `requested_url` on:
/// - allowed HTTP(S) scheme (no HTTPS -> HTTP downgrade),
/// - host family + explicit non-default port,
/// - segment-boundary path prefix (so `/mail/u/1` NEVER matches `/mail/u/0` or `/mail/u/10`,
///   `/spreadsheets/d/AAA` NEVER matches `/spreadsheets/d/BBB`, `/org/b` NEVER matches `/org/a`),
/// - all requested query parameters (if any).
pub(super) fn url_matches_target_host_and_path(committed_url: &str, requested_url: &str) -> bool {
    if is_allowed_http_url(committed_url).is_err() || is_allowed_http_url(requested_url).is_err() {
        return false;
    }
    if !same_host_family(committed_url, requested_url) {
        return false;
    }
    let (Ok(cur), Ok(req)) = (Url::parse(committed_url), Url::parse(requested_url)) else {
        return false;
    };
    if req.scheme() == "https" && cur.scheme() != "https" {
        return false;
    }
    if req.port() != cur.port() {
        return false;
    }
    let req_path = req.path().trim_end_matches('/');
    let cur_path = cur.path().trim_end_matches('/');
    if !req_path.is_empty()
        && cur_path != req_path
        && !cur_path
            .strip_prefix(req_path)
            .is_some_and(|rest| rest.starts_with('/'))
    {
        return false;
    }
    let cur_pairs: Vec<(String, String)> = cur
        .query_pairs()
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    for (rk, rv) in req.query_pairs() {
        if !cur_pairs
            .iter()
            .any(|(ck, cv)| ck == rk.as_ref() && cv == rv.as_ref())
        {
            return false;
        }
    }
    true
}

pub(super) fn url_has_specific_path_or_query(raw_url: &str) -> bool {
    Url::parse(raw_url).ok().is_some_and(|u| {
        let path = u.path();
        (!path.is_empty() && path != "/") || u.query().is_some()
    })
}

pub(super) fn brand_query_domains(query_lower: &str) -> &'static [&'static str] {
    match query_lower.trim() {
        "twitter" | "tweet" | "x" | "x.com" => &["x.com", "twitter.com"],
        "youtube" | "yt" | "ютуб" => &["youtube.com", "youtu.be", "music.youtube.com"],
        "spotify" => &["open.spotify.com", "spotify.com"],
        "twitch" => &["twitch.tv"],
        "vimeo" => &["vimeo.com"],
        "soundcloud" => &["soundcloud.com"],
        "apple music" => &["music.apple.com"],
        "gmail" | "mail" => &["mail.google.com"],
        "github" => &["github.com"],
        "google docs" | "docs" => &["docs.google.com"],
        "google drive" | "drive" => &["drive.google.com"],
        "reddit" => &["reddit.com"],
        "wikipedia" | "wiki" => &["wikipedia.org"],
        "linkedin" => &["linkedin.com"],
        "netflix" => &["netflix.com"],
        "chatgpt" => &["chatgpt.com"],
        "claude" => &["claude.ai"],
        "hacker news" | "hackernews" | "hn" => &["news.ycombinator.com"],
        "stack overflow" | "stackoverflow" => &["stackoverflow.com"],
        _ => &[],
    }
}

/// Computes a relevance score for matching a lowercased `needle` query against a browser tab:
/// - `4`: exact host, subdomain, or known brand domain match
/// - `3`: exact case-insensitive title match
/// - `2`: title contains query
/// - Ignore URL path/query substrings. A known service requires its host.
/// - `0`: no match
pub(super) fn tab_query_match_score(tab: &BrowserTab, needle: &str, extra_hosts: &[&str]) -> u8 {
    let title_lower = tab.title.trim().to_lowercase();
    let host_lower = Url::parse(&tab.url)
        .ok()
        .and_then(|u| u.host_str().map(str::to_ascii_lowercase))
        .unwrap_or_default();

    if (extra_hosts.is_empty()
        && (host_lower == needle || host_lower.ends_with(&format!(".{needle}"))))
        || extra_hosts
            .iter()
            .any(|d| host_lower == *d || host_lower.ends_with(&format!(".{d}")))
    {
        4
    } else if !extra_hosts.is_empty() || (needle.contains('.') && !needle.contains(' ')) {
        // Titles are content controlled by a site. "YouTube" in a headline
        // is not a destination, even if the real service is closed.
        0
    } else if title_lower == needle {
        3
    } else if title_lower.contains(needle) {
        2
    } else {
        0
    }
}

pub(super) fn is_navigation_timeout_err(err: &BrowserError) -> bool {
    matches!(err, BrowserError::Rpc { code, .. } if code == "navigation_timeout")
}

pub(super) fn parse_timeout_tab_id(err: &BrowserError) -> Option<i64> {
    let BrowserError::Rpc { code, message, .. } = err else {
        return None;
    };
    if code != "navigation_timeout" {
        return None;
    }
    for prefix in ["Opening tab ", "Navigation on tab "] {
        if let Some(rest) = message.strip_prefix(prefix) {
            let digits = rest.split_whitespace().next()?;
            if let Ok(tid) = digits.parse::<i64>() {
                if tid >= 0 {
                    return Some(tid);
                }
            }
        }
    }
    None
}

// ============================================================================
// Native Messaging Host Manifest Installer (`orca-ctl browser install-host`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct InstallNativeHostReport {
    pub host_binary: PathBuf,
    pub manifest_paths: Vec<PathBuf>,
    pub extension_id: String,
    pub extension_dir: PathBuf,
    pub instructions: String,
}

/// Installs `com.orca.browser_bridge.json` (`0600` permissions) for Brave-Origin, Brave-Browser,
/// and Chromium pointing to `host_bin_path` (typically `~/.local/bin/orca-browser-host`).
pub fn install_native_host(host_bin_path: &Path) -> Result<InstallNativeHostReport, BrowserError> {
    let home = std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| {
            BrowserError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "HOME environment variable is not set; refusing to install Native Messaging Host manifests",
            ))
        })?;
    install_native_host_in_home(host_bin_path, &home)
}

/// Testable helper installing Native Messaging Host manifests relative to `home`.
pub fn install_native_host_in_home(
    host_bin_path: &Path,
    home: &Path,
) -> Result<InstallNativeHostReport, BrowserError> {
    let expanded_bin = if let Some(rest) = host_bin_path.to_string_lossy().strip_prefix("~/") {
        home.join(rest)
    } else {
        host_bin_path.to_path_buf()
    };

    if !expanded_bin.is_absolute() {
        return Err(BrowserError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "host binary path '{}' must be an absolute path (or start with '~/')",
                host_bin_path.display()
            ),
        )));
    }

    let resolved_bin = if expanded_bin.exists() {
        let canonical = fs::canonicalize(&expanded_bin)?;
        if canonical.is_dir() {
            return Err(BrowserError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "host binary path '{}' is a directory, not an executable",
                    canonical.display()
                ),
            )));
        }
        canonical
    } else {
        expanded_bin
    };

    let manifest_json = serde_json::to_string_pretty(&json!({
        "name": NATIVE_HOST_NAME,
        "description": "Omarchy Orca Native Browser Bridge",
        "path": resolved_bin.to_string_lossy(),
        "type": "stdio",
        "allowed_origins": [
            format!("chrome-extension://{CANONICAL_EXTENSION_ID}/")
        ]
    }))?;

    let config_root = home.join(".config");
    let targets: Vec<(PathBuf, bool)> = vec![
        (
            config_root
                .join("BraveSoftware")
                .join("Brave-Origin")
                .join("NativeMessagingHosts"),
            true, // always install for Brave-Origin
        ),
        (
            config_root
                .join("BraveSoftware")
                .join("Brave-Browser")
                .join("NativeMessagingHosts"),
            false, // install if Brave-Browser config dir exists
        ),
        (
            config_root.join("chromium").join("NativeMessagingHosts"),
            true, // always install for Chromium
        ),
    ];

    let mut written = Vec::new();
    for (dir, always_create) in targets {
        let browser_dir = dir.parent().unwrap_or(&dir);
        if !always_create && !browser_dir.exists() {
            continue;
        }
        fs::create_dir_all(&dir)?;
        let manifest_path = dir.join(format!("{NATIVE_HOST_NAME}.json"));
        write_file_0600(&manifest_path, manifest_json.as_bytes())?;
        written.push(manifest_path);
    }

    let extension_dir = detect_extension_dir();
    let instructions = format!(
        "Installed Native Messaging Host manifests for extension ID {CANONICAL_EXTENSION_ID}.\n\
         Next steps:\n\
         1. Ensure {} is installed and executable (e.g. copy target/release/orca-browser-host).\n\
         2. Load the unpacked extension from {} (via chrome://extensions -> Load unpacked, or --load-extension={} in ~/.config/brave-origin-flags.conf).\n\
         3. Verify connection with: orca-ctl browser status",
        resolved_bin.display(),
        extension_dir.display(),
        extension_dir.display(),
    );

    Ok(InstallNativeHostReport {
        host_binary: resolved_bin,
        manifest_paths: written,
        extension_id: CANONICAL_EXTENSION_ID.to_string(),
        extension_dir,
        instructions,
    })
}

pub(super) const PACKAGED_EXTENSION_DIR: &str = "/usr/share/orca/extension/orca-browser-bridge";

fn has_extension_manifest(dir: &Path) -> bool {
    dir.is_dir() && dir.join("manifest.json").is_file()
}

pub(super) fn detect_extension_dir_from(
    exe: Option<&Path>,
    cwd: Option<&Path>,
    packaged_dir: &Path,
    manifest_dir: &Path,
) -> PathBuf {
    let rel = Path::new("extension").join("orca-browser-bridge");
    if let Some(exe) = exe {
        for ancestor in exe.ancestors().skip(1) {
            let candidate = ancestor.join(&rel);
            if has_extension_manifest(&candidate) {
                return candidate;
            }
        }
    }
    if let Some(cwd) = cwd {
        let candidate = cwd.join(&rel);
        if has_extension_manifest(&candidate) {
            return candidate;
        }
    }
    if has_extension_manifest(packaged_dir) {
        return packaged_dir.to_path_buf();
    }
    manifest_dir.join(rel)
}

fn detect_extension_dir() -> PathBuf {
    let exe = std::env::current_exe().ok();
    let cwd = std::env::current_dir().ok();
    detect_extension_dir_from(
        exe.as_deref(),
        cwd.as_deref(),
        Path::new(PACKAGED_EXTENSION_DIR),
        Path::new(env!("CARGO_MANIFEST_DIR")),
    )
}

/// Symlink-safe atomic `0600` file write: rejects a symlink parent directory, creates a fresh
/// sibling temporary file with `O_CREAT | O_EXCL` (`create_new(true)`), enforces `0600` on the
/// open file descriptor (`fchmod`), flushes, and atomically `rename()`s into `path` (replacing
/// any symlink at `path` rather than truncating or chmodding its target).
fn write_file_0600(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = path.parent().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "manifest path has no parent directory",
        )
    })?;
    if fs::symlink_metadata(parent)?.file_type().is_symlink() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "refusing to write Native Messaging Host manifest into symlink directory '{}'",
                parent.display()
            ),
        ));
    }

    let tmp_name = format!(
        ".{}.tmp-{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("manifest"),
        uuid::Uuid::new_v4().simple()
    );
    let tmp_path = parent.join(tmp_name);

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }

    let write_res = (|| -> std::io::Result<()> {
        let mut f = opts.open(&tmp_path)?;
        #[cfg(unix)]
        {
            f.set_permissions(fs::Permissions::from_mode(0o600))?;
        }
        f.write_all(bytes)?;
        f.write_all(b"\n")?;
        f.flush()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}
