//! Trusted A2UI v1.1–aligned Declarative Surface Engine ("Data, Not Code").
//!
//! Security model:
//! - Only trusted Rust builders inside `orcad` (never untrusted LLMs or external web/clipboard
//!   payloads) mint surfaces (`approval`, `job_diff`, `crash_triage`, `info_card`,
//!   `usage_metrics`, `quick_control`, `timer`, `memory`).
//! - Surfaces consist strictly of the 13 audited catalog component primitives (`card`, `column`,
//!   `row`, `text`, `badge`, `key_value`, `code_block`, `divider`, `button`, `progress_bar`,
//!   `metric_tile`, `list_row`, `copy_button`) validated for recursion depth (`<= 6`), total
//!   component count (`<= 64`), identifier syntax, numeric ranges (`value <= 100`), and bounded
//!   sanitized strings (control characters and Unicode bidi overrides stripped; literal `<`/`>`
//!   preserved for `Text.PlainText` rendering).
//! - Every interactive surface carries a cryptographically random 128-bit (32-hex-char)
//!   single-use `nonce`. `SurfaceRegistry::consume_action` / `resolve_action` verifies the
//!   surface ID, allowed `action_id`, expiry TTL, and constant-time nonce match, then atomically
//!   consumes the surface so replay and cross-surface forgery are impossible. `copy_button` is
//!   purely client-side (Wayland clipboard via wl-copy stdin) with no daemon nonce roundtrip.

use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::io::Read;
use std::sync::Mutex;

use chrono::Utc;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

pub use crate::codec::sanitize_single_line;
use crate::codec::{is_bidi_control, truncate_chars_ellipsis};
use crate::events::CrashTriageAssessment;
use crate::types::{JobEffort, SubmitJobRequest};

/// A2UI declarative surface schema version.
pub const A2UI_VERSION: u32 = 1;

/// Maximum allowed nesting depth for component trees (root components start at depth 1).
pub const A2UI_MAX_DEPTH: usize = 6;

/// Maximum total number of components permitted in a single surface (A2UI v1.1).
pub const A2UI_MAX_COMPONENTS: usize = 64;

/// Maximum number of active drawer surfaces retained in `ui_state.json` (newest first).
pub const A2UI_MAX_DRAWER_SURFACES: usize = 6;

/// Maximum number of `crash_triage` drawer surfaces retained simultaneously so crash bursts
/// can never crowd out pending `job_diff` review cards or everyday response cards.
pub const A2UI_MAX_NON_DIFF_DRAWER_SURFACES: usize = 3;

/// Default expiry TTL (ms) for non-blocking Glance Cards (12 seconds).
pub const A2UI_GLANCE_TTL_MS: i64 = 12_000;

/// Default expiry TTL (ms) for interactive File Results cards (20 seconds so users have
/// comfortable time to click Open, Preview, or Reveal).
pub const A2UI_FILE_RESULTS_TTL_MS: i64 = 20_000;

pub use crate::worktree::ApprovalIsolation;
use crate::worktree::ReviewedWorkspace;
use std::sync::Arc;

/// What the user is agreeing to. A Git worktree alone does not isolate a process.
#[derive(Clone, Copy)]
pub struct ApprovalAccess {
    pub isolation: ApprovalIsolation,
    pub sandbox: crate::types::WorkerSandboxMode,
}

impl ApprovalAccess {
    fn unconfined(self) -> bool {
        self.sandbox == crate::types::WorkerSandboxMode::Off
    }

    fn mode(self) -> &'static str {
        if self.unconfined() {
            "No OS sandbox. Worker has your file permissions."
        } else {
            "Bubblewrap sandbox required"
        }
    }

    fn risk(self) -> &'static str {
        if self.unconfined() {
            "high"
        } else {
            self.isolation.risk_level()
        }
    }
}

impl ApprovalIsolation {
    pub fn display_label(self) -> &'static str {
        match self {
            Self::GitWorktree => "Git worktree (review before apply)",
            Self::DirectUnbornRepo => "Live folder (unborn repo, edits apply immediately)",
            Self::DirectWorkspace => "Live folder (edits apply immediately)",
        }
    }

    pub fn risk_level(self) -> &'static str {
        match self {
            Self::GitWorktree => "medium",
            Self::DirectUnbornRepo | Self::DirectWorkspace => "high",
        }
    }
}

/// Default expiry TTL (ms) for interactive execute-approval overlays (90 seconds).
pub const A2UI_APPROVAL_TTL_MS: i64 = 90_000;

/// Exact lowercase hex character length for 128-bit single-use nonces.
pub const A2UI_NONCE_HEX_LEN: usize = 32;

/// Maximum identifier length for `surface_id` and `action_id`.
pub const A2UI_MAX_ID_LEN: usize = 64;

pub const MAX_SURFACE_TITLE_CHARS: usize = 96;
pub const MAX_SURFACE_SUBTITLE_CHARS: usize = 160;
pub const MAX_TEXT_CHARS: usize = 320;
pub const MAX_BADGE_CHARS: usize = 32;
pub const MAX_KV_KEY_CHARS: usize = 48;
pub const MAX_KV_VALUE_CHARS: usize = 240;
pub const MAX_CODE_BLOCK_CHARS: usize = 4096;
pub const MAX_CODE_BLOCK_LINES: usize = 64;
pub const MAX_BUTTON_LABEL_CHARS: usize = 48;
pub const MAX_PROGRESS_LABEL_CHARS: usize = 120;
pub const MAX_PROGRESS_VALUE_TEXT_CHARS: usize = 40;
pub const MAX_METRIC_LABEL_CHARS: usize = 60;
pub const MAX_METRIC_VALUE_CHARS: usize = 40;
pub const MAX_METRIC_SUBLABEL_CHARS: usize = 60;
pub const MAX_LIST_ROW_LABEL_CHARS: usize = 160;
pub const MAX_LIST_ROW_SUBLABEL_CHARS: usize = 160;
pub const MAX_LIST_ROW_VALUE_CHARS: usize = 80;
pub const MAX_COPY_TEXT_BYTES: usize = 4096;

/// Allowed categories for trusted A2UI surfaces (v1.0 legacy `"info"` retained alongside v1.1).
pub const VALID_CATEGORIES: &[&str] = &[
    "approval",
    "job_diff",
    "crash_triage",
    "info",
    "info_card",
    "usage_metrics",
    "quick_control",
    "timer",
    "memory",
];

/// Allowed risk levels for A2UI surfaces.
pub const VALID_RISKS: &[&str] = &["low", "medium", "high"];

/// Allowed tone tokens for `Text` components.
pub const VALID_TEXT_TONES: &[&str] = &["default", "muted", "accent", "error", "success"];

/// Allowed tone tokens for `Badge` components.
pub const VALID_BADGE_TONES: &[&str] = &[
    "default", "muted", "accent", "error", "success", "low", "medium", "high",
];

/// Allowed font weight tokens for `Text` components.
pub const VALID_TEXT_WEIGHTS: &[&str] = &["normal", "bold"];

/// Allowed button style tokens.
pub const VALID_BUTTON_STYLES: &[&str] = &["primary", "secondary", "danger", "ghost"];

/// Allowed keyboard hotkey bindings for overlay/drawer buttons.
pub const VALID_HOTKEYS: &[&str] = &["enter", "escape", "1", "2", "3"];

/// Typed A2UI v1.1 surface categories (snake_case JSON matching `orca.presence/Model.js`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum A2UiCategory {
    Approval,
    JobDiff,
    CrashTriage,
    InfoCard,
    UsageMetrics,
    QuickControl,
    Timer,
    Memory,
}

impl A2UiCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Approval => "approval",
            Self::JobDiff => "job_diff",
            Self::CrashTriage => "crash_triage",
            Self::InfoCard => "info_card",
            Self::UsageMetrics => "usage_metrics",
            Self::QuickControl => "quick_control",
            Self::Timer => "timer",
            Self::Memory => "memory",
        }
    }

    pub fn parse_str(value: &str) -> Option<Self> {
        match value {
            "approval" => Some(Self::Approval),
            "job_diff" => Some(Self::JobDiff),
            "crash_triage" => Some(Self::CrashTriage),
            "info_card" | "info" => Some(Self::InfoCard),
            "usage_metrics" => Some(Self::UsageMetrics),
            "quick_control" => Some(Self::QuickControl),
            "timer" => Some(Self::Timer),
            "memory" => Some(Self::Memory),
            _ => None,
        }
    }

    /// Returns `true` for singleton categories whose newer card replaces any prior card of the
    /// same category in the Drawer so the Drawer never fills with duplicates.
    pub fn replaces_same_category(self) -> bool {
        matches!(self, Self::UsageMetrics | Self::Timer | Self::Memory)
    }
}

impl fmt::Display for A2UiCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<A2UiCategory> for String {
    fn from(cat: A2UiCategory) -> Self {
        cat.as_str().to_string()
    }
}

/// Semantic tone tokens for A2UI v1.1 components (`progress_bar`, `metric_tile`, `list_row`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum A2UiTone {
    Default,
    Muted,
    Accent,
    Success,
    Medium,
    Error,
}

impl A2UiTone {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Muted => "muted",
            Self::Accent => "accent",
            Self::Success => "success",
            Self::Medium => "medium",
            Self::Error => "error",
        }
    }
}

/// Visual button style tokens for A2UI v1.1 (`copy_button` and builder helpers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum A2UiButtonStyle {
    Primary,
    Secondary,
    Danger,
    Ghost,
}

impl A2UiButtonStyle {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Primary => "primary",
            Self::Secondary => "secondary",
            Self::Danger => "danger",
            Self::Ghost => "ghost",
        }
    }
}

/// Where an A2UI surface should be rendered by `orca.presence`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum A2UiPlacement {
    /// Polkit-style centered overlay (`WlrLayer.Overlay`, exclusive keyboard focus while visible).
    Overlay,
    /// Non-intrusive card rendered inside the Orca Drawer (`Panel.qml`) or Glance Card (`GlanceCard.qml`).
    Drawer,
}

/// Strict 13-primitive A2UI v1.1 component catalog ("Data, Not Code").
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum A2UiComponent {
    Card {
        #[serde(default)]
        title: Option<String>,
        #[serde(default)]
        children: Vec<A2UiComponent>,
    },
    Column {
        #[serde(default)]
        spacing: Option<u8>,
        #[serde(default)]
        children: Vec<A2UiComponent>,
    },
    Row {
        #[serde(default)]
        spacing: Option<u8>,
        #[serde(default)]
        children: Vec<A2UiComponent>,
    },
    Text {
        text: String,
        #[serde(default)]
        tone: Option<String>,
        #[serde(default)]
        weight: Option<String>,
    },
    Badge {
        label: String,
        #[serde(default)]
        tone: Option<String>,
    },
    KeyValue {
        key: String,
        value: String,
    },
    CodeBlock {
        text: String,
        #[serde(default)]
        max_lines: Option<u16>,
    },
    Divider,
    Button {
        action_id: String,
        label: String,
        #[serde(default)]
        style: Option<String>,
        #[serde(default)]
        hotkey: Option<String>,
    },
    ProgressBar {
        label: String,
        value: u8,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value_text: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tone: Option<A2UiTone>,
    },
    MetricTile {
        label: String,
        value: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sublabel: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tone: Option<A2UiTone>,
    },
    ListRow {
        label: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sublabel: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        badge: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tone: Option<A2UiTone>,
    },
    CopyButton {
        label: String,
        copy_text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        style: Option<A2UiButtonStyle>,
    },
}

/// Complete declarative A2UI v1.1 surface serialized into `ui_state.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct A2UiSurface {
    pub version: u32,
    pub surface_id: String,
    pub placement: A2UiPlacement,
    pub category: String,
    pub nonce: String,
    pub title: String,
    pub subtitle: Option<String>,
    pub risk: Option<String>,
    pub components: Vec<A2UiComponent>,
    pub created_at_ms: i64,
    pub expires_at_ms: Option<i64>,
}

impl A2UiSurface {
    /// Parses `self.category` into a typed [`A2UiCategory`], if recognized.
    pub fn category_kind(&self) -> Option<A2UiCategory> {
        A2UiCategory::parse_str(&self.category)
    }
}

/// Validation and lifecycle errors returned by the A2UI engine and `SurfaceRegistry`.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum A2UiError {
    #[error("unsupported A2UI surface version {0} (expected {A2UI_VERSION})")]
    InvalidVersion(u32),
    #[error("invalid {field}: '{value}' (must match ^[a-z0-9][a-z0-9_-]{{0,63}}$)")]
    InvalidId { field: &'static str, value: String },
    #[error("invalid A2UI surface category '{0}'")]
    InvalidCategory(String),
    #[error("invalid or mismatched A2UI single-use nonce")]
    InvalidNonce,
    #[error("invalid A2UI risk level '{0}'")]
    InvalidRisk(String),
    #[error("invalid A2UI field '{field}': {reason}")]
    InvalidField { field: &'static str, reason: String },
    #[error("A2UI component tree exceeded max depth ({max})")]
    DepthExceeded { max: usize },
    #[error("A2UI component count exceeded max limit ({max})")]
    ComponentLimitExceeded { max: usize },
    #[error("duplicate button action_id '{0}' in A2UI surface")]
    DuplicateActionId(String),
    #[error("duplicate button hotkey '{0}' in A2UI surface")]
    DuplicateHotkey(String),
    #[error("A2UI surface '{0}' not found or already consumed")]
    SurfaceNotFound(String),
    #[error("action '{action_id}' is not registered on surface '{surface_id}'")]
    ActionNotAllowed {
        surface_id: String,
        action_id: String,
    },
    #[error("A2UI surface '{0}' has expired")]
    SurfaceExpired(String),
    #[error("an approval overlay ('{0}') is already active on screen — approve, deny, or wait for it to expire first")]
    OverlayAlreadyActive(String),
    #[error("A2UI drawer already holds {max} pending diff review cards; apply, discard, or dismiss one first")]
    DrawerFull { max: usize },
    #[error("internal A2UI registry lock poisoned")]
    LockPoisoned,
}

/// Trusted daemon-side payload bound to a registered A2UI surface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SurfacePayload {
    /// Voice-requested `execute` job held pending explicit user approval.
    ExecuteApproval {
        request: SubmitJobRequest,
        workspace: Arc<ReviewedWorkspace>,
    },
    /// Voice-requested follow-up on a `JobMode::Execute` job held pending explicit user approval.
    ExecuteFollowupApproval {
        job_id: String,
        message: String,
        workspace: Arc<ReviewedWorkspace>,
    },
    /// High-risk browser automation action held pending explicit user approval.
    BrowserActionApproval {
        pending_id: String,
        tab_id: i64,
        origin: String,
        action_summary: String,
        risk_reason: String,
    },
    /// Completed git-worktree `execute` job awaiting Apply / Open / Discard / Dismiss.
    JobDiff { job_id: String, review_id: String },
    /// Proactive OS crash triage card awaiting Diagnose (AGY Plan) / Dismiss.
    CrashTriage {
        pid: u32,
        comm: String,
        exe: String,
        signal: String,
    },
    /// Legacy informational card (Dismiss only).
    Info,
    /// Rich everyday informational response card (supports `"dismiss"`).
    InfoCard,
    /// Interactive usage metrics card (supports `"window_1"`, `"window_7"`, `"window_30"`, `"window_all"`, `"dismiss"`).
    UsageMetrics,
    /// Interactive display/monitor quick-control card (supports `"swap_sides"`, `"mirror_toggle"`, `"dismiss"`).
    MonitorQuickControl,
    /// Interactive audio output switcher card (`"switch_0"`..`"switch_5"` -> `(node_id, sink_name, label)`, plus `"dismiss"`).
    AudioQuickControl {
        sinks: Vec<(String, String, String)>,
    },
    /// Interactive personal memory list card (`"forget_0"`..`"forget_7"` -> memory ID, plus `"dismiss"`).
    MemoryList { memory_ids: Vec<String> },
    /// Interactive active countdown timers card (`"cancel_0"`..`"cancel_7"` -> timer ID, plus `"dismiss"`).
    TimerList { timer_ids: Vec<String> },
    /// System/git inspection card with an explicit workdir open action (`"open_workdir"`, `"dismiss"`).
    OpenWorkdirCard { workdir: String },
    /// Interactive local file search results card (`"open_0"`..`"open_4"`, `"preview_0"`..`"preview_4"`
    /// ONLY when `previewable[i] == true`, `"reveal_0"`..`"reveal_4"`, plus `"dismiss"`).
    FileResults {
        paths: Vec<String>,
        previewable: Vec<bool>,
    },
    /// Bounded read-only text file preview card (`"open_editor"`, `"reveal"`, `"dismiss"`).
    FilePreview { path: String },
    /// Live local file index status & reindex card (`"reindex"`, `"dismiss"`).
    FileIndexStatus,
}

impl SurfacePayload {
    /// Parses an indexed button `action_id` such as `"switch_0"`..`"switch_5"`,
    /// `"forget_0"`..`"forget_7"`, `"cancel_0"`..`"cancel_7"`, or `"open_0"`..`"open_4"`.
    pub fn parse_indexed_action(
        action_id: &str,
        prefix: &str,
        max_exclusive: usize,
    ) -> Option<usize> {
        let rest = action_id.strip_prefix(prefix)?;
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let idx = rest.parse::<usize>().ok()?;
        (idx < max_exclusive).then_some(idx)
    }

    /// Resolves a [`SurfacePayload::FileResults`] indexed action (`open_N`, `preview_N`, `reveal_N`)
    /// into `(verb, canonical_path)` after verifying `N < paths.len().min(5)` and
    /// `previewable[N] == true` for `preview_N`.
    pub fn resolve_file_results_action(&self, action_id: &str) -> Option<(&'static str, &str)> {
        let Self::FileResults { paths, previewable } = self else {
            return None;
        };
        let count = paths.len().min(5);
        if let Some(idx) = Self::parse_indexed_action(action_id, "open_", count) {
            return Some(("open", paths[idx].as_str()));
        }
        if let Some(idx) = Self::parse_indexed_action(action_id, "reveal_", count) {
            return Some(("reveal", paths[idx].as_str()));
        }
        if let Some(idx) = Self::parse_indexed_action(action_id, "preview_", count) {
            if previewable.get(idx).copied().unwrap_or(false) {
                return Some(("preview", paths[idx].as_str()));
            }
            return None;
        }
        None
    }

    /// Enforces payload-specific action authorization invariants in addition to the surface's
    /// declared `Button` action IDs (e.g. rejecting out-of-bounds or non-previewable `preview_N`
    /// on `FileResults`, restricting `FilePreview` to `open_editor`, `reveal`, `dismiss`, and
    /// restricting `FileIndexStatus` to `reindex`, `dismiss`).
    pub fn is_action_allowed(&self, action_id: &str) -> bool {
        match self {
            Self::FileResults { .. } => {
                action_id == "dismiss" || self.resolve_file_results_action(action_id).is_some()
            }
            Self::FilePreview { .. } => {
                matches!(action_id, "open_editor" | "reveal" | "dismiss")
            }
            Self::FileIndexStatus => matches!(action_id, "reindex" | "dismiss"),
            _ => true,
        }
    }

    pub fn default_dedup_key(&self) -> Option<String> {
        match self {
            Self::UsageMetrics => Some("category:usage_metrics".to_string()),
            Self::TimerList { .. } => Some("category:timer".to_string()),
            Self::MemoryList { .. } => Some("category:memory".to_string()),
            Self::MonitorQuickControl => Some("quick_control:monitors".to_string()),
            Self::AudioQuickControl { .. } => Some("quick_control:audio".to_string()),
            Self::FileResults { .. } => Some("category:file_results".to_string()),
            Self::FilePreview { .. } => Some("category:file_preview".to_string()),
            Self::FileIndexStatus => Some("category:file_index_status".to_string()),
            _ => None,
        }
    }

    /// Default Glance Card TTL (ms) when a response surface has `expires_at_ms = None` so the
    /// card persists in `drawer_surfaces` while the transient Glance Card auto-dismisses.
    pub fn default_glance_ttl_ms(&self) -> i64 {
        match self {
            Self::FileResults { .. } => A2UI_FILE_RESULTS_TTL_MS,
            _ => A2UI_GLANCE_TTL_MS,
        }
    }
}

/// Result returned when `SurfaceRegistry::consume_action` / `resolve_action` atomically verifies
/// and consumes a nonce.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsumedSurfaceAction {
    pub surface_id: String,
    pub action_id: String,
    pub category: String,
    pub placement: A2UiPlacement,
    pub payload: SurfacePayload,
    pub surface: A2UiSurface,
}

#[derive(Clone)]
struct RegisteredSurface {
    surface: A2UiSurface,
    payload: SurfacePayload,
    allowed_actions: HashSet<String>,
    dedup_key: Option<String>,
}

#[derive(Default)]
struct SurfaceRegistryInner {
    // Only the approval and its asynchronous submission hold strong references.
    // After submission, a background job has its own explicit Stop control.
    starting_jobs: Vec<std::sync::Weak<ReviewedWorkspace>>,
    active_overlay: Option<RegisteredSurface>,
    drawer_surfaces: VecDeque<RegisteredSurface>,
    active_glance: Option<RegisteredSurface>,
}

/// Thread-safe registry storing active A2UI surfaces, single-use nonces, Glance Cards, and TTL expiry.
#[derive(Default)]
pub struct SurfaceRegistry {
    inner: Mutex<SurfaceRegistryInner>,
}

impl SurfaceRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates and registers a trusted A2UI surface with its daemon-side payload.
    ///
    /// - For `Overlay` surfaces, refuses silently overwriting an existing non-expired overlay.
    /// - For `Drawer` surfaces, deduplicates by `dedup_key` (if provided) and by singleton category
    ///   (`usage_metrics`, `timer`, `memory`), inserts newest-first, protects `job_diff` cards
    ///   from eviction by non-diff cards, and caps total drawer surfaces at
    ///   [`A2UI_MAX_DRAWER_SURFACES`] (6).
    pub fn register(
        &self,
        surface: A2UiSurface,
        payload: SurfacePayload,
        dedup_key: Option<String>,
    ) -> Result<A2UiSurface, A2UiError> {
        self.register_at(surface, payload, dedup_key, Utc::now().timestamp_millis())
    }

    /// Deterministic-clock variant of [`Self::register`] for unit tests.
    pub fn register_at(
        &self,
        surface: A2UiSurface,
        payload: SurfacePayload,
        dedup_key: Option<String>,
        now_ms: i64,
    ) -> Result<A2UiSurface, A2UiError> {
        let allowed_actions = validate_surface(&surface)?;
        let mut inner = self.inner.lock().map_err(|_| A2UiError::LockPoisoned)?;
        prune_expired_locked(&mut inner, now_ms);

        let entry = RegisteredSurface {
            surface: surface.clone(),
            payload,
            allowed_actions,
            dedup_key,
        };

        insert_surface_locked(&mut inner, entry)?;
        Ok(surface)
    }

    /// Registers a rich everyday Drawer response card and optionally surfaces it as a non-blocking
    /// Glance Card (`active_glance`) that expires automatically after [`A2UI_GLANCE_TTL_MS`] (12s)
    /// while persisting in `drawer_surfaces` until dismissed or evicted.
    pub fn register_response_surface(
        &self,
        surface: A2UiSurface,
        payload: SurfacePayload,
        show_glance: bool,
    ) -> Result<A2UiSurface, A2UiError> {
        self.register_response_surface_at(
            surface,
            payload,
            None,
            show_glance,
            Utc::now().timestamp_millis(),
        )
    }

    /// Variant of [`Self::register_response_surface`] with an explicit deduplication key.
    pub fn register_response_surface_with_key(
        &self,
        surface: A2UiSurface,
        payload: SurfacePayload,
        dedup_key: Option<String>,
        show_glance: bool,
    ) -> Result<A2UiSurface, A2UiError> {
        self.register_response_surface_with_ttl_at(
            surface,
            payload,
            dedup_key,
            show_glance,
            None,
            Utc::now().timestamp_millis(),
        )
    }

    /// Variant of [`Self::register_response_surface_with_key`] with an explicit Glance Card TTL
    /// (in ms) while keeping the Drawer surface persistent (`expires_at_ms: None`).
    pub fn register_response_surface_with_ttl(
        &self,
        surface: A2UiSurface,
        payload: SurfacePayload,
        dedup_key: Option<String>,
        show_glance: bool,
        glance_ttl_ms: i64,
    ) -> Result<A2UiSurface, A2UiError> {
        self.register_response_surface_with_ttl_at(
            surface,
            payload,
            dedup_key,
            show_glance,
            Some(glance_ttl_ms),
            Utc::now().timestamp_millis(),
        )
    }

    /// Deterministic-clock variant of [`Self::register_response_surface`] for unit tests.
    pub fn register_response_surface_at(
        &self,
        surface: A2UiSurface,
        payload: SurfacePayload,
        dedup_key: Option<String>,
        show_glance: bool,
        now_ms: i64,
    ) -> Result<A2UiSurface, A2UiError> {
        self.register_response_surface_with_ttl_at(
            surface,
            payload,
            dedup_key,
            show_glance,
            None,
            now_ms,
        )
    }

    /// Deterministic-clock variant of [`Self::register_response_surface_with_ttl`] for unit tests.
    pub fn register_response_surface_with_ttl_at(
        &self,
        surface: A2UiSurface,
        payload: SurfacePayload,
        dedup_key: Option<String>,
        show_glance: bool,
        glance_ttl_ms: Option<i64>,
        now_ms: i64,
    ) -> Result<A2UiSurface, A2UiError> {
        if surface.placement != A2UiPlacement::Drawer {
            return Err(A2UiError::InvalidField {
                field: "placement",
                reason: "response surfaces must use drawer placement".to_string(),
            });
        }
        let allowed_actions = validate_surface(&surface)?;
        let effective_dedup = dedup_key.or_else(|| payload.default_dedup_key());

        let mut inner = self.inner.lock().map_err(|_| A2UiError::LockPoisoned)?;
        prune_expired_locked(&mut inner, now_ms);

        let entry = RegisteredSurface {
            surface: surface.clone(),
            payload: payload.clone(),
            allowed_actions: allowed_actions.clone(),
            dedup_key: effective_dedup.clone(),
        };
        insert_surface_locked(&mut inner, entry)?;

        if show_glance {
            let mut glance_surface = surface.clone();
            if glance_surface.expires_at_ms.is_none() {
                let effective_ttl = glance_ttl_ms
                    .filter(|&ttl| ttl > 0)
                    .unwrap_or_else(|| payload.default_glance_ttl_ms());
                glance_surface.expires_at_ms = Some(now_ms.saturating_add(effective_ttl));
            }
            inner.active_glance = Some(RegisteredSurface {
                surface: glance_surface,
                payload,
                allowed_actions,
                dedup_key: effective_dedup,
            });
        }

        Ok(surface)
    }

    /// Atomically verifies `surface_id`, `action_id`, expiry TTL, and constant-time single-use
    /// `nonce`, consuming the surface (and clearing any matching Glance Card) so replay is impossible.
    pub fn consume_action(
        &self,
        surface_id: &str,
        action_id: &str,
        nonce: &str,
    ) -> Result<ConsumedSurfaceAction, A2UiError> {
        self.consume_action_at(surface_id, action_id, nonce, Utc::now().timestamp_millis())
    }

    /// Alias for [`Self::consume_action`]: atomically verifies and consumes a single-use nonce.
    pub fn resolve_action(
        &self,
        surface_id: &str,
        action_id: &str,
        nonce: &str,
    ) -> Result<ConsumedSurfaceAction, A2UiError> {
        self.consume_action(surface_id, action_id, nonce)
    }

    /// Deterministic-clock alias for [`Self::consume_action_at`].
    pub fn resolve_action_at(
        &self,
        surface_id: &str,
        action_id: &str,
        nonce: &str,
        now_ms: i64,
    ) -> Result<ConsumedSurfaceAction, A2UiError> {
        self.consume_action_at(surface_id, action_id, nonce, now_ms)
    }

    /// Deterministic-clock variant of [`Self::consume_action`] for unit tests.
    pub fn consume_action_at(
        &self,
        surface_id: &str,
        action_id: &str,
        nonce: &str,
        now_ms: i64,
    ) -> Result<ConsumedSurfaceAction, A2UiError> {
        let surface_id = surface_id.trim();
        let action_id = action_id.trim();
        let nonce = nonce.trim();

        if !is_valid_id(surface_id) {
            return Err(A2UiError::InvalidId {
                field: "surface_id",
                value: surface_id.to_string(),
            });
        }
        if !is_valid_id(action_id) {
            return Err(A2UiError::InvalidId {
                field: "action_id",
                value: action_id.to_string(),
            });
        }
        if !is_valid_nonce(nonce) {
            return Err(A2UiError::InvalidNonce);
        }

        let mut inner = self.inner.lock().map_err(|_| A2UiError::LockPoisoned)?;

        // Check active overlay first.
        if inner
            .active_overlay
            .as_ref()
            .is_some_and(|e| e.surface.surface_id == surface_id)
        {
            let expired = inner
                .active_overlay
                .as_ref()
                .is_some_and(|e| is_expired(&e.surface, now_ms));
            if expired {
                inner.active_overlay = None;
                return Err(A2UiError::SurfaceExpired(surface_id.to_string()));
            }
            let entry = inner.active_overlay.as_ref().expect("checked above");
            if !constant_time_eq(entry.surface.nonce.as_bytes(), nonce.as_bytes()) {
                return Err(A2UiError::InvalidNonce);
            }
            if !entry.allowed_actions.contains(action_id)
                || !entry.payload.is_action_allowed(action_id)
            {
                return Err(A2UiError::ActionNotAllowed {
                    surface_id: surface_id.to_string(),
                    action_id: action_id.to_string(),
                });
            }
            let consumed = inner.active_overlay.take().expect("checked above");
            if matches!(action_id, "approve_execute" | "run_plan_only") {
                if let SurfacePayload::ExecuteApproval { workspace, .. }
                | SurfacePayload::ExecuteFollowupApproval { workspace, .. } = &consumed.payload
                {
                    inner.starting_jobs.retain(|w| w.strong_count() > 0);
                    inner.starting_jobs.push(Arc::downgrade(workspace));
                }
            }
            return Ok(ConsumedSurfaceAction {
                surface_id: consumed.surface.surface_id.clone(),
                action_id: action_id.to_string(),
                category: consumed.surface.category.clone(),
                placement: consumed.surface.placement,
                payload: consumed.payload,
                surface: consumed.surface,
            });
        }

        // Check drawer surfaces.
        if let Some(pos) = inner
            .drawer_surfaces
            .iter()
            .position(|e| e.surface.surface_id == surface_id)
        {
            if is_expired(&inner.drawer_surfaces[pos].surface, now_ms) {
                inner.drawer_surfaces.remove(pos);
                if inner
                    .active_glance
                    .as_ref()
                    .is_some_and(|g| g.surface.surface_id == surface_id)
                {
                    inner.active_glance = None;
                }
                return Err(A2UiError::SurfaceExpired(surface_id.to_string()));
            }
            let entry = &inner.drawer_surfaces[pos];
            if !constant_time_eq(entry.surface.nonce.as_bytes(), nonce.as_bytes()) {
                return Err(A2UiError::InvalidNonce);
            }
            if !entry.allowed_actions.contains(action_id)
                || !entry.payload.is_action_allowed(action_id)
            {
                return Err(A2UiError::ActionNotAllowed {
                    surface_id: surface_id.to_string(),
                    action_id: action_id.to_string(),
                });
            }
            let consumed = inner.drawer_surfaces.remove(pos).expect("valid index");
            if inner
                .active_glance
                .as_ref()
                .is_some_and(|g| g.surface.surface_id == surface_id)
            {
                inner.active_glance = None;
            }
            return Ok(ConsumedSurfaceAction {
                surface_id: consumed.surface.surface_id.clone(),
                action_id: action_id.to_string(),
                category: consumed.surface.category.clone(),
                placement: consumed.surface.placement,
                payload: consumed.payload,
                surface: consumed.surface,
            });
        }

        // Fallback: check active_glance in case it is no longer in drawer_surfaces.
        if inner
            .active_glance
            .as_ref()
            .is_some_and(|g| g.surface.surface_id == surface_id)
        {
            let expired = inner
                .active_glance
                .as_ref()
                .is_some_and(|g| is_expired(&g.surface, now_ms));
            if expired {
                inner.active_glance = None;
                return Err(A2UiError::SurfaceExpired(surface_id.to_string()));
            }
            let entry = inner.active_glance.as_ref().expect("checked above");
            if !constant_time_eq(entry.surface.nonce.as_bytes(), nonce.as_bytes()) {
                return Err(A2UiError::InvalidNonce);
            }
            if !entry.allowed_actions.contains(action_id)
                || !entry.payload.is_action_allowed(action_id)
            {
                return Err(A2UiError::ActionNotAllowed {
                    surface_id: surface_id.to_string(),
                    action_id: action_id.to_string(),
                });
            }
            let consumed = inner.active_glance.take().expect("checked above");
            return Ok(ConsumedSurfaceAction {
                surface_id: consumed.surface.surface_id.clone(),
                action_id: action_id.to_string(),
                category: consumed.surface.category.clone(),
                placement: consumed.surface.placement,
                payload: consumed.payload,
                surface: consumed.surface,
            });
        }

        Err(A2UiError::SurfaceNotFound(surface_id.to_string()))
    }

    /// Prunes expired overlays, drawer surfaces, and Glance Cards. Returns `true` if any changed.
    pub fn prune_expired(&self, now_ms: i64) -> bool {
        let Ok(mut inner) = self.inner.lock() else {
            return false;
        };
        prune_expired_locked(&mut inner, now_ms)
    }

    /// Retire just the voice prompt. Keep the same nonce, expiry, reviewed
    /// text and actions so a racing click can still resolve the one review.
    pub fn end_post_voice_review(&self, id: &str, nonce: &str) -> bool {
        let Ok(mut inner) = self.inner.lock() else {
            return false;
        };
        let Some(entry) = inner.active_overlay.as_mut() else {
            return false;
        };
        if entry.surface.surface_id != id
            || !constant_time_eq(entry.surface.nonce.as_bytes(), nonce.as_bytes())
            || entry.surface.subtitle.as_deref() != Some(POST_VOICE_PROMPT)
        {
            return false;
        }
        entry.surface.subtitle = Some("Voice review ended. Enter publishes, Esc cancels.".into());
        true
    }

    /// Close the gap between consuming a single-use approval and launching
    /// the worker. Take the same lock used to consume the overlay nonce.
    pub fn cancel_starting_jobs(&self) -> bool {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut interrupted = false;
        for workspace in inner.starting_jobs.drain(..).filter_map(|w| w.upgrade()) {
            workspace.launch.cancel();
            interrupted = true;
        }
        interrupted
    }

    /// Removes the active overlay unconditionally (e.g. on shutdown). Returns `true` if one existed.
    pub fn clear_overlay(&self) -> bool {
        let Ok(mut inner) = self.inner.lock() else {
            return false;
        };
        inner.active_overlay.take().is_some()
    }

    /// Removes the active Glance Card unconditionally without disturbing `drawer_surfaces`.
    pub fn clear_glance(&self) -> bool {
        let Ok(mut inner) = self.inner.lock() else {
            return false;
        };
        inner.active_glance.take().is_some()
    }

    /// Removes any drawer surface (and matching Glance Card) matching `dedup_key`.
    pub fn remove_by_dedup_key(&self, dedup_key: &str) -> bool {
        let Ok(mut inner) = self.inner.lock() else {
            return false;
        };
        let before = inner.drawer_surfaces.len();
        inner
            .drawer_surfaces
            .retain(|e| e.dedup_key.as_deref() != Some(dedup_key));
        let mut changed = inner.drawer_surfaces.len() != before;
        if inner
            .active_glance
            .as_ref()
            .is_some_and(|g| g.dedup_key.as_deref() == Some(dedup_key))
        {
            inner.active_glance = None;
            changed = true;
        }
        changed
    }

    /// Retains only drawer surfaces for which `keep(&surface, &payload)` returns `true`.
    /// Returns `true` if any surface was removed.
    pub fn retain_drawer<F>(&self, mut keep: F) -> bool
    where
        F: FnMut(&A2UiSurface, &SurfacePayload) -> bool,
    {
        let Ok(mut inner) = self.inner.lock() else {
            return false;
        };
        let before = inner.drawer_surfaces.len();
        let mut removed_ids = HashSet::new();
        inner.drawer_surfaces.retain(|e| {
            let retain = keep(&e.surface, &e.payload);
            if !retain {
                removed_ids.insert(e.surface.surface_id.clone());
            }
            retain
        });
        if inner
            .active_glance
            .as_ref()
            .is_some_and(|g| removed_ids.contains(&g.surface.surface_id))
        {
            inner.active_glance = None;
        }
        inner.drawer_surfaces.len() != before
    }

    /// Returns the number of active (non-expired) drawer surfaces in `category`.
    pub fn pending_drawer_count_by_category(&self, category: &str) -> usize {
        self.pending_drawer_count_by_category_at(category, Utc::now().timestamp_millis())
    }

    /// Deterministic-clock variant of [`Self::pending_drawer_count_by_category`].
    pub fn pending_drawer_count_by_category_at(&self, category: &str, now_ms: i64) -> usize {
        let Ok(mut inner) = self.inner.lock() else {
            return 0;
        };
        prune_expired_locked(&mut inner, now_ms);
        inner
            .drawer_surfaces
            .iter()
            .filter(|e| e.surface.category == category)
            .count()
    }

    /// Returns the active (non-expired) Glance Card, if any.
    pub fn active_glance(&self) -> Option<A2UiSurface> {
        self.active_glance_at(Utc::now().timestamp_millis())
    }

    /// Deterministic-clock variant of [`Self::active_glance`].
    pub fn active_glance_at(&self, now_ms: i64) -> Option<A2UiSurface> {
        let Ok(mut inner) = self.inner.lock() else {
            return None;
        };
        prune_expired_locked(&mut inner, now_ms);
        inner.active_glance.as_ref().map(|g| g.surface.clone())
    }

    /// Returns `true` when any active (non-expired) Drawer surface or Glance Card matches `dedup_key`.
    pub fn has_active_dedup_key(&self, dedup_key: &str) -> bool {
        self.has_active_dedup_key_at(dedup_key, Utc::now().timestamp_millis())
    }

    /// Deterministic-clock variant of [`Self::has_active_dedup_key`].
    pub fn has_active_dedup_key_at(&self, dedup_key: &str, now_ms: i64) -> bool {
        let Ok(mut inner) = self.inner.lock() else {
            return false;
        };
        prune_expired_locked(&mut inner, now_ms);
        inner
            .drawer_surfaces
            .iter()
            .any(|e| e.dedup_key.as_deref() == Some(dedup_key))
            || inner
                .active_glance
                .as_ref()
                .is_some_and(|g| g.dedup_key.as_deref() == Some(dedup_key))
    }

    /// Returns `true` when the currently active (non-expired) Glance Card matches `dedup_key`.
    pub fn active_glance_has_dedup_key(&self, dedup_key: &str) -> bool {
        self.active_glance_has_dedup_key_at(dedup_key, Utc::now().timestamp_millis())
    }

    /// Deterministic-clock variant of [`Self::active_glance_has_dedup_key`].
    pub fn active_glance_has_dedup_key_at(&self, dedup_key: &str, now_ms: i64) -> bool {
        let Ok(mut inner) = self.inner.lock() else {
            return false;
        };
        prune_expired_locked(&mut inner, now_ms);
        inner
            .active_glance
            .as_ref()
            .is_some_and(|g| g.dedup_key.as_deref() == Some(dedup_key))
    }

    /// Re-registers a previously consumed Drawer surface with a freshly minted cryptographic
    /// single-use `nonce` and `surface_id` so the card stays visible and interactive while replay
    /// of the already-consumed nonce remains strictly impossible.
    pub fn preserve_drawer_surface_with_fresh_nonce(
        &self,
        mut surface: A2UiSurface,
        payload: SurfacePayload,
        dedup_key: Option<String>,
        show_glance: bool,
    ) -> Result<A2UiSurface, A2UiError> {
        let prefix = surface
            .surface_id
            .rsplit_once('_')
            .map(|(p, _)| p)
            .filter(|p| !p.is_empty())
            .unwrap_or("surface");
        let now_ms = Utc::now().timestamp_millis();
        surface.surface_id = generate_surface_id(prefix);
        surface.nonce = generate_nonce();
        surface.created_at_ms = now_ms;
        surface.expires_at_ms = None;
        self.register_response_surface_with_ttl_at(
            surface,
            payload,
            dedup_key,
            show_glance,
            None,
            now_ms,
        )
    }

    /// Returns a cloned snapshot `(active_overlay, drawer_surfaces)` after pruning expired entries.
    pub fn snapshot(&self) -> (Option<A2UiSurface>, Vec<A2UiSurface>) {
        self.snapshot_at(Utc::now().timestamp_millis())
    }

    /// Deterministic-clock variant of [`Self::snapshot`].
    pub fn snapshot_at(&self, now_ms: i64) -> (Option<A2UiSurface>, Vec<A2UiSurface>) {
        let (overlay, drawer, _) = self.snapshot_with_glance_at(now_ms);
        (overlay, drawer)
    }

    /// Returns a cloned snapshot `(active_overlay, drawer_surfaces, active_glance)` after pruning.
    pub fn snapshot_with_glance(
        &self,
    ) -> (Option<A2UiSurface>, Vec<A2UiSurface>, Option<A2UiSurface>) {
        self.snapshot_with_glance_at(Utc::now().timestamp_millis())
    }

    /// Deterministic-clock variant of [`Self::snapshot_with_glance`].
    pub fn snapshot_with_glance_at(
        &self,
        now_ms: i64,
    ) -> (Option<A2UiSurface>, Vec<A2UiSurface>, Option<A2UiSurface>) {
        let Ok(mut inner) = self.inner.lock() else {
            return (None, Vec::new(), None);
        };
        prune_expired_locked(&mut inner, now_ms);
        let overlay = inner.active_overlay.as_ref().map(|e| e.surface.clone());
        let drawer = inner
            .drawer_surfaces
            .iter()
            .map(|e| e.surface.clone())
            .collect();
        let glance = inner.active_glance.as_ref().map(|g| g.surface.clone());
        (overlay, drawer, glance)
    }
}

fn insert_surface_locked(
    inner: &mut SurfaceRegistryInner,
    entry: RegisteredSurface,
) -> Result<(), A2UiError> {
    match entry.surface.placement {
        A2UiPlacement::Overlay => {
            // Never silently overwrite an active, non-expired approval overlay so a user
            // pressing Enter cannot accidentally approve a swapped request.
            if let Some(ref existing) = inner.active_overlay {
                return Err(A2UiError::OverlayAlreadyActive(
                    existing.surface.surface_id.clone(),
                ));
            }
            inner.active_overlay = Some(entry);
        }
        A2UiPlacement::Drawer => {
            if let Some(ref key) = entry.dedup_key {
                inner
                    .drawer_surfaces
                    .retain(|existing| existing.dedup_key.as_deref() != Some(key.as_str()));
                if inner
                    .active_glance
                    .as_ref()
                    .is_some_and(|g| g.dedup_key.as_deref() == Some(key.as_str()))
                {
                    inner.active_glance = None;
                }
            }

            if A2UiCategory::parse_str(&entry.surface.category)
                .is_some_and(A2UiCategory::replaces_same_category)
            {
                let cat = entry.surface.category.as_str();
                inner
                    .drawer_surfaces
                    .retain(|existing| existing.surface.category != cat);
                if inner
                    .active_glance
                    .as_ref()
                    .is_some_and(|g| g.surface.category == cat)
                {
                    inner.active_glance = None;
                }
            }

            inner
                .drawer_surfaces
                .retain(|existing| existing.surface.surface_id != entry.surface.surface_id);

            if entry.surface.category != "job_diff" {
                // Reserve slots so crash_triage / info / usage / quick-control cards can NEVER
                // evict pending job_diff cards.
                let job_diff_count = inner
                    .drawer_surfaces
                    .iter()
                    .filter(|e| e.surface.category == "job_diff")
                    .count();
                if job_diff_count >= A2UI_MAX_DRAWER_SURFACES {
                    return Err(A2UiError::DrawerFull {
                        max: A2UI_MAX_DRAWER_SURFACES,
                    });
                }
                // Cap crash_triage cards at A2UI_MAX_NON_DIFF_DRAWER_SURFACES (3) so crash storms
                // cannot flood everyday response cards or job_diff slots.
                if entry.surface.category == "crash_triage" {
                    while inner
                        .drawer_surfaces
                        .iter()
                        .filter(|e| e.surface.category == "crash_triage")
                        .count()
                        >= A2UI_MAX_NON_DIFF_DRAWER_SURFACES
                    {
                        if let Some(pos) = inner
                            .drawer_surfaces
                            .iter()
                            .rposition(|e| e.surface.category == "crash_triage")
                        {
                            inner.drawer_surfaces.remove(pos);
                        } else {
                            break;
                        }
                    }
                }
            }

            inner.drawer_surfaces.push_front(entry);
            while inner.drawer_surfaces.len() > A2UI_MAX_DRAWER_SURFACES {
                // Always evict the oldest non-job_diff card first; only evict an old job_diff
                // if every slot in the drawer is already a job_diff card.
                if let Some(pos) = inner
                    .drawer_surfaces
                    .iter()
                    .rposition(|e| e.surface.category != "job_diff")
                {
                    inner.drawer_surfaces.remove(pos);
                } else {
                    inner.drawer_surfaces.pop_back();
                }
            }
        }
    }
    Ok(())
}

fn is_expired(surface: &A2UiSurface, now_ms: i64) -> bool {
    surface.expires_at_ms.is_some_and(|exp| now_ms >= exp)
}

fn prune_expired_locked(inner: &mut SurfaceRegistryInner, now_ms: i64) -> bool {
    let mut changed = false;
    if inner
        .active_overlay
        .as_ref()
        .is_some_and(|e| is_expired(&e.surface, now_ms))
    {
        inner.active_overlay = None;
        changed = true;
    }
    let before = inner.drawer_surfaces.len();
    inner
        .drawer_surfaces
        .retain(|e| !is_expired(&e.surface, now_ms));
    if inner.drawer_surfaces.len() != before {
        changed = true;
    }
    if inner
        .active_glance
        .as_ref()
        .is_some_and(|g| is_expired(&g.surface, now_ms))
    {
        inner.active_glance = None;
        changed = true;
    }
    changed
}

/// Validates an A2UI identifier (`surface_id` or `action_id`): `[a-z0-9][a-z0-9_-]{0,63}`.
pub fn is_valid_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    if bytes.is_empty() || bytes.len() > A2UI_MAX_ID_LEN {
        return false;
    }
    let first = bytes[0];
    if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

/// Validates a 128-bit lowercase hexadecimal single-use nonce (`^[0-9a-f]{32}$`).
pub fn is_valid_nonce(nonce: &str) -> bool {
    nonce.len() == A2UI_NONCE_HEX_LEN
        && nonce
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Generates a cryptographically random 128-bit single-use nonce encoded as 32 lowercase hex chars.
pub fn generate_nonce() -> String {
    let mut buf = [0u8; 16];
    let filled = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut buf))
        .is_ok();
    if !filled {
        // Fallback: combine two OS-random UUIDv4 values so all 128 bits carry entropy.
        let a = Uuid::new_v4().into_bytes();
        let b = Uuid::new_v4().into_bytes();
        for i in 0..16 {
            buf[i] = a[i] ^ b[(i + 5) % 16].rotate_left(3);
        }
    }
    encode_lower_hex(&buf)
}

/// Generates a strict A2UI `surface_id` with a lowercase prefix and 12 random hex chars.
pub fn generate_surface_id(prefix: &str) -> String {
    let clean_prefix: String = prefix
        .chars()
        .map(|c| c.to_ascii_lowercase())
        .filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == '_' || *c == '-')
        .take(32)
        .collect();
    let trimmed = clean_prefix.trim_matches(|c| c == '-' || c == '_');
    let base = if trimmed.is_empty() {
        "surface"
    } else {
        trimmed
    };
    let suffix = &generate_nonce()[..12];
    format!("{base}_{suffix}")
}

fn encode_lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn has_disallowed_single_line_chars(s: &str) -> bool {
    s.chars().any(|c| c.is_control() || is_bidi_control(c))
}

fn has_disallowed_multiline_chars(s: &str) -> bool {
    s.chars()
        .any(|c| (c.is_control() && c != '\n' && c != '\t') || is_bidi_control(c))
}

/// Sanitizes multi-line `CodeBlock` text (e.g. unified git diffs): normalizes `\r\n` -> `\n`,
/// strips control characters (except `\n`/`\t`) and Unicode bidi overrides, and caps both total
/// lines (`max_lines`) and Unicode character count (`max_chars`).
pub fn sanitize_code_block(input: &str, max_chars: usize, max_lines: usize) -> String {
    sanitize_code_block_with_suffix(input, max_chars, max_lines, "… (diff truncated)")
}

fn sanitize_code_block_with_suffix(
    input: &str,
    max_chars: usize,
    max_lines: usize,
    truncation_note: &str,
) -> String {
    if max_chars == 0 || max_lines == 0 || input.is_empty() {
        return String::new();
    }
    let normalized = input.replace("\r\n", "\n").replace('\r', "\n");
    let mut lines: Vec<String> = Vec::new();
    let mut truncated_lines = false;

    for (idx, line) in normalized.split('\n').enumerate() {
        if idx >= max_lines {
            truncated_lines = true;
            break;
        }
        let mut clean_line = String::with_capacity(line.len());
        for ch in line.chars() {
            if ch == '\t' {
                clean_line.push_str("  ");
            } else if ch.is_control() || is_bidi_control(ch) {
                continue;
            } else {
                clean_line.push(ch);
            }
        }
        lines.push(clean_line);
    }

    let mut joined = lines.join("\n");
    if truncated_lines {
        if !joined.is_empty() {
            joined.push('\n');
        }
        joined.push_str(truncation_note);
    }
    truncate_chars_ellipsis(joined.trim_end_matches('\n'), max_chars)
}

/// Sanitizes `CopyButton.copy_text`: normalizes `\r\n`/`\r` -> `\n`, strips NUL, disallowed
/// control characters (preserving `\n` and `\t`), and Unicode bidi override characters, then
/// caps output strictly to `<= max_bytes` UTF-8 bytes on a valid character boundary.
pub fn sanitize_copy_text(input: &str, max_bytes: usize) -> String {
    if max_bytes == 0 || input.is_empty() {
        return String::new();
    }
    let normalized = input.replace("\r\n", "\n").replace('\r', "\n");
    let mut out = String::with_capacity(normalized.len().min(max_bytes));
    for ch in normalized.chars() {
        if (ch.is_control() && ch != '\n' && ch != '\t') || is_bidi_control(ch) {
            continue;
        }
        let ch_len = ch.len_utf8();
        if out.len() + ch_len > max_bytes {
            break;
        }
        out.push(ch);
    }
    out.trim_matches('\n').to_string()
}

/// Strictly validates an [`A2UiSurface`] against schema, bounds, ID syntax, nonce format,
/// recursion depth (`<= 6`), component count (`<= 64`), and unique action IDs / hotkeys.
///
/// Returns the set of authorized `action_id`s declared on `Button` components in this surface.
pub fn validate_surface(surface: &A2UiSurface) -> Result<HashSet<String>, A2UiError> {
    if surface.version != A2UI_VERSION {
        return Err(A2UiError::InvalidVersion(surface.version));
    }
    if !is_valid_id(&surface.surface_id) {
        return Err(A2UiError::InvalidId {
            field: "surface_id",
            value: surface.surface_id.clone(),
        });
    }
    if !VALID_CATEGORIES.contains(&surface.category.as_str()) {
        return Err(A2UiError::InvalidCategory(surface.category.clone()));
    }
    if !is_valid_nonce(&surface.nonce) {
        return Err(A2UiError::InvalidNonce);
    }
    validate_single_line_field("title", &surface.title, MAX_SURFACE_TITLE_CHARS, true)?;
    if let Some(ref sub) = surface.subtitle {
        validate_single_line_field("subtitle", sub, MAX_SURFACE_SUBTITLE_CHARS, false)?;
    }
    if let Some(ref risk) = surface.risk {
        if !VALID_RISKS.contains(&risk.as_str()) {
            return Err(A2UiError::InvalidRisk(risk.clone()));
        }
    }
    if surface.components.is_empty() {
        return Err(A2UiError::InvalidField {
            field: "components",
            reason: "surface must contain at least one component".to_string(),
        });
    }

    let mut total_count = 0usize;
    let mut actions = HashSet::new();
    let mut hotkeys = HashSet::new();

    for comp in &surface.components {
        validate_component(comp, 1, &mut total_count, &mut actions, &mut hotkeys)?;
    }

    Ok(actions)
}

fn validate_single_line_field(
    field: &'static str,
    val: &str,
    max_chars: usize,
    require_non_empty: bool,
) -> Result<(), A2UiError> {
    if require_non_empty && val.trim().is_empty() {
        return Err(A2UiError::InvalidField {
            field,
            reason: "cannot be empty".to_string(),
        });
    }
    if val.chars().count() > max_chars {
        return Err(A2UiError::InvalidField {
            field,
            reason: format!("exceeded max length ({max_chars} chars)"),
        });
    }
    if has_disallowed_single_line_chars(val) {
        return Err(A2UiError::InvalidField {
            field,
            reason: "contains disallowed control or bidi characters".to_string(),
        });
    }
    Ok(())
}

fn validate_component(
    comp: &A2UiComponent,
    depth: usize,
    total_count: &mut usize,
    actions: &mut HashSet<String>,
    hotkeys: &mut HashSet<String>,
) -> Result<(), A2UiError> {
    if depth > A2UI_MAX_DEPTH {
        return Err(A2UiError::DepthExceeded {
            max: A2UI_MAX_DEPTH,
        });
    }
    *total_count += 1;
    if *total_count > A2UI_MAX_COMPONENTS {
        return Err(A2UiError::ComponentLimitExceeded {
            max: A2UI_MAX_COMPONENTS,
        });
    }

    match comp {
        A2UiComponent::Card { title, children } => {
            if let Some(ref t) = title {
                validate_single_line_field("card.title", t, MAX_SURFACE_TITLE_CHARS, false)?;
            }
            for child in children {
                validate_component(child, depth + 1, total_count, actions, hotkeys)?;
            }
        }
        A2UiComponent::Column { spacing, children } | A2UiComponent::Row { spacing, children } => {
            if let Some(sp) = spacing {
                if *sp > 32 {
                    return Err(A2UiError::InvalidField {
                        field: "spacing",
                        reason: format!("spacing {sp} exceeds max 32"),
                    });
                }
            }
            for child in children {
                validate_component(child, depth + 1, total_count, actions, hotkeys)?;
            }
        }
        A2UiComponent::Text { text, tone, weight } => {
            // Plain text can contain literal line feeds (e.g. reviewed posts).
            // Count the line feeds and continue rejecting bidi and other controls.
            if text.chars().count() > MAX_TEXT_CHARS
                || text.split('\n').any(has_disallowed_single_line_chars)
            {
                return Err(A2UiError::InvalidField {
                    field: "text.text",
                    reason: "text too long or contains disallowed controls".to_string(),
                });
            }
            if let Some(ref t) = tone {
                if !VALID_TEXT_TONES.contains(&t.as_str()) {
                    return Err(A2UiError::InvalidField {
                        field: "text.tone",
                        reason: format!("unknown tone '{t}'"),
                    });
                }
            }
            if let Some(ref w) = weight {
                if !VALID_TEXT_WEIGHTS.contains(&w.as_str()) {
                    return Err(A2UiError::InvalidField {
                        field: "text.weight",
                        reason: format!("unknown weight '{w}'"),
                    });
                }
            }
        }
        A2UiComponent::Badge { label, tone } => {
            validate_single_line_field("badge.label", label, MAX_BADGE_CHARS, true)?;
            if let Some(ref t) = tone {
                if !VALID_BADGE_TONES.contains(&t.as_str()) {
                    return Err(A2UiError::InvalidField {
                        field: "badge.tone",
                        reason: format!("unknown tone '{t}'"),
                    });
                }
            }
        }
        A2UiComponent::KeyValue { key, value } => {
            validate_single_line_field("key_value.key", key, MAX_KV_KEY_CHARS, true)?;
            validate_single_line_field("key_value.value", value, MAX_KV_VALUE_CHARS, false)?;
        }
        A2UiComponent::CodeBlock { text, max_lines } => {
            if text.chars().count() > MAX_CODE_BLOCK_CHARS {
                return Err(A2UiError::InvalidField {
                    field: "code_block.text",
                    reason: format!("exceeded max length ({MAX_CODE_BLOCK_CHARS} chars)"),
                });
            }
            if has_disallowed_multiline_chars(text) {
                return Err(A2UiError::InvalidField {
                    field: "code_block.text",
                    reason: "contains disallowed control or bidi characters".to_string(),
                });
            }
            if let Some(lines) = max_lines {
                if *lines == 0 || usize::from(*lines) > MAX_CODE_BLOCK_LINES {
                    return Err(A2UiError::InvalidField {
                        field: "code_block.max_lines",
                        reason: format!("max_lines must be 1..={MAX_CODE_BLOCK_LINES}"),
                    });
                }
            }
        }
        A2UiComponent::Divider => {}
        A2UiComponent::Button {
            action_id,
            label,
            style,
            hotkey,
        } => {
            if !is_valid_id(action_id) {
                return Err(A2UiError::InvalidId {
                    field: "action_id",
                    value: action_id.clone(),
                });
            }
            if !actions.insert(action_id.clone()) {
                return Err(A2UiError::DuplicateActionId(action_id.clone()));
            }
            validate_single_line_field("button.label", label, MAX_BUTTON_LABEL_CHARS, true)?;
            if let Some(ref st) = style {
                if !VALID_BUTTON_STYLES.contains(&st.as_str()) {
                    return Err(A2UiError::InvalidField {
                        field: "button.style",
                        reason: format!("unknown style '{st}'"),
                    });
                }
            }
            if let Some(ref hk) = hotkey {
                if !VALID_HOTKEYS.contains(&hk.as_str()) {
                    return Err(A2UiError::InvalidField {
                        field: "button.hotkey",
                        reason: format!("unknown hotkey '{hk}'"),
                    });
                }
                if !hotkeys.insert(hk.clone()) {
                    return Err(A2UiError::DuplicateHotkey(hk.clone()));
                }
            }
        }
        A2UiComponent::ProgressBar {
            label,
            value,
            value_text,
            tone: _,
        } => {
            validate_single_line_field(
                "progress_bar.label",
                label,
                MAX_PROGRESS_LABEL_CHARS,
                true,
            )?;
            if *value > 100 {
                return Err(A2UiError::InvalidField {
                    field: "progress_bar.value",
                    reason: format!("value {value} exceeds max 100"),
                });
            }
            if let Some(ref vt) = value_text {
                validate_single_line_field(
                    "progress_bar.value_text",
                    vt,
                    MAX_PROGRESS_VALUE_TEXT_CHARS,
                    false,
                )?;
            }
        }
        A2UiComponent::MetricTile {
            label,
            value,
            sublabel,
            tone: _,
        } => {
            validate_single_line_field("metric_tile.label", label, MAX_METRIC_LABEL_CHARS, true)?;
            validate_single_line_field("metric_tile.value", value, MAX_METRIC_VALUE_CHARS, true)?;
            if let Some(ref sub) = sublabel {
                validate_single_line_field(
                    "metric_tile.sublabel",
                    sub,
                    MAX_METRIC_SUBLABEL_CHARS,
                    false,
                )?;
            }
        }
        A2UiComponent::ListRow {
            label,
            sublabel,
            value,
            badge,
            tone: _,
        } => {
            validate_single_line_field("list_row.label", label, MAX_LIST_ROW_LABEL_CHARS, true)?;
            if let Some(ref sub) = sublabel {
                validate_single_line_field(
                    "list_row.sublabel",
                    sub,
                    MAX_LIST_ROW_SUBLABEL_CHARS,
                    false,
                )?;
            }
            if let Some(ref val) = value {
                validate_single_line_field("list_row.value", val, MAX_LIST_ROW_VALUE_CHARS, false)?;
            }
            if let Some(ref b) = badge {
                validate_single_line_field("list_row.badge", b, MAX_BADGE_CHARS, false)?;
            }
        }
        A2UiComponent::CopyButton {
            label,
            copy_text,
            style,
        } => {
            validate_single_line_field("copy_button.label", label, MAX_BUTTON_LABEL_CHARS, true)?;
            if let Some(st) = style {
                if !matches!(st, A2UiButtonStyle::Secondary | A2UiButtonStyle::Ghost) {
                    return Err(A2UiError::InvalidField {
                        field: "copy_button.style",
                        reason: format!(
                            "unsupported copy_button style '{}' (expected 'secondary' or 'ghost')",
                            st.as_str()
                        ),
                    });
                }
            }
            if copy_text.trim().is_empty() {
                return Err(A2UiError::InvalidField {
                    field: "copy_button.copy_text",
                    reason: "cannot be empty".to_string(),
                });
            }
            if copy_text.len() > MAX_COPY_TEXT_BYTES {
                return Err(A2UiError::InvalidField {
                    field: "copy_button.copy_text",
                    reason: format!("exceeded max length ({MAX_COPY_TEXT_BYTES} bytes)"),
                });
            }
            if has_disallowed_multiline_chars(copy_text) {
                return Err(A2UiError::InvalidField {
                    field: "copy_button.copy_text",
                    reason: "contains disallowed control or bidi characters".to_string(),
                });
            }
        }
    }

    Ok(())
}

// ============================================================================
// Trusted Rust Surface Builders (NEVER authored by untrusted LLM output)
// ============================================================================

/// Builds a Polkit-style A2UI `ApprovalOverlay` gating a voice-requested `JobMode::Execute` job.
///
/// Buttons:
/// - `approve_execute` (`Approve Execute`, hotkey `enter`, style `primary`)
/// - `run_plan_only` (`Run Plan Only`, hotkey `2`, style `secondary`)
/// - `deny` (`Deny`, hotkey `escape`, style `danger`)
pub fn build_execute_approval_surface(
    goal: &str,
    workdir_display: &str,
    harness: &str,
    effort: JobEffort,
    access: ApprovalAccess,
    now_ms: i64,
) -> A2UiSurface {
    let clean_goal = sanitize_single_line(goal, MAX_KV_VALUE_CHARS);
    let clean_workdir = sanitize_single_line(workdir_display, MAX_KV_VALUE_CHARS);
    let clean_harness = sanitize_single_line(harness, MAX_KV_VALUE_CHARS);
    let harness_label = if clean_harness.is_empty() {
        "agy".to_string()
    } else {
        clean_harness
    };
    let isolation_label = access.isolation.display_label();
    let risk = access.risk();

    A2UiSurface {
        version: A2UI_VERSION,
        surface_id: generate_surface_id("approval"),
        placement: A2UiPlacement::Overlay,
        category: "approval".to_string(),
        nonce: generate_nonce(),
        title: "Approve Background Edits".to_string(),
        subtitle: Some("The worker can send files to its provider and incur charges.".to_string()),
        risk: Some(risk.to_string()),
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children: vec![
                A2UiComponent::Card {
                    title: Some("Requested Task".to_string()),
                    children: vec![A2UiComponent::Column {
                        spacing: Some(6),
                        children: vec![
                            A2UiComponent::KeyValue {
                                key: "Goal".to_string(),
                                value: if clean_goal.is_empty() {
                                    "Background task".to_string()
                                } else {
                                    clean_goal
                                },
                            },
                            A2UiComponent::KeyValue {
                                key: "Directory".to_string(),
                                value: if clean_workdir.is_empty() {
                                    "(default workdir)".to_string()
                                } else {
                                    clean_workdir
                                },
                            },
                            A2UiComponent::KeyValue {
                                key: "Harness".to_string(),
                                value: harness_label,
                            },
                            A2UiComponent::KeyValue {
                                key: "Mode".to_string(),
                                value: access.mode().to_string(),
                            },
                            A2UiComponent::KeyValue {
                                key: "Effort".to_string(),
                                value: effort.as_str().to_string(),
                            },
                            A2UiComponent::KeyValue {
                                key: "Isolation".to_string(),
                                value: isolation_label.to_string(),
                            },
                        ],
                    }],
                },
                A2UiComponent::Divider,
                A2UiComponent::Text {
                    text: if access.unconfined() {
                        "Even a plan can change files. Press Esc to deny."
                    } else {
                        "Enter approves edits. Press 2 for a read-only plan or Esc to deny."
                    }
                    .to_string(),
                    tone: Some("muted".to_string()),
                    weight: Some("normal".to_string()),
                },
                A2UiComponent::Row {
                    spacing: Some(8),
                    children: vec![
                        A2UiComponent::Button {
                            action_id: "approve_execute".to_string(),
                            label: "Approve Execute".to_string(),
                            style: Some("primary".to_string()),
                            hotkey: Some("enter".to_string()),
                        },
                        A2UiComponent::Button {
                            action_id: "run_plan_only".to_string(),
                            label: if access.unconfined() {
                                "Request Plan"
                            } else {
                                "Run Plan Only"
                            }
                            .to_string(),
                            style: Some("secondary".to_string()),
                            hotkey: Some("2".to_string()),
                        },
                        A2UiComponent::Button {
                            action_id: "deny".to_string(),
                            label: "Deny".to_string(),
                            style: Some("danger".to_string()),
                            hotkey: Some("escape".to_string()),
                        },
                    ],
                },
            ],
        }],
        created_at_ms: now_ms,
        expires_at_ms: Some(now_ms.saturating_add(A2UI_APPROVAL_TTL_MS)),
    }
}

/// Builds a Polkit-style A2UI `ApprovalOverlay` gating a voice-requested follow-up on a
/// `JobMode::Execute` job (prevents unapproved follow-up edits).
///
/// Buttons:
/// - `approve_execute` (`Approve Execute`, hotkey `enter`, style `primary`)
/// - `deny` (`Deny`, hotkey `escape`, style `danger`)
pub fn build_execute_followup_approval_surface(
    job_id: &str,
    job_title: &str,
    message: &str,
    workdir_display: &str,
    harness: &str,
    access: ApprovalAccess,
    now_ms: i64,
) -> A2UiSurface {
    let short_id: String = job_id
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(8)
        .collect();
    let clean_title = sanitize_single_line(job_title, 64);
    let job_label = if clean_title.is_empty() {
        short_id
    } else if short_id.is_empty() {
        clean_title
    } else {
        format!("{clean_title} ({short_id})")
    };
    let clean_msg = sanitize_single_line(message, MAX_KV_VALUE_CHARS);
    let clean_workdir = sanitize_single_line(workdir_display, MAX_KV_VALUE_CHARS);
    let clean_harness = sanitize_single_line(harness, MAX_KV_VALUE_CHARS);

    A2UiSurface {
        version: A2UI_VERSION,
        surface_id: generate_surface_id("followup"),
        placement: A2UiPlacement::Overlay,
        category: "approval".to_string(),
        nonce: generate_nonce(),
        title: "Approve Follow-up Edits".to_string(),
        subtitle: Some("The worker can send files to its provider and incur charges.".to_string()),
        risk: Some(access.risk().to_string()),
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children: vec![
                A2UiComponent::Card {
                    title: Some("Requested Follow-up".to_string()),
                    children: vec![A2UiComponent::Column {
                        spacing: Some(6),
                        children: vec![
                            A2UiComponent::KeyValue {
                                key: "Job".to_string(),
                                value: if job_label.is_empty() {
                                    "Background task".to_string()
                                } else {
                                    job_label
                                },
                            },
                            A2UiComponent::KeyValue {
                                key: "Follow-up".to_string(),
                                value: if clean_msg.is_empty() {
                                    "(follow-up)".to_string()
                                } else {
                                    clean_msg
                                },
                            },
                            A2UiComponent::KeyValue {
                                key: "Directory".to_string(),
                                value: if clean_workdir.is_empty() {
                                    "(default workdir)".to_string()
                                } else {
                                    clean_workdir
                                },
                            },
                            A2UiComponent::KeyValue {
                                key: "Harness".to_string(),
                                value: if clean_harness.is_empty() {
                                    "agy".to_string()
                                } else {
                                    clean_harness
                                },
                            },
                            A2UiComponent::KeyValue {
                                key: "Mode".to_string(),
                                value: access.mode().to_string(),
                            },
                            A2UiComponent::KeyValue {
                                key: "Isolation".to_string(),
                                value: access.isolation.display_label().to_string(),
                            },
                        ],
                    }],
                },
                A2UiComponent::Divider,
                A2UiComponent::Text {
                    text: "Press Enter to approve follow-up edits, or Esc to deny.".to_string(),
                    tone: Some("muted".to_string()),
                    weight: Some("normal".to_string()),
                },
                A2UiComponent::Row {
                    spacing: Some(8),
                    children: vec![
                        A2UiComponent::Button {
                            action_id: "approve_execute".to_string(),
                            label: "Approve Execute".to_string(),
                            style: Some("primary".to_string()),
                            hotkey: Some("enter".to_string()),
                        },
                        A2UiComponent::Button {
                            action_id: "deny".to_string(),
                            label: "Deny".to_string(),
                            style: Some("danger".to_string()),
                            hotkey: Some("escape".to_string()),
                        },
                    ],
                },
            ],
        }],
        created_at_ms: now_ms,
        expires_at_ms: Some(now_ms.saturating_add(A2UI_APPROVAL_TTL_MS)),
    }
}

const POST_VOICE_PROMPT: &str =
    "After the chime, say “Yes, publish” or “Cancel” within 8 seconds. Enter and Esc also work.";

/// Display the exact verified composer contents. Never truncate or sanitize a
/// payload into a different-looking post. Invalid surfaces cannot be registered.
pub fn build_post_review_surface(
    post: &crate::types::PostReview,
    voice: bool,
    now_ms: i64,
) -> A2UiSurface {
    use A2UiComponent::*;
    let mut surface =
        build_browser_approval_surface("https://x.com", "Publish", "Public post", now_ms);
    surface.title = "Publish on X?".into();
    surface.subtitle = Some(
        if voice {
            POST_VOICE_PROMPT
        } else {
            "Check the draft and account. Enter publishes, Esc cancels."
        }
        .into(),
    );
    surface.components = vec![Column {
        spacing: Some(10),
        children: vec![
            KeyValue {
                key: "Account".into(),
                value: post.account.clone(),
            },
            KeyValue {
                key: "Audience".into(),
                value: post
                    .audience
                    .clone()
                    .unwrap_or_else(|| "Check the audience in X".into()),
            },
            Card {
                title: Some("Post".into()),
                children: post
                    .text
                    .chars()
                    .collect::<Vec<_>>()
                    .chunks(MAX_TEXT_CHARS)
                    .map(|part| Text {
                        text: part.iter().collect(),
                        tone: None,
                        weight: None,
                    })
                    .collect(),
            },
            Row {
                spacing: Some(8),
                children: vec![
                    Button {
                        action_id: "approve_browser".into(),
                        label: "Publish".into(),
                        style: Some("primary".into()),
                        hotkey: Some("enter".into()),
                    },
                    Button {
                        action_id: "deny".into(),
                        label: "Cancel".into(),
                        style: Some("danger".into()),
                        hotkey: Some("escape".into()),
                    },
                ],
            },
        ],
    }];
    surface
}

/// Builds a Polkit-style A2UI `ApprovalOverlay` gating a high-risk native browser action
/// (e.g. checkout/payment, form submit, delete/remove, login, send/post).
///
/// Buttons:
/// - `approve_browser` (`Approve Action`, hotkey `enter`, style `primary`)
/// - `deny` (`Deny`, hotkey `escape`, style `danger`)
pub fn build_browser_approval_surface(
    origin: &str,
    action_summary: &str,
    risk_reason: &str,
    now_ms: i64,
) -> A2UiSurface {
    let clean_origin = sanitize_single_line(origin, MAX_KV_VALUE_CHARS);
    let clean_action = sanitize_single_line(action_summary, MAX_KV_VALUE_CHARS);
    let clean_reason = sanitize_single_line(risk_reason, MAX_KV_VALUE_CHARS);

    A2UiSurface {
        version: A2UI_VERSION,
        surface_id: generate_surface_id("browser_approval"),
        placement: A2UiPlacement::Overlay,
        category: "approval".to_string(),
        nonce: generate_nonce(),
        title: "Approve Browser Action".to_string(),
        subtitle: Some("Orca wants to run a sensitive action in your browser.".to_string()),
        risk: Some("high".to_string()),
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children: vec![
                A2UiComponent::Card {
                    title: Some("Pending Browser Action".to_string()),
                    children: vec![A2UiComponent::Column {
                        spacing: Some(6),
                        children: vec![
                            A2UiComponent::KeyValue {
                                key: "Origin".to_string(),
                                value: if clean_origin.is_empty() {
                                    "(unknown origin)".to_string()
                                } else {
                                    clean_origin
                                },
                            },
                            A2UiComponent::KeyValue {
                                key: "Action".to_string(),
                                value: if clean_action.is_empty() {
                                    "Browser action".to_string()
                                } else {
                                    clean_action
                                },
                            },
                            A2UiComponent::KeyValue {
                                key: "Why approval is required".to_string(),
                                value: if clean_reason.is_empty() {
                                    "High-risk browser action".to_string()
                                } else {
                                    clean_reason
                                },
                            },
                        ],
                    }],
                },
                A2UiComponent::Divider,
                A2UiComponent::Text {
                    text: "Press Enter to approve this browser action, or Esc to deny.".to_string(),
                    tone: Some("muted".to_string()),
                    weight: Some("normal".to_string()),
                },
                A2UiComponent::Row {
                    spacing: Some(8),
                    children: vec![
                        A2UiComponent::Button {
                            action_id: "approve_browser".to_string(),
                            label: "Approve Action".to_string(),
                            style: Some("primary".to_string()),
                            hotkey: Some("enter".to_string()),
                        },
                        A2UiComponent::Button {
                            action_id: "deny".to_string(),
                            label: "Deny".to_string(),
                            style: Some("danger".to_string()),
                            hotkey: Some("escape".to_string()),
                        },
                    ],
                },
            ],
        }],
        created_at_ms: now_ms,
        expires_at_ms: Some(now_ms.saturating_add(A2UI_APPROVAL_TTL_MS)),
    }
}

/// Kind of browser/URL policy approval rendered by [`build_url_approval_surface`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UrlApprovalSurfaceKind {
    /// Clean untainted turn requesting to open/navigate an unmentioned external website.
    UnmentionedUrl {
        tool_name: String,
        host: String,
        url: String,
        goal: Option<String>,
    },
    /// Same-origin `browser_act` requested after `BROWSER_CONTENT` tainted the turn.
    PostReadBrowserAct {
        domain: String,
        origin: String,
        goal: String,
    },
    /// Same-origin `browser_badges(action="click")` requested after `BROWSER_CONTENT` tainted the turn.
    PostReadBrowserBadgeClick {
        domain: String,
        origin: String,
        badge_num: u32,
    },
}

fn sanitize_plain_text_no_markup(input: &str, max_chars: usize) -> String {
    sanitize_single_line(input, max_chars)
        .replace('<', "\u{2039}")
        .replace('>', "\u{203A}")
}

/// Builds a Polkit-style A2UI `ApprovalOverlay` (`WlrLayer.Overlay`, 90 s TTL, 128-bit
/// single-use nonce, `PlainText`-safe fields with zero raw markup) gating either:
/// - an unmentioned external website open/navigation (`open_url`, `browser_navigate`,
///   `browser_act(start_url=...)`) on a clean untainted turn, or
/// - a same-origin `browser_act` invoked after `browser_read_page`.
///
/// Buttons:
/// - `approve` (`Allow`, hotkey `enter`, style `primary`)
/// - `deny` (`Deny`, hotkey `escape`, style `danger`)
pub fn build_url_approval_surface(kind: &UrlApprovalSurfaceKind, now_ms: i64) -> A2UiSurface {
    let (title, subtitle, risk, card_title, kv_rows, hint_text) = match kind {
        UrlApprovalSurfaceKind::UnmentionedUrl {
            tool_name,
            host,
            url,
            goal,
        } => {
            let clean_host = sanitize_plain_text_no_markup(host, MAX_KV_VALUE_CHARS);
            let clean_url = sanitize_plain_text_no_markup(url, MAX_KV_VALUE_CHARS);
            let action_label = match tool_name.as_str() {
                "browser_navigate" => "Navigate active browser tab",
                "browser_act" => "Open site and run browser action",
                _ => "Open website in browser",
            };
            let mut rows = vec![
                A2UiComponent::KeyValue {
                    key: "Site".to_string(),
                    value: if clean_host.is_empty() {
                        "(unknown host)".to_string()
                    } else {
                        clean_host
                    },
                },
                A2UiComponent::KeyValue {
                    key: "URL".to_string(),
                    value: if clean_url.is_empty() {
                        "(unknown URL)".to_string()
                    } else {
                        clean_url
                    },
                },
            ];
            if let Some(raw_goal) = goal.as_deref() {
                let clean_goal = sanitize_plain_text_no_markup(raw_goal, MAX_KV_VALUE_CHARS);
                if !clean_goal.is_empty() {
                    rows.push(A2UiComponent::KeyValue {
                        key: "Goal".to_string(),
                        value: clean_goal,
                    });
                }
            }
            rows.push(A2UiComponent::KeyValue {
                key: "Action".to_string(),
                value: action_label.to_string(),
            });
            (
                "Allow Opening Website",
                "Orca wants to open a website you didn't name explicitly.",
                "medium",
                "Target Website",
                rows,
                "Press Enter to allow (pinned for this conversation), or Esc to deny.",
            )
        }
        UrlApprovalSurfaceKind::PostReadBrowserAct {
            domain,
            origin,
            goal,
        } => {
            let clean_domain = sanitize_plain_text_no_markup(domain, MAX_KV_VALUE_CHARS);
            let clean_origin = sanitize_plain_text_no_markup(origin, MAX_KV_VALUE_CHARS);
            let clean_goal = sanitize_plain_text_no_markup(goal, MAX_KV_VALUE_CHARS);
            let rows = vec![
                A2UiComponent::KeyValue {
                    key: "Site".to_string(),
                    value: if clean_domain.is_empty() {
                        "(unknown domain)".to_string()
                    } else {
                        clean_domain
                    },
                },
                A2UiComponent::KeyValue {
                    key: "Origin".to_string(),
                    value: if clean_origin.is_empty() {
                        "(unknown origin)".to_string()
                    } else {
                        clean_origin
                    },
                },
                A2UiComponent::KeyValue {
                    key: "Goal".to_string(),
                    value: if clean_goal.is_empty() {
                        "Browser action".to_string()
                    } else {
                        clean_goal
                    },
                },
                A2UiComponent::KeyValue {
                    key: "Why approval is required".to_string(),
                    value: "Page content was read earlier in this turn".to_string(),
                },
            ];
            (
                "Allow Browser Action",
                "Orca read this page and wants to interact with it.",
                "high",
                "Pending Browser Action",
                rows,
                "Press Enter to allow this browser action, or Esc to deny.",
            )
        }
        UrlApprovalSurfaceKind::PostReadBrowserBadgeClick {
            domain,
            origin,
            badge_num,
        } => {
            let clean_domain = sanitize_plain_text_no_markup(domain, MAX_KV_VALUE_CHARS);
            let clean_origin = sanitize_plain_text_no_markup(origin, MAX_KV_VALUE_CHARS);
            let rows = vec![
                A2UiComponent::KeyValue {
                    key: "Site".to_string(),
                    value: if clean_domain.is_empty() {
                        "(unknown domain)".to_string()
                    } else {
                        clean_domain
                    },
                },
                A2UiComponent::KeyValue {
                    key: "Origin".to_string(),
                    value: if clean_origin.is_empty() {
                        "(unknown origin)".to_string()
                    } else {
                        clean_origin
                    },
                },
                A2UiComponent::KeyValue {
                    key: "Action".to_string(),
                    value: format!("Click numbered badge #{badge_num}"),
                },
                A2UiComponent::KeyValue {
                    key: "Why approval is required".to_string(),
                    value: "Page content was accessed earlier in this turn".to_string(),
                },
            ];
            (
                "Allow Browser Badge Click",
                "Orca observed this page and wants to click a numbered badge.",
                "high",
                "Pending Badge Click",
                rows,
                "Press Enter to allow this badge click, or Esc to deny.",
            )
        }
    };

    A2UiSurface {
        version: A2UI_VERSION,
        surface_id: generate_surface_id("url_approval"),
        placement: A2UiPlacement::Overlay,
        category: "approval".to_string(),
        nonce: generate_nonce(),
        title: title.to_string(),
        subtitle: Some(subtitle.to_string()),
        risk: Some(risk.to_string()),
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children: vec![
                A2UiComponent::Card {
                    title: Some(card_title.to_string()),
                    children: vec![A2UiComponent::Column {
                        spacing: Some(6),
                        children: kv_rows,
                    }],
                },
                A2UiComponent::Divider,
                A2UiComponent::Text {
                    text: hint_text.to_string(),
                    tone: Some("muted".to_string()),
                    weight: Some("normal".to_string()),
                },
                A2UiComponent::Row {
                    spacing: Some(8),
                    children: vec![
                        A2UiComponent::Button {
                            action_id: "approve".to_string(),
                            label: "Allow".to_string(),
                            style: Some("primary".to_string()),
                            hotkey: Some("enter".to_string()),
                        },
                        A2UiComponent::Button {
                            action_id: "deny".to_string(),
                            label: "Deny".to_string(),
                            style: Some("danger".to_string()),
                            hotkey: Some("escape".to_string()),
                        },
                    ],
                },
            ],
        }],
        created_at_ms: now_ms,
        expires_at_ms: Some(now_ms.saturating_add(A2UI_APPROVAL_TTL_MS)),
    }
}

/// Builds a Drawer A2UI `JobDiffCard` for a completed isolated git-worktree job.
///
/// Buttons:
/// - `apply_changes` (`Apply Changes`, style `primary`)
/// - `open_terminal` (`Open in Terminal`, style `secondary`)
/// - `discard_worktree` (`Discard Worktree`, style `danger`)
/// - `dismiss` (`Dismiss`, style `secondary`)
pub fn build_job_diff_surface(
    job_id: &str,
    title: &str,
    harness: &str,
    diff_stat: &str,
    diff_preview: Option<&str>,
    conflict_note: Option<&str>,
    now_ms: i64,
) -> A2UiSurface {
    let clean_title = sanitize_single_line(title, 64);
    let short_title = if clean_title.is_empty() {
        "Background edits".to_string()
    } else {
        clean_title
    };
    let short_id: String = job_id
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(8)
        .collect();
    let clean_harness = sanitize_single_line(harness, MAX_BADGE_CHARS);
    let harness_label = if clean_harness.is_empty() {
        "agy".to_string()
    } else {
        clean_harness
    };
    let clean_stat = sanitize_single_line(diff_stat, MAX_KV_VALUE_CHARS);

    let mut children = vec![
        A2UiComponent::Row {
            spacing: Some(6),
            children: vec![
                A2UiComponent::Badge {
                    label: harness_label.clone(),
                    tone: Some("accent".to_string()),
                },
                A2UiComponent::Badge {
                    label: if conflict_note.is_some() {
                        "apply conflict".to_string()
                    } else {
                        "pending review".to_string()
                    },
                    tone: Some(if conflict_note.is_some() {
                        "error".to_string()
                    } else {
                        "medium".to_string()
                    }),
                },
            ],
        },
        A2UiComponent::KeyValue {
            key: "Changes".to_string(),
            value: if clean_stat.is_empty() {
                "Isolated worktree changes ready".to_string()
            } else {
                clean_stat
            },
        },
    ];

    if let Some(note) = conflict_note {
        let clean_note = sanitize_single_line(note, MAX_TEXT_CHARS);
        if !clean_note.is_empty() {
            children.push(A2UiComponent::Text {
                text: clean_note,
                tone: Some("error".to_string()),
                weight: Some("bold".to_string()),
            });
        }
    }

    let preview = sanitize_code_block(diff_preview.unwrap_or_default(), MAX_CODE_BLOCK_CHARS, 48);
    let can_review = !preview.is_empty();
    children.push(A2UiComponent::Text {
        text: if can_review {
            "Partial preview. Inspect the full worktree before applying or discarding."
        } else if diff_preview.is_some() {
            "No text preview. Inspect the worktree before discarding."
        } else {
            "No current preview. Refresh the review to inspect these edits."
        }
        .to_string(),
        tone: Some("muted".to_string()),
        weight: Some("normal".to_string()),
    });
    if can_review {
        children.push(A2UiComponent::CodeBlock {
            text: preview,
            max_lines: Some(14),
        });
    }

    children.push(A2UiComponent::Divider);
    children.push(A2UiComponent::Row {
        spacing: Some(6),
        children: vec![
            A2UiComponent::Button {
                action_id: "refresh_review".to_string(),
                label: "Refresh review".to_string(),
                style: Some("secondary".to_string()),
                hotkey: None,
            },
            A2UiComponent::Button {
                action_id: "apply_changes".to_string(),
                label: "Apply Changes".to_string(),
                style: Some("primary".to_string()),
                hotkey: None,
            },
            A2UiComponent::Button {
                action_id: "open_terminal".to_string(),
                label: "Open in Terminal".to_string(),
                style: Some("secondary".to_string()),
                hotkey: None,
            },
            A2UiComponent::Button {
                action_id: "discard_worktree".to_string(),
                label: "Discard Worktree".to_string(),
                style: Some("danger".to_string()),
                hotkey: None,
            },
            A2UiComponent::Button {
                action_id: "dismiss".to_string(),
                label: "Dismiss".to_string(),
                style: Some("secondary".to_string()),
                hotkey: None,
            },
        ]
        .into_iter()
        .filter(|button| match button {
            A2UiComponent::Button { action_id, .. } if action_id == "apply_changes" => can_review,
            A2UiComponent::Button { action_id, .. } if action_id == "discard_worktree" => {
                diff_preview.is_some()
            }
            _ => true,
        })
        .collect(),
    });

    let surface_title = sanitize_single_line(
        &format!("Review Changes: {short_title}"),
        MAX_SURFACE_TITLE_CHARS,
    );
    let subtitle = if short_id.is_empty() {
        Some(format!("{harness_label} worktree diff"))
    } else {
        Some(format!("{harness_label} · {short_id}"))
    };

    A2UiSurface {
        version: A2UI_VERSION,
        surface_id: generate_surface_id("diff"),
        placement: A2UiPlacement::Drawer,
        category: "job_diff".to_string(),
        nonce: generate_nonce(),
        title: surface_title,
        subtitle,
        risk: Some(if conflict_note.is_some() {
            "high".to_string()
        } else {
            "medium".to_string()
        }),
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children,
        }],
        created_at_ms: now_ms,
        expires_at_ms: None,
    }
}

/// Builds a non-intrusive Drawer A2UI `CrashTriage` card (NEVER auto-spends tokens).
///
/// Buttons:
/// - `diagnose_crash` (`Diagnose (AGY Plan)`, style `primary`)
/// - `dismiss` (`Dismiss`, style `secondary`)
pub fn build_crash_triage_surface(
    pid: u32,
    comm: &str,
    exe: &str,
    signal: &str,
    now_ms: i64,
) -> A2UiSurface {
    build_crash_triage_surface_with_assessment(pid, comm, exe, signal, now_ms, None)
}

/// Builds a non-intrusive Drawer A2UI `CrashTriage` card optionally enriched with a Decisions API
/// [`CrashTriageAssessment`] (severity badge, category badge, and risk level).
///
/// Buttons:
/// - `diagnose_crash` (`Diagnose (AGY Plan)`, style `primary`)
/// - `dismiss` (`Dismiss`, style `secondary`)
pub fn build_crash_triage_surface_with_assessment(
    pid: u32,
    comm: &str,
    exe: &str,
    signal: &str,
    now_ms: i64,
    assessment: Option<&CrashTriageAssessment>,
) -> A2UiSurface {
    let clean_comm = sanitize_single_line(comm, 64);
    let comm_label = if clean_comm.is_empty() {
        "unknown-process".to_string()
    } else {
        clean_comm
    };
    let clean_exe = sanitize_single_line(exe, MAX_KV_VALUE_CHARS);
    let exe_label = if clean_exe.is_empty() {
        "(unknown executable)".to_string()
    } else {
        clean_exe
    };
    let clean_sig = sanitize_single_line(signal, MAX_BADGE_CHARS);
    let sig_label = if clean_sig.is_empty() {
        "CRASH".to_string()
    } else {
        clean_sig
    };

    let title = sanitize_single_line(
        &format!("{comm_label} crashed ({sig_label})"),
        MAX_SURFACE_TITLE_CHARS,
    );

    let mut badges = vec![
        A2UiComponent::Badge {
            label: sig_label,
            tone: Some("error".to_string()),
        },
        A2UiComponent::Badge {
            label: format!("PID {pid}"),
            tone: Some("muted".to_string()),
        },
    ];

    let risk = match assessment {
        Some(a) => {
            let sev_raw =
                sanitize_single_line(&a.severity_label, MAX_BADGE_CHARS).to_ascii_lowercase();
            let sev_label = if sev_raw.is_empty() {
                if !a.severity_score.is_finite() || a.severity_score < 0.5 {
                    "low".to_string()
                } else if a.severity_score < 1.5 {
                    "medium".to_string()
                } else if a.severity_score < 2.5 {
                    "high".to_string()
                } else {
                    "critical".to_string()
                }
            } else {
                sev_raw
            };
            let sev_tone = match sev_label.as_str() {
                "critical" => "error",
                "high" => "high",
                "medium" => "medium",
                "low" => "low",
                _ => "default",
            };
            badges.push(A2UiComponent::Badge {
                label: sev_label,
                tone: Some(sev_tone.to_string()),
            });

            let cat_label = sanitize_single_line(&a.likely_category, MAX_BADGE_CHARS);
            if !cat_label.is_empty() {
                badges.push(A2UiComponent::Badge {
                    label: cat_label,
                    tone: Some("accent".to_string()),
                });
            }

            if a.severity_score.is_finite() && a.severity_score >= 2.5 {
                "high"
            } else if a.severity_score.is_finite() && a.severity_score >= 1.2 {
                "medium"
            } else {
                "low"
            }
        }
        None => "low",
    };

    A2UiSurface {
        version: A2UI_VERSION,
        surface_id: generate_surface_id("crash"),
        placement: A2UiPlacement::Drawer,
        category: "crash_triage".to_string(),
        nonce: generate_nonce(),
        title,
        subtitle: Some("Read-only crash diagnosis available via AGY".to_string()),
        risk: Some(risk.to_string()),
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children: vec![
                A2UiComponent::Row {
                    spacing: Some(6),
                    children: badges,
                },
                A2UiComponent::KeyValue {
                    key: "Process".to_string(),
                    value: comm_label,
                },
                A2UiComponent::KeyValue {
                    key: "Executable".to_string(),
                    value: exe_label,
                },
                A2UiComponent::Text {
                    text: "No job started yet. Click Diagnose to inspect safely in AGY plan mode."
                        .to_string(),
                    tone: Some("muted".to_string()),
                    weight: Some("normal".to_string()),
                },
                A2UiComponent::Divider,
                A2UiComponent::Row {
                    spacing: Some(6),
                    children: vec![
                        A2UiComponent::Button {
                            action_id: "diagnose_crash".to_string(),
                            label: "Diagnose (AGY Plan)".to_string(),
                            style: Some("primary".to_string()),
                            hotkey: None,
                        },
                        A2UiComponent::Button {
                            action_id: "dismiss".to_string(),
                            label: "Dismiss".to_string(),
                            style: Some("secondary".to_string()),
                            hotkey: None,
                        },
                    ],
                },
            ],
        }],
        created_at_ms: now_ms,
        expires_at_ms: None,
    }
}

// ============================================================================
// A2UI v1.1 Self-Contained Builder Inputs & Trusted Everyday Response Builders
// ============================================================================

/// Input data for a single [`A2UiComponent::MetricTile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetricTileInput {
    pub label: String,
    pub value: String,
    pub sublabel: Option<String>,
    pub tone: Option<A2UiTone>,
}

/// Input data for a single [`A2UiComponent::ListRow`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListRowInput {
    pub label: String,
    pub sublabel: Option<String>,
    pub value: Option<String>,
    pub badge: Option<String>,
    pub tone: Option<A2UiTone>,
}

/// Input data for a single [`A2UiComponent::ProgressBar`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgressBarInput {
    pub label: String,
    pub value: u8,
    pub value_text: Option<String>,
    pub tone: Option<A2UiTone>,
}

/// Self-contained input snapshot for [`build_usage_metrics_surface`].
#[derive(Debug, Clone, PartialEq)]
pub struct UsageSurfaceInput {
    /// Display window label (e.g. `"Today"`, `"7 days"`, `"30 days"`, `"All time"`).
    pub window_label: String,
    /// Active window in days (`Some(1)`, `Some(7)`, `Some(30)`, or `None` for all time).
    pub window_days: Option<u32>,
    pub total_turns: u64,
    pub local_turns: u64,
    pub cloud_turns: u64,
    pub local_pct: u8,
    pub total_tokens: u64,
    pub est_cost_usd: f64,
    pub cost_note: Option<crate::types::CostNote>,
    pub p50_ttfa_ms: Option<i64>,
    /// Stage latency rows (e.g. ASR / Route / Exec / TTFA / Total; up to 5 rendered).
    pub stage_latencies: Vec<ListRowInput>,
    /// Top tools as `(tool_name, count)` pairs (up to 4 rendered).
    pub top_tools: Vec<(String, u64)>,
    /// Optional reflex-promotion suggestion displayed below tools.
    pub reflex_tip: Option<String>,
    /// Optional plain-text copyable summary for the client-side `CopyButton`.
    pub copy_summary: Option<String>,
    /// Optional explicit timestamp (ms since epoch); defaults to `Utc::now().timestamp_millis()`.
    pub now_ms: Option<i64>,
}

/// Connected display description for [`build_monitor_control_surface`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MonitorSurfaceRow {
    pub name: String,
    pub description: Option<String>,
    pub resolution: String,
    pub scale: Option<String>,
    pub position: Option<String>,
    pub focused: bool,
    pub mirrored: bool,
}

/// Audio output sink entry for [`build_audio_devices_surface`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioSinkSurfaceRow {
    pub node_id: String,
    pub sink_name: String,
    pub label: String,
    pub active: bool,
    pub volume_pct: Option<u8>,
    pub muted: bool,
}

/// Personal memory row for [`build_memory_list_surface`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemorySurfaceRow {
    pub id: String,
    pub category: String,
    pub content: String,
    pub created_label: Option<String>,
}

/// Active countdown timer row for [`build_timers_surface`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimerSurfaceRow {
    pub id: String,
    pub label: String,
    pub remaining_text: String,
    pub progress_pct: u8,
    pub total_text: Option<String>,
}

/// Local file search hit rendered on a trusted A2UI [`build_file_results_surface`] card.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileResultCardItem {
    /// Canonical filesystem path stored in [`SurfacePayload::FileResults`] only (never rendered raw).
    pub path: String,
    /// Human-friendly tilde-shortened path (e.g. `~/Documents/Resume_2026.pdf`).
    pub display_path: String,
    /// File or folder basename.
    pub name: String,
    /// Human-friendly parent directory display (e.g. `~/Documents`).
    pub parent_display: String,
    /// Artifact kind badge/value (`"document"`, `"video"`, `"audio"`, `"image"`, `"archive"`, `"folder"`).
    pub kind: String,
    /// Formatted size string (e.g. `"248 KB"`, `"1.4 GB"`).
    pub size_label: String,
    /// Formatted modification time string (e.g. `"2h ago"`, `"Nov 28"`).
    pub modified_label: String,
    /// Whether this hit supports safe bounded inline text preview (`preview_N`).
    pub previewable: bool,
    /// Optional bounded FTS5 content snippet shown on single-hit detail cards.
    pub snippet: Option<String>,
}

/// Self-contained input snapshot for [`build_file_index_status_surface`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileIndexStatusCardInput {
    pub state: String,
    pub roots_done: usize,
    pub roots_total: usize,
    pub total_files: usize,
    pub total_folders: usize,
    pub total_snippets: usize,
    pub watched_dirs: usize,
    pub degraded_dirs: usize,
    pub db_size_label: String,
    pub last_scan_label: String,
    pub per_root_counts: Vec<(String, usize)>,
}

/// Builds the matching [`SurfacePayload::AudioQuickControl`] whose indices `0..6` align 1-to-1
/// with `"switch_0"`..`"switch_5"` emitted by [`build_audio_devices_surface`].
pub fn audio_quick_control_payload(sinks: &[AudioSinkSurfaceRow]) -> SurfacePayload {
    SurfacePayload::AudioQuickControl {
        sinks: sinks
            .iter()
            .take(6)
            .map(|s| (s.node_id.clone(), s.sink_name.clone(), s.label.clone()))
            .collect(),
    }
}

/// Builds the matching [`SurfacePayload::MemoryList`] whose indices `0..8` align 1-to-1 with
/// `"forget_0"`..`"forget_7"` emitted by [`build_memory_list_surface`].
pub fn memory_list_payload(items: &[MemorySurfaceRow]) -> SurfacePayload {
    SurfacePayload::MemoryList {
        memory_ids: items.iter().take(8).map(|m| m.id.clone()).collect(),
    }
}

/// Builds the matching [`SurfacePayload::TimerList`] whose indices `0..8` align 1-to-1 with
/// `"cancel_0"`..`"cancel_7"` emitted by [`build_timers_surface`].
pub fn timer_list_payload(timers: &[TimerSurfaceRow]) -> SurfacePayload {
    SurfacePayload::TimerList {
        timer_ids: timers.iter().take(8).map(|t| t.id.clone()).collect(),
    }
}

/// Builds the matching [`SurfacePayload::FileResults`] whose indices `0..5` align 1-to-1 with
/// `"open_0"`..`"open_4"`, `"preview_0"`..`"preview_4"`, and `"reveal_0"`..`"reveal_4"` emitted
/// by [`build_file_results_surface`].
pub fn file_results_payload(items: &[FileResultCardItem]) -> SurfacePayload {
    let capped = &items[..items.len().min(5)];
    SurfacePayload::FileResults {
        paths: capped.iter().map(|i| i.path.clone()).collect(),
        previewable: capped.iter().map(|i| i.previewable).collect(),
    }
}

fn sanitize_optional_line(input: Option<&str>, max_chars: usize) -> Option<String> {
    input
        .map(|s| sanitize_single_line(s, max_chars))
        .filter(|s| !s.is_empty())
}

fn build_metric_tile_component(tile: &MetricTileInput) -> Option<A2UiComponent> {
    let label = sanitize_single_line(&tile.label, MAX_METRIC_LABEL_CHARS);
    if label.is_empty() {
        return None;
    }
    let raw_val = sanitize_single_line(&tile.value, MAX_METRIC_VALUE_CHARS);
    let value = if raw_val.is_empty() {
        "—".to_string()
    } else {
        raw_val
    };
    let sublabel = sanitize_optional_line(tile.sublabel.as_deref(), MAX_METRIC_SUBLABEL_CHARS);
    Some(A2UiComponent::MetricTile {
        label,
        value,
        sublabel,
        tone: tile.tone,
    })
}

fn build_list_row_component(row: &ListRowInput) -> Option<A2UiComponent> {
    let label = sanitize_single_line(&row.label, MAX_LIST_ROW_LABEL_CHARS);
    if label.is_empty() {
        return None;
    }
    Some(A2UiComponent::ListRow {
        label,
        sublabel: sanitize_optional_line(row.sublabel.as_deref(), MAX_LIST_ROW_SUBLABEL_CHARS),
        value: sanitize_optional_line(row.value.as_deref(), MAX_LIST_ROW_VALUE_CHARS),
        badge: sanitize_optional_line(row.badge.as_deref(), MAX_BADGE_CHARS),
        tone: row.tone,
    })
}

fn build_progress_bar_component(bar: &ProgressBarInput) -> Option<A2UiComponent> {
    let label = sanitize_single_line(&bar.label, MAX_PROGRESS_LABEL_CHARS);
    if label.is_empty() {
        return None;
    }
    Some(A2UiComponent::ProgressBar {
        label,
        value: bar.value.min(100),
        value_text: sanitize_optional_line(
            bar.value_text.as_deref(),
            MAX_PROGRESS_VALUE_TEXT_CHARS,
        ),
        tone: bar.tone,
    })
}

fn format_cost_usd(cost: f64) -> String {
    if !cost.is_finite() || cost <= 0.0 {
        "$0.00".to_string()
    } else if cost < 0.01 {
        format!("${cost:.4}")
    } else {
        format!("${cost:.2}")
    }
}

fn format_compact_tokens(tokens: u64) -> String {
    if tokens >= 1_000_000 {
        format!("{:.2}M tok", tokens as f64 / 1_000_000.0)
    } else if tokens >= 1_000 {
        format!("{:.1}k tok", tokens as f64 / 1_000.0)
    } else {
        format!("{tokens} tok")
    }
}

fn format_ms_compact(ms: Option<i64>) -> String {
    match ms {
        Some(v) if v >= 1000 => format!("{:.2}s", v as f64 / 1000.0),
        Some(v) if v >= 0 => format!("{v} ms"),
        _ => "—".to_string(),
    }
}

fn split_bounded_paragraphs(
    input: &str,
    max_chars_per_chunk: usize,
    max_chunks: usize,
) -> Vec<String> {
    if max_chars_per_chunk == 0 || max_chunks == 0 {
        return Vec::new();
    }
    let normalized = input.replace("\r\n", "\n").replace('\r', "\n");
    let mut chunks: Vec<String> = Vec::new();
    let mut overflowed = false;

    for raw_para in normalized.split('\n') {
        let clean = sanitize_single_line(raw_para, usize::MAX / 4);
        if clean.is_empty() {
            continue;
        }
        if clean.chars().count() <= max_chars_per_chunk {
            if chunks.len() >= max_chunks {
                overflowed = true;
                break;
            }
            chunks.push(clean);
            continue;
        }
        // Word-wrap long paragraph into bounded chunks.
        let mut current = String::new();
        let mut current_chars = 0usize;
        for word in clean.split_whitespace() {
            let word_chars = word.chars().count();
            if current_chars == 0 {
                if word_chars > max_chars_per_chunk {
                    if chunks.len() >= max_chunks {
                        overflowed = true;
                        break;
                    }
                    chunks.push(truncate_chars_ellipsis(word, max_chars_per_chunk));
                } else {
                    current.push_str(word);
                    current_chars = word_chars;
                }
            } else if current_chars + 1 + word_chars <= max_chars_per_chunk {
                current.push(' ');
                current.push_str(word);
                current_chars += 1 + word_chars;
            } else {
                if chunks.len() >= max_chunks {
                    overflowed = true;
                    current.clear();
                    break;
                }
                chunks.push(std::mem::take(&mut current));
                if word_chars > max_chars_per_chunk {
                    if chunks.len() >= max_chunks {
                        overflowed = true;
                        break;
                    }
                    chunks.push(truncate_chars_ellipsis(word, max_chars_per_chunk));
                    current_chars = 0;
                } else {
                    current.push_str(word);
                    current_chars = word_chars;
                }
            }
        }
        if !current.is_empty() {
            if chunks.len() >= max_chunks {
                overflowed = true;
            } else {
                chunks.push(current);
            }
        }
        if overflowed {
            break;
        }
    }

    if overflowed {
        if let Some(last) = chunks.last_mut() {
            if !last.ends_with('…') {
                if last.chars().count() >= max_chars_per_chunk {
                    *last = truncate_chars_ellipsis(last, max_chars_per_chunk);
                } else {
                    last.push('…');
                }
            }
        }
    }
    chunks
}

/// Builds a rich Drawer/Glance A2UI v1.1 **Usage Metrics** card (`category = "usage_metrics"`).
///
/// Includes:
/// - KPI `MetricTile` row: Turns / Local % / Est. Cost / p50 TTFA
/// - Local-vs-Cloud `ProgressBar`
/// - Stage Latency `ListRow`s (up to 5)
/// - Top Tools `ListRow`s (up to 4)
/// - Optional Reflex Promotion tip
/// - Interactive timeframe buttons (`window_1`, `window_7`, `window_30`, `window_all`), optional
///   client-side `CopyButton`, and `dismiss`.
pub fn build_usage_metrics_surface(input: &UsageSurfaceInput) -> Result<A2UiSurface, A2UiError> {
    let now_ms = input
        .now_ms
        .unwrap_or_else(|| Utc::now().timestamp_millis());
    let window_clean = sanitize_single_line(&input.window_label, 48);
    let window_label = if window_clean.is_empty() {
        match input.window_days {
            Some(1) => "Today".to_string(),
            Some(7) => "7 days".to_string(),
            Some(30) => "30 days".to_string(),
            Some(d) => format!("{d} days"),
            None => "All time".to_string(),
        }
    } else {
        window_clean
    };

    let local_pct = input.local_pct.min(100);
    let local_tone = if local_pct >= 60 {
        A2UiTone::Success
    } else if local_pct >= 30 {
        A2UiTone::Accent
    } else {
        A2UiTone::Medium
    };

    let mut children = Vec::new();

    // 1. KPI MetricTile row: Turns / Local % / Est. Cost / p50 TTFA
    let kpi_tiles = vec![
        A2UiComponent::MetricTile {
            label: "Turns".to_string(),
            value: input.total_turns.to_string(),
            sublabel: Some(format!(
                "{} local · {} cloud",
                input.local_turns, input.cloud_turns
            )),
            tone: Some(A2UiTone::Default),
        },
        A2UiComponent::MetricTile {
            label: "Local %".to_string(),
            value: format!("{local_pct}%"),
            sublabel: Some("T0 on-device".to_string()),
            tone: Some(local_tone),
        },
        A2UiComponent::MetricTile {
            label: match input.cost_note {
                Some(crate::types::CostNote::Partial) => "Partial cost",
                Some(crate::types::CostNote::LiveAudioRate) => "Est. with audio rate",
                None => "Est. Cost",
            }
            .to_string(),
            value: if input.cost_note == Some(crate::types::CostNote::Partial)
                && input.est_cost_usd == 0.0
            {
                "Unknown".to_string()
            } else {
                format_cost_usd(input.est_cost_usd)
            },
            sublabel: Some(format_compact_tokens(input.total_tokens)),
            tone: Some(A2UiTone::Accent),
        },
        A2UiComponent::MetricTile {
            label: "p50 TTFA".to_string(),
            value: format_ms_compact(input.p50_ttfa_ms),
            sublabel: Some("first audio".to_string()),
            tone: Some(A2UiTone::Default),
        },
    ];
    children.push(A2UiComponent::Row {
        spacing: Some(6),
        children: kpi_tiles,
    });

    // 2. Local-vs-Cloud ProgressBar
    children.push(A2UiComponent::ProgressBar {
        label: "Local vs Cloud Routing".to_string(),
        value: local_pct,
        value_text: Some(format!("{local_pct}% local")),
        tone: Some(local_tone),
    });

    // 3. Stage Latencies
    let stage_rows: Vec<A2UiComponent> = input
        .stage_latencies
        .iter()
        .take(5)
        .filter_map(build_list_row_component)
        .collect();
    if !stage_rows.is_empty() {
        children.push(A2UiComponent::Card {
            title: Some("Stage Latencies".to_string()),
            children: vec![A2UiComponent::Column {
                spacing: Some(4),
                children: stage_rows,
            }],
        });
    }

    // 4. Top Tools
    let tool_rows: Vec<A2UiComponent> = input
        .top_tools
        .iter()
        .take(4)
        .filter_map(|(name, count)| {
            let clean_name = sanitize_single_line(name, MAX_LIST_ROW_LABEL_CHARS);
            if clean_name.is_empty() {
                return None;
            }
            Some(A2UiComponent::ListRow {
                label: clean_name,
                sublabel: None,
                value: Some(format!("{count}x")),
                badge: None,
                tone: Some(A2UiTone::Accent),
            })
        })
        .collect();
    if !tool_rows.is_empty() {
        children.push(A2UiComponent::Card {
            title: Some("Top Tools".to_string()),
            children: vec![A2UiComponent::Column {
                spacing: Some(4),
                children: tool_rows,
            }],
        });
    }

    // 5. Optional Reflex Promotion Tip
    if let Some(tip) = sanitize_optional_line(input.reflex_tip.as_deref(), MAX_TEXT_CHARS) {
        children.push(A2UiComponent::Text {
            text: tip,
            tone: Some("accent".to_string()),
            weight: Some("normal".to_string()),
        });
    }

    // 6. Timeframe switcher + optional Copy + Dismiss
    children.push(A2UiComponent::Divider);
    let mut actions = vec![
        A2UiComponent::Button {
            action_id: "window_1".to_string(),
            label: "Today".to_string(),
            style: Some(if input.window_days == Some(1) {
                "primary".to_string()
            } else {
                "secondary".to_string()
            }),
            hotkey: None,
        },
        A2UiComponent::Button {
            action_id: "window_7".to_string(),
            label: "7d".to_string(),
            style: Some(if input.window_days == Some(7) {
                "primary".to_string()
            } else {
                "secondary".to_string()
            }),
            hotkey: None,
        },
        A2UiComponent::Button {
            action_id: "window_30".to_string(),
            label: "30d".to_string(),
            style: Some(if input.window_days == Some(30) {
                "primary".to_string()
            } else {
                "secondary".to_string()
            }),
            hotkey: None,
        },
        A2UiComponent::Button {
            action_id: "window_all".to_string(),
            label: "All".to_string(),
            style: Some(if input.window_days.is_none() {
                "primary".to_string()
            } else {
                "secondary".to_string()
            }),
            hotkey: None,
        },
    ];
    if let Some(copy_raw) = input.copy_summary.as_deref() {
        let clean_copy = sanitize_copy_text(copy_raw, MAX_COPY_TEXT_BYTES);
        if !clean_copy.is_empty() {
            actions.push(A2UiComponent::CopyButton {
                label: "Copy".to_string(),
                copy_text: clean_copy,
                style: Some(A2UiButtonStyle::Ghost),
            });
        }
    }
    actions.push(A2UiComponent::Button {
        action_id: "dismiss".to_string(),
        label: "Dismiss".to_string(),
        style: Some("secondary".to_string()),
        hotkey: None,
    });
    children.push(A2UiComponent::Row {
        spacing: Some(6),
        children: actions,
    });

    let surface = A2UiSurface {
        version: A2UI_VERSION,
        surface_id: generate_surface_id("usage"),
        placement: A2UiPlacement::Drawer,
        category: A2UiCategory::UsageMetrics.as_str().to_string(),
        nonce: generate_nonce(),
        title: sanitize_single_line(&format!("Usage · {window_label}"), MAX_SURFACE_TITLE_CHARS),
        subtitle: Some(sanitize_single_line(
            &format!(
                "{} turns · {}% local · {}",
                input.total_turns,
                local_pct,
                if input.cost_note == Some(crate::types::CostNote::Partial)
                    && input.est_cost_usd == 0.0
                {
                    "Unknown".to_string()
                } else {
                    format_cost_usd(input.est_cost_usd)
                }
            ),
            MAX_SURFACE_SUBTITLE_CHARS,
        )),
        risk: None,
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children,
        }],
        created_at_ms: now_ms,
        expires_at_ms: None,
    };
    validate_surface(&surface)?;
    Ok(surface)
}

/// Builds a rich Drawer/Glance A2UI v1.1 **System Inspection** card (`category = "info_card"`),
/// supporting resource `ProgressBar`s, structured `ListRow`s, optional client-side `CopyButton`,
/// and an optional `"open_workdir"` button (e.g. for Git Status triage cards).
pub fn build_system_inspect_surface(
    probe: &str,
    title: &str,
    rows: &[ListRowInput],
    bars: &[ProgressBarInput],
    copy_text: Option<&str>,
    workdir: Option<&str>,
) -> Result<A2UiSurface, A2UiError> {
    let now_ms = Utc::now().timestamp_millis();
    let clean_probe = sanitize_single_line(probe, MAX_BADGE_CHARS);
    let clean_title = sanitize_single_line(title, MAX_SURFACE_TITLE_CHARS);
    let surface_title = if clean_title.is_empty() {
        "System Inspection".to_string()
    } else {
        clean_title
    };
    let clean_workdir = sanitize_optional_line(workdir, MAX_SURFACE_SUBTITLE_CHARS);

    let mut children = Vec::new();

    if !clean_probe.is_empty() {
        children.push(A2UiComponent::Row {
            spacing: Some(6),
            children: vec![A2UiComponent::Badge {
                label: clean_probe.clone(),
                tone: Some("accent".to_string()),
            }],
        });
    }

    let bar_components: Vec<A2UiComponent> = bars
        .iter()
        .take(6)
        .filter_map(build_progress_bar_component)
        .collect();
    let has_bars = !bar_components.is_empty();
    children.extend(bar_components);

    let row_components: Vec<A2UiComponent> = rows
        .iter()
        .take(12)
        .filter_map(build_list_row_component)
        .collect();
    let has_rows = !row_components.is_empty();
    if has_rows {
        children.push(A2UiComponent::Card {
            title: None,
            children: vec![A2UiComponent::Column {
                spacing: Some(4),
                children: row_components,
            }],
        });
    }

    if !has_bars && !has_rows {
        children.push(A2UiComponent::Text {
            text: "No data reported for this inspection.".to_string(),
            tone: Some("muted".to_string()),
            weight: Some("normal".to_string()),
        });
    }

    children.push(A2UiComponent::Divider);
    let mut actions = Vec::new();
    if clean_workdir.is_some() {
        actions.push(A2UiComponent::Button {
            action_id: "open_workdir".to_string(),
            label: "Open Workdir".to_string(),
            style: Some("primary".to_string()),
            hotkey: None,
        });
    }
    if let Some(raw_copy) = copy_text {
        let clean_copy = sanitize_copy_text(raw_copy, MAX_COPY_TEXT_BYTES);
        if !clean_copy.is_empty() {
            actions.push(A2UiComponent::CopyButton {
                label: "Copy Details".to_string(),
                copy_text: clean_copy,
                style: Some(A2UiButtonStyle::Secondary),
            });
        }
    }
    actions.push(A2UiComponent::Button {
        action_id: "dismiss".to_string(),
        label: "Dismiss".to_string(),
        style: Some("secondary".to_string()),
        hotkey: None,
    });
    children.push(A2UiComponent::Row {
        spacing: Some(6),
        children: actions,
    });

    let subtitle = match (&clean_workdir, clean_probe.is_empty()) {
        (Some(wd), _) => Some(wd.clone()),
        (None, false) => Some(sanitize_single_line(
            &format!("System probe · {clean_probe}"),
            MAX_SURFACE_SUBTITLE_CHARS,
        )),
        (None, true) => None,
    };

    let surface = A2UiSurface {
        version: A2UI_VERSION,
        surface_id: generate_surface_id("inspect"),
        placement: A2UiPlacement::Drawer,
        category: A2UiCategory::InfoCard.as_str().to_string(),
        nonce: generate_nonce(),
        title: surface_title,
        subtitle,
        risk: None,
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children,
        }],
        created_at_ms: now_ms,
        expires_at_ms: None,
    };
    validate_surface(&surface)?;
    Ok(surface)
}

/// Builds an interactive Drawer/Glance A2UI v1.1 **Monitor Quick-Control** card
/// (`category = "quick_control"`, buttons: `"swap_sides"`, `"mirror_toggle"`, `"dismiss"`).
pub fn build_monitor_control_surface(
    monitors: &[MonitorSurfaceRow],
) -> Result<A2UiSurface, A2UiError> {
    let now_ms = Utc::now().timestamp_millis();
    let any_mirrored = monitors.iter().any(|m| m.mirrored);

    let mut children = Vec::new();
    let mut rows = Vec::new();
    for (idx, m) in monitors.iter().take(6).enumerate() {
        let name = sanitize_single_line(&m.name, MAX_LIST_ROW_LABEL_CHARS);
        let label = if name.is_empty() {
            format!("Display {}", idx + 1)
        } else {
            name
        };

        let mut sub_parts = Vec::new();
        if let Some(desc) = sanitize_optional_line(m.description.as_deref(), 96) {
            sub_parts.push(desc);
        }
        if let Some(pos) = sanitize_optional_line(m.position.as_deref(), 40) {
            sub_parts.push(pos);
        }
        let sublabel = if sub_parts.is_empty() {
            None
        } else {
            Some(sanitize_single_line(
                &sub_parts.join(" · "),
                MAX_LIST_ROW_SUBLABEL_CHARS,
            ))
        };

        let res_clean = sanitize_single_line(&m.resolution, 48);
        let scale_clean = sanitize_optional_line(m.scale.as_deref(), 20);
        let value = match (res_clean.is_empty(), scale_clean) {
            (false, Some(sc)) => Some(sanitize_single_line(
                &format!("{res_clean} @ {sc}"),
                MAX_LIST_ROW_VALUE_CHARS,
            )),
            (false, None) => Some(res_clean),
            (true, Some(sc)) => Some(sc),
            (true, None) => None,
        };

        let (badge, tone) = if m.mirrored {
            (Some("Mirrored".to_string()), Some(A2UiTone::Medium))
        } else if m.focused {
            (Some("Active".to_string()), Some(A2UiTone::Accent))
        } else {
            (None, Some(A2UiTone::Default))
        };

        rows.push(A2UiComponent::ListRow {
            label,
            sublabel,
            value,
            badge,
            tone,
        });
    }

    if rows.is_empty() {
        children.push(A2UiComponent::Text {
            text: "No active displays detected.".to_string(),
            tone: Some("muted".to_string()),
            weight: Some("normal".to_string()),
        });
    } else {
        children.push(A2UiComponent::Card {
            title: None,
            children: vec![A2UiComponent::Column {
                spacing: Some(6),
                children: rows,
            }],
        });
    }

    children.push(A2UiComponent::Divider);
    children.push(A2UiComponent::Row {
        spacing: Some(6),
        children: vec![
            A2UiComponent::Button {
                action_id: "swap_sides".to_string(),
                label: "Swap Sides".to_string(),
                style: Some("primary".to_string()),
                hotkey: None,
            },
            A2UiComponent::Button {
                action_id: "mirror_toggle".to_string(),
                label: if any_mirrored {
                    "Unmirror".to_string()
                } else {
                    "Mirror".to_string()
                },
                style: Some("secondary".to_string()),
                hotkey: None,
            },
            A2UiComponent::Button {
                action_id: "dismiss".to_string(),
                label: "Dismiss".to_string(),
                style: Some("secondary".to_string()),
                hotkey: None,
            },
        ],
    });

    let count = monitors.len();
    let subtitle = Some(format!(
        "{count} display{} connected",
        if count == 1 { "" } else { "s" }
    ));

    let surface = A2UiSurface {
        version: A2UI_VERSION,
        surface_id: generate_surface_id("monitors"),
        placement: A2UiPlacement::Drawer,
        category: A2UiCategory::QuickControl.as_str().to_string(),
        nonce: generate_nonce(),
        title: "Displays & Monitors".to_string(),
        subtitle,
        risk: None,
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children,
        }],
        created_at_ms: now_ms,
        expires_at_ms: None,
    };
    validate_surface(&surface)?;
    Ok(surface)
}

/// Builds an interactive Drawer/Glance A2UI v1.1 **Audio Outputs** quick-control card
/// (`category = "quick_control"`).
///
/// Renders up to 6 audio output `ListRow`s and 1-click `Switch` buttons (`"switch_0"`..`"switch_5"`,
/// indexed by position in `sinks`, matching [`audio_quick_control_payload`]) for up to 4
/// non-active sinks, plus `"dismiss"`.
pub fn build_audio_devices_surface(
    sinks: &[AudioSinkSurfaceRow],
) -> Result<A2UiSurface, A2UiError> {
    let now_ms = Utc::now().timestamp_millis();

    let mut rows = Vec::new();
    let mut actions = Vec::new();
    let mut switch_buttons = 0usize;

    for (idx, sink) in sinks.iter().take(6).enumerate() {
        let clean_label = sanitize_single_line(&sink.label, MAX_LIST_ROW_LABEL_CHARS);
        let label = if clean_label.is_empty() {
            let fallback = sanitize_single_line(&sink.sink_name, MAX_LIST_ROW_LABEL_CHARS);
            if fallback.is_empty() {
                format!("Output {}", idx + 1)
            } else {
                fallback
            }
        } else {
            clean_label
        };

        let value = if sink.muted {
            Some("Muted".to_string())
        } else {
            sink.volume_pct.map(|v| format!("{}%", v.min(100)))
        };

        let sublabel = sanitize_optional_line(Some(&sink.sink_name), MAX_LIST_ROW_SUBLABEL_CHARS)
            .filter(|s| s != &label);

        let (badge, tone) = if sink.active {
            (Some("Active".to_string()), Some(A2UiTone::Success))
        } else if sink.muted {
            (Some("Muted".to_string()), Some(A2UiTone::Muted))
        } else {
            (None, Some(A2UiTone::Default))
        };

        rows.push(A2UiComponent::ListRow {
            label: label.clone(),
            sublabel,
            value,
            badge,
            tone,
        });

        if !sink.active && switch_buttons < 4 {
            let btn_label = sanitize_single_line(&format!("Use {label}"), MAX_BUTTON_LABEL_CHARS);
            actions.push(A2UiComponent::Button {
                action_id: format!("switch_{idx}"),
                label: if btn_label.is_empty() {
                    format!("Switch {}", idx + 1)
                } else {
                    btn_label
                },
                style: Some("primary".to_string()),
                hotkey: None,
            });
            switch_buttons += 1;
        }
    }

    let mut children = Vec::new();
    if rows.is_empty() {
        children.push(A2UiComponent::Text {
            text: "No audio output devices found.".to_string(),
            tone: Some("muted".to_string()),
            weight: Some("normal".to_string()),
        });
    } else {
        children.push(A2UiComponent::Card {
            title: None,
            children: vec![A2UiComponent::Column {
                spacing: Some(6),
                children: rows,
            }],
        });
    }

    actions.push(A2UiComponent::Button {
        action_id: "dismiss".to_string(),
        label: "Dismiss".to_string(),
        style: Some("secondary".to_string()),
        hotkey: None,
    });
    children.push(A2UiComponent::Divider);
    children.push(A2UiComponent::Row {
        spacing: Some(6),
        children: actions,
    });

    let count = sinks.len();
    let surface = A2UiSurface {
        version: A2UI_VERSION,
        surface_id: generate_surface_id("audio"),
        placement: A2UiPlacement::Drawer,
        category: A2UiCategory::QuickControl.as_str().to_string(),
        nonce: generate_nonce(),
        title: "Audio Outputs".to_string(),
        subtitle: Some(format!(
            "{count} output device{}",
            if count == 1 { "" } else { "s" }
        )),
        risk: None,
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children,
        }],
        created_at_ms: now_ms,
        expires_at_ms: None,
    };
    validate_surface(&surface)?;
    Ok(surface)
}

/// Builds a compact Drawer/Glance A2UI v1.1 **Weather / Hardware Status** card
/// (`category = "info_card"`) with KPI `MetricTile`s, optional Battery `ProgressBar`, and `Dismiss`.
pub fn build_weather_status_surface(
    title: &str,
    subtitle: &str,
    tiles: &[MetricTileInput],
    battery_pct: Option<u8>,
) -> Result<A2UiSurface, A2UiError> {
    let now_ms = Utc::now().timestamp_millis();
    let clean_title = sanitize_single_line(title, MAX_SURFACE_TITLE_CHARS);
    let surface_title = if clean_title.is_empty() {
        "Status".to_string()
    } else {
        clean_title
    };
    let clean_subtitle = sanitize_optional_line(Some(subtitle), MAX_SURFACE_SUBTITLE_CHARS);

    let mut children = Vec::new();
    let tile_components: Vec<A2UiComponent> = tiles
        .iter()
        .take(6)
        .filter_map(build_metric_tile_component)
        .collect();
    let has_tiles = !tile_components.is_empty();
    if has_tiles {
        children.push(A2UiComponent::Row {
            spacing: Some(6),
            children: tile_components,
        });
    }

    if let Some(raw_pct) = battery_pct {
        let pct = raw_pct.min(100);
        let tone = if pct <= 15 {
            A2UiTone::Error
        } else if pct <= 35 {
            A2UiTone::Medium
        } else {
            A2UiTone::Success
        };
        children.push(A2UiComponent::ProgressBar {
            label: "Battery".to_string(),
            value: pct,
            value_text: Some(format!("{pct}%")),
            tone: Some(tone),
        });
    }

    if !has_tiles && battery_pct.is_none() {
        children.push(A2UiComponent::Text {
            text: "No status readings available.".to_string(),
            tone: Some("muted".to_string()),
            weight: Some("normal".to_string()),
        });
    }

    children.push(A2UiComponent::Divider);
    children.push(A2UiComponent::Row {
        spacing: Some(6),
        children: vec![A2UiComponent::Button {
            action_id: "dismiss".to_string(),
            label: "Dismiss".to_string(),
            style: Some("secondary".to_string()),
            hotkey: None,
        }],
    });

    let surface = A2UiSurface {
        version: A2UI_VERSION,
        surface_id: generate_surface_id("status"),
        placement: A2UiPlacement::Drawer,
        category: A2UiCategory::InfoCard.as_str().to_string(),
        nonce: generate_nonce(),
        title: surface_title,
        subtitle: clean_subtitle,
        risk: None,
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children,
        }],
        created_at_ms: now_ms,
        expires_at_ms: None,
    };
    validate_surface(&surface)?;
    Ok(surface)
}

/// Builds a Drawer/Glance A2UI v1.1 **Grounded Answer** card (`category = "info_card"`) for
/// `web_search`, `screen_inspect`, and `browser_read_page`, displaying bounded prose paragraphs,
/// source-domain `Badge`s, client-side `CopyButton`, and `Dismiss`.
pub fn build_grounded_answer_surface(
    title: &str,
    subtitle: &str,
    body: &str,
    source_domains: &[String],
    copy_text: &str,
) -> Result<A2UiSurface, A2UiError> {
    let now_ms = Utc::now().timestamp_millis();
    let clean_title = sanitize_single_line(title, MAX_SURFACE_TITLE_CHARS);
    let surface_title = if clean_title.is_empty() {
        "Answer".to_string()
    } else {
        clean_title
    };
    let clean_subtitle = sanitize_optional_line(Some(subtitle), MAX_SURFACE_SUBTITLE_CHARS);

    let mut children = Vec::new();
    let paragraphs = split_bounded_paragraphs(body, MAX_TEXT_CHARS, 3);
    if paragraphs.is_empty() {
        children.push(A2UiComponent::Text {
            text: "No answer text available.".to_string(),
            tone: Some("muted".to_string()),
            weight: Some("normal".to_string()),
        });
    } else {
        for para in paragraphs {
            children.push(A2UiComponent::Text {
                text: para,
                tone: Some("default".to_string()),
                weight: Some("normal".to_string()),
            });
        }
    }

    let mut seen_domains = HashSet::new();
    let domain_badges: Vec<A2UiComponent> = source_domains
        .iter()
        .filter_map(|d| {
            let clean = sanitize_single_line(d, MAX_BADGE_CHARS);
            if clean.is_empty() || !seen_domains.insert(clean.to_ascii_lowercase()) {
                return None;
            }
            Some(A2UiComponent::Badge {
                label: clean,
                tone: Some("accent".to_string()),
            })
        })
        .take(5)
        .collect();
    if !domain_badges.is_empty() {
        children.push(A2UiComponent::Row {
            spacing: Some(6),
            children: domain_badges,
        });
    }

    children.push(A2UiComponent::Divider);
    let mut actions = Vec::new();
    let clean_copy = sanitize_copy_text(copy_text, MAX_COPY_TEXT_BYTES);
    if !clean_copy.is_empty() {
        actions.push(A2UiComponent::CopyButton {
            label: "Copy Answer".to_string(),
            copy_text: clean_copy,
            style: Some(A2UiButtonStyle::Secondary),
        });
    }
    actions.push(A2UiComponent::Button {
        action_id: "dismiss".to_string(),
        label: "Dismiss".to_string(),
        style: Some("secondary".to_string()),
        hotkey: None,
    });
    children.push(A2UiComponent::Row {
        spacing: Some(6),
        children: actions,
    });

    let surface = A2UiSurface {
        version: A2UI_VERSION,
        surface_id: generate_surface_id("answer"),
        placement: A2UiPlacement::Drawer,
        category: A2UiCategory::InfoCard.as_str().to_string(),
        nonce: generate_nonce(),
        title: surface_title,
        subtitle: clean_subtitle,
        risk: None,
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children,
        }],
        created_at_ms: now_ms,
        expires_at_ms: None,
    };
    validate_surface(&surface)?;
    Ok(surface)
}

/// Builds a Drawer/Glance A2UI v1.1 **Code Snippet** card (`category = "info_card"`) featuring a
/// bounded monospace `CodeBlock`, a client-side `CopyButton`, and `Dismiss`.
pub fn build_code_snippet_surface(
    title: &str,
    subtitle: &str,
    code: &str,
) -> Result<A2UiSurface, A2UiError> {
    let now_ms = Utc::now().timestamp_millis();
    let clean_title = sanitize_single_line(title, MAX_SURFACE_TITLE_CHARS);
    let surface_title = if clean_title.is_empty() {
        "Code Snippet".to_string()
    } else {
        clean_title
    };
    let clean_subtitle = sanitize_optional_line(Some(subtitle), MAX_SURFACE_SUBTITLE_CHARS);

    let clean_code = sanitize_code_block_with_suffix(
        code,
        MAX_CODE_BLOCK_CHARS,
        MAX_CODE_BLOCK_LINES,
        "… (snippet truncated)",
    );
    let clean_copy = sanitize_copy_text(code, MAX_COPY_TEXT_BYTES);

    let mut actions = Vec::new();
    if !clean_copy.is_empty() {
        actions.push(A2UiComponent::CopyButton {
            label: "Copy Code".to_string(),
            copy_text: clean_copy,
            style: Some(A2UiButtonStyle::Secondary),
        });
    }
    actions.push(A2UiComponent::Button {
        action_id: "dismiss".to_string(),
        label: "Dismiss".to_string(),
        style: Some("secondary".to_string()),
        hotkey: None,
    });

    let surface = A2UiSurface {
        version: A2UI_VERSION,
        surface_id: generate_surface_id("code"),
        placement: A2UiPlacement::Drawer,
        category: A2UiCategory::InfoCard.as_str().to_string(),
        nonce: generate_nonce(),
        title: surface_title,
        subtitle: clean_subtitle,
        risk: None,
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children: vec![
                A2UiComponent::CodeBlock {
                    text: if clean_code.is_empty() {
                        "(empty snippet)".to_string()
                    } else {
                        clean_code
                    },
                    max_lines: Some(18),
                },
                A2UiComponent::Divider,
                A2UiComponent::Row {
                    spacing: Some(6),
                    children: actions,
                },
            ],
        }],
        created_at_ms: now_ms,
        expires_at_ms: None,
    };
    validate_surface(&surface)?;
    Ok(surface)
}

/// Builds an interactive Drawer/Glance A2UI v1.1 **Personal Memory List** card
/// (`category = "memory"`). Each item (up to 8) gets a `ListRow` + `"forget_0"`..`"forget_7"`
/// button (matching [`memory_list_payload`]), plus `"dismiss"`.
pub fn build_memory_list_surface(items: &[MemorySurfaceRow]) -> Result<A2UiSurface, A2UiError> {
    let now_ms = Utc::now().timestamp_millis();
    let mut children = Vec::new();

    if items.is_empty() {
        children.push(A2UiComponent::Text {
            text: "No personal memories saved yet.".to_string(),
            tone: Some("muted".to_string()),
            weight: Some("normal".to_string()),
        });
    } else {
        for (idx, item) in items.iter().take(8).enumerate() {
            let content = sanitize_single_line(&item.content, MAX_LIST_ROW_LABEL_CHARS);
            let label = if content.is_empty() {
                format!("Memory {}", idx + 1)
            } else {
                content
            };
            let badge = sanitize_optional_line(Some(&item.category), MAX_BADGE_CHARS);
            let sublabel =
                sanitize_optional_line(item.created_label.as_deref(), MAX_LIST_ROW_SUBLABEL_CHARS);

            children.push(A2UiComponent::Card {
                title: None,
                children: vec![
                    A2UiComponent::ListRow {
                        label,
                        sublabel,
                        value: None,
                        badge,
                        tone: Some(A2UiTone::Accent),
                    },
                    A2UiComponent::Button {
                        action_id: format!("forget_{idx}"),
                        label: "Forget".to_string(),
                        style: Some("danger".to_string()),
                        hotkey: None,
                    },
                ],
            });
        }
        if items.len() > 8 {
            children.push(A2UiComponent::Text {
                text: format!("Showing 8 of {} saved memories.", items.len()),
                tone: Some("muted".to_string()),
                weight: Some("normal".to_string()),
            });
        }
    }

    children.push(A2UiComponent::Divider);
    children.push(A2UiComponent::Row {
        spacing: Some(6),
        children: vec![A2UiComponent::Button {
            action_id: "dismiss".to_string(),
            label: "Dismiss".to_string(),
            style: Some("secondary".to_string()),
            hotkey: None,
        }],
    });

    let count = items.len();
    let surface = A2UiSurface {
        version: A2UI_VERSION,
        surface_id: generate_surface_id("memory"),
        placement: A2UiPlacement::Drawer,
        category: A2UiCategory::Memory.as_str().to_string(),
        nonce: generate_nonce(),
        title: "Personal Memories".to_string(),
        subtitle: Some(format!(
            "{count} saved memor{}",
            if count == 1 { "y" } else { "ies" }
        )),
        risk: None,
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children,
        }],
        created_at_ms: now_ms,
        expires_at_ms: None,
    };
    validate_surface(&surface)?;
    Ok(surface)
}

/// Builds an interactive Drawer/Glance A2UI v1.1 **Active Timers** card (`category = "timer"`).
/// Each active timer (up to 8) gets a `ProgressBar` + `"cancel_0"`..`"cancel_7"` button
/// (matching [`timer_list_payload`]), plus `"dismiss"`.
pub fn build_timers_surface(timers: &[TimerSurfaceRow]) -> Result<A2UiSurface, A2UiError> {
    let now_ms = Utc::now().timestamp_millis();
    let mut children = Vec::new();

    if timers.is_empty() {
        children.push(A2UiComponent::Text {
            text: "No active countdown timers.".to_string(),
            tone: Some("muted".to_string()),
            weight: Some("normal".to_string()),
        });
    } else {
        for (idx, timer) in timers.iter().take(8).enumerate() {
            let clean_label = sanitize_single_line(&timer.label, MAX_PROGRESS_LABEL_CHARS);
            let label = if clean_label.is_empty() {
                format!("Timer {}", idx + 1)
            } else {
                clean_label
            };
            let pct = timer.progress_pct.min(100);
            let clean_remaining =
                sanitize_single_line(&timer.remaining_text, MAX_PROGRESS_VALUE_TEXT_CHARS);
            let value_text = if clean_remaining.is_empty() {
                format!("{pct}%")
            } else {
                clean_remaining
            };
            let tone = if pct >= 85 {
                A2UiTone::Medium
            } else {
                A2UiTone::Accent
            };

            let mut row_items = Vec::new();
            if let Some(total) = sanitize_optional_line(timer.total_text.as_deref(), MAX_TEXT_CHARS)
            {
                row_items.push(A2UiComponent::Text {
                    text: total,
                    tone: Some("muted".to_string()),
                    weight: Some("normal".to_string()),
                });
            }
            row_items.push(A2UiComponent::Button {
                action_id: format!("cancel_{idx}"),
                label: "Cancel".to_string(),
                style: Some("danger".to_string()),
                hotkey: None,
            });

            children.push(A2UiComponent::Card {
                title: None,
                children: vec![
                    A2UiComponent::ProgressBar {
                        label,
                        value: pct,
                        value_text: Some(value_text),
                        tone: Some(tone),
                    },
                    A2UiComponent::Row {
                        spacing: Some(6),
                        children: row_items,
                    },
                ],
            });
        }
        if timers.len() > 8 {
            children.push(A2UiComponent::Text {
                text: format!("Showing 8 of {} active timers.", timers.len()),
                tone: Some("muted".to_string()),
                weight: Some("normal".to_string()),
            });
        }
    }

    children.push(A2UiComponent::Divider);
    children.push(A2UiComponent::Row {
        spacing: Some(6),
        children: vec![A2UiComponent::Button {
            action_id: "dismiss".to_string(),
            label: "Dismiss".to_string(),
            style: Some("secondary".to_string()),
            hotkey: None,
        }],
    });

    let count = timers.len();
    let surface = A2UiSurface {
        version: A2UI_VERSION,
        surface_id: generate_surface_id("timers"),
        placement: A2UiPlacement::Drawer,
        category: A2UiCategory::Timer.as_str().to_string(),
        nonce: generate_nonce(),
        title: "Active Timers".to_string(),
        subtitle: Some(format!(
            "{count} active timer{}",
            if count == 1 { "" } else { "s" }
        )),
        risk: None,
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children,
        }],
        created_at_ms: now_ms,
        expires_at_ms: None,
    };
    validate_surface(&surface)?;
    Ok(surface)
}

fn file_kind_badge_tone(kind: &str) -> &'static str {
    match kind.to_ascii_lowercase().as_str() {
        "document" | "pdf" | "markdown" | "text" => "accent",
        "video" | "audio" => "medium",
        "image" => "success",
        "archive" => "muted",
        _ => "default",
    }
}

/// Builds an interactive Drawer/Glance A2UI v1.1 **File Results** card (`category = "quick_control"`).
///
/// - Displays at most 5 hits (`items.len().min(5)`) with `expires_at_ms = None` so the card stays
///   accessible in `drawer_surfaces` while its transient Glance Card auto-expires after
///   `A2UI_FILE_RESULTS_TTL_MS` (20s) via [`SurfacePayload::default_glance_ttl_ms`].
/// - Single hit: detail card with kind `badge`, `File` / `Folder` / `Size` / `Modified` `key_value`
///   rows, optional sanitized muted snippet `text`, and `open_0` / optional `preview_0` / `reveal_0`
///   / client-side `Copy Path` / `dismiss`.
/// - 2..=5 hits: compact numbered `list_row` list with per-item `open_N` / optional `preview_N` /
///   `reveal_N` action rows plus `#1` `Copy Path` and `dismiss`, strictly bounded well within
///   `A2UI_MAX_COMPONENTS = 64` and `A2UI_MAX_DEPTH = 6`.
/// - Never renders raw canonical `item.path` in surface components (uses `display_path` / `parent_display`).
pub fn build_file_results_surface(
    query: &str,
    items: &[FileResultCardItem],
    nonce: &str,
) -> Result<A2UiSurface, A2UiError> {
    build_file_results_surface_with_total(query, items, items.len(), nonce)
}

/// Variant of [`build_file_results_surface`] accepting the untruncated `total_count` of local
/// matches so cards displaying the top `<= 5` items accurately report `"Showing top 5 of N local matches"`
/// even when the caller already sliced `items` to the 5 visible card entries.
pub fn build_file_results_surface_with_total(
    query: &str,
    items: &[FileResultCardItem],
    total_count: usize,
    nonce: &str,
) -> Result<A2UiSurface, A2UiError> {
    let now_ms = Utc::now().timestamp_millis();
    let clean_query = sanitize_single_line(query, 64);
    let max_visible = crate::tool_policy::MAX_VISIBLE_FILE_RESULTS_CARD_ITEMS;
    let displayed = &items[..items.len().min(max_visible)];
    let effective_total = total_count.max(items.len());

    let mut children = Vec::new();
    let (title, subtitle) = if displayed.is_empty() {
        children.push(A2UiComponent::Text {
            text: "No local files matched that query.".to_string(),
            tone: Some("muted".to_string()),
            weight: Some("normal".to_string()),
        });
        children.push(A2UiComponent::Divider);
        children.push(A2UiComponent::Row {
            spacing: Some(6),
            children: vec![A2UiComponent::Button {
                action_id: "dismiss".to_string(),
                label: "Dismiss".to_string(),
                style: Some("ghost".to_string()),
                hotkey: None,
            }],
        });

        let title = if clean_query.is_empty() {
            "File Search".to_string()
        } else {
            sanitize_single_line(&format!("Files: {clean_query}"), MAX_SURFACE_TITLE_CHARS)
        };
        (title, Some("No matching files found".to_string()))
    } else if displayed.len() == 1 {
        let item = &displayed[0];
        let name_clean = sanitize_single_line(&item.name, MAX_KV_VALUE_CHARS);
        let name_display = if name_clean.is_empty() {
            "(unnamed file)".to_string()
        } else {
            name_clean
        };
        let folder_clean = sanitize_single_line(&item.parent_display, MAX_KV_VALUE_CHARS);
        let folder_display = if folder_clean.is_empty() {
            "~".to_string()
        } else {
            folder_clean
        };
        let size_clean = sanitize_single_line(&item.size_label, MAX_KV_VALUE_CHARS);
        let size_display = if size_clean.is_empty() {
            "—".to_string()
        } else {
            size_clean
        };
        let mod_clean = sanitize_single_line(&item.modified_label, MAX_KV_VALUE_CHARS);
        let mod_display = if mod_clean.is_empty() {
            "—".to_string()
        } else {
            mod_clean
        };
        let kind_clean = sanitize_single_line(&item.kind, MAX_BADGE_CHARS);
        let kind_badge = if kind_clean.is_empty() {
            "file".to_string()
        } else {
            kind_clean
        };

        children.push(A2UiComponent::Row {
            spacing: Some(6),
            children: vec![A2UiComponent::Badge {
                label: kind_badge.clone(),
                tone: Some(file_kind_badge_tone(&kind_badge).to_string()),
            }],
        });

        children.push(A2UiComponent::Card {
            title: None,
            children: vec![A2UiComponent::Column {
                spacing: Some(4),
                children: vec![
                    A2UiComponent::KeyValue {
                        key: "File".to_string(),
                        value: name_display.clone(),
                    },
                    A2UiComponent::KeyValue {
                        key: "Folder".to_string(),
                        value: folder_display,
                    },
                    A2UiComponent::KeyValue {
                        key: "Size".to_string(),
                        value: size_display,
                    },
                    A2UiComponent::KeyValue {
                        key: "Modified".to_string(),
                        value: mod_display,
                    },
                ],
            }],
        });

        if let Some(clean_snippet) = sanitize_optional_line(item.snippet.as_deref(), MAX_TEXT_CHARS)
        {
            children.push(A2UiComponent::Text {
                text: clean_snippet,
                tone: Some("muted".to_string()),
                weight: Some("normal".to_string()),
            });
        }

        children.push(A2UiComponent::Divider);
        let mut actions = vec![A2UiComponent::Button {
            action_id: "open_0".to_string(),
            label: "Open".to_string(),
            style: Some("primary".to_string()),
            hotkey: None,
        }];
        if item.previewable {
            actions.push(A2UiComponent::Button {
                action_id: "preview_0".to_string(),
                label: "Preview".to_string(),
                style: Some("secondary".to_string()),
                hotkey: None,
            });
        }
        actions.push(A2UiComponent::Button {
            action_id: "reveal_0".to_string(),
            label: "Reveal".to_string(),
            style: Some("secondary".to_string()),
            hotkey: None,
        });
        let copy_path = sanitize_copy_text(&item.display_path, MAX_COPY_TEXT_BYTES);
        if !copy_path.trim().is_empty() {
            actions.push(A2UiComponent::CopyButton {
                label: "Copy Path".to_string(),
                copy_text: copy_path,
                style: Some(A2UiButtonStyle::Ghost),
            });
        }
        actions.push(A2UiComponent::Button {
            action_id: "dismiss".to_string(),
            label: "Dismiss".to_string(),
            style: Some("ghost".to_string()),
            hotkey: None,
        });
        children.push(A2UiComponent::Row {
            spacing: Some(6),
            children: actions,
        });

        let title = sanitize_single_line(&name_display, MAX_SURFACE_TITLE_CHARS);
        let subtitle = if effective_total > 1 {
            Some(format!("Showing top 1 of {effective_total} local matches"))
        } else if clean_query.is_empty() {
            Some("1 local match".to_string())
        } else {
            Some(sanitize_single_line(
                &format!("Match for \"{clean_query}\""),
                MAX_SURFACE_SUBTITLE_CHARS,
            ))
        };
        (title, subtitle)
    } else {
        for (idx, item) in displayed.iter().enumerate() {
            let num = idx + 1;
            let raw_name = sanitize_single_line(&item.name, MAX_LIST_ROW_LABEL_CHARS);
            let item_name = if raw_name.is_empty() {
                format!("File #{num}")
            } else {
                raw_name
            };
            let label =
                sanitize_single_line(&format!("#{num} {item_name}"), MAX_LIST_ROW_LABEL_CHARS);

            let mut sub_parts = Vec::new();
            if let Some(parent) = sanitize_optional_line(Some(&item.parent_display), 96) {
                sub_parts.push(parent);
            }
            if let Some(size) = sanitize_optional_line(Some(&item.size_label), 32) {
                sub_parts.push(size);
            }
            if let Some(modified) = sanitize_optional_line(Some(&item.modified_label), 32) {
                sub_parts.push(modified);
            }
            let sublabel = if sub_parts.is_empty() {
                None
            } else {
                Some(sanitize_single_line(
                    &sub_parts.join(" · "),
                    MAX_LIST_ROW_SUBLABEL_CHARS,
                ))
            };
            let value = sanitize_optional_line(Some(&item.kind), MAX_LIST_ROW_VALUE_CHARS);

            let mut row_actions = vec![A2UiComponent::Button {
                action_id: format!("open_{idx}"),
                label: format!("Open #{num}"),
                style: Some(if idx == 0 {
                    "primary".to_string()
                } else {
                    "secondary".to_string()
                }),
                hotkey: None,
            }];
            if item.previewable {
                row_actions.push(A2UiComponent::Button {
                    action_id: format!("preview_{idx}"),
                    label: "Preview".to_string(),
                    style: Some("secondary".to_string()),
                    hotkey: None,
                });
            }
            row_actions.push(A2UiComponent::Button {
                action_id: format!("reveal_{idx}"),
                label: "Reveal".to_string(),
                style: Some("secondary".to_string()),
                hotkey: None,
            });

            children.push(A2UiComponent::Card {
                title: None,
                children: vec![
                    A2UiComponent::ListRow {
                        label,
                        sublabel,
                        value,
                        badge: None,
                        tone: Some(if idx == 0 {
                            A2UiTone::Accent
                        } else {
                            A2UiTone::Default
                        }),
                    },
                    A2UiComponent::Row {
                        spacing: Some(6),
                        children: row_actions,
                    },
                ],
            });
        }

        children.push(A2UiComponent::Divider);
        let mut footer_actions = Vec::new();
        let top_copy_path = sanitize_copy_text(&displayed[0].display_path, MAX_COPY_TEXT_BYTES);
        if !top_copy_path.trim().is_empty() {
            footer_actions.push(A2UiComponent::CopyButton {
                label: "Copy Path".to_string(),
                copy_text: top_copy_path,
                style: Some(A2UiButtonStyle::Ghost),
            });
        }
        footer_actions.push(A2UiComponent::Button {
            action_id: "dismiss".to_string(),
            label: "Dismiss".to_string(),
            style: Some("ghost".to_string()),
            hotkey: None,
        });
        children.push(A2UiComponent::Row {
            spacing: Some(6),
            children: footer_actions,
        });

        let title = if clean_query.is_empty() {
            "Matching Files".to_string()
        } else {
            sanitize_single_line(&format!("Files: {clean_query}"), MAX_SURFACE_TITLE_CHARS)
        };
        let subtitle = if effective_total > displayed.len() {
            Some(format!(
                "Showing top {} of {} local matches",
                displayed.len(),
                effective_total
            ))
        } else {
            Some(format!("{} local matches", displayed.len()))
        };
        (title, subtitle)
    };

    let surface = A2UiSurface {
        version: A2UI_VERSION,
        surface_id: generate_surface_id("file_results"),
        placement: A2UiPlacement::Drawer,
        category: A2UiCategory::QuickControl.as_str().to_string(),
        nonce: nonce.to_string(),
        title,
        subtitle,
        risk: Some("low".to_string()),
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children,
        }],
        created_at_ms: now_ms,
        expires_at_ms: None,
    };
    validate_surface(&surface)?;
    Ok(surface)
}

/// Builds a Drawer A2UI v1.1 **File Preview** card (`category = "info_card"`, `risk = "low"`)
/// showing a safely bounded read-only text preview with `open_editor`, client-side `Copy Text`,
/// `reveal`, and `dismiss`.
pub fn build_file_preview_surface(
    name: &str,
    display_path: &str,
    kind_badge: &str,
    content: &str,
    truncated: bool,
    nonce: &str,
) -> Result<A2UiSurface, A2UiError> {
    let now_ms = Utc::now().timestamp_millis();
    let clean_name = sanitize_single_line(name, MAX_SURFACE_TITLE_CHARS);
    let title = if clean_name.is_empty() {
        "File Preview".to_string()
    } else {
        clean_name
    };
    let clean_path = sanitize_single_line(display_path, MAX_KV_VALUE_CHARS);
    let path_value = if clean_path.is_empty() {
        "(unknown path)".to_string()
    } else {
        clean_path
    };
    let clean_badge = sanitize_single_line(kind_badge, MAX_BADGE_CHARS);
    let badge_label = if clean_badge.is_empty() {
        "text".to_string()
    } else {
        clean_badge
    };

    let normalized_for_check = content.replace("\r\n", "\n").replace('\r', "\n");
    let exceeded_bounds = normalized_for_check.split('\n').count() > MAX_CODE_BLOCK_LINES
        || content.chars().count() > MAX_CODE_BLOCK_CHARS;
    let is_truncated = truncated || exceeded_bounds;

    let clean_code = sanitize_code_block_with_suffix(
        content,
        MAX_CODE_BLOCK_CHARS,
        MAX_CODE_BLOCK_LINES,
        "… (preview truncated)",
    );
    let content_bounded = sanitize_copy_text(content, MAX_COPY_TEXT_BYTES);

    let mut children = vec![
        A2UiComponent::Row {
            spacing: Some(6),
            children: vec![A2UiComponent::Badge {
                label: badge_label.clone(),
                tone: Some(file_kind_badge_tone(&badge_label).to_string()),
            }],
        },
        A2UiComponent::KeyValue {
            key: "Path".to_string(),
            value: path_value,
        },
        A2UiComponent::CodeBlock {
            text: if clean_code.is_empty() {
                "(empty file)".to_string()
            } else {
                clean_code
            },
            max_lines: Some(24),
        },
    ];

    if is_truncated {
        children.push(A2UiComponent::Text {
            text: "Preview truncated — open in editor for full file".to_string(),
            tone: Some("muted".to_string()),
            weight: Some("normal".to_string()),
        });
    }

    let mut actions = vec![A2UiComponent::Button {
        action_id: "open_editor".to_string(),
        label: "Open in Editor".to_string(),
        style: Some("primary".to_string()),
        hotkey: None,
    }];
    if !content_bounded.trim().is_empty() {
        actions.push(A2UiComponent::CopyButton {
            label: "Copy Text".to_string(),
            copy_text: content_bounded,
            style: Some(A2UiButtonStyle::Secondary),
        });
    }
    actions.push(A2UiComponent::Button {
        action_id: "reveal".to_string(),
        label: "Reveal".to_string(),
        style: Some("secondary".to_string()),
        hotkey: None,
    });
    actions.push(A2UiComponent::Button {
        action_id: "dismiss".to_string(),
        label: "Dismiss".to_string(),
        style: Some("ghost".to_string()),
        hotkey: None,
    });

    children.push(A2UiComponent::Divider);
    children.push(A2UiComponent::Row {
        spacing: Some(6),
        children: actions,
    });

    let surface = A2UiSurface {
        version: A2UI_VERSION,
        surface_id: generate_surface_id("file_preview"),
        placement: A2UiPlacement::Drawer,
        category: A2UiCategory::InfoCard.as_str().to_string(),
        nonce: nonce.to_string(),
        title,
        subtitle: Some("Read-only file preview".to_string()),
        risk: Some("low".to_string()),
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children,
        }],
        created_at_ms: now_ms,
        expires_at_ms: None,
    };
    validate_surface(&surface)?;
    Ok(surface)
}

/// Builds a Drawer/Glance A2UI v1.1 **File Index Status** card (`category = "info_card"`,
/// `risk = "low"`, `expires_at_ms = None`, Glance TTL 12s) showing aggregate index progress,
/// KPI counts, database/watch health, per-root item totals (ZERO filenames), and interactive
/// `Reindex Now` (`"reindex"`) + `Dismiss` (`"dismiss"`) buttons.
pub fn build_file_index_status_surface(
    input: &FileIndexStatusCardInput,
    nonce: &str,
) -> Result<A2UiSurface, A2UiError> {
    let now_ms = Utc::now().timestamp_millis();
    let state_norm = match input.state.trim().to_ascii_lowercase().as_str() {
        "ready" => "ready",
        "scanning" => "scanning",
        _ => "idle",
    };

    let clamped_done = input.roots_done.min(input.roots_total);
    let (badge_label, badge_tone, progress_tone) = match state_norm {
        "ready" => ("Ready".to_string(), "success", A2UiTone::Success),
        "scanning" => {
            let label = if input.roots_total > 0 {
                sanitize_single_line(
                    &format!("Indexing {clamped_done}/{}", input.roots_total),
                    MAX_BADGE_CHARS,
                )
            } else {
                "Indexing…".to_string()
            };
            (label, "accent", A2UiTone::Accent)
        }
        _ => ("Idle".to_string(), "muted", A2UiTone::Muted),
    };

    let coverage_pct: u8 = clamped_done
        .saturating_mul(100)
        .checked_div(input.roots_total)
        .map_or(if state_norm == "ready" { 100 } else { 0 }, |pct| {
            pct.min(100) as u8
        });
    let folder_word = if input.roots_total == 1 {
        "folder"
    } else {
        "folders"
    };
    let coverage_value_text = sanitize_single_line(
        &format!("{clamped_done}/{} {folder_word}", input.roots_total),
        MAX_PROGRESS_VALUE_TEXT_CHARS,
    );

    let db_size_clean = sanitize_single_line(&input.db_size_label, MAX_KV_VALUE_CHARS);
    let db_size_display = if db_size_clean.is_empty() {
        "—".to_string()
    } else {
        db_size_clean
    };
    let last_scan_clean = sanitize_single_line(&input.last_scan_label, MAX_KV_VALUE_CHARS);
    let last_scan_display = if last_scan_clean.is_empty() {
        "—".to_string()
    } else {
        last_scan_clean
    };

    let mut children = vec![
        // 1. Status badge
        A2UiComponent::Row {
            spacing: Some(6),
            children: vec![A2UiComponent::Badge {
                label: badge_label,
                tone: Some(badge_tone.to_string()),
            }],
        },
        // 2. Index coverage progress bar
        A2UiComponent::ProgressBar {
            label: "Index Coverage".to_string(),
            value: coverage_pct,
            value_text: Some(coverage_value_text),
            tone: Some(progress_tone),
        },
        // 3. 2x2 KPI metric_tile grid
        A2UiComponent::Row {
            spacing: Some(6),
            children: vec![
                A2UiComponent::MetricTile {
                    label: "Files".to_string(),
                    value: input.total_files.to_string(),
                    sublabel: None,
                    tone: Some(A2UiTone::Accent),
                },
                A2UiComponent::MetricTile {
                    label: "Folders".to_string(),
                    value: input.total_folders.to_string(),
                    sublabel: None,
                    tone: Some(A2UiTone::Default),
                },
            ],
        },
        A2UiComponent::Row {
            spacing: Some(6),
            children: vec![
                A2UiComponent::MetricTile {
                    label: "Doc Snippets".to_string(),
                    value: input.total_snippets.to_string(),
                    sublabel: None,
                    tone: Some(A2UiTone::Default),
                },
                A2UiComponent::MetricTile {
                    label: "Live Watches".to_string(),
                    value: input.watched_dirs.to_string(),
                    sublabel: (input.degraded_dirs > 0).then(|| {
                        sanitize_single_line(
                            &format!("{} degraded", input.degraded_dirs),
                            MAX_METRIC_SUBLABEL_CHARS,
                        )
                    }),
                    tone: Some(if input.degraded_dirs > 0 {
                        A2UiTone::Medium
                    } else {
                        A2UiTone::Success
                    }),
                },
            ],
        },
    ];

    // 4. Key-value summary (Database + Last Scan + optional Degraded warning)
    let mut kv_rows = vec![
        A2UiComponent::KeyValue {
            key: "Database".to_string(),
            value: db_size_display,
        },
        A2UiComponent::KeyValue {
            key: "Last Scan".to_string(),
            value: last_scan_display,
        },
    ];
    if input.degraded_dirs > 0 {
        let dir_word = if input.degraded_dirs == 1 {
            "directory"
        } else {
            "directories"
        };
        kv_rows.push(A2UiComponent::KeyValue {
            key: "Degraded".to_string(),
            value: sanitize_single_line(
                &format!("{} watched {dir_word} degraded", input.degraded_dirs),
                MAX_KV_VALUE_CHARS,
            ),
        });
    }
    children.push(A2UiComponent::Card {
        title: None,
        children: vec![A2UiComponent::Column {
            spacing: Some(4),
            children: kv_rows,
        }],
    });

    // 5. Per-root aggregate item counts (up to 6 roots, ZERO filenames)
    let root_rows: Vec<A2UiComponent> = input
        .per_root_counts
        .iter()
        .take(6)
        .filter_map(|(root_label, count)| {
            let clean_root = sanitize_single_line(root_label, MAX_LIST_ROW_LABEL_CHARS);
            if clean_root.is_empty() {
                return None;
            }
            let item_word = if *count == 1 { "item" } else { "items" };
            Some(A2UiComponent::ListRow {
                label: clean_root,
                sublabel: None,
                value: Some(format!("{count} {item_word}")),
                badge: None,
                tone: Some(A2UiTone::Default),
            })
        })
        .collect();
    if !root_rows.is_empty() {
        children.push(A2UiComponent::Card {
            title: Some("Indexed Folders".to_string()),
            children: vec![A2UiComponent::Column {
                spacing: Some(4),
                children: root_rows,
            }],
        });
    }

    // 6. Action row: Reindex Now (primary) + Dismiss (ghost)
    children.push(A2UiComponent::Divider);
    children.push(A2UiComponent::Row {
        spacing: Some(6),
        children: vec![
            A2UiComponent::Button {
                action_id: "reindex".to_string(),
                label: "Reindex Now".to_string(),
                style: Some("primary".to_string()),
                hotkey: None,
            },
            A2UiComponent::Button {
                action_id: "dismiss".to_string(),
                label: "Dismiss".to_string(),
                style: Some("ghost".to_string()),
                hotkey: None,
            },
        ],
    });

    let subtitle = match state_norm {
        "scanning" => {
            if input.roots_total > 0 {
                Some(sanitize_single_line(
                    &format!(
                        "Indexing {clamped_done}/{} {folder_word}…",
                        input.roots_total
                    ),
                    MAX_SURFACE_SUBTITLE_CHARS,
                ))
            } else {
                Some("Scanning local folders…".to_string())
            }
        }
        "ready" => {
            let total_items = input.total_files.saturating_add(input.total_folders);
            let item_word = if total_items == 1 { "item" } else { "items" };
            Some(sanitize_single_line(
                &format!("{total_items} {item_word} · {} watched", input.watched_dirs),
                MAX_SURFACE_SUBTITLE_CHARS,
            ))
        }
        _ => Some("Local file index idle".to_string()),
    };

    let surface = A2UiSurface {
        version: A2UI_VERSION,
        surface_id: generate_surface_id("file_index"),
        placement: A2UiPlacement::Drawer,
        category: A2UiCategory::InfoCard.as_str().to_string(),
        nonce: nonce.to_string(),
        title: "Local File Index".to_string(),
        subtitle,
        risk: Some("low".to_string()),
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children,
        }],
        created_at_ms: now_ms,
        expires_at_ms: None,
    };
    validate_surface(&surface)?;
    Ok(surface)
}

#[cfg(test)]
mod tests {
    #[test]
    fn post_review_preserves_lines_and_rejects_misleading_payloads() {
        let mut post = crate::types::PostReview {
            account: "@river_demo".into(),
            audience: Some("Everyone".into()),
            text: "Hello 👋\n\nA link <https://example.org>".into(),
        };
        let card = build_post_review_surface(&post, true, 100);
        let buttons = validate_surface(&card).unwrap();
        assert!(buttons.contains("approve_browser"));
        let registry = SurfaceRegistry::default();
        registry
            .register_at(
                card.clone(),
                SurfacePayload::BrowserActionApproval {
                    pending_id: "review".into(),
                    tab_id: 1,
                    origin: "https://x.com".into(),
                    action_summary: "Publish".into(),
                    risk_reason: "Public post".into(),
                },
                None,
                100,
            )
            .unwrap();
        assert!(!registry.end_post_voice_review(&card.surface_id, "wrong"));
        assert!(registry.end_post_voice_review(&card.surface_id, &card.nonce));
        assert!(!registry.end_post_voice_review(&card.surface_id, &card.nonce));
        let updated = registry.snapshot_at(101).0.unwrap();
        assert!(updated
            .subtitle
            .as_ref()
            .unwrap()
            .contains("Voice review ended"));
        assert_eq!(updated.nonce, card.nonce);
        assert_eq!(updated.components, card.components);
        let wire = serde_json::to_value(card).unwrap();
        assert_eq!(
            wire["components"][0]["children"][2]["children"][0]["text"],
            post.text
        );
        post.text = "📣".repeat(1024);
        let long = build_post_review_surface(&post, false, 0);
        validate_surface(&long).unwrap();
        let wire = serde_json::to_value(long).unwrap();
        let reconstructed = wire["components"][0]["children"][2]["children"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["text"].as_str().unwrap())
            .collect::<String>();
        assert_eq!(reconstructed, post.text);
        for invalid in ["a\rdenied", "hello\u{202e}txt"] {
            post.text = invalid.to_owned();
            assert!(validate_surface(&build_post_review_surface(&post, false, 0)).is_err());
        }
    }

    use super::*;
    use crate::types::JobMode;
    use std::path::PathBuf;

    #[test]
    fn trusted_builders_produce_valid_surfaces_and_unique_nonces() {
        let now = 1_700_000_000_000;
        let approval = build_execute_approval_surface(
            "Fix failing tests in ~/Work/orca\nwith \x07control\u{202E}chars",
            "~/Work/orca",
            "agy",
            JobEffort::Medium,
            ApprovalAccess {
                isolation: ApprovalIsolation::GitWorktree,
                sandbox: crate::types::WorkerSandboxMode::Bwrap,
            },
            now,
        );
        let actions = validate_surface(&approval).expect("approval surface must validate");
        assert!(actions.contains("approve_execute"));
        assert!(actions.contains("run_plan_only"));
        assert!(actions.contains("deny"));
        assert_eq!(approval.placement, A2UiPlacement::Overlay);
        assert_eq!(approval.category, "approval");
        assert_eq!(approval.risk.as_deref(), Some("medium"));
        assert_eq!(approval.expires_at_ms, Some(now + A2UI_APPROVAL_TTL_MS));

        let unconfined = ApprovalAccess {
            isolation: ApprovalIsolation::GitWorktree,
            sandbox: crate::types::WorkerSandboxMode::Off,
        };
        for surface in [
            build_execute_approval_surface(
                "Tests",
                "~/Work",
                "agy",
                JobEffort::Low,
                unconfined,
                now,
            ),
            build_execute_followup_approval_surface(
                "job-1", "Tests", "More", "~/Work", "agy", unconfined, now,
            ),
        ] {
            validate_surface(&surface).unwrap();
            assert_eq!(surface.risk.as_deref(), Some("high"));
            let json = serde_json::to_string(&surface).unwrap();
            assert!(json.contains("No OS sandbox"));
            assert!(json.contains("charges"));
            assert!(!json.contains("read-only"));
            assert!(!json.contains("sandboxed"));
        }
        let unborn_approval = build_execute_approval_surface(
            "Init README",
            "~/Work/newrepo",
            "claude",
            JobEffort::Low,
            ApprovalAccess {
                isolation: ApprovalIsolation::DirectUnbornRepo,
                sandbox: crate::types::WorkerSandboxMode::Bwrap,
            },
            now,
        );
        validate_surface(&unborn_approval).expect("unborn approval must validate");
        assert_eq!(unborn_approval.risk.as_deref(), Some("high"));
        assert!(serde_json::to_string(&unborn_approval)
            .unwrap()
            .contains("unborn repo"));

        let followup_approval = build_execute_followup_approval_surface(
            "job-12345678",
            "Fix tests",
            "Also run clippy",
            "~/Work/orca",
            "agy",
            ApprovalAccess {
                isolation: ApprovalIsolation::GitWorktree,
                sandbox: crate::types::WorkerSandboxMode::Bwrap,
            },
            now,
        );
        let fu_actions =
            validate_surface(&followup_approval).expect("followup approval must validate");
        assert!(fu_actions.contains("approve_execute"));
        assert!(fu_actions.contains("deny"));
        assert!(!fu_actions.contains("run_plan_only"));

        let browser_approval = build_browser_approval_surface(
            "https://shop.example.com",
            "Click 'Buy Now'\x07\u{202E}",
            "Payment/checkout form detected",
            now,
        );
        let br_actions =
            validate_surface(&browser_approval).expect("browser approval surface must validate");
        assert!(br_actions.contains("approve_browser"));
        assert!(br_actions.contains("deny"));
        assert_eq!(browser_approval.placement, A2UiPlacement::Overlay);
        assert_eq!(browser_approval.category, "approval");
        assert_eq!(browser_approval.risk.as_deref(), Some("high"));
        assert_eq!(
            browser_approval.expires_at_ms,
            Some(now + A2UI_APPROVAL_TTL_MS)
        );
        let br_json = serde_json::to_string(&browser_approval).unwrap();
        assert!(br_json.contains("Origin"));
        assert!(br_json.contains("Action"));
        assert!(br_json.contains("Why approval is required"));
        assert!(!br_json.contains('\u{202E}'));

        let diff = build_job_diff_surface(
            "job-12345678",
            "Update README",
            "claude",
            "1 file changed, 3 insertions(+)",
            Some("--- a/README.md\n+++ b/README.md\n@@ -1 +1 @@\n+hello\x07\u{202E}"),
            None,
            now,
        );
        let diff_actions = validate_surface(&diff).expect("job diff surface must validate");
        assert!(diff_actions.contains("apply_changes"));
        assert!(diff_actions.contains("refresh_review"));
        assert!(diff_actions.contains("open_terminal"));
        assert!(diff_actions.contains("discard_worktree"));
        assert!(diff_actions.contains("dismiss"));
        assert_eq!(diff.placement, A2UiPlacement::Drawer);
        let stale = build_job_diff_surface("job-1", "Test", "agy", "1 change", None, None, now);
        let actions = validate_surface(&stale).unwrap();
        assert!(actions.contains("refresh_review"));
        assert!(!actions.contains("apply_changes"));
        assert!(!actions.contains("discard_worktree"));

        let crash =
            build_crash_triage_surface(4242, "demo-app", "/usr/bin/demo-app", "SIGSEGV", now);
        let crash_actions = validate_surface(&crash).expect("crash surface must validate");
        assert!(crash_actions.contains("diagnose_crash"));
        assert!(crash_actions.contains("dismiss"));
        assert_eq!(crash.placement, A2UiPlacement::Drawer);

        // Nonces are distinct 32-char lowercase hex tokens.
        assert!(is_valid_nonce(&approval.nonce));
        assert!(is_valid_nonce(&diff.nonce));
        assert!(is_valid_nonce(&crash.nonce));
        assert_ne!(approval.nonce, diff.nonce);
        assert_ne!(diff.nonce, crash.nonce);
    }

    #[test]
    fn validator_rejects_depth_overflow_component_limit_bad_ids_and_duplicate_actions() {
        // Nest 7 columns (> A2UI_MAX_DEPTH = 6).
        let mut deep = A2UiComponent::Divider;
        for _ in 0..7 {
            deep = A2UiComponent::Column {
                spacing: None,
                children: vec![deep],
            };
        }
        let mut s = build_crash_triage_surface(1, "app", "/bin/app", "SIGABRT", 1000);
        s.components = vec![deep];
        assert!(matches!(
            validate_surface(&s),
            Err(A2UiError::DepthExceeded { max: 6 })
        ));

        // 64 components (== A2UI_MAX_COMPONENTS) passes; 65 components (> 64) fails.
        let mut s_exact = build_crash_triage_surface(1, "app", "/bin/app", "SIGABRT", 1000);
        s_exact.components = vec![A2UiComponent::Column {
            spacing: None,
            children: (0..63).map(|_| A2UiComponent::Divider).collect(),
        }];
        validate_surface(&s_exact).expect("64 components must validate");

        let mut s_many = build_crash_triage_surface(1, "app", "/bin/app", "SIGABRT", 1000);
        s_many.components = vec![A2UiComponent::Column {
            spacing: None,
            children: (0..64).map(|_| A2UiComponent::Divider).collect(),
        }];
        assert!(matches!(
            validate_surface(&s_many),
            Err(A2UiError::ComponentLimitExceeded { max: 64 })
        ));

        // Invalid surface_id (leading dash / uppercase / shell chars).
        let mut bad_id = build_crash_triage_surface(1, "app", "/bin/app", "SIGABRT", 1000);
        bad_id.surface_id = "-leading-dash".to_string();
        assert!(matches!(
            validate_surface(&bad_id),
            Err(A2UiError::InvalidId {
                field: "surface_id",
                ..
            })
        ));
        bad_id.surface_id = "UpperCase".to_string();
        assert!(matches!(
            validate_surface(&bad_id),
            Err(A2UiError::InvalidId {
                field: "surface_id",
                ..
            })
        ));

        // Invalid nonce.
        let mut bad_nonce = build_crash_triage_surface(1, "app", "/bin/app", "SIGABRT", 1000);
        bad_nonce.nonce = "not-a-valid-nonce".to_string();
        assert_eq!(validate_surface(&bad_nonce), Err(A2UiError::InvalidNonce));

        // Duplicate action_id.
        let mut dup_act = build_crash_triage_surface(1, "app", "/bin/app", "SIGABRT", 1000);
        dup_act.components = vec![A2UiComponent::Row {
            spacing: None,
            children: vec![
                A2UiComponent::Button {
                    action_id: "same_act".to_string(),
                    label: "One".to_string(),
                    style: None,
                    hotkey: None,
                },
                A2UiComponent::Button {
                    action_id: "same_act".to_string(),
                    label: "Two".to_string(),
                    style: None,
                    hotkey: None,
                },
            ],
        }];
        assert_eq!(
            validate_surface(&dup_act),
            Err(A2UiError::DuplicateActionId("same_act".to_string()))
        );
    }

    #[test]
    fn registry_prevents_nonce_replay_forgery_wrong_action_and_expiry() {
        let reg = SurfaceRegistry::new();
        let now = 1_700_000_000_000;

        let req = SubmitJobRequest {
            goal: "edit README".to_string(),
            workdir: Some(PathBuf::from("/home/orca/Work/orca")),
            mode: JobMode::Execute,
            effort: JobEffort::Medium,
            harness: Some("auto".to_string()),
        };
        let overlay = build_execute_approval_surface(
            &req.goal,
            "~/Work/orca",
            "auto",
            req.effort,
            ApprovalAccess {
                isolation: ApprovalIsolation::GitWorktree,
                sandbox: crate::types::WorkerSandboxMode::Bwrap,
            },
            now,
        );
        let workspace =
            ReviewedWorkspace::capture(&std::env::temp_dir().canonicalize().unwrap(), true, None)
                .unwrap();
        reg.register_at(
            overlay.clone(),
            SurfacePayload::ExecuteApproval {
                request: req.clone(),
                workspace: workspace.clone(),
            },
            None,
            now,
        )
        .unwrap();

        // H4: Attempting to silently overwrite an active unexpired overlay MUST fail!
        let competing = build_execute_approval_surface(
            "swapped destructive request",
            "~/Work/orca",
            "agy",
            JobEffort::High,
            ApprovalAccess {
                isolation: ApprovalIsolation::DirectWorkspace,
                sandbox: crate::types::WorkerSandboxMode::Bwrap,
            },
            now + 50,
        );
        assert!(matches!(
            reg.register_at(competing, SurfacePayload::Info, None, now + 50),
            Err(A2UiError::OverlayAlreadyActive(_))
        ));
        assert_eq!(
            reg.snapshot_at(now + 50).0.as_ref().unwrap().surface_id,
            overlay.surface_id
        );

        // Wrong nonce fails AND does not consume the active overlay.
        let wrong_nonce = "0".repeat(32);
        assert_eq!(
            reg.consume_action_at(
                &overlay.surface_id,
                "approve_execute",
                &wrong_nonce,
                now + 100
            ),
            Err(A2UiError::InvalidNonce)
        );
        assert!(reg.snapshot_at(now + 100).0.is_some());

        // Unauthorized action_id fails AND does not consume.
        assert!(matches!(
            reg.consume_action_at(
                &overlay.surface_id,
                "forged_action",
                &overlay.nonce,
                now + 100
            ),
            Err(A2UiError::ActionNotAllowed { .. })
        ));

        // Valid single-use consume succeeds.
        let consumed = reg
            .consume_action_at(
                &overlay.surface_id,
                "approve_execute",
                &overlay.nonce,
                now + 500,
            )
            .unwrap();
        assert_eq!(consumed.action_id, "approve_execute");
        assert_eq!(
            consumed.payload,
            SurfacePayload::ExecuteApproval {
                request: req,
                workspace
            }
        );

        // Replay of the exact same nonce MUST fail immediately!
        assert!(matches!(
            reg.consume_action_at(
                &overlay.surface_id,
                "approve_execute",
                &overlay.nonce,
                now + 501
            ),
            Err(A2UiError::SurfaceNotFound(_))
        ));
        assert!(reg.snapshot_at(now + 501).0.is_none());

        // Expired overlay fails with SurfaceExpired and clears active_overlay (allowing a new one).
        let overlay2 = build_execute_approval_surface(
            "expired task",
            "~/Work/orca",
            "agy",
            JobEffort::Low,
            ApprovalAccess {
                isolation: ApprovalIsolation::DirectWorkspace,
                sandbox: crate::types::WorkerSandboxMode::Bwrap,
            },
            now,
        );
        reg.register_at(overlay2.clone(), SurfacePayload::Info, None, now)
            .unwrap();
        assert!(matches!(
            reg.consume_action_at(
                &overlay2.surface_id,
                "approve_execute",
                &overlay2.nonce,
                now + A2UI_APPROVAL_TTL_MS
            ),
            Err(A2UiError::SurfaceExpired(_))
        ));
        assert!(reg.snapshot_at(now + A2UI_APPROVAL_TTL_MS).0.is_none());
    }

    #[test]
    fn registry_caps_drawer_surfaces_and_protects_job_diff_cards_from_crash_eviction() {
        let reg = SurfaceRegistry::new();
        let now = 1_700_000_000_000;

        // Register 4 job_diff cards.
        for i in 0..4 {
            let diff = build_job_diff_surface(
                &format!("job-diff-{i:02}"),
                &format!("Diff Task {i}"),
                "agy",
                "1 file changed",
                None,
                None,
                now + i64::from(i),
            );
            reg.register_at(
                diff,
                SurfacePayload::JobDiff {
                    review_id: String::new(),
                    job_id: format!("job-diff-{i:02}"),
                },
                Some(format!("job_diff:job-diff-{i:02}")),
                now + i64::from(i),
            )
            .unwrap();
        }

        // Flood 6 crash_triage cards: crash cards MUST NEVER evict ANY of the 4 job_diff cards!
        for i in 0..6 {
            let s = build_crash_triage_surface(
                1000 + i,
                &format!("app-{i}"),
                &format!("/usr/bin/app-{i}"),
                "SIGSEGV",
                now + 100 + i64::from(i),
            );
            reg.register_at(
                s,
                SurfacePayload::CrashTriage {
                    pid: 1000 + i,
                    comm: format!("app-{i}"),
                    exe: format!("/usr/bin/app-{i}"),
                    signal: "SIGSEGV".to_string(),
                },
                Some(format!("crash:app-{i}")),
                now + 100 + i64::from(i),
            )
            .unwrap();
        }

        let (overlay, drawer) = reg.snapshot_at(now + 200);
        assert!(overlay.is_none());
        assert_eq!(drawer.len(), A2UI_MAX_DRAWER_SURFACES);
        let diff_count = drawer.iter().filter(|s| s.category == "job_diff").count();
        let crash_count = drawer
            .iter()
            .filter(|s| s.category == "crash_triage")
            .count();
        assert_eq!(
            diff_count, 4,
            "all 4 job_diff cards must survive crash flood"
        );
        assert_eq!(
            crash_count, 2,
            "remaining 2 drawer slots hold newest crash cards"
        );
        assert!(drawer[0].title.starts_with("app-5"));

        // Re-registering an existing dedup_key replaces it cleanly and moves it to front.
        let updated =
            build_crash_triage_surface(9999, "app-4", "/usr/bin/app-4", "SIGABRT", now + 300);
        reg.register_at(
            updated,
            SurfacePayload::Info,
            Some("crash:app-4".to_string()),
            now + 300,
        )
        .unwrap();
        let (_, drawer2) = reg.snapshot_at(now + 301);
        assert_eq!(drawer2.len(), A2UI_MAX_DRAWER_SURFACES);
        assert!(drawer2[0].title.contains("app-4"));
        assert!(drawer2[0].title.contains("SIGABRT"));
        assert_eq!(
            drawer2.iter().filter(|s| s.category == "job_diff").count(),
            4
        );

        // retain_drawer cleanly prunes stale job_diff cards (used by Purge).
        assert!(reg.retain_drawer(|s, _| s.category != "job_diff"));
        let (_, drawer3) = reg.snapshot_at(now + 302);
        assert_eq!(
            drawer3.iter().filter(|s| s.category == "job_diff").count(),
            0
        );
    }

    #[test]
    fn json_roundtrip_matches_a2ui_wire_contract() {
        let surface = build_execute_approval_surface(
            "Add blank line <img src=x>",
            "~/Work/orca",
            "agy",
            JobEffort::Low,
            ApprovalAccess {
                isolation: ApprovalIsolation::GitWorktree,
                sandbox: crate::types::WorkerSandboxMode::Bwrap,
            },
            1_700_000_000_000,
        );
        let json_str = serde_json::to_string(&surface).unwrap();
        let val: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(val["version"], 1);
        assert_eq!(val["placement"], "overlay");
        assert_eq!(val["category"], "approval");
        assert_eq!(val["risk"], "medium");
        assert_eq!(val["components"][0]["type"], "column");
        let parsed: A2UiSurface = serde_json::from_str(&json_str).unwrap();
        assert_eq!(parsed, surface);
    }

    #[test]
    fn crash_triage_surface_with_assessment_renders_badges_and_maps_risk() {
        let now = 1_700_000_000_000;

        // Without assessment: matches legacy default risk ("low") and 2 badges.
        let plain = build_crash_triage_surface_with_assessment(
            101,
            "viewer",
            "/usr/bin/viewer",
            "SIGSEGV",
            now,
            None,
        );
        validate_surface(&plain).expect("plain crash surface must validate");
        assert_eq!(plain.risk.as_deref(), Some("low"));
        let plain_json = serde_json::to_string(&plain).unwrap();
        assert!(plain_json.contains("PID 101"));
        assert!(!plain_json.contains("app_bug"));

        // Medium assessment (1.2 <= score < 2.5 -> risk "medium").
        let med_assessment = CrashTriageAssessment {
            severity_score: 1.8,
            severity_label: "high".to_string(),
            likely_category: "app_bug".to_string(),
            should_interrupt: 0.82,
            decision_ms: 145,
        };
        let med = build_crash_triage_surface_with_assessment(
            202,
            "brave",
            "/usr/bin/brave",
            "SIGABRT",
            now,
            Some(&med_assessment),
        );
        let actions = validate_surface(&med).expect("medium crash surface must validate");
        assert!(actions.contains("diagnose_crash"));
        assert!(actions.contains("dismiss"));
        assert_eq!(med.risk.as_deref(), Some("medium"));
        let med_json = serde_json::to_string(&med).unwrap();
        assert!(med_json.contains("\"label\":\"high\""));
        assert!(med_json.contains("\"label\":\"app_bug\""));

        // Critical assessment (score >= 2.5 -> risk "high", badge tone "error").
        let crit_assessment = CrashTriageAssessment {
            severity_score: 2.8,
            severity_label: "critical".to_string(),
            likely_category: "driver_or_kernel\x07\u{202E}".to_string(),
            should_interrupt: 0.97,
            decision_ms: 160,
        };
        let crit = build_crash_triage_surface_with_assessment(
            303,
            "Hyprland",
            "/usr/bin/Hyprland",
            "SIGSEGV",
            now,
            Some(&crit_assessment),
        );
        validate_surface(&crit).expect("critical crash surface must validate");
        assert_eq!(crit.risk.as_deref(), Some("high"));
        let crit_json = serde_json::to_string(&crit).unwrap();
        assert!(crit_json.contains("\"label\":\"critical\""));
        assert!(crit_json.contains("\"label\":\"driver_or_kernel\""));
        assert!(!crit_json.contains('\u{202E}'));

        // Low assessment (score < 1.2 -> risk "low").
        let low_assessment = CrashTriageAssessment {
            severity_score: 0.9,
            severity_label: "low".to_string(),
            likely_category: "oom_or_resource".to_string(),
            should_interrupt: 0.55,
            decision_ms: 120,
        };
        let low = build_crash_triage_surface_with_assessment(
            404,
            "worker",
            "/usr/bin/worker",
            "SIGKILL",
            now,
            Some(&low_assessment),
        );
        validate_surface(&low).expect("low crash surface must validate");
        assert_eq!(low.risk.as_deref(), Some("low"));
        assert!(serde_json::to_string(&low)
            .unwrap()
            .contains("\"label\":\"oom_or_resource\""));
    }

    #[test]
    fn v11_primitives_wire_serialization_and_roundtrip() {
        let mut s = build_crash_triage_surface(1, "app", "/bin/app", "SIGABRT", 1_700_000_000_000);
        s.category = A2UiCategory::InfoCard.as_str().to_string();
        s.components = vec![A2UiComponent::Column {
            spacing: Some(6),
            children: vec![
                A2UiComponent::ProgressBar {
                    label: "CPU Load".to_string(),
                    value: 67,
                    value_text: Some("67%".to_string()),
                    tone: Some(A2UiTone::Accent),
                },
                A2UiComponent::MetricTile {
                    label: "Turns".to_string(),
                    value: "42".to_string(),
                    sublabel: Some("today".to_string()),
                    tone: Some(A2UiTone::Success),
                },
                A2UiComponent::ListRow {
                    label: "DP-1".to_string(),
                    sublabel: Some("Studio Display".to_string()),
                    value: Some("2560x1440".to_string()),
                    badge: Some("Active".to_string()),
                    tone: Some(A2UiTone::Medium),
                },
                A2UiComponent::CopyButton {
                    label: "Copy".to_string(),
                    copy_text: "echo \"hello\"\n\tline 2".to_string(),
                    style: Some(A2UiButtonStyle::Ghost),
                },
                // Optional fields omitted cleanly when None.
                A2UiComponent::ProgressBar {
                    label: "Minimal".to_string(),
                    value: 0,
                    value_text: None,
                    tone: None,
                },
            ],
        }];

        let actions = validate_surface(&s).expect("all 4 v1.1 primitives must validate");
        assert!(
            actions.is_empty(),
            "CopyButton must not register a daemon action_id"
        );
        assert_eq!(s.category_kind(), Some(A2UiCategory::InfoCard));

        let json_str = serde_json::to_string(&s).unwrap();
        let val: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(val["category"], "info_card");

        let children = val["components"][0]["children"].as_array().unwrap();
        assert_eq!(children[0]["type"], "progress_bar");
        assert_eq!(children[0]["label"], "CPU Load");
        assert_eq!(children[0]["value"], 67);
        assert_eq!(children[0]["value_text"], "67%");
        assert_eq!(children[0]["tone"], "accent");

        assert_eq!(children[1]["type"], "metric_tile");
        assert_eq!(children[1]["label"], "Turns");
        assert_eq!(children[1]["value"], "42");
        assert_eq!(children[1]["sublabel"], "today");
        assert_eq!(children[1]["tone"], "success");

        assert_eq!(children[2]["type"], "list_row");
        assert_eq!(children[2]["label"], "DP-1");
        assert_eq!(children[2]["sublabel"], "Studio Display");
        assert_eq!(children[2]["value"], "2560x1440");
        assert_eq!(children[2]["badge"], "Active");
        assert_eq!(children[2]["tone"], "medium");

        assert_eq!(children[3]["type"], "copy_button");
        assert_eq!(children[3]["label"], "Copy");
        assert_eq!(children[3]["copy_text"], "echo \"hello\"\n\tline 2");
        assert_eq!(children[3]["style"], "ghost");

        // None fields must be skipped during serialization.
        assert!(children[4].get("value_text").is_none());
        assert!(children[4].get("tone").is_none());

        // Full serde roundtrip equality.
        let parsed: A2UiSurface = serde_json::from_str(&json_str).unwrap();
        assert_eq!(parsed, s);

        // Verify all A2UiCategory snake_case wire values.
        assert_eq!(
            serde_json::to_string(&A2UiCategory::Approval).unwrap(),
            "\"approval\""
        );
        assert_eq!(
            serde_json::to_string(&A2UiCategory::JobDiff).unwrap(),
            "\"job_diff\""
        );
        assert_eq!(
            serde_json::to_string(&A2UiCategory::CrashTriage).unwrap(),
            "\"crash_triage\""
        );
        assert_eq!(
            serde_json::to_string(&A2UiCategory::InfoCard).unwrap(),
            "\"info_card\""
        );
        assert_eq!(
            serde_json::to_string(&A2UiCategory::UsageMetrics).unwrap(),
            "\"usage_metrics\""
        );
        assert_eq!(
            serde_json::to_string(&A2UiCategory::QuickControl).unwrap(),
            "\"quick_control\""
        );
        assert_eq!(
            serde_json::to_string(&A2UiCategory::Timer).unwrap(),
            "\"timer\""
        );
        assert_eq!(
            serde_json::to_string(&A2UiCategory::Memory).unwrap(),
            "\"memory\""
        );
    }

    #[test]
    fn validator_enforces_v11_primitive_bounds_and_sanitization() {
        let base = || {
            let mut s = build_crash_triage_surface(1, "app", "/bin/app", "SIGABRT", 1000);
            s.category = A2UiCategory::InfoCard.as_str().to_string();
            s
        };

        // ProgressBar value > 100 rejected.
        let mut s = base();
        s.components = vec![A2UiComponent::ProgressBar {
            label: "Disk".to_string(),
            value: 101,
            value_text: None,
            tone: None,
        }];
        assert!(matches!(
            validate_surface(&s),
            Err(A2UiError::InvalidField {
                field: "progress_bar.value",
                ..
            })
        ));

        // ProgressBar overlong label & bidi override rejected.
        s.components = vec![A2UiComponent::ProgressBar {
            label: "a".repeat(MAX_PROGRESS_LABEL_CHARS + 1),
            value: 50,
            value_text: None,
            tone: None,
        }];
        assert!(matches!(
            validate_surface(&s),
            Err(A2UiError::InvalidField {
                field: "progress_bar.label",
                ..
            })
        ));

        s.components = vec![A2UiComponent::ProgressBar {
            label: "Disk".to_string(),
            value: 50,
            value_text: Some("50%\u{202E}".to_string()),
            tone: None,
        }];
        assert!(matches!(
            validate_surface(&s),
            Err(A2UiError::InvalidField {
                field: "progress_bar.value_text",
                ..
            })
        ));

        // MetricTile empty value & overlong sublabel rejected.
        s.components = vec![A2UiComponent::MetricTile {
            label: "Cost".to_string(),
            value: "   ".to_string(),
            sublabel: None,
            tone: None,
        }];
        assert!(matches!(
            validate_surface(&s),
            Err(A2UiError::InvalidField {
                field: "metric_tile.value",
                ..
            })
        ));

        s.components = vec![A2UiComponent::MetricTile {
            label: "Cost".to_string(),
            value: "$0.01".to_string(),
            sublabel: Some("x".repeat(MAX_METRIC_SUBLABEL_CHARS + 1)),
            tone: None,
        }];
        assert!(matches!(
            validate_surface(&s),
            Err(A2UiError::InvalidField {
                field: "metric_tile.sublabel",
                ..
            })
        ));

        // ListRow overlong badge & control char in value rejected.
        s.components = vec![A2UiComponent::ListRow {
            label: "Row".to_string(),
            sublabel: None,
            value: Some("ok".to_string()),
            badge: Some("b".repeat(MAX_BADGE_CHARS + 1)),
            tone: None,
        }];
        assert!(matches!(
            validate_surface(&s),
            Err(A2UiError::InvalidField {
                field: "list_row.badge",
                ..
            })
        ));

        s.components = vec![A2UiComponent::ListRow {
            label: "Row".to_string(),
            sublabel: None,
            value: Some("bad\x07bell".to_string()),
            badge: None,
            tone: None,
        }];
        assert!(matches!(
            validate_surface(&s),
            Err(A2UiError::InvalidField {
                field: "list_row.value",
                ..
            })
        ));

        // CopyButton empty copy_text, > 4096 bytes, NUL byte, and bidi char rejected.
        s.components = vec![A2UiComponent::CopyButton {
            label: "Copy".to_string(),
            copy_text: "   ".to_string(),
            style: None,
        }];
        assert!(matches!(
            validate_surface(&s),
            Err(A2UiError::InvalidField {
                field: "copy_button.copy_text",
                ..
            })
        ));

        s.components = vec![A2UiComponent::CopyButton {
            label: "Copy".to_string(),
            copy_text: "a".repeat(MAX_COPY_TEXT_BYTES + 1),
            style: Some(A2UiButtonStyle::Secondary),
        }];
        assert!(matches!(
            validate_surface(&s),
            Err(A2UiError::InvalidField {
                field: "copy_button.copy_text",
                ..
            })
        ));

        s.components = vec![A2UiComponent::CopyButton {
            label: "Copy".to_string(),
            copy_text: "hello\0world".to_string(),
            style: None,
        }];
        assert!(matches!(
            validate_surface(&s),
            Err(A2UiError::InvalidField {
                field: "copy_button.copy_text",
                ..
            })
        ));

        s.components = vec![A2UiComponent::CopyButton {
            label: "Copy".to_string(),
            copy_text: "hello\u{202E}world".to_string(),
            style: None,
        }];
        assert!(matches!(
            validate_surface(&s),
            Err(A2UiError::InvalidField {
                field: "copy_button.copy_text",
                ..
            })
        ));

        // CopyButton style strictly allows only None, Secondary, or Ghost (matching Model.js).
        for disallowed_style in [A2UiButtonStyle::Primary, A2UiButtonStyle::Danger] {
            s.components = vec![A2UiComponent::CopyButton {
                label: "Copy".to_string(),
                copy_text: "hello world".to_string(),
                style: Some(disallowed_style),
            }];
            assert!(matches!(
                validate_surface(&s),
                Err(A2UiError::InvalidField {
                    field: "copy_button.style",
                    ..
                })
            ));
        }
        for allowed_style in [
            None,
            Some(A2UiButtonStyle::Secondary),
            Some(A2UiButtonStyle::Ghost),
        ] {
            s.components = vec![A2UiComponent::CopyButton {
                label: "Copy".to_string(),
                copy_text: "hello world".to_string(),
                style: allowed_style,
            }];
            validate_surface(&s).expect("copy_button with allowed style must validate");
        }

        // sanitize_copy_text strips NUL/bidi, keeps newlines/tabs, and bounds UTF-8 bytes cleanly.
        let dirty = format!("line1\r\n\tline2\0\u{202E}\x07 {}", "é".repeat(3000));
        let clean = sanitize_copy_text(&dirty, MAX_COPY_TEXT_BYTES);
        assert!(clean.len() <= MAX_COPY_TEXT_BYTES);
        assert!(clean.starts_with("line1\n\tline2 "));
        assert!(!clean.contains('\0'));
        assert!(!clean.contains('\u{202E}'));
        assert!(!clean.contains('\x07'));
    }

    #[test]
    fn usage_metrics_builder_renders_kpis_progress_latencies_tools_and_timeframes() {
        let input = UsageSurfaceInput {
            window_label: "7 days".to_string(),
            window_days: Some(7),
            total_turns: 84,
            local_turns: 52,
            cloud_turns: 32,
            local_pct: 62,
            total_tokens: 142_500,
            est_cost_usd: 0.0234,
            cost_note: None,
            p50_ttfa_ms: Some(410),
            stage_latencies: vec![
                ListRowInput {
                    label: "ASR".to_string(),
                    sublabel: Some("p95 290 ms".to_string()),
                    value: Some("185 ms".to_string()),
                    badge: Some("local".to_string()),
                    tone: Some(A2UiTone::Success),
                },
                ListRowInput {
                    label: "Route".to_string(),
                    sublabel: Some("p95 540 ms".to_string()),
                    value: Some("220 ms".to_string()),
                    badge: None,
                    tone: Some(A2UiTone::Accent),
                },
            ],
            top_tools: vec![
                ("workspace_switch".to_string(), 19),
                ("web_search".to_string(), 7),
            ],
            reflex_tip: Some(
                "\"toggle dark mode\" ran 6x via cloud\u{202E} — promote to local reflex"
                    .to_string(),
            ),
            copy_summary: Some("7d: 84 turns, 62% local, $0.02".to_string()),
            now_ms: Some(1_700_000_000_000),
        };

        let surface = build_usage_metrics_surface(&input).expect("usage surface must build");
        let actions = validate_surface(&surface).expect("usage surface must validate");
        assert_eq!(surface.category, "usage_metrics");
        assert_eq!(surface.category_kind(), Some(A2UiCategory::UsageMetrics));
        assert_eq!(surface.placement, A2UiPlacement::Drawer);
        assert!(actions.contains("window_1"));
        assert!(actions.contains("window_7"));
        assert!(actions.contains("window_30"));
        assert!(actions.contains("window_all"));
        assert!(actions.contains("dismiss"));

        let json = serde_json::to_string(&surface).unwrap();
        assert!(json.contains("\"type\":\"metric_tile\""));
        assert!(json.contains("\"type\":\"progress_bar\""));
        assert!(json.contains("\"type\":\"list_row\""));
        assert!(json.contains("\"type\":\"copy_button\""));
        assert!(json.contains("142.5k tok"));
        assert!(json.contains("410 ms"));
        assert!(json.contains("workspace_switch"));
        assert!(!json.contains('\u{202E}'));

        // NaN/negative cost and >100 local_pct sanitize cleanly without error.
        let mut edge = input;
        edge.local_pct = 255;
        edge.est_cost_usd = f64::NAN;
        edge.p50_ttfa_ms = None;
        let edge_surface = build_usage_metrics_surface(&edge).expect("edge usage must build");
        validate_surface(&edge_surface).expect("edge usage must validate");
        let edge_json = serde_json::to_string(&edge_surface).unwrap();
        assert!(edge_json.contains("$0.00"));
        assert!(edge_json.contains("\"value\":100"));
    }

    #[test]
    fn system_inspect_monitor_audio_builders_validate_and_align_actions() {
        // 1. System inspect with workdir + copy_text + bars + rows
        let inspect = build_system_inspect_surface(
            "git_status",
            "Git Status · orca\x07",
            &[ListRowInput {
                label: "src/a2ui.rs".to_string(),
                sublabel: Some("modified".to_string()),
                value: Some("+120 -4".to_string()),
                badge: Some("M".to_string()),
                tone: Some(A2UiTone::Medium),
            }],
            &[ProgressBarInput {
                label: "CPU".to_string(),
                value: 140, // clamped to 100
                value_text: Some("100%".to_string()),
                tone: Some(A2UiTone::Error),
            }],
            Some("M src/a2ui.rs\0\u{202E}"),
            Some("/home/orca/Work/orca"),
        )
        .expect("system inspect must build");
        let inspect_actions = validate_surface(&inspect).unwrap();
        assert_eq!(inspect.category, "info_card");
        assert!(inspect_actions.contains("open_workdir"));
        assert!(inspect_actions.contains("dismiss"));
        let inspect_json = serde_json::to_string(&inspect).unwrap();
        assert!(inspect_json.contains("\"type\":\"copy_button\""));
        assert!(inspect_json.contains("\"value\":100"));
        assert!(!inspect_json.contains('\u{202E}'));

        // Without workdir or copy_text: only dismiss action.
        let inspect_min = build_system_inspect_surface("", "", &[], &[], None, None).unwrap();
        let min_actions = validate_surface(&inspect_min).unwrap();
        assert_eq!(min_actions.len(), 1);
        assert!(min_actions.contains("dismiss"));

        // 2. Monitor control surface
        let monitors = vec![
            MonitorSurfaceRow {
                name: "eDP-1".to_string(),
                description: Some("Built-in Retina".to_string()),
                resolution: "3024x1964".to_string(),
                scale: Some("2.0x".to_string()),
                position: Some("0,0".to_string()),
                focused: true,
                mirrored: false,
            },
            MonitorSurfaceRow {
                name: "DP-1".to_string(),
                description: Some("Studio Display".to_string()),
                resolution: "5120x2880".to_string(),
                scale: Some("2.0x".to_string()),
                position: Some("1512,0".to_string()),
                focused: false,
                mirrored: false,
            },
        ];
        let mon_surface = build_monitor_control_surface(&monitors).unwrap();
        let mon_actions = validate_surface(&mon_surface).unwrap();
        assert_eq!(mon_surface.category, "quick_control");
        assert!(mon_actions.contains("swap_sides"));
        assert!(mon_actions.contains("mirror_toggle"));
        assert!(mon_actions.contains("dismiss"));
        assert!(serde_json::to_string(&mon_surface)
            .unwrap()
            .contains("\"label\":\"Mirror\""));

        // Mirrored monitor flips label to Unmirror.
        let mut mirrored = monitors.clone();
        mirrored[1].mirrored = true;
        let mir_surface = build_monitor_control_surface(&mirrored).unwrap();
        assert!(serde_json::to_string(&mir_surface)
            .unwrap()
            .contains("\"label\":\"Unmirror\""));

        // 3. Audio devices surface + payload alignment (up to 4 non-active switch buttons)
        let sinks = vec![
            AudioSinkSurfaceRow {
                node_id: "41".to_string(),
                sink_name: "j316-convolver".to_string(),
                label: "MacBook Speakers".to_string(),
                active: true,
                volume_pct: Some(55),
                muted: false,
            },
            AudioSinkSurfaceRow {
                node_id: "42".to_string(),
                sink_name: "bluez_output.airpods".to_string(),
                label: "AirPods Pro".to_string(),
                active: false,
                volume_pct: Some(70),
                muted: false,
            },
            AudioSinkSurfaceRow {
                node_id: "43".to_string(),
                sink_name: "usb-dac".to_string(),
                label: "USB DAC".to_string(),
                active: false,
                volume_pct: Some(80),
                muted: false,
            },
            AudioSinkSurfaceRow {
                node_id: "44".to_string(),
                sink_name: "hdmi-0".to_string(),
                label: "HDMI Monitor".to_string(),
                active: false,
                volume_pct: None,
                muted: true,
            },
            AudioSinkSurfaceRow {
                node_id: "45".to_string(),
                sink_name: "usb-headset".to_string(),
                label: "USB Headset".to_string(),
                active: false,
                volume_pct: Some(60),
                muted: false,
            },
            AudioSinkSurfaceRow {
                node_id: "46".to_string(),
                sink_name: "extra-sink".to_string(),
                label: "Extra Sink (capped)".to_string(),
                active: false,
                volume_pct: Some(50),
                muted: false,
            },
        ];
        let audio_surface = build_audio_devices_surface(&sinks).unwrap();
        let audio_actions = validate_surface(&audio_surface).unwrap();
        assert_eq!(audio_surface.category, "quick_control");
        assert!(
            !audio_actions.contains("switch_0"),
            "active sink gets no switch button"
        );
        assert!(audio_actions.contains("switch_1"));
        assert!(audio_actions.contains("switch_2"));
        assert!(audio_actions.contains("switch_3"));
        assert!(audio_actions.contains("switch_4"));
        assert!(
            !audio_actions.contains("switch_5"),
            "capped at 4 switch buttons"
        );
        assert!(audio_actions.contains("dismiss"));

        let payload = audio_quick_control_payload(&sinks);
        let SurfacePayload::AudioQuickControl { sinks: p_sinks } = payload else {
            panic!("expected AudioQuickControl payload");
        };
        let idx = SurfacePayload::parse_indexed_action("switch_1", "switch_", 6).unwrap();
        assert_eq!(p_sinks[idx].0, "42");
        assert_eq!(p_sinks[idx].1, "bluez_output.airpods");
        assert_eq!(p_sinks[idx].2, "AirPods Pro");
        assert_eq!(
            SurfacePayload::parse_indexed_action("switch_6", "switch_", 6),
            None
        );
        assert_eq!(
            SurfacePayload::parse_indexed_action("switch_abc", "switch_", 6),
            None
        );
    }

    #[test]
    fn weather_grounded_code_memory_and_timer_builders_validate_cleanly() {
        // 1. Weather / status card
        let weather = build_weather_status_surface(
            "San Francisco Weather",
            "Partly cloudy · updated now",
            &[
                MetricTileInput {
                    label: "Temp".to_string(),
                    value: "18°C".to_string(),
                    sublabel: Some("Feels 17°C".to_string()),
                    tone: Some(A2UiTone::Accent),
                },
                MetricTileInput {
                    label: "Wind".to_string(),
                    value: "14 km/h".to_string(),
                    sublabel: Some("WNW".to_string()),
                    tone: None,
                },
            ],
            Some(12),
        )
        .unwrap();
        let w_actions = validate_surface(&weather).unwrap();
        assert_eq!(weather.category, "info_card");
        assert!(w_actions.contains("dismiss"));
        let w_json = serde_json::to_string(&weather).unwrap();
        assert!(w_json.contains("\"type\":\"metric_tile\""));
        assert!(w_json.contains("\"label\":\"Battery\""));
        assert!(w_json.contains("\"tone\":\"error\"")); // <= 15% low battery warning

        // 2. Grounded answer card (long body + duplicate domains + copy)
        let long_body = format!(
            "{} {}",
            "Rust 1.86 stabilizes key features for systems engineering.".repeat(10),
            "See release notes for details.\u{202E}"
        );
        let grounded = build_grounded_answer_surface(
            "Latest Rust Release",
            "Grounded via web_search",
            &long_body,
            &[
                "blog.rust-lang.org".to_string(),
                "BLOG.RUST-LANG.ORG".to_string(),
                "releases.rs".to_string(),
            ],
            "Rust 1.86 is the latest stable release.\nhttps://blog.rust-lang.org",
        )
        .unwrap();
        let g_actions = validate_surface(&grounded).unwrap();
        assert_eq!(grounded.category, "info_card");
        assert!(g_actions.contains("dismiss"));
        let g_json = serde_json::to_string(&grounded).unwrap();
        assert!(g_json.contains("blog.rust-lang.org"));
        assert!(g_json.contains("releases.rs"));
        assert!(g_json.contains("\"type\":\"copy_button\""));
        assert!(!g_json.contains('\u{202E}'));

        // 3. Code snippet card
        let snippet = build_code_snippet_surface(
            "Rust Iterator Example",
            "src/example.rs",
            "fn main() {\r\n\tprintln!(\"hi <world>\");\0\u{202E}\r\n}",
        )
        .unwrap();
        let c_actions = validate_surface(&snippet).unwrap();
        assert_eq!(snippet.category, "info_card");
        assert!(c_actions.contains("dismiss"));
        let c_json = serde_json::to_string(&snippet).unwrap();
        assert!(c_json.contains("\"type\":\"code_block\""));
        assert!(c_json.contains("\"type\":\"copy_button\""));
        assert!(c_json.contains("<world>"));
        assert!(!c_json.contains('\0'));
        assert!(!c_json.contains('\u{202E}'));

        // 4. Memory list card (10 items -> capped at 8 forget_0..forget_7)
        let mems: Vec<MemorySurfaceRow> = (0..10)
            .map(|i| MemorySurfaceRow {
                id: format!("mem-{i}"),
                category: "preference".to_string(),
                content: format!("User prefers setting #{i}"),
                created_label: Some("today".to_string()),
            })
            .collect();
        let mem_surface = build_memory_list_surface(&mems).unwrap();
        let mem_actions = validate_surface(&mem_surface).unwrap();
        assert_eq!(mem_surface.category, "memory");
        assert_eq!(mem_surface.category_kind(), Some(A2UiCategory::Memory));
        for i in 0..8 {
            assert!(mem_actions.contains(&format!("forget_{i}")));
        }
        assert!(!mem_actions.contains("forget_8"));
        assert!(mem_actions.contains("dismiss"));
        let mem_payload = memory_list_payload(&mems);
        assert_eq!(
            mem_payload,
            SurfacePayload::MemoryList {
                memory_ids: (0..8).map(|i| format!("mem-{i}")).collect()
            }
        );
        // Empty memory list validates cleanly too.
        let empty_mem = build_memory_list_surface(&[]).unwrap();
        validate_surface(&empty_mem).unwrap();

        // 5. Timers card (9 timers -> capped at 8 cancel_0..cancel_7)
        let timers: Vec<TimerSurfaceRow> = (0..9)
            .map(|i| TimerSurfaceRow {
                id: format!("tmr-{i}"),
                label: format!("Tea #{i}"),
                remaining_text: format!("{}:30 left", i + 1),
                progress_pct: if i == 0 { 120 } else { 40 },
                total_text: Some("5m total".to_string()),
            })
            .collect();
        let timer_surface = build_timers_surface(&timers).unwrap();
        let timer_actions = validate_surface(&timer_surface).unwrap();
        assert_eq!(timer_surface.category, "timer");
        assert_eq!(timer_surface.category_kind(), Some(A2UiCategory::Timer));
        for i in 0..8 {
            assert!(timer_actions.contains(&format!("cancel_{i}")));
        }
        assert!(!timer_actions.contains("cancel_8"));
        assert!(timer_actions.contains("dismiss"));
        let timer_payload = timer_list_payload(&timers);
        assert_eq!(
            timer_payload,
            SurfacePayload::TimerList {
                timer_ids: (0..8).map(|i| format!("tmr-{i}")).collect()
            }
        );
        // Empty timers card validates cleanly too.
        let empty_timers = build_timers_surface(&[]).unwrap();
        validate_surface(&empty_timers).unwrap();
    }

    #[test]
    fn registry_deduplicates_singleton_categories_and_protects_job_diff_from_everyday_cards() {
        let reg = SurfaceRegistry::new();
        let now = 1_700_000_000_000;

        // Register 4 job_diff cards.
        for i in 0..4 {
            let diff = build_job_diff_surface(
                &format!("job-keep-{i}"),
                &format!("Keep Diff {i}"),
                "agy",
                "1 file changed",
                None,
                None,
                now + i,
            );
            reg.register_at(
                diff,
                SurfacePayload::JobDiff {
                    review_id: String::new(),
                    job_id: format!("job-keep-{i}"),
                },
                Some(format!("job_diff:job-keep-{i}")),
                now + i,
            )
            .unwrap();
        }

        // Register 3 UsageMetrics cards in a row (even without explicit dedup_key):
        // same-category deduplication MUST keep only the latest 1 UsageMetrics card!
        for window in [1u32, 7, 30] {
            let usage = build_usage_metrics_surface(&UsageSurfaceInput {
                window_label: format!("{window}d"),
                window_days: Some(window),
                total_turns: u64::from(window) * 10,
                local_turns: u64::from(window) * 5,
                cloud_turns: u64::from(window) * 5,
                local_pct: 50,
                total_tokens: 1000,
                est_cost_usd: 0.01,
                cost_note: None,
                p50_ttfa_ms: Some(300),
                stage_latencies: vec![],
                top_tools: vec![],
                reflex_tip: None,
                copy_summary: None,
                now_ms: Some(now + i64::from(window)),
            })
            .unwrap();
            reg.register_response_surface_at(
                usage,
                SurfacePayload::UsageMetrics,
                None,
                true,
                now + i64::from(window),
            )
            .unwrap();
        }
        assert_eq!(
            reg.pending_drawer_count_by_category_at("usage_metrics", now + 50),
            1
        );

        // Register 2 Timer cards -> only 1 Timer card retained.
        for i in 0..2 {
            let t = build_timers_surface(&[TimerSurfaceRow {
                id: format!("t-{i}"),
                label: format!("Timer {i}"),
                remaining_text: "2:00".to_string(),
                progress_pct: 25,
                total_text: None,
            }])
            .unwrap();
            reg.register_response_surface_at(
                t,
                SurfacePayload::TimerList {
                    timer_ids: vec![format!("t-{i}")],
                },
                None,
                true,
                now + 60 + i,
            )
            .unwrap();
        }
        assert_eq!(
            reg.pending_drawer_count_by_category_at("timer", now + 70),
            1
        );

        // Flood 4 InfoCards -> all 4 job_diff cards MUST survive!
        for i in 0..4 {
            let info = build_weather_status_surface(
                &format!("Weather {i}"),
                "Clear",
                &[MetricTileInput {
                    label: "Temp".to_string(),
                    value: format!("{}C", 20 + i),
                    sublabel: None,
                    tone: None,
                }],
                None,
            )
            .unwrap();
            reg.register_response_surface_at(
                info,
                SurfacePayload::InfoCard,
                None,
                true,
                now + 100 + i,
            )
            .unwrap();
        }

        let (_, drawer, _) = reg.snapshot_with_glance_at(now + 120);
        assert_eq!(drawer.len(), A2UI_MAX_DRAWER_SURFACES);
        assert_eq!(
            drawer.iter().filter(|s| s.category == "job_diff").count(),
            4,
            "all 4 job_diff cards must survive everyday response card flood"
        );
        assert_eq!(
            drawer.iter().filter(|s| s.category == "info_card").count(),
            2,
            "2 newest info cards fill the remaining drawer slots"
        );
        assert_eq!(drawer[0].title, "Weather 3");

        // When 6 job_diff cards fill the drawer, registering an everyday card returns DrawerFull.
        let full_reg = SurfaceRegistry::new();
        for i in 0..A2UI_MAX_DRAWER_SURFACES {
            let diff = build_job_diff_surface(
                &format!("job-full-{i}"),
                &format!("Full Diff {i}"),
                "agy",
                "1 file changed",
                None,
                None,
                now + i as i64,
            );
            full_reg
                .register_at(
                    diff,
                    SurfacePayload::JobDiff {
                        review_id: String::new(),
                        job_id: format!("job-full-{i}"),
                    },
                    Some(format!("job_diff:job-full-{i}")),
                    now + i as i64,
                )
                .unwrap();
        }
        let info = build_weather_status_surface("Blocked", "Full", &[], Some(80)).unwrap();
        assert!(matches!(
            full_reg.register_response_surface_at(
                info,
                SurfacePayload::InfoCard,
                None,
                true,
                now + 10
            ),
            Err(A2UiError::DrawerFull {
                max: A2UI_MAX_DRAWER_SURFACES
            })
        ));
    }

    #[test]
    fn active_glance_lifecycle_expires_cleanly_while_persisting_in_drawer_and_resolving_actions() {
        let reg = SurfaceRegistry::new();
        let now = 1_700_000_000_000;

        let usage = build_usage_metrics_surface(&UsageSurfaceInput {
            window_label: "Today".to_string(),
            window_days: Some(1),
            total_turns: 12,
            local_turns: 8,
            cloud_turns: 4,
            local_pct: 67,
            total_tokens: 18_500,
            est_cost_usd: 0.004,
            cost_note: None,
            p50_ttfa_ms: Some(320),
            stage_latencies: vec![],
            top_tools: vec![],
            reflex_tip: None,
            copy_summary: None,
            now_ms: Some(now),
        })
        .unwrap();

        reg.register_response_surface_at(
            usage.clone(),
            SurfacePayload::UsageMetrics,
            None,
            true,
            now,
        )
        .unwrap();

        // Immediately after registration: present in BOTH drawer (no expiry) and active_glance (12s TTL).
        let (overlay, drawer, glance) = reg.snapshot_with_glance_at(now + 5_000);
        assert!(overlay.is_none());
        assert_eq!(drawer.len(), 1);
        assert_eq!(drawer[0].surface_id, usage.surface_id);
        assert_eq!(drawer[0].expires_at_ms, None);
        let g = glance.expect("active_glance must be present before TTL");
        assert_eq!(g.surface_id, usage.surface_id);
        assert_eq!(g.nonce, usage.nonce);
        assert_eq!(g.expires_at_ms, Some(now + A2UI_GLANCE_TTL_MS));

        // After 12s TTL: active_glance expires cleanly, while the card stays in drawer_surfaces!
        let (_, drawer_after, glance_after) = reg.snapshot_with_glance_at(now + A2UI_GLANCE_TTL_MS);
        assert!(glance_after.is_none(), "active_glance must expire at TTL");
        assert_eq!(
            drawer_after.len(),
            1,
            "card must persist in drawer_surfaces after glance expires"
        );

        // User opens the Drawer later and clicks "window_7" -> resolves cleanly via resolve_action_at!
        let resolved = reg
            .resolve_action_at(
                &usage.surface_id,
                "window_7",
                &usage.nonce,
                now + A2UI_GLANCE_TTL_MS + 30_000,
            )
            .expect("drawer card must still resolve after glance TTL");
        assert_eq!(resolved.action_id, "window_7");
        assert_eq!(resolved.payload, SurfacePayload::UsageMetrics);

        // Replay of consumed nonce MUST fail immediately.
        assert!(matches!(
            reg.resolve_action_at(
                &usage.surface_id,
                "window_7",
                &usage.nonce,
                now + A2UI_GLANCE_TTL_MS + 30_001,
            ),
            Err(A2UiError::SurfaceNotFound(_))
        ));

        // Clicking an action WHILE active_glance is visible clears BOTH active_glance and drawer!
        let monitors = build_monitor_control_surface(&[MonitorSurfaceRow {
            name: "DP-1".to_string(),
            description: None,
            resolution: "2560x1440".to_string(),
            scale: None,
            position: None,
            focused: true,
            mirrored: false,
        }])
        .unwrap();
        reg.register_response_surface_at(
            monitors.clone(),
            SurfacePayload::MonitorQuickControl,
            None,
            true,
            now + 50_000,
        )
        .unwrap();
        assert!(reg.active_glance_at(now + 51_000).is_some());

        let act = reg
            .resolve_action_at(
                &monitors.surface_id,
                "swap_sides",
                &monitors.nonce,
                now + 52_000,
            )
            .unwrap();
        assert_eq!(act.action_id, "swap_sides");
        assert_eq!(act.payload, SurfacePayload::MonitorQuickControl);
        let (_, drawer_empty, glance_empty) = reg.snapshot_with_glance_at(now + 52_001);
        assert!(drawer_empty.is_empty());
        assert!(glance_empty.is_none());

        // show_glance = false puts card in drawer without touching active_glance,
        // and clear_glance() only clears glance while preserving drawer.
        let card1 = build_weather_status_surface("Card 1", "", &[], Some(90)).unwrap();
        let card2 = build_weather_status_surface("Card 2", "", &[], Some(80)).unwrap();
        reg.register_response_surface_at(
            card1.clone(),
            SurfacePayload::InfoCard,
            None,
            true,
            now + 60_000,
        )
        .unwrap();
        reg.register_response_surface_at(
            card2.clone(),
            SurfacePayload::InfoCard,
            None,
            false,
            now + 61_000,
        )
        .unwrap();
        assert_eq!(
            reg.active_glance_at(now + 61_500).unwrap().surface_id,
            card1.surface_id
        );
        assert!(reg.clear_glance());
        assert!(reg.active_glance_at(now + 61_600).is_none());
        assert_eq!(reg.snapshot_at(now + 61_600).1.len(), 2);
    }

    fn measure_component_tree(components: &[A2UiComponent]) -> (usize, usize) {
        fn walk(comp: &A2UiComponent, depth: usize, total: &mut usize, max_depth: &mut usize) {
            *total += 1;
            if depth > *max_depth {
                *max_depth = depth;
            }
            match comp {
                A2UiComponent::Card { children, .. }
                | A2UiComponent::Column { children, .. }
                | A2UiComponent::Row { children, .. } => {
                    for child in children {
                        walk(child, depth + 1, total, max_depth);
                    }
                }
                _ => {}
            }
        }
        let mut total = 0usize;
        let mut max_depth = 0usize;
        for comp in components {
            walk(comp, 1, &mut total, &mut max_depth);
        }
        (total, max_depth)
    }

    fn sample_file_item(idx: usize, kind: &str, previewable: bool) -> FileResultCardItem {
        let ext = match kind {
            "document" if previewable => "md",
            "document" => "pdf",
            "video" => "mkv",
            "audio" => "flac",
            "image" => "png",
            "archive" => "zip",
            _ => "txt",
        };
        let name = format!("Item_{idx}.{ext}");
        FileResultCardItem {
            path: format!("/home/orca/Documents/secret_canonical_dir/{name}"),
            display_path: format!("~/Documents/{name}"),
            name,
            parent_display: "~/Documents".to_string(),
            kind: kind.to_string(),
            size_label: format!("{} KB", (idx + 1) * 128),
            modified_label: "2h ago".to_string(),
            previewable,
            snippet: Some(format!("Matched snippet #{idx} with \x07ctrl\u{202E} text")),
        }
    }

    #[test]
    fn file_results_builder_handles_single_previewable_non_previewable_empty_and_max_budget_5_items(
    ) {
        let nonce = generate_nonce();

        // 1. Single previewable file detail card.
        let single_md = sample_file_item(0, "document", true);
        let s1 = build_file_results_surface("notes", std::slice::from_ref(&single_md), &nonce)
            .expect("single previewable file results must build");
        let a1 = validate_surface(&s1).expect("single previewable surface must validate");
        assert_eq!(s1.category, "quick_control");
        assert_eq!(s1.category_kind(), Some(A2UiCategory::QuickControl));
        assert_eq!(s1.placement, A2UiPlacement::Drawer);
        assert_eq!(s1.risk.as_deref(), Some("low"));
        assert_eq!(s1.nonce, nonce);
        assert_eq!(s1.expires_at_ms, None);
        assert!(a1.contains("open_0"));
        assert!(a1.contains("preview_0"));
        assert!(a1.contains("reveal_0"));
        assert!(a1.contains("dismiss"));
        assert_eq!(a1.len(), 4);

        let j1 = serde_json::to_string(&s1).unwrap();
        assert!(j1.contains("\"type\":\"badge\""));
        assert!(j1.contains("\"key\":\"File\""));
        assert!(j1.contains("\"key\":\"Folder\""));
        assert!(j1.contains("\"key\":\"Size\""));
        assert!(j1.contains("\"key\":\"Modified\""));
        assert!(j1.contains("\"type\":\"copy_button\""));
        assert!(j1.contains("~/Documents/Item_0.md"));
        assert!(j1.contains("Matched snippet #0"));
        assert!(!j1.contains('\u{202E}'));
        assert!(!j1.contains('\x07'));
        // Canonical path is kept strictly in SurfacePayload, never rendered raw.
        assert!(!j1.contains("secret_canonical_dir"));

        // 2. Single non-previewable file (PDF & video): preview_0 MUST be omitted.
        for kind in ["document", "video"] {
            let item = sample_file_item(0, kind, false);
            let s_np = build_file_results_surface(
                "resume",
                std::slice::from_ref(&item),
                &generate_nonce(),
            )
            .expect("non-previewable file results must build");
            let a_np = validate_surface(&s_np).unwrap();
            assert!(a_np.contains("open_0"));
            assert!(
                !a_np.contains("preview_0"),
                "non-previewable {kind} must not expose preview_0"
            );
            assert!(a_np.contains("reveal_0"));
            assert!(a_np.contains("dismiss"));
            assert_eq!(a_np.len(), 3);
        }

        // 3. Empty hit list still produces a valid surface with dismiss only.
        let s_empty = build_file_results_surface("nothing", &[], &generate_nonce()).unwrap();
        let a_empty = validate_surface(&s_empty).unwrap();
        assert_eq!(a_empty.len(), 1);
        assert!(a_empty.contains("dismiss"));

        // 4. 7 previewable hits -> capped strictly at 5, well within MAX_COMPONENTS=64 & MAX_DEPTH=6!
        let seven_items: Vec<FileResultCardItem> = (0..7)
            .map(|i| sample_file_item(i, "document", true))
            .collect();
        let s5 = build_file_results_surface("project docs", &seven_items, &generate_nonce())
            .expect("5-item previewable card must build");
        let a5 = validate_surface(&s5).expect("5-item previewable card must validate");
        let (comp_count, max_depth) = measure_component_tree(&s5.components);
        assert!(
            comp_count <= A2UI_MAX_COMPONENTS,
            "5-item card component count {comp_count} exceeded {A2UI_MAX_COMPONENTS}"
        );
        assert!(
            max_depth <= A2UI_MAX_DEPTH,
            "5-item card depth {max_depth} exceeded {A2UI_MAX_DEPTH}"
        );
        for i in 0..5 {
            assert!(a5.contains(&format!("open_{i}")));
            assert!(a5.contains(&format!("preview_{i}")));
            assert!(a5.contains(&format!("reveal_{i}")));
        }
        assert!(!a5.contains("open_5"));
        assert!(!a5.contains("preview_5"));
        assert!(!a5.contains("reveal_5"));
        assert!(a5.contains("dismiss"));

        let j5 = serde_json::to_string(&s5).unwrap();
        assert!(j5.contains("#1 Item_0.md"));
        assert!(j5.contains("#5 Item_4.md"));
        assert!(!j5.contains("#6 Item_5.md"));
        assert!(j5.contains("\"type\":\"list_row\""));
        assert!(j5.contains("\"type\":\"copy_button\""));
        assert!(!j5.contains("secret_canonical_dir"));

        // Invalid nonce rejected by builder.
        assert_eq!(
            build_file_results_surface("notes", std::slice::from_ref(&single_md), "bad-nonce"),
            Err(A2UiError::InvalidNonce)
        );
    }

    #[test]
    fn file_preview_builder_sanitizes_bounds_truncation_and_rejects_invalid_nonce() {
        let nonce = generate_nonce();
        let normal = build_file_preview_surface(
            "notes.md",
            "~/Documents/notes.md",
            "document",
            "# Heading\r\nHello <world>\tfrom Orca\0\x07\u{202E}",
            false,
            &nonce,
        )
        .expect("normal file preview must build");
        let actions = validate_surface(&normal).expect("normal file preview must validate");
        assert_eq!(normal.category, "info_card");
        assert_eq!(normal.category_kind(), Some(A2UiCategory::InfoCard));
        assert_eq!(normal.placement, A2UiPlacement::Drawer);
        assert_eq!(normal.risk.as_deref(), Some("low"));
        assert_eq!(normal.nonce, nonce);
        assert!(actions.contains("open_editor"));
        assert!(actions.contains("reveal"));
        assert!(actions.contains("dismiss"));
        assert_eq!(actions.len(), 3);

        let j_norm = serde_json::to_string(&normal).unwrap();
        assert!(j_norm.contains("\"type\":\"badge\""));
        assert!(j_norm.contains("\"key\":\"Path\""));
        assert!(j_norm.contains("\"type\":\"code_block\""));
        assert!(j_norm.contains("\"type\":\"copy_button\""));
        assert!(j_norm.contains("<world>"));
        assert!(!j_norm.contains('\0'));
        assert!(!j_norm.contains('\x07'));
        assert!(!j_norm.contains('\u{202E}'));
        assert!(!j_norm.contains("Preview truncated — open in editor for full file"));

        // Truncated flag + overlong multi-line content bounded to MAX_CODE_BLOCK_CHARS / MAX_CODE_BLOCK_LINES.
        let huge_content = (0..120)
            .map(|i| format!("line {i:03}: {}", "x".repeat(80)))
            .collect::<Vec<_>>()
            .join("\n");
        let trunc = build_file_preview_surface(
            "huge.log",
            "~/Documents/huge.log",
            "document_badge_that_is_way_longer_than_32_characters_total",
            &huge_content,
            true,
            &generate_nonce(),
        )
        .expect("truncated file preview must build");
        validate_surface(&trunc).expect("truncated file preview must validate");
        let j_trunc = serde_json::to_string(&trunc).unwrap();
        assert!(j_trunc.contains("Preview truncated — open in editor for full file"));

        // Whitespace-only content cleanly omits CopyButton instead of failing validation.
        let blank = build_file_preview_surface(
            "empty.txt",
            "~/Documents/empty.txt",
            "text",
            "   \n\t  ",
            false,
            &generate_nonce(),
        )
        .expect("whitespace-only preview must build");
        validate_surface(&blank).unwrap();
        let j_blank = serde_json::to_string(&blank).unwrap();
        assert!(!j_blank.contains("\"type\":\"copy_button\""));

        // Invalid nonce fails closed.
        assert_eq!(
            build_file_preview_surface("notes.md", "~/notes.md", "text", "hi", false, "short"),
            Err(A2UiError::InvalidNonce)
        );
    }

    #[test]
    fn registry_strictly_validates_file_results_and_file_preview_actions_and_nonces() {
        let reg = SurfaceRegistry::new();
        let now = 1_700_000_000_000;

        // 2-item results: item 0 is previewable (.md), item 1 is NOT previewable (.pdf).
        let items = vec![
            sample_file_item(0, "document", true),
            sample_file_item(1, "document", false),
        ];
        let payload = file_results_payload(&items);
        assert_eq!(
            payload.default_dedup_key().as_deref(),
            Some("category:file_results")
        );
        assert!(payload.is_action_allowed("open_0"));
        assert!(payload.is_action_allowed("preview_0"));
        assert!(payload.is_action_allowed("reveal_0"));
        assert!(payload.is_action_allowed("open_1"));
        assert!(!payload.is_action_allowed("preview_1"));
        assert!(payload.is_action_allowed("reveal_1"));
        assert!(!payload.is_action_allowed("open_2"));
        assert!(!payload.is_action_allowed("preview_2"));
        assert!(!payload.is_action_allowed("reveal_2"));
        assert!(!payload.is_action_allowed("open_5"));
        assert!(payload.is_action_allowed("dismiss"));

        let s = build_file_results_surface("docs", &items, &generate_nonce()).unwrap();
        assert_eq!(s.expires_at_ms, None);
        reg.register_response_surface_at(s.clone(), payload.clone(), None, true, now)
            .unwrap();

        // Glance honors the 20s FileResults TTL while the Drawer card remains persistent (None).
        let (_, drawer_15s, glance_15s) = reg.snapshot_with_glance_at(now + 15_000);
        let glance = glance_15s.expect("active glance at 15s");
        assert_eq!(glance.surface_id, s.surface_id);
        assert_eq!(glance.expires_at_ms, Some(now + A2UI_FILE_RESULTS_TTL_MS));
        assert_eq!(drawer_15s.len(), 1);
        assert_eq!(drawer_15s[0].expires_at_ms, None);

        // After 20s TTL: Glance expires cleanly, while the FileResults card STILL persists in Drawer!
        let (_, drawer_25s, glance_25s) =
            reg.snapshot_with_glance_at(now + A2UI_FILE_RESULTS_TTL_MS + 5_000);
        assert!(
            glance_25s.is_none(),
            "FileResults glance must expire after 20s"
        );
        assert_eq!(
            drawer_25s.len(),
            1,
            "FileResults card must persist in drawer_surfaces after glance expires"
        );

        // Wrong nonce rejected without consuming.
        assert_eq!(
            reg.consume_action_at(&s.surface_id, "open_0", &"0".repeat(32), now + 25_000),
            Err(A2UiError::InvalidNonce)
        );

        // Non-previewable preview_1 and out-of-bounds indices rejected without consuming.
        for bad_action in [
            "preview_1",
            "open_2",
            "preview_2",
            "reveal_2",
            "open_5",
            "open_editor",
        ] {
            assert!(
                matches!(
                    reg.consume_action_at(&s.surface_id, bad_action, &s.nonce, now + 25_000),
                    Err(A2UiError::ActionNotAllowed { .. })
                ),
                "expected ActionNotAllowed for '{bad_action}'"
            );
        }

        // Defense-in-depth: even if a crafted surface declared a `preview_1` button while payload
        // marks previewable[1] = false, SurfaceRegistry STILL rejects `preview_1`!
        let mut forged = build_file_results_surface(
            "docs",
            &[
                sample_file_item(0, "document", true),
                sample_file_item(1, "document", true),
            ],
            &generate_nonce(),
        )
        .unwrap();
        forged.surface_id = generate_surface_id("forged_file_results");
        reg.register_at(
            forged.clone(),
            SurfacePayload::FileResults {
                paths: vec![
                    "/home/orca/a.md".to_string(),
                    "/home/orca/b.pdf".to_string(),
                ],
                previewable: vec![true, false],
            },
            None,
            now + 25_100,
        )
        .unwrap();
        assert!(matches!(
            reg.consume_action_at(&forged.surface_id, "preview_1", &forged.nonce, now + 25_101),
            Err(A2UiError::ActionNotAllowed { .. })
        ));

        // Valid preview_0 on `s` STILL resolves from Drawer after Glance expiry and consumes nonce.
        let consumed = reg
            .consume_action_at(&s.surface_id, "preview_0", &s.nonce, now + 25_200)
            .expect("valid preview_0 must succeed from Drawer after glance expiry");
        assert_eq!(consumed.action_id, "preview_0");
        assert_eq!(
            consumed.payload.resolve_file_results_action("preview_0"),
            Some(("preview", items[0].path.as_str()))
        );
        // Replay rejected immediately.
        assert!(matches!(
            reg.consume_action_at(&s.surface_id, "preview_0", &s.nonce, now + 25_201),
            Err(A2UiError::SurfaceNotFound(_))
        ));

        // Explicit custom Glance TTL helper keeps Drawer persistent while bounding Glance.
        let s_custom = build_file_results_surface("custom", &items, &generate_nonce()).unwrap();
        reg.register_response_surface_with_ttl_at(
            s_custom.clone(),
            payload,
            Some("custom:file_results".to_string()),
            true,
            Some(5_000),
            now + 30_000,
        )
        .unwrap();
        assert!(reg.active_glance_at(now + 34_999).is_some());
        assert!(reg.active_glance_at(now + 35_000).is_none());
        assert!(reg
            .snapshot_at(now + 35_000)
            .1
            .iter()
            .any(|surf| surf.surface_id == s_custom.surface_id));

        // FilePreview registration, deduplication, and strict action validation.
        let preview_payload = SurfacePayload::FilePreview {
            path: items[0].path.clone(),
        };
        assert_eq!(
            preview_payload.default_dedup_key().as_deref(),
            Some("category:file_preview")
        );
        assert!(preview_payload.is_action_allowed("open_editor"));
        assert!(preview_payload.is_action_allowed("reveal"));
        assert!(preview_payload.is_action_allowed("dismiss"));
        assert!(!preview_payload.is_action_allowed("open_0"));
        assert!(!preview_payload.is_action_allowed("delete"));

        let p1 = build_file_preview_surface(
            "a.md",
            "~/Documents/a.md",
            "document",
            "hello",
            false,
            &generate_nonce(),
        )
        .unwrap();
        let p2 = build_file_preview_surface(
            "b.md",
            "~/Documents/b.md",
            "document",
            "world",
            false,
            &generate_nonce(),
        )
        .unwrap();
        reg.register_response_surface_at(
            p1.clone(),
            preview_payload.clone(),
            None,
            true,
            now + 400,
        )
        .unwrap();
        reg.register_response_surface_at(p2.clone(), preview_payload, None, true, now + 401)
            .unwrap();
        // p2 deduplicated p1 via category:file_preview.
        assert!(matches!(
            reg.consume_action_at(&p1.surface_id, "dismiss", &p1.nonce, now + 402),
            Err(A2UiError::SurfaceNotFound(_))
        ));
        assert!(matches!(
            reg.consume_action_at(&p2.surface_id, "open_0", &p2.nonce, now + 402),
            Err(A2UiError::ActionNotAllowed { .. })
        ));
        let opened = reg
            .consume_action_at(&p2.surface_id, "open_editor", &p2.nonce, now + 403)
            .expect("open_editor must succeed on FilePreview");
        assert_eq!(opened.action_id, "open_editor");
        assert_eq!(
            opened.payload,
            SurfacePayload::FilePreview {
                path: items[0].path.clone()
            }
        );
    }

    #[test]
    fn file_index_status_builder_and_registry_enforce_bounds_states_and_actions() {
        let reg = SurfaceRegistry::new();
        let now = 1_700_000_000_000;

        // 1. Ready state with 8 roots (must cap cleanly to 6) + 0 degraded dirs.
        let ready_input = FileIndexStatusCardInput {
            state: "ready".to_string(),
            roots_done: 6,
            roots_total: 6,
            total_files: 120,
            total_folders: 30,
            total_snippets: 42,
            watched_dirs: 6,
            degraded_dirs: 0,
            db_size_label: "1.4 MB".to_string(),
            last_scan_label: "just now".to_string(),
            per_root_counts: vec![
                ("~/Downloads".to_string(), 99),
                ("~/Work".to_string(), 33),
                ("~/Documents".to_string(), 12),
                ("~/Pictures".to_string(), 4),
                ("~/Videos".to_string(), 1),
                ("~/Music".to_string(), 1),
                ("~/ExtraRoot7".to_string(), 5),
                ("~/ExtraRoot8".to_string(), 2),
            ],
        };
        let nonce_ready = generate_nonce();
        let s_ready = build_file_index_status_surface(&ready_input, &nonce_ready)
            .expect("ready FileIndexStatus surface must build");
        let actions = validate_surface(&s_ready).expect("ready surface must validate");
        assert_eq!(s_ready.category, "info_card");
        assert_eq!(s_ready.category_kind(), Some(A2UiCategory::InfoCard));
        assert_eq!(s_ready.placement, A2UiPlacement::Drawer);
        assert_eq!(s_ready.risk.as_deref(), Some("low"));
        assert_eq!(s_ready.expires_at_ms, None);
        assert_eq!(s_ready.nonce, nonce_ready);
        assert!(actions.contains("reindex"));
        assert!(actions.contains("dismiss"));
        assert_eq!(actions.len(), 2);

        let (comp_count, max_depth) = measure_component_tree(&s_ready.components);
        assert!(comp_count <= A2UI_MAX_COMPONENTS, "comp_count={comp_count}");
        assert!(max_depth <= A2UI_MAX_DEPTH, "max_depth={max_depth}");

        let j_ready = serde_json::to_string(&s_ready).unwrap();
        assert!(j_ready.contains("\"label\":\"Ready\""));
        assert!(j_ready.contains("\"tone\":\"success\""));
        assert!(j_ready.contains("\"label\":\"Index Coverage\""));
        assert!(j_ready.contains("\"value\":100"));
        assert!(j_ready.contains("\"value_text\":\"6/6 folders\""));
        assert!(j_ready.contains("\"label\":\"Files\""));
        assert!(j_ready.contains("\"label\":\"Folders\""));
        assert!(j_ready.contains("\"label\":\"Doc Snippets\""));
        assert!(j_ready.contains("\"label\":\"Live Watches\""));
        assert!(j_ready.contains("\"key\":\"Database\""));
        assert!(j_ready.contains("\"value\":\"1.4 MB\""));
        assert!(j_ready.contains("\"key\":\"Last Scan\""));
        assert!(!j_ready.contains("\"key\":\"Degraded\""));
        assert!(j_ready.contains("~/Downloads"));
        assert!(j_ready.contains("99 items"));
        assert!(j_ready.contains("~/Work"));
        assert!(j_ready.contains("33 items"));
        assert!(j_ready.contains("1 item"));
        assert!(
            !j_ready.contains("~/ExtraRoot7"),
            "per_root_counts must cap strictly at 6"
        );
        assert!(j_ready.contains("\"action_id\":\"reindex\""));
        assert!(j_ready.contains("\"label\":\"Reindex Now\""));
        assert!(j_ready.contains("\"action_id\":\"dismiss\""));

        // 2. Scanning state with degraded dirs & dirty control/bidi chars.
        let scan_input = FileIndexStatusCardInput {
            state: "scanning".to_string(),
            roots_done: 3,
            roots_total: 6,
            total_files: 50,
            total_folders: 10,
            total_snippets: 8,
            watched_dirs: 3,
            degraded_dirs: 2,
            db_size_label: "512 KB\x07\u{202E}".to_string(),
            last_scan_label: "scanning...\n".to_string(),
            per_root_counts: vec![("~/Downloads\u{202E}".to_string(), 40)],
        };
        let s_scan = build_file_index_status_surface(&scan_input, &generate_nonce())
            .expect("scanning FileIndexStatus surface must build");
        validate_surface(&s_scan).expect("scanning surface must validate");
        let j_scan = serde_json::to_string(&s_scan).unwrap();
        assert!(j_scan.contains("\"label\":\"Indexing 3/6\""));
        assert!(j_scan.contains("\"tone\":\"accent\""));
        assert!(j_scan.contains("\"value\":50"));
        assert!(j_scan.contains("\"value_text\":\"3/6 folders\""));
        assert!(j_scan.contains("\"key\":\"Degraded\""));
        assert!(j_scan.contains("2 watched directories degraded"));
        assert!(!j_scan.contains('\u{202E}'));
        assert!(!j_scan.contains('\x07'));

        // 3. Idle state with zero roots.
        let idle_input = FileIndexStatusCardInput {
            state: "idle".to_string(),
            roots_done: 0,
            roots_total: 0,
            total_files: 0,
            total_folders: 0,
            total_snippets: 0,
            watched_dirs: 0,
            degraded_dirs: 0,
            db_size_label: "".to_string(),
            last_scan_label: "".to_string(),
            per_root_counts: vec![],
        };
        let s_idle = build_file_index_status_surface(&idle_input, &generate_nonce())
            .expect("idle FileIndexStatus surface must build");
        validate_surface(&s_idle).expect("idle surface must validate");
        let j_idle = serde_json::to_string(&s_idle).unwrap();
        assert!(j_idle.contains("\"label\":\"Idle\""));
        assert!(j_idle.contains("\"tone\":\"muted\""));
        assert!(j_idle.contains("\"value\":0"));

        // 4. Invalid nonce fails closed.
        assert_eq!(
            build_file_index_status_surface(&ready_input, "bad-nonce"),
            Err(A2UiError::InvalidNonce)
        );

        // 5. SurfacePayload::FileIndexStatus dedup key, Glance TTL (12s), and strict action check.
        let payload = SurfacePayload::FileIndexStatus;
        assert_eq!(
            payload.default_dedup_key().as_deref(),
            Some("category:file_index_status")
        );
        assert_eq!(payload.default_glance_ttl_ms(), A2UI_GLANCE_TTL_MS);
        assert!(payload.is_action_allowed("reindex"));
        assert!(payload.is_action_allowed("dismiss"));
        assert!(!payload.is_action_allowed("open_0"));
        assert!(!payload.is_action_allowed("delete"));

        reg.register_response_surface_at(s_ready.clone(), payload.clone(), None, true, now)
            .unwrap();
        // Glance expires after 12s while Drawer persists!
        assert!(reg.active_glance_at(now + A2UI_GLANCE_TTL_MS - 1).is_some());
        assert!(reg.active_glance_at(now + A2UI_GLANCE_TTL_MS).is_none());
        assert_eq!(reg.snapshot_at(now + A2UI_GLANCE_TTL_MS).1.len(), 1);

        // Re-registering deduplicates cleanly via category:file_index_status.
        reg.register_response_surface_at(s_scan.clone(), payload, None, true, now + 100)
            .unwrap();
        assert!(matches!(
            reg.consume_action_at(&s_ready.surface_id, "reindex", &s_ready.nonce, now + 101),
            Err(A2UiError::SurfaceNotFound(_))
        ));
        assert!(matches!(
            reg.consume_action_at(&s_scan.surface_id, "open_0", &s_scan.nonce, now + 101),
            Err(A2UiError::ActionNotAllowed { .. })
        ));
        let consumed = reg
            .consume_action_at(&s_scan.surface_id, "reindex", &s_scan.nonce, now + 102)
            .expect("reindex action must consume valid nonce");
        assert_eq!(consumed.action_id, "reindex");
        assert_eq!(consumed.payload, SurfacePayload::FileIndexStatus);
    }

    #[test]
    fn r2_file_results_total_count_subtitle_and_preserve_drawer_surface_with_fresh_nonce() {
        let five_items: Vec<FileResultCardItem> = (0..5)
            .map(|i| sample_file_item(i, "document", i == 0))
            .collect();

        // 5 items passed with untruncated total_count = 8 must report "Showing top 5 of 8 local matches".
        let s_trunc =
            build_file_results_surface_with_total("report", &five_items, 8, &generate_nonce())
                .expect("truncated file results must build");
        assert_eq!(
            s_trunc.subtitle.as_deref(),
            Some("Showing top 5 of 8 local matches")
        );

        // 5 items with exact total_count = 5 reports "5 local matches".
        let s_exact =
            build_file_results_surface_with_total("report", &five_items, 5, &generate_nonce())
                .expect("exact file results must build");
        assert_eq!(s_exact.subtitle.as_deref(), Some("5 local matches"));

        // Single visible item when total_count = 3 reports "Showing top 1 of 3 local matches".
        let s_one_of_three =
            build_file_results_surface_with_total("report", &five_items[..1], 3, &generate_nonce())
                .expect("1-of-3 file results must build");
        assert_eq!(
            s_one_of_three.subtitle.as_deref(),
            Some("Showing top 1 of 3 local matches")
        );

        // SurfaceRegistry dedup-key queries + preserve_drawer_surface_with_fresh_nonce:
        // old nonce replay stays strictly rejected while preserved card stays interactive.
        let reg = SurfaceRegistry::new();
        let payload = file_results_payload(&five_items);
        reg.register_response_surface_with_key(
            s_trunc.clone(),
            payload.clone(),
            Some("category:file_results".to_string()),
            true,
        )
        .unwrap();
        assert!(reg.has_active_dedup_key("category:file_results"));
        assert!(reg.active_glance_has_dedup_key("category:file_results"));

        let consumed = reg
            .consume_action(&s_trunc.surface_id, "reveal_0", &s_trunc.nonce)
            .expect("reveal_0 must consume");
        assert_eq!(consumed.surface.surface_id, s_trunc.surface_id);
        assert!(!reg.has_active_dedup_key("category:file_results"));

        let preserved = reg
            .preserve_drawer_surface_with_fresh_nonce(
                consumed.surface,
                consumed.payload,
                Some("category:file_results".to_string()),
                true,
            )
            .expect("preserve must succeed");
        assert_ne!(preserved.surface_id, s_trunc.surface_id);
        assert_ne!(preserved.nonce, s_trunc.nonce);
        assert!(reg.has_active_dedup_key("category:file_results"));
        assert!(reg.active_glance_has_dedup_key("category:file_results"));

        // Replay of old consumed nonce MUST still fail!
        assert!(reg
            .consume_action(&s_trunc.surface_id, "reveal_0", &s_trunc.nonce)
            .is_err());
        assert!(reg
            .consume_action(&preserved.surface_id, "reveal_0", &s_trunc.nonce)
            .is_err());

        // New nonce on preserved card works cleanly!
        let next = reg
            .consume_action(&preserved.surface_id, "preview_0", &preserved.nonce)
            .expect("preserved card must accept fresh nonce");
        assert_eq!(next.action_id, "preview_0");

        // Preserving with `show_glance: false` keeps the Drawer card active without setting Glance.
        let preserved_drawer_only = reg
            .preserve_drawer_surface_with_fresh_nonce(
                next.surface,
                next.payload,
                Some("category:file_results".to_string()),
                false,
            )
            .expect("drawer-only preserve must succeed");
        assert!(reg.has_active_dedup_key("category:file_results"));
        assert!(!reg.active_glance_has_dedup_key("category:file_results"));
        assert!(preserved_drawer_only
            .surface_id
            .starts_with("file_results_"));

        // Deterministic expiry check: once Glance TTL elapses, `active_glance_has_dedup_key_at`
        // turns false while `has_active_dedup_key_at` stays true for the persistent Drawer card.
        let now = Utc::now().timestamp_millis();
        let reg_ttl = SurfaceRegistry::new();
        let ttl_card =
            build_file_results_surface_with_total("report", &five_items, 8, &generate_nonce())
                .unwrap();
        reg_ttl
            .register_response_surface_at(
                ttl_card,
                payload,
                Some("category:file_results".to_string()),
                true,
                now,
            )
            .unwrap();
        assert!(reg_ttl.has_active_dedup_key_at("category:file_results", now + 1));
        assert!(reg_ttl.active_glance_has_dedup_key_at("category:file_results", now + 1));
        let after_glance_ttl = now + A2UI_FILE_RESULTS_TTL_MS + 1;
        assert!(reg_ttl.has_active_dedup_key_at("category:file_results", after_glance_ttl));
        assert!(!reg_ttl.active_glance_has_dedup_key_at("category:file_results", after_glance_ttl));
    }

    #[test]
    fn build_url_approval_surface_validates_sanitizes_markup_and_enforces_single_use_nonce() {
        let now = Utc::now().timestamp_millis();

        // 1. UnmentionedUrl surface with hostile markup, bidi overrides, and control chars.
        let url_kind = UrlApprovalSurfaceKind::UnmentionedUrl {
            tool_name: "browser_act".to_string(),
            host: "<b>example-airline.example\u{202E}</b>\n".to_string(),
            url: "https://example-airline.example/status?ref=<script>AB12CD</script>".to_string(),
            goal: Some("Look up <i>AB12CD</i>\tstatus".to_string()),
        };
        let url_surface = build_url_approval_surface(&url_kind, now);
        assert!(
            validate_surface(&url_surface).is_ok(),
            "UnmentionedUrl approval surface must pass validate_surface"
        );
        assert_eq!(url_surface.placement, A2UiPlacement::Overlay);
        assert_eq!(url_surface.category, "approval");
        assert!(url_surface.surface_id.starts_with("url_approval_"));
        assert_eq!(url_surface.risk.as_deref(), Some("medium"));
        assert_eq!(url_surface.expires_at_ms, Some(now + A2UI_APPROVAL_TTL_MS));
        assert_eq!(url_surface.nonce.len(), 32);
        assert!(url_surface
            .nonce
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));

        let json_str = serde_json::to_string(&url_surface).unwrap();
        assert!(
            !json_str.contains('<'),
            "raw '<' markup must be neutralized"
        );
        assert!(
            !json_str.contains('>'),
            "raw '>' markup must be neutralized"
        );
        assert!(
            !json_str.contains('\u{202E}'),
            "bidi override chars must be stripped"
        );
        assert!(json_str.contains("example-airline.example"));
        assert!(json_str.contains("\"action_id\":\"approve\""));
        assert!(json_str.contains("\"label\":\"Allow\""));
        assert!(json_str.contains("\"hotkey\":\"enter\""));
        assert!(json_str.contains("\"action_id\":\"deny\""));
        assert!(json_str.contains("\"label\":\"Deny\""));
        assert!(json_str.contains("\"hotkey\":\"escape\""));

        // 2. PostReadBrowserAct surface validation & sanitization.
        let act_kind = UrlApprovalSurfaceKind::PostReadBrowserAct {
            domain: "example-airline.example".to_string(),
            origin: "https://example-airline.example".to_string(),
            goal: "Click <img src=x onerror=alert(1)> check booking AB12CD".to_string(),
        };
        let act_surface = build_url_approval_surface(&act_kind, now);
        assert!(
            validate_surface(&act_surface).is_ok(),
            "PostReadBrowserAct approval surface must pass validate_surface"
        );
        assert_eq!(act_surface.placement, A2UiPlacement::Overlay);
        assert_eq!(act_surface.risk.as_deref(), Some("high"));
        assert_ne!(act_surface.nonce, url_surface.nonce);
        let act_json = serde_json::to_string(&act_surface).unwrap();
        assert!(!act_json.contains('<'));
        assert!(!act_json.contains('>'));
        assert!(act_json.contains("AB12CD"));

        // 2b. PostReadBrowserBadgeClick surface validation & sanitization.
        let badge_kind = UrlApprovalSurfaceKind::PostReadBrowserBadgeClick {
            domain: "example-travel.example".to_string(),
            origin: "https://example-travel.example".to_string(),
            badge_num: 12,
        };
        let badge_surface = build_url_approval_surface(&badge_kind, now);
        assert!(
            validate_surface(&badge_surface).is_ok(),
            "PostReadBrowserBadgeClick approval surface must pass validate_surface"
        );
        assert_eq!(badge_surface.placement, A2UiPlacement::Overlay);
        assert_eq!(badge_surface.risk.as_deref(), Some("high"));
        let badge_json = serde_json::to_string(&badge_surface).unwrap();
        assert!(badge_json.contains("example-travel.example"));
        assert!(badge_json.contains("Click numbered badge #12"));

        // 3. Single-use nonce enforcement through SurfaceRegistry.
        let reg = SurfaceRegistry::new();
        reg.register(
            url_surface.clone(),
            SurfacePayload::BrowserActionApproval {
                pending_id: "pending-url-1".to_string(),
                tab_id: 0,
                origin: "https://example-airline.example".to_string(),
                action_summary: "browser_act: https://example-airline.example".to_string(),
                risk_reason: "Unmentioned external website".to_string(),
            },
            None,
        )
        .expect("register url approval overlay");

        assert!(
            reg.consume_action(
                &url_surface.surface_id,
                "unknown_action",
                &url_surface.nonce
            )
            .is_err(),
            "undeclared action_id must be rejected"
        );
        let consumed = reg
            .consume_action(&url_surface.surface_id, "approve", &url_surface.nonce)
            .expect("approve with valid nonce must succeed");
        assert_eq!(consumed.action_id, "approve");
        assert!(
            reg.consume_action(&url_surface.surface_id, "approve", &url_surface.nonce)
                .is_err(),
            "replaying consumed 128-bit nonce must fail"
        );
    }
}
