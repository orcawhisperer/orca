//! Validated zero-sudo action execution, backend traits, and untrusted-content wrappers.

use std::fmt;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::brain::BrainProvider;
use crate::browser::{
    BrowserGoalOutcome, BrowserMediaResult, BrowserSnapshot, BrowserTab, BrowserTabControlResult,
    ClickBadgeResult, CopyPageResult, HideBadgesResult, NavigateResult, ShowBadgesResult,
    SwitchTabResult,
};
use crate::ledger::MemoryItem;
use crate::memory::{ActiveTimer, VoiceRoutine};
use crate::metrics::UsageReport;
pub use crate::tool_policy::*;
use crate::types::{
    Config, GeminiConfig, JobDetail, JobSummary, JobsConfig, RuntimeMode, SubmitJobRequest,
    ToolResult,
};

mod browser_exec;
mod desktop;
mod dispatch;
mod intent;
pub(crate) use intent::expected_action;
mod moat_exec;
#[cfg(test)]
mod tests;

pub use desktop::{
    current_output_sink, parse_active_window_fullscreen_state, plan_fullscreen_ops,
    select_mpris_player, ActiveWindowFullscreenState, FullscreenOp, MprisPlayerInfo,
};
pub use dispatch::{execute_tool, execute_tool_with_privacy, redact_tool_result_for_ledger};
pub use moat_exec::{is_assistant_moat_tool_name, preview_timer_sentence};

/// Interactive Polkit-style approval request minted at the [`ActionExecutor`] boundary
/// when a narrowly-scoped browser or URL policy gate requires explicit human confirmation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UrlApprovalRequest {
    /// Clean untainted turn requesting `open_url`, `browser_navigate`, or
    /// `browser_act(start_url=...)` on an unmentioned `http`/`https` host.
    UnmentionedUrl {
        tool_name: String,
        url: String,
        host: String,
        registrable_domain: String,
        goal: Option<String>,
    },
    /// Same-origin `browser_act` (without `start_url` or `new_tab`) invoked after
    /// `browser_read_page`, `browser_act`, or `browser_badges(click)` tainted the turn with
    /// `BROWSER_CONTENT` only.
    PostReadBrowserAct {
        origin: String,
        domain: String,
        goal: String,
        tab_id: Option<i64>,
    },
    /// Same-origin `browser_badges(action="click")` invoked after `BROWSER_CONTENT` taint on the
    /// exact active/pinned browser tab and origin with zero non-browser taint.
    PostReadBrowserBadgeClick {
        origin: String,
        domain: String,
        badge_num: u32,
        tab_id: Option<i64>,
    },
}

/// Async human-approval requester wired by `orcad` (and mocks in unit tests) to display
/// a Polkit-style A2UI `ApprovalOverlay` (`Allow` / `Deny`) and await the user's decision.
#[async_trait]
pub trait UrlApprovalRequester: Send + Sync {
    async fn request_url_approval(
        &self,
        req: UrlApprovalRequest,
        cancel: &CancellationToken,
    ) -> Result<bool, String>;
}

/// Async backend interface implemented by `orcad`'s browser bridge (and mocks in unit tests)
/// for the 8 native browser tools (`browser_list_tabs`, `browser_read_page`, `browser_navigate`,
/// `browser_act`, `browser_badges`, `browser_copy_page`, `browser_switch_tab`, `browser_media`).
#[async_trait]
pub trait BrowserToolBackend: Send + Sync {
    /// Create a short-lived view for this operation. In-process mocks have
    /// no external active tab or transport to bind.
    fn for_input(
        &self,
        _active_since_ms: Option<i64>,
        _cancel: &CancellationToken,
    ) -> Option<Arc<dyn BrowserToolBackend>> {
        None
    }

    /// Read only a validated origin, for local authorization on a browser
    /// request. Never fall back to listing tabs or reading a page.
    async fn active_origin(&self) -> Option<String> {
        None
    }

    async fn list_tabs(&self) -> Result<Vec<BrowserTab>, String>;
    async fn read_page(&self, tab_id: Option<i64>) -> Result<BrowserSnapshot, String>;
    async fn navigate(&self, url: &str, tab_id: Option<i64>) -> Result<NavigateResult, String>;
    async fn run_goal(
        &self,
        goal: &str,
        tab_id: Option<i64>,
        start_url: Option<&str>,
        new_tab: bool,
    ) -> Result<BrowserGoalOutcome, String>;
    async fn show_badges(&self, tab_id: Option<i64>) -> Result<ShowBadgesResult, String>;
    async fn hide_badges(&self, tab_id: Option<i64>) -> Result<HideBadgesResult, String>;
    async fn click_badge(&self, num: u32, tab_id: Option<i64>) -> Result<ClickBadgeResult, String>;
    async fn copy_page(&self, tab_id: Option<i64>) -> Result<CopyPageResult, String>;
    async fn switch_tab(
        &self,
        tab_id: Option<i64>,
        query: Option<&str>,
    ) -> Result<SwitchTabResult, String>;
    async fn media_control(
        &self,
        tab_id: Option<i64>,
        tab_query: Option<&str>,
        action: &str,
        value: Option<f64>,
    ) -> Result<BrowserMediaResult, String>;
    async fn tab_control(
        &self,
        action: &str,
        tab_id: Option<i64>,
        tab_query: Option<&str>,
        force_pinned: bool,
        bypass_cache: bool,
    ) -> Result<BrowserTabControlResult, String>;
}

/// Outcome of submitting a voice/LLM-delegated job via [`JobToolBackend::submit_job`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubmitJobOutcome {
    /// Job was immediately queued/started by `JobManager`.
    Started(Box<JobSummary>),
    /// Write-enabled `execute` job is gated behind a trusted A2UI `ApprovalOverlay`
    /// (`jobs.require_execute_approval = true`). The single-use nonce is NEVER exposed here.
    AwaitingApproval {
        surface_id: String,
        harness: String,
        workdir: String,
        expires_in_secs: u64,
    },
}

/// Async backend interface implemented by `JobManager` (and mocks in unit tests) for the
/// three voice delegation tools (`delegate_task`, `get_job_details`, `control_job`).
#[async_trait]
pub trait JobToolBackend: Send + Sync {
    async fn submit_job(&self, req: SubmitJobRequest) -> Result<SubmitJobOutcome, String>;
    async fn get_job(&self, job_id: Option<&str>) -> Result<JobDetail, String>;
    async fn active_jobs(&self) -> Result<Vec<JobSummary>, String>;
    async fn cancel_job(&self, job_id: Option<&str>) -> Result<JobSummary, String>;
    async fn open_job_terminal(&self, job_id: Option<&str>) -> Result<JobSummary, String>;
    async fn submit_followup(
        &self,
        job_id: Option<&str>,
        message: &str,
        allow_execute: bool,
    ) -> Result<SubmitJobOutcome, String>;
}

/// Async backend interface implemented by `orcad` (and mocks in unit tests) for the
/// 10 Milestone 5 / 7B assistant-moat tools (`get_usage_metrics`, `memory_save`, `memory_list`,
/// `memory_recall`, `memory_forget`, `timer_set`, `timer_list`, `timer_cancel`, `routine_list`,
/// `routine_run`).
#[async_trait]
pub trait AssistantMoatBackend: Send + Sync {
    async fn get_usage_metrics(&self, window_days: Option<u32>) -> Result<UsageReport, String>;
    async fn memory_save(
        &self,
        category: &str,
        content: &str,
        pinned: bool,
    ) -> Result<MemoryItem, String>;
    async fn memory_list(
        &self,
        query: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MemoryItem>, String>;
    async fn memory_recall(
        &self,
        _query: &str,
        _include_turns: bool,
        _limit: usize,
    ) -> ActionOutcome {
        Err("Hybrid memory recall is not configured.".to_string())
    }
    async fn memory_forget(&self, query: &str) -> Result<Option<MemoryItem>, String>;
    async fn timer_set(
        &self,
        duration_secs: u64,
        label: Option<&str>,
    ) -> Result<ActiveTimer, String>;
    async fn timer_list(&self) -> Result<Vec<ActiveTimer>, String>;
    async fn timer_cancel(&self, target: Option<&str>) -> Result<Vec<ActiveTimer>, String>;
    async fn routine_list(&self) -> Result<Vec<VoiceRoutine>, String>;
    async fn routine_run(&self, name: &str) -> Result<(String, Vec<ToolResult>), String>;
}

/// Standard outcome tuple `(spoken_summary, optional_structured_json)` for tool implementations.
pub type ActionOutcome = Result<(String, Option<Value>), String>;

/// Async backend interface implemented by `orcad` (and mocks in unit tests) for the
/// 4 Milestone 7 local file tools (`file_find`, `file_open`, `file_preview`, `file_index_status`).
#[async_trait]
pub trait FileToolBackend: Send + Sync {
    async fn file_find(
        &self,
        _query: &str,
        _kind: Option<&str>,
        _folder: Option<&str>,
        _search_content: bool,
        _limit: usize,
    ) -> ActionOutcome {
        Err("Local file index is not configured.".to_string())
    }

    async fn file_open(&self, _path: &str, _reveal: bool) -> ActionOutcome {
        Err("Local file index is not configured.".to_string())
    }

    async fn file_preview(&self, _path: &str) -> ActionOutcome {
        Err("Local file index is not configured.".to_string())
    }

    async fn file_index_status(&self) -> ActionOutcome {
        Err("Local file index is not configured.".to_string())
    }
}

/// Wraps untrusted job output (`summary`, `steps`, `full_response`, `error_text`) in
/// `<untrusted_job_output>...</untrusted_job_output>` delimiters, escaping `<`/`>` to prevent
/// XML tag breakout and capping UTF-8 byte length cleanly.
pub fn wrap_untrusted_job_output(raw: &str, max_bytes: usize) -> (String, bool) {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c == '\n' || c == '\t' {
                c
            } else if c.is_control() {
                ' '
            } else {
                c
            }
        })
        .collect();
    let (capped, truncated) = cap_utf8_bytes(cleaned.trim(), max_bytes);
    let escaped = capped.replace('<', "&lt;").replace('>', "&gt;");
    (
        format!("<untrusted_job_output>{escaped}</untrusted_job_output>"),
        truncated,
    )
}

/// Wraps untrusted web page text in `<untrusted_web_content origin="...">...</untrusted_web_content>`,
/// escaping `<`/`>` and attribute quotes to prevent tag breakout and capping UTF-8 bytes cleanly.
pub fn wrap_untrusted_web_content(origin: &str, raw: &str, max_bytes: usize) -> (String, bool) {
    let safe_origin: String = origin
        .chars()
        .filter(|c| !c.is_control() && !matches!(c, '"' | '\'' | '<' | '>'))
        .take(256)
        .collect();
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c == '\n' || c == '\t' {
                c
            } else if c.is_control() {
                ' '
            } else {
                c
            }
        })
        .collect();
    let (capped, truncated) = cap_utf8_bytes(cleaned.trim(), max_bytes);
    let escaped = capped.replace('<', "&lt;").replace('>', "&gt;");
    (
        format!(
            "<untrusted_web_content origin=\"{safe_origin}\">{escaped}</untrusted_web_content>"
        ),
        truncated,
    )
}

/// Wraps untrusted local file metadata (filenames, display paths) in
/// `<untrusted_file_metadata>...</untrusted_file_metadata>`, stripping control/bidi chars and
/// escaping `<`/`>` to prevent XML breakout.
pub fn wrap_untrusted_file_metadata(raw: &str, max_bytes: usize) -> String {
    let cleaned: String = crate::files::sanitize_text_output(raw)
        .chars()
        .map(|c| if matches!(c, '\n' | '\t') { ' ' } else { c })
        .collect();
    let (capped, _) = cap_utf8_bytes(cleaned.trim(), max_bytes);
    let escaped = capped.replace('<', "&lt;").replace('>', "&gt;");
    format!("<untrusted_file_metadata>{escaped}</untrusted_file_metadata>")
}

/// Wraps untrusted local file content (FTS snippets or inline text previews) in
/// `<untrusted_file_content>...</untrusted_file_content>`, stripping unsafe control/bidi chars
/// and escaping `<`/`>` to prevent XML breakout.
pub fn wrap_untrusted_file_content(raw: &str, max_bytes: usize) -> (String, bool) {
    let cleaned = crate::files::sanitize_text_output(raw);
    let (capped, truncated) = cap_utf8_bytes(cleaned.trim(), max_bytes);
    let escaped = capped.replace('<', "&lt;").replace('>', "&gt;");
    (
        format!("<untrusted_file_content>{escaped}</untrusted_file_content>"),
        truncated,
    )
}

/// Wraps an untrusted recalled past-turn excerpt (transcript or reply returned by `memory_recall`)
/// in `<untrusted_recalled_turn>...</untrusted_recalled_turn>`, stripping bidi/control chars,
/// collapsing newlines/tabs to spaces, capping to `max_chars` Unicode scalar values, and escaping
/// `<`/`>` to prevent XML tag breakout.
pub fn wrap_untrusted_recalled_turn(text: &str, max_chars: usize) -> String {
    let cleaned: String = crate::files::sanitize_text_output(text)
        .chars()
        .map(|c| if matches!(c, '\n' | '\t') { ' ' } else { c })
        .collect();
    let trimmed = cleaned.trim();
    let capped: String = if max_chars == 0 {
        String::new()
    } else if trimmed.chars().count() > max_chars {
        if max_chars > 1 {
            let mut s: String = trimmed.chars().take(max_chars - 1).collect();
            s.push('…');
            s
        } else {
            trimmed.chars().take(1).collect()
        }
    } else {
        trimmed.to_string()
    };
    let escaped = capped.replace('<', "&lt;").replace('>', "&gt;");
    format!("<untrusted_recalled_turn>{escaped}</untrusted_recalled_turn>")
}

/// Executes validated zero-sudo desktop actions with strict allowlists, origin-based
/// `RiskClass` enforcement, and argv-only process spawning.
#[derive(Clone)]
pub struct ActionExecutor {
    pub(super) focus: Option<crate::context::FocusTarget>,
    pub(super) output_sink: Option<String>,
    pub(super) privacy_mode: bool,
    pub(super) screen_inspect_privacy_mode: bool,
    pub(super) memory_privacy_mode: bool,
    pub(super) runtime_mode: Arc<AtomicU8>,
    pub(super) send_window_title: bool,
    pub(super) send_open_apps: bool,
    pub(super) dry_run: bool,
    pub(super) gemini_cfg: Option<GeminiConfig>,
    pub(super) brain_provider: Option<Arc<std::sync::RwLock<Arc<dyn BrainProvider>>>>,
    pub(super) job_backend: Option<Arc<dyn JobToolBackend>>,
    pub(super) jobs_cfg: Option<JobsConfig>,
    pub(super) browser_backend: Option<Arc<dyn BrowserToolBackend>>,
    pub(super) url_approver: Option<Arc<dyn UrlApprovalRequester>>,
    pub(super) assistant_backend: Option<Arc<dyn AssistantMoatBackend>>,
    pub(super) file_backend: Option<Arc<dyn FileToolBackend>>,
}

impl fmt::Debug for ActionExecutor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ActionExecutor")
            .field("privacy_mode", &self.privacy_mode)
            .field(
                "screen_inspect_privacy_mode",
                &self.screen_inspect_privacy_mode,
            )
            .field("memory_privacy_mode", &self.memory_privacy_mode)
            .field("runtime_mode", &self.current_runtime_mode())
            .field("send_window_title", &self.send_window_title)
            .field("send_open_apps", &self.send_open_apps)
            .field("dry_run", &self.dry_run)
            .field("has_gemini_cfg", &self.gemini_cfg.is_some())
            .field("has_brain_provider", &self.brain_provider.is_some())
            .field("has_job_backend", &self.job_backend.is_some())
            .field("has_jobs_cfg", &self.jobs_cfg.is_some())
            .field("has_browser_backend", &self.browser_backend.is_some())
            .field("has_url_approver", &self.url_approver.is_some())
            .field("has_assistant_backend", &self.assistant_backend.is_some())
            .field("has_file_backend", &self.file_backend.is_some())
            .finish()
    }
}

impl Default for ActionExecutor {
    fn default() -> Self {
        Self::new(false)
    }
}

impl ActionExecutor {
    pub fn new(privacy_mode: bool) -> Self {
        Self {
            focus: None,
            output_sink: None,
            privacy_mode,
            screen_inspect_privacy_mode: privacy_mode,
            memory_privacy_mode: privacy_mode,
            runtime_mode: Arc::new(AtomicU8::new(RuntimeMode::Hybrid.to_u8())),
            send_window_title: false,
            send_open_apps: false,
            dry_run: false,
            gemini_cfg: None,
            brain_provider: None,
            job_backend: None,
            jobs_cfg: None,
            browser_backend: None,
            url_approver: None,
            assistant_backend: None,
            file_backend: None,
        }
    }

    pub fn from_config(config: &Config) -> Self {
        Self {
            focus: None,
            output_sink: None,
            privacy_mode: config.ledger.privacy_mode,
            screen_inspect_privacy_mode: config.ledger.privacy_mode,
            memory_privacy_mode: config.ledger.privacy_mode,
            runtime_mode: Arc::new(AtomicU8::new(config.runtime.mode.to_u8())),
            send_window_title: config.gemini.send_window_title,
            send_open_apps: config.gemini.send_open_apps,
            dry_run: false,
            gemini_cfg: Some(config.gemini.clone()),
            brain_provider: None,
            job_backend: None,
            jobs_cfg: Some(config.jobs.clone()),
            browser_backend: None,
            url_approver: None,
            assistant_backend: None,
            file_backend: None,
        }
    }

    /// Keep a relative follow-up on the original output, outside tool
    /// arguments, provider requests and the ledger.
    pub fn with_output_sink(mut self, sink: Option<&str>) -> Self {
        self.output_sink = sink.map(str::to_owned);
        self
    }

    /// Bind only the executor clone for this utterance. A missing or stale
    /// identity must never be replaced by the window focused after ASR.
    pub fn with_focus(mut self, focus: crate::context::FocusTarget) -> Self {
        self.focus = Some(focus);
        self
    }

    pub async fn requested_browser_origin(&self, cancel: &CancellationToken) -> Option<String> {
        let focus = self.focus.as_ref()?;
        let backend = self.browser_backend.as_ref()?;
        tokio::select! {
            biased;
            _ = cancel.cancelled() => None,
            origin = async {
                if !focus.browser_current().await { return None; }
                backend.for_input(Some(focus.started_ms()), cancel)?.active_origin().await
            } => origin,
        }
    }

    fn input_started_ms(&self) -> Option<i64> {
        self.focus
            .as_ref()
            .map(crate::context::FocusTarget::started_ms)
    }

    /// Attaches [`GeminiConfig`] for `screen_inspect` and `web_search` REST calls.
    pub fn with_gemini_config(mut self, cfg: GeminiConfig) -> Self {
        self.gemini_cfg = Some(cfg);
        self
    }

    /// Attaches a provider-agnostic [`BrainProvider`] for `screen_inspect` and `web_search`.
    /// When set, takes precedence over [`Self::with_gemini_config`].
    pub fn with_brain_provider(mut self, provider: Arc<dyn BrainProvider>) -> Self {
        self.brain_provider = Some(Arc::new(std::sync::RwLock::new(provider)));
        self
    }

    /// Attaches a live-swappable shared [`BrainProvider`] handle for `screen_inspect` and
    /// `web_search`. The current `Arc<dyn BrainProvider>` is always cloned out before `.await`.
    pub fn with_shared_brain_provider(
        mut self,
        provider: Arc<std::sync::RwLock<Arc<dyn BrainProvider>>>,
    ) -> Self {
        self.brain_provider = Some(provider);
        self
    }

    /// Configures whether `screen_inspect` refuses screenshot capture/upload under privacy mode.
    pub fn with_screen_inspect_privacy_mode(mut self, privacy_mode: bool) -> Self {
        self.screen_inspect_privacy_mode = privacy_mode;
        self
    }

    /// Configures whether personal memory tools (`memory_list`, `memory_save`, `memory_forget`)
    /// enforce privacy-mode redaction and block cloud `memory_list` without disabling in-memory
    /// `read_clipboard` grounding.
    pub fn with_memory_privacy_mode(mut self, privacy_mode: bool) -> Self {
        self.memory_privacy_mode = privacy_mode;
        self
    }

    /// Sets the static [`RuntimeMode`] enforced by this executor (e.g. [`RuntimeMode::Local`]
    /// hard-blocks cloud `web_search` and `screen_inspect`).
    pub fn with_runtime_mode(mut self, mode: RuntimeMode) -> Self {
        self.runtime_mode = Arc::new(AtomicU8::new(mode.to_u8()));
        self
    }

    /// Attaches a live-swappable shared atomic [`RuntimeMode`] handle (`RuntimeMode::to_u8`).
    pub fn with_shared_runtime_mode(mut self, mode: Arc<AtomicU8>) -> Self {
        self.runtime_mode = mode;
        self
    }

    /// Returns the currently active [`RuntimeMode`] observed by this executor.
    pub fn current_runtime_mode(&self) -> RuntimeMode {
        RuntimeMode::from_u8(self.runtime_mode.load(Ordering::Acquire))
    }

    /// Configures whether `get_desktop_status` may include `active_window_title` or `open_apps`
    /// when invoked by `ToolOrigin::Llm`.
    pub fn with_llm_context_privacy(
        mut self,
        send_window_title: bool,
        send_open_apps: bool,
    ) -> Self {
        self.send_window_title = send_window_title;
        self.send_open_apps = send_open_apps;
        self
    }

    /// Attaches an async background-job backend for `delegate_task`, `get_job_details`, and `control_job`.
    pub fn with_job_backend(mut self, backend: Arc<dyn JobToolBackend>) -> Self {
        self.job_backend = Some(backend);
        self
    }

    /// Attaches [`JobsConfig`] for smart `allowed_workdirs` resolution in `delegate_task`.
    pub fn with_jobs_config(mut self, cfg: JobsConfig) -> Self {
        self.jobs_cfg = Some(cfg);
        self
    }

    /// Attaches a native browser backend for `browser_*` tools.
    pub fn with_browser_backend(mut self, backend: Arc<dyn BrowserToolBackend>) -> Self {
        self.browser_backend = Some(backend);
        self
    }

    /// Attaches an interactive Polkit `ApprovalOverlay` requester for narrowly-scoped
    /// unmentioned-URL and post-read same-origin `browser_act` policy approvals.
    pub fn with_url_approval_requester(mut self, approver: Arc<dyn UrlApprovalRequester>) -> Self {
        self.url_approver = Some(approver);
        self
    }

    /// Returns `true` when an interactive [`UrlApprovalRequester`] is attached.
    pub fn has_url_approval_requester(&self) -> bool {
        self.url_approver.is_some()
    }

    /// Attaches the assistant-moat backend for usage metrics, personal memory, timers, and routines.
    pub fn with_assistant_backend(mut self, backend: Arc<dyn AssistantMoatBackend>) -> Self {
        self.assistant_backend = Some(backend);
        self
    }

    /// Attaches the local file discovery/open/preview backend for `file_find`, `file_open`, and `file_preview`.
    pub fn with_file_backend(mut self, backend: Arc<dyn FileToolBackend>) -> Self {
        self.file_backend = Some(backend);
        self
    }

    /// Enables dry-run execution (runs full validation & policy checks without spawning
    /// desktop side effects; intended for deterministic policy tests).
    pub fn with_dry_run(mut self, dry_run: bool) -> Self {
        self.dry_run = dry_run;
        self
    }

    pub fn privacy_mode(&self) -> bool {
        self.privacy_mode
    }
}
