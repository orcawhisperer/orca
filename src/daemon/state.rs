//! Core daemon runtime state grouped into cohesive sub-structs, plus live Brain/Glow swap and status helpers.
//!
//! # Lock Acquisition Hierarchy
//!
//! All locks inside [`DaemonState`] follow a strict acyclic hierarchy to guarantee zero deadlocks,
//! zero lock-order inversions, and zero `std::sync::{Mutex, RwLock}` guards held across `.await`:
//!
//! - **Level 0 — Coarse async serialization gates (`tokio::sync::Mutex`, never acquired while
//!   holding any Level 1–3 sync lock):**
//!   - **Strict order (`turn_mutex -> ptt -> config_swap_lock`):** [`BrainState::turn_mutex`] (`0a`, serializing voice/CLI
//!     turns, bare-wake prompts, and announcements) may acquire the PTT session gate, then
//!     [`DaemonState::config_swap_lock`]
//!     (`0b`, serializing live brain / glow / runtime-mode swaps and `config.toml` writes) during
//!     Tier-0 voice mode switching; `config_swap_lock` NEVER acquires `turn_mutex`, `ptt`, or
//!     `wake_hold`.
//!   - [`VoiceState::ptt`] (`PttSessionManager::session`) — serializes PTT hold/toggle/cancel sessions.
//!   - [`VoiceState::wake_hold`] (`WakeHoldState::inner`) — serializes wake-hold transitions (never held across `.await`).
//! - **Level 1 — Short-lived atomic snapshot locks (`std::sync::RwLock`, never held across `.await`,
//!   never nested with each other):**
//!   - [`BrainState::brain_runtime`] (`Arc<RwLock<BrainRuntime>>`) — single atomic `(provider, orchestrator)` handle
//!     also read by [`RuntimeBrainProviderProxy`] (`ActionExecutor`) and `DaemonBrowserBridge`.
//!   - [`DaemonState::live_config`] (`Arc<RwLock<Arc<Config>>>`) — single canonical live config snapshot
//!     accessed via [`DaemonState::config_snapshot`].
//! - **Level 2 — Short-lived daemon sync locks (`std::sync::Mutex`, never held across `.await`):**
//!   - **Strict pair order (`2a -> 2b`):** [`BrainState::session`] (`2a`) MUST always be acquired
//!     before [`BrainState::last_file_results`] (`2b`) whenever both are held together.
//!   - **Non-nested leaf daemon mutexes** (never held simultaneously with each other or `2a`/`2b`):
//!     - [`BrainState::thread_expiry_cancel`], [`BrainState::active_turn`], [`BrainState::last_volume`], [`BrainState::timer_prompt`]
//!     - [`VoiceState::live_conversation`], [`VoiceState::prewarmed_live`]
//!     - [`VoiceState::submap`] (`SubmapController::inner`), [`VoiceState::builtin_speaker_checked_at`],
//!       [`VoiceState::bluetooth_speaker_reprobe_cancel`], [`VoiceState::vad_session`] (blocking/capture
//!       threads or `try_lock` in `run_idle_reap_cycle` only)
//!     - [`UiSurfaceState::overlay_expiry_cancel`], [`UiSurfaceState::glance_expiry_cancel`],
//!       [`UiSurfaceState::routines_cache`]
//!     - [`DelegationState::last_announced_job_id`], [`DelegationState::pending_browser_approvals`],
//!       [`DelegationState::active_browser_cancels`]
//! - **Level 3 — Subsystem leaf locks (`orca` library internals):**
//!   - [`UiSurfaceState`] (`publisher`, `registry`, `timers`, `crash_triage`), [`StorageState`]
//!     (`ledger`, `file_index`, `embedder_onnx`), and [`DelegationState`] (`jobs`, `browser`).
//!   - All synchronous SQLite operations (`ledger`, `jobs`, `file_index`) invoked from async contexts
//!     MUST run inside `tokio::task::spawn_blocking` with no Level 1/2 lock held.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime};

use async_trait::async_trait;
use chrono::Utc;
use tokio::sync::{mpsc, Mutex as AsyncMutex};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use orca::a2ui::SurfaceRegistry;
use orca::actions::{
    gemini_tool_declarations_for_privacy_mode, is_browser_tool_name, is_file_tool_name,
    ActionExecutor,
};
use orca::asr::AsrEngine;
use orca::audio::{AudioDucker, AudioManager};
use orca::brain::{
    build_brain_for_runtime_mode, build_brain_from_config, BrainCapabilities, BrainError,
    BrainJsonOutput, BrainJsonRequest, BrainOrchestrator, BrainProvider, BrainRoundOutput,
    BrainRoundRequest, BrainTextOutput, BrainVisionOutput, BrainVisionRequest,
    BrainWebSearchOutput, BrainWebSearchRequest, CachingMode, GeminiProvider, ModelInfo,
    OrchestratorConfig,
};
use orca::browser::BrowserManager;
use orca::config::{
    brain_model_display_label, build_brain_options_with_env, build_candidate_brain_config,
    format_runtime_mode_label, is_cloud_live_configured_with_env, is_local_runtime_configured,
    is_shell_presence_plugin_present, persist_brain_selection, persist_glow_mode,
    persist_runtime_mode, should_send_desktop_toast, validate_brain_model_id, validate_config,
    CURATED_BRAIN_PRESETS,
};
use orca::decisions::{
    AuxiliaryDecisionGate, BrowserStepDecisionInput, BrowserStepVerdict, CrashTriageVerdict,
    DecisionClient, DecisionError, ScreenshotSafetyVerdict, TurnGate, TurnGateInput,
    TurnGateVerdict,
};
use orca::discourse::{PriorJobHint, SessionService, MAX_PRIOR_CONTEXT_JOBS};
use orca::embed::{EmbeddingBackend, OnnxEmbedder};
use orca::events::CrashTriageTracker;
use orca::files::FileIndex;
use orca::harness::sandbox::scrub_child_env_for_harness;
use orca::harness::SandboxConfig;
use orca::ipc::{DaemonStatus, IpcResponse, IPC_PROTOCOL_VERSION};
use orca::jobs::JobManager;
use orca::ledger::Ledger;
use orca::live::{LiveError, LiveThinkingLevel, PrewarmedLiveSession};
use orca::memory::{RoutineStore, TimerManager};
use orca::metrics::{
    build_usage_report_with_privacy, window_label_for_days, window_since_utc, UsageReport,
};
use orca::proc::{register_extra_scrubbed_env_var, tokio_command};
use orca::timing::{Stage, TurnTiming};
use orca::types::{
    BrainConfig, BrainProviderKind, Config, GeminiConfig, GlowMode, JobDetail, JobSummary,
    RuntimeMode, ToolSpec, TtsEngine,
};
use orca::ui_state::{UiBrainOption, UiStatePublisher, MAX_RECENT_JOBS};
use orca::wake::{SileroVadSession, WakeController};

use super::bridges::{
    spawn_background_embed_sync, DaemonBrowserApprovalRequester, EmbedSyncQueue, EmbedSyncRequest,
    PendingBrowserApprovals,
};
use super::file_surfaces::RecentFileSearchContext;
use super::input::{ActiveTurn, PttSessionManager, SubmapController, WakeHoldState};
use super::surfaces::{load_routines_from_disk, refresh_usage_summary_for, sync_surfaces_to_ui};

pub(crate) struct IpcBrowserCancelGuard {
    pub(crate) map: Arc<Mutex<HashMap<u64, CancellationToken>>>,
    pub(crate) id: u64,
}

impl Drop for IpcBrowserCancelGuard {
    fn drop(&mut self) {
        self.map
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.id);
    }
}

pub(crate) struct ActiveTurnGuard {
    pub(crate) state: Arc<DaemonState>,
    pub(crate) id: u64,
}

impl ActiveTurnGuard {
    pub(crate) fn set_timing(&self, timing: TurnTiming) {
        let mut slot = self
            .state
            .brain
            .active_turn
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(active) = slot.as_mut().filter(|a| a.id == self.id) {
            active.timing = timing;
        }
    }
}

impl Drop for ActiveTurnGuard {
    fn drop(&mut self) {
        self.state.clear_turn_cancel(self.id);
    }
}

/// Builds `orcad`'s child-process [`SandboxConfig`], including any validated active
/// `[brain].api_key_env` in `extra_scrub_env_vars` so custom brain credential environment
/// variables are stripped from delegated `agy`/`claude`/`codex` jobs and plain child processes.
pub(crate) fn build_daemon_sandbox_config(cfg: &Config) -> SandboxConfig {
    let mut sandbox_cfg = SandboxConfig::from_jobs_config(&cfg.jobs);
    if let Some(env_var) = cfg.effective_brain_api_key_env() {
        if !sandbox_cfg.extra_scrub_env_vars.contains(&env_var) {
            sandbox_cfg.extra_scrub_env_vars.push(env_var);
        }
    }
    sandbox_cfg
}

/// Registers configured custom credential environment variable names (`[brain].api_key_env` and
/// `[jobs].agy_gemini_api_key_env`) with `orca::proc` so every child process spawned across
/// `orcad` and its subsystems scrubs them globally.
pub(crate) fn register_daemon_scrubbed_env_vars(cfg: &Config) {
    if let Some(env_var) = cfg.effective_brain_api_key_env() {
        register_extra_scrubbed_env_var(env_var);
    }
    if let Some(ref agy_env_var) = cfg.jobs.agy_gemini_api_key_env {
        register_extra_scrubbed_env_var(agy_env_var);
    }
}

/// Constructs the active [`BrainProvider`] and [`BrainOrchestrator`] via
/// [`build_brain_for_runtime_mode`], falling back cleanly to an unconfigured Tier-0-only client
/// if configuration is malformed so `orcad` still boots safely for local Tier-0 commands with zero
/// unintended network calls.
pub(crate) fn build_daemon_brain_with_fallback(
    cfg: &Config,
) -> (
    Arc<dyn BrainProvider>,
    Arc<BrainOrchestrator>,
    Option<String>,
) {
    match build_brain_for_runtime_mode(cfg) {
        Ok((provider, orchestrator)) => (provider, orchestrator, None),
        Err(err) => {
            let err_msg = err.to_string();
            let fallback_cfg = GeminiConfig {
                api_key: None,
                ..GeminiConfig::default()
            };
            let fallback_provider: Arc<dyn BrainProvider> = Arc::new(
                GeminiProvider::new(fallback_cfg)
                    .expect("default unconfigured GeminiProvider must initialize"),
            );
            let fallback_orch = Arc::new(BrainOrchestrator::with_provider(
                Arc::clone(&fallback_provider),
                OrchestratorConfig::default(),
            ));
            (fallback_provider, fallback_orch, Some(err_msg))
        }
    }
}

/// Live runtime-mode wrapper over [`TurnGate`] and [`AuxiliaryDecisionGate`] enforcing hard
/// zero-cloud isolation whenever [`RuntimeMode::Local`] is active: reports `is_available() == false`
/// and returns `Err(DecisionError::Disabled)` for every Decisions API call without touching the
/// network.
pub(crate) struct RuntimeModeDecisionGate {
    inner_turn: Arc<dyn TurnGate>,
    inner_aux: Arc<dyn AuxiliaryDecisionGate>,
    runtime_mode: Arc<AtomicU8>,
}

impl RuntimeModeDecisionGate {
    pub(crate) fn new(client: Arc<DecisionClient>, runtime_mode: Arc<AtomicU8>) -> Self {
        let inner_turn: Arc<dyn TurnGate> = Arc::clone(&client) as Arc<dyn TurnGate>;
        let inner_aux: Arc<dyn AuxiliaryDecisionGate> = client as Arc<dyn AuxiliaryDecisionGate>;
        Self {
            inner_turn,
            inner_aux,
            runtime_mode,
        }
    }

    fn is_local(&self) -> bool {
        RuntimeMode::from_u8(self.runtime_mode.load(Ordering::Acquire)) == RuntimeMode::Local
    }
}

#[async_trait]
impl TurnGate for RuntimeModeDecisionGate {
    fn backend_id(&self) -> &'static str {
        if self.is_local() {
            "local_blocked"
        } else {
            self.inner_turn.backend_id()
        }
    }

    fn model_id(&self) -> &str {
        if self.is_local() {
            "disabled"
        } else {
            self.inner_turn.model_id()
        }
    }

    fn is_available(&self) -> bool {
        !self.is_local() && self.inner_turn.is_available()
    }

    async fn evaluate_turn_cancellable(
        &self,
        req: &TurnGateInput,
        cancel: &CancellationToken,
    ) -> Result<TurnGateVerdict, DecisionError> {
        if self.is_local() {
            return Err(DecisionError::Disabled);
        }
        self.inner_turn.evaluate_turn_cancellable(req, cancel).await
    }
}

#[async_trait]
impl AuxiliaryDecisionGate for RuntimeModeDecisionGate {
    fn backend_id(&self) -> &'static str {
        if self.is_local() {
            "local_blocked"
        } else {
            self.inner_aux.backend_id()
        }
    }

    fn model_id(&self) -> &str {
        if self.is_local() {
            "disabled"
        } else {
            self.inner_aux.model_id()
        }
    }

    fn is_available(&self) -> bool {
        !self.is_local() && self.inner_aux.is_available()
    }

    async fn evaluate_browser_step(
        &self,
        input: &BrowserStepDecisionInput,
        cancel: &CancellationToken,
    ) -> Result<BrowserStepVerdict, DecisionError> {
        if self.is_local() {
            return Err(DecisionError::Disabled);
        }
        self.inner_aux.evaluate_browser_step(input, cancel).await
    }

    async fn evaluate_screenshot_safety(
        &self,
        image_b64: &str,
        mime_type: &str,
        proposed_action: &str,
        cancel: &CancellationToken,
    ) -> Result<ScreenshotSafetyVerdict, DecisionError> {
        if self.is_local() {
            return Err(DecisionError::Disabled);
        }
        self.inner_aux
            .evaluate_screenshot_safety(image_b64, mime_type, proposed_action, cancel)
            .await
    }

    async fn evaluate_crash(
        &self,
        comm: &str,
        exe: &str,
        signal: &str,
        backtrace_excerpt: &str,
        cancel: &CancellationToken,
    ) -> Result<CrashTriageVerdict, DecisionError> {
        if self.is_local() {
            return Err(DecisionError::Disabled);
        }
        self.inner_aux
            .evaluate_crash(comm, exe, signal, backtrace_excerpt, cancel)
            .await
    }
}

pub(crate) fn brain_provider_display_name(provider_id: &str) -> &'static str {
    match provider_id {
        "gemini" => "Gemini",
        "anthropic" => "Anthropic",
        "openai" => "OpenAI",
        "openai_compatible" => "OpenAI-compatible",
        _ => "Brain",
    }
}

/// Active provider + orchestrator pair swapped atomically behind `Arc<RwLock<BrainRuntime>>`.
#[derive(Clone)]
pub(crate) struct BrainRuntime {
    pub(crate) provider: Arc<dyn BrainProvider>,
    pub(crate) orchestrator: Arc<BrainOrchestrator>,
}

/// Live [`BrainProvider`] proxy backed directly by the single canonical `Arc<RwLock<BrainRuntime>>`
/// lock so `ActionExecutor` (`screen_inspect`, `web_search`) always observes the exact provider
/// swapped atomically alongside `BrainOrchestrator`, without any second lock or split-brain window.
///
/// Every async method clones the active `Arc<dyn BrainProvider>` out of the `RwLock` before `.await`.
pub(crate) struct RuntimeBrainProviderProxy {
    brain_runtime: Arc<RwLock<BrainRuntime>>,
}

impl RuntimeBrainProviderProxy {
    pub(crate) fn new(brain_runtime: Arc<RwLock<BrainRuntime>>) -> Self {
        Self { brain_runtime }
    }

    fn current(&self) -> Arc<dyn BrainProvider> {
        Arc::clone(
            &self
                .brain_runtime
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .provider,
        )
    }
}

#[async_trait]
impl BrainProvider for RuntimeBrainProviderProxy {
    fn provider_id(&self) -> &'static str {
        self.current().provider_id()
    }

    fn model_id(&self) -> &str {
        // Callers needing the live model string inspect `BrainRuntime::provider.model_id()` or
        // the `model_id` field returned by each async operation output (`BrainVisionOutput`,
        // `BrainWebSearchOutput`, `ModelInfo`); `&str` cannot borrow across an `RwLock`.
        "<live-runtime-provider>"
    }

    fn capabilities(&self) -> BrainCapabilities {
        self.current().capabilities()
    }

    fn caching_mode(&self) -> CachingMode {
        self.current().caching_mode()
    }

    fn is_configured(&self) -> bool {
        self.current().is_configured()
    }

    async fn current_thinking_level(&self) -> Option<String> {
        let provider = self.current();
        provider.current_thinking_level().await
    }

    async fn stream_round(
        &self,
        req: &BrainRoundRequest,
        text_delta_tx: Option<mpsc::UnboundedSender<String>>,
        cancel: &CancellationToken,
    ) -> Result<BrainRoundOutput, BrainError> {
        let provider = self.current();
        provider.stream_round(req, text_delta_tx, cancel).await
    }

    async fn generate_text(
        &self,
        prompt: &str,
        system_prompt: Option<&str>,
        max_output_tokens: Option<u32>,
        cancel: &CancellationToken,
    ) -> Result<BrainTextOutput, BrainError> {
        let provider = self.current();
        provider
            .generate_text(prompt, system_prompt, max_output_tokens, cancel)
            .await
    }

    async fn generate_json(
        &self,
        req: &BrainJsonRequest,
        cancel: &CancellationToken,
    ) -> Result<BrainJsonOutput, BrainError> {
        let provider = self.current();
        provider.generate_json(req, cancel).await
    }

    async fn describe_image(
        &self,
        req: &BrainVisionRequest,
        cancel: &CancellationToken,
    ) -> Result<BrainVisionOutput, BrainError> {
        let provider = self.current();
        provider.describe_image(req, cancel).await
    }

    async fn web_search(
        &self,
        req: &BrainWebSearchRequest,
        cancel: &CancellationToken,
    ) -> Result<BrainWebSearchOutput, BrainError> {
        let provider = self.current();
        provider.web_search(req, cancel).await
    }

    async fn validate_model(&self) -> Result<ModelInfo, BrainError> {
        let provider = self.current();
        provider.validate_model().await
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_brain_options(cfg: &Config) -> Vec<UiBrainOption> {
    orca::config::build_brain_options(cfg)
}

pub(crate) fn is_curated_brain_preset(provider: &str, model: &str) -> bool {
    CURATED_BRAIN_PRESETS
        .iter()
        .any(|&(p, m, _, _)| p == provider && m == model)
}

pub(crate) fn reset_in_memory_thread_state(
    thread_expiry_cancel: &Mutex<Option<CancellationToken>>,
    session: &Mutex<SessionService>,
    last_file_results: &Mutex<Option<RecentFileSearchContext>>,
    ui: &UiStatePublisher,
) {
    if let Some(prev) = thread_expiry_cancel
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
    {
        prev.cancel();
    }
    session
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .reset_thread();
    *last_file_results.lock().unwrap_or_else(|e| e.into_inner()) = None;
    ui.update_thread_state(0, None);
}

pub(crate) struct SwapBrainLiveCtx<'a> {
    pub(crate) on_change: &'a (dyn Fn() + Sync),
    pub(crate) brain_runtime: &'a Arc<RwLock<BrainRuntime>>,
    pub(crate) live_config: &'a Arc<RwLock<Arc<Config>>>,
    pub(crate) startup_brain_cfg: &'a BrainConfig,
    pub(crate) startup_gemini_api_key: Option<&'a str>,
    pub(crate) custom_startup_brain: Option<&'a (BrainProviderKind, String)>,
    pub(crate) config_path: &'a Path,
    pub(crate) thread_expiry_cancel: &'a Arc<Mutex<Option<CancellationToken>>>,
    pub(crate) session: &'a Arc<Mutex<SessionService>>,
    pub(crate) last_file_results: &'a Arc<Mutex<Option<RecentFileSearchContext>>>,
    pub(crate) ui: &'a Arc<UiStatePublisher>,
}

pub(crate) async fn swap_brain_live_with_env<F>(
    ctx: SwapBrainLiveCtx<'_>,
    provider_raw: &str,
    model_raw: &str,
    get_env: F,
) -> IpcResponse
where
    F: Fn(&str) -> Option<String>,
{
    let SwapBrainLiveCtx {
        on_change,
        brain_runtime,
        live_config,
        startup_brain_cfg,
        startup_gemini_api_key,
        custom_startup_brain,
        config_path,
        thread_expiry_cancel,
        session,
        last_file_results,
        ui,
    } = ctx;
    let provider_kind = match BrainProviderKind::from_str(provider_raw) {
        Ok(kind) => kind,
        Err(err) => return IpcResponse::Error { message: err },
    };
    let model = match validate_brain_model_id(model_raw) {
        Ok(m) => m,
        Err(err) => return IpcResponse::Error { message: err },
    };

    let base_cfg = Arc::clone(&*live_config.read().unwrap_or_else(|e| e.into_inner()));
    let candidate = match build_candidate_brain_config(
        &base_cfg,
        Some(startup_brain_cfg),
        startup_gemini_api_key,
        provider_kind,
        &model,
        &get_env,
    ) {
        Ok(c) => c,
        Err(reason) => return IpcResponse::Error { message: reason },
    };

    let (new_provider, new_orchestrator) = match build_brain_from_config(&candidate) {
        Ok(pair) => pair,
        Err(err) => {
            return IpcResponse::Error {
                message: format!(
                    "failed to initialize {} brain: {err}",
                    brain_provider_display_name(provider_kind.as_str())
                ),
            };
        }
    };

    if base_cfg.runtime.mode == RuntimeMode::Local && !new_provider.capabilities().is_local {
        return IpcResponse::Error {
            message: "Local mode is active — cloud brain providers are blocked. Switch to Hybrid or Cloud mode first."
                .to_string(),
        };
    }

    if !new_provider.is_configured() {
        let env_hint = candidate
            .effective_brain_api_key_env()
            .unwrap_or_else(|| provider_kind.default_api_key_env().to_string());
        return IpcResponse::Error {
            message: format!(
                "{} API key is not configured — add {env_hint}=... to ~/.config/orca/env and restart orcad.",
                brain_provider_display_name(provider_kind.as_str())
            ),
        };
    }

    if let Some(env_name) = candidate.effective_brain_api_key_env() {
        register_extra_scrubbed_env_var(&env_name);
    }

    // Persist atomically to config.toml BEFORE mutating in-memory handles so disk and memory
    // stay strictly synchronized if config.toml is unwritable or symlinked.
    let persist_path = config_path.to_path_buf();
    let persist_provider = provider_kind.as_str().to_string();
    let persist_model = model.clone();
    match tokio::task::spawn_blocking(move || {
        persist_brain_selection(&persist_path, &persist_provider, &persist_model)
    })
    .await
    {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            return IpcResponse::Error {
                message: format!("failed to persist brain selection to config.toml: {err}"),
            };
        }
        Err(err) => {
            return IpcResponse::Error {
                message: format!("brain persistence task failed: {err}"),
            };
        }
    }

    let changed = {
        let rt = brain_runtime.read().unwrap_or_else(|e| e.into_inner());
        rt.provider.provider_id() != new_provider.provider_id()
            || rt.provider.model_id() != new_provider.model_id()
    };
    if changed {
        on_change();
    }

    // Swap `(provider, orchestrator)` atomically under the single `brain_runtime` write lock so
    // `ActionExecutor`, `DaemonBrowserBridge`, and turn orchestration can never disagree.
    {
        let mut rt = brain_runtime.write().unwrap_or_else(|e| e.into_inner());
        rt.provider = Arc::clone(&new_provider);
        rt.orchestrator = Arc::clone(&new_orchestrator);
    }
    let candidate_arc = Arc::new(candidate);
    {
        let mut cfg_guard = live_config.write().unwrap_or_else(|e| e.into_inner());
        *cfg_guard = Arc::clone(&candidate_arc);
    }

    // The newly built BrainOrchestrator starts with an empty LLM conversation history;
    // reset SessionService, cached thread file-search results, expiry timer, and UI thread
    // counters in lockstep so discourse classification and drawer state stay 100% in sync.
    reset_in_memory_thread_state(thread_expiry_cancel, session, last_file_results, ui);

    let active_provider_id = new_provider.provider_id().to_string();
    let active_model_id = new_provider.model_id().to_string();
    let (label, _) = brain_model_display_label(&active_provider_id, &active_model_id);
    let options = build_brain_options_with_env(
        &candidate_arc,
        Some(startup_brain_cfg),
        startup_gemini_api_key,
        custom_startup_brain,
        (&active_provider_id, &active_model_id),
        &get_env,
    );

    ui.set_brain_state(
        &active_provider_id,
        &active_model_id,
        &label,
        options.clone(),
    );
    let runtime_label =
        format_runtime_mode_label(candidate_arc.runtime.mode, &label, &candidate_arc.runtime);
    let local_available = is_local_runtime_configured(&candidate_arc);
    let cloud_live_available =
        is_cloud_live_configured_with_env(&candidate_arc, startup_gemini_api_key, &get_env);
    ui.set_runtime_mode(
        candidate_arc.runtime.mode,
        &runtime_label,
        local_available,
        cloud_live_available,
    );
    info!(
        provider = %active_provider_id,
        model = %active_model_id,
        "Switched active brain live"
    );

    IpcResponse::BrainStatus {
        provider: active_provider_id,
        model: active_model_id,
        label,
        configured: new_provider.is_configured(),
        options,
    }
}

pub(crate) async fn swap_glow_mode_live(
    live_config: &Arc<RwLock<Arc<Config>>>,
    config_path: &Path,
    ui: &Arc<UiStatePublisher>,
    mode: GlowMode,
) -> IpcResponse {
    let persist_path = config_path.to_path_buf();
    match tokio::task::spawn_blocking(move || persist_glow_mode(&persist_path, mode)).await {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            return IpcResponse::Error {
                message: format!("failed to persist glow_mode to config.toml: {err}"),
            };
        }
        Err(err) => {
            return IpcResponse::Error {
                message: format!("glow_mode persistence task failed: {err}"),
            };
        }
    }

    {
        let mut cfg_guard = live_config.write().unwrap_or_else(|e| e.into_inner());
        let mut updated = (**cfg_guard).clone();
        updated.ui.glow_mode = mode;
        *cfg_guard = Arc::new(updated);
    }
    ui.set_glow_mode(mode);
    info!(glow_mode = mode.as_str(), "Updated presence glow mode live");
    IpcResponse::GlowStatus { mode }
}

pub(crate) struct SwapRuntimeModeLiveCtx<'a> {
    pub(crate) on_change: &'a (dyn Fn() + Sync),
    pub(crate) brain_runtime: &'a Arc<RwLock<BrainRuntime>>,
    pub(crate) live_config: &'a Arc<RwLock<Arc<Config>>>,
    pub(crate) runtime_mode: &'a Arc<AtomicU8>,
    pub(crate) startup_brain_cfg: &'a BrainConfig,
    pub(crate) startup_gemini_api_key: Option<&'a str>,
    pub(crate) custom_startup_brain: Option<&'a (BrainProviderKind, String)>,
    pub(crate) config_path: &'a Path,
    pub(crate) thread_expiry_cancel: &'a Arc<Mutex<Option<CancellationToken>>>,
    pub(crate) session: &'a Arc<Mutex<SessionService>>,
    pub(crate) last_file_results: &'a Arc<Mutex<Option<RecentFileSearchContext>>>,
    pub(crate) ui: &'a Arc<UiStatePublisher>,
}

pub(crate) async fn swap_runtime_mode_live_with_env<F>(
    ctx: SwapRuntimeModeLiveCtx<'_>,
    target_mode: RuntimeMode,
    get_env: F,
) -> IpcResponse
where
    F: Fn(&str) -> Option<String>,
{
    let SwapRuntimeModeLiveCtx {
        on_change,
        brain_runtime,
        live_config,
        runtime_mode,
        startup_brain_cfg,
        startup_gemini_api_key,
        custom_startup_brain,
        config_path,
        thread_expiry_cancel,
        session,
        last_file_results,
        ui,
    } = ctx;

    let base_cfg = Arc::clone(&*live_config.read().unwrap_or_else(|e| e.into_inner()));
    let mut candidate = (*base_cfg).clone();
    candidate.runtime.mode = target_mode;
    if let Err(reason) = validate_config(&mut candidate) {
        return IpcResponse::Error { message: reason };
    }

    let local_available = is_local_runtime_configured(&candidate);
    let cloud_live_available =
        is_cloud_live_configured_with_env(&candidate, startup_gemini_api_key, &get_env);

    if target_mode == RuntimeMode::Local && !local_available {
        return IpcResponse::Error {
            message: "Local mode requires a valid loopback [runtime].local_base_url and [runtime].local_model in config.toml."
                .to_string(),
        };
    }
    if target_mode == RuntimeMode::Cloud && !cloud_live_available {
        return IpcResponse::Error {
            message: "Cloud mode requires GEMINI_API_KEY — add GEMINI_API_KEY=... to ~/.config/orca/env and restart orcad."
                .to_string(),
        };
    }

    let (new_provider, new_orchestrator) = match build_brain_for_runtime_mode(&candidate) {
        Ok(pair) => pair,
        Err(err) => {
            return IpcResponse::Error {
                message: format!(
                    "failed to initialize brain for {} mode: {err}",
                    target_mode.display_label()
                ),
            };
        }
    };

    let (prev_provider_id, prev_model_id) = {
        let rt = brain_runtime.read().unwrap_or_else(|e| e.into_inner());
        (
            rt.provider.provider_id().to_string(),
            rt.provider.model_id().to_string(),
        )
    };
    let entering_or_leaving_local =
        (base_cfg.runtime.mode == RuntimeMode::Local) != (target_mode == RuntimeMode::Local);
    let brain_changed = entering_or_leaving_local
        || prev_provider_id != new_provider.provider_id()
        || prev_model_id != new_provider.model_id();

    // Persist atomically to config.toml BEFORE mutating in-memory handles so disk and memory
    // stay strictly synchronized if config.toml is unwritable or symlinked.
    let persist_path = config_path.to_path_buf();
    match tokio::task::spawn_blocking(move || persist_runtime_mode(&persist_path, target_mode))
        .await
    {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            return IpcResponse::Error {
                message: format!("failed to persist runtime mode to config.toml: {err}"),
            };
        }
        Err(err) => {
            return IpcResponse::Error {
                message: format!("runtime mode persistence task failed: {err}"),
            };
        }
    }

    // Revoke old work before publishing the replacement. Persistence
    // failures and no-op selections leave active input untouched.
    if base_cfg.runtime.mode != target_mode || brain_changed {
        on_change();
    }
    // When entering Local mode, flip the atomic runtime_mode gate FIRST so no concurrent task
    // (e.g. crash triage or tool execution) can slip a cloud call through during the swap;
    // when leaving Local mode, install the restored brain/config before lifting the gate.
    if target_mode == RuntimeMode::Local {
        runtime_mode.store(target_mode.to_u8(), Ordering::Release);
    }
    if brain_changed {
        let mut rt = brain_runtime.write().unwrap_or_else(|e| e.into_inner());
        rt.provider = Arc::clone(&new_provider);
        rt.orchestrator = Arc::clone(&new_orchestrator);
    }
    let candidate_arc = Arc::new(candidate);
    {
        let mut cfg_guard = live_config.write().unwrap_or_else(|e| e.into_inner());
        *cfg_guard = Arc::clone(&candidate_arc);
    }
    if target_mode != RuntimeMode::Local {
        runtime_mode.store(target_mode.to_u8(), Ordering::Release);
    }
    if brain_changed {
        reset_in_memory_thread_state(thread_expiry_cancel, session, last_file_results, ui);
    }

    let (active_provider_id, active_model_id) = {
        let rt = brain_runtime.read().unwrap_or_else(|e| e.into_inner());
        (
            rt.provider.provider_id().to_string(),
            rt.provider.model_id().to_string(),
        )
    };
    let (active_brain_label, _) = brain_model_display_label(&active_provider_id, &active_model_id);
    if brain_changed {
        let options = build_brain_options_with_env(
            &candidate_arc,
            Some(startup_brain_cfg),
            startup_gemini_api_key,
            custom_startup_brain,
            (&active_provider_id, &active_model_id),
            &get_env,
        );
        ui.set_brain_state(
            &active_provider_id,
            &active_model_id,
            &active_brain_label,
            options,
        );
    }
    let label = format_runtime_mode_label(target_mode, &active_brain_label, &candidate_arc.runtime);
    ui.set_runtime_mode(target_mode, &label, local_available, cloud_live_available);

    info!(
        runtime_mode = target_mode.as_str(),
        label = %label,
        provider = %active_provider_id,
        model = %active_model_id,
        brain_changed,
        "Switched runtime mode live"
    );

    IpcResponse::ModeStatus {
        mode: target_mode,
        label,
        local_available,
        cloud_live_available,
        continuing_jobs: Vec::new(),
    }
}

/// Builds the Gemini tool declaration set for the daemon, applying `privacy_mode` filtering
/// (which omits `screen_inspect` when `privacy_mode == true`) alongside feature gates for
/// background jobs, local file indexing, and the native browser bridge.
pub(crate) fn build_daemon_gemini_tools(
    privacy_mode: bool,
    jobs_enabled: bool,
    file_index_ready: bool,
    browser_ready: bool,
) -> Vec<ToolSpec> {
    gemini_tool_declarations_for_privacy_mode(privacy_mode)
        .into_iter()
        .filter(|t| {
            if !jobs_enabled
                && matches!(
                    t.name.as_str(),
                    "delegate_task" | "get_job_details" | "control_job"
                )
            {
                return false;
            }
            if !file_index_ready && is_file_tool_name(&t.name) {
                return false;
            }
            browser_ready || !is_browser_tool_name(&t.name)
        })
        .collect()
}

/// Bounded single-slot handle for a background pre-warmed `gemini-4-live` WebSocket session
/// established while the user speaks after `"Hey Orca"` or PTT press.
pub(crate) struct PrewarmedLiveSlot {
    pub(crate) manual_activity: bool,
    pub(crate) cancel: CancellationToken,
    pub(crate) live_model: String,
    pub(crate) live_voice: String,
    pub(crate) thinking_level: LiveThinkingLevel,
    pub(crate) privacy_mode: bool,
    pub(crate) created_at: Instant,
    pub(crate) ready_rx: tokio::sync::watch::Receiver<bool>,
    pub(crate) result: Arc<AsyncMutex<Option<Result<PrewarmedLiveSession, LiveError>>>>,
}

/// Cancellation and shared completion for one conversation or reply window.
pub(crate) struct ConversationCapture {
    pub(crate) cancel: CancellationToken,
    pub(crate) closed: CancellationToken,
}

/// Voice capture, wake-word, TTS, Hyprland submap, and duplex/barge-in runtime state.
pub(crate) struct VoiceState {
    pub(crate) audio: Arc<AudioManager>,
    pub(crate) asr: AsrEngine,
    pub(crate) wake: WakeController,
    pub(crate) tts: Arc<dyn TtsEngine>,
    pub(crate) tts_status_note: Option<String>,
    pub(crate) submap: Arc<SubmapController>,
    pub(crate) ducker: Arc<AudioDucker>,
    pub(crate) ptt: PttSessionManager,
    pub(crate) wake_hold: Arc<WakeHoldState>,
    pub(crate) conversation_mode: AtomicBool,
    pub(crate) live_continuity: orca::live::LiveContinuity,
    pub(crate) live_conversation: Arc<Mutex<Option<Arc<ConversationCapture>>>>,
    pub(crate) conversation_off_epoch: AtomicU64,
    pub(crate) awaiting_followup: Arc<AtomicBool>,
    pub(crate) aec_active: AtomicBool,
    pub(crate) builtin_speaker_active: Arc<AtomicBool>,
    pub(crate) builtin_speaker_checked_at: Mutex<Option<Instant>>,
    pub(crate) bluetooth_speaker_reprobe_cancel: Mutex<Option<CancellationToken>>,
    pub(crate) vad_session: Option<Arc<Mutex<SileroVadSession>>>,
    pub(crate) barge_in_missing_vad_logged: AtomicBool,
    pub(crate) prewarmed_live: Mutex<Option<PrewarmedLiveSlot>>,
}

/// A local timer clarification belongs only to the very next turn.
pub(crate) struct TimerPrompt {
    pub(crate) number: Option<u64>,
    pub(crate) recorded_at: orca::boottime::BootInstant,
}

/// Only a successful, local, relative speaker adjustment may be continued.
pub(crate) struct VolumeFollowup {
    pub(crate) sink: String,
    pub(crate) louder: bool,
    pub(crate) window_class: Option<String>,
    pub(crate) recorded_at: orca::boottime::BootInstant,
}

/// Active LLM brain provider/orchestrator, Decisions gates, tool executor, and discourse thread state.
pub(crate) struct BrainState {
    pub(crate) draft: Mutex<super::draft::DraftStore>,
    pub(crate) chat_note: Mutex<super::chat_note::ChatSlot>,
    pub(crate) memory_review: Mutex<super::memory_review::MemoryReviewSlot>,
    pub(crate) startup_brain_cfg: BrainConfig,
    pub(crate) startup_gemini_api_key: Option<String>,
    pub(crate) custom_startup_brain: Option<(BrainProviderKind, String)>,
    pub(crate) brain_runtime: Arc<RwLock<BrainRuntime>>,
    pub(crate) turn_gate: Arc<dyn TurnGate>,
    pub(crate) aux_decisions: Arc<dyn AuxiliaryDecisionGate>,
    pub(crate) actions: ActionExecutor,
    pub(crate) tools: Vec<ToolSpec>,
    pub(crate) session: Arc<Mutex<SessionService>>,
    pub(crate) thread_expiry_cancel: Arc<Mutex<Option<CancellationToken>>>,
    pub(crate) last_file_results: Arc<Mutex<Option<RecentFileSearchContext>>>,
    pub(crate) calculation: Mutex<Option<super::calculation::Calculation>>,
    pub(crate) last_volume: Mutex<Option<VolumeFollowup>>,
    pub(crate) timer_prompt: Mutex<Option<TimerPrompt>>,
    pub(crate) turns_this_session: AtomicU64,
    pub(crate) next_turn_seq: AtomicU64,
    pub(crate) active_turn: Arc<Mutex<Option<ActiveTurn>>>,
    pub(crate) turn_mutex: AsyncMutex<()>,
}

/// Presence UI publisher, A2UI surface registry, timers, routines, and crash triage state.
pub(crate) struct UiSurfaceState {
    pub(crate) publisher: Arc<UiStatePublisher>,
    pub(crate) registry: Arc<SurfaceRegistry>,
    pub(crate) overlay_expiry_cancel: Arc<Mutex<Option<CancellationToken>>>,
    pub(crate) glance_expiry_cancel: Arc<Mutex<Option<CancellationToken>>>,
    pub(crate) timers: TimerManager,
    pub(crate) routines_path: PathBuf,
    pub(crate) routines_cache: Arc<Mutex<(Option<SystemTime>, RoutineStore)>>,
    pub(crate) crash_triage: CrashTriageTracker,
}

/// SQLite ledger, local file index, and lazy ONNX embedding backend state.
pub(crate) struct StorageState {
    pub(crate) ledger: Ledger,
    pub(crate) file_index: Option<Arc<FileIndex>>,
    pub(crate) reindex_in_flight: Arc<AtomicBool>,
    pub(crate) embedder_onnx: Arc<OnnxEmbedder>,
    pub(crate) embedder: Arc<dyn EmbeddingBackend>,
    pub(crate) embed_sync_queue: Arc<EmbedSyncQueue>,
}

/// Background job delegation and native browser bridge control state.
pub(crate) struct DelegationState {
    pub(crate) jobs: JobManager,
    pub(crate) last_announced_job_id: Arc<Mutex<Option<String>>>,
    pub(crate) browser: Option<BrowserManager>,
    pub(crate) browser_approver: DaemonBrowserApprovalRequester,
    pub(crate) pending_browser_approvals: PendingBrowserApprovals,
    pub(crate) next_browser_op_id: AtomicU64,
    pub(crate) active_browser_cancels: Arc<Mutex<HashMap<u64, CancellationToken>>>,
}

/// Shared runtime state owned by `orcad`, decomposed into logical domain sub-structs.
///
/// See the module-level **Lock Acquisition Hierarchy** in `daemon::state` for exact lock ordering
/// invariants across all `AsyncMutex`, `RwLock`, and `Mutex` fields.
pub(crate) struct DaemonState {
    pub(crate) live_config: Arc<RwLock<Arc<Config>>>,
    pub(crate) runtime_mode: Arc<AtomicU8>,
    pub(crate) active_config_path: PathBuf,
    pub(crate) sandbox_config: SandboxConfig,
    pub(crate) session_id: String,
    pub(crate) started_at: Instant,
    pub(crate) shutdown: CancellationToken,
    pub(crate) shutdown_cancel: Arc<AtomicBool>,
    pub(crate) config_swap_lock: AsyncMutex<()>,
    pub(crate) voice: VoiceState,
    pub(crate) brain: BrainState,
    pub(crate) ui: UiSurfaceState,
    pub(crate) storage: StorageState,
    pub(crate) delegation: DelegationState,
}

impl DaemonState {
    /// Returns a cheap `Arc<Config>` snapshot of the single canonical live configuration.
    pub(crate) fn config_snapshot(&self) -> Arc<Config> {
        Arc::clone(&*self.live_config.read().unwrap_or_else(|e| e.into_inner()))
    }
    pub(crate) fn active_embedder(&self) -> Option<&Arc<dyn EmbeddingBackend>> {
        self.storage
            .embedder
            .is_available()
            .then_some(&self.storage.embedder)
    }

    /// Asynchronously pre-loads any lazy TTS model session (e.g. Kokoro-82M FP32) on a detached
    /// blocking thread so the `~405 ms` reload overlaps with speech capture, ASR, and LLM TTFT.
    ///
    /// Lock-free fast path when the session is already resident in RAM (or for the `noop` engine).
    pub(crate) fn spawn_tts_prewarm(&self) {
        if self.voice.tts.name() == "noop" || self.voice.tts.is_session_loaded() {
            return;
        }
        let tts = Arc::clone(&self.voice.tts);
        tokio::task::spawn_blocking(move || match tts.prewarm() {
            Ok(true) => debug!(
                engine = tts.name(),
                "Pre-warmed lazy TTS session in background"
            ),
            Ok(false) => {}
            Err(err) => warn!(
                engine = tts.name(),
                error = %err,
                "Background TTS prewarm failed"
            ),
        });
    }

    /// Reaps idle heavy ONNX sessions (`tts`, `embedder_onnx`, and duplex `vad_session`), each
    /// trimming freed glibc heap pages back to the OS outside any session mutex upon unload.
    ///
    /// Intended to be invoked inside `tokio::task::spawn_blocking` so ONNX session teardown and
    /// `malloc_trim(0)` never stall a Tokio async worker thread.
    pub(crate) fn run_idle_reap_cycle(&self) {
        self.expire_draft();
        self.ui.publisher.result_status();
        self.expire_memory_review();
        self.expire_chat_note();
        let _ = self.voice.tts.unload_if_idle();
        let _ = self.voice.asr.unload_if_idle();
        let _ = self.storage.embedder_onnx.unload_if_idle();
        if let Some(ref vad) = self.voice.vad_session {
            let vad_unloaded = if let Ok(mut guard) = vad.try_lock() {
                let unloaded = guard.unload_if_idle(Duration::from_secs(300));
                drop(guard);
                unloaded
            } else {
                false
            };
            if vad_unloaded {
                orca::embed::trim_glibc_heap();
            }
        }
    }

    pub(crate) fn spawn_file_embed_sync(&self, batch_limit: usize, log_unchanged_as_info: bool) {
        let Some(ref file_index) = self.storage.file_index else {
            return;
        };
        if !self.storage.embedder.is_available() {
            return;
        }
        let cfg = self.config_snapshot();
        let _ = spawn_background_embed_sync(
            Arc::clone(&self.storage.embed_sync_queue),
            EmbedSyncRequest {
                embedder: Arc::clone(&self.storage.embedder),
                shutdown: self.shutdown.clone(),
                shutdown_cancel: Arc::clone(&self.shutdown_cancel),
                file_index: Some(Arc::clone(file_index)),
                max_embedded_files: cfg.embeddings.max_embedded_files,
                file_batch_limit: batch_limit,
                ledger: None,
                max_embedded_memories: 0,
                ledger_batch_limit: 0,
                log_unchanged_as_info,
            },
        );
    }

    pub(crate) fn spawn_ledger_embed_sync(&self, batch_limit: usize, log_unchanged_as_info: bool) {
        if !self.storage.embedder.is_available() {
            return;
        }
        let cfg = self.config_snapshot();
        let _ = spawn_background_embed_sync(
            Arc::clone(&self.storage.embed_sync_queue),
            EmbedSyncRequest {
                embedder: Arc::clone(&self.storage.embedder),
                shutdown: self.shutdown.clone(),
                shutdown_cancel: Arc::clone(&self.shutdown_cancel),
                file_index: None,
                max_embedded_files: 0,
                file_batch_limit: 0,
                ledger: Some(self.storage.ledger.clone()),
                max_embedded_memories: cfg.embeddings.max_embedded_memories,
                ledger_batch_limit: batch_limit,
                log_unchanged_as_info,
            },
        );
    }

    pub(crate) fn register_ipc_browser_cancel(&self) -> (CancellationToken, IpcBrowserCancelGuard) {
        let id = self
            .delegation
            .next_browser_op_id
            .fetch_add(1, Ordering::Relaxed)
            + 1;
        let token = self.shutdown.child_token();
        self.delegation
            .active_browser_cancels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, token.clone());
        (
            token,
            IpcBrowserCancelGuard {
                map: Arc::clone(&self.delegation.active_browser_cancels),
                id,
            },
        )
    }

    pub(crate) fn cancel_active_browser_ops(&self) -> bool {
        let tokens: Vec<CancellationToken> = self
            .delegation
            .active_browser_cancels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect();
        let mut cancelled =
            orca::guide::cancel(&self.ui.publisher, self.delegation.browser.as_ref());
        for tok in tokens {
            if !tok.is_cancelled() {
                tok.cancel();
                cancelled = true;
            }
        }
        cancelled
    }
    /// Instantly cancels any active TTS playback and any in-flight LLM/synthesis turn (<2ms).
    pub(crate) fn cancel_active_turn(&self) -> bool {
        let mut interrupted = self.ui.registry.cancel_starting_jobs();
        {
            let mut guard = self
                .brain
                .active_turn
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(active) = guard.take() {
                if !active.cancel.is_cancelled() {
                    active.timing.mark(Stage::Cancel);
                    active.cancel.cancel();
                    interrupted = true;
                }
            }
        }
        // Signal the turn before stopping its player so the cancellation
        // timestamp always precedes any observed child exit.
        self.voice.audio.cancel_playback() || interrupted
    }

    pub(crate) fn clear_local_offers(&self) {
        self.revoke_memory_review(None);
        self.revoke_note_list();
        self.brain
            .timer_prompt
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        self.brain
            .calculation
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        self.brain
            .last_volume
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(recent) = self
            .brain
            .last_file_results
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
        {
            recent.offer = None;
        }
    }

    pub(crate) fn install_turn_cancel(&self) -> (u64, CancellationToken) {
        let (id, token, _) = self.install_timed_turn(TurnTiming::default());
        (id, token)
    }

    pub(crate) fn install_timed_turn(&self, timing: TurnTiming) -> (u64, CancellationToken, bool) {
        let id = self.brain.next_turn_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let cancel = CancellationToken::new();
        let mut guard = self
            .brain
            .active_turn
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // A deliberate request wins even if a wake capture has already
        // reached the notification queue. The same lock protects wake
        // admission, so a stale command cannot replace this turn.
        let pause = self.voice.wake.pause_detection();
        self.voice.wake.cancel_active_capture();
        let interrupted = guard
            .replace(ActiveTurn {
                _wake: pause,
                timing,
                id,
                cancel: cancel.clone(),
            })
            .is_some_and(|prev| {
                prev.timing.mark(Stage::Cancel);
                prev.cancel.cancel();
                true
            });
        (id, cancel, interrupted)
    }

    pub(crate) fn clear_turn_cancel(&self, id: u64) {
        {
            let mut guard = self
                .brain
                .active_turn
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if guard.as_ref().map(|a| a.id) == Some(id) {
                *guard = None;
            }
        }
    }

    pub(crate) fn notify_status(&self, status: &str) {
        let cfg = self.config_snapshot();
        if !should_send_desktop_toast(&cfg.notifications, is_shell_presence_plugin_present()) {
            return;
        }
        let replace_id = cfg.notifications.replace_id.to_string();
        let body = status.to_string();
        let sandbox_cfg = self.sandbox_config.clone();
        tokio::spawn(async move {
            let mut cmd = tokio_command("omarchy");
            scrub_child_env_for_harness(&mut cmd, None, &sandbox_cfg);
            let _ = cmd
                .args([
                    "notification",
                    "send",
                    "--app-name",
                    "Orca",
                    "-r",
                    &replace_id,
                    "-t",
                    "2500",
                    "--transient",
                    "Orca",
                    &body,
                ])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .await;
        });
    }

    pub(crate) async fn refresh_ui_metadata_async(&self) {
        let ui = Arc::clone(&self.ui.publisher);
        let ledger = self.storage.ledger.clone();
        let wake_enabled = self.voice.wake.is_enabled();
        let wake_available = self.voice.wake.is_available();
        let _ = tokio::task::spawn_blocking(move || {
            ui.refresh_from_ledger(&ledger, wake_enabled, wake_available);
        })
        .await;
    }

    pub(crate) async fn refresh_ui_jobs_async(&self) {
        let jobs = self.delegation.jobs.clone();
        let ui = Arc::clone(&self.ui.publisher);
        let _ = tokio::task::spawn_blocking(move || {
            let active = jobs.active_jobs().unwrap_or_default();
            let recent = jobs
                .recent_terminal_jobs(MAX_RECENT_JOBS)
                .unwrap_or_default();
            ui.update_jobs(&active, &recent);
        })
        .await;
    }

    pub(crate) async fn get_job_async(&self, job_id: Option<String>) -> Result<JobDetail, String> {
        let jobs = self.delegation.jobs.clone();
        tokio::task::spawn_blocking(move || jobs.get_job(job_id.as_deref()))
            .await
            .map_err(|e| format!("get_job task failed: {e}"))?
            .map_err(|e| e.to_string())
    }

    pub(crate) fn sync_ui_surfaces(&self) {
        sync_surfaces_to_ui(&self.ui.registry, &self.ui.publisher);
    }

    pub(crate) fn load_routines_cached(&self) -> RoutineStore {
        load_routines_from_disk(&self.ui.routines_path, &self.ui.routines_cache)
    }

    pub(crate) async fn query_usage_report(
        &self,
        window_days: Option<u32>,
    ) -> Result<UsageReport, String> {
        let cfg = self.config_snapshot();
        let ledger = self.storage.ledger.clone();
        let pricing = cfg.usage.clone();
        let privacy_mode = cfg.ledger.privacy_mode;
        tokio::task::spawn_blocking(move || {
            let since = window_since_utc(window_days, Utc::now());
            let raw = ledger
                .query_usage_snapshot_with_privacy(since.as_deref(), privacy_mode)
                .map_err(|e| e.to_string())?;
            let label = window_label_for_days(window_days);
            Ok(build_usage_report_with_privacy(
                &raw,
                &label,
                window_days,
                &pricing,
                privacy_mode,
            ))
        })
        .await
        .map_err(|e| format!("usage report task failed: {e}"))?
    }

    pub(crate) async fn refresh_usage_summary(&self) {
        let cfg = self.config_snapshot();
        let ledger = self.storage.ledger.clone();
        let timers = self.ui.timers.clone();
        let ui = Arc::clone(&self.ui.publisher);
        let pricing = cfg.usage.clone();
        let privacy_mode = cfg.ledger.privacy_mode;
        let _ = tokio::task::spawn_blocking(move || {
            refresh_usage_summary_for(&ledger, &timers, &ui, &pricing, privacy_mode);
        })
        .await;
    }

    pub(crate) async fn record_api_usage_async(
        &self,
        kind: &str,
        model_id: &str,
        prompt_tokens: i64,
        completion_tokens: i64,
        latency_ms: Option<i64>,
    ) {
        let ledger = self.storage.ledger.clone();
        let kind_owned = kind.to_string();
        let model_owned = model_id.to_string();
        let _ = tokio::task::spawn_blocking(move || {
            if let Err(err) = ledger.record_api_usage(
                &kind_owned,
                &model_owned,
                prompt_tokens,
                completion_tokens,
                latency_ms,
            ) {
                debug!(kind = %kind_owned, error = %err, "Failed to record api_usage row");
            }
        })
        .await;
    }

    pub(crate) async fn apply_worktree_job(
        &self,
        job_id: Option<&str>,
        review_id: Option<String>,
    ) -> Result<JobSummary, String> {
        let jobs = self.delegation.jobs.clone();
        let owned_id = job_id.map(ToOwned::to_owned);
        tokio::task::spawn_blocking(move || {
            jobs.apply_job_review(owned_id.as_deref(), review_id.as_deref())
        })
        .await
        .map_err(|e| format!("worktree apply task failed: {e}"))?
        .map_err(|e| e.to_string())
    }

    pub(crate) async fn discard_worktree_job(
        &self,
        job_id: Option<&str>,
        review_id: Option<String>,
    ) -> Result<JobSummary, String> {
        let jobs = self.delegation.jobs.clone();
        let owned_id = job_id.map(ToOwned::to_owned);
        tokio::task::spawn_blocking(move || {
            jobs.discard_job_review(owned_id.as_deref(), review_id.as_deref())
        })
        .await
        .map_err(|e| format!("worktree discard task failed: {e}"))?
        .map_err(|e| e.to_string())
    }

    pub(crate) fn set_last_announced_job(&self, job_id: &str) {
        let mut guard = self
            .delegation
            .last_announced_job_id
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *guard = Some(job_id.to_string());
        drop(guard);
        self.brain
            .session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .note_job_announced(job_id);
    }

    pub(crate) async fn recent_prior_job_hints_async(&self) -> Vec<PriorJobHint> {
        let jobs = self.delegation.jobs.clone();
        tokio::task::spawn_blocking(move || {
            let mut out: Vec<PriorJobHint> = Vec::with_capacity(MAX_PRIOR_CONTEXT_JOBS);
            if let Ok(active) = jobs.active_jobs() {
                for j in active {
                    if out.len() >= MAX_PRIOR_CONTEXT_JOBS {
                        return out;
                    }
                    out.push(PriorJobHint {
                        id: j.id,
                        title: j.title,
                        status: j.status,
                    });
                }
            }
            if out.len() < MAX_PRIOR_CONTEXT_JOBS {
                if let Ok(recent) = jobs.recent_terminal_jobs(MAX_PRIOR_CONTEXT_JOBS - out.len()) {
                    for j in recent {
                        if out.len() >= MAX_PRIOR_CONTEXT_JOBS {
                            break;
                        }
                        out.push(PriorJobHint {
                            id: j.id,
                            title: j.title,
                            status: j.status,
                        });
                    }
                }
            }
            out
        })
        .await
        .unwrap_or_default()
    }

    pub(crate) fn cancel_thread_expiry_timer(&self) {
        if let Some(prev) = self
            .brain
            .thread_expiry_cancel
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            prev.cancel();
        }
    }

    pub(crate) fn schedule_thread_expiry(&self) {
        let idle_secs = self.config_snapshot().gemini.thread_idle_secs;
        let cancel = CancellationToken::new();
        {
            let mut guard = self
                .brain
                .thread_expiry_cancel
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(prev) = guard.replace(cancel.clone()) {
                prev.cancel();
            }
        }
        if idle_secs == 0 {
            return;
        }
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let session = Arc::clone(&self.brain.session);
        let brain_runtime = Arc::clone(&self.brain.brain_runtime);
        let ui = Arc::clone(&self.ui.publisher);
        handle.spawn(async move {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => {}
                _ = tokio::time::sleep(Duration::from_secs(idle_secs.saturating_add(1))) => {
                    if !cancel.is_cancelled() {
                        let active = session
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .active_thread_turns();
                        if active == 0 {
                            let brain = Arc::clone(
                                &brain_runtime
                                    .read()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .orchestrator,
                            );
                            brain.set_prior_turn_refused_pinned_tab(false);
                            ui.update_thread_state(0, None);
                        }
                    }
                }
            }
        });
    }

    pub(crate) async fn reset_conversation_thread(&self) {
        orca::guide::cancel(&self.ui.publisher, self.delegation.browser.as_ref());
        self.dismiss_active_overlay();
        self.ui.publisher.recent_actions.clear();
        self.ui.publisher.clear_result();
        self.clear_chat_note();
        self.clear_draft();
        self.clear_local_offers();
        self.voice.live_continuity.reset();
        self.cancel_thread_expiry_timer();
        self.brain
            .session
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reset_thread();
        *self
            .brain
            .last_file_results
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        let brain = self.current_brain_orchestrator();
        brain.clear_history().await;
        self.ui.publisher.update_thread_state(0, None);
    }

    pub(crate) fn current_brain_runtime(&self) -> BrainRuntime {
        self.brain
            .brain_runtime
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub(crate) fn current_brain_provider(&self) -> Arc<dyn BrainProvider> {
        Arc::clone(
            &self
                .brain
                .brain_runtime
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .provider,
        )
    }

    pub(crate) fn current_brain_orchestrator(&self) -> Arc<BrainOrchestrator> {
        Arc::clone(
            &self
                .brain
                .brain_runtime
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .orchestrator,
        )
    }

    pub(crate) fn handle_brain_status(&self) -> IpcResponse {
        let provider = self.current_brain_provider();
        let cfg = self.config_snapshot();
        let provider_id = provider.provider_id().to_string();
        let model_id = provider.model_id().to_string();
        let (label, _) = brain_model_display_label(&provider_id, &model_id);
        let options = build_brain_options_with_env(
            &cfg,
            Some(&self.brain.startup_brain_cfg),
            self.brain.startup_gemini_api_key.as_deref(),
            self.brain.custom_startup_brain.as_ref(),
            (&provider_id, &model_id),
            |k| std::env::var(k).ok(),
        );
        IpcResponse::BrainStatus {
            provider: provider_id,
            model: model_id,
            label,
            configured: provider.is_configured(),
            options,
        }
    }

    fn revoke_provider_work(&self, interrupt_turn: bool) {
        self.dismiss_active_overlay();
        self.ui.publisher.recent_actions.clear();
        self.ui.publisher.clear_result();
        self.clear_chat_note();
        self.clear_draft();
        self.voice.wake.cancel_active_capture();
        self.voice.live_continuity.reset();
        self.clear_live_prewarm();
        self.clear_local_offers();
        self.cancel_active_browser_ops();
        // A spoken mode command already owns the serialized turn.
        if interrupt_turn && self.cancel_active_turn() {
            self.ui.publisher.set_idle_if_active();
        }
    }

    /// A read fault must also relinquish wake suspension, ducking, and the
    /// key submap. Release and provider changes use this same serialization.
    pub(crate) async fn handle_ptt_failure(&self) {
        let mut capture = self.voice.ptt.lock_for_change().await;
        let message = self.voice.audio.ptt_failure_message();
        if self.voice.audio.is_ptt_active() || !capture.mark_discard(&message) {
            return;
        }
        self.voice.ptt.abort_locked(self, &mut capture).await;
        self.clear_local_offers();
        self.clear_live_prewarm();
        self.voice.wake.set_paused(false);
        self.voice.audio.reset_audio_level();
        self.ui.publisher.set_error(&message);
        self.notify_status(&message);
    }

    async fn discard_changed_capture(
        &self,
        mut capture: tokio::sync::MutexGuard<'_, super::input::PttSlot>,
    ) {
        if capture.mark_discard("Previous recording discarded. Microphone is off.") {
            self.voice.ptt.abort_locked(self, &mut capture).await;
            self.voice.wake.set_paused(false);
            self.voice.audio.reset_audio_level();
            self.ui.publisher.set_idle_if_active();
        }
    }

    pub(crate) async fn handle_set_brain(
        &self,
        provider: BrainProviderKind,
        model: String,
    ) -> IpcResponse {
        let capture = self.voice.ptt.lock_for_change().await;
        let swap_guard = self.config_swap_lock.lock().await;
        let changed = AtomicBool::new(false);
        let response = swap_brain_live_with_env(
            SwapBrainLiveCtx {
                on_change: &|| {
                    changed.store(true, Ordering::Relaxed);
                    self.revoke_provider_work(true);
                },
                brain_runtime: &self.brain.brain_runtime,
                live_config: &self.live_config,
                startup_brain_cfg: &self.brain.startup_brain_cfg,
                startup_gemini_api_key: self.brain.startup_gemini_api_key.as_deref(),
                custom_startup_brain: self.brain.custom_startup_brain.as_ref(),
                config_path: &self.active_config_path,
                thread_expiry_cancel: &self.brain.thread_expiry_cancel,
                session: &self.brain.session,
                last_file_results: &self.brain.last_file_results,
                ui: &self.ui.publisher,
            },
            provider.as_str(),
            &model,
            |k| std::env::var(k).ok(),
        )
        .await;
        drop(swap_guard);
        if changed.load(Ordering::Relaxed) {
            self.discard_changed_capture(capture).await;
        }
        response
    }

    pub(crate) fn handle_glow_status(&self) -> IpcResponse {
        let mode = self.config_snapshot().ui.glow_mode;
        IpcResponse::GlowStatus { mode }
    }

    pub(crate) async fn handle_set_glow_mode(&self, mode: GlowMode) -> IpcResponse {
        let _swap_guard = self.config_swap_lock.lock().await;
        swap_glow_mode_live(
            &self.live_config,
            &self.active_config_path,
            &self.ui.publisher,
            mode,
        )
        .await
    }

    fn continuing_jobs(&self, mode: RuntimeMode) -> Vec<String> {
        if mode == RuntimeMode::Local {
            self.delegation.jobs.active_ids()
        } else {
            Vec::new()
        }
    }

    pub(crate) fn mode_receipt(mode: RuntimeMode, continuing: usize) -> &'static str {
        match (mode, continuing) {
            (RuntimeMode::Local, 0) => "Switched to Local mode.",
            (RuntimeMode::Local, 1) => "Local mode is on. One background job may still use the network. Say “stop the background job” to cancel it.",
            (RuntimeMode::Local, _) => "Local mode is on. Background jobs may still use the network. You can cancel them in Activity.",
            (RuntimeMode::Hybrid, _) => "Switched to Hybrid mode.",
            (RuntimeMode::Cloud, _) => "Switched to Cloud mode.",
        }
    }

    pub(crate) fn handle_mode_status(&self) -> IpcResponse {
        let cfg = self.config_snapshot();
        let provider = self.current_brain_provider();
        let (brain_label, _) =
            brain_model_display_label(provider.provider_id(), provider.model_id());
        let label = format_runtime_mode_label(cfg.runtime.mode, &brain_label, &cfg.runtime);
        let local_available = is_local_runtime_configured(&cfg);
        let cloud_live_available = is_cloud_live_configured_with_env(
            &cfg,
            self.brain.startup_gemini_api_key.as_deref(),
            |k| std::env::var(k).ok(),
        );
        IpcResponse::ModeStatus {
            mode: cfg.runtime.mode,
            label,
            local_available,
            cloud_live_available,
            continuing_jobs: self.continuing_jobs(cfg.runtime.mode),
        }
    }

    pub(crate) fn clear_live_prewarm(&self) {
        if let Some(slot) = self
            .voice
            .prewarmed_live
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            slot.cancel.cancel();
        }
    }

    pub(crate) async fn handle_set_mode(&self, mode: RuntimeMode) -> IpcResponse {
        self.switch_mode(mode, true).await
    }

    pub(crate) async fn switch_mode(&self, mode: RuntimeMode, interrupt_turn: bool) -> IpcResponse {
        let capture = self.voice.ptt.lock_for_change().await;
        let swap_guard = self.config_swap_lock.lock().await;
        let changed = AtomicBool::new(false);
        let mut response = swap_runtime_mode_live_with_env(
            SwapRuntimeModeLiveCtx {
                on_change: &|| {
                    changed.store(true, Ordering::Relaxed);
                    self.revoke_provider_work(interrupt_turn);
                },
                brain_runtime: &self.brain.brain_runtime,
                live_config: &self.live_config,
                runtime_mode: &self.runtime_mode,
                startup_brain_cfg: &self.brain.startup_brain_cfg,
                startup_gemini_api_key: self.brain.startup_gemini_api_key.as_deref(),
                custom_startup_brain: self.brain.custom_startup_brain.as_ref(),
                config_path: &self.active_config_path,
                thread_expiry_cancel: &self.brain.thread_expiry_cancel,
                session: &self.brain.session,
                last_file_results: &self.brain.last_file_results,
                ui: &self.ui.publisher,
            },
            mode,
            |k| std::env::var(k).ok(),
        )
        .await;
        drop(swap_guard);
        if changed.load(Ordering::Relaxed) {
            self.discard_changed_capture(capture).await;
        }
        if let IpcResponse::ModeStatus {
            mode,
            continuing_jobs,
            ..
        } = &mut response
        {
            *continuing_jobs = self.continuing_jobs(*mode);
        }
        response
    }

    pub(crate) fn live_thread_view(&self) -> Option<orca::live::LiveThreadView> {
        let cfg = self.config_snapshot();
        if cfg.runtime.mode != RuntimeMode::Cloud || cfg.ledger.privacy_mode {
            return None;
        }
        self.voice.live_continuity.view()
    }

    pub(crate) async fn status_async(&self) -> DaemonStatus {
        let mut wake_note = self.voice.wake.status_note();
        if wake_note.is_none() {
            if let Some(model) = self.voice.wake.active_model_name() {
                let access = if self.voice.wake.full_assistant() {
                    "full assistant"
                } else {
                    "local time and date only"
                };
                wake_note = Some(format!("model={model}, access={access}"));
            }
        }
        let tts_engine = match &self.voice.tts_status_note {
            Some(note) => format!("{} ({note})", self.voice.tts.name()),
            None => self.voice.tts.name().to_string(),
        };
        let embeddings_available = self.storage.embedder_onnx.is_available();
        let embeddings_loaded = self.storage.embedder_onnx.is_loaded();
        let file_index = self.storage.file_index.clone();
        let ledger = self.storage.ledger.clone();
        let jobs = self.delegation.jobs.clone();
        let (embeddings_vectors_total, active_jobs) = tokio::task::spawn_blocking(move || {
            let file_embedded = file_index
                .as_ref()
                .map(|idx| idx.embedded_count())
                .unwrap_or(0);
            let mem_embedded = ledger.embedded_memory_count().unwrap_or(0);
            let active_jobs = jobs.active_jobs().map(|v| v.len()).unwrap_or(0);
            (file_embedded.saturating_add(mem_embedded), active_jobs)
        })
        .await
        .unwrap_or((0, 0));
        let brain_provider = self.current_brain_provider();
        let asr_status = self.voice.asr.backend_status();
        let cfg = self.config_snapshot();
        DaemonStatus {
            protocol_version: IPC_PROTOCOL_VERSION,
            running: true,
            pid: std::process::id(),
            uptime_secs: self.started_at.elapsed().as_secs(),
            session_id: self.session_id.clone(),
            ptt_active: self.voice.audio.is_ptt_active(),
            request_active: self
                .brain
                .active_turn
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_some()
                || self.ui.registry.snapshot().0.is_some()
                || !self
                    .delegation
                    .active_browser_cancels
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .is_empty(),
            speaking: self.voice.audio.is_speaking(),
            wake_enabled: self.voice.wake.is_enabled(),
            wake_available: self.voice.wake.is_available(),
            wake_status_note: wake_note,
            tts_engine,
            brain_provider: Some(brain_provider.provider_id().to_string()),
            brain_model: Some(brain_provider.model_id().to_string()),
            brain_configured: Some(brain_provider.is_configured()),
            gemini_model: brain_provider.model_id().to_string(),
            gemini_configured: brain_provider.is_configured(),
            turns_this_session: self.brain.turns_this_session.load(Ordering::Relaxed),
            active_jobs,
            active_thread_turns: self.live_thread_view().map_or_else(
                || {
                    self.brain
                        .session
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .active_thread_turns()
                },
                |view| view.turns,
            ),
            browser_connected: self
                .delegation
                .browser
                .as_ref()
                .is_some_and(BrowserManager::is_connected),
            conversation_mode: self.is_conversation_mode(),
            duplex_barge_in_armed: self.is_duplex_barge_in_armed(),
            awaiting_followup: self.is_awaiting_followup(),
            embeddings_available,
            embeddings_loaded,
            embeddings_vectors_total,
            runtime_mode: cfg.runtime.mode,
            automatic_memory: Some(orca::types::LocalMemoryScope::effective(
                &cfg,
                brain_provider.capabilities().is_local,
            )),
            asr_backend: Some(asr_status.active_backend.to_string()),
            asr_onnx_installed: asr_status.onnx_installed,
            asr_onnx_loaded: asr_status.onnx_loaded,
        }
    }
}
