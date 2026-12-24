mod daemon;

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime};

use clap::Parser;
use tokio::sync::{mpsc, Mutex as AsyncMutex};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, warn};
use tracing_subscriber::EnvFilter;
use uuid::Uuid;

use orca::a2ui::SurfaceRegistry;
use orca::actions::ActionExecutor;
use orca::asr::AsrEngine;
use orca::audio::{AudioDucker, AudioManager};
use orca::browser::{ActivityCallback, BrowserManager};
use orca::config::{
    brain_model_display_label, build_brain_options_with_env, expand_tilde,
    find_unknown_config_keys, format_runtime_mode_label, is_cloud_live_configured_with_env,
    is_local_runtime_configured, load_config,
};
use orca::decisions::{AuxiliaryDecisionGate, DecisionClient, TurnGate};
use orca::discourse::SessionService;
use orca::duplex::probe_live_aec_active;
use orca::embed::{EmbeddingBackend, OnnxEmbedder};
use orca::events::CrashTriageTracker;
use orca::files::{FileError, FileIndex};
use orca::harness::sandbox::{warmup_pasta_probe, warmup_systemd_scope_probe};
use orca::harness::{AgyAdapter, ClaudeAdapter, CodexAdapter, HarnessAdapter};
use orca::ipc::IpcServer;
use orca::jobs::JobManager;
use orca::ledger::Ledger;
use orca::memory::{default_routines_path, RoutineStore, TimerCompletion, TimerManager};
use orca::os_tools::detect_builtin_speaker_output_for_target;
use orca::tts::create_tts_engine;
use orca::types::{default_config_path, default_ui_state_path, BrainConfig, Config, JobEvent};
use orca::ui_state::{UiPublisherInit, UiStatePublisher};
use orca::wake::{try_load_silero_vad, WakeController, WakeNotification};

use daemon::bridges::{
    build_onnx_embedder_config, format_browser_activity_for_ui, spawn_background_embed_sync,
    DaemonAssistantBridge, DaemonBrowserApprovalRequester, DaemonBrowserBridge, DaemonFileBridge,
    DaemonJobBridge, EmbedSyncQueue, EmbedSyncRequest, PendingBrowserApprovals,
};
use daemon::file_surfaces::{
    build_file_index_config, refresh_file_index_status_surface_if_active, to_ui_file_index_summary,
};
use daemon::input::{ActiveTurn, PttSessionManager, SubmapController, WakeHoldState};
use daemon::state::{
    build_daemon_brain_with_fallback, build_daemon_gemini_tools, build_daemon_sandbox_config,
    is_curated_brain_preset, register_daemon_scrubbed_env_vars, BrainRuntime, BrainState,
    DaemonState, DelegationState, RuntimeBrainProviderProxy, RuntimeModeDecisionGate, StorageState,
    UiSurfaceState, VoiceState,
};
use daemon::surfaces::{
    cancel_glance_expiry, format_coalesced_announcement, load_routines_from_disk,
    AnnouncementQueue, PendingJobAnnouncement, STALE_ANNOUNCEMENT_WINDOW,
};

#[derive(Debug, Parser)]
#[command(
    name = "orcad",
    version,
    about = "Omarchy Orca v0 voice assistant daemon"
)]
struct Cli {
    /// Path to config.toml (defaults to ~/.config/orca/config.toml)
    #[arg(long)]
    config: Option<PathBuf>,

    /// Override Unix domain socket path (defaults to $XDG_RUNTIME_DIR/orca.sock)
    #[arg(long)]
    socket: Option<PathBuf>,

    /// Override SQLite WAL ledger DB path (defaults to ~/.local/state/orca/ledger.db)
    #[arg(long)]
    ledger: Option<PathBuf>,

    /// Disable local trigger-word listener regardless of config
    #[arg(long)]
    no_wake: bool,

    /// Disable Omarchy desktop status notifications
    #[arg(long)]
    no_notifications: bool,

    /// Validate configured brain model against the active provider API during startup
    #[arg(long)]
    validate_model: bool,
}

struct BackgroundWorkers {
    ptt_monitor: JoinHandle<()>,
    idle_reaper: JoinHandle<()>,
    asr_idle_reaper: JoinHandle<()>,
    file_reconcile: Option<JoinHandle<()>>,
    file_embed_watcher: Option<JoinHandle<()>>,
    file_watcher: Option<JoinHandle<()>>,
    graph_sync: Option<JoinHandle<()>>,
    timer_worker: JoinHandle<()>,
    job_event: JoinHandle<()>,
    ann_worker: JoinHandle<()>,
    wake_listener: Option<JoinHandle<()>>,
    wake_consumer: JoinHandle<()>,
    coredump_poll: Option<JoinHandle<()>>,
    browser_server: Option<JoinHandle<()>>,
}

fn main() -> ExitCode {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    configure_model_allocations();
    run()
}

/// Repeated speech-model loads can raise glibc's adaptive mmap threshold,
/// leaving large buffers in fragmented arenas even after the idle reaper
/// unloads both sessions. Allow glibc to unmap them on release. Limit the
/// setting to orcad and respect administrator/user allocator tuning.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn configure_model_allocations() {
    // MALLOC_ARENA_MAX=2 in the systemd unit caps arena count only.
    // glibc disables dynamic threshold adjustment for these four knobs.
    if [
        "MALLOC_MMAP_THRESHOLD_",
        "MALLOC_MMAP_MAX_",
        "MALLOC_TOP_PAD_",
        "MALLOC_TRIM_THRESHOLD_",
    ]
    .iter()
    .any(|name| std::env::var_os(name).is_some())
        || std::env::var_os("GLIBC_TUNABLES").is_some_and(|s| {
            s.to_string_lossy()
                .split(':')
                .any(|field| field.starts_with("glibc.malloc."))
        })
    {
        return;
    }
    // SAFETY: Called before starting Tokio or any worker thread. Both
    // arguments are integers. Failure preserves the system allocator policy.
    unsafe {
        libc::mallopt(libc::M_MMAP_THRESHOLD, 512 * 1024);
    }
}

#[tokio::main]
async fn run() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("orca=info")),
        )
        .with_target(false)
        .compact()
        .init();

    let cli = Cli::parse();

    let active_config_path = cli
        .config
        .as_deref()
        .map(expand_tilde)
        .or_else(|| {
            std::env::var_os("ORCA_CONFIG")
                .filter(|v| !v.is_empty())
                .map(|v| expand_tilde(std::path::Path::new(&v)))
        })
        .unwrap_or_else(default_config_path);

    let mut cfg = match load_config(cli.config.as_deref()) {
        Ok(c) => c,
        Err(err) => {
            error!(error = %err, "Failed to load configuration");
            return ExitCode::FAILURE;
        }
    };
    register_daemon_scrubbed_env_vars(&cfg);
    let mut startup_brain_cfg = BrainConfig::default();
    let mut startup_gemini_api_key: Option<String> = None;
    if let Ok(raw_cfg) = std::fs::read_to_string(&active_config_path) {
        if let Ok(file_cfg) = toml::from_str::<Config>(&raw_cfg) {
            startup_brain_cfg = file_cfg.brain;
            startup_gemini_api_key = file_cfg
                .gemini
                .api_key
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
        }
        let unknown_keys = find_unknown_config_keys(&raw_cfg);
        if !unknown_keys.is_empty() {
            warn!(
                path = %active_config_path.display(),
                keys = ?unknown_keys,
                "Ignoring unknown keys in config.toml (check for typos or version mismatch)"
            );
        }
    }
    if let Some(sock) = cli.socket {
        cfg.ipc.socket_path = expand_tilde(&sock);
    }
    if let Some(db) = cli.ledger {
        cfg.ledger.db_path = expand_tilde(&db);
    }
    if cli.no_wake {
        cfg.wake.enabled = false;
    }
    if cli.no_notifications {
        cfg.notifications.enabled = false;
    }

    let ledger = match Ledger::open_with_retention(&cfg.ledger.db_path, cfg.ledger.retention_days) {
        Ok(l) => l,
        Err(err) => {
            error!(
                path = %cfg.ledger.db_path.display(),
                error = %err,
                "Failed to initialize SQLite WAL ledger"
            );
            return ExitCode::FAILURE;
        }
    };

    let (brain_provider, brain, brain_init_err) = build_daemon_brain_with_fallback(&cfg);
    let configured_brain_provider = cfg.effective_brain_provider();
    let configured_brain_model = cfg.effective_brain_model();
    let custom_startup_brain =
        if !is_curated_brain_preset(configured_brain_provider.as_str(), &configured_brain_model) {
            Some((configured_brain_provider, configured_brain_model))
        } else {
            None
        };
    let brain_runtime: Arc<RwLock<BrainRuntime>> = Arc::new(RwLock::new(BrainRuntime {
        provider: Arc::clone(&brain_provider),
        orchestrator: Arc::clone(&brain),
    }));
    if let Some(ref err) = brain_init_err {
        error!(
            provider = %cfg.effective_brain_provider(),
            error = %err,
            "Failed to initialize configured brain provider; continuing in Tier-0-only mode"
        );
        if cli.validate_model {
            return ExitCode::FAILURE;
        }
    }

    let runtime_mode_atomic = Arc::new(AtomicU8::new(cfg.runtime.mode.to_u8()));

    let decision_client = Arc::new(
        match DecisionClient::new(
            cfg.decisions.clone(),
            cfg.gemini
                .api_key
                .clone()
                .filter(|_| cfg.gemini.targets_google()),
        ) {
            Ok(d) => d,
            Err(err) => {
                warn!(error = %err, "Failed to initialize Decisions API client; running fail-open without Decisions");
                let mut disabled = cfg.decisions.clone();
                disabled.enabled = false;
                DecisionClient::new(disabled, None)
                    .expect("disabled DecisionClient must initialize")
            }
        },
    );
    let gated_decisions = Arc::new(RuntimeModeDecisionGate::new(
        decision_client,
        Arc::clone(&runtime_mode_atomic),
    ));
    let turn_gate: Arc<dyn TurnGate> = Arc::clone(&gated_decisions) as Arc<dyn TurnGate>;
    let aux_decisions: Arc<dyn AuxiliaryDecisionGate> =
        gated_decisions as Arc<dyn AuxiliaryDecisionGate>;

    if cli.validate_model {
        if brain.is_configured() {
            match brain.validate_model().await {
                Ok(info) => info!(
                    provider = brain_provider.provider_id(),
                    model = %info.model_id,
                    "Validated active brain model"
                ),
                Err(err) => {
                    error!(
                        provider = brain_provider.provider_id(),
                        error = %err,
                        "Brain model validation failed"
                    );
                    return ExitCode::FAILURE;
                }
            }
        } else {
            warn!(
                provider = brain_provider.provider_id(),
                env_var = ?cfg.effective_brain_api_key_env(),
                "--validate-model requested, but active brain provider API key is not configured"
            );
        }
    }

    let daemon_sandbox_cfg = build_daemon_sandbox_config(&cfg);
    let harness_idle = Duration::from_secs(cfg.jobs.idle_timeout_secs);
    let harness_adapters: Vec<Arc<dyn HarnessAdapter>> = vec![
        Arc::new(
            AgyAdapter::new()
                .with_idle_timeout(harness_idle)
                .with_sandbox_config(daemon_sandbox_cfg.clone()),
        ),
        Arc::new(
            ClaudeAdapter::new()
                .with_idle_timeout(harness_idle)
                .with_sandbox_config(daemon_sandbox_cfg.clone()),
        ),
        Arc::new(
            CodexAdapter::new()
                .with_idle_timeout(harness_idle)
                .with_sandbox_config(daemon_sandbox_cfg.clone()),
        ),
    ];
    let (jobs, job_rx) = match JobManager::open_with_adapters(
        &cfg.ledger.db_path,
        cfg.jobs.clone(),
        cfg.ledger.retention_days,
        harness_adapters,
    ) {
        Ok((jm, rx)) => (
            jm.with_worker_sandbox(cfg.jobs.worker_sandbox)
                .with_shared_runtime_mode(Arc::clone(&runtime_mode_atomic)),
            rx,
        ),
        Err(err) => {
            error!(
                path = %cfg.ledger.db_path.display(),
                error = %err,
                "Failed to initialize async JobManager"
            );
            return ExitCode::FAILURE;
        }
    };
    let last_announced_job_id: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

    let audio = Arc::new(AudioManager::new(cfg.audio.clone()));
    match orca::audio::PttRecording::cleanup_abandoned(&audio.ptt_wav_path()) {
        Ok(0) => {}
        Ok(count) => info!(count, "Removed abandoned push-to-talk recordings"),
        Err(err) => warn!(error = %err, "Could not check for abandoned push-to-talk recordings"),
    }
    let asr = AsrEngine::new(cfg.asr.clone());
    let wake = WakeController::new_with_asr(cfg.wake.clone(), cfg.audio.clone(), &asr);
    let (tts, tts_status_note) = create_tts_engine(&cfg.tts);

    let vad_session = try_load_silero_vad(&cfg.wake.models_dir, &cfg.wake.ort_dylib_path)
        .map(|s| Arc::new(Mutex::new(s)));
    let initial_aec_active = tokio::task::spawn_blocking({
        let audio_cfg = cfg.audio.clone();
        move || probe_live_aec_active(&audio_cfg)
    })
    .await
    .unwrap_or(false);
    let initial_conv_mode = cfg.duplex.conversation_mode_default;
    let initial_builtin_speaker =
        detect_builtin_speaker_output_for_target(cfg.audio.playback_target.as_deref()).await;
    let initial_barge_in_armed = cfg.duplex.should_arm_barge_in(
        vad_session.is_some(),
        initial_aec_active,
        initial_builtin_speaker,
    );

    let submap = SubmapController::new(cfg.effective_hyprland_escape_submap());
    let ducker = AudioDucker::new(
        cfg.audio.duck_on_listen,
        cfg.audio.effective_duck_volume_pct(),
    );
    let ptt = PttSessionManager::with_ducker(
        Arc::clone(&submap),
        Arc::clone(&ducker),
        cfg.audio.min_ptt_duration_ms,
    );
    audio.reset_audio_level();
    let ui = UiStatePublisher::new_with_glow_mode(
        default_ui_state_path(),
        UiPublisherInit {
            default_model_id: Some(brain.model_id()),
            tts_engine: tts.name(),
            wake_enabled: wake.is_enabled(),
            wake_available: wake.is_available(),
            privacy_mode: cfg.ledger.privacy_mode,
            glow_mode: cfg.ui.glow_mode,
        },
        Some(&ledger),
    );
    ui.set_wake_access(wake.active_model_name(), wake.full_assistant());
    {
        let initial_provider_id = brain_provider.provider_id();
        let initial_model_id = brain_provider.model_id();
        let (initial_brain_label, _) =
            brain_model_display_label(initial_provider_id, initial_model_id);
        let initial_brain_options = build_brain_options_with_env(
            &cfg,
            Some(&startup_brain_cfg),
            startup_gemini_api_key.as_deref(),
            custom_startup_brain.as_ref(),
            (initial_provider_id, initial_model_id),
            |k| std::env::var(k).ok(),
        );
        ui.set_brain_state(
            initial_provider_id,
            initial_model_id,
            &initial_brain_label,
            initial_brain_options,
        );
        let initial_runtime_label =
            format_runtime_mode_label(cfg.runtime.mode, &initial_brain_label, &cfg.runtime);
        let initial_local_available = is_local_runtime_configured(&cfg);
        let initial_cloud_live_available =
            is_cloud_live_configured_with_env(&cfg, startup_gemini_api_key.as_deref(), |k| {
                std::env::var(k).ok()
            });
        ui.set_runtime_mode(
            cfg.runtime.mode,
            &initial_runtime_label,
            initial_local_available,
            initial_cloud_live_available,
        );
    }
    let surfaces = Arc::new(SurfaceRegistry::new());
    let overlay_expiry_cancel: Arc<Mutex<Option<CancellationToken>>> = Arc::new(Mutex::new(None));
    let glance_expiry_cancel: Arc<Mutex<Option<CancellationToken>>> = Arc::new(Mutex::new(None));
    let timers = TimerManager::new();
    let (timer_fire_tx, timer_fire_rx) = mpsc::channel::<TimerCompletion>(64);
    let routines_path = default_routines_path();
    let routines_cache: Arc<Mutex<(Option<SystemTime>, RoutineStore)>> =
        Arc::new(Mutex::new((None, RoutineStore::empty())));
    let _ = load_routines_from_disk(&routines_path, &routines_cache);
    let crash_triage = CrashTriageTracker::new(&cfg.events);
    let active_turn: Arc<Mutex<Option<ActiveTurn>>> = Arc::new(Mutex::new(None));
    let pending_browser_approvals: PendingBrowserApprovals = Arc::new(Mutex::new(HashMap::new()));
    let browser_approver = DaemonBrowserApprovalRequester {
        surfaces: Arc::clone(&surfaces),
        overlay_expiry_cancel: Arc::clone(&overlay_expiry_cancel),
        ui: Arc::clone(&ui),
        pending: Arc::clone(&pending_browser_approvals),
        audio: Some(Arc::clone(&audio)),
    };

    let shutdown = CancellationToken::new();
    let shutdown_cancel = Arc::new(AtomicBool::new(false));
    {
        let bridge_shutdown = shutdown.clone();
        let bridge_cancel = Arc::clone(&shutdown_cancel);
        tokio::spawn(async move {
            bridge_shutdown.cancelled().await;
            bridge_cancel.store(true, Ordering::SeqCst);
        });
    }
    // Non-blocking startup probe warmups so the first delegated background job never pays a
    // synchronous `systemd-run --user --scope` or `pasta` probe stall on the interactive path.
    tokio::task::spawn_blocking(warmup_systemd_scope_probe);
    tokio::task::spawn_blocking(warmup_pasta_probe);

    // Initialize lazy, zero-RAM-when-idle local ONNX embedding backend (`bge-small-en-v1.5` INT8).
    // Never allocates an ONNX session until the first embedding request and falls back cleanly to
    // SQLite FTS5 whenever model files are not installed.
    let embedder_onnx = Arc::new(OnnxEmbedder::new(build_onnx_embedder_config(
        &cfg.embeddings,
    )));
    let embedder: Arc<dyn EmbeddingBackend> =
        Arc::clone(&embedder_onnx) as Arc<dyn EmbeddingBackend>;
    let embed_sync_queue = Arc::new(EmbedSyncQueue::default());

    // Initialize local allowlist-first FileIndex (`~/.local/state/orca/file_index.db`, 0600);
    // fail-open with a warning if disabled or unavailable.
    let file_index: Option<Arc<FileIndex>> = if cfg.files.enabled {
        let file_cfg = build_file_index_config(&cfg.files);
        match FileIndex::open(file_cfg) {
            Ok(idx) => {
                info!(
                    db = %idx.config().db_path.display(),
                    roots = idx.allowed_roots().len(),
                    watch = idx.config().watch_enabled,
                    "Initialized local FileIndex"
                );
                Some(Arc::new(idx))
            }
            Err(err) => {
                warn!(
                    error = %err,
                    "Failed to initialize local FileIndex; continuing without local file discovery"
                );
                None
            }
        }
    } else {
        None
    };

    // Start native browser bridge listener (`$XDG_RUNTIME_DIR/orca/browser.sock`).
    let (browser, browser_server_handle) = if cfg.browser.enabled {
        let ui_browser = Arc::clone(&ui);
        let status_cb: Arc<dyn Fn(bool) + Send + Sync> = Arc::new(move |connected| {
            ui_browser.update_browser_connected(connected);
        });
        match BrowserManager::start(cfg.browser.clone(), shutdown.clone(), Some(status_cb)).await {
            Ok((mgr, handle)) => {
                let ui_activity = Arc::clone(&ui);
                let activity_privacy = cfg.ledger.privacy_mode;
                let activity_cb: ActivityCallback = Arc::new(move |activity| {
                    let display =
                        format_browser_activity_for_ui(activity.as_deref(), activity_privacy);
                    ui_activity.update_browser_activity(display.as_deref());
                });
                mgr.set_privacy_mode(cfg.ledger.privacy_mode);
                mgr.set_on_activity_change(Some(activity_cb));
                (Some(mgr), Some(handle))
            }
            Err(err) => {
                warn!(
                    error = %err,
                    "Failed to bind browser bridge socket; continuing without native browser control"
                );
                (None, None)
            }
        }
    } else {
        (None, None)
    };

    // Keep clipboard reads available in-memory for Gemini grounding while redacting
    // persisted ledger records via `redact_tool_result_for_ledger` when `privacy_mode` is enabled,
    // enforcing screen_inspect and personal memory privacy explicitly, and honoring
    // `send_window_title` / `send_open_apps` when returning desktop status to Gemini.
    let mut actions = ActionExecutor::new(false)
        .with_llm_context_privacy(
            cfg.effective_brain_send_window_title(),
            cfg.gemini.send_open_apps,
        )
        .with_jobs_config(cfg.jobs.clone())
        .with_brain_provider(Arc::new(RuntimeBrainProviderProxy::new(Arc::clone(
            &brain_runtime,
        ))))
        .with_shared_runtime_mode(Arc::clone(&runtime_mode_atomic))
        .with_screen_inspect_privacy_mode(cfg.ledger.privacy_mode)
        .with_memory_privacy_mode(cfg.ledger.privacy_mode);
    let routine_actions = actions.clone();
    actions = actions.with_url_approval_requester(Arc::new(browser_approver.clone()));
    actions = actions.with_assistant_backend(Arc::new(DaemonAssistantBridge {
        ledger: ledger.clone(),
        usage_pricing: cfg.usage.clone(),
        privacy_mode: cfg.ledger.privacy_mode,
        timers: timers.clone(),
        timer_fire_tx: timer_fire_tx.clone(),
        routines_path: routines_path.clone(),
        routines_cache: Arc::clone(&routines_cache),
        routine_actions,
        ui: Arc::clone(&ui),
        embedder: Arc::clone(&embedder),
        max_embedded_memories: cfg.embeddings.max_embedded_memories,
        embed_sync_queue: Arc::clone(&embed_sync_queue),
        shutdown: shutdown.clone(),
        shutdown_cancel: Arc::clone(&shutdown_cancel),
    }));
    if cfg.jobs.enabled {
        actions = actions.with_job_backend(Arc::new(DaemonJobBridge {
            jobs: jobs.clone(),
            jobs_cfg: cfg.jobs.clone(),
            last_announced_job_id: Arc::clone(&last_announced_job_id),
            surfaces: Arc::clone(&surfaces),
            overlay_expiry_cancel: Arc::clone(&overlay_expiry_cancel),
            ui: Arc::clone(&ui),
            audio: Some(Arc::clone(&audio)),
        }));
    }
    if let Some(ref browser_mgr) = browser {
        actions = actions.with_browser_backend(Arc::new(DaemonBrowserBridge {
            input_cancel: None,
            browser: browser_mgr.clone(),
            aux_decisions: Arc::clone(&aux_decisions),
            brain_runtime: Arc::clone(&brain_runtime),
            runtime_mode: Arc::clone(&runtime_mode_atomic),
            approver: browser_approver.clone(),
            active_turn: Arc::clone(&active_turn),
            sandbox_config: daemon_sandbox_cfg.clone(),
        }));
    }
    if let Some(ref idx) = file_index {
        actions = actions.with_file_backend(Arc::new(DaemonFileBridge {
            index: Arc::clone(idx),
            privacy_mode: cfg.ledger.privacy_mode,
            surfaces: Arc::clone(&surfaces),
            glance_expiry_cancel: Arc::clone(&glance_expiry_cancel),
            ui: Arc::clone(&ui),
            embedder: Arc::clone(&embedder),
        }));
    }
    // Only expose ReadOnly & Safe tools to Gemini (excludes window_close_active, system_lock & system_suspend).
    // Omit `screen_inspect` when `privacy_mode = true`, delegation tools when `[jobs].enabled = false`,
    // browser tools when disabled, and file tools when `[files].enabled = false` or FileIndex failed.
    let tools = build_daemon_gemini_tools(
        cfg.ledger.privacy_mode,
        cfg.jobs.enabled,
        file_index.is_some(),
        browser.is_some(),
    );

    let server = match IpcServer::bind(&cfg.ipc.socket_path).await {
        Ok(s) => s,
        Err(err) => {
            error!(
                socket = %cfg.ipc.socket_path.display(),
                error = %err,
                "Failed to bind IPC socket"
            );
            return ExitCode::FAILURE;
        }
    };

    // Only the socket owner may restore and schedule timers.
    let mut path = cfg.ledger.db_path.as_os_str().to_owned();
    path.push(".timers.json");
    let timer_file = PathBuf::from(path);
    let private = cfg.ledger.privacy_mode;
    let resume = timers.clone();
    let fire = timer_fire_tx.clone();
    match tokio::task::spawn_blocking(move || resume.resume(timer_file, private, fire)).await {
        Ok(Ok(count)) if count > 0 => info!(count, "Resumed countdown timers"),
        Ok(Ok(_)) => {}
        Ok(Err(reason)) => {
            timers.suspend();
            warn!(%reason, "Timer recovery unavailable. Timer controls are suspended to protect saved countdowns.")
        }
        Err(_) => {
            timers.suspend();
            warn!("Timer recovery interrupted. Timer controls are suspended.");
        }
    }

    // Sweep any stale per-job session staging directories left behind after a prior SIGKILL,
    // strictly after `IpcServer::bind` succeeds so an accidental second `orcad` launch never
    // deletes an active daemon's live session staging directories.
    orca::harness::sandbox::cleanup_stale_session_staging();

    let asr_status = asr.backend_status();
    let session_id = Uuid::new_v4().to_string();
    info!(
        session = %session_id,
        socket = %cfg.ipc.socket_path.display(),
        ledger = %cfg.ledger.db_path.display(),
        tts = tts.name(),
        asr_backend = asr_status.active_backend,
        asr_onnx_installed = asr_status.onnx_installed,
        wake_enabled = wake.is_enabled(),
        wake_available = wake.is_available(),
        runtime_mode = cfg.runtime.mode.as_str(),
        brain_provider = brain_provider.provider_id(),
        brain_model = brain_provider.model_id(),
        brain_configured = brain_provider.is_configured(),
        gemini_model = brain_provider.model_id(),
        gemini_configured = brain_provider.is_configured(),
        decisions_enabled = turn_gate.is_available(),
        decisions_model = %turn_gate.model_id(),
        worker_sandbox = jobs.worker_sandbox().as_str(),
        conversation_mode = initial_conv_mode,
        vad_loaded = vad_session.is_some(),
        aec_active = initial_aec_active,
        builtin_speaker_active = initial_builtin_speaker,
        duplex_barge_in_armed = initial_barge_in_armed,
        embeddings_available = embedder_onnx.is_available(),
        "orcad started"
    );
    if let Some(note) = wake.status_note() {
        info!(wake = %note, "Wake-word status");
    }
    if let Some(ref note) = tts_status_note {
        info!(tts = %note, "TTS status");
    }

    info!(
        ui_state = %ui.path().display(),
        audio_level = %audio.level_path().display(),
        "Initialized UI presence state publisher"
    );

    let session = Arc::new(Mutex::new(SessionService::new(cfg.gemini.thread_idle_secs)));
    let thread_expiry_cancel: Arc<Mutex<Option<CancellationToken>>> = Arc::new(Mutex::new(None));
    let live_config = Arc::new(RwLock::new(Arc::new(cfg)));

    let state = Arc::new(DaemonState {
        live_config,
        runtime_mode: runtime_mode_atomic,
        active_config_path,
        sandbox_config: daemon_sandbox_cfg,
        session_id,
        started_at: Instant::now(),
        shutdown: shutdown.clone(),
        shutdown_cancel: Arc::clone(&shutdown_cancel),
        config_swap_lock: AsyncMutex::new(()),
        voice: VoiceState {
            audio,
            asr,
            wake,
            tts,
            tts_status_note,
            submap,
            ducker,
            ptt,
            wake_hold: Arc::new(WakeHoldState::new()),
            conversation_mode: AtomicBool::new(initial_conv_mode),
            live_conversation: Arc::new(Mutex::new(None)),
            conversation_off_epoch: AtomicU64::new(0),
            live_continuity: orca::live::LiveContinuity::default(),
            awaiting_followup: Arc::new(AtomicBool::new(false)),
            aec_active: AtomicBool::new(initial_aec_active),
            builtin_speaker_active: Arc::new(AtomicBool::new(initial_builtin_speaker)),
            builtin_speaker_checked_at: Mutex::new(Some(Instant::now())),
            bluetooth_speaker_reprobe_cancel: Mutex::new(None),
            vad_session,
            barge_in_missing_vad_logged: AtomicBool::new(false),
            prewarmed_live: Mutex::new(None),
        },
        brain: BrainState {
            draft: Default::default(),
            memory_review: Default::default(),
            chat_note: Default::default(),
            startup_brain_cfg,
            startup_gemini_api_key,
            custom_startup_brain,
            brain_runtime,
            turn_gate,
            aux_decisions,
            actions,
            tools,
            session,
            thread_expiry_cancel,
            last_file_results: Arc::new(Mutex::new(None)),
            calculation: Mutex::new(None),
            last_volume: Mutex::new(None),
            timer_prompt: Mutex::new(None),
            turns_this_session: AtomicU64::new(0),
            next_turn_seq: AtomicU64::new(0),
            active_turn,
            turn_mutex: AsyncMutex::new(()),
        },
        ui: UiSurfaceState {
            publisher: ui,
            registry: surfaces,
            overlay_expiry_cancel,
            glance_expiry_cancel,
            timers,
            routines_path,
            routines_cache,
            crash_triage,
        },
        storage: StorageState {
            ledger,
            file_index: file_index.clone(),
            reindex_in_flight: Arc::new(AtomicBool::new(false)),
            embedder_onnx,
            embedder,
            embed_sync_queue,
        },
        delegation: DelegationState {
            jobs,
            last_announced_job_id,
            browser,
            browser_approver,
            pending_browser_approvals,
            next_browser_op_id: AtomicU64::new(0),
            active_browser_cancels: Arc::new(Mutex::new(HashMap::new())),
        },
    });

    // Populate ui_state.json with persisted recent jobs, pending worktree diff cards & duplex flags right away on startup.
    state
        .ui
        .publisher
        .update_duplex_state(initial_conv_mode, initial_barge_in_armed);
    state.refresh_ui_jobs_async().await;
    state.rehydrate_pending_worktree_diff_cards_async().await;
    state.refresh_usage_summary().await;
    if state.ui.timers.active_count() > 0 {
        state.publish_timers_card(false);
    }

    let workers = spawn_background_workers(
        &state,
        file_index.as_ref(),
        BackgroundWorkerChannels {
            timer_fire_rx,
            job_rx,
            browser_server_handle,
        },
        cli.validate_model,
        &shutdown,
        &shutdown_cancel,
    );

    // Handle SIGINT and SIGTERM gracefully.
    let signal_shutdown = shutdown.clone();
    let signal_shutdown_cancel = Arc::clone(&shutdown_cancel);
    tokio::spawn(async move {
        wait_for_shutdown_signal().await;
        info!("Shutdown signal received");
        signal_shutdown_cancel.store(true, Ordering::SeqCst);
        signal_shutdown.cancel();
    });

    let ipc_state = Arc::clone(&state);
    let ipc_res = server
        .serve(shutdown.clone(), move |req| {
            let st = Arc::clone(&ipc_state);
            async move { st.handle_ipc(req).await }
        })
        .await;

    shutdown_daemon(&state, workers, &shutdown, &shutdown_cancel).await;

    match ipc_res {
        Ok(()) => {
            info!("orcad stopped cleanly");
            ExitCode::SUCCESS
        }
        Err(err) => {
            error!(error = %err, "IPC server terminated with error");
            ExitCode::FAILURE
        }
    }
}

struct BackgroundWorkerChannels {
    timer_fire_rx: mpsc::Receiver<TimerCompletion>,
    job_rx: mpsc::Receiver<JobEvent>,
    browser_server_handle: Option<JoinHandle<()>>,
}

fn spawn_background_workers(
    state: &Arc<DaemonState>,
    file_index: Option<&Arc<FileIndex>>,
    channels: BackgroundWorkerChannels,
    cli_validate_model: bool,
    shutdown: &CancellationToken,
    shutdown_cancel: &Arc<AtomicBool>,
) -> BackgroundWorkers {
    let BackgroundWorkerChannels {
        mut timer_fire_rx,
        mut job_rx,
        browser_server_handle,
    } = channels;
    let cfg = state.config_snapshot();

    let ptt_monitor = {
        let state = Arc::clone(state);
        let shutdown = shutdown.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    _ = shutdown.cancelled() => break,
                    _ = state.voice.audio.wait_for_ptt_failure() => state.handle_ptt_failure().await,
                }
            }
        })
    };

    // Unified lightweight idle-session reaper: ticks every 60s and offloads idle Kokoro TTS,
    // BGE embedding, and duplex Silero VAD ONNX session teardown + glibc heap trimming onto a
    // blocking thread so Tokio async workers are never stalled.
    let idle_reaper = {
        let idle_reaper_state = Arc::clone(state);
        let idle_reaper_shutdown = shutdown.clone();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(60));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            ticker.tick().await; // skip immediate startup tick
            loop {
                tokio::select! {
                    biased;
                    _ = idle_reaper_shutdown.cancelled() => break,
                    _ = ticker.tick() => {
                        let reap_state = Arc::clone(&idle_reaper_state);
                        let _ = tokio::task::spawn_blocking(move || {
                            reap_state.run_idle_reap_cycle();
                        })
                        .await;
                    }
                }
            }
        })
    };

    let asr_idle_reaper = state.voice.asr.spawn_idle_reaper(shutdown.clone());

    // Spawn non-blocking startup file-index reconciliation, scoped `inotify` watcher,
    // incremental watcher dirty-generation embed poller, and deterministic OS graph sync.
    let file_embed_synced_gen = Arc::new(AtomicU64::new(0));
    let file_reconcile = if let Some(idx) = file_index {
        let reconcile_idx = Arc::clone(idx);
        let reconcile_ui = Arc::clone(&state.ui.publisher);
        let reconcile_surfaces = Arc::clone(&state.ui.registry);
        let reconcile_glance_cancel = Arc::clone(&state.ui.glance_expiry_cancel);
        let startup_embedder = Arc::clone(&state.storage.embedder);
        let startup_busy = Arc::clone(&state.storage.embed_sync_queue);
        let startup_shutdown = shutdown.clone();
        let startup_shutdown_cancel = Arc::clone(shutdown_cancel);
        let startup_synced_gen = Arc::clone(&file_embed_synced_gen);
        let startup_ledger = state.storage.ledger.clone();
        let max_embedded_files = cfg.embeddings.max_embedded_files;
        let max_embedded_memories = cfg.embeddings.max_embedded_memories;
        Some(tokio::spawn(async move {
            let idx_for_reconcile = Arc::clone(&reconcile_idx);
            let ui_for_reconcile = Arc::clone(&reconcile_ui);
            let surfaces_for_reconcile = Arc::clone(&reconcile_surfaces);
            let glance_for_reconcile = Arc::clone(&reconcile_glance_cancel);
            let cancel_for_reconcile = Arc::clone(&startup_shutdown_cancel);
            let reconcile_res = tokio::task::spawn_blocking(move || {
                match idx_for_reconcile.reconcile_startup_with_progress_cancellable(
                    &cancel_for_reconcile,
                    |st| {
                        ui_for_reconcile
                            .set_file_index_summary(Some(to_ui_file_index_summary(&st)));
                    },
                ) {
                    Ok(stats) => {
                        let final_status = idx_for_reconcile.status();
                        refresh_file_index_status_surface_if_active(
                            &surfaces_for_reconcile,
                            &glance_for_reconcile,
                            &ui_for_reconcile,
                            &final_status,
                        );
                        info!(
                            files = stats.total_files,
                            folders = stats.total_folders,
                            snippets = stats.total_snippets,
                            "Local file index startup reconciliation complete"
                        );
                        true
                    }
                    Err(FileError::Cancelled) => {
                        info!("Local file index startup reconciliation cancelled on shutdown");
                        false
                    }
                    Err(err) => {
                        let final_status = idx_for_reconcile.status();
                        refresh_file_index_status_surface_if_active(
                            &surfaces_for_reconcile,
                            &glance_for_reconcile,
                            &ui_for_reconcile,
                            &final_status,
                        );
                        warn!(error = %err, "Local file index startup reconciliation failed");
                        false
                    }
                }
            })
            .await;
            if matches!(reconcile_res, Ok(true))
                && !startup_shutdown.is_cancelled()
                && !startup_shutdown_cancel.load(Ordering::Acquire)
                && startup_embedder.is_available()
            {
                let cur_gen = reconcile_idx.embeddings_dirty_generation();
                if spawn_background_embed_sync(
                    startup_busy,
                    EmbedSyncRequest {
                        embedder: startup_embedder,
                        shutdown: startup_shutdown,
                        shutdown_cancel: startup_shutdown_cancel,
                        file_index: Some(reconcile_idx),
                        max_embedded_files,
                        file_batch_limit: 200,
                        ledger: Some(startup_ledger),
                        max_embedded_memories,
                        ledger_batch_limit: 200,
                        log_unchanged_as_info: true,
                    },
                ) {
                    startup_synced_gen.store(cur_gen, Ordering::Release);
                }
            }
        }))
    } else {
        if state.storage.embedder.is_available() {
            state.spawn_ledger_embed_sync(200, true);
        }
        None
    };

    let file_embed_watcher = if let Some(idx) = file_index {
        if cfg.embeddings.enabled {
            let watch_idx = Arc::clone(idx);
            let watch_embedder = Arc::clone(&state.storage.embedder);
            let watch_busy = Arc::clone(&state.storage.embed_sync_queue);
            let watch_shutdown = shutdown.clone();
            let watch_shutdown_cancel = Arc::clone(shutdown_cancel);
            let watch_synced_gen = Arc::clone(&file_embed_synced_gen);
            let max_embedded_files = cfg.embeddings.max_embedded_files;
            Some(tokio::spawn(async move {
                let mut interval = tokio::time::interval(Duration::from_secs(15));
                interval.tick().await; // skip immediate startup tick
                loop {
                    tokio::select! {
                        biased;
                        _ = watch_shutdown.cancelled() => break,
                        _ = interval.tick() => {
                            if watch_shutdown_cancel.load(Ordering::Acquire)
                                || !watch_embedder.is_available()
                                || watch_busy.is_busy()
                            {
                                continue;
                            }
                            let cur_gen = watch_idx.embeddings_dirty_generation();
                            let prev_gen = watch_synced_gen.load(Ordering::Acquire);
                            let mut needs_sync = cur_gen != prev_gen;
                            if !needs_sync {
                                let idx_p = Arc::clone(&watch_idx);
                                let model_ver = watch_embedder.model_version().to_string();
                                needs_sync = tokio::task::spawn_blocking(move || {
                                    idx_p
                                        .pending_embeddings_count(&model_ver, max_embedded_files)
                                        .unwrap_or(0)
                                        > 0
                                })
                                .await
                                .unwrap_or(false);
                            }
                            if needs_sync
                                && spawn_background_embed_sync(
                                    Arc::clone(&watch_busy),
                                    EmbedSyncRequest {
                                        embedder: Arc::clone(&watch_embedder),
                                        shutdown: watch_shutdown.clone(),
                                        shutdown_cancel: Arc::clone(&watch_shutdown_cancel),
                                        file_index: Some(Arc::clone(&watch_idx)),
                                        max_embedded_files,
                                        file_batch_limit: 200,
                                        ledger: None,
                                        max_embedded_memories: 0,
                                        ledger_batch_limit: 0,
                                        log_unchanged_as_info: false,
                                    },
                                )
                            {
                                watch_synced_gen.store(cur_gen, Ordering::Release);
                            }
                        }
                    }
                }
            }))
        } else {
            None
        }
    } else {
        None
    };

    let file_watcher = if cfg.files.watch_enabled {
        file_index.and_then(|idx| {
            let watcher_ui = Arc::clone(&state.ui.publisher);
            match idx.spawn_watcher_with_on_ready(shutdown.clone(), move |st| {
                watcher_ui.set_file_index_summary(Some(to_ui_file_index_summary(&st)));
            }) {
                Ok(h) => Some(h),
                Err(err) => {
                    warn!(error = %err, "Failed to start local file inotify watcher");
                    None
                }
            }
        })
    } else {
        None
    };

    let graph_sync = if !cfg.ledger.privacy_mode && cfg.jobs.enabled {
        let graph_sync_ledger = state.storage.ledger.clone();
        let graph_sync_dirs: Vec<PathBuf> = cfg
            .jobs
            .allowed_workdirs
            .iter()
            .map(|d| expand_tilde(d))
            .collect();
        Some(tokio::task::spawn_blocking(move || {
            let mut total_synced = 0usize;
            for dir in graph_sync_dirs {
                match graph_sync_ledger.sync_work_project_entities(&dir) {
                    Ok(n) => total_synced += n,
                    Err(err) => {
                        debug!(
                            dir = %dir.display(),
                            error = %err,
                            "OS project entity graph sync skipped for workdir"
                        );
                    }
                }
            }
            debug!(
                projects_synced = total_synced,
                "OS project entity graph startup sync complete"
            );
        }))
    } else {
        None
    };

    // Background countdown timer completion listener.
    let timer_worker = {
        let timer_state = Arc::clone(state);
        let timer_shutdown = shutdown.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = timer_shutdown.cancelled() => break,
                    maybe_done = timer_fire_rx.recv() => {
                        match maybe_done {
                            Some(done) => timer_state.deliver_timer_completion(done).await,
                            None => break,
                        }
                    }
                }
            }
        })
    };

    // Non-blocking background model validation when API key is configured.
    {
        let startup_rt = state.current_brain_runtime();
        if startup_rt.orchestrator.is_configured() && !cli_validate_model {
            tokio::spawn(async move {
                match startup_rt.orchestrator.validate_model().await {
                    Ok(info) => {
                        info!(
                            provider = startup_rt.provider.provider_id(),
                            model = %info.model_id,
                            "Verified active brain model"
                        );
                    }
                    Err(err) => {
                        warn!(
                            provider = startup_rt.provider.provider_id(),
                            error = %err,
                            "Startup brain model check reported an issue"
                        );
                    }
                }
            });
        }
    }

    // Periodic background ledger retention pruning while orcad stays resident.
    if cfg.ledger.retention_days > 0 {
        let prune_state = Arc::clone(state);
        let retention_days = cfg.ledger.retention_days;
        let prune_shutdown = shutdown.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(6 * 3600));
            interval.tick().await; // skip immediate tick (already pruned at startup)
            loop {
                tokio::select! {
                    _ = prune_shutdown.cancelled() => break,
                    _ = interval.tick() => {
                        let ledger_for_prune = prune_state.storage.ledger.clone();
                        match tokio::task::spawn_blocking(move || {
                            ledger_for_prune.prune_retention(retention_days)
                        })
                        .await
                        {
                            Ok(Ok(deleted)) if deleted > 0 => {
                                prune_state.refresh_ui_metadata_async().await;
                                info!(deleted, retention_days, "Pruned expired ledger turns");
                            }
                            Ok(Ok(_)) => {}
                            Ok(Err(err)) => {
                                warn!(error = %err, "Periodic ledger retention prune failed");
                            }
                            Err(err) => {
                                warn!(error = %err, "Periodic ledger retention prune task failed");
                            }
                        }
                        let jobs_for_prune = prune_state.delegation.jobs.clone();
                        match tokio::task::spawn_blocking(move || {
                            jobs_for_prune.prune_older_than(retention_days)
                        })
                        .await
                        {
                            Ok(Ok(deleted)) if deleted > 0 => {
                                prune_state.refresh_ui_jobs_async().await;
                                info!(deleted, retention_days, "Pruned expired delegated jobs");
                            }
                            Ok(Ok(_)) => {}
                            Ok(Err(err)) => {
                                warn!(error = %err, "Periodic delegated jobs retention prune failed");
                            }
                            Err(err) => {
                                warn!(error = %err, "Periodic delegated jobs retention prune task failed");
                            }
                        }
                    }
                }
            }
        });
    }

    // Background job event consumer & dedicated announcement worker.
    let announcement_queue = AnnouncementQueue::new();
    let job_event = {
        let job_event_state = Arc::clone(state);
        let job_event_queue = Arc::clone(&announcement_queue);
        let job_event_shutdown = shutdown.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = job_event_shutdown.cancelled() => break,
                    maybe_ev = job_rx.recv() => {
                        match maybe_ev {
                            Some(JobEvent::Updated(_)) => {
                                job_event_state.refresh_ui_jobs_async().await;
                            }
                            Some(JobEvent::Cancelled(summary)) => {
                                // Never announce user-initiated cancels; refresh authoritative job snapshot
                                // and attach a review card if partial isolated edits were preserved.
                                job_event_state.refresh_ui_jobs_async().await;
                                if summary.worktree_state.as_deref() == Some("pending_review") {
                                    if let Ok(detail) = job_event_state
                                        .get_job_async(Some(summary.id.clone()))
                                        .await
                                    {
                                        job_event_state.attach_job_diff_surface(&detail, None);
                                    }
                                }
                            }
                            Some(JobEvent::Completed(detail)) => {
                                job_event_state.refresh_ui_jobs_async().await;
                                if detail.job.worktree_state.as_deref() == Some("pending_review") {
                                    job_event_state.attach_job_diff_surface(&detail, None);
                                }
                                job_event_queue.push(PendingJobAnnouncement {
                                    job_id: detail.job.id,
                                    title: detail.job.title,
                                    status: detail.job.status,
                                    enqueued_at: Instant::now(),
                                });
                            }
                            Some(JobEvent::Failed(detail)) => {
                                job_event_state.refresh_ui_jobs_async().await;
                                if detail.job.worktree_state.as_deref() == Some("pending_review") {
                                    job_event_state.attach_job_diff_surface(&detail, None);
                                }
                                job_event_queue.push(PendingJobAnnouncement {
                                    job_id: detail.job.id,
                                    title: detail.job.title,
                                    status: detail.job.status,
                                    enqueued_at: Instant::now(),
                                });
                            }
                            None => break,
                        }
                    }
                }
            }
        })
    };

    let ann_worker = {
        let ann_state = Arc::clone(state);
        let ann_queue = Arc::clone(&announcement_queue);
        let ann_shutdown = shutdown.clone();
        tokio::spawn(async move {
            loop {
                if !ann_queue.has_pending() {
                    tokio::select! {
                        _ = ann_shutdown.cancelled() => break,
                        _ = ann_queue.notify.notified() => {}
                    }
                }
                if ann_shutdown.is_cancelled() {
                    break;
                }

                // Never interrupt active PTT recording or hands-free follow-up listening.
                while ann_state.voice.ptt.is_active()
                    || ann_state.voice.audio.is_ptt_active()
                    || ann_state.is_awaiting_followup()
                {
                    tokio::select! {
                        _ = ann_shutdown.cancelled() => return,
                        _ = tokio::time::sleep(Duration::from_millis(50)) => {}
                    }
                }

                // Serialize cleanly with active voice turns via turn_mutex.
                let gate = tokio::select! {
                    _ = ann_shutdown.cancelled() => break,
                    g = ann_state.brain.turn_mutex.lock() => g,
                };

                // Re-check PTT & follow-up listening after acquiring turn_mutex so we never talk over a just-started hold.
                if ann_state.voice.ptt.is_active()
                    || ann_state.voice.audio.is_ptt_active()
                    || ann_state.is_awaiting_followup()
                {
                    drop(gate);
                    tokio::select! {
                        _ = ann_shutdown.cancelled() => break,
                        _ = tokio::time::sleep(Duration::from_millis(50)) => continue,
                    }
                }

                let items = ann_queue.drain();
                if let Some(coalesced) =
                    format_coalesced_announcement(&items, Instant::now(), STALE_ANNOUNCEMENT_WINDOW)
                {
                    // Inject strictly (job_id, user-derived short title, status) into brain history
                    // right as the announcement is delivered (NEVER untrusted summary/full_response).
                    for item in &items {
                        ann_state
                            .current_brain_orchestrator()
                            .record_background_job_note(&item.job_id, &item.title, item.status)
                            .await;
                    }
                    ann_state.deliver_job_announcement(coalesced).await;
                }
                drop(gate);
            }
        })
    };

    // Start local trigger-word listener & notification consumer.
    let (wake_tx, mut wake_rx) = mpsc::channel::<WakeNotification>(16);
    let wake_listener = state
        .voice
        .wake
        .spawn_listener_notifications(wake_tx, shutdown.clone());

    let wake_consumer = {
        let wake_consumer_state = Arc::clone(state);
        let wake_consumer_shutdown = shutdown.clone();
        tokio::spawn(async move {
            let mut preview = None;
            let mut detection = None;
            loop {
                tokio::select! {
                    _ = wake_consumer_shutdown.cancelled() => break,
                    maybe_notif = wake_rx.recv() => {
                        match maybe_notif {
                            Some(WakeNotification::Detected { wake_score, model_used, capture_epoch }) => {
                                preview = None;
                                detection = wake_consumer_state
                                    .handle_wake_detected(wake_score, &model_used, capture_epoch)
                                    .await
                                    .then_some(capture_epoch);
                            }
                            Some(WakeNotification::Pause(pause)) => {
                                preview = detection.and_then(|epoch|
                                    wake_consumer_state.prepare_wake_reply(pause, epoch)
                                );
                            }
                            Some(WakeNotification::SegmentReady(ev)) => {
                                let prepared = preview.take();
                                let Some(epoch) = detection.take() else { continue };
                                if wake_consumer_state.voice.wake.current_cancel_epoch() != epoch {
                                    wake_consumer_state.release_wake_submap().await;
                                    if !wake_consumer_state.voice.ptt.is_active() {
                                        wake_consumer_state.voice.audio.reset_audio_level();
                                        wake_consumer_state.ui.publisher.clear_wake_capture();
                                    }
                                    continue;
                                }
                                let st = Arc::clone(&wake_consumer_state);
                                tokio::spawn(async move {
                                    orca::tts::SpeechPreview::during(prepared, st.handle_wake_event(ev, epoch)).await;
                                });
                            }
                            Some(WakeNotification::BareWake {
                                wake_score,
                                model_used,
                            }) => {
                                preview = None;
                                let Some(epoch) = detection.take() else { continue };
                                if wake_consumer_state.voice.wake.current_cancel_epoch() != epoch {
                                    wake_consumer_state.release_wake_submap().await;
                                    if !wake_consumer_state.voice.ptt.is_active() {
                                        wake_consumer_state.voice.audio.reset_audio_level();
                                        wake_consumer_state.ui.publisher.clear_wake_capture();
                                    }
                                    continue;
                                }
                                let st = Arc::clone(&wake_consumer_state);
                                tokio::spawn(async move {
                                    st.handle_bare_wake(wake_score, model_used, epoch).await;
                                });
                            }
                            Some(WakeNotification::CaptureAborted) => {
                                preview = None;
                                if detection.take().is_none() { continue; }
                                wake_consumer_state.release_wake_submap().await;
                                if !wake_consumer_state.voice.ptt.is_active() {
                                    wake_consumer_state.voice.audio.reset_audio_level();
                                    wake_consumer_state.ui.publisher.clear_wake_capture();
                                }
                            }
                            None => break,
                        }
                    }
                }
            }
        })
    };

    let coredump_poll = state.spawn_coredump_poller(shutdown.clone());

    BackgroundWorkers {
        ptt_monitor,
        idle_reaper,
        asr_idle_reaper,
        file_reconcile,
        file_embed_watcher,
        file_watcher,
        graph_sync,
        timer_worker,
        job_event,
        ann_worker,
        wake_listener,
        wake_consumer,
        coredump_poll,
        browser_server: browser_server_handle,
    }
}

async fn shutdown_daemon(
    state: &Arc<DaemonState>,
    workers: BackgroundWorkers,
    shutdown: &CancellationToken,
    shutdown_cancel: &Arc<AtomicBool>,
) {
    // Guarantee any active capture, playback, background jobs, UI presence state, overlays, or Hyprland submap is cleanly torn down on exit.
    // Cancel `shutdown` and join all wake/event background producers BEFORE the final `ducker.force_restore()`
    // so no late wake event can ever re-duck playback after teardown.
    shutdown_cancel.store(true, Ordering::SeqCst);
    shutdown.cancel();
    state.voice.wake.cancel_active_capture();
    let _ = state.voice.ptt.abort_for_cancel(state.as_ref()).await;
    state.release_wake_submap().await;
    state.cancel_active_turn();
    state.cancel_thread_expiry_timer();
    cancel_glance_expiry(&state.ui.glance_expiry_cancel);
    state.ui.timers.suspend();
    state.dismiss_active_overlay();
    state.delegation.jobs.shutdown().await;
    if let Some(h) = workers.wake_listener {
        let _ = h.await;
    }
    if let Some(h) = workers.coredump_poll {
        let _ = h.await;
    }
    if let Some(h) = workers.browser_server {
        let _ = h.await;
    }
    if let Some(h) = workers.file_watcher {
        let _ = h.await;
    }
    if let Some(h) = workers.file_embed_watcher {
        let _ = h.await;
    }
    if let Some(h) = workers.file_reconcile {
        let _ = tokio::time::timeout(Duration::from_secs(5), h).await;
    }
    if let Some(h) = workers.graph_sync {
        h.abort();
        let _ = h.await;
    }
    let _ = workers.timer_worker.await;
    let _ = workers.wake_consumer.await;
    let _ = workers.ptt_monitor.await;
    let _ = workers.job_event.await;
    let _ = workers.ann_worker.await;
    let _ = workers.idle_reaper.await;
    let _ = workers.asr_idle_reaper.await;
    state.voice.audio.reset_audio_level();
    state.ui.publisher.set_idle();
    let ui = state.ui.publisher.clone();
    let _ = tokio::task::spawn_blocking(move || ui.flush()).await;
    state.voice.submap.force_reset().await;
    state.voice.ducker.force_restore().await;
}

async fn wait_for_shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}
