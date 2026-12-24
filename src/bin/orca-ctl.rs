#[path = "orca-ctl/live_checks.rs"]
mod live_checks;

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::str::FromStr;
use std::time::Duration;

use clap::{Parser, Subcommand, ValueEnum};

use orca::audio::{
    default_xdg_config_dir, detect_asahi_convolver, disable_pipewire_aec, enable_pipewire_aec,
    inspect_aec_readiness, parse_pactl_info, parse_pactl_short_sources, run_pactl_stdout,
    AecReadinessReport, ORCA_AEC_SOURCE_NODE, PIPEWIRE_AEC_SNIPPET,
};
use orca::brain::build_brain_for_runtime_mode;
use orca::config::{
    brain_model_display_label, build_brain_options_with_env, expand_tilde,
    find_unknown_config_keys, format_runtime_mode_label, is_cloud_live_configured,
    is_local_runtime_configured, load_config, load_config_read_only, validate_brain_model_id,
};
use orca::files::FileKind;
use orca::harness::resolve_allowed_harness_binaries;
use orca::harness::sandbox::{
    bwrap_supports_tmp_overlay, probe_bwrap_binary, probe_pasta_binary, resolve_bwrap_bin,
    resolve_pasta_bin, HarnessKind, SandboxConfig,
};
use orca::ipc::{
    DaemonStatus, DraftAction, IpcClient, IpcError, IpcRequest, IpcResponse, MAX_DRAFT_BYTES,
    MAX_DRAFT_LINES,
};
use orca::jobs::JobManager;
use orca::ledger::{validate_export_path, ExportDatasetOptions, ExportFormat, Ledger, MemoryItem};
use orca::memory::{format_timer_mmss, ActiveTimer, RoutineStore, VoiceRoutine};
use orca::metrics::{
    build_usage_report_with_privacy, format_usage_cli_table, sanitize_terminal_text,
    window_label_for_days, window_since_utc, UsagePricing,
};
use orca::types::{
    default_config_path, BrainProviderKind, BrowserBadgesAction, Config, GlowMode, JobDetail,
    JobEffort, JobMode, JobSummary, JobsConfig, LedgerStats, RuntimeMode, TurnRecord,
    UsageTimeframe, WakeAction,
};
use orca::ui_state::UiBrainOption;

#[derive(Debug, Parser)]
#[command(name = "orca-ctl", version, about = "Fast CLI controller for orcad")]
struct Cli {
    /// Path to config.toml (defaults to ~/.config/orca/config.toml)
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    /// Override Unix socket path (defaults to $XDG_RUNTIME_DIR/orca.sock)
    #[arg(long, global = true)]
    socket: Option<PathBuf>,

    /// Override SQLite ledger path (used for offline stats/tail/export fallback)
    #[arg(long, global = true)]
    ledger: Option<PathBuf>,

    /// Output raw JSON responses
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum DuplexArg {
    Status,
    On,
    Off,
    Toggle,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum WakeArg {
    On,
    Off,
    Toggle,
}

impl From<WakeArg> for WakeAction {
    fn from(v: WakeArg) -> Self {
        match v {
            WakeArg::On => WakeAction::On,
            WakeArg::Off => WakeAction::Off,
            WakeArg::Toggle => WakeAction::Toggle,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum JobModeArg {
    Plan,
    Execute,
}

impl From<JobModeArg> for JobMode {
    fn from(v: JobModeArg) -> Self {
        match v {
            JobModeArg::Plan => JobMode::Plan,
            JobModeArg::Execute => JobMode::Execute,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum JobEffortArg {
    Low,
    Medium,
    High,
}

impl From<JobEffortArg> for JobEffort {
    fn from(v: JobEffortArg) -> Self {
        match v {
            JobEffortArg::Low => JobEffort::Low,
            JobEffortArg::Medium => JobEffort::Medium,
            JobEffortArg::High => JobEffort::High,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ExportFormatArg {
    Training,
    Raw,
}

impl From<ExportFormatArg> for ExportFormat {
    fn from(v: ExportFormatArg) -> Self {
        match v {
            ExportFormatArg::Training => ExportFormat::Training,
            ExportFormatArg::Raw => ExportFormat::Raw,
        }
    }
}

#[derive(Debug, Subcommand)]
enum DraftCommand {
    /// Check the destination and remaining time without displaying any private text
    Status,
    /// Review a note from the last numbered file search on this device
    Select {
        #[arg(value_parser = clap::value_parser!(u8).range(1..=5))]
        item: u8,
        #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u8).range(1..=MAX_DRAFT_LINES as i64))]
        lines: u8,
    },
    /// Review the proposed excerpt and where it will be processed
    Preview,
    /// Allow the named model to draft from the reviewed excerpt once
    Approve { approval: String },
    /// Discard a pending source without processing its contents
    Dismiss { approval: String },
    /// Summarize recent activity for the unsent draft
    Receipt,
    /// Write an unsent update from notes on stdin using the active brain
    Create {
        #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u8).range(1..=MAX_DRAFT_LINES as i64))]
        lines: u8,
    },
    /// Edit using instructions on stdin. A cloud edit of manual text returns a review first.
    Revise {
        #[arg(long, value_parser = clap::value_parser!(u8).range(1..=MAX_DRAFT_LINES as i64))]
        lines: Option<u8>,
    },
    /// Store an exact manual edit from stdin locally
    Replace,
    /// Read the current unsent draft locally
    Show,
    /// Restore the previous unsent draft before the last AI edit locally
    Undo,
    /// Delete the current draft and cancel any pending edit locally
    Clear,
}

/// Keep private requests off the command line. Never process a partial request.
fn read_text() -> Result<String, String> {
    use std::io::{IsTerminal, Read};
    let stdin = std::io::stdin();
    if stdin.is_terminal() {
        eprintln!("Enter text and press Ctrl-D to finish.");
    }
    let mut raw = String::new();
    stdin
        .lock()
        .take(MAX_DRAFT_BYTES as u64 + 1)
        .read_to_string(&mut raw)
        .map_err(|_| "Expected UTF-8 text on stdin.")?;
    if raw.len() > MAX_DRAFT_BYTES {
        return Err(format!("Input exceeds {MAX_DRAFT_BYTES} bytes."));
    }
    Ok(raw)
}

fn memory_input(stdin: bool, content: &[String]) -> Result<Option<String>, ExitCode> {
    if stdin {
        read_text().map(Some).map_err(|message| {
            eprintln!("{message}");
            ExitCode::FAILURE
        })
    } else {
        Ok((!content.is_empty()).then(|| content.join(" ")))
    }
}

impl DraftCommand {
    fn request(&self) -> Result<DraftAction, String> {
        Ok(match self {
            Self::Select { item, lines } => DraftAction::Select {
                item: *item,
                lines: *lines,
            },
            Self::Status => DraftAction::Status,
            Self::Preview => DraftAction::Preview,
            Self::Approve { approval } => DraftAction::Approve {
                approval: approval.clone(),
            },
            Self::Dismiss { approval } => DraftAction::Dismiss {
                approval: approval.clone(),
            },
            Self::Receipt => DraftAction::Receipt,
            Self::Create { lines } => DraftAction::Create {
                source: read_text()?,
                lines: *lines,
            },
            Self::Revise { lines } => DraftAction::Revise {
                instruction: read_text()?,
                lines: *lines,
            },
            Self::Replace => DraftAction::Replace { text: read_text()? },
            Self::Show => DraftAction::Show,
            Self::Undo => DraftAction::Undo,
            Self::Clear => DraftAction::Clear,
        })
    }
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Start push-to-talk audio capture (immediately cancels active TTS)
    PttStart,
    /// Stop push-to-talk hold capture and transcribe/execute the utterance
    PttStop,
    /// Toggle listening on/off (starts listening with barge-in, or stops & sends)
    PttToggle,
    /// Control local "Hey Orca" trigger-word listener
    Wake {
        #[arg(value_enum)]
        action: WakeArg,
    },
    /// Control Full-Duplex Conversation Mode (`status`, `on`, `off`, `toggle`)
    Duplex {
        #[arg(value_enum)]
        action: DuplexArg,
    },
    /// Send a text utterance directly through the Orca pipeline
    Ask {
        /// Skip TTS spoken playback for this turn
        #[arg(long)]
        no_tts: bool,
        /// Read UTF-8 from stdin instead of putting private text in the process list
        #[arg(long, conflicts_with = "text")]
        stdin: bool,
        /// Utterance text
        #[arg(required_unless_present = "stdin", num_args = 1..)]
        text: Vec<String>,
    },
    /// View the latest Live result locally. It expires after two minutes.
    Result {
        /// Refuse to open or discard a replacement result
        #[arg(long)]
        if_revision: Option<String>,
        /// Discard without displaying the text
        #[arg(long)]
        discard: bool,
    },
    /// Manage an unsent draft in memory. Create, approve and revise use the active model.
    Draft {
        /// Reject the edit if another client has changed the revision (see --json draft show)
        #[arg(long, global = true)]
        if_revision: Option<String>,
        #[command(subcommand)]
        action: DraftCommand,
    },
    /// Immediately cancel active speech and in-flight turn (barge-in)
    Cancel,
    /// Start a new conversation topic (resets active discourse thread and history)
    #[command(visible_alias = "reset-thread")]
    NewTopic,
    /// Inspect the current Cloud conversation and its temporary post draft
    Thread,
    /// Play the current time locally, without a microphone, model call or follow-up
    TestVoice,
    /// Show live daemon status
    Status,
    /// Run read-only configuration and `~/.config/orca/env` diagnostics without printing secrets
    Doctor {
        /// Inspect the running desktop, voice devices and bridge instead of static configuration
        #[arg(long)]
        live: bool,
    },
    /// Print p50/p95 latencies, T0 hit rate, and token totals from ledger
    Stats,
    /// Show recent turns from the telemetry ledger
    Tail {
        #[arg(short = 'n', long, default_value_t = 10)]
        limit: usize,
    },
    /// Flag a turn as bad with a correction note for future fine-tuning
    MarkBad {
        /// Full turn UUID or unique prefix (>= 6 chars)
        id: String,
        /// Reason / correction note
        #[arg(required = true, num_args = 1..)]
        reason: Vec<String>,
    },
    /// Export the SQLite ledger to JSONL for eval & training (default: scrubbed schema_version: 1)
    #[command(visible_alias = "export-jsonl")]
    ExportDataset {
        /// Output JSONL file path
        #[arg(long, default_value = "training.jsonl")]
        out: PathBuf,
        /// Export format: 'training' (privacy-scrubbed schema_version: 1) or 'raw' (full TurnRecord)
        #[arg(long, value_enum, default_value_t = ExportFormatArg::Training)]
        format: ExportFormatArg,
        /// Only export turns from the last N days
        #[arg(long, value_name = "DAYS")]
        since_days: Option<u32>,
        /// Only export turns that have Decisions API teacher telemetry
        #[arg(long)]
        only_with_decisions: bool,
        /// Exclude turns with errors from the exported dataset
        #[arg(long)]
        exclude_errors: bool,
    },
    /// Remove turn history and settled jobs. Keep saved memories, active jobs and pending reviews.
    Purge {
        /// Delete eligible records older than this many days
        #[arg(
            long,
            value_name = "DAYS",
            conflicts_with = "all",
            required_unless_present = "all"
        )]
        older_than: Option<u32>,
        /// Delete all turns and settled job records
        #[arg(
            long,
            conflicts_with = "older_than",
            required_unless_present = "older_than"
        )]
        all: bool,
    },
    /// List or download optional local ONNX models (wake word, Kokoro/Piper TTS, semantic embeddings, local ASR)
    DownloadModels {
        /// Only print model URLs and destination paths without downloading
        #[arg(long)]
        list: bool,
        /// Check installed files offline. Explicit model flags also require those files to exist.
        #[arg(long, conflicts_with = "list")]
        verify: bool,
        /// Download wake-word models (Silero VAD + openWakeWord)
        #[arg(long)]
        wake: bool,
        /// Download Kokoro-82M TTS models
        #[arg(long)]
        kokoro: bool,
        /// Download Piper fallback TTS models
        #[arg(long)]
        piper: bool,
        /// Download optional local semantic embedding model (bge-small-en-v1.5 INT8 ONNX, ~33 MB, 0 MiB idle RAM)
        #[arg(long)]
        embed: bool,
        /// Download optional resident local ASR model (Moonshine Base INT8 ONNX, ~76 MB, 0 MiB idle RAM)
        #[arg(long)]
        asr: bool,
    },
    /// List active and recent background delegated jobs
    Jobs {
        #[arg(short = 'n', long, default_value_t = 20)]
        limit: usize,
    },
    /// Submit an async background job to an agency harness (default: agy --sandbox)
    JobRun {
        /// Execution mode ('plan' read-only or 'execute' sandboxed edits)
        #[arg(long, value_enum, default_value_t = JobModeArg::Plan)]
        mode: JobModeArg,
        /// Reasoning effort tier ('low', 'medium', or 'high')
        #[arg(long, value_enum, default_value_t = JobEffortArg::Medium)]
        effort: JobEffortArg,
        /// Working directory for the job
        #[arg(long)]
        workdir: Option<PathBuf>,
        /// Optional harness adapter override (default from config: "agy")
        #[arg(long)]
        harness: Option<String>,
        /// Task goal / prompt
        #[arg(required = true, num_args = 1..)]
        goal: Vec<String>,
    },
    /// Show detailed status, steps, summary, and full output for a job (defaults to latest)
    JobShow {
        /// Optional job ID or unique prefix
        job_id: Option<String>,
    },
    /// Cancel a running background job (defaults to sole active job)
    JobCancel {
        /// Optional job ID or unique prefix
        job_id: Option<String>,
    },
    /// Open a job's interactive harness session in a terminal (`agy --resume`)
    JobOpen {
        /// Optional job ID or unique prefix
        job_id: Option<String>,
    },
    /// Send a follow-up instruction to resume a completed/failed job conversation
    JobFollowup {
        /// Optional explicit job ID or prefix
        #[arg(long)]
        job_id: Option<String>,
        /// Optional leading job ID followed by the follow-up message
        #[arg(required = true, num_args = 1..)]
        args: Vec<String>,
    },
    /// Execute a single-use nonce-authenticated A2UI surface button action
    UiAction {
        /// A2UI surface identifier
        surface_id: String,
        /// Button action identifier declared on the surface
        action_id: String,
        /// Single-use 32-char lowercase hex cryptographic nonce
        nonce: String,
    },
    /// Refresh the review of an isolated checkout, preserving all files in place
    JobReview {
        /// Job ID or unique prefix
        job_id: String,
    },
    /// Apply isolated git worktree changes from a completed execute job
    JobApply {
        /// Optional job ID or unique prefix (required if multiple reviews are pending)
        job_id: Option<String>,
    },
    /// Discard isolated git worktree changes from a completed execute job
    JobDiscard {
        /// Optional job ID or unique prefix (required if multiple reviews are pending)
        job_id: Option<String>,
    },
    /// Surface a non-intrusive A2UI crash triage drawer card (never auto-runs paid jobs)
    NotifyCrash {
        /// Crashed process PID
        pid: u32,
        /// Process command name (comm)
        comm: String,
        /// Executable path
        exe: String,
        /// Signal name or number (e.g. SIGSEGV)
        signal: String,
    },
    /// Native browser control (`status`, `tabs`, `snapshot`, `run`, `badges`, `install-host`)
    Browser {
        #[command(subcommand)]
        command: BrowserCommand,
    },
    /// PipeWire audio, opt-in WebRTC AEC & Silero VAD tools (`aec-status`, `aec-enable`, `aec-disable`, `download-vad`)
    Audio {
        #[command(subcommand)]
        command: AudioCommand,
    },
    /// Show API usage, token counts, estimated cost, and local-reflex stats (`--days 1|7|30|all`, `--card`)
    Usage {
        /// Reporting window in days: `1` (today), `7`, `30`, or `all`
        #[arg(long, default_value = "1")]
        days: String,
        /// Publish a fresh interactive UsageMetrics A2UI card to the drawer & refresh usage_summary
        #[arg(long)]
        card: bool,
    },
    /// Manage private local personal memories (`list`, `add`, `forget`, `recall`, `graph`)
    Memory {
        #[command(subcommand)]
        command: MemoryCommand,
    },
    /// List or execute local voice routines from `~/.config/orca/routines.toml` (`list`, `run`)
    Routines {
        #[command(subcommand)]
        command: RoutinesCommand,
    },
    /// List or cancel active countdown timers (`list`, `cancel`)
    Timers {
        #[command(subcommand)]
        command: TimersCommand,
    },
    /// Search, open, preview, reindex, and inspect the local file index (`find`, `open`, `preview`, `reindex`, `stats`)
    Files {
        #[command(subcommand)]
        cmd: FilesCmd,
    },
    /// Inspect or live-switch the active LLM brain without restarting `orcad` (`status`, `list`, `set`)
    Brain {
        #[command(subcommand)]
        action: BrainAction,
    },
    /// Inspect or live-update the visual presence glow mode (`status`, `set`, `cycle`)
    Glow {
        #[command(subcommand)]
        action: GlowAction,
    },
    /// Inspect or live-switch the runtime execution mode (`status`, `set <local|hybrid|cloud>`, `cycle`)
    Mode {
        #[command(subcommand)]
        action: ModeAction,
    },
    /// Internal terminal session wrapper for interactive harness resume (`agy` / `claude` / `codex`)
    #[command(hide = true, name = "exec-session")]
    ExecSession {
        #[arg(long)]
        harness: String,
        #[arg(trailing_var_arg = true, allow_hyphen_values = true, required = true)]
        command: Vec<String>,
    },
}

#[derive(Debug, Subcommand)]
enum BrainAction {
    /// Show the active LLM brain provider, model, and readiness
    Status,
    /// List selectable brain presets and API key readiness
    List,
    /// Switch the active LLM brain live without restarting `orcad`
    Set {
        /// Provider (`gemini`, `anthropic`, `openai`, or `openai_compatible`)
        provider: String,
        /// Model identifier (e.g. `gemini-3.5-flash-lite`, `claude-haiku-5-5`, `gpt-6-luna`)
        model: String,
    },
}

#[derive(Debug, Subcommand)]
enum GlowAction {
    /// Show the active presence glow mode (`pill`, `edge`, or `off`)
    Status,
    /// Set the presence glow mode live (`pill`, `edge`, or `off`)
    Set {
        /// Glow mode (`pill`, `edge`, or `off`)
        mode: String,
    },
    /// Cycle presence glow mode (`pill -> edge -> off -> pill`)
    Cycle,
}

#[derive(Debug, Subcommand)]
enum ModeAction {
    /// Show the active runtime execution mode (`local`, `hybrid`, or `cloud`) and readiness
    Status,
    /// Switch the runtime execution mode live (`local`, `hybrid`, or `cloud`)
    Set {
        /// Runtime mode (`local`, `hybrid`, or `cloud`)
        mode: String,
    },
    /// Cycle runtime execution mode (`local -> hybrid -> cloud -> local`)
    Cycle,
}

#[derive(Debug, Subcommand)]
enum FilesCmd {
    /// Search indexed local documents, media, downloads, and folders
    Find {
        /// Search query (one or more words)
        #[arg(required = true, num_args = 1..)]
        query: Vec<String>,
        /// Optional artifact kind filter (`document`, `video`, `audio`, `image`, `archive`, `folder`)
        #[arg(long)]
        kind: Option<String>,
        /// Optional folder filter (e.g. `Documents`, `Downloads`, `Work`)
        #[arg(long)]
        folder: Option<String>,
        /// Also search extracted PDF/text document content
        #[arg(long)]
        content: bool,
        /// Maximum number of ranked results to return
        #[arg(long)]
        limit: Option<usize>,
        /// Publish an interactive FileResults A2UI GlanceCard & Drawer card
        #[arg(long)]
        card: bool,
    },
    /// Safely open a local file natively (or reveal its parent folder with `--reveal`)
    Open {
        /// File or folder path
        path: String,
        /// Reveal parent folder in the file manager instead of opening
        #[arg(long)]
        reveal: bool,
    },
    /// Show a bounded read-only inline text preview for an allowlisted local text file
    Preview {
        /// Allowlisted local text file path
        path: String,
        /// Publish a FilePreview A2UI GlanceCard & Drawer card
        #[arg(long)]
        card: bool,
    },
    /// Trigger a full incremental rescan of configured file index roots
    Reindex,
    /// Show local file index counts, watched directory totals, and database size
    Stats {
        /// Publish a FileIndexStatus A2UI card to the Drawer & Glance
        #[arg(long)]
        card: bool,
    },
}

#[derive(Debug, Subcommand)]
enum MemoryCommand {
    /// List or search saved personal memories
    List {
        /// Optional substring search query
        #[arg(long)]
        query: Option<String>,
        /// Maximum memories to return
        #[arg(short = 'n', long, default_value_t = 50)]
        limit: usize,
    },
    /// Find up to 20 possible matches in saved facts. Read a private query from stdin.
    Search,
    /// Add or update a private personal memory
    Add {
        /// Category tag (e.g. 'preference', 'work', 'project', 'general')
        #[arg(long, default_value = "general")]
        category: String,
        /// Pin this memory near the top of personal context
        #[arg(long)]
        pin: bool,
        /// Read the fact from standard input to keep it off the process list
        #[arg(long, conflicts_with = "content")]
        stdin: bool,
        /// Memory content text
        #[arg(required_unless_present = "stdin", num_args = 1..)]
        content: Vec<String>,
    },
    /// Review one fact and the provider for a one-time question. Sends nothing.
    Review {
        /// Full ID or unique prefix of at least 8 characters
        id: String,
        /// Require the version shown in a previous list
        #[arg(long)]
        if_updated: Option<String>,
    },
    /// Send ONLY the reviewed fact and a question read from standard input
    Ask {
        /// Single-use approval from memory review
        approval: String,
    },
    /// Revoke an unspent one-time approval
    Dismiss { approval: String },
    /// Correct a saved fact by ID, or change whether it is pinned
    Edit {
        /// Full ID or unique prefix of at least 8 characters
        id: String,
        /// Read replacement text privately from standard input
        #[arg(long, conflicts_with = "content")]
        stdin: bool,
        /// Keep this fact in context for eligible local answers
        #[arg(long, conflicts_with = "unpin")]
        pin: bool,
        /// Remove this fact from pinned context
        #[arg(long)]
        unpin: bool,
        /// Refuse if updated_ts_utc has changed since review
        #[arg(long)]
        if_updated: Option<String>,
        /// Replacement text, omitted for pin changes
        #[arg(num_args = 1.., required_unless_present_any = ["pin","unpin","stdin"])]
        content: Vec<String>,
    },
    /// Forget and delete a saved memory by ID prefix or substring query
    Forget {
        /// Only delete the displayed version by ID, with no text matching
        #[arg(long)]
        if_updated: Option<String>,
        #[arg(required = true, num_args = 1..)]
        id_or_query: Vec<String>,
    },
    /// Run hybrid recall across saved personal memories, past turns, and the OS entity graph
    Recall {
        /// Skip episodic past-turn search (only search saved memories and OS graph)
        #[arg(long)]
        no_turns: bool,
        /// Maximum results per category to return
        #[arg(short = 'n', long)]
        limit: Option<usize>,
        /// Search query (one or more words)
        #[arg(required = true, num_args = 1..)]
        query: Vec<String>,
    },
    /// Query the deterministic local OS entity graph
    Graph {
        /// Optional search query across subjects, relations, and objects
        #[arg(long)]
        query: Option<String>,
        /// Maximum active graph facts to return
        #[arg(short = 'n', long)]
        limit: Option<usize>,
    },
}

#[derive(Debug, Subcommand)]
enum RoutinesCommand {
    /// List validated routines loaded from `~/.config/orca/routines.toml`
    List,
    /// Run a named voice routine locally at $0
    Run {
        #[arg(required = true, num_args = 1..)]
        name: Vec<String>,
    },
}

#[derive(Debug, Subcommand)]
enum TimersCommand {
    /// List active countdown timers
    List,
    /// Cancel a timer by label/ID, `'all'`, or omit to cancel the soonest timer
    Cancel { target: Vec<String> },
}

#[derive(Debug, Subcommand)]
enum AudioCommand {
    /// Inspect PipeWire WebRTC acoustic echo cancellation & wake-word readiness (100% read-only)
    AecStatus {
        /// Print the opt-in non-destructive PipeWire SPA config snippet (`60-orca-aec.conf`) to stdout
        #[arg(long)]
        print_config: bool,
    },
    /// Opt-in install PipeWire WebRTC AEC (`60-orca-aec.conf` + `[audio].capture_target`), restart PipeWire & verify
    AecEnable,
    /// Roll back PipeWire WebRTC AEC (`60-orca-aec.conf` + `[audio].capture_target`) & restart PipeWire
    AecDisable,
    /// Download and verify Silero VAD (`silero_vad.onnx`, `0600`) into `~/.local/share/orca/models/`
    DownloadVad,
}

#[derive(Debug, Subcommand)]
enum BrowserCommand {
    /// Show live browser bridge connection status and extension capabilities
    Status,
    /// List open tabs in the connected browser
    Tabs,
    /// Capture a sanitized interactive DOM snapshot of the active tab
    Snapshot,
    /// Run an autonomous `jev-ultrafast` browser goal in the active tab
    Run {
        #[arg(required = true, num_args = 1..)]
        goal: Vec<String>,
    },
    /// Control numbered voice badges (`show`, `hide`, `click <n>`)
    Badges {
        #[command(subcommand)]
        action: BrowserBadgesCommand,
    },
    /// Install `com.orca.browser_bridge.json` Native Messaging Host manifests for Brave & Chromium
    InstallHost {
        /// Path to `orca-browser-host` binary (defaults to `~/.local/bin/orca-browser-host`)
        #[arg(long)]
        host_bin: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
enum BrowserBadgesCommand {
    /// Show numbered badges on visible interactive elements
    Show,
    /// Hide numbered badges
    Hide,
    /// Click numbered badge N (1..=200; high-risk targets gate behind ApprovalOverlay)
    Click { num: u32 },
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> ExitCode {
    let cli = Cli::parse();

    // 100% client-side, strictly read-only audio/AEC readiness check:
    // never connects to `orcad`, never creates `~/.config/orca`, and never modifies PipeWire.
    if let Command::Audio {
        command: AudioCommand::AecStatus { print_config },
    } = &cli.command
    {
        let cfg = match cli.config.as_deref() {
            Some(path) => match load_config_read_only(Some(path)) {
                Ok(c) => c,
                Err(err) => {
                    eprintln!("error: {err}");
                    return ExitCode::FAILURE;
                }
            },
            None => Config::load_or_default(),
        };
        return handle_audio_aec_status(&cfg, *print_config, cli.json);
    }

    // 100% client-side, strictly read-only configuration & `~/.config/orca/env` diagnostics:
    // never connects to `orcad`, never creates `~/.config/orca`, and never prints secret values.
    if let Command::Doctor { live } = &cli.command {
        if *live {
            return live_checks::run(&cli).await;
        }
        return handle_doctor(cli.config.as_deref(), cli.json);
    }

    // Internal interactive terminal wrapper launched via `uwsm-app -t service -- xdg-terminal-exec`:
    // runs the validated harness binary with scrubbed env, strictly in-memory opted-in key loading
    // from `~/.config/orca/env` when unset, and pauses on non-zero exit so errors remain readable.
    if let Command::ExecSession { harness, command } = &cli.command {
        return run_exec_session(harness, command, cli.config.as_deref());
    }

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
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(sock) = cli.socket {
        cfg.ipc.socket_path = expand_tilde(&sock);
    }
    if let Some(db) = cli.ledger {
        cfg.ledger.db_path = expand_tilde(&db);
    }

    if let Command::DownloadModels {
        list,
        verify,
        wake,
        kokoro,
        piper,
        embed,
        asr,
    } = &cli.command
    {
        return handle_download_models(
            &cfg,
            DownloadModelsOpts {
                list_only: *list,
                verify: *verify,
                json: cli.json,
                wake: *wake,
                kokoro: *kokoro,
                piper: *piper,
                embed: *embed,
                asr: *asr,
            },
        )
        .await;
    }

    if let Command::Audio { command } = &cli.command {
        return match command {
            AudioCommand::AecStatus { .. } => unreachable!("handled read-only above"),
            AudioCommand::AecEnable => handle_audio_aec_enable(&active_config_path, cli.json).await,
            AudioCommand::AecDisable => {
                handle_audio_aec_disable(&active_config_path, cli.json).await
            }
            AudioCommand::DownloadVad => handle_audio_download_vad(&cfg, cli.json).await,
        };
    }

    if let Command::Browser {
        command: BrowserCommand::InstallHost { host_bin },
    } = &cli.command
    {
        let target_bin = host_bin
            .clone()
            .unwrap_or_else(|| PathBuf::from("~/.local/bin/orca-browser-host"));
        return match orca::browser::install_native_host(&target_bin) {
            Ok(report) => {
                if cli.json {
                    match serde_json::to_string_pretty(&report) {
                        Ok(s) => println!("{s}"),
                        Err(err) => {
                            eprintln!("error: failed to format JSON: {err}");
                            return ExitCode::FAILURE;
                        }
                    }
                } else {
                    println!(
                        "Installed Native Messaging Host ({})",
                        orca::browser::NATIVE_HOST_NAME
                    );
                    println!("  host binary:  {}", report.host_binary.display());
                    println!("  extension id: {}", report.extension_id);
                    for p in &report.manifest_paths {
                        println!("  manifest:     {}", p.display());
                    }
                    println!("\n{}", report.instructions);
                }
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("error: failed to install native messaging host: {err}");
                ExitCode::FAILURE
            }
        };
    }

    if matches!(
        &cli.command,
        Command::Glow {
            action: GlowAction::Cycle
        }
    ) {
        return handle_glow_cycle(&cfg.ipc.socket_path, cli.json).await;
    }

    if matches!(
        &cli.command,
        Command::Mode {
            action: ModeAction::Cycle
        }
    ) {
        return handle_mode_cycle(&cfg.ipc.socket_path, cli.json).await;
    }

    let (req, timeout) = match &cli.command {
        Command::PttStart => (IpcRequest::PttStart, Duration::from_secs(3)),
        Command::PttStop => (IpcRequest::PttStop, Duration::from_secs(60)),
        Command::PttToggle => (IpcRequest::PttToggle, Duration::from_secs(60)),
        Command::Wake { action } => (
            IpcRequest::Wake {
                action: (*action).into(),
            },
            Duration::from_secs(3),
        ),
        Command::Duplex { action } => match action {
            DuplexArg::Status => (IpcRequest::DuplexStatus, Duration::from_secs(3)),
            DuplexArg::On => (
                IpcRequest::SetConversationMode {
                    enabled: Some(true),
                },
                Duration::from_secs(3),
            ),
            DuplexArg::Off => (
                IpcRequest::SetConversationMode {
                    enabled: Some(false),
                },
                Duration::from_secs(3),
            ),
            DuplexArg::Toggle => (
                IpcRequest::SetConversationMode { enabled: None },
                Duration::from_secs(3),
            ),
        },
        Command::Result {
            if_revision,
            discard,
        } => (
            IpcRequest::Result {
                if_revision: if_revision.clone(),
                discard: *discard,
            },
            Duration::from_secs(5),
        ),
        Command::Draft {
            action,
            if_revision,
        } => {
            let request = match action.request() {
                Ok(request) => request,
                Err(err) => {
                    eprintln!("error: {err}");
                    return ExitCode::FAILURE;
                }
            };
            (
                IpcRequest::Draft {
                    request,
                    if_revision: if_revision.clone(),
                },
                Duration::from_secs(40),
            )
        }
        Command::Ask {
            no_tts,
            text,
            stdin,
        } => (
            IpcRequest::Ask {
                text: if *stdin {
                    match read_text() {
                        Ok(text) => text,
                        Err(err) => {
                            eprintln!("{err}");
                            return ExitCode::FAILURE;
                        }
                    }
                } else {
                    text.join(" ")
                },
                speak: !*no_tts,
            },
            Duration::from_secs(60),
        ),
        Command::Cancel => (IpcRequest::Cancel, Duration::from_secs(2)),
        Command::TestVoice => (IpcRequest::TestVoice, Duration::from_secs(15)),
        Command::Thread => (IpcRequest::Thread, Duration::from_secs(2)),
        Command::NewTopic => (IpcRequest::ResetThread, Duration::from_secs(2)),
        Command::Status => (IpcRequest::Status, Duration::from_secs(2)),
        Command::Stats => (IpcRequest::Stats, Duration::from_secs(5)),
        Command::Tail { limit } => (IpcRequest::Tail { limit: *limit }, Duration::from_secs(5)),
        Command::MarkBad { id, reason } => (
            IpcRequest::MarkBad {
                id: id.clone(),
                reason: reason.join(" "),
            },
            Duration::from_secs(5),
        ),
        Command::ExportDataset {
            out,
            format,
            since_days,
            only_with_decisions,
            exclude_errors,
        } => {
            let out_path = match resolve_cli_export_path(out) {
                Ok(p) => p,
                Err(err) => {
                    eprintln!("error: {err}");
                    return ExitCode::FAILURE;
                }
            };
            (
                IpcRequest::ExportDataset {
                    out_path,
                    format: (*format).into(),
                    since_days: *since_days,
                    only_with_decisions: *only_with_decisions,
                    exclude_errors: *exclude_errors,
                },
                Duration::from_secs(15),
            )
        }
        Command::Purge { older_than, all } => (
            IpcRequest::Purge {
                older_than_days: if *all { None } else { *older_than },
            },
            Duration::from_secs(10),
        ),
        Command::Jobs { limit } => (
            IpcRequest::JobList {
                limit: (*limit).max(1),
            },
            Duration::from_secs(5),
        ),
        Command::JobRun {
            mode,
            effort,
            workdir,
            harness,
            goal,
        } => (
            IpcRequest::JobRun {
                goal: goal.join(" "),
                workdir: workdir.as_deref().map(expand_tilde),
                mode: (*mode).into(),
                effort: (*effort).into(),
                harness: harness.clone(),
            },
            Duration::from_secs(10),
        ),
        Command::JobShow { job_id } => (
            IpcRequest::JobShow {
                job_id: job_id.clone(),
            },
            Duration::from_secs(5),
        ),
        Command::JobCancel { job_id } => (
            IpcRequest::JobCancel {
                job_id: job_id.clone(),
            },
            Duration::from_secs(10),
        ),
        Command::JobOpen { job_id } => (
            IpcRequest::JobOpen {
                job_id: job_id.clone(),
            },
            Duration::from_secs(10),
        ),
        Command::JobFollowup { job_id, args } => {
            let (resolved_id, message) = parse_followup_args(job_id.as_deref(), args);
            (
                IpcRequest::JobFollowup {
                    job_id: resolved_id,
                    message,
                },
                Duration::from_secs(10),
            )
        }
        Command::UiAction {
            surface_id,
            action_id,
            nonce,
        } => (
            IpcRequest::UiAction {
                surface_id: surface_id.clone(),
                action_id: action_id.clone(),
                nonce: nonce.clone(),
            },
            Duration::from_secs(15),
        ),
        Command::JobReview { job_id } => (
            IpcRequest::JobReview {
                job_id: job_id.clone(),
            },
            Duration::from_secs(60),
        ),
        Command::JobApply { job_id } => (
            IpcRequest::JobApply {
                job_id: job_id.clone(),
            },
            Duration::from_secs(15),
        ),
        Command::JobDiscard { job_id } => (
            IpcRequest::JobDiscard {
                job_id: job_id.clone(),
            },
            Duration::from_secs(15),
        ),
        Command::NotifyCrash {
            pid,
            comm,
            exe,
            signal,
        } => (
            IpcRequest::NotifyCrash {
                pid: *pid,
                comm: comm.clone(),
                exe: exe.clone(),
                signal: signal.clone(),
            },
            Duration::from_secs(8),
        ),
        Command::Browser { command } => match command {
            BrowserCommand::Status => (IpcRequest::BrowserStatus, Duration::from_secs(3)),
            BrowserCommand::Tabs => (IpcRequest::BrowserTabs, Duration::from_secs(15)),
            BrowserCommand::Snapshot => (IpcRequest::BrowserSnapshot, Duration::from_secs(15)),
            BrowserCommand::Run { goal } => (
                IpcRequest::BrowserRun {
                    goal: goal.join(" "),
                },
                Duration::from_secs(180),
            ),
            BrowserCommand::Badges { action } => match action {
                BrowserBadgesCommand::Show => (
                    IpcRequest::BrowserBadges {
                        action: BrowserBadgesAction::Show,
                        num: None,
                    },
                    Duration::from_secs(15),
                ),
                BrowserBadgesCommand::Hide => (
                    IpcRequest::BrowserBadges {
                        action: BrowserBadgesAction::Hide,
                        num: None,
                    },
                    Duration::from_secs(15),
                ),
                BrowserBadgesCommand::Click { num } => (
                    IpcRequest::BrowserBadges {
                        action: BrowserBadgesAction::Click,
                        num: Some(*num),
                    },
                    Duration::from_secs(120),
                ),
            },
            BrowserCommand::InstallHost { .. } => unreachable!("handled above"),
        },
        Command::Usage { days, card } => {
            let window_days = match parse_usage_days_arg(days) {
                Ok(w) => w,
                Err(err) => {
                    eprintln!("error: {err}");
                    return ExitCode::FAILURE;
                }
            };
            (
                IpcRequest::Usage {
                    window_days,
                    timeframe: UsageTimeframe::from_window_days(window_days),
                    publish_card: *card,
                },
                Duration::from_secs(8),
            )
        }
        Command::Memory { command } => match command {
            MemoryCommand::Review { id, if_updated } => (
                IpcRequest::MemoryReview {
                    id: id.clone(),
                    if_updated: if_updated.clone(),
                },
                Duration::from_secs(5),
            ),
            MemoryCommand::Search => {
                let query = match read_text() {
                    Ok(text) => text.trim().to_owned(),
                    Err(message) => {
                        eprintln!("{message}");
                        return ExitCode::FAILURE;
                    }
                };
                if !orca::ledger::valid_memory_search(&query) {
                    eprintln!("Enter a search of 1 to 400 characters on one line.");
                    return ExitCode::FAILURE;
                }
                (IpcRequest::MemorySearch { query }, Duration::from_secs(8))
            }
            MemoryCommand::Ask { approval } => {
                let question = match read_text() {
                    Ok(text) => text,
                    Err(message) => {
                        eprintln!("{message}");
                        return ExitCode::FAILURE;
                    }
                };
                (
                    IpcRequest::MemoryAsk {
                        approval: approval.clone(),
                        question,
                    },
                    Duration::from_secs(40),
                )
            }
            MemoryCommand::Dismiss { approval } => (
                IpcRequest::MemoryDismiss {
                    approval: approval.clone(),
                },
                Duration::from_secs(5),
            ),
            MemoryCommand::List { query, limit } => (
                IpcRequest::MemoryList {
                    query: query.clone(),
                    limit: (*limit).max(1),
                },
                Duration::from_secs(5),
            ),
            MemoryCommand::Add {
                category,
                pin,
                stdin,
                content,
            } => {
                let content = match memory_input(*stdin, content) {
                    Ok(Some(text)) => text,
                    Ok(None) => return ExitCode::FAILURE,
                    Err(code) => return code,
                };
                (
                    IpcRequest::MemoryAdd {
                        content,
                        category: Some(category.clone()),
                        pinned: *pin,
                    },
                    Duration::from_secs(5),
                )
            }
            MemoryCommand::Edit {
                id,
                stdin,
                content,
                pin,
                unpin,
                if_updated,
            } => {
                let content = match memory_input(*stdin, content) {
                    Ok(text) => text,
                    Err(code) => return code,
                };
                (
                    IpcRequest::MemoryEdit {
                        id: id.clone(),
                        content,
                        pinned: (*pin || *unpin).then_some(*pin),
                        if_updated: if_updated.clone(),
                    },
                    Duration::from_secs(5),
                )
            }
            MemoryCommand::Forget {
                id_or_query,
                if_updated,
            } => (
                if let Some(version) = if_updated {
                    IpcRequest::MemoryDelete {
                        id: id_or_query.join(" "),
                        if_updated: version.clone(),
                    }
                } else {
                    IpcRequest::MemoryForget {
                        id_or_query: id_or_query.join(" "),
                    }
                },
                Duration::from_secs(5),
            ),
            MemoryCommand::Recall {
                no_turns,
                limit,
                query,
            } => (
                IpcRequest::MemoryRecall {
                    query: query.join(" "),
                    include_turns: !*no_turns,
                    limit: *limit,
                },
                Duration::from_secs(5),
            ),
            MemoryCommand::Graph { query, limit } => (
                IpcRequest::MemoryGraph {
                    query: query.clone(),
                    limit: *limit,
                },
                Duration::from_secs(5),
            ),
        },
        Command::Routines { command } => match command {
            RoutinesCommand::List => (IpcRequest::RoutineList, Duration::from_secs(5)),
            RoutinesCommand::Run { name } => (
                IpcRequest::RoutineRun {
                    name: name.join(" "),
                },
                Duration::from_secs(30),
            ),
        },
        Command::Timers { command } => match command {
            TimersCommand::List => (IpcRequest::TimerList, Duration::from_secs(5)),
            TimersCommand::Cancel { target } => {
                let joined = target.join(" ");
                let trimmed = joined.trim();
                (
                    IpcRequest::TimerCancel {
                        target: if trimmed.is_empty() {
                            None
                        } else {
                            Some(trimmed.to_string())
                        },
                    },
                    Duration::from_secs(5),
                )
            }
        },
        Command::Files { cmd } => match cmd {
            FilesCmd::Find {
                query,
                kind,
                folder,
                content,
                limit,
                card,
            } => {
                let parsed_kind = match kind.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    Some(k) => match FileKind::parse_str(k) {
                        Some(parsed) => Some(parsed),
                        None => {
                            eprintln!(
                                "error: Invalid file kind '{k}': expected document, video, audio, image, archive, or folder."
                            );
                            return ExitCode::FAILURE;
                        }
                    },
                    None => None,
                };
                (
                    IpcRequest::FilesFind {
                        query: query.join(" "),
                        kind: parsed_kind,
                        folder: folder.clone(),
                        search_content: *content,
                        limit: *limit,
                        card: *card,
                    },
                    Duration::from_secs(15),
                )
            }
            FilesCmd::Open { path, reveal } => (
                IpcRequest::FilesOpen {
                    path: resolve_cli_file_path(path),
                    reveal: *reveal,
                },
                Duration::from_secs(10),
            ),
            FilesCmd::Preview { path, card } => (
                IpcRequest::FilesPreview {
                    path: resolve_cli_file_path(path),
                    card: *card,
                },
                Duration::from_secs(10),
            ),
            FilesCmd::Reindex => (IpcRequest::FilesReindex, Duration::from_secs(120)),
            FilesCmd::Stats { card } => (
                IpcRequest::FilesStats { card: *card },
                Duration::from_secs(10),
            ),
        },
        Command::Brain { action } => match action {
            BrainAction::Status | BrainAction::List => {
                (IpcRequest::BrainStatus, Duration::from_secs(5))
            }
            BrainAction::Set { provider, model } => {
                let kind = match BrainProviderKind::from_str(provider) {
                    Ok(k) => k,
                    Err(err) => {
                        eprintln!("error: {err}");
                        return ExitCode::FAILURE;
                    }
                };
                let clean_model = match validate_brain_model_id(model) {
                    Ok(m) => m,
                    Err(err) => {
                        eprintln!("error: {err}");
                        return ExitCode::FAILURE;
                    }
                };
                (
                    IpcRequest::SetBrain {
                        provider: kind,
                        model: clean_model,
                    },
                    Duration::from_secs(5),
                )
            }
        },
        Command::Glow { action } => match action {
            GlowAction::Status => (IpcRequest::GlowStatus, Duration::from_secs(3)),
            GlowAction::Set { mode } => {
                let parsed = match GlowMode::from_str(mode) {
                    Ok(m) => m,
                    Err(err) => {
                        eprintln!("error: {err}");
                        return ExitCode::FAILURE;
                    }
                };
                (
                    IpcRequest::SetGlowMode { mode: parsed },
                    Duration::from_secs(5),
                )
            }
            GlowAction::Cycle => unreachable!("handled above"),
        },
        Command::Mode { action } => match action {
            ModeAction::Status => (IpcRequest::ModeStatus, Duration::from_secs(3)),
            ModeAction::Set { mode } => {
                let parsed = match RuntimeMode::from_str(mode) {
                    Ok(m) => m,
                    Err(err) => {
                        eprintln!("error: {err}");
                        return ExitCode::FAILURE;
                    }
                };
                (IpcRequest::SetMode { mode: parsed }, Duration::from_secs(5))
            }
            ModeAction::Cycle => unreachable!("handled above"),
        },
        Command::DownloadModels { .. }
        | Command::Audio { .. }
        | Command::Doctor { .. }
        | Command::ExecSession { .. } => {
            unreachable!("handled above")
        }
    };

    let client = IpcClient::new(&cfg.ipc.socket_path);
    let resp = match client.send_with_timeout(&req, timeout).await {
        Ok(r) => r,
        Err(ipc_err) => {
            // Only fall back to offline SQLite reads when orcad is genuinely unreachable
            // (socket missing / connection refused), NEVER on transient IPC timeouts!
            if matches!(ipc_err, IpcError::Connect { .. }) {
                match offline_ledger_fallback_with_privacy(
                    &cfg.ledger.db_path,
                    &active_config_path,
                    &cfg.jobs,
                    &cfg.usage,
                    cfg.ledger.privacy_mode,
                    &req,
                ) {
                    Some(Ok(r)) => r,
                    Some(Err(err)) => {
                        eprintln!(
                            "error: orcad unreachable ({ipc_err}); offline ledger failed: {err}"
                        );
                        return ExitCode::FAILURE;
                    }
                    None => {
                        eprintln!("error: {ipc_err}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                eprintln!("error: {ipc_err}");
                return ExitCode::FAILURE;
            }
        }
    };

    if cli.json {
        match serde_json::to_string_pretty(&resp) {
            Ok(s) => println!("{s}"),
            Err(err) => {
                eprintln!("error: failed to format JSON: {err}");
                return ExitCode::FAILURE;
            }
        }
        return match resp {
            IpcResponse::Error { .. } => ExitCode::FAILURE,
            IpcResponse::Turn(ref turn) => turn_exit_code(turn),
            _ => ExitCode::SUCCESS,
        };
    }

    match resp {
        IpcResponse::LocalResult { label, text, .. } => {
            println!(
                "{} · Untrusted text, for review only",
                sanitize_terminal_text(&label)
            );
            for line in text.lines() {
                println!("  │ {}", sanitize_terminal_text(line));
            }
            ExitCode::SUCCESS
        }
        IpcResponse::DraftStatus {
            provider,
            model,
            local,
            configured,
            draft_ms,
            undo_ms,
            review_ms,
            ..
        } => {
            let location = if local { "local" } else { "cloud" };
            let ready = if configured {
                "configured"
            } else {
                "setup needed"
            };
            println!(
                "{provider} / {} • {location} • {ready}",
                sanitize_terminal_text(&model)
            );
            if draft_ms > 0 {
                println!("Unsent draft • {}s left", draft_ms.div_ceil(1000));
            }
            if undo_ms > 0 {
                println!("Undo AI edit • {}s left", undo_ms.div_ceil(1000));
            }
            if review_ms > 0 {
                println!(
                    "Draft request awaiting review • {}s left",
                    review_ms.div_ceil(1000)
                );
            }
            if draft_ms == 0 && review_ms == 0 {
                println!("No active draft or review.");
            }
            ExitCode::SUCCESS
        }
        IpcResponse::DraftPreview {
            origin,
            approval,
            item,
            path,
            edit_instruction,
            excerpt,
            truncated,
            provider,
            model,
            local,
            lines,
            remaining_ms,
            ..
        } => {
            if let Some(origin) = origin {
                println!("Destination • {}", sanitize_terminal_text(&origin));
            }
            // Quote untrusted content, preserving line boundaries without
            // letting a file masquerade as an instruction from this client.
            if let (Some(item), Some(path)) = (item, path) {
                println!("Result {item} • {}", sanitize_terminal_text(&path));
            } else if let Some(instruction) = edit_instruction {
                println!("Requested edit");
                for line in instruction.lines() {
                    println!("│ {line}");
                }
                println!("Current draft");
            }
            for line in excerpt.split('\n') {
                println!("│ {line}");
            }
            if truncated {
                println!("Only the excerpt above will be used.");
            }
            let location = if local {
                "on this device"
            } else {
                "in the cloud"
            };
            println!(
                "Draft {lines} line(s) with {provider} / {} {location}.",
                sanitize_terminal_text(&model)
            );
            println!("Approval expires in {}s.", remaining_ms.div_ceil(1000));
            println!("  orca-ctl draft approve {approval}");
            println!("  orca-ctl draft dismiss {approval}");
            ExitCode::SUCCESS
        }
        IpcResponse::Draft { text, .. } => {
            if let Some(text) = text {
                println!("{text}");
            } else {
                eprintln!("No active draft.");
            }
            ExitCode::SUCCESS
        }
        IpcResponse::Ok { message } => {
            println!("{message}");
            ExitCode::SUCCESS
        }
        IpcResponse::Error { message } => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
        IpcResponse::Thread {
            turns,
            remaining_ms,
            post_draft,
        } => {
            if remaining_ms == 0 {
                println!("No temporary Cloud conversation.");
            } else {
                println!(
                    "{} remembered requests · {}s remaining",
                    turns,
                    remaining_ms.div_ceil(1000)
                );
                if let Some(text) = post_draft {
                    println!("X draft\n{text}");
                }
            }
            ExitCode::SUCCESS
        }
        IpcResponse::Status(status) => {
            print_status(&status);
            ExitCode::SUCCESS
        }
        IpcResponse::Turn(turn) => {
            print_turn(&turn);
            turn_exit_code(&turn)
        }
        IpcResponse::Stats(stats) => {
            print_stats(&stats);
            ExitCode::SUCCESS
        }
        IpcResponse::Tail { turns } => {
            print_tail(&turns);
            ExitCode::SUCCESS
        }
        IpcResponse::Exported {
            path,
            count,
            rows_skipped,
            redactions_applied,
            format,
        } => {
            println!(
                "Exported {count} turns ({format}) to {} (skipped={rows_skipped}, redactions={redactions_applied})",
                path.display()
            );
            ExitCode::SUCCESS
        }
        IpcResponse::Purged {
            deleted,
            deleted_jobs,
        } => {
            let noun = if deleted == 1 { "turn" } else { "turns" };
            if deleted_jobs > 0 {
                let job_noun = if deleted_jobs == 1 { "job" } else { "jobs" };
                println!("Purged {deleted} {noun} and {deleted_jobs} {job_noun} from the ledger.");
            } else {
                println!("Purged {deleted} {noun} from the ledger.");
            }
            println!("Saved memories, active jobs and pending reviews are kept.");
            ExitCode::SUCCESS
        }
        IpcResponse::Jobs { active, recent } => {
            print_jobs(&active, &recent);
            ExitCode::SUCCESS
        }
        IpcResponse::JobSubmitted(job) => {
            print_job_submitted(&job);
            ExitCode::SUCCESS
        }
        IpcResponse::JobDetail(detail) => {
            print_job_detail(&detail);
            ExitCode::SUCCESS
        }
        IpcResponse::BrowserStatus {
            enabled,
            connected,
            socket_path,
            extension_id,
            extension_version,
            browser_user_agent,
            capabilities,
            cached_badges_count,
        } => {
            println!(
                "browser: enabled={enabled} connected={connected} socket={}",
                sanitize_terminal_text(&socket_path)
            );
            if let Some(ext_id) = extension_id {
                println!(
                    "  extension: {} v{}",
                    sanitize_terminal_text(&ext_id),
                    sanitize_terminal_text(extension_version.as_deref().unwrap_or("?"))
                );
            }
            if let Some(ua) = browser_user_agent.filter(|s| !s.is_empty()) {
                println!("  browser_ua: {}", sanitize_terminal_text(&ua));
            }
            if !capabilities.is_empty() {
                let clean_caps: Vec<String> = capabilities
                    .iter()
                    .map(|c| sanitize_terminal_text(c))
                    .collect();
                println!("  capabilities: {}", clean_caps.join(", "));
            }
            println!("  cached_badges: {cached_badges_count}");
            ExitCode::SUCCESS
        }
        IpcResponse::BrowserTabs { tabs } => {
            if tabs.is_empty() {
                println!("(no browser tabs)");
            } else {
                for tab in tabs {
                    let id = tab["tab_id"].as_i64().unwrap_or(0);
                    let active = if tab["active"].as_bool().unwrap_or(false) {
                        "*"
                    } else {
                        " "
                    };
                    let title = sanitize_terminal_text(tab["title"].as_str().unwrap_or(""));
                    let url = sanitize_terminal_text(tab["url"].as_str().unwrap_or(""));
                    println!("{active} [{id}] {title} — {url}");
                }
            }
            ExitCode::SUCCESS
        }
        IpcResponse::BrowserSnapshot { snapshot } => {
            let title = sanitize_terminal_text(snapshot["title"].as_str().unwrap_or(""));
            let url = sanitize_terminal_text(snapshot["url"].as_str().unwrap_or(""));
            let epoch = snapshot["snapshot_epoch"].as_u64().unwrap_or(0);
            let actions = snapshot["actions"].as_array().map(Vec::len).unwrap_or(0);
            let text_len = snapshot["text"].as_str().map(str::len).unwrap_or(0);
            println!("Snapshot (epoch {epoch}): {title}");
            println!("  url: {url}");
            println!("  interactive actions: {actions}  visible text: {text_len} bytes");
            if let Some(arr) = snapshot["actions"].as_array() {
                for act in arr.iter().take(25) {
                    let id = sanitize_terminal_text(act["id"].as_str().unwrap_or("?"));
                    let kind = sanitize_terminal_text(act["kind"].as_str().unwrap_or("?"));
                    let role = sanitize_terminal_text(act["role"].as_str().unwrap_or("-"));
                    let label = sanitize_terminal_text(act["label"].as_str().unwrap_or(""));
                    println!("  [{id}] {kind:<11} ({role}) {label}");
                }
            }
            ExitCode::SUCCESS
        }
        IpcResponse::BrowserRun {
            status,
            summary,
            steps,
            final_url,
            approval_requested,
            aborted_injection,
        } => {
            let (summary_line, meta_line) = format_browser_run_lines(
                &status,
                &summary,
                steps,
                final_url.as_deref(),
                approval_requested,
                aborted_injection,
            );
            println!("{summary_line}");
            println!("{meta_line}");
            if status == "done" {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        IpcResponse::BrowserBadges { message, .. } => {
            println!("{}", sanitize_terminal_text(&message));
            ExitCode::SUCCESS
        }
        IpcResponse::ConversationMode {
            conversation_mode,
            duplex_barge_in_armed,
            aec_active,
            vad_loaded,
            builtin_speaker_active,
            barge_in_paused_builtin_speaker,
        } => {
            let speaker_note = if barge_in_paused_builtin_speaker {
                "  barge_in_note: paused on built-in speakers (barge_in_headset_only=true)"
            } else if builtin_speaker_active {
                "  audio_output: built-in speakers"
            } else {
                "  audio_output: headphones/external"
            };
            println!(
                "conversation_mode: {}  duplex_barge_in_armed: {}  aec_active: {}  vad_loaded: {}  builtin_speaker_active: {}{}",
                if conversation_mode { "on" } else { "off" },
                duplex_barge_in_armed,
                aec_active,
                vad_loaded,
                builtin_speaker_active,
                speaker_note
            );
            ExitCode::SUCCESS
        }
        IpcResponse::Usage(report) => {
            println!("{}", format_usage_cli_table(&report));
            ExitCode::SUCCESS
        }
        IpcResponse::Memories { items } => {
            print_memories(&items);
            ExitCode::SUCCESS
        }
        IpcResponse::MemoryReview {
            item,
            approval,
            provider,
            model,
            origin,
            local,
            remaining_ms,
        } => {
            println!("Selected fact — {}", sanitize_terminal_text(&item.content));
            let network = if local { "local" } else { "network" };
            println!(
                "One question using {provider} / {} at {} ({network}).",
                sanitize_terminal_text(&model),
                sanitize_terminal_text(&origin)
            );
            println!(
                "No data sent yet. To include this fact once within {} seconds, run",
                remaining_ms / 1_000
            );
            println!("orca-ctl memory ask {}", sanitize_terminal_text(&approval));
            ExitCode::SUCCESS
        }
        IpcResponse::MemoryAnswer { text, .. } => {
            for line in text.lines() {
                println!("{}", sanitize_terminal_text(line));
            }
            ExitCode::SUCCESS
        }
        IpcResponse::MemoryItem(item) => {
            let clean_id = sanitize_terminal_text(&item.id);
            let short: String = clean_id.chars().take(8).collect();
            let pin = if item.pinned { " [pinned]" } else { "" };
            println!(
                "Saved memory [{short}] [{}]{pin}: {}",
                sanitize_terminal_text(&item.category),
                sanitize_terminal_text(&item.content)
            );
            ExitCode::SUCCESS
        }
        IpcResponse::Routines { routines } => {
            print_routines(&routines);
            ExitCode::SUCCESS
        }
        IpcResponse::Timers { timers } => {
            print_timers(&timers);
            ExitCode::SUCCESS
        }
        IpcResponse::BrainStatus {
            provider,
            model,
            label,
            configured,
            options,
        } => {
            match &cli.command {
                Command::Brain {
                    action: BrainAction::List,
                } => {
                    println!(
                        "{}",
                        format_brain_options_table(&provider, &model, &options)
                    );
                }
                Command::Brain {
                    action: BrainAction::Set { .. },
                } => {
                    println!(
                        "Switched brain to {} ({}/{}).",
                        sanitize_terminal_text(&label),
                        sanitize_terminal_text(&provider),
                        sanitize_terminal_text(&model),
                    );
                }
                _ => {
                    println!(
                        "{}",
                        format_brain_status_report(&provider, &model, &label, configured, &options)
                    );
                }
            }
            ExitCode::SUCCESS
        }
        IpcResponse::GlowStatus { mode } => {
            println!("glow_mode: {}", mode.as_str());
            ExitCode::SUCCESS
        }
        IpcResponse::ModeStatus {
            mode,
            label,
            local_available,
            cloud_live_available,
            continuing_jobs,
        } => {
            println!(
                "mode: {} ({})  local_available={}  cloud_live_available={}",
                mode.as_str(),
                sanitize_terminal_text(&label),
                local_available,
                cloud_live_available
            );
            if !continuing_jobs.is_empty() {
                println!("Existing background work may still use the network. To stop a job, run");
                for id in continuing_jobs {
                    println!("  orca-ctl job-cancel {}", sanitize_terminal_text(&id));
                }
            }
            ExitCode::SUCCESS
        }
    }
}

async fn handle_mode_cycle(socket_path: &Path, as_json: bool) -> ExitCode {
    let client = IpcClient::new(socket_path);
    let next_mode = match client
        .send_with_timeout(&IpcRequest::ModeStatus, Duration::from_secs(3))
        .await
    {
        Ok(IpcResponse::ModeStatus {
            mode,
            local_available,
            cloud_live_available,
            ..
        }) => mode.next_configured(local_available, cloud_live_available),
        Ok(IpcResponse::Error { message }) => {
            eprintln!("error: {message}");
            return ExitCode::FAILURE;
        }
        Ok(other) => {
            eprintln!("error: unexpected response to mode_status: {other:?}");
            return ExitCode::FAILURE;
        }
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let resp = match client
        .send_with_timeout(
            &IpcRequest::SetMode { mode: next_mode },
            Duration::from_secs(5),
        )
        .await
    {
        Ok(r) => r,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    if as_json {
        match serde_json::to_string_pretty(&resp) {
            Ok(s) => println!("{s}"),
            Err(err) => {
                eprintln!("error: failed to format JSON: {err}");
                return ExitCode::FAILURE;
            }
        }
        return match resp {
            IpcResponse::Error { .. } => ExitCode::FAILURE,
            _ => ExitCode::SUCCESS,
        };
    }

    match resp {
        IpcResponse::ModeStatus {
            mode,
            label,
            local_available,
            cloud_live_available,
            continuing_jobs,
        } => {
            println!(
                "mode: {} ({})  local_available={}  cloud_live_available={}",
                mode.as_str(),
                sanitize_terminal_text(&label),
                local_available,
                cloud_live_available
            );
            if !continuing_jobs.is_empty() {
                println!("Existing background work may still use the network. To stop a job, run");
                for id in continuing_jobs {
                    println!("  orca-ctl job-cancel {}", sanitize_terminal_text(&id));
                }
            }
            ExitCode::SUCCESS
        }
        IpcResponse::Error { message } => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
        other => {
            eprintln!("error: unexpected response to set_mode: {other:?}");
            ExitCode::FAILURE
        }
    }
}

async fn handle_glow_cycle(socket_path: &Path, as_json: bool) -> ExitCode {
    let client = IpcClient::new(socket_path);
    let current = match client
        .send_with_timeout(&IpcRequest::GlowStatus, Duration::from_secs(3))
        .await
    {
        Ok(IpcResponse::GlowStatus { mode }) => mode,
        Ok(IpcResponse::Error { message }) => {
            eprintln!("error: {message}");
            return ExitCode::FAILURE;
        }
        Ok(other) => {
            eprintln!("error: unexpected response to glow_status: {other:?}");
            return ExitCode::FAILURE;
        }
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let next_mode = current.next_cycle();
    let resp = match client
        .send_with_timeout(
            &IpcRequest::SetGlowMode { mode: next_mode },
            Duration::from_secs(5),
        )
        .await
    {
        Ok(r) => r,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    if as_json {
        match serde_json::to_string_pretty(&resp) {
            Ok(s) => println!("{s}"),
            Err(err) => {
                eprintln!("error: failed to format JSON: {err}");
                return ExitCode::FAILURE;
            }
        }
        return match resp {
            IpcResponse::Error { .. } => ExitCode::FAILURE,
            _ => ExitCode::SUCCESS,
        };
    }

    match resp {
        IpcResponse::GlowStatus { mode } => {
            println!("glow_mode: {}", mode.as_str());
            ExitCode::SUCCESS
        }
        IpcResponse::Error { message } => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
        other => {
            eprintln!("error: unexpected response to set_glow_mode: {other:?}");
            ExitCode::FAILURE
        }
    }
}

fn format_brain_options_table(
    active_provider: &str,
    active_model: &str,
    options: &[UiBrainOption],
) -> String {
    if options.is_empty() {
        return "(no brain options available)".to_string();
    }
    let mut lines = Vec::with_capacity(options.len());
    for opt in options {
        let marker = if opt.provider == active_provider && opt.model == active_model {
            "*"
        } else {
            " "
        };
        let state = if opt.available { "ready" } else { "needs key" };
        lines.push(format!(
            "  {marker} {:<18} {:<24} {:<24} [{state}]",
            sanitize_terminal_text(&opt.provider),
            sanitize_terminal_text(&opt.model),
            sanitize_terminal_text(&opt.label),
        ));
    }
    lines.join("\n")
}

fn format_brain_status_report(
    provider: &str,
    model: &str,
    label: &str,
    configured: bool,
    options: &[UiBrainOption],
) -> String {
    let mut lines = vec![format!(
        "brain: {} ({}/{}, configured={configured})",
        sanitize_terminal_text(label),
        sanitize_terminal_text(provider),
        sanitize_terminal_text(model),
    )];
    if !options.is_empty() {
        lines.push(format_brain_options_table(provider, model, options));
    }
    lines.join("\n")
}

fn resolve_cli_file_path(raw: &str) -> String {
    let cwd = std::env::current_dir().ok();
    resolve_cli_file_path_from(raw, cwd.as_deref())
}

fn resolve_cli_file_path_from(raw: &str, cwd: Option<&Path>) -> String {
    if raw.is_empty() || raw == "~" || raw.starts_with("~/") || Path::new(raw).is_absolute() {
        return raw.to_string();
    }
    match cwd {
        Some(dir) => dir.join(raw).to_string_lossy().into_owned(),
        None => raw.to_string(),
    }
}

fn parse_usage_days_arg(raw: &str) -> Result<Option<u32>, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "1d" | "today" | "day" => Ok(Some(1)),
        "7" | "7d" | "week" => Ok(Some(7)),
        "30" | "30d" | "month" => Ok(Some(30)),
        "all" | "0" => Ok(None),
        other => match other.parse::<u32>() {
            Ok(n) if (1..=3650).contains(&n) => Ok(Some(n)),
            _ => Err(format!(
                "invalid --days value '{raw}': expected 1, 7, 30, or all"
            )),
        },
    }
}

fn format_memories_table(items: &[MemoryItem]) -> String {
    if items.is_empty() {
        return "(no saved memories)".to_string();
    }
    let mut lines = Vec::with_capacity(items.len());
    for item in items {
        let clean_id = sanitize_terminal_text(&item.id);
        let short: String = clean_id.chars().take(8).collect();
        let pin = if item.pinned { " *" } else { "" };
        lines.push(format!(
            "  {short}{pin} [{}] {}",
            sanitize_terminal_text(&item.category),
            sanitize_terminal_text(&item.content)
        ));
    }
    lines.join("\n")
}

fn print_memories(items: &[MemoryItem]) {
    println!("{}", format_memories_table(items));
}

fn format_offline_memory_recall(
    query: &str,
    memories: &[MemoryItem],
    turns: &[orca::ledger::EpisodicTurnHit],
    facts: &[orca::ledger::GraphFact],
    turns_skipped_privacy: bool,
) -> String {
    let clean_query = sanitize_terminal_text(query);
    if memories.is_empty() && turns.is_empty() && facts.is_empty() {
        if turns_skipped_privacy {
            return format!(
                "No matching saved memories or graph facts for '{clean_query}' (past-turn recall skipped in privacy mode)."
            );
        }
        return format!("No matching memories, past turns, or graph facts for '{clean_query}'.");
    }
    let mut sections = Vec::new();
    if !memories.is_empty() {
        let mut lines = vec![format!("Memories ({}):", memories.len())];
        for m in memories {
            let clean_id = sanitize_terminal_text(&m.id);
            let short: String = clean_id.chars().take(8).collect();
            let pin = if m.pinned { " *" } else { "" };
            lines.push(format!(
                "  {short}{pin} [{}] {}",
                sanitize_terminal_text(&m.category),
                sanitize_terminal_text(&m.content)
            ));
        }
        sections.push(lines.join("\n"));
    }
    if !turns.is_empty() {
        let mut lines = vec![format!("Past turns ({}):", turns.len())];
        for t in turns {
            lines.push(format!(
                "  [{}] Q: {} -> A: {}",
                sanitize_terminal_text(&t.ts_utc),
                sanitize_terminal_text(&t.transcript),
                sanitize_terminal_text(&t.reply)
            ));
        }
        sections.push(lines.join("\n"));
    } else if turns_skipped_privacy {
        sections.push("Past turns: (skipped in privacy mode)".to_string());
    }
    if !facts.is_empty() {
        let mut lines = vec![format!("Graph facts ({}):", facts.len())];
        for f in facts {
            lines.push(format!(
                "  {} —[{}]→ {} ({})",
                sanitize_terminal_text(&f.subject),
                sanitize_terminal_text(&f.relation),
                sanitize_terminal_text(&f.object),
                sanitize_terminal_text(&f.source)
            ));
        }
        sections.push(lines.join("\n"));
    }
    sections.join("\n")
}

fn format_offline_memory_graph(query: Option<&str>, facts: &[orca::ledger::GraphFact]) -> String {
    if facts.is_empty() {
        return match query {
            Some(q) => format!(
                "No active OS entity graph facts matched '{}'.",
                sanitize_terminal_text(q)
            ),
            None => "(no active OS entity graph facts)".to_string(),
        };
    }
    let mut lines = Vec::with_capacity(facts.len());
    for f in facts {
        lines.push(format!(
            "  {} —[{}]→ {} (source={})",
            sanitize_terminal_text(&f.subject),
            sanitize_terminal_text(&f.relation),
            sanitize_terminal_text(&f.object),
            sanitize_terminal_text(&f.source)
        ));
    }
    lines.join("\n")
}

fn format_routines_table(routines: &[VoiceRoutine]) -> String {
    if routines.is_empty() {
        return "(no saved voice routines in ~/.config/orca/routines.toml)".to_string();
    }
    let mut lines = Vec::with_capacity(routines.len());
    for r in routines {
        let clean_name = sanitize_terminal_text(&r.name);
        let triggers: Vec<String> = r
            .triggers
            .iter()
            .map(|t| sanitize_terminal_text(t))
            .collect();
        let tools: Vec<String> = r
            .steps
            .iter()
            .map(|s| sanitize_terminal_text(&s.tool))
            .collect();
        lines.push(format!(
            "  {} — triggers: [{}] -> steps: [{}]",
            clean_name,
            triggers.join(", "),
            tools.join(" -> ")
        ));
    }
    lines.join("\n")
}

fn print_routines(routines: &[VoiceRoutine]) {
    println!("{}", format_routines_table(routines));
}

fn format_timers_table(timers: &[ActiveTimer]) -> String {
    if timers.is_empty() {
        return "(no active timers)".to_string();
    }
    let mut lines = Vec::with_capacity(timers.len());
    for t in timers {
        let clean_id = sanitize_terminal_text(&t.id);
        let short: String = clean_id.chars().take(8).collect();
        let clean_label = sanitize_terminal_text(&t.label);
        let rem = format_timer_mmss(t.remaining_secs);
        lines.push(format!("  {short} {:<24} {rem} remaining", clean_label));
    }
    lines.join("\n")
}

fn print_timers(timers: &[ActiveTimer]) {
    println!("{}", format_timers_table(timers));
}

#[cfg_attr(not(test), allow(dead_code))]
fn offline_ledger_fallback(
    db_path: &std::path::Path,
    active_config_path: &std::path::Path,
    jobs_cfg: &JobsConfig,
    req: &IpcRequest,
) -> Option<Result<IpcResponse, String>> {
    offline_ledger_fallback_with_privacy(
        db_path,
        active_config_path,
        jobs_cfg,
        &UsagePricing::default(),
        false,
        req,
    )
}

fn offline_ledger_fallback_with_privacy(
    db_path: &std::path::Path,
    active_config_path: &std::path::Path,
    jobs_cfg: &JobsConfig,
    usage_pricing: &UsagePricing,
    privacy_mode: bool,
    req: &IpcRequest,
) -> Option<Result<IpcResponse, String>> {
    match req {
        IpcRequest::Stats => Some(
            Ledger::open(db_path)
                .and_then(|l| l.stats())
                .map(IpcResponse::Stats)
                .map_err(|e| e.to_string()),
        ),
        IpcRequest::Tail { limit } => Some(
            Ledger::open(db_path)
                .and_then(|l| l.tail(*limit))
                .map(|turns| IpcResponse::Tail { turns })
                .map_err(|e| e.to_string()),
        ),
        IpcRequest::MarkBad { id, reason } => Some(
            Ledger::open(db_path)
                .and_then(|l| l.mark_feedback(id, "bad", Some(reason)))
                .map(|found| {
                    if found {
                        IpcResponse::Ok {
                            message: format!("Marked turn {id} as bad."),
                        }
                    } else {
                        IpcResponse::Error {
                            message: format!("Turn '{id}' not found."),
                        }
                    }
                })
                .map_err(|e| e.to_string()),
        ),
        IpcRequest::ExportDataset {
            out_path,
            format,
            since_days,
            only_with_decisions,
            exclude_errors,
        } => Some((|| {
            let expanded = expand_tilde(out_path);
            let validated =
                validate_export_path(&expanded, Some(db_path), Some(active_config_path))
                    .map_err(|e| e.to_string())?;
            let stats = Ledger::open(db_path)
                .and_then(|l| {
                    l.export_dataset(
                        &validated,
                        &ExportDatasetOptions {
                            format: *format,
                            since_days: *since_days,
                            only_with_decisions: *only_with_decisions,
                            exclude_errors: *exclude_errors,
                        },
                    )
                })
                .map_err(|e| e.to_string())?;
            Ok(IpcResponse::Exported {
                path: validated,
                count: stats.rows_exported,
                rows_skipped: stats.rows_skipped,
                redactions_applied: stats.redactions_applied,
                format: *format,
            })
        })()),
        IpcRequest::Purge { older_than_days } => Some((|| {
            let deleted = Ledger::open(db_path)
                .and_then(|l| l.purge(*older_than_days))
                .map_err(|e| e.to_string())?;
            let deleted_jobs = JobManager::open_without_recovery(db_path, jobs_cfg.clone())
                .and_then(|jm| jm.purge(*older_than_days))
                .map_err(|_| {
                    format!("Deleted {deleted} turn records. Couldn’t clear settled job history.")
                })?;
            Ok(IpcResponse::Purged {
                deleted,
                deleted_jobs,
            })
        })()),
        IpcRequest::JobList { limit } => Some((|| {
            let jm = JobManager::open_without_recovery(db_path, jobs_cfg.clone())
                .map_err(|e| e.to_string())?;
            let active = jm.active_jobs().map_err(|e| e.to_string())?;
            let recent = jm
                .recent_terminal_jobs((*limit).max(1))
                .map_err(|e| e.to_string())?;
            Ok(IpcResponse::Jobs { active, recent })
        })()),
        IpcRequest::JobShow { job_id } => Some((|| {
            let jm = JobManager::open_without_recovery(db_path, jobs_cfg.clone())
                .map_err(|e| e.to_string())?;
            let detail = jm.get_job(job_id.as_deref()).map_err(|e| e.to_string())?;
            Ok(IpcResponse::JobDetail(Box::new(detail)))
        })()),
        IpcRequest::Usage {
            window_days,
            timeframe,
            publish_card: false,
        } => Some((|| {
            let resolved_days = UsageTimeframe::resolve_window_days(*window_days, *timeframe);
            let ledger = Ledger::open(db_path).map_err(|e| e.to_string())?;
            let since = window_since_utc(resolved_days, chrono::Utc::now());
            let raw = ledger
                .query_usage_snapshot_with_privacy(since.as_deref(), privacy_mode)
                .map_err(|e| e.to_string())?;
            let label = window_label_for_days(resolved_days);
            let report = build_usage_report_with_privacy(
                &raw,
                &label,
                resolved_days,
                usage_pricing,
                privacy_mode,
            );
            Ok(IpcResponse::Usage(Box::new(report)))
        })()),
        IpcRequest::MemorySearch { query } => Some((|| {
            let ledger = Ledger::open(db_path).map_err(|e| e.to_string())?;
            let items = ledger
                .search_requested_memories(query, 20, None)
                .map_err(|e| e.to_string())?;
            Ok(IpcResponse::Memories { items })
        })()),
        IpcRequest::MemoryList { query, limit } => Some((|| {
            let ledger = Ledger::open(db_path).map_err(|e| e.to_string())?;
            let items = match query.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                Some(q) => ledger.search_memories(q, *limit),
                None => ledger.list_memories(*limit),
            }
            .map_err(|e| e.to_string())?;
            Ok(IpcResponse::Memories { items })
        })()),
        IpcRequest::MemoryAdd {
            content,
            category,
            pinned,
        } => Some((|| {
            let ledger = Ledger::open(db_path).map_err(|e| e.to_string())?;
            let item = ledger
                .save_memory(category.as_deref().unwrap_or("general"), content, *pinned)
                .map_err(|e| e.to_string())?;
            Ok(IpcResponse::MemoryItem(item))
        })()),
        IpcRequest::MemoryEdit {
            id,
            content,
            pinned,
            if_updated,
        } => Some((|| {
            let ledger = Ledger::open(db_path).map_err(|e| e.to_string())?;
            let item = ledger
                .edit_memory(id, content.as_deref(), *pinned, if_updated.as_deref())
                .map_err(|e| e.to_string())?;
            Ok(IpcResponse::MemoryItem(item))
        })()),
        IpcRequest::MemoryDelete { id, if_updated } => Some((|| {
            let ledger = Ledger::open(db_path).map_err(|e| e.to_string())?;
            ledger
                .forget_selected_memory(id, if_updated)
                .map_err(|e| e.to_string())?;
            Ok(IpcResponse::Ok {
                message: "Memory forgotten.".into(),
            })
        })()),
        IpcRequest::MemoryForget { id_or_query } => Some((|| {
            let ledger = Ledger::open(db_path).map_err(|e| e.to_string())?;
            match ledger
                .forget_memory(id_or_query)
                .map_err(|e| e.to_string())?
            {
                Some(_) => Ok(IpcResponse::Ok {
                    message: "Memory forgotten.".into(),
                }),
                None => Ok(IpcResponse::Error {
                    message: format!("No saved memory matched '{id_or_query}'."),
                }),
            }
        })()),
        IpcRequest::MemoryRecall {
            query,
            include_turns,
            limit,
        } => Some((|| {
            let trimmed = query.trim();
            if trimmed.is_empty() {
                return Ok(IpcResponse::Error {
                    message: "Memory recall query cannot be empty.".to_string(),
                });
            }
            let eff_limit = limit.unwrap_or(5).clamp(1, 20);
            let ledger = Ledger::open(db_path).map_err(|e| e.to_string())?;
            let memories = ledger
                .search_memories_ranked(trimmed, eff_limit)
                .map_err(|e| e.to_string())?;
            let turns = if *include_turns && !privacy_mode {
                ledger
                    .search_past_turns(trimmed, eff_limit)
                    .map_err(|e| e.to_string())?
            } else {
                Vec::new()
            };
            let facts = ledger
                .query_graph_facts(Some(trimmed), eff_limit)
                .map_err(|e| e.to_string())?;
            Ok(IpcResponse::Ok {
                message: format_offline_memory_recall(
                    trimmed,
                    &memories,
                    &turns,
                    &facts,
                    *include_turns && privacy_mode,
                ),
            })
        })()),
        IpcRequest::MemoryGraph { query, limit } => Some((|| {
            let clean_q = query.as_deref().map(str::trim).filter(|s| !s.is_empty());
            let eff_limit = limit.unwrap_or(20).clamp(1, 100);
            let ledger = Ledger::open(db_path).map_err(|e| e.to_string())?;
            let facts = ledger
                .query_graph_facts(clean_q, eff_limit)
                .map_err(|e| e.to_string())?;
            Ok(IpcResponse::Ok {
                message: format_offline_memory_graph(clean_q, &facts),
            })
        })()),
        IpcRequest::RoutineList => Some((|| {
            let store = RoutineStore::load_default().map_err(|e| e.to_string())?;
            Ok(IpcResponse::Routines {
                routines: store.routines().to_vec(),
            })
        })()),
        IpcRequest::BrainStatus => Some((|| {
            let cfg = if active_config_path.exists() {
                load_config_read_only(Some(active_config_path)).map_err(|e| e.to_string())?
            } else {
                Config::load_or_default()
            };
            let (provider, model, configured) = match build_brain_for_runtime_mode(&cfg) {
                Ok((p, _)) => (
                    p.provider_id().to_string(),
                    p.model_id().to_string(),
                    p.is_configured(),
                ),
                Err(_) => (
                    cfg.effective_brain_provider().as_str().to_string(),
                    cfg.effective_brain_model(),
                    false,
                ),
            };
            let (label, _) = brain_model_display_label(&provider, &model);
            let options =
                build_brain_options_with_env(&cfg, None, None, None, (&provider, &model), |k| {
                    std::env::var(k).ok()
                });
            Ok(IpcResponse::BrainStatus {
                provider,
                model,
                label,
                configured,
                options,
            })
        })()),
        IpcRequest::GlowStatus => Some((|| {
            let cfg = if active_config_path.exists() {
                load_config_read_only(Some(active_config_path)).map_err(|e| e.to_string())?
            } else {
                Config::load_or_default()
            };
            Ok(IpcResponse::GlowStatus {
                mode: cfg.ui.glow_mode,
            })
        })()),
        IpcRequest::ModeStatus => Some((|| {
            let cfg = if active_config_path.exists() {
                load_config_read_only(Some(active_config_path)).map_err(|e| e.to_string())?
            } else {
                Config::load_or_default()
            };
            let (provider, model) = match build_brain_for_runtime_mode(&cfg) {
                Ok((p, _)) => (p.provider_id().to_string(), p.model_id().to_string()),
                Err(_) => (
                    cfg.effective_brain_provider().as_str().to_string(),
                    cfg.effective_brain_model(),
                ),
            };
            let (brain_label, _) = brain_model_display_label(&provider, &model);
            let label = format_runtime_mode_label(cfg.runtime.mode, &brain_label, &cfg.runtime);
            Ok(IpcResponse::ModeStatus {
                mode: cfg.runtime.mode,
                label,
                local_available: is_local_runtime_configured(&cfg),
                cloud_live_available: is_cloud_live_configured(&cfg),
                continuing_jobs: Vec::new(),
            })
        })()),
        _ => None,
    }
}

fn format_asr_status_line(s: &DaemonStatus) -> String {
    match s.asr_backend.as_deref() {
        Some("superwhisper") => {
            if s.asr_onnx_installed {
                "ASR: superwhisper CLI (forced; local ONNX installed)".to_string()
            } else {
                "ASR: superwhisper CLI (tip: orca-ctl download-models --asr)".to_string()
            }
        }
        Some("onnx") if !s.asr_onnx_installed => {
            "ASR: local ONNX not installed (run: orca-ctl download-models --asr)".to_string()
        }
        _ if s.asr_onnx_installed => {
            let state = if s.asr_onnx_loaded { "loaded" } else { "idle" };
            format!("ASR: local ONNX (moonshine-base, {state})")
        }
        _ => "ASR: superwhisper CLI (tip: orca-ctl download-models --asr)".to_string(),
    }
}

fn format_embeddings_status_line(s: &DaemonStatus) -> String {
    if s.embeddings_available {
        let state = if s.embeddings_loaded {
            "loaded"
        } else {
            "idle / 0 MiB RAM"
        };
        let noun = if s.embeddings_vectors_total == 1 {
            "vector"
        } else {
            "vectors"
        };
        format!(
            "Embeddings: ready ({state}, {} {noun})",
            s.embeddings_vectors_total
        )
    } else {
        "Embeddings: not installed (run: orca-ctl download-models --embed)".to_string()
    }
}

fn format_brain_status_line(s: &DaemonStatus) -> String {
    let provider = s
        .brain_provider
        .as_deref()
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .unwrap_or("gemini");
    format!(
        "brain: provider={} model={} configured={}",
        sanitize_terminal_text(provider),
        sanitize_terminal_text(s.effective_brain_model()),
        s.effective_brain_configured()
    )
}

fn print_status(s: &DaemonStatus) {
    println!("orcad running (pid {}, uptime {}s)", s.pid, s.uptime_secs);
    println!("  protocol_version: {}", s.protocol_version);
    println!("  session: {}", s.session_id);
    println!("  ptt_active: {}  speaking: {}", s.ptt_active, s.speaking);
    println!(
        "  wake: enabled={} available={}{}",
        s.wake_enabled,
        s.wake_available,
        s.wake_status_note
            .as_deref()
            .map(|n| format!(" ({n})"))
            .unwrap_or_default()
    );
    println!("  tts_engine: {}", s.tts_engine);
    println!("  {}", format_asr_status_line(s));
    println!("  runtime_mode: {}", s.runtime_mode.as_str());
    if let Some(scope) = s.automatic_memory {
        println!("  automatic_memory: {}", scope.as_str());
    }
    println!("  {}", format_brain_status_line(s));
    println!("  turns_this_session: {}", s.turns_this_session);
    println!("  active_jobs: {}", s.active_jobs);
    println!("  active_thread_turns: {}", s.active_thread_turns);
    println!("  browser_connected: {}", s.browser_connected);
    println!(
        "  duplex: conversation_mode={} barge_in_armed={} awaiting_followup={}",
        s.conversation_mode, s.duplex_barge_in_armed, s.awaiting_followup
    );
    println!("  {}", format_embeddings_status_line(s));
}

fn looks_like_job_id_token(token: &str) -> bool {
    if uuid::Uuid::parse_str(token).is_ok() {
        return true;
    }
    let len = token.len();
    if !(6..=36).contains(&len) {
        return false;
    }
    if token.starts_with('-') || token.ends_with('-') {
        return false;
    }
    let all_hex_or_dash = token.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-');
    let has_digit = token.bytes().any(|b| b.is_ascii_digit());
    all_hex_or_dash && has_digit
}

fn parse_followup_args(explicit_id: Option<&str>, args: &[String]) -> (Option<String>, String) {
    if let Some(id) = explicit_id.map(str::trim).filter(|s| !s.is_empty()) {
        return (Some(id.to_string()), args.join(" "));
    }
    if args.len() >= 2 && looks_like_job_id_token(&args[0]) {
        return (Some(args[0].clone()), args[1..].join(" "));
    }
    (None, args.join(" "))
}

fn format_duration_opt(ms: Option<i64>) -> String {
    let Some(ms) = ms else {
        return "-".to_string();
    };
    if ms < 1000 {
        format!("{ms}ms")
    } else if ms < 60_000 {
        format!("{:.1}s", ms as f64 / 1000.0)
    } else {
        let secs = ms / 1000;
        format!("{}m{}s", secs / 60, secs % 60)
    }
}

fn format_job_row(j: &JobSummary) -> String {
    let clean_id = sanitize_terminal_text(&j.id);
    let short_id: String = clean_id.chars().take(8).collect();
    let detail = j
        .current_step
        .as_deref()
        .filter(|_| j.status.is_active())
        .or(j.summary.as_deref())
        .or(j.error_text.as_deref())
        .map(sanitize_terminal_text)
        .unwrap_or_default();
    let conv_tag = if j.conversation_id.is_some() {
        " [resumable]"
    } else {
        ""
    };
    let wt_tag = match j.worktree_state.as_deref() {
        Some("pending_review") => " [diff pending]",
        Some("applied") => " [applied]",
        Some("discarded") => " [discarded]",
        _ => "",
    };
    format!(
        "  {} {:<9} {:<6} {:<7} {:<6} {:>7} | {}{}{}{}",
        short_id,
        j.status.as_str(),
        sanitize_terminal_text(&j.harness),
        j.mode.as_str(),
        j.effort.as_str(),
        format_duration_opt(j.duration_ms),
        sanitize_terminal_text(&j.title),
        conv_tag,
        wt_tag,
        if detail.is_empty() {
            String::new()
        } else {
            format!(" — {detail}")
        }
    )
}

fn print_job_row(j: &JobSummary) {
    println!("{}", format_job_row(j));
}

fn print_jobs(active: &[JobSummary], recent: &[JobSummary]) {
    if active.is_empty() && recent.is_empty() {
        println!("(no delegated jobs recorded)");
        return;
    }
    if !active.is_empty() {
        println!("Active jobs ({}):", active.len());
        for j in active {
            print_job_row(j);
        }
    }
    if !recent.is_empty() {
        if !active.is_empty() {
            println!();
        }
        println!("Recent jobs ({}):", recent.len());
        for j in recent {
            print_job_row(j);
        }
    }
}

fn print_job_submitted(j: &JobSummary) {
    let clean_id = sanitize_terminal_text(&j.id);
    let short_id: String = clean_id.chars().take(8).collect();
    println!(
        "Started job {} ({}, mode={}, effort={}): {}",
        short_id,
        sanitize_terminal_text(&j.harness),
        j.mode.as_str(),
        j.effort.as_str(),
        sanitize_terminal_text(&j.title)
    );
    println!("  id: {clean_id}");
    println!("  workdir: {}", sanitize_terminal_text(&j.workdir));
    println!("  status: {}", j.status.as_str());
}

fn print_job_detail(d: &JobDetail) {
    let j = &d.job;
    println!(
        "Job {} — {}",
        sanitize_terminal_text(&j.id),
        sanitize_terminal_text(&j.title)
    );
    println!(
        "  status: {}  harness: {}  mode: {}  effort: {}  duration: {}",
        j.status.as_str(),
        sanitize_terminal_text(&j.harness),
        j.mode.as_str(),
        j.effort.as_str(),
        format_duration_opt(j.duration_ms)
    );
    println!("  workdir: {}", sanitize_terminal_text(&j.workdir));
    if let Some(ref conv) = j.conversation_id {
        println!("  conversation_id: {}", sanitize_terminal_text(conv));
    }
    if let Some(ref wt_state) = j.worktree_state {
        if wt_state != "none" {
            println!("  worktree_state: {}", sanitize_terminal_text(wt_state));
        }
    }
    if let Some(ref wt_branch) = d.worktree_branch {
        println!("  worktree_branch: {}", sanitize_terminal_text(wt_branch));
    }
    if let Some(ref diff_stat) = j.diff_stat {
        println!("  diff_stat: {}", sanitize_terminal_text(diff_stat));
    }
    println!("  created: {}", sanitize_terminal_text(&j.created_at_utc));
    if let Some(ref started) = j.started_at_utc {
        println!("  started: {}", sanitize_terminal_text(started));
    }
    if let Some(ref finished) = j.finished_at_utc {
        println!("  finished: {}", sanitize_terminal_text(finished));
    }
    println!("  goal: {}", sanitize_terminal_text(&j.goal));
    if let Some(ref step) = j.current_step {
        println!("  current_step: {}", sanitize_terminal_text(step));
    }
    if let Some(ref summary) = j.summary {
        println!("\nSummary:\n  {}", sanitize_terminal_text(summary));
    }
    if let Some(ref err) = j.error_text {
        println!("\nError:\n  {}", sanitize_terminal_text(err));
    }
    if !d.steps.is_empty() {
        println!("\nSteps ({}):", d.steps.len());
        for s in &d.steps {
            println!(
                "  [{}] {}",
                sanitize_terminal_text(&s.ts_utc),
                sanitize_terminal_text(&s.label)
            );
        }
    }
    if j.worktree_state.as_deref() == Some("pending_review") {
        if let Some(preview) = &d.diff_preview {
            println!("\nChange preview (up to 8 KiB)");
            for line in preview.lines() {
                println!("{}", sanitize_terminal_text(line));
            }
        }
        if let Some(path) = &d.worktree_path {
            println!("Inspect all changes in {}", sanitize_terminal_text(path));
        }
        println!(
            "Refresh after edits with orca-ctl job-review {}",
            sanitize_terminal_text(&j.id)
        );
    }
    if let Some(ref resp) = d.full_response {
        if !resp.trim().is_empty() {
            let safe_lines: Vec<String> = resp.lines().map(sanitize_terminal_text).collect();
            println!("\nFull Response:\n{}", safe_lines.join("\n"));
        }
    }
}

fn turn_exit_code(turn: &TurnRecord) -> ExitCode {
    if turn.route == orca::types::RouteKind::Error || turn.error_text.is_some() {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn format_browser_run_lines(
    status: &str,
    summary: &str,
    steps: usize,
    final_url: Option<&str>,
    approval_requested: bool,
    aborted_injection: bool,
) -> (String, String) {
    let clean_summary = sanitize_terminal_text(summary);
    let clean_status = sanitize_terminal_text(status);
    let url_part = final_url
        .map(|u| format!(" url={}", sanitize_terminal_text(u)))
        .unwrap_or_default();
    let meta = format!(
        "[status={clean_status} steps={steps} approval_requested={approval_requested} aborted_injection={aborted_injection}{url_part}]"
    );
    (clean_summary, meta)
}

fn format_turn_lines(t: &TurnRecord) -> (Option<String>, Option<String>, String) {
    let stdout_line = t.reply_text.as_deref().map(|text| {
        if t.matched_rule.as_deref() == Some("unsent_draft") {
            // Preserve requested line breaks, never raw terminal controls.
            text.lines()
                .map(sanitize_terminal_text)
                .collect::<Vec<_>>()
                .join("\n")
        } else {
            sanitize_terminal_text(text)
        }
    });
    let stderr_line = if stdout_line.is_none() {
        t.error_text
            .as_deref()
            .map(|err| format!("error: {}", sanitize_terminal_text(err)))
    } else {
        None
    };
    let clean_id = sanitize_terminal_text(&t.id);
    let short_id: String = clean_id.chars().take(8).collect();
    let route_str = t.route.to_string();
    let route_info = match &t.matched_rule {
        Some(rule) => {
            let clean_rule = sanitize_terminal_text(rule);
            if !clean_rule.is_empty() && !route_str.ends_with(&format!(":{clean_rule}")) {
                format!("{route_str}:{clean_rule}")
            } else {
                route_str
            }
        }
        None => route_str,
    };
    let mode_tag = t
        .discourse_mode
        .as_deref()
        .map(sanitize_terminal_text)
        .filter(|m| !m.is_empty())
        .map(|m| format!(" mode={m}"))
        .unwrap_or_default();
    let meta_line = format!(
        "[id={} route={}{} total={}ms]",
        short_id,
        route_info,
        mode_tag,
        t.latency_total_ms.unwrap_or(0)
    );
    (stdout_line, stderr_line, meta_line)
}

fn print_turn(t: &TurnRecord) {
    let (stdout_line, stderr_line, meta_line) = format_turn_lines(t);
    if let Some(reply) = stdout_line {
        println!("{reply}");
    } else if let Some(err) = stderr_line {
        eprintln!("{err}");
    }
    println!("{meta_line}");
}

fn print_stats(s: &LedgerStats) {
    println!(
        "Turns: {} total (t0={} local_model={} cloud={} cancelled={} error={})",
        s.total_turns,
        s.t0_turns,
        s.local_brain_turns,
        s.gemini_turns,
        s.cancelled_turns,
        s.error_turns
    );
    println!("T0 hit rate: {:.1}%", s.t0_hit_rate * 100.0);
    println!(
        "Tokens: prompt={} completion={}",
        s.total_prompt_tokens, s.total_completion_tokens
    );
    println!(
        "Latencies (ms) p50 / p95:\n  asr:   {} / {}\n  route: {} / {}\n  exec:  {} / {}\n  ttfa:  {} / {}\n  total: {} / {}",
        fmt_opt(s.p50_asr_ms),
        fmt_opt(s.p95_asr_ms),
        fmt_opt(s.p50_route_ms),
        fmt_opt(s.p95_route_ms),
        fmt_opt(s.p50_exec_ms),
        fmt_opt(s.p95_exec_ms),
        fmt_opt(s.p50_ttfa_ms),
        fmt_opt(s.p95_ttfa_ms),
        fmt_opt(s.p50_total_ms),
        fmt_opt(s.p95_total_ms),
    );
}

fn print_tail(turns: &[TurnRecord]) {
    if turns.is_empty() {
        println!("(no turns recorded)");
        return;
    }
    for t in turns {
        let clean_id = sanitize_terminal_text(&t.id);
        let short_id: String = clean_id.chars().take(8).collect();
        let reply = t
            .reply_text
            .as_deref()
            .or(t.error_text.as_deref())
            .unwrap_or("");
        let fb = t
            .user_feedback
            .as_deref()
            .map(sanitize_terminal_text)
            .filter(|s| !s.is_empty())
            .map(|f| format!(" [{f}]"))
            .unwrap_or_default();
        println!(
            "{} {} {:<12} {:<9} {:>5}ms | {:?} -> {:?}{}",
            short_id,
            sanitize_terminal_text(&t.ts_utc),
            t.route.as_str(),
            t.trigger_mode.as_str(),
            t.latency_total_ms.unwrap_or(0),
            t.transcript_raw,
            reply,
            fb
        );
    }
}

fn fmt_opt(v: Option<i64>) -> String {
    v.map(|n| n.to_string()).unwrap_or_else(|| "-".to_string())
}

#[derive(Debug, Clone, Copy, Default)]
struct DownloadModelsOpts {
    list_only: bool,
    verify: bool,
    json: bool,
    wake: bool,
    kokoro: bool,
    piper: bool,
    embed: bool,
    asr: bool,
}

async fn handle_download_models(cfg: &orca::types::Config, opts: DownloadModelsOpts) -> ExitCode {
    let default_all = !opts.wake && !opts.kokoro && !opts.piper && !opts.embed && !opts.asr;
    let do_wake = default_all || opts.wake;
    let do_kokoro = default_all || opts.kokoro;
    let do_piper = default_all || opts.piper;
    let do_embed = opts.embed;
    let do_asr = opts.asr;

    if opts.verify {
        let mut checks = Vec::new();
        if do_wake {
            checks.extend(
                orca::wake::wake_model_specs()
                    .into_iter()
                    .map(|s| (&cfg.wake.models_dir, s)),
            );
        }
        for spec in orca::tts::tts_model_specs() {
            let selected = if spec.filename.contains("lessac") {
                do_piper
            } else {
                do_kokoro
            };
            if selected {
                checks.push((&cfg.tts.models_dir, spec));
            }
        }
        if default_all || do_asr {
            checks.extend(
                orca::asr::asr_model_specs()
                    .iter()
                    .map(|s| (&cfg.asr.models_dir, *s)),
            );
        }
        if default_all || do_embed {
            checks.extend(
                orca::embed::embed_model_specs()
                    .into_iter()
                    .map(|s| (&cfg.embeddings.models_dir, s)),
            );
        }
        let mut rows = Vec::new();
        let mut valid = true;
        for (dir, spec) in checks {
            let state = match spec.verify_file(&dir.join(spec.filename)) {
                Ok(()) => "verified",
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    if default_all {
                        continue;
                    }
                    "missing"
                }
                Err(_) => "unverified",
            };
            valid &= state == "verified";
            if !opts.json {
                println!("{}  {}", state, spec.filename);
            }
            rows.push(serde_json::json!({"file":spec.filename,"state":state}));
        }
        valid &= !rows.is_empty();
        if opts.json {
            println!("{}", serde_json::json!({"verified":valid,"files":rows}));
        } else if rows.is_empty() {
            eprintln!("No distribution models are installed.");
        } else if !valid {
            eprintln!("Check the model directory, file permissions and version. Move custom or damaged files aside before downloading the selected models.");
        }
        return if valid {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }

    if opts.list_only {
        println!("Models directory: {}", cfg.wake.models_dir.display());
        if do_wake {
            println!("\nWake-word models (Silero VAD + openWakeWord):");
            for spec in orca::wake::wake_model_specs() {
                println!(
                    "  {} -> {}\n    {}",
                    spec.filename, spec.url, spec.description
                );
            }
        }
        if do_kokoro || do_piper {
            println!("\nTTS models:");
            for spec in orca::tts::tts_model_specs() {
                let is_kokoro =
                    spec.filename.starts_with("kokoro") || spec.filename.starts_with("voices");
                let is_piper = spec.filename.contains("lessac");
                if (do_kokoro && is_kokoro) || (do_piper && is_piper) {
                    println!(
                        "  {} -> {}\n    {}",
                        spec.filename, spec.url, spec.description
                    );
                }
            }
        }
        if default_all || do_embed {
            println!(
                "\n[Optional Local Embeddings (--embed)] ({}):",
                cfg.embeddings.models_dir.display()
            );
            for spec in orca::embed::embed_model_specs() {
                println!(
                    "  {} -> {}\n    {}",
                    spec.filename, spec.url, spec.description
                );
            }
        }
        if default_all || do_asr {
            println!(
                "\n[Optional Resident Local ASR (--asr)] ({}):",
                cfg.asr.models_dir.display()
            );
            for spec in orca::asr::asr_model_specs() {
                println!(
                    "  {} -> {}\n    {}",
                    spec.filename, spec.url, spec.description
                );
            }
        }
        return ExitCode::SUCCESS;
    }

    if do_wake {
        println!(
            "Downloading wake-word ONNX models into {}...",
            cfg.wake.models_dir.display()
        );
        match orca::wake::download_wake_models(&cfg.wake.models_dir).await {
            Ok(paths) => {
                for p in paths {
                    println!("  ready: {}", p.display());
                }
            }
            Err(err) => {
                eprintln!("error downloading wake models: {err}");
                return ExitCode::FAILURE;
            }
        }
        if orca::wake::resolve_wake_models(&cfg.wake).is_err() {
            println!(
                r#"Hey Orca requires a separate custom model. To use Hey Jarvis, set wake_model = "hey_jarvis_v0.1.onnx" in [wake]."#
            );
        }
        println!("Downloading does not turn on listening. Restart orcad after setup. Check orca-ctl status before enabling wake.");
    }

    let tts_subset = match (do_kokoro, do_piper) {
        (true, true) => Some(None),
        (true, false) => Some(Some("kokoro")),
        (false, true) => Some(Some("piper")),
        (false, false) => None,
    };
    if let Some(filter) = tts_subset {
        println!(
            "Downloading TTS ONNX models into {}...",
            cfg.tts.models_dir.display()
        );
        match orca::tts::download_models(&cfg.tts.models_dir, filter).await {
            Ok(paths) => {
                for p in paths {
                    println!("  ready: {}", p.display());
                }
            }
            Err(err) => {
                eprintln!("error downloading TTS models: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    if do_embed {
        println!(
            "Downloading optional local embedding ONNX models into {}...",
            cfg.embeddings.models_dir.display()
        );
        match orca::embed::download_embed_models(&cfg.embeddings.models_dir).await {
            Ok(paths) => {
                for p in paths {
                    println!("  ready: {}", p.display());
                }
                println!(
                    "Next step: restart `orcad` (`systemctl --user restart orcad.service`) or run `orca-ctl files reindex` to activate Hybrid RRF semantic search."
                );
            }
            Err(err) => {
                eprintln!("error downloading embedding models: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    if do_asr {
        println!(
            "Downloading optional resident local ASR ONNX models (Moonshine Base) into {}...",
            cfg.asr.models_dir.display()
        );
        match orca::asr::download_asr_models(&cfg.asr.models_dir).await {
            Ok(paths) => {
                for p in paths {
                    println!("  ready: {}", p.display());
                }
                println!(
                    "Next step: restart `orcad` (`systemctl --user restart orcad.service`) to enable warm resident local ONNX STT (default [asr].backend = \"auto\")."
                );
            }
            Err(err) => {
                eprintln!("error downloading ASR models: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    ExitCode::SUCCESS
}

fn resolve_cli_export_path(raw: &std::path::Path) -> Result<PathBuf, String> {
    if raw.as_os_str().is_empty() || raw.to_string_lossy().trim().is_empty() {
        return Err("export output path cannot be empty".to_string());
    }
    let expanded = expand_tilde(raw);
    let abs = if expanded.is_absolute() {
        expanded
    } else {
        std::env::current_dir()
            .map_err(|e| format!("failed to resolve current directory: {e}"))?
            .join(expanded)
    };
    let mut cleaned = PathBuf::new();
    for comp in abs.components() {
        match comp {
            std::path::Component::ParentDir => {
                return Err("export output path cannot contain '..' traversal segments".to_string());
            }
            std::path::Component::CurDir => {}
            other => cleaned.push(other.as_os_str()),
        }
    }
    if cleaned.file_name().is_none() {
        return Err("export output path must include a file name".to_string());
    }
    Ok(cleaned)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum DoctorStatus {
    Pass,
    Info,
    Warn,
    Fail,
}

impl DoctorStatus {
    fn tag(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Info => "INFO",
            Self::Warn => "WARN",
            Self::Fail => "FAIL",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
struct DoctorCheckResult {
    name: String,
    status: DoctorStatus,
    summary: String,
    issues: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
struct DoctorReport {
    ok: bool,
    checks: Vec<DoctorCheckResult>,
}

fn default_orca_env_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return expand_tilde(Path::new(trimmed)).join("orca").join("env");
        }
    }
    expand_tilde(Path::new("~/.config/orca/env"))
}

fn is_valid_env_file_identifier(s: &str) -> bool {
    let bytes = s.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 128
        && matches!(bytes[0], b'A'..=b'Z' | b'a'..=b'z' | b'_')
        && bytes
            .iter()
            .all(|b| matches!(b, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_'))
}

fn sanitize_env_identifier(raw: &str) -> String {
    if is_valid_env_file_identifier(raw) {
        raw.to_string()
    } else {
        "<unknown>".to_string()
    }
}

/// Validates `~/.config/orca/env` strictly WITHOUT ever printing, logging, or returning
/// anything after `=` (or any malformed token).
fn check_orca_env_file(path: &Path) -> DoctorCheckResult {
    let display_path = sanitize_terminal_text(&path.display().to_string());

    if let Err(err) = std::fs::symlink_metadata(path) {
        if err.kind() == std::io::ErrorKind::NotFound {
            return DoctorCheckResult {
                name: "env_file".to_string(),
                status: DoctorStatus::Info,
                summary: format!("{display_path} not present (optional; skipped)"),
                issues: Vec::new(),
            };
        }
        return DoctorCheckResult {
            name: "env_file".to_string(),
            status: DoctorStatus::Fail,
            summary: format!("{display_path} could not be inspected"),
            issues: vec![format!(
                "metadata error: {}",
                sanitize_terminal_text(&err.to_string())
            )],
        };
    }

    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(err) => {
            return DoctorCheckResult {
                name: "env_file".to_string(),
                status: DoctorStatus::Fail,
                summary: format!("{display_path} is not accessible"),
                issues: vec![format!(
                    "stat error: {}",
                    sanitize_terminal_text(&err.to_string())
                )],
            };
        }
    };

    if !meta.is_file() {
        return DoctorCheckResult {
            name: "env_file".to_string(),
            status: DoctorStatus::Fail,
            summary: format!("{display_path} is not a regular file"),
            issues: vec!["expected a regular file at ~/.config/orca/env".to_string()],
        };
    }

    let mut failures: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = meta.permissions().mode() & 0o777;
        if mode & 0o077 != 0 {
            warnings.push(format!(
                "permissions are {mode:04o} (group/other access enabled); run `chmod 600 {display_path}`"
            ));
        }
    }

    let file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(err) => {
            failures.push(format!(
                "failed to open env file: {}",
                sanitize_terminal_text(&err.to_string())
            ));
            let mut issues = failures;
            issues.extend(warnings);
            return DoctorCheckResult {
                name: "env_file".to_string(),
                status: DoctorStatus::Fail,
                summary: format!("{display_path} could not be read"),
                issues,
            };
        }
    };

    let reader = std::io::BufReader::new(file);
    for (idx, line_res) in std::io::BufRead::lines(reader).enumerate() {
        let line_num = idx + 1;
        let line = match line_res {
            Ok(l) => l,
            Err(_) => {
                failures.push(format!(
                    "line {line_num}: unreadable non-UTF-8 entry — expected plain KEY=value."
                ));
                continue;
            }
        };
        let trimmed = if idx == 0 {
            line.trim_start_matches('\u{feff}').trim()
        } else {
            line.trim()
        };
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        if let Some(after_export) = trimmed
            .strip_prefix("export ")
            .or_else(|| trimmed.strip_prefix("export\t"))
        {
            // Extract ONLY the variable name before '='; NEVER inspect or include any value.
            let raw_key = after_export
                .trim_start()
                .split_once('=')
                .map(|(k, _)| k.trim())
                .unwrap_or("");
            let var_name = sanitize_env_identifier(raw_key);
            failures.push(format!(
                "line {line_num} ({var_name}) starts with 'export' — systemd EnvironmentFile rejects 'export' lines and writes the raw line to journald; rewrite as plain KEY=value and rotate the exposed key."
            ));
            continue;
        }

        match trimmed.split_once('=') {
            None => {
                failures.push(format!(
                    "line {line_num}: malformed entry (missing '=') — expected plain KEY=value."
                ));
            }
            Some((raw_key, _value_never_logged)) => {
                if !is_valid_env_file_identifier(raw_key) {
                    failures.push(format!(
                        "line {line_num}: invalid environment variable name before '=' — expected plain KEY=value."
                    ));
                }
            }
        }
    }

    let (status, summary) = if !failures.is_empty() {
        (
            DoctorStatus::Fail,
            format!("{display_path} has {} syntax issue(s)", failures.len()),
        )
    } else if !warnings.is_empty() {
        (
            DoctorStatus::Warn,
            format!("{display_path} syntax ok, but permissions are too open"),
        )
    } else {
        (
            DoctorStatus::Pass,
            format!("{display_path} valid (plain KEY=value, mode 0600)"),
        )
    };

    let mut issues = failures;
    issues.extend(warnings);
    DoctorCheckResult {
        name: "env_file".to_string(),
        status,
        summary,
        issues,
    }
}

fn check_config_file(config_path: &Path, explicit_path: bool) -> DoctorCheckResult {
    let display_path = sanitize_terminal_text(&config_path.display().to_string());
    if !explicit_path && !config_path.exists() {
        return DoctorCheckResult {
            name: "config".to_string(),
            status: DoctorStatus::Info,
            summary: format!("{display_path} not present (using built-in defaults)"),
            issues: Vec::new(),
        };
    }

    match load_config_read_only(Some(config_path)) {
        Ok(cfg) => {
            let unknown_keys = std::fs::read_to_string(config_path)
                .map(|raw| find_unknown_config_keys(&raw))
                .unwrap_or_default();
            let mut issues: Vec<_> = unknown_keys
                .iter()
                .map(|key| {
                    format!(
                        "unknown config key '{}' (ignored, check for typos)",
                        sanitize_terminal_text(key)
                    )
                })
                .collect();
            if cfg.jobs.enabled {
                if !cfg.jobs.require_execute_approval {
                    issues.push("Voice requests can start background edits without review. Enable jobs.require_execute_approval to review them.".into());
                }
                match cfg.jobs.worker_sandbox {
                    orca::types::WorkerSandboxMode::Off => issues.push("Worker isolation is off. Edits and plans can run with your file permissions. Set jobs.worker_sandbox to 'bwrap' to require isolation.".into()),
                    orca::types::WorkerSandboxMode::Auto => issues.push("Auto mode can run plans directly if Bubblewrap is missing. Set jobs.worker_sandbox to 'bwrap' to require isolation.".into()),
                    orca::types::WorkerSandboxMode::Bwrap => {}
                }
            }
            if !issues.is_empty() {
                return DoctorCheckResult {
                    name: "config".to_string(),
                    status: DoctorStatus::Warn,
                    summary: format!(
                        "{display_path} valid with {} warning(s) (brain={} model={})",
                        issues.len(),
                        cfg.effective_brain_provider(),
                        sanitize_terminal_text(&cfg.effective_brain_model())
                    ),
                    issues,
                };
            }
            DoctorCheckResult {
                name: "config".to_string(),
                status: DoctorStatus::Pass,
                summary: format!(
                    "{display_path} valid (brain={} model={})",
                    cfg.effective_brain_provider(),
                    sanitize_terminal_text(&cfg.effective_brain_model())
                ),
                issues: Vec::new(),
            }
        }
        Err(err) => DoctorCheckResult {
            name: "config".to_string(),
            status: DoctorStatus::Fail,
            summary: format!("{display_path} failed validation"),
            issues: vec![sanitize_terminal_text(&err.to_string())],
        },
    }
}

fn parse_exec_session_harness(raw: &str) -> Result<HarnessKind, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "agy" => Ok(HarnessKind::Agy),
        "claude" => Ok(HarnessKind::Claude),
        "codex" => Ok(HarnessKind::Codex),
        other => Err(format!(
            "unknown harness '{}' (expected 'agy', 'claude', or 'codex')",
            sanitize_terminal_text(other)
        )),
    }
}

fn is_executable_file_path(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

const DISALLOWED_EXEC_SESSION_TARGETS: &[&str] = &[
    "sh", "bash", "dash", "zsh", "fish", "ksh", "csh", "tcsh", "ash", "mksh", "busybox", "env",
    "python", "python2", "python3", "pypy", "pypy3", "perl", "ruby", "lua", "awk", "gawk", "mawk",
    "nawk", "sed", "php", "node", "nodejs", "deno", "bun", "tclsh", "wish", "expect", "xargs",
    "find", "nohup", "timeout", "stdbuf", "nice", "ionice", "sudo", "su", "doas", "pkexec",
    "strace", "ltrace", "gdb",
];

fn is_disallowed_exec_session_target(canon_name: &str) -> bool {
    let lower = canon_name.to_ascii_lowercase();
    if DISALLOWED_EXEC_SESSION_TARGETS.contains(&lower.as_str()) {
        return true;
    }
    for prefix in [
        "python", "pypy", "perl", "ruby", "lua", "php", "node", "tclsh",
    ] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            if rest
                .as_bytes()
                .first()
                .is_some_and(|b| b.is_ascii_digit() || *b == b'.')
            {
                return true;
            }
        }
    }
    false
}

fn canonical_parent_dir(path: &Path) -> Option<PathBuf> {
    path.parent().and_then(|p| std::fs::canonicalize(p).ok())
}

fn validate_exec_session_binary_against(
    harness: HarnessKind,
    raw_bin: &str,
    allowed_bins: &[PathBuf],
) -> Result<PathBuf, String> {
    let trimmed = raw_bin.trim();
    if trimmed.is_empty() {
        return Err("missing harness executable path".to_string());
    }
    let path = Path::new(trimmed);
    if !path.is_absolute() {
        return Err(format!(
            "harness executable '{}' must be an absolute path",
            sanitize_terminal_text(trimmed)
        ));
    }
    if path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(format!(
            "harness executable '{}' cannot contain '..' segments",
            sanitize_terminal_text(trimmed)
        ));
    }
    let expected = harness.as_str();
    let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
        return Err(format!(
            "invalid harness executable path '{}'",
            sanitize_terminal_text(trimmed)
        ));
    };
    if file_name != expected {
        return Err(format!(
            "executable '{}' does not match expected harness binary '{}'",
            sanitize_terminal_text(file_name),
            expected
        ));
    }
    if !is_executable_file_path(path) {
        return Err(format!(
            "harness executable '{}' does not exist or is not executable",
            sanitize_terminal_text(trimmed)
        ));
    }
    let canon_path = std::fs::canonicalize(path).map_err(|_| {
        format!(
            "failed to resolve canonical path for harness executable '{}'",
            sanitize_terminal_text(trimmed)
        )
    })?;
    if let Some(canon_name) = canon_path.file_name().and_then(|n| n.to_str()) {
        if is_disallowed_exec_session_target(canon_name) {
            return Err(format!(
                "refusing to execute shell or interpreter '{}' for harness '{}'",
                sanitize_terminal_text(canon_name),
                expected
            ));
        }
    }

    let path_is_symlink =
        std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink());
    let path_canon_parent = canonical_parent_dir(path);

    let matches_resolved = allowed_bins.iter().any(|candidate| {
        if !candidate.is_absolute() || !is_executable_file_path(candidate) {
            return false;
        }
        if path == candidate.as_path() {
            return true;
        }
        let Ok(canon_candidate) = std::fs::canonicalize(candidate) else {
            return false;
        };
        if canon_path != canon_candidate {
            return false;
        }
        // Allow canonicalized matches only when residing in the same canonical directory
        // (e.g. `/bin/agy` vs `/usr/bin/agy` under usrmerge) or when `path` is the real
        // target executable rather than a symlink planted in an untrusted directory.
        !path_is_symlink
            || (path_canon_parent.is_some() && path_canon_parent == canonical_parent_dir(candidate))
    });
    if !matches_resolved {
        return Err(format!(
            "harness executable '{}' does not match a resolved '{}' installation",
            sanitize_terminal_text(trimmed),
            expected
        ));
    }

    Ok(path.to_path_buf())
}

fn validate_exec_session_binary(
    harness: HarnessKind,
    raw_bin: &str,
    _jobs: &JobsConfig,
) -> Result<PathBuf, String> {
    let allowed = resolve_allowed_harness_binaries(harness);
    validate_exec_session_binary_against(harness, raw_bin, &allowed)
}

/// Reads ONLY `target_key` from a plain `KEY=value` env file (`~/.config/orca/env`).
///
/// Strips optional matching surrounding single/double quotes, safely skips `export` lines and
/// comments, and NEVER logs or prints any value.
fn read_single_env_file_key(env_path: &Path, target_key: &str) -> Option<String> {
    if !orca::types::is_valid_env_var_name(target_key) {
        return None;
    }
    let file = std::fs::File::open(env_path).ok()?;
    if !file.metadata().ok()?.is_file() {
        return None;
    }
    let reader = std::io::BufReader::new(file);
    let mut found: Option<String> = None;
    for (idx, line_res) in std::io::BufRead::lines(reader).enumerate() {
        let Ok(line) = line_res else {
            continue;
        };
        let trimmed = if idx == 0 {
            line.trim_start_matches('\u{feff}').trim()
        } else {
            line.trim()
        };
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with("export ") || trimmed.starts_with("export\t") {
            continue;
        }
        let Some((raw_key, raw_val)) = trimmed.split_once('=') else {
            continue;
        };
        if raw_key.trim() != target_key {
            continue;
        }
        let val_trimmed = raw_val.trim();
        let unquoted = if val_trimmed.len() >= 2
            && ((val_trimmed.starts_with('"') && val_trimmed.ends_with('"'))
                || (val_trimmed.starts_with('\'') && val_trimmed.ends_with('\'')))
        {
            &val_trimmed[1..val_trimmed.len() - 1]
        } else {
            val_trimmed
        };
        if !unquoted.trim().is_empty() {
            found = Some(unquoted.to_string());
        }
    }
    found
}

fn build_exec_session_sandbox_config(cfg: &Config) -> SandboxConfig {
    let mut sandbox_cfg = SandboxConfig::from_jobs_config(&cfg.jobs);
    if let Some(env_var) = cfg.effective_brain_api_key_env() {
        if !sandbox_cfg.extra_scrub_env_vars.contains(&env_var) {
            sandbox_cfg.extra_scrub_env_vars.push(env_var);
        }
    }
    sandbox_cfg
}

fn non_empty_env_var(name: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(name)
        .filter(|v| !v.is_empty() && v.to_str().is_none_or(|s| !s.trim().is_empty()))
}

/// Scrubs ONLY Orca provider credentials, `ORCA_*`, dedicated `agy_gemini_api_key_env`, and
/// configured extra scrubbed variables (including custom `[brain].api_key_env`) while preserving
/// interactive user terminal environment (`SSH_AUTH_SOCK`, `GH_TOKEN`, `GITHUB_TOKEN`, `AWS_*`,
/// `WAYLAND_DISPLAY`, `XDG_*`, etc.).
///
/// Strictly when the user's `[jobs]` config explicitly opts into passing a key to `harness`,
/// passes ONLY that single key (preserving an already-present ambient value, else loading it
/// strictly in memory from `env_file_path` via `Command::env` without ever logging secrets).
fn configure_exec_session_command_env(
    cmd: &mut std::process::Command,
    harness: HarnessKind,
    sandbox_cfg: &SandboxConfig,
    env_file_path: &Path,
) {
    let opted_in_key: Option<(&str, &str)> = match harness {
        HarnessKind::Agy => {
            if let Some(dedicated) = sandbox_cfg.validated_agy_gemini_api_key_env() {
                Some(("GEMINI_API_KEY", dedicated))
            } else if sandbox_cfg.agy_pass_gemini_api_key {
                Some(("GEMINI_API_KEY", "GEMINI_API_KEY"))
            } else {
                None
            }
        }
        HarnessKind::Claude => sandbox_cfg
            .claude_pass_anthropic_api_key
            .then_some(("ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY")),
        HarnessKind::Codex => sandbox_cfg
            .codex_pass_openai_api_key
            .then_some(("OPENAI_API_KEY", "OPENAI_API_KEY")),
    };

    // Capture any already-set ambient value for the opted-in key BEFORE scrubbing.
    let ambient_opted_in_val =
        opted_in_key.and_then(|(_, source_key)| non_empty_env_var(source_key));

    orca::proc::scrub_orca_env_std(cmd);
    if let Some(dedicated) = sandbox_cfg.validated_agy_gemini_api_key_env() {
        cmd.env_remove(dedicated);
    }
    for var_name in &sandbox_cfg.extra_scrub_env_vars {
        if orca::types::is_valid_env_var_name(var_name) {
            cmd.env_remove(var_name);
        }
    }

    if let Some((child_key, source_key)) = opted_in_key {
        if let Some(val) = ambient_opted_in_val {
            cmd.env(child_key, val);
        } else if let Some(val) = read_single_env_file_key(env_file_path, source_key) {
            cmd.env(child_key, val);
        }
    }
}

fn pause_before_close(harness_label: &str, detail: &str) {
    let _ = std::io::Write::flush(&mut std::io::stdout());
    let clean_harness = sanitize_terminal_text(harness_label.trim());
    let label = if clean_harness.is_empty() {
        "harness"
    } else {
        clean_harness.as_str()
    };
    let clean_detail = sanitize_terminal_text(detail);
    eprint!("\n[orca] {label} session failed ({clean_detail}). Press Enter to close...");
    let _ = std::io::Write::flush(&mut std::io::stderr());
    let mut line = String::new();
    let stdin = std::io::stdin();
    let _ = std::io::BufRead::read_line(&mut stdin.lock(), &mut line);
}

fn run_exec_session(
    harness_raw: &str,
    command: &[String],
    config_override: Option<&Path>,
) -> ExitCode {
    let harness_kind = match parse_exec_session_harness(harness_raw) {
        Ok(k) => k,
        Err(err) => {
            eprintln!("error: {err}");
            pause_before_close(harness_raw, &err);
            return ExitCode::FAILURE;
        }
    };
    let harness_name = harness_kind.as_str();
    let Some(raw_bin) = command.first() else {
        let err = "missing harness command";
        eprintln!("error: {err}");
        pause_before_close(harness_name, err);
        return ExitCode::FAILURE;
    };

    // A malformed configuration must not silently drop the file masks or
    // sandbox policy on an interactive resume. Missing default config is OK.
    let cfg = match load_config_read_only(config_override) {
        Ok(c) => c,
        Err(err) => {
            let msg = format!("failed to load config: {err}");
            eprintln!("error: {msg}");
            pause_before_close(harness_name, &msg);
            return ExitCode::FAILURE;
        }
    };
    let sandbox_cfg = build_exec_session_sandbox_config(&cfg);
    if let Err(err) = sandbox_cfg.validate() {
        let msg = format!("invalid sandbox config: {err}");
        eprintln!("error: {msg}");
        pause_before_close(harness_name, &msg);
        return ExitCode::FAILURE;
    }

    let bin_path = match validate_exec_session_binary(harness_kind, raw_bin, &cfg.jobs) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("error: {err}");
            pause_before_close(harness_name, &err);
            return ExitCode::FAILURE;
        }
    };

    let mut cmd = orca::proc::std_command(&bin_path);
    cmd.args(&command[1..])
        .stdin(std::process::Stdio::inherit())
        .stdout(std::process::Stdio::inherit())
        .stderr(std::process::Stdio::inherit());
    configure_exec_session_command_env(
        &mut cmd,
        harness_kind,
        &sandbox_cfg,
        &default_orca_env_path(),
    );

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            pause_before_close(harness_name, &format!("failed to start: {err}"));
            return ExitCode::FAILURE;
        }
    };

    let status = match child.wait() {
        Ok(s) => s,
        Err(err) => {
            pause_before_close(harness_name, &format!("failed waiting for process: {err}"));
            return ExitCode::FAILURE;
        }
    };

    if !status.success() {
        pause_before_close(harness_name, &format!("exited with {status}"));
        return status
            .code()
            .and_then(|c| u8::try_from(c).ok())
            .map(ExitCode::from)
            .unwrap_or(ExitCode::FAILURE);
    }

    ExitCode::SUCCESS
}

fn check_bwrap_sandbox() -> DoctorCheckResult {
    check_bwrap_sandbox_with_overlay_probe(None, bwrap_supports_tmp_overlay)
}

fn check_bwrap_sandbox_with_overlay_probe(
    explicit: Option<&Path>,
    supports_tmp_overlay: impl FnOnce() -> bool,
) -> DoctorCheckResult {
    let Some(bin) = resolve_bwrap_bin(explicit) else {
        return DoctorCheckResult {
            name: "bwrap".to_string(),
            status: DoctorStatus::Warn,
            summary: "Bubblewrap (bwrap) is missing. The default policy blocks delegated jobs."
                .to_string(),
            issues: vec!["Install Bubblewrap 0.9 or later for worker isolation.".to_string()],
        };
    };
    let display_bin = sanitize_terminal_text(&bin.display().to_string());
    if !probe_bwrap_binary(&bin) {
        return DoctorCheckResult {
            name: "bwrap".to_string(),
            status: DoctorStatus::Warn,
            summary: format!("{display_bin} found, but unprivileged namespace probe failed"),
            issues: vec![
                "Unprivileged namespaces are unavailable. Check the host namespace policy before using delegated jobs.".to_string(),
            ],
        };
    }
    if supports_tmp_overlay() {
        DoctorCheckResult {
            name: "bwrap".to_string(),
            status: DoctorStatus::Pass,
            summary: format!(
                "{display_bin} available (unprivileged namespaces & --tmp-overlay ok)"
            ),
            issues: Vec::new(),
        }
    } else {
        DoctorCheckResult {
            name: "bwrap".to_string(),
            status: DoctorStatus::Warn,
            summary: format!("{display_bin} found, but lacks --tmp-overlay (bubblewrap < 0.9)"),
            issues: vec![
                "Execute-mode jobs require bubblewrap >= 0.9. Plan mode can still use read-only config overlays.".to_string(),
            ],
        }
    }
}

fn check_pasta_loopback(explicit: Option<&Path>) -> DoctorCheckResult {
    let Some(bin) = resolve_pasta_bin(explicit) else {
        return DoctorCheckResult {
            name: "pasta".to_string(),
            status: DoctorStatus::Warn,
            summary: "pasta not found — bwrap workers will share host loopback (127.0.0.1 / ::1)"
                .to_string(),
            issues: vec![
                "install `passt` (`/usr/bin/pasta`) to isolate host loopback ports from delegated workers"
                    .to_string(),
            ],
        };
    };
    let display_bin = sanitize_terminal_text(&bin.display().to_string());
    if probe_pasta_binary(&bin) {
        DoctorCheckResult {
            name: "pasta".to_string(),
            status: DoctorStatus::Pass,
            summary: format!("{display_bin} available (loopback network isolation ok)"),
            issues: Vec::new(),
        }
    } else {
        DoctorCheckResult {
            name: "pasta".to_string(),
            status: DoctorStatus::Warn,
            summary: format!(
                "{display_bin} found, but unprivileged network namespace probe failed"
            ),
            issues: vec![
                "bwrap workers will fall back to the shared host network namespace (host loopback remains reachable)"
                    .to_string(),
            ],
        }
    }
}

fn build_doctor_report(checks: Vec<DoctorCheckResult>) -> DoctorReport {
    let ok = checks.iter().all(|c| c.status != DoctorStatus::Fail);
    DoctorReport { ok, checks }
}

fn run_doctor(config_path: &Path, explicit_config: bool, env_path: &Path) -> DoctorReport {
    let checks = vec![
        check_config_file(config_path, explicit_config),
        check_orca_env_file(env_path),
        check_bwrap_sandbox(),
        check_pasta_loopback(None),
    ];
    build_doctor_report(checks)
}

fn format_doctor_report(report: &DoctorReport) -> String {
    let mut out = String::from("Orca Doctor\n");
    for check in &report.checks {
        out.push_str(&format!(
            "[{}] {}: {}\n",
            check.status.tag(),
            check.name,
            check.summary
        ));
        for issue in &check.issues {
            out.push_str(&format!("  - {issue}\n"));
        }
    }
    out
}

fn handle_doctor(config_arg: Option<&Path>, as_json: bool) -> ExitCode {
    let env_config = std::env::var_os("ORCA_CONFIG")
        .filter(|v| !v.is_empty())
        .map(|v| expand_tilde(Path::new(&v)));
    let explicit_config = config_arg.is_some() || env_config.is_some();
    let active_config_path = config_arg
        .map(expand_tilde)
        .or(env_config)
        .unwrap_or_else(default_config_path);
    let env_path = default_orca_env_path();

    let report = run_doctor(&active_config_path, explicit_config, &env_path);
    print_doctor(report, as_json)
}

fn print_doctor(report: DoctorReport, as_json: bool) -> ExitCode {
    if as_json {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => println!("{s}"),
            Err(err) => {
                eprintln!("error: failed to format JSON: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        print!("{}", format_doctor_report(&report));
    }

    if report.ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn handle_audio_aec_status(cfg: &Config, print_config: bool, as_json: bool) -> ExitCode {
    if print_config && !as_json {
        print!("{PIPEWIRE_AEC_SNIPPET}");
        return ExitCode::SUCCESS;
    }

    let wake_model =
        (!cfg.wake.wake_model.trim().is_empty()).then_some(cfg.wake.wake_model.as_str());
    let report = inspect_aec_readiness(
        cfg.audio.capture_target.as_deref(),
        &cfg.wake.models_dir,
        wake_model,
    );

    if as_json {
        let mut value = match serde_json::to_value(&report) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("error: failed to serialize AEC readiness report: {err}");
                return ExitCode::FAILURE;
            }
        };
        if print_config {
            if let Some(obj) = value.as_object_mut() {
                obj.insert(
                    "config_snippet".to_string(),
                    serde_json::Value::String(PIPEWIRE_AEC_SNIPPET.to_string()),
                );
            }
        }
        match serde_json::to_string_pretty(&value) {
            Ok(s) => println!("{s}"),
            Err(err) => {
                eprintln!("error: failed to format JSON: {err}");
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    print_aec_readiness(&report);
    ExitCode::SUCCESS
}

async fn run_systemctl_user(args: &[&str]) -> Result<(), String> {
    let output = tokio::process::Command::new("systemctl")
        .arg("--user")
        .args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .output()
        .await
        .map_err(|e| format!("failed to run systemctl --user {}: {e}", args.join(" ")))?;
    if output.status.success() {
        Ok(())
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        if stderr.is_empty() {
            Err(format!(
                "systemctl --user {} exited with status {:?}",
                args.join(" "),
                output.status.code()
            ))
        } else {
            Err(stderr)
        }
    }
}

async fn is_orcad_service_active() -> bool {
    tokio::process::Command::new("systemctl")
        .args(["--user", "is-active", "--quiet", "orcad.service"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true)
        .status()
        .await
        .is_ok_and(|s| s.success())
}

async fn restart_orcad_if_active() -> (bool, Option<String>) {
    if is_orcad_service_active().await {
        match run_systemctl_user(&["restart", "orcad.service"]).await {
            Ok(()) => (true, None),
            Err(err) => (false, Some(err)),
        }
    } else {
        (false, None)
    }
}

async fn handle_audio_aec_enable(active_config_path: &std::path::Path, as_json: bool) -> ExitCode {
    let pre_info = run_pactl_stdout(&["info"], Duration::from_secs(2));
    let pre_sources = run_pactl_stdout(&["list", "short", "sources"], Duration::from_secs(2))
        .map(|s| parse_pactl_short_sources(&s))
        .unwrap_or_default();
    let (pre_sink, _) = pre_info
        .as_deref()
        .map(parse_pactl_info)
        .unwrap_or((None, None));
    let had_asahi_convolver = detect_asahi_convolver(pre_sink.as_deref(), &pre_sources);

    let config_dir = default_xdg_config_dir();
    let enabled = match enable_pipewire_aec(&config_dir, active_config_path) {
        Ok(res) => res,
        Err(err) => {
            eprintln!("error: failed to enable PipeWire AEC: {err}");
            return ExitCode::FAILURE;
        }
    };

    if let Err(err) = run_systemctl_user(&["restart", "pipewire.service"]).await {
        eprintln!("error: failed to restart pipewire.service: {err}");
        return ExitCode::FAILURE;
    }

    // Poll up to 3s for `orca_aec_source` to register in PipeWire.
    let mut aec_source_live = false;
    let mut default_sink: Option<String> = None;
    let mut asahi_convolver_intact = !had_asahi_convolver;
    for _ in 0..15 {
        tokio::time::sleep(Duration::from_millis(200)).await;
        let sources_out = run_pactl_stdout(&["list", "short", "sources"], Duration::from_secs(1));
        let sources = sources_out
            .as_deref()
            .map(parse_pactl_short_sources)
            .unwrap_or_default();
        if sources
            .iter()
            .any(|s| s.eq_ignore_ascii_case(ORCA_AEC_SOURCE_NODE))
        {
            aec_source_live = true;
            let info_out = run_pactl_stdout(&["info"], Duration::from_secs(1));
            let (sink, _) = info_out
                .as_deref()
                .map(parse_pactl_info)
                .unwrap_or((None, None));
            asahi_convolver_intact =
                !had_asahi_convolver || detect_asahi_convolver(sink.as_deref(), &sources);
            default_sink = sink;
            break;
        }
    }

    if !aec_source_live {
        let info_out = run_pactl_stdout(&["info"], Duration::from_secs(1));
        let (sink, _) = info_out
            .as_deref()
            .map(parse_pactl_info)
            .unwrap_or((None, None));
        default_sink = sink;
    }

    let (orcad_restarted, orcad_note) = if aec_source_live && asahi_convolver_intact {
        restart_orcad_if_active().await
    } else {
        (
            false,
            Some(
                "skipped restarting orcad.service because AEC verification did not pass"
                    .to_string(),
            ),
        )
    };

    if as_json {
        let payload = serde_json::json!({
            "ok": aec_source_live && asahi_convolver_intact,
            "pipewire_config_path": enabled.pipewire_config_path,
            "orca_config_path": enabled.orca_config_path,
            "backup_config_path": enabled.backup_config_path,
            "capture_target": enabled.capture_target,
            "aec_source_live": aec_source_live,
            "default_sink": default_sink,
            "asahi_convolver_detected_before": had_asahi_convolver,
            "asahi_convolver_intact": asahi_convolver_intact,
            "orcad_restarted": orcad_restarted,
            "orcad_note": orcad_note,
        });
        match serde_json::to_string_pretty(&payload) {
            Ok(s) => println!("{s}"),
            Err(err) => {
                eprintln!("error: failed to serialize JSON: {err}");
                return ExitCode::FAILURE;
            }
        }
        return if aec_source_live && asahi_convolver_intact {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }

    println!("Enabled PipeWire WebRTC AEC:");
    println!(
        "  pipewire config: {}",
        enabled.pipewire_config_path.display()
    );
    println!(
        "  orca config:     {} ([audio] capture_target = \"{}\")",
        enabled.orca_config_path.display(),
        enabled.capture_target
    );
    if let Some(ref bak) = enabled.backup_config_path {
        println!("  config backup:   {}", bak.display());
    }
    println!(
        "  orca_aec_source: {}",
        if aec_source_live {
            "active"
        } else {
            "NOT DETECTED after 3s"
        }
    );
    println!(
        "  default_sink:    {}",
        default_sink.as_deref().unwrap_or("(unavailable)")
    );
    if had_asahi_convolver {
        println!(
            "  j316-convolver:  {}",
            if asahi_convolver_intact {
                "preserved (default sink intact)"
            } else {
                "WARNING: default sink changed — run `orca-ctl audio aec-disable` to roll back!"
            }
        );
    }
    if orcad_restarted {
        println!("  orcad.service:   restarted");
    } else if let Some(note) = orcad_note {
        println!("  orcad.service:   restart failed ({note}); run `systemctl --user restart orcad.service`");
    } else {
        println!("  next step:       restart `orcad` (`systemctl --user restart orcad.service`) to pick up the new capture_target.");
    }

    if aec_source_live && asahi_convolver_intact {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

async fn handle_audio_aec_disable(active_config_path: &std::path::Path, as_json: bool) -> ExitCode {
    let config_dir = default_xdg_config_dir();
    let disabled = match disable_pipewire_aec(&config_dir, active_config_path) {
        Ok(res) => res,
        Err(err) => {
            eprintln!("error: failed to disable PipeWire AEC: {err}");
            return ExitCode::FAILURE;
        }
    };

    if let Err(err) = run_systemctl_user(&["restart", "pipewire.service"]).await {
        eprintln!("error: failed to restart pipewire.service: {err}");
        return ExitCode::FAILURE;
    }

    // Brief poll (up to 2s) confirming `orca_aec_source` is gone and PipeWire is back up.
    let mut aec_source_still_present = false;
    let mut default_sink: Option<String> = None;
    for _ in 0..10 {
        tokio::time::sleep(Duration::from_millis(200)).await;
        if let Some(sources_out) =
            run_pactl_stdout(&["list", "short", "sources"], Duration::from_secs(1))
        {
            let sources = parse_pactl_short_sources(&sources_out);
            aec_source_still_present = sources
                .iter()
                .any(|s| s.eq_ignore_ascii_case(ORCA_AEC_SOURCE_NODE));
            if let Some(info_out) = run_pactl_stdout(&["info"], Duration::from_secs(1)) {
                default_sink = parse_pactl_info(&info_out).0;
            }
            if !aec_source_still_present {
                break;
            }
        }
    }

    let (orcad_restarted, orcad_note) = if !aec_source_still_present {
        restart_orcad_if_active().await
    } else {
        (
            false,
            Some(
                "skipped restarting orcad.service because orca_aec_source is still present"
                    .to_string(),
            ),
        )
    };

    if as_json {
        let payload = serde_json::json!({
            "ok": !aec_source_still_present,
            "pipewire_config_path": disabled.pipewire_config_path,
            "removed_pipewire_config": disabled.removed_pipewire_config,
            "orca_config_path": disabled.orca_config_path,
            "updated_orca_config": disabled.updated_orca_config,
            "aec_source_removed": !aec_source_still_present,
            "default_sink": default_sink,
            "orcad_restarted": orcad_restarted,
            "orcad_note": orcad_note,
        });
        match serde_json::to_string_pretty(&payload) {
            Ok(s) => println!("{s}"),
            Err(err) => {
                eprintln!("error: failed to serialize JSON: {err}");
                return ExitCode::FAILURE;
            }
        }
        return if !aec_source_still_present {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }

    println!("Disabled PipeWire WebRTC AEC (rolled back):");
    println!(
        "  60-orca-aec.conf: {} ({})",
        if disabled.removed_pipewire_config {
            "removed"
        } else {
            "already absent"
        },
        disabled.pipewire_config_path.display()
    );
    println!(
        "  orca config:      {} ({})",
        if disabled.updated_orca_config {
            "cleared capture_target = \"orca_aec_source\""
        } else {
            "unchanged"
        },
        disabled.orca_config_path.display()
    );
    println!(
        "  orca_aec_source:  {}",
        if aec_source_still_present {
            "still present"
        } else {
            "removed"
        }
    );
    println!(
        "  default_sink:     {}",
        default_sink.as_deref().unwrap_or("(unavailable)")
    );
    if orcad_restarted {
        println!("  orcad.service:    restarted");
    } else if let Some(note) = orcad_note {
        println!("  orcad.service:    restart failed ({note}); run `systemctl --user restart orcad.service`");
    }

    if !aec_source_still_present {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

async fn handle_audio_download_vad(cfg: &Config, as_json: bool) -> ExitCode {
    match orca::wake::download_silero_vad(&cfg.wake.models_dir, &cfg.wake.ort_dylib_path).await {
        Ok(path) => {
            if as_json {
                let payload = serde_json::json!({
                    "ok": true,
                    "path": path,
                    "verified": true,
                });
                match serde_json::to_string_pretty(&payload) {
                    Ok(s) => println!("{s}"),
                    Err(err) => {
                        eprintln!("error: failed to format JSON: {err}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                println!(
                    "Downloaded and verified Silero VAD ONNX model (0600): {}",
                    path.display()
                );
                println!("Restart `orcad` (`systemctl --user restart orcad.service`) if it was already running.");
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: failed to download/verify silero_vad.onnx: {err}");
            ExitCode::FAILURE
        }
    }
}

fn print_aec_readiness(r: &AecReadinessReport) {
    let ok = |b: bool| if b { "ok" } else { "missing" };
    println!("PipeWire AEC & Wake-Word Readiness (read-only):");
    println!(
        "  ready_for_aec_capture: {}   ready_for_wake_word: {}",
        r.ready_for_aec_capture, r.ready_for_wake_word
    );
    println!("\nPipeWire Libraries:");
    println!(
        "  libpipewire-module-echo-cancel.so: {}",
        ok(r.echo_cancel_module_installed)
    );
    println!(
        "  libspa-aec-webrtc.so:              {}",
        ok(r.webrtc_aec_spa_installed)
    );
    println!("\nAsahi DSP & Opt-in Config:");
    println!(
        "  asahi j316-convolver detected:     {}",
        if r.asahi_convolver_detected {
            "yes (preserved via monitor.mode = true + node.passive = true)"
        } else {
            "no (snippet still uses non-destructive monitor.mode = true)"
        }
    );
    println!(
        "  60-orca-aec.conf:                  {} ({})",
        if r.opt_in_config_present {
            "present"
        } else {
            "not installed"
        },
        r.opt_in_config_path.display()
    );
    println!(
        "\nLive PipeWire Sources (pactl available={}):",
        r.pactl_available
    );
    println!(
        "  default_sink:                      {}",
        r.default_sink.as_deref().unwrap_or("(unavailable)")
    );
    println!(
        "  default_source:                    {}",
        r.default_source.as_deref().unwrap_or("(unavailable)")
    );
    println!(
        "  live AEC source active:            {}{}",
        r.aec_source_active,
        if r.detected_aec_sources.is_empty() {
            String::new()
        } else {
            format!(" ({})", r.detected_aec_sources.join(", "))
        }
    );
    println!(
        "  [audio] capture_target:            {} (uses_aec={})",
        r.configured_capture_target.as_deref().unwrap_or("(unset)"),
        r.capture_target_uses_aec
    );
    println!(
        "\nWake ONNX Models ({}):",
        r.wake_models.models_dir.display()
    );
    println!(
        "  silero_vad.onnx:                   {}",
        ok(r.wake_models.silero_vad_present)
    );
    println!(
        "  melspectrogram.onnx:               {}",
        ok(r.wake_models.melspectrogram_present)
    );
    println!(
        "  embedding_model.onnx:              {}",
        ok(r.wake_models.embedding_model_present)
    );
    println!(
        "  {:<34} {}",
        format!("{}:", r.wake_models.wake_model_name),
        ok(r.wake_models.wake_model_present)
    );
    if !r.next_steps.is_empty() {
        println!("\nNext Steps:");
        for (idx, step) in r.next_steps.iter().enumerate() {
            println!("  {}. {step}", idx + 1);
        }
    } else {
        println!("\nAll PipeWire AEC and wake-word readiness checks passed.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_followup_args_handles_explicit_implicit_and_omitted_job_id() {
        assert_eq!(
            parse_followup_args(Some("abc12345"), &["check".into(), "logs".into()]),
            (Some("abc12345".to_string()), "check logs".to_string())
        );
        assert_eq!(
            parse_followup_args(None, &["3f1a2b4c".into(), "skip".into(), "UI".into()]),
            (Some("3f1a2b4c".to_string()), "skip UI".to_string())
        );
        assert_eq!(
            parse_followup_args(
                None,
                &[
                    "3f1a2b4c-1111-4222-8333-444455556666".into(),
                    "summarize".into(),
                ]
            ),
            (
                Some("3f1a2b4c-1111-4222-8333-444455556666".to_string()),
                "summarize".to_string()
            )
        );
        assert_eq!(
            parse_followup_args(None, &["skip".into(), "UI".into(), "tests".into()]),
            (None, "skip UI tests".to_string())
        );
        assert_eq!(
            parse_followup_args(None, &["please".into(), "explain".into(), "more".into()]),
            (None, "please explain more".to_string())
        );
        // Hyphenated or numeric non-hex tokens MUST NOT be misclassified as job IDs.
        assert_eq!(
            parse_followup_args(None, &["re-run".into(), "the".into(), "tests".into()]),
            (None, "re-run the tests".to_string())
        );
        assert_eq!(
            parse_followup_args(None, &["x86_64".into(), "build".into(), "failed".into()]),
            (None, "x86_64 build failed".to_string())
        );
        assert_eq!(
            parse_followup_args(None, &["utf-8".into(), "encoding".into(), "check".into()]),
            (None, "utf-8 encoding check".to_string())
        );
        assert_eq!(
            parse_followup_args(None, &["facade".into(), "pattern".into()]),
            (None, "facade pattern".to_string())
        );
    }

    #[test]
    fn offline_fallback_uses_open_without_recovery_and_preserves_running_jobs() {
        let dir = std::env::temp_dir().join(format!("orca-ctl-offline-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("ledger.db");

        // Initialize schema via JobManager, then insert a live `running` row directly.
        let _ = JobManager::open_without_recovery(&db_path, JobsConfig::default()).unwrap();
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute(
            r#"
            INSERT INTO jobs (
                id, harness, conversation_id, title, goal, workdir, mode, effort,
                status, current_step, steps_json, summary, full_response, error_text,
                created_at_utc, started_at_utc, finished_at_utc, duration_ms
            ) VALUES (
                '11112222-3333-4444-8555-666677778888', 'agy', NULL, 'Live task',
                'Live goal', '/home/orca/Work/orca', 'plan', 'low',
                'running', 'Reading files', '[]', NULL, NULL, NULL,
                '2026-11-28T19:00:00Z', '2026-11-28T19:00:01Z', NULL, NULL
            )
            "#,
            [],
        )
        .unwrap();
        drop(conn);

        // Offline JobList MUST return the running job intact (NEVER mark it failed!).
        let cfg_path = dir.join("cfg").join("config.toml");
        let resp = offline_ledger_fallback(
            &db_path,
            &cfg_path,
            &JobsConfig::default(),
            &IpcRequest::JobList { limit: 10 },
        )
        .unwrap()
        .unwrap();
        match resp {
            IpcResponse::Jobs { active, recent } => {
                assert_eq!(active.len(), 1);
                assert_eq!(active[0].status, orca::types::JobStatus::Running);
                assert!(recent.is_empty());
            }
            other => panic!("expected Jobs response, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_parses_export_dataset_defaults_and_all_flags() {
        let default_cli = Cli::try_parse_from(["orca-ctl", "export-dataset"]).unwrap();
        match default_cli.command {
            Command::ExportDataset {
                out,
                format,
                since_days,
                only_with_decisions,
                exclude_errors,
            } => {
                assert_eq!(out, PathBuf::from("training.jsonl"));
                assert_eq!(format, ExportFormatArg::Training);
                assert_eq!(since_days, None);
                assert!(!only_with_decisions);
                assert!(!exclude_errors);
            }
            other => panic!("expected ExportDataset, got {other:?}"),
        }

        let full_cli = Cli::try_parse_from([
            "orca-ctl",
            "export-dataset",
            "--out",
            "/tmp/custom.jsonl",
            "--format",
            "raw",
            "--since-days",
            "14",
            "--only-with-decisions",
            "--exclude-errors",
        ])
        .unwrap();
        match full_cli.command {
            Command::ExportDataset {
                out,
                format,
                since_days,
                only_with_decisions,
                exclude_errors,
            } => {
                assert_eq!(out, PathBuf::from("/tmp/custom.jsonl"));
                assert_eq!(format, ExportFormatArg::Raw);
                assert_eq!(since_days, Some(14));
                assert!(only_with_decisions);
                assert!(exclude_errors);
            }
            other => panic!("expected ExportDataset, got {other:?}"),
        }

        // Legacy visible alias `export-jsonl` stays supported.
        let alias_cli =
            Cli::try_parse_from(["orca-ctl", "export-jsonl", "--out", "/tmp/legacy.jsonl"])
                .unwrap();
        assert!(matches!(
            alias_cli.command,
            Command::ExportDataset {
                format: ExportFormatArg::Training,
                ..
            }
        ));
    }

    #[test]
    fn ipc_export_dataset_and_exported_serde_roundtrip_and_backward_compat() {
        // Full request round-trip
        let req = IpcRequest::ExportDataset {
            out_path: PathBuf::from("/tmp/orca-train.jsonl"),
            format: ExportFormat::Training,
            since_days: Some(7),
            only_with_decisions: true,
            exclude_errors: true,
        };
        let req_json = serde_json::to_string(&req).unwrap();
        let req_back: IpcRequest = serde_json::from_str(&req_json).unwrap();
        assert_eq!(req, req_back);

        // Legacy request JSON without new optional fields deserializes cleanly to Training defaults.
        let legacy_req: IpcRequest =
            serde_json::from_str(r#"{"cmd":"export_dataset","out_path":"/tmp/old.jsonl"}"#)
                .unwrap();
        assert_eq!(
            legacy_req,
            IpcRequest::ExportDataset {
                out_path: PathBuf::from("/tmp/old.jsonl"),
                format: ExportFormat::Training,
                since_days: None,
                only_with_decisions: false,
                exclude_errors: false,
            }
        );

        // Full response round-trip
        let resp = IpcResponse::Exported {
            path: PathBuf::from("/tmp/orca-train.jsonl"),
            count: 42,
            rows_skipped: 3,
            redactions_applied: 9,
            format: ExportFormat::Training,
        };
        let resp_json = serde_json::to_string(&resp).unwrap();
        let resp_back: IpcResponse = serde_json::from_str(&resp_json).unwrap();
        match resp_back {
            IpcResponse::Exported {
                path,
                count,
                rows_skipped,
                redactions_applied,
                format,
            } => {
                assert_eq!(path, PathBuf::from("/tmp/orca-train.jsonl"));
                assert_eq!(count, 42);
                assert_eq!(rows_skipped, 3);
                assert_eq!(redactions_applied, 9);
                assert_eq!(format, ExportFormat::Training);
            }
            other => panic!("expected Exported, got {other:?}"),
        }

        // Legacy response JSON without new fields deserializes cleanly.
        let legacy_resp: IpcResponse =
            serde_json::from_str(r#"{"kind":"exported","path":"/tmp/old.jsonl","count":5}"#)
                .unwrap();
        match legacy_resp {
            IpcResponse::Exported {
                path,
                count,
                rows_skipped,
                redactions_applied,
                format,
            } => {
                assert_eq!(path, PathBuf::from("/tmp/old.jsonl"));
                assert_eq!(count, 5);
                assert_eq!(rows_skipped, 0);
                assert_eq!(redactions_applied, 0);
                assert_eq!(format, ExportFormat::Training);
            }
            other => panic!("expected Exported, got {other:?}"),
        }
    }

    #[test]
    fn cli_parses_audio_aec_status_with_print_config_and_json() {
        let cli = Cli::try_parse_from([
            "orca-ctl",
            "audio",
            "aec-status",
            "--print-config",
            "--json",
        ])
        .unwrap();
        assert!(cli.json);
        assert!(matches!(
            cli.command,
            Command::Audio {
                command: AudioCommand::AecStatus { print_config: true }
            }
        ));

        let plain = Cli::try_parse_from(["orca-ctl", "audio", "aec-status"]).unwrap();
        assert!(!plain.json);
        assert!(matches!(
            plain.command,
            Command::Audio {
                command: AudioCommand::AecStatus {
                    print_config: false
                }
            }
        ));
    }

    #[test]
    fn cli_parses_duplex_and_audio_aec_and_vad_subcommands() {
        for (arg, expected) in [
            ("status", DuplexArg::Status),
            ("on", DuplexArg::On),
            ("off", DuplexArg::Off),
            ("toggle", DuplexArg::Toggle),
        ] {
            let parsed = Cli::try_parse_from(["orca-ctl", "duplex", arg, "--json"]).unwrap();
            assert!(parsed.json);
            assert!(matches!(
                parsed.command,
                Command::Duplex { action } if action == expected
            ));
        }

        let en = Cli::try_parse_from(["orca-ctl", "audio", "aec-enable"]).unwrap();
        assert!(matches!(
            en.command,
            Command::Audio {
                command: AudioCommand::AecEnable
            }
        ));

        let dis = Cli::try_parse_from(["orca-ctl", "audio", "aec-disable", "--json"]).unwrap();
        assert!(dis.json);
        assert!(matches!(
            dis.command,
            Command::Audio {
                command: AudioCommand::AecDisable
            }
        ));

        let dl = Cli::try_parse_from(["orca-ctl", "audio", "download-vad"]).unwrap();
        assert!(matches!(
            dl.command,
            Command::Audio {
                command: AudioCommand::DownloadVad
            }
        ));
    }

    #[test]
    fn offline_fallback_export_dataset_exports_scrubbed_schema_v1() {
        let dir = std::env::temp_dir().join(format!("orca-ctl-exp-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("ledger.db");
        let out_path = dir.join("dataset.jsonl");

        let ledger = Ledger::open(&db_path).unwrap();
        ledger
            .insert_turn(&TurnRecord {
                id: uuid::Uuid::new_v4().to_string(),
                ts_utc: chrono::Utc::now().to_rfc3339(),
                session_id: "sess-abc".to_string(),
                trigger_mode: orca::types::TriggerMode::CliText,
                wake_score: None,
                transcript_raw: "email me at alice@example.com about /home/orca/secret".to_string(),
                audio_duration_ms: None,
                active_window_class: Some("foot".to_string()),
                active_window_title: Some("PRIVATE WINDOW TITLE".to_string()),
                active_workspace: Some(2),
                open_apps: vec!["foot".to_string()],
                route: orca::types::RouteKind::T0Fixed,
                matched_rule: Some("test_rule".to_string()),
                model_id: None,
                thinking_level: None,
                prompt_tokens: None,
                completion_tokens: None,
                tool_calls: Vec::new(),
                reply_text: Some("ok".to_string()),
                error_text: None,
                latency_asr_ms: None,
                latency_route_ms: Some(1),
                latency_exec_ms: Some(1),
                latency_ttfa_ms: None,
                latency_total_ms: Some(2),
                barge_in_interrupted: false,
                user_feedback: None,
                correction_note: None,
                thread_id: None,
                discourse_mode: None,
                decision_json: None,
                decision_ms: None,
            })
            .unwrap();
        drop(ledger);

        let cfg_path = dir.join("cfg").join("config.toml");
        let resp = offline_ledger_fallback(
            &db_path,
            &cfg_path,
            &JobsConfig::default(),
            &IpcRequest::ExportDataset {
                out_path: out_path.clone(),
                format: ExportFormat::Training,
                since_days: None,
                only_with_decisions: false,
                exclude_errors: true,
            },
        )
        .unwrap()
        .unwrap();

        match resp {
            IpcResponse::Exported {
                path,
                count,
                rows_skipped,
                redactions_applied,
                format,
            } => {
                assert_eq!(path.file_name(), out_path.file_name());
                assert_eq!(count, 1);
                assert_eq!(rows_skipped, 0);
                assert!(redactions_applied >= 2);
                assert_eq!(format, ExportFormat::Training);
            }
            other => panic!("expected Exported, got {other:?}"),
        }

        let line = std::fs::read_to_string(&out_path).unwrap();
        let row: serde_json::Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(row["schema_version"], 1);
        assert!(!line.contains("alice@example.com"));
        assert!(!line.contains("PRIVATE WINDOW TITLE"));
        assert!(line.contains("[REDACTED_EMAIL]"));
        assert!(line.contains("/home/<USER>/"));

        // Offline fallback MUST also enforce strict export-path validation:
        // reject ~/.bashrc, ~/.local/bin/orcad, active ledger.db, active config, and parent symlinks.
        let mut bad_targets = vec![db_path.clone(), cfg_path.clone()];
        if let Ok(home) = std::env::var("HOME") {
            let home_p = PathBuf::from(home);
            bad_targets.push(home_p.join(".bashrc"));
            bad_targets.push(home_p.join(".local/bin/orcad"));
        }
        #[cfg(unix)]
        {
            let real_parent = dir.join("real_parent");
            let sym_parent = dir.join("sym_parent");
            std::fs::create_dir_all(&real_parent).unwrap();
            std::os::unix::fs::symlink(&real_parent, &sym_parent).unwrap();
            bad_targets.push(sym_parent.join("escape.jsonl"));
        }
        for bad in bad_targets {
            let res = offline_ledger_fallback(
                &db_path,
                &cfg_path,
                &JobsConfig::default(),
                &IpcRequest::ExportDataset {
                    out_path: bad.clone(),
                    format: ExportFormat::Training,
                    since_days: None,
                    only_with_decisions: false,
                    exclude_errors: false,
                },
            )
            .unwrap();
            assert!(
                res.is_err(),
                "offline export-dataset must reject unsafe path {}",
                bad.display()
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn turn_exit_code_fails_on_error_route_or_error_text() {
        let ok_turn = TurnRecord {
            id: "t1".into(),
            ts_utc: "2026-11-30T00:00:00Z".into(),
            session_id: "s1".into(),
            trigger_mode: orca::types::TriggerMode::CliText,
            wake_score: None,
            transcript_raw: "brightness 50%".into(),
            audio_duration_ms: None,
            active_window_class: None,
            active_window_title: None,
            active_workspace: None,
            open_apps: vec![],
            route: orca::types::RouteKind::T0Fixed,
            matched_rule: Some("brightness_set".into()),
            model_id: None,
            thinking_level: None,
            prompt_tokens: None,
            completion_tokens: None,
            tool_calls: vec![],
            reply_text: Some("Brightness at 50%.".into()),
            error_text: None,
            latency_asr_ms: None,
            latency_route_ms: Some(1),
            latency_exec_ms: Some(5),
            latency_ttfa_ms: None,
            latency_total_ms: Some(6),
            barge_in_interrupted: false,
            user_feedback: None,
            correction_note: None,
            thread_id: None,
            discourse_mode: None,
            decision_json: None,
            decision_ms: None,
        };
        assert_eq!(turn_exit_code(&ok_turn), ExitCode::SUCCESS);

        let mut route_err = ok_turn.clone();
        route_err.route = orca::types::RouteKind::Error;
        assert_eq!(turn_exit_code(&route_err), ExitCode::FAILURE);

        let mut text_err = ok_turn;
        text_err.error_text = Some("tool failed".into());
        assert_eq!(turn_exit_code(&text_err), ExitCode::FAILURE);
    }

    #[test]
    fn m5_cli_parses_usage_memory_routines_and_timers_subcommands_and_offline_fallbacks() {
        // 1. CLI parsing
        let c_usage = Cli::try_parse_from(["orca-ctl", "usage", "--days", "7", "--card", "--json"])
            .expect("parse usage");
        assert!(c_usage.json);
        assert!(matches!(
            c_usage.command,
            Command::Usage { ref days, card: true } if days == "7"
        ));
        assert_eq!(parse_usage_days_arg("1").unwrap(), Some(1));
        assert_eq!(parse_usage_days_arg("7").unwrap(), Some(7));
        assert_eq!(parse_usage_days_arg("30").unwrap(), Some(30));
        assert_eq!(parse_usage_days_arg("all").unwrap(), None);
        assert!(parse_usage_days_arg("invalid").is_err());

        let c_mem_add = Cli::try_parse_from([
            "orca-ctl",
            "memory",
            "add",
            "--category",
            "preference",
            "--pin",
            "Prefer",
            "Rust",
        ])
        .expect("parse memory add");
        assert!(matches!(
            c_mem_add.command,
            Command::Memory {
                command: MemoryCommand::Add { ref category, pin: true, ref content, stdin:false }
            } if category == "preference" && content.join(" ") == "Prefer Rust"
        ));

        let c_mem_list = Cli::try_parse_from(["orca-ctl", "memory", "list", "--query", "Rust"])
            .expect("parse memory list");
        assert!(matches!(
            c_mem_list.command,
            Command::Memory {
                command: MemoryCommand::List { query: Some(ref q), .. }
            } if q == "Rust"
        ));

        let c_mem_forget = Cli::try_parse_from(["orca-ctl", "memory", "forget", "Rust"])
            .expect("parse memory forget");
        assert!(matches!(
            c_mem_forget.command,
            Command::Memory {
                command: MemoryCommand::Forget { ref id_or_query, if_updated:None }
            } if id_or_query == &["Rust"]
        ));

        let c_rout = Cli::try_parse_from(["orca-ctl", "routines", "run", "focus_mode"])
            .expect("parse routines run");
        assert!(matches!(
            c_rout.command,
            Command::Routines {
                command: RoutinesCommand::Run { ref name }
            } if name == &["focus_mode"]
        ));

        let c_timer_cancel = Cli::try_parse_from(["orca-ctl", "timers", "cancel", "pasta"])
            .expect("parse timers cancel");
        assert!(matches!(
            c_timer_cancel.command,
            Command::Timers {
                command: TimersCommand::Cancel { ref target }
            } if target == &["pasta"]
        ));

        // 2. Offline SQLite fallback for Usage & Memory CRUD
        let dir = std::env::temp_dir().join(format!("orca-ctl-m5-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("ledger.db");
        let cfg_path = dir.join("config.toml");

        let added = offline_ledger_fallback(
            &db_path,
            &cfg_path,
            &JobsConfig::default(),
            &IpcRequest::MemoryAdd {
                content: "Prefer Ghostty terminal".to_string(),
                category: Some("preference".to_string()),
                pinned: true,
            },
        )
        .unwrap()
        .unwrap();
        assert!(matches!(added, IpcResponse::MemoryItem(ref m) if m.pinned));

        let listed = offline_ledger_fallback(
            &db_path,
            &cfg_path,
            &JobsConfig::default(),
            &IpcRequest::MemoryList {
                query: Some("Ghostty".to_string()),
                limit: 10,
            },
        )
        .unwrap()
        .unwrap();
        assert!(matches!(listed, IpcResponse::Memories { ref items } if items.len() == 1));

        let usage = offline_ledger_fallback(
            &db_path,
            &cfg_path,
            &JobsConfig::default(),
            &IpcRequest::Usage {
                window_days: Some(1),
                timeframe: Some(UsageTimeframe::Today),
                publish_card: false,
            },
        )
        .unwrap()
        .unwrap();
        assert!(matches!(usage, IpcResponse::Usage(ref r) if r.window_days == Some(1)));

        let usage_tf_only = offline_ledger_fallback(
            &db_path,
            &cfg_path,
            &JobsConfig::default(),
            &IpcRequest::Usage {
                window_days: None,
                timeframe: Some(UsageTimeframe::Week),
                publish_card: false,
            },
        )
        .unwrap()
        .unwrap();
        assert!(matches!(usage_tf_only, IpcResponse::Usage(ref r) if r.window_days == Some(7)));

        let forgot = offline_ledger_fallback(
            &db_path,
            &cfg_path,
            &JobsConfig::default(),
            &IpcRequest::MemoryForget {
                id_or_query: "Ghostty".to_string(),
            },
        )
        .unwrap()
        .unwrap();
        assert!(matches!(forgot, IpcResponse::Ok { .. }));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn m7a_cli_parses_files_subcommands_and_flags() {
        let find = Cli::try_parse_from([
            "orca-ctl",
            "files",
            "find",
            "tax",
            "return",
            "--kind",
            "document",
            "--folder",
            "Documents",
            "--content",
            "--limit",
            "12",
            "--card",
            "--json",
        ])
        .expect("parse files find");
        assert!(find.json);
        assert!(matches!(
            find.command,
            Command::Files {
                cmd: FilesCmd::Find {
                    ref query,
                    kind: Some(ref k),
                    folder: Some(ref f),
                    content: true,
                    limit: Some(12),
                    card: true,
                }
            } if query.join(" ") == "tax return" && k == "document" && f == "Documents"
        ));

        let open = Cli::try_parse_from([
            "orca-ctl",
            "files",
            "open",
            "~/Documents/Resume_2026.pdf",
            "--reveal",
            "--json",
        ])
        .expect("parse files open");
        assert!(open.json);
        assert!(matches!(
            open.command,
            Command::Files {
                cmd: FilesCmd::Open { ref path, reveal: true }
            } if path == "~/Documents/Resume_2026.pdf"
        ));

        let preview = Cli::try_parse_from([
            "orca-ctl",
            "files",
            "preview",
            "~/Documents/notes.md",
            "--card",
            "--json",
        ])
        .expect("parse files preview");
        assert!(preview.json);
        assert!(matches!(
            preview.command,
            Command::Files {
                cmd: FilesCmd::Preview { ref path, card: true }
            } if path == "~/Documents/notes.md"
        ));

        let reindex = Cli::try_parse_from(["orca-ctl", "files", "reindex", "--json"])
            .expect("parse files reindex");
        assert!(reindex.json);
        assert!(matches!(
            reindex.command,
            Command::Files {
                cmd: FilesCmd::Reindex
            }
        ));

        let stats = Cli::try_parse_from(["orca-ctl", "files", "stats", "--json"])
            .expect("parse files stats");
        assert!(stats.json);
        assert!(matches!(
            stats.command,
            Command::Files {
                cmd: FilesCmd::Stats { card: false }
            }
        ));

        let stats_card = Cli::try_parse_from(["orca-ctl", "files", "stats", "--card", "--json"])
            .expect("parse files stats --card");
        assert!(stats_card.json);
        assert!(matches!(
            stats_card.command,
            Command::Files {
                cmd: FilesCmd::Stats { card: true }
            }
        ));
    }

    #[test]
    fn m7b_cli_parses_memory_recall_and_graph_and_offline_fallbacks() {
        // 1. `memory recall` default (include turns) and flags (`--no-turns`, `--limit`, `--json`).
        let recall_default =
            Cli::try_parse_from(["orca-ctl", "memory", "recall", "pipewire", "echo"])
                .expect("parse memory recall default");
        assert!(!recall_default.json);
        assert!(matches!(
            recall_default.command,
            Command::Memory {
                command: MemoryCommand::Recall {
                    no_turns: false,
                    limit: None,
                    ref query,
                }
            } if query.join(" ") == "pipewire echo"
        ));

        let recall_flags = Cli::try_parse_from([
            "orca-ctl",
            "memory",
            "recall",
            "rust",
            "stack",
            "--no-turns",
            "--limit",
            "4",
            "--json",
        ])
        .expect("parse memory recall with flags");
        assert!(recall_flags.json);
        assert!(matches!(
            recall_flags.command,
            Command::Memory {
                command: MemoryCommand::Recall {
                    no_turns: true,
                    limit: Some(4),
                    ref query,
                }
            } if query.join(" ") == "rust stack"
        ));

        // 2. `memory graph` default and with `--query`, `--limit`, `--json`.
        let graph_all =
            Cli::try_parse_from(["orca-ctl", "memory", "graph"]).expect("parse memory graph");
        assert!(matches!(
            graph_all.command,
            Command::Memory {
                command: MemoryCommand::Graph {
                    query: None,
                    limit: None,
                }
            }
        ));

        let graph_filtered = Cli::try_parse_from([
            "orca-ctl", "memory", "graph", "--query", "orca", "--limit", "10", "--json",
        ])
        .expect("parse memory graph filtered");
        assert!(graph_filtered.json);
        assert!(matches!(
            graph_filtered.command,
            Command::Memory {
                command: MemoryCommand::Graph {
                    query: Some(ref q),
                    limit: Some(10),
                }
            } if q == "orca"
        ));

        // 3. Offline SQLite fallback for MemoryRecall & MemoryGraph.
        let dir = std::env::temp_dir().join(format!("orca-ctl-m7b-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("ledger.db");
        let cfg_path = dir.join("config.toml");

        let ledger = Ledger::open(&db_path).unwrap();
        ledger
            .save_memory("preference", "Prefer Rust with strict Clippy checks", true)
            .unwrap();
        let proj = ledger
            .upsert_entity("project", "demo-app", "project:demo-app", "{}")
            .unwrap();
        let stack = ledger
            .upsert_entity("stack", "rust", "stack:rust", "{}")
            .unwrap();
        ledger
            .upsert_edge(&proj.id, "uses_stack", &stack.id, 1.0, "filesystem", false)
            .unwrap();
        drop(ledger);

        let recalled = offline_ledger_fallback(
            &db_path,
            &cfg_path,
            &JobsConfig::default(),
            &IpcRequest::MemoryRecall {
                query: "rust".to_string(),
                include_turns: true,
                limit: Some(5),
            },
        )
        .unwrap()
        .unwrap();
        match recalled {
            IpcResponse::Ok { message } => {
                assert!(message.contains("Prefer Rust"));
                assert!(message.contains("demo-app"));
            }
            other => panic!("expected Ok recall response, got {other:?}"),
        }

        let graph_resp = offline_ledger_fallback(
            &db_path,
            &cfg_path,
            &JobsConfig::default(),
            &IpcRequest::MemoryGraph {
                query: Some("demo-app".to_string()),
                limit: Some(10),
            },
        )
        .unwrap()
        .unwrap();
        match graph_resp {
            IpcResponse::Ok { message } => {
                assert!(message.contains("demo-app"));
                assert!(message.contains("uses_stack"));
                assert!(message.contains("rust"));
            }
            other => panic!("expected Ok graph response, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn m7c_cli_parses_download_models_embed_and_formats_embeddings_status() {
        let check =
            Cli::try_parse_from(["orca-ctl", "download-models", "--verify", "--asr"]).unwrap();
        assert!(matches!(
            check.command,
            Command::DownloadModels {
                verify: true,
                asr: true,
                ..
            }
        ));
        assert!(
            Cli::try_parse_from(["orca-ctl", "download-models", "--verify", "--list"]).is_err()
        );
        let embed_only = Cli::try_parse_from(["orca-ctl", "download-models", "--embed"])
            .expect("parse download-models --embed");
        assert!(matches!(
            embed_only.command,
            Command::DownloadModels {
                verify: false,
                list: false,
                wake: false,
                kokoro: false,
                piper: false,
                embed: true,
                asr: false,
            }
        ));

        let list_embed = Cli::try_parse_from(["orca-ctl", "download-models", "--list", "--embed"])
            .expect("parse download-models --list --embed");
        assert!(matches!(
            list_embed.command,
            Command::DownloadModels {
                verify: false,
                list: true,
                wake: false,
                kokoro: false,
                piper: false,
                embed: true,
                asr: false,
            }
        ));

        let asr_only = Cli::try_parse_from(["orca-ctl", "download-models", "--asr"])
            .expect("parse download-models --asr");
        assert!(matches!(
            asr_only.command,
            Command::DownloadModels {
                verify: false,
                list: false,
                wake: false,
                kokoro: false,
                piper: false,
                embed: false,
                asr: true,
            }
        ));

        let list_asr = Cli::try_parse_from(["orca-ctl", "download-models", "--list", "--asr"])
            .expect("parse download-models --list --asr");
        assert!(matches!(
            list_asr.command,
            Command::DownloadModels {
                verify: false,
                list: true,
                wake: false,
                kokoro: false,
                piper: false,
                embed: false,
                asr: true,
            }
        ));

        let legacy_status: DaemonStatus = serde_json::from_str(
            r#"{
                "running": true,
                "pid": 1234,
                "uptime_secs": 42,
                "session_id": "sess-1",
                "ptt_active": false,
                "speaking": false,
                "wake_enabled": true,
                "wake_available": true,
                "wake_status_note": null,
                "tts_engine": "kokoro",
                "gemini_model": "gemini-3.5-flash-lite",
                "gemini_configured": true,
                "turns_this_session": 3
            }"#,
        )
        .expect("legacy DaemonStatus JSON without embeddings fields must deserialize");
        assert!(!legacy_status.embeddings_available);
        assert!(!legacy_status.embeddings_loaded);
        assert_eq!(legacy_status.embeddings_vectors_total, 0);
        assert_eq!(
            format_embeddings_status_line(&legacy_status),
            "Embeddings: not installed (run: orca-ctl download-models --embed)"
        );

        let mut idle_status = legacy_status.clone();
        idle_status.embeddings_available = true;
        idle_status.embeddings_loaded = false;
        idle_status.embeddings_vectors_total = 142;
        assert_eq!(
            format_embeddings_status_line(&idle_status),
            "Embeddings: ready (idle / 0 MiB RAM, 142 vectors)"
        );

        let mut loaded_status = legacy_status.clone();
        loaded_status.embeddings_available = true;
        loaded_status.embeddings_loaded = true;
        loaded_status.embeddings_vectors_total = 1;
        assert_eq!(
            format_embeddings_status_line(&loaded_status),
            "Embeddings: ready (loaded, 1 vector)"
        );

        // Legacy DaemonStatus JSON defaults ASR fields cleanly without breaking deserialization.
        assert_eq!(legacy_status.asr_backend, None);
        assert!(!legacy_status.asr_onnx_installed);
        assert!(!legacy_status.asr_onnx_loaded);
        assert_eq!(
            format_asr_status_line(&legacy_status),
            "ASR: superwhisper CLI (tip: orca-ctl download-models --asr)"
        );

        let mut asr_idle = legacy_status.clone();
        asr_idle.asr_backend = Some("onnx".to_string());
        asr_idle.asr_onnx_installed = true;
        asr_idle.asr_onnx_loaded = false;
        assert_eq!(
            format_asr_status_line(&asr_idle),
            "ASR: local ONNX (moonshine-base, idle)"
        );

        let mut asr_loaded = asr_idle.clone();
        asr_loaded.asr_onnx_loaded = true;
        assert_eq!(
            format_asr_status_line(&asr_loaded),
            "ASR: local ONNX (moonshine-base, loaded)"
        );

        let mut asr_missing = legacy_status.clone();
        asr_missing.asr_backend = Some("onnx".to_string());
        asr_missing.asr_onnx_installed = false;
        assert_eq!(
            format_asr_status_line(&asr_missing),
            "ASR: local ONNX not installed (run: orca-ctl download-models --asr)"
        );

        let mut asr_forced_sw = legacy_status;
        asr_forced_sw.asr_backend = Some("superwhisper".to_string());
        asr_forced_sw.asr_onnx_installed = true;
        assert_eq!(
            format_asr_status_line(&asr_forced_sw),
            "ASR: superwhisper CLI (forced; local ONNX installed)"
        );
    }

    #[test]
    fn r2_cli_files_resolves_relative_paths_against_caller_cwd_only() {
        let cwd = Path::new("/tmp/caller-workspace");

        // Relative paths resolve directly against caller's CWD before IPC dispatch to orcad.
        assert_eq!(
            resolve_cli_file_path_from("./report.pdf", Some(cwd)),
            "/tmp/caller-workspace/./report.pdf"
        );
        assert_eq!(
            resolve_cli_file_path_from("docs/a.txt", Some(cwd)),
            "/tmp/caller-workspace/docs/a.txt"
        );
        assert_eq!(
            resolve_cli_file_path_from("notes.md", Some(cwd)),
            "/tmp/caller-workspace/notes.md"
        );
        assert_eq!(
            resolve_cli_file_path_from("../sibling.txt", Some(cwd)),
            "/tmp/caller-workspace/../sibling.txt"
        );
        // Leading/trailing spaces in filenames are preserved untouched.
        assert_eq!(
            resolve_cli_file_path_from(" report.pdf", Some(cwd)),
            "/tmp/caller-workspace/ report.pdf"
        );

        // Absolute `/` and tilde `~` / `~/` paths remain completely untouched.
        assert_eq!(
            resolve_cli_file_path_from("/tmp/x.txt", Some(cwd)),
            "/tmp/x.txt"
        );
        assert_eq!(
            resolve_cli_file_path_from("~/Downloads/a.pdf", Some(cwd)),
            "~/Downloads/a.pdf"
        );
        assert_eq!(resolve_cli_file_path_from("~", Some(cwd)), "~");
        assert_eq!(resolve_cli_file_path_from("", Some(cwd)), "");
        assert_eq!(resolve_cli_file_path_from("docs/a.txt", None), "docs/a.txt");
    }

    #[test]
    fn m56_cli_table_and_timer_printers_format_hours_and_strip_ansi() {
        let timers = vec![
            ActiveTimer {
                id: "tmr_12345678".to_string(),
                label: "\x1b[31mRED\x1b[0m \x1b]0;pwn\x07Roast".to_string(),
                duration_secs: 7200,
                remaining_secs: 7200,
                started_at_utc: "2026-12-01T10:00:00Z".to_string(),
                expires_at_utc: "2026-12-01T12:00:00Z".to_string(),
                progress_pct: 0,
            },
            ActiveTimer {
                id: "tmr_abcdef01".to_string(),
                label: "Tea\n\u{202E}timer".to_string(),
                duration_secs: 300,
                remaining_secs: 125,
                started_at_utc: "2026-12-01T10:00:00Z".to_string(),
                expires_at_utc: "2026-12-01T10:05:00Z".to_string(),
                progress_pct: 58,
            },
        ];
        let timers_out = format_timers_table(&timers);
        assert!(!timers_out.contains('\x1b'));
        assert!(!timers_out.contains('\x07'));
        assert!(!timers_out.contains('\u{202E}'));
        assert!(!timers_out.contains("pwn"));
        assert!(
            timers_out.contains("2:00:00 remaining"),
            "expected H:MM:SS for >= 3600s, got: {timers_out}"
        );
        assert!(
            timers_out.contains("02:05 remaining"),
            "expected MM:SS for < 3600s, got: {timers_out}"
        );
        assert!(timers_out.contains("RED Roast"));
        assert!(timers_out.contains("Tea timer"));

        let routines = vec![VoiceRoutine {
            name: "\x1b[31mFocus\x1b[0m".to_string(),
            triggers: vec!["\x1b]0;pwn\x07focus mode\nnow".to_string()],
            steps: vec![orca::memory::RoutineStep {
                tool: "dnd_toggle".to_string(),
                args: serde_json::json!({}),
            }],
            reply: None,
        }];
        let routines_out = format_routines_table(&routines);
        assert!(!routines_out.contains('\x1b'));
        assert!(!routines_out.contains("pwn"));
        assert!(routines_out.contains("Focus — triggers: [focus mode now] -> steps: [dnd_toggle]"));

        let mems = vec![MemoryItem {
            id: "mem_12345678".to_string(),
            ts_utc: "2026-12-01T10:00:00Z".to_string(),
            updated_ts_utc: "2026-12-01T10:00:00Z".to_string(),
            category: "\x1b[32mpref\x1b[0m".to_string(),
            content: "\x1b]0;pwn\x07Likes\nCelsius".to_string(),
            pinned: true,
        }];
        let mems_out = format_memories_table(&mems);
        assert!(!mems_out.contains('\x1b'));
        assert!(!mems_out.contains("pwn"));
        assert!(mems_out.contains("mem_1234 * [pref] Likes Celsius"));

        let job = JobSummary {
            id: "job_12345678".to_string(),
            harness: "\x1b[31magy\x1b[0m".to_string(),
            mode: JobMode::Plan,
            effort: JobEffort::Medium,
            workdir: "/tmp".to_string(),
            title: "\x1b]0;pwn\x07Audit\nrepo".to_string(),
            goal: "audit".to_string(),
            status: orca::types::JobStatus::Completed,
            created_at_utc: "2026-12-01T10:00:00Z".to_string(),
            started_at_utc: None,
            finished_at_utc: None,
            duration_ms: Some(1500),
            current_step: None,
            summary: Some("\x1b[33mDone\x1b[0m".to_string()),
            error_text: None,
            conversation_id: None,
            worktree_state: None,
            diff_stat: None,
        };
        let job_out = format_job_row(&job);
        assert!(!job_out.contains('\x1b'));
        assert!(!job_out.contains("pwn"));
        assert!(job_out.contains("agy"));
        assert!(job_out.contains("Audit repo — Done"));
    }

    #[test]
    fn browser_run_and_turn_printers_sanitize_ansi_and_slice_utf8_id_safely() {
        let (summary_line, meta_line) = format_browser_run_lines(
            "\x1b[32mdone\x1b[0m",
            "\x1b]0;pwn\x07Clicked\nSubmit",
            3,
            Some("https://example.com/\x1b[31mpath\x1b[0m"),
            false,
            false,
        );
        assert_eq!(summary_line, "Clicked Submit");
        assert!(!meta_line.contains('\x1b'));
        assert!(!meta_line.contains("pwn"));
        assert!(meta_line.contains("status=done"));
        assert!(meta_line.contains("url=https://example.com/path"));

        // Multibyte UTF-8 turn ID + ANSI/OSC sequences in reply, matched_rule, and discourse_mode.
        let turn = TurnRecord {
            id: "\x1b[31m🐋🐋🐋🐋🐋🐋🐋🐋🐋\x1b[0m".into(),
            ts_utc: "2026-12-01T00:00:00Z".into(),
            session_id: "s1".into(),
            trigger_mode: orca::types::TriggerMode::CliText,
            wake_score: None,
            transcript_raw: "hi".into(),
            audio_duration_ms: None,
            active_window_class: None,
            active_window_title: None,
            active_workspace: None,
            open_apps: vec![],
            route: orca::types::RouteKind::T0Fixed,
            matched_rule: Some("\x1b]0;pwn\x07rule_ok".into()),
            model_id: None,
            thinking_level: None,
            prompt_tokens: None,
            completion_tokens: None,
            tool_calls: vec![],
            reply_text: Some("\x1b[31mHello\x1b[0m\u{009B}2J world".into()),
            error_text: None,
            latency_asr_ms: None,
            latency_route_ms: None,
            latency_exec_ms: None,
            latency_ttfa_ms: None,
            latency_total_ms: Some(12),
            barge_in_interrupted: false,
            user_feedback: None,
            correction_note: None,
            thread_id: None,
            discourse_mode: Some("\x1b[33mchat\x1b[0m".into()),
            decision_json: None,
            decision_ms: None,
        };
        let (out, err, meta) = format_turn_lines(&turn);
        assert_eq!(out.as_deref(), Some("Hello world"));
        assert!(err.is_none());
        assert!(!meta.contains('\x1b'));
        assert!(!meta.contains("pwn"));
        assert!(meta.contains("id=🐋🐋🐋🐋🐋🐋🐋🐋 "));
        assert!(meta.contains(":rule_ok"));
        assert!(meta.contains("mode=chat"));

        // Error branch also sanitizes error_text.
        let mut err_turn = turn;
        err_turn.reply_text = None;
        err_turn.error_text = Some("\x1b]0;pwn\x07boom\x1b[0m".into());
        let (out2, err2, _) = format_turn_lines(&err_turn);
        assert!(out2.is_none());
        assert_eq!(err2.as_deref(), Some("error: boom"));
    }

    #[test]
    fn wave3_cli_status_displays_brain_provider_and_offline_usage_honors_pricing_overrides() {
        use orca::metrics::ModelPricing;
        use orca::types::{RouteKind, TriggerMode, TurnCacheUsage};

        // 1. Backward-compatible deserialization when legacy daemon omits `brain_provider`.
        let legacy: DaemonStatus = serde_json::from_str(
            r#"{
                "running": true,
                "pid": 9001,
                "uptime_secs": 15,
                "session_id": "sess-legacy",
                "ptt_active": false,
                "speaking": false,
                "wake_enabled": false,
                "wake_available": false,
                "wake_status_note": null,
                "tts_engine": "noop",
                "gemini_model": "gemini-3.5-flash-lite",
                "gemini_configured": true,
                "turns_this_session": 1
            }"#,
        )
        .expect("legacy DaemonStatus JSON must deserialize");
        assert_eq!(legacy.protocol_version, orca::ipc::IPC_PROTOCOL_VERSION);
        assert!(legacy.brain_provider.is_none());
        assert_eq!(
            format_brain_status_line(&legacy),
            "brain: provider=gemini model=gemini-3.5-flash-lite configured=true"
        );

        let mut ant = legacy.clone();
        ant.brain_provider = Some("anthropic".to_string());
        ant.gemini_model = "claude-haiku-5-5".to_string();
        assert_eq!(
            format_brain_status_line(&ant),
            "brain: provider=anthropic model=claude-haiku-5-5 configured=true"
        );

        let mut compat = legacy;
        compat.brain_provider = Some("openai_compatible".to_string());
        compat.gemini_model = "ollama/qwen3:8b".to_string();
        assert_eq!(
            format_brain_status_line(&compat),
            "brain: provider=openai_compatible model=ollama/qwen3:8b configured=true"
        );

        // 2. Offline `orca-ctl usage` respects `&cfg.usage` pricing_overrides + cache telemetry.
        let dir = std::env::temp_dir().join(format!("orca-ctl-w3-usage-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("ledger.db");
        let cfg_path = dir.join("config.toml");

        let ledger = Ledger::open(&db).unwrap();
        let rec = TurnRecord {
            id: "cli-usage-cache-1".to_string(),
            ts_utc: chrono::Utc::now().to_rfc3339(),
            session_id: "sess-cli".to_string(),
            trigger_mode: TriggerMode::CliText,
            wake_score: None,
            transcript_raw: "check status".to_string(),
            audio_duration_ms: None,
            active_window_class: None,
            active_window_title: None,
            active_workspace: None,
            open_apps: Vec::new(),
            route: RouteKind::Brain,
            matched_rule: None,
            model_id: Some("claude-haiku-5-5".to_string()),
            thinking_level: None,
            prompt_tokens: Some(1_000_000),
            completion_tokens: Some(0),
            tool_calls: Vec::new(),
            reply_text: Some("All clear.".to_string()),
            error_text: None,
            latency_asr_ms: None,
            latency_route_ms: Some(120),
            latency_exec_ms: Some(5),
            latency_ttfa_ms: Some(160),
            latency_total_ms: Some(210),
            barge_in_interrupted: false,
            user_feedback: None,
            correction_note: None,
            thread_id: None,
            discourse_mode: None,
            decision_json: None,
            decision_ms: None,
        };
        ledger
            .insert_turn_with_cache(
                &rec,
                true,
                TurnCacheUsage {
                    cache_read_tokens: Some(500_000),
                    cache_creation_tokens: Some(100_000),
                    web_search_requests: Some(1),
                },
            )
            .unwrap();
        drop(ledger);

        let mut pricing = UsagePricing::default();
        pricing.pricing_overrides.insert(
            "claude-haiku-5-5".to_string(),
            ModelPricing {
                input_per_1m: 2.0,
                output_per_1m: 10.0,
                cache_read_per_1m: 0.2,
                cache_write_per_1m: 2.5,
                input_excludes_cache: true,
                web_search_per_call_usd: 0.03,
            },
        );
        // Anthropic input_excludes_cache = true:
        // Uncached input = 1_000_000 @ $2.00/1M -> $2.00
        // Cache read     =   500_000 @ $0.20/1M -> $0.10
        // Cache write    =   100_000 @ $2.50/1M -> $0.25
        // Web search     =         1 @ $0.03    -> $0.03
        // Total = $2.38
        let resp = offline_ledger_fallback_with_privacy(
            &db,
            &cfg_path,
            &JobsConfig::default(),
            &pricing,
            false,
            &IpcRequest::Usage {
                window_days: Some(1),
                timeframe: Some(UsageTimeframe::Today),
                publish_card: false,
            },
        )
        .expect("offline usage must be handled")
        .expect("offline usage must succeed");

        match resp {
            IpcResponse::Usage(report) => {
                assert!(
                    (report.est_cost_usd - 2.38).abs() < 1e-6,
                    "expected overridden cost $2.38, got {}",
                    report.est_cost_usd
                );
            }
            other => panic!("expected IpcResponse::Usage, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn doctor_checks_env_file_formatting_permissions_and_never_leaks_secrets() {
        #[cfg(unix)]
        use std::os::unix::fs::PermissionsExt;

        // 0. CLI parsing for `orca-ctl doctor` and `orca-ctl doctor --json`.
        let parsed = Cli::try_parse_from(["orca-ctl", "doctor"]).expect("parse doctor");
        assert!(!parsed.json);
        assert!(matches!(parsed.command, Command::Doctor { live: false }));

        let parsed_json =
            Cli::try_parse_from(["orca-ctl", "doctor", "--json"]).expect("parse doctor --json");
        assert!(parsed_json.json);
        assert!(matches!(
            parsed_json.command,
            Command::Doctor { live: false }
        ));

        let dir = std::env::temp_dir().join(format!("orca-ctl-doctor-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Missing env file skips cleanly with Info and 0 issues.
        let missing_env = dir.join("missing.env");
        let missing_res = check_orca_env_file(&missing_env);
        assert_eq!(missing_res.status, DoctorStatus::Info);
        assert!(missing_res.issues.is_empty());

        // 2. Valid plain KEY=value + comments + blank lines (mode 0600) -> PASS (0 issues).
        let valid_env = dir.join("valid.env");
        std::fs::write(
            &valid_env,
            "# Orca keys\n\nGEMINI_API_KEY=gem-secret-do-not-print-111\nANTHROPIC_API_KEY=sk-ant-valid-secret-222\nOPENAI_API_KEY=sk-openai-valid-secret-333\n",
        )
        .unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(&valid_env, std::fs::Permissions::from_mode(0o600)).unwrap();

        let valid_res = check_orca_env_file(&valid_env);
        assert_eq!(valid_res.status, DoctorStatus::Pass);
        assert_eq!(valid_res.issues.len(), 0);
        let valid_report = DoctorReport {
            ok: true,
            checks: vec![valid_res],
        };
        let valid_out = format_doctor_report(&valid_report);
        assert!(!valid_out.contains("gem-secret-do-not-print-111"));
        assert!(!valid_out.contains("sk-ant-valid-secret-222"));
        assert!(!valid_out.contains("sk-openai-valid-secret-333"));

        // 3. Overly open Unix permissions (0644) warn `chmod 600`.
        #[cfg(unix)]
        {
            let open_env = dir.join("open.env");
            std::fs::write(&open_env, "GEMINI_API_KEY=gem-secret-open-perm\n").unwrap();
            std::fs::set_permissions(&open_env, std::fs::Permissions::from_mode(0o644)).unwrap();
            let open_res = check_orca_env_file(&open_env);
            assert_eq!(open_res.status, DoctorStatus::Warn);
            assert_eq!(open_res.issues.len(), 1);
            assert!(open_res.issues[0].contains("chmod 600"));
            assert!(!open_res.issues[0].contains("gem-secret-open-perm"));
        }

        // 4. `export ANTHROPIC_API_KEY=sk-ant-super-secret-value-999` -> FAIL naming line + var,
        //    and ZERO secret value leaked anywhere in text or JSON output!
        let export_env = dir.join("export.env");
        std::fs::write(
            &export_env,
            "# bad shell-style export\nexport ANTHROPIC_API_KEY=sk-ant-super-secret-value-999\nexport\tOPENAI_API_KEY=sk-proj-tab-secret-888\nexport invalid-name=sk-bad-ident-secret-777\n",
        )
        .unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(&export_env, std::fs::Permissions::from_mode(0o600)).unwrap();

        let export_res = check_orca_env_file(&export_env);
        assert_eq!(export_res.status, DoctorStatus::Fail);
        assert_eq!(export_res.issues.len(), 3);
        let export_report = DoctorReport {
            ok: false,
            checks: vec![export_res.clone()],
        };
        let export_text = format_doctor_report(&export_report);
        let export_json = serde_json::to_string_pretty(&export_report).unwrap();
        assert!(export_text.contains("line 2 (ANTHROPIC_API_KEY)"));
        assert!(export_text.contains("line 3 (OPENAI_API_KEY)"));
        assert!(export_text.contains("line 4 (<unknown>)"));
        assert!(export_text.contains("journald"));
        assert!(!export_text.contains("sk-ant-super-secret-value-999"));
        assert!(!export_json.contains("sk-ant-super-secret-value-999"));
        assert!(!export_text.contains("sk-proj-tab-secret-888"));
        assert!(!export_json.contains("sk-proj-tab-secret-888"));
        assert!(!export_text.contains("sk-bad-ident-secret-777"));
        assert!(!export_json.contains("sk-bad-ident-secret-777"));

        // 5. Malformed line without `=` and invalid key before `=` -> FAIL naming line ONLY,
        //    with zero value leaked!
        let malformed_env = dir.join("malformed.env");
        std::fs::write(
            &malformed_env,
            "GEMINI_API_KEY=ok-key-123\nsk-ant-raw-pasted-secret-no-equals-555\n123INVALID=secret-after-invalid-key-666\nBAD KEY=secret-space-key-777\n",
        )
        .unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(&malformed_env, std::fs::Permissions::from_mode(0o600)).unwrap();

        let mal_res = check_orca_env_file(&malformed_env);
        assert_eq!(mal_res.status, DoctorStatus::Fail);
        assert_eq!(mal_res.issues.len(), 3);
        let mal_report = DoctorReport {
            ok: false,
            checks: vec![mal_res],
        };
        let mal_text = format_doctor_report(&mal_report);
        let mal_json = serde_json::to_string_pretty(&mal_report).unwrap();
        assert!(mal_text.contains("line 2:"));
        assert!(mal_text.contains("line 3:"));
        assert!(mal_text.contains("line 4:"));
        for secret in [
            "ok-key-123",
            "sk-ant-raw-pasted-secret-no-equals-555",
            "secret-after-invalid-key-666",
            "secret-space-key-777",
            "123INVALID",
            "BAD KEY",
        ] {
            assert!(
                !mal_text.contains(secret),
                "malformed diagnostic text leaked '{secret}': {mal_text}"
            );
            assert!(
                !mal_json.contains(secret),
                "malformed diagnostic JSON leaked '{secret}': {mal_json}"
            );
        }

        // 6. Full `run_doctor` integrates config validation + env check + bwrap/pasta checks cleanly.
        let valid_cfg = dir.join("config.toml");
        std::fs::write(
            &valid_cfg,
            "[brain]\nprovider = \"anthropic\"\nmodel = \"claude-haiku-5-5\"\neffort = \"low\"\n",
        )
        .unwrap();
        let full_ok = run_doctor(&valid_cfg, true, &valid_env);
        assert!(full_ok.ok);
        assert_eq!(full_ok.checks.len(), 4);
        assert_eq!(full_ok.checks[0].status, DoctorStatus::Pass);
        assert_eq!(full_ok.checks[1].status, DoctorStatus::Pass);
        assert_eq!(full_ok.checks[2].name, "bwrap");
        assert!(matches!(
            full_ok.checks[2].status,
            DoctorStatus::Pass | DoctorStatus::Warn
        ));
        assert_eq!(full_ok.checks[3].name, "pasta");
        assert!(matches!(
            full_ok.checks[3].status,
            DoctorStatus::Pass | DoctorStatus::Warn
        ));

        let bad_cfg = dir.join("bad_config.toml");
        std::fs::write(
            &bad_cfg,
            "[brain]\nprovider = \"anthropic\"\nmodel = \"claude-haiku-5-5\"\neffort = \"xhigh\"\n",
        )
        .unwrap();
        let full_bad = run_doctor(&bad_cfg, true, &export_env);
        assert!(!full_bad.ok);
        assert_eq!(full_bad.checks[0].status, DoctorStatus::Fail);
        assert_eq!(full_bad.checks[1].status, DoctorStatus::Fail);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn doctor_checks_bwrap_and_pasta_pass_and_warn() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!("orca-ctl-doctor-sb-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let mock_ok = dir.join("mock-ok");
        let mock_fail = dir.join("mock-fail");
        let missing = dir.join("nonexistent-bin");
        std::fs::write(&mock_ok, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::write(&mock_fail, "#!/bin/sh\nexit 1\n").unwrap();
        std::fs::set_permissions(&mock_ok, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::set_permissions(&mock_fail, std::fs::Permissions::from_mode(0o755)).unwrap();

        let bwrap_pass = check_bwrap_sandbox_with_overlay_probe(Some(&mock_ok), || true);
        assert_eq!(bwrap_pass.name, "bwrap");
        assert_eq!(bwrap_pass.status, DoctorStatus::Pass);
        assert_eq!(
            bwrap_pass.summary,
            format!(
                "{} available (unprivileged namespaces & --tmp-overlay ok)",
                mock_ok.display()
            )
        );
        assert!(bwrap_pass.issues.is_empty());

        let bwrap_no_overlay_warn =
            check_bwrap_sandbox_with_overlay_probe(Some(&mock_ok), || false);
        assert_eq!(bwrap_no_overlay_warn.name, "bwrap");
        assert_eq!(bwrap_no_overlay_warn.status, DoctorStatus::Warn);
        assert_eq!(
            bwrap_no_overlay_warn.summary,
            format!(
                "{} found, but lacks --tmp-overlay (bubblewrap < 0.9)",
                mock_ok.display()
            )
        );
        assert_eq!(bwrap_no_overlay_warn.issues.len(), 1);
        assert!(bwrap_no_overlay_warn.issues[0].contains("Execute-mode"));
        assert!(bwrap_no_overlay_warn.issues[0].contains("bubblewrap >= 0.9"));
        assert!(bwrap_no_overlay_warn.issues[0].contains("Plan mode"));

        let bwrap_probe_warn = check_bwrap_sandbox_with_overlay_probe(Some(&mock_fail), || {
            panic!("--tmp-overlay probe must not run when namespace probe fails")
        });
        assert_eq!(bwrap_probe_warn.status, DoctorStatus::Warn);
        assert!(!bwrap_probe_warn.issues.is_empty());

        let bwrap_missing_warn = check_bwrap_sandbox_with_overlay_probe(Some(&missing), || {
            panic!("--tmp-overlay probe must not run when bwrap is missing")
        });
        assert_eq!(bwrap_missing_warn.status, DoctorStatus::Warn);
        assert!(!bwrap_missing_warn.issues.is_empty());

        let pasta_pass = check_pasta_loopback(Some(&mock_ok));
        assert_eq!(pasta_pass.name, "pasta");
        assert_eq!(pasta_pass.status, DoctorStatus::Pass);
        assert!(pasta_pass.issues.is_empty());

        let pasta_probe_warn = check_pasta_loopback(Some(&mock_fail));
        assert_eq!(pasta_probe_warn.status, DoctorStatus::Warn);
        assert!(!pasta_probe_warn.issues.is_empty());

        let pasta_missing_warn = check_pasta_loopback(Some(&missing));
        assert_eq!(pasta_missing_warn.status, DoctorStatus::Warn);
        assert!(!pasta_missing_warn.issues.is_empty());

        let report = build_doctor_report(vec![bwrap_pass, pasta_missing_warn]);
        assert!(report.ok);
        let rendered = format_doctor_report(&report);
        assert!(rendered.contains(&format!(
            "[PASS] bwrap: {} available (unprivileged namespaces & --tmp-overlay ok)",
            mock_ok.display()
        )));
        assert!(rendered.contains("[WARN] pasta:"));

        let warn_report = build_doctor_report(vec![bwrap_no_overlay_warn]);
        assert!(
            warn_report.ok,
            "bwrap < 0.9 warning must keep report.ok == true"
        );
        let warn_rendered = format_doctor_report(&warn_report);
        assert!(warn_rendered.contains(&format!(
            "[WARN] bwrap: {} found, but lacks --tmp-overlay (bubblewrap < 0.9)",
            mock_ok.display()
        )));
        assert!(warn_rendered.contains("bubblewrap >= 0.9"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn doctor_warns_about_background_worker_access() {
        let dir = std::env::temp_dir().join(format!("orca-ctl-worker-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        for mode in ["off", "auto", "bwrap"] {
            std::fs::write(&path, format!("[jobs]\nenabled = true\nworker_sandbox = '{mode}'\nrequire_execute_approval = false\n")).unwrap();
            let report = check_config_file(&path, true);
            assert_eq!(report.status, DoctorStatus::Warn);
            assert!(report
                .issues
                .iter()
                .any(|issue| issue.contains("without review")));
            assert_eq!(
                report
                    .issues
                    .iter()
                    .any(|issue| issue.contains("worker_sandbox")),
                mode != "bwrap"
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn doctor_warns_on_unknown_config_keys_without_failing() {
        let dir =
            std::env::temp_dir().join(format!("orca-ctl-doctor-unk-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("config.toml");
        let missing_env = dir.join("missing.env");
        std::fs::write(
            &cfg_path,
            "[ui]\nglow_mod = \"pill\"\n[brain]\nprovider = \"gemini\"\nefort = \"low\"\n",
        )
        .unwrap();

        let report = run_doctor(&cfg_path, true, &missing_env);
        assert!(
            report.ok,
            "unknown config keys must warn without failing doctor"
        );
        assert_eq!(report.checks[0].name, "config");
        assert_eq!(report.checks[0].status, DoctorStatus::Warn);
        assert_eq!(report.checks[0].issues.len(), 2);
        let rendered = format_doctor_report(&report);
        assert!(rendered.contains("[WARN] config:"));
        assert!(rendered.contains("ui.glow_mod"));
        assert!(rendered.contains("brain.efort"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn exec_session_env_helper_loads_only_opted_in_key_from_env_file_and_scrubs_others() {
        use clap::CommandFactory;
        use std::collections::HashMap;
        use std::ffi::OsString;
        use std::os::unix::fs::PermissionsExt;
        use std::sync::Mutex;

        static ENV_LOCK: Mutex<()> = Mutex::new(());

        struct EnvRestoreGuard {
            saved: Vec<(String, Option<OsString>)>,
        }
        impl EnvRestoreGuard {
            fn apply(changes: &[(&str, Option<&str>)]) -> Self {
                let mut saved = Vec::with_capacity(changes.len());
                for &(k, v) in changes {
                    saved.push((k.to_string(), std::env::var_os(k)));
                    match v {
                        Some(val) => std::env::set_var(k, val),
                        None => std::env::remove_var(k),
                    }
                }
                Self { saved }
            }
        }
        impl Drop for EnvRestoreGuard {
            fn drop(&mut self) {
                for (k, prev) in self.saved.drain(..).rev() {
                    match prev {
                        Some(v) => std::env::set_var(&k, v),
                        None => std::env::remove_var(&k),
                    }
                }
            }
        }

        fn run_env_with_helper(
            harness: HarnessKind,
            sandbox_cfg: &SandboxConfig,
            env_file: &Path,
        ) -> HashMap<String, String> {
            let mut cmd = std::process::Command::new("/usr/bin/env");
            configure_exec_session_command_env(&mut cmd, harness, sandbox_cfg, env_file);
            let out = cmd.output().expect("/usr/bin/env must succeed");
            assert!(out.status.success());
            String::from_utf8_lossy(&out.stdout)
                .lines()
                .filter_map(|line| {
                    let (k, v) = line.split_once('=')?;
                    Some((k.to_string(), v.to_string()))
                })
                .collect()
        }

        // 0. Verify CLI parses `exec-session --harness ... -- <bin> <args...>` cleanly and hides it from `--help`.
        let parsed = Cli::try_parse_from([
            "orca-ctl",
            "exec-session",
            "--harness",
            "agy",
            "--",
            "/usr/local/bin/agy",
            "--sandbox",
            "--mode",
            "plan",
            "--resume",
            "conv-1234",
        ])
        .expect("parse exec-session");
        assert!(matches!(
            parsed.command,
            Command::ExecSession {
                ref harness,
                ref command,
            } if harness == "agy"
                && command
                    == &[
                        "/usr/local/bin/agy",
                        "--sandbox",
                        "--mode",
                        "plan",
                        "--resume",
                        "conv-1234",
                    ]
        ));
        let mut help_buf = Vec::new();
        Cli::command().write_help(&mut help_buf).unwrap();
        let help_text = String::from_utf8_lossy(&help_buf);
        assert!(
            !help_text.contains("exec-session"),
            "exec-session must stay hidden from top-level --help"
        );

        let dir = std::env::temp_dir().join(format!("orca-ctl-exec-sess-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Validate binary checks: allow resolved matching harness bin, reject relative paths,
        //    shells/interpreters, mismatches, and arbitrary scripts outside resolved installs.
        assert_eq!(parse_exec_session_harness("agy").unwrap(), HarnessKind::Agy);
        assert_eq!(
            parse_exec_session_harness("claude").unwrap(),
            HarnessKind::Claude
        );
        assert_eq!(
            parse_exec_session_harness("codex").unwrap(),
            HarnessKind::Codex
        );
        assert!(parse_exec_session_harness("sh").is_err());

        let trusted_bin_dir = dir.join("trusted-bin");
        let untrusted_dir = dir.join("untrusted");
        std::fs::create_dir_all(&trusted_bin_dir).unwrap();
        std::fs::create_dir_all(&untrusted_dir).unwrap();

        let fake_agy = trusted_bin_dir.join("agy");
        std::fs::write(&fake_agy, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&fake_agy, std::fs::Permissions::from_mode(0o755)).unwrap();

        let untrusted_agy = untrusted_dir.join("agy");
        std::fs::write(&untrusted_agy, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&untrusted_agy, std::fs::Permissions::from_mode(0o755)).unwrap();

        let allowed_agy = vec![fake_agy.clone()];
        assert_eq!(
            validate_exec_session_binary_against(
                HarnessKind::Agy,
                fake_agy.to_str().unwrap(),
                &allowed_agy
            )
            .unwrap(),
            fake_agy
        );
        // Relative paths MUST be rejected.
        assert!(
            validate_exec_session_binary_against(HarnessKind::Agy, "./agy", &allowed_agy).is_err()
        );
        assert!(
            validate_exec_session_binary_against(HarnessKind::Agy, "agy", &allowed_agy).is_err()
        );
        // Parent traversal MUST be rejected.
        let traversal = format!("{}/../trusted-bin/agy", trusted_bin_dir.display());
        assert!(
            validate_exec_session_binary_against(HarnessKind::Agy, &traversal, &allowed_agy)
                .is_err()
        );
        // Arbitrary `/tmp/.../agy` script NOT in resolved allowed binaries MUST be rejected.
        assert!(
            validate_exec_session_binary_against(
                HarnessKind::Agy,
                untrusted_agy.to_str().unwrap(),
                &allowed_agy
            )
            .is_err(),
            "arbitrary /tmp/.../agy script outside resolved installs must be rejected"
        );
        // Mismatched harness & raw shell paths MUST be rejected.
        assert!(validate_exec_session_binary_against(
            HarnessKind::Claude,
            fake_agy.to_str().unwrap(),
            &allowed_agy
        )
        .is_err());
        assert!(
            validate_exec_session_binary_against(HarnessKind::Agy, "/bin/sh", &allowed_agy)
                .is_err()
        );
        assert!(validate_exec_session_binary_against(
            HarnessKind::Agy,
            "/usr/bin/bash",
            &allowed_agy
        )
        .is_err());
        assert!(validate_exec_session_binary_against(
            HarnessKind::Agy,
            dir.join("missing/agy").to_str().unwrap(),
            &allowed_agy
        )
        .is_err());
        // Symlinks to shells or interpreters MUST be rejected even if present in `allowed_bins`.
        let shell_symlink = trusted_bin_dir.join("codex");
        if Path::new("/bin/sh").exists() {
            let _ = std::os::unix::fs::symlink("/bin/sh", &shell_symlink);
            assert!(
                validate_exec_session_binary_against(
                    HarnessKind::Codex,
                    shell_symlink.to_str().unwrap(),
                    std::slice::from_ref(&shell_symlink),
                )
                .is_err(),
                "symlink named codex pointing to /bin/sh must be rejected"
            );
        }
        let python_symlink = untrusted_dir.join("agy-py-link").with_file_name("claude");
        if Path::new("/usr/bin/python3").exists() {
            let _ = std::os::unix::fs::symlink("/usr/bin/python3", &python_symlink);
            assert!(
                validate_exec_session_binary_against(
                    HarnessKind::Claude,
                    python_symlink.to_str().unwrap(),
                    std::slice::from_ref(&python_symlink),
                )
                .is_err(),
                "symlink pointing to /usr/bin/python3 must be rejected"
            );
        }
        // Symlink planted in untrusted dir pointing to a shared multi-call binary (like `mise`)
        // MUST be rejected even when an allowed shim points to the same target.
        let fake_mise = dir.join("fake-mise");
        std::fs::write(&fake_mise, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&fake_mise, std::fs::Permissions::from_mode(0o755)).unwrap();
        let allowed_shim = trusted_bin_dir.join("claude");
        let untrusted_shim = untrusted_dir.join("agy-mise-dir");
        std::fs::create_dir_all(&untrusted_shim).unwrap();
        let planted_shim = untrusted_shim.join("claude");
        std::os::unix::fs::symlink(&fake_mise, &allowed_shim).unwrap();
        std::os::unix::fs::symlink(&fake_mise, &planted_shim).unwrap();
        assert_eq!(
            validate_exec_session_binary_against(
                HarnessKind::Claude,
                allowed_shim.to_str().unwrap(),
                std::slice::from_ref(&allowed_shim),
            )
            .unwrap(),
            allowed_shim
        );
        assert!(
            validate_exec_session_binary_against(
                HarnessKind::Claude,
                planted_shim.to_str().unwrap(),
                std::slice::from_ref(&allowed_shim),
            )
            .is_err(),
            "symlink planted outside trusted dir pointing to shared shim target must be rejected"
        );

        // 2. Temp env file containing fake provider keys + quoted values + skipped `export` lines.
        let env_file = dir.join("test.env");
        std::fs::write(
            &env_file,
            "# Synthetic test env file (never real keys)\n\
             GEMINI_API_KEY=\"fake-gem-key-from-env-file\"\n\
             ANTHROPIC_API_KEY='fake-ant-key-from-env-file'\n\
             OPENAI_API_KEY=fake-oai-key-from-env-file\n\
             ORCA_AGY_DEDICATED_KEY=fake-dedicated-agy-key\n\
             export GEMINI_API_KEY=must-be-ignored-export-line\n",
        )
        .unwrap();
        std::fs::set_permissions(&env_file, std::fs::Permissions::from_mode(0o600)).unwrap();

        let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let custom_xdg = dir.join("xdg-config");
        let test_path = trusted_bin_dir.to_str().unwrap();
        let _guard = EnvRestoreGuard::apply(&[
            ("PATH", Some(test_path)),
            ("XDG_CONFIG_HOME", Some(custom_xdg.to_str().unwrap())),
            ("GEMINI_API_KEY", None),
            ("ANTHROPIC_API_KEY", None),
            ("OPENAI_API_KEY", None),
            ("ORCA_AGY_DEDICATED_KEY", None),
            ("GOOGLE_API_KEY", Some("ambient-google-must-be-scrubbed")),
            (
                "ORCA_INTERNAL_SECRET",
                Some("ambient-orca-must-be-scrubbed"),
            ),
            (
                "CUSTOM_BRAIN_SECRET_ENV",
                Some("ambient-custom-brain-must-be-scrubbed"),
            ),
            ("SSH_AUTH_SOCK", Some("/tmp/test-interactive-ssh.sock")),
            ("GH_TOKEN", Some("interactive-gh-token-must-be-preserved")),
            (
                "GITHUB_TOKEN",
                Some("interactive-github-token-must-be-preserved"),
            ),
            ("AWS_PROFILE", Some("interactive-aws-profile")),
        ]);

        // 2x. `default_orca_env_path` honors `XDG_CONFIG_HOME` and falls back to `~/.config/orca/env`.
        assert_eq!(default_orca_env_path(), custom_xdg.join("orca").join("env"));
        {
            let _empty_xdg = EnvRestoreGuard::apply(&[("XDG_CONFIG_HOME", Some(""))]);
            assert_eq!(
                default_orca_env_path(),
                expand_tilde(Path::new("~/.config/orca/env"))
            );
        }
        {
            let _unset_xdg = EnvRestoreGuard::apply(&[("XDG_CONFIG_HOME", None)]);
            assert_eq!(
                default_orca_env_path(),
                expand_tilde(Path::new("~/.config/orca/env"))
            );
        }

        // End-to-end `validate_exec_session_binary` with `&JobsConfig` resolves `trusted_bin_dir/agy`
        // via `$PATH` while rejecting `./agy` and `untrusted_dir/agy`.
        let jobs_cfg = JobsConfig::default();
        assert_eq!(
            validate_exec_session_binary(HarnessKind::Agy, fake_agy.to_str().unwrap(), &jobs_cfg)
                .unwrap(),
            fake_agy
        );
        assert!(validate_exec_session_binary(HarnessKind::Agy, "./agy", &jobs_cfg).is_err());
        assert!(validate_exec_session_binary(
            HarnessKind::Agy,
            untrusted_agy.to_str().unwrap(),
            &jobs_cfg
        )
        .is_err());

        // 2a. `agy` with `agy_pass_gemini_api_key = true` gets ONLY `GEMINI_API_KEY` from env file,
        //     scrubs non-opted-in provider keys / `ORCA_*` / custom brain env, AND preserves
        //     interactive user terminal vars (`SSH_AUTH_SOCK`, `GH_TOKEN`, `GITHUB_TOKEN`, `AWS_PROFILE`).
        let agy_opt_in = SandboxConfig {
            agy_pass_gemini_api_key: true,
            extra_scrub_env_vars: vec!["CUSTOM_BRAIN_SECRET_ENV".to_string()],
            ..SandboxConfig::default()
        };
        let env_agy_in = run_env_with_helper(HarnessKind::Agy, &agy_opt_in, &env_file);
        assert_eq!(
            env_agy_in.get("GEMINI_API_KEY").map(String::as_str),
            Some("fake-gem-key-from-env-file")
        );
        assert!(!env_agy_in.contains_key("ANTHROPIC_API_KEY"));
        assert!(!env_agy_in.contains_key("OPENAI_API_KEY"));
        assert!(!env_agy_in.contains_key("GOOGLE_API_KEY"));
        assert!(!env_agy_in.contains_key("ORCA_INTERNAL_SECRET"));
        assert!(!env_agy_in.contains_key("CUSTOM_BRAIN_SECRET_ENV"));
        assert_eq!(
            env_agy_in.get("SSH_AUTH_SOCK").map(String::as_str),
            Some("/tmp/test-interactive-ssh.sock")
        );
        assert_eq!(
            env_agy_in.get("GH_TOKEN").map(String::as_str),
            Some("interactive-gh-token-must-be-preserved")
        );
        assert_eq!(
            env_agy_in.get("GITHUB_TOKEN").map(String::as_str),
            Some("interactive-github-token-must-be-preserved")
        );
        assert_eq!(
            env_agy_in.get("AWS_PROFILE").map(String::as_str),
            Some("interactive-aws-profile")
        );

        // 2a-bis. When the opted-in key IS already set in ambient process env, preserve it
        //         (never erase it and prefer it over `env_file`).
        {
            let _ambient_gem =
                EnvRestoreGuard::apply(&[("GEMINI_API_KEY", Some("ambient-already-set-gem-key"))]);
            let env_agy_ambient = run_env_with_helper(HarnessKind::Agy, &agy_opt_in, &env_file);
            assert_eq!(
                env_agy_ambient.get("GEMINI_API_KEY").map(String::as_str),
                Some("ambient-already-set-gem-key")
            );
            assert!(!env_agy_ambient.contains_key("ORCA_INTERNAL_SECRET"));
            assert_eq!(
                env_agy_ambient.get("SSH_AUTH_SOCK").map(String::as_str),
                Some("/tmp/test-interactive-ssh.sock")
            );
        }

        // 2b. `agy` with `agy_pass_gemini_api_key = false` gets NONE (even if ambient `GEMINI_API_KEY` is set),
        //     while still preserving `SSH_AUTH_SOCK` and `GH_TOKEN`.
        let agy_default = SandboxConfig::default();
        {
            let _ambient_gem =
                EnvRestoreGuard::apply(&[("GEMINI_API_KEY", Some("ambient-gem-must-be-scrubbed"))]);
            let env_agy_off = run_env_with_helper(HarnessKind::Agy, &agy_default, &env_file);
            assert!(!env_agy_off.contains_key("GEMINI_API_KEY"));
            assert!(!env_agy_off.contains_key("ANTHROPIC_API_KEY"));
            assert!(!env_agy_off.contains_key("OPENAI_API_KEY"));
            assert!(!env_agy_off.contains_key("ORCA_INTERNAL_SECRET"));
            assert_eq!(
                env_agy_off.get("SSH_AUTH_SOCK").map(String::as_str),
                Some("/tmp/test-interactive-ssh.sock")
            );
            assert_eq!(
                env_agy_off.get("GH_TOKEN").map(String::as_str),
                Some("interactive-gh-token-must-be-preserved")
            );
        }

        // 2c. `agy` with dedicated `agy_gemini_api_key_env` gets ONLY dedicated key as `GEMINI_API_KEY`
        //     and scrubs the dedicated env var name itself.
        let agy_dedicated = SandboxConfig {
            agy_gemini_api_key_env: Some("ORCA_AGY_DEDICATED_KEY".to_string()),
            ..SandboxConfig::default()
        };
        let env_agy_ded = run_env_with_helper(HarnessKind::Agy, &agy_dedicated, &env_file);
        assert_eq!(
            env_agy_ded.get("GEMINI_API_KEY").map(String::as_str),
            Some("fake-dedicated-agy-key")
        );
        assert!(!env_agy_ded.contains_key("ORCA_AGY_DEDICATED_KEY"));
        assert!(!env_agy_ded.contains_key("ANTHROPIC_API_KEY"));
        assert!(!env_agy_ded.contains_key("OPENAI_API_KEY"));

        // 2d. `claude` gets NONE by default, and ONLY `ANTHROPIC_API_KEY` when opted in.
        let env_claude_off = run_env_with_helper(HarnessKind::Claude, &agy_opt_in, &env_file);
        assert!(!env_claude_off.contains_key("GEMINI_API_KEY"));
        assert!(!env_claude_off.contains_key("ANTHROPIC_API_KEY"));
        assert!(!env_claude_off.contains_key("OPENAI_API_KEY"));
        assert_eq!(
            env_claude_off.get("SSH_AUTH_SOCK").map(String::as_str),
            Some("/tmp/test-interactive-ssh.sock")
        );

        let claude_opt_in = SandboxConfig {
            claude_pass_anthropic_api_key: true,
            ..SandboxConfig::default()
        };
        let env_claude_on = run_env_with_helper(HarnessKind::Claude, &claude_opt_in, &env_file);
        assert_eq!(
            env_claude_on.get("ANTHROPIC_API_KEY").map(String::as_str),
            Some("fake-ant-key-from-env-file")
        );
        assert!(!env_claude_on.contains_key("GEMINI_API_KEY"));
        assert!(!env_claude_on.contains_key("OPENAI_API_KEY"));
        assert_eq!(
            env_claude_on.get("GH_TOKEN").map(String::as_str),
            Some("interactive-gh-token-must-be-preserved")
        );

        // 2e. `codex` gets NONE by default, and ONLY `OPENAI_API_KEY` when opted in.
        let env_codex_off = run_env_with_helper(HarnessKind::Codex, &claude_opt_in, &env_file);
        assert!(!env_codex_off.contains_key("GEMINI_API_KEY"));
        assert!(!env_codex_off.contains_key("ANTHROPIC_API_KEY"));
        assert!(!env_codex_off.contains_key("OPENAI_API_KEY"));

        let codex_opt_in = SandboxConfig {
            codex_pass_openai_api_key: true,
            ..SandboxConfig::default()
        };
        let env_codex_on = run_env_with_helper(HarnessKind::Codex, &codex_opt_in, &env_file);
        assert_eq!(
            env_codex_on.get("OPENAI_API_KEY").map(String::as_str),
            Some("fake-oai-key-from-env-file")
        );
        assert!(!env_codex_on.contains_key("GEMINI_API_KEY"));
        assert!(!env_codex_on.contains_key("ANTHROPIC_API_KEY"));
        assert_eq!(
            env_codex_on.get("SSH_AUTH_SOCK").map(String::as_str),
            Some("/tmp/test-interactive-ssh.sock")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn brain_and_glow_cli_subcommands_parse_and_offline_fallback_work() {
        // 1. `orca-ctl brain status|list|set` parsing
        let cli_status = Cli::try_parse_from(["orca-ctl", "brain", "status"]).unwrap();
        assert!(matches!(
            cli_status.command,
            Command::Brain {
                action: BrainAction::Status
            }
        ));

        let cli_list = Cli::try_parse_from(["orca-ctl", "--json", "brain", "list"]).unwrap();
        assert!(cli_list.json);
        assert!(matches!(
            cli_list.command,
            Command::Brain {
                action: BrainAction::List
            }
        ));

        let cli_set =
            Cli::try_parse_from(["orca-ctl", "brain", "set", "anthropic", "claude-haiku-5-5"])
                .unwrap();
        assert!(matches!(
            cli_set.command,
            Command::Brain {
                action: BrainAction::Set {
                    ref provider,
                    ref model,
                }
            } if provider == "anthropic" && model == "claude-haiku-5-5"
        ));

        // 2. `orca-ctl glow status|set|cycle` parsing
        let cli_glow_status = Cli::try_parse_from(["orca-ctl", "glow", "status"]).unwrap();
        assert!(matches!(
            cli_glow_status.command,
            Command::Glow {
                action: GlowAction::Status
            }
        ));

        let cli_glow_set = Cli::try_parse_from(["orca-ctl", "glow", "set", "edge"]).unwrap();
        assert!(matches!(
            cli_glow_set.command,
            Command::Glow {
                action: GlowAction::Set { ref mode }
            } if mode == "edge"
        ));

        let cli_glow_cycle = Cli::try_parse_from(["orca-ctl", "glow", "cycle"]).unwrap();
        assert!(matches!(
            cli_glow_cycle.command,
            Command::Glow {
                action: GlowAction::Cycle
            }
        ));

        // 3. GlowMode validation & cycle sequence (`pill -> edge -> off -> pill`).
        assert_eq!(GlowMode::from_str("pill").unwrap(), GlowMode::Pill);
        assert_eq!(GlowMode::from_str("EDGE").unwrap(), GlowMode::Edge);
        assert_eq!(GlowMode::from_str("off").unwrap(), GlowMode::Off);
        assert!(GlowMode::from_str("sparkle").is_err());
        assert_eq!(GlowMode::Pill.next_cycle(), GlowMode::Edge);
        assert_eq!(GlowMode::Edge.next_cycle(), GlowMode::Off);
        assert_eq!(GlowMode::Off.next_cycle(), GlowMode::Pill);

        // 4. Offline fallback for BrainStatus & GlowStatus reads config.toml cleanly.
        let dir =
            std::env::temp_dir().join(format!("orca-ctl-brain-glow-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("config.toml");
        let db_path = dir.join("ledger.db");
        std::fs::write(
            &cfg_path,
            "[brain]\nprovider = \"anthropic\"\nmodel = \"claude-sonnet-5-5\"\n\n[ui]\nglow_mode = \"edge\"\n",
        )
        .unwrap();

        let brain_offline = offline_ledger_fallback(
            &db_path,
            &cfg_path,
            &JobsConfig::default(),
            &IpcRequest::BrainStatus,
        )
        .expect("BrainStatus must support offline fallback")
        .unwrap();
        match brain_offline {
            IpcResponse::BrainStatus {
                provider,
                model,
                label,
                options,
                ..
            } => {
                assert_eq!(provider, "anthropic");
                assert_eq!(model, "claude-sonnet-5-5");
                assert_eq!(label, "Claude Sonnet 5.5");
                assert_eq!(options.len(), 6);
                let rendered =
                    format_brain_status_report(&provider, &model, &label, true, &options);
                assert!(rendered.contains("Claude Sonnet 5.5"));
                assert!(rendered.contains("* anthropic"));
            }
            other => panic!("expected BrainStatus, got {other:?}"),
        }

        let glow_offline = offline_ledger_fallback(
            &db_path,
            &cfg_path,
            &JobsConfig::default(),
            &IpcRequest::GlowStatus,
        )
        .expect("GlowStatus must support offline fallback")
        .unwrap();
        assert!(matches!(
            glow_offline,
            IpcResponse::GlowStatus {
                mode: GlowMode::Edge
            }
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn glow_cycle_round_trips_pill_edge_off_pill_over_live_ipc() {
        use orca::ipc::IpcServer;
        use std::sync::{Arc, Mutex};
        use tokio_util::sync::CancellationToken;

        let dir =
            std::env::temp_dir().join(format!("orca-ctl-glow-cycle-{}", uuid::Uuid::new_v4()));
        let sock = dir.join("orca.sock");
        let server = IpcServer::bind(&sock).await.unwrap();
        let current_mode = Arc::new(Mutex::new(GlowMode::Pill));
        let srv_mode = Arc::clone(&current_mode);
        let shutdown = CancellationToken::new();
        let srv_shutdown = shutdown.clone();
        let task = tokio::spawn(async move {
            server
                .serve(srv_shutdown, move |req| {
                    let mode_lock = Arc::clone(&srv_mode);
                    async move {
                        match req {
                            IpcRequest::GlowStatus => IpcResponse::GlowStatus {
                                mode: *mode_lock.lock().unwrap(),
                            },
                            IpcRequest::SetGlowMode { mode } => {
                                *mode_lock.lock().unwrap() = mode;
                                IpcResponse::GlowStatus { mode }
                            }
                            _ => IpcResponse::Error {
                                message: "unexpected".to_string(),
                            },
                        }
                    }
                })
                .await
                .unwrap();
        });

        // Cycle 1: pill -> edge
        assert_eq!(handle_glow_cycle(&sock, false).await, ExitCode::SUCCESS);
        assert_eq!(*current_mode.lock().unwrap(), GlowMode::Edge);

        // Cycle 2: edge -> off
        assert_eq!(handle_glow_cycle(&sock, true).await, ExitCode::SUCCESS);
        assert_eq!(*current_mode.lock().unwrap(), GlowMode::Off);

        // Cycle 3: off -> pill
        assert_eq!(handle_glow_cycle(&sock, false).await, ExitCode::SUCCESS);
        assert_eq!(*current_mode.lock().unwrap(), GlowMode::Pill);

        shutdown.cancel();
        task.await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn mode_cli_subcommands_offline_fallback_and_cycle_round_trip() {
        use orca::ipc::IpcServer;
        use std::sync::{Arc, Mutex};
        use tokio_util::sync::CancellationToken;

        // 1. CLI parsing for `orca-ctl mode status|set|cycle`.
        let cli_status = Cli::try_parse_from(["orca-ctl", "mode", "status"]).unwrap();
        assert!(matches!(
            cli_status.command,
            Command::Mode {
                action: ModeAction::Status
            }
        ));
        let cli_set = Cli::try_parse_from(["orca-ctl", "mode", "set", "local"]).unwrap();
        assert!(matches!(
            cli_set.command,
            Command::Mode {
                action: ModeAction::Set { ref mode }
            } if mode == "local"
        ));
        let cli_cycle = Cli::try_parse_from(["orca-ctl", "mode", "cycle"]).unwrap();
        assert!(matches!(
            cli_cycle.command,
            Command::Mode {
                action: ModeAction::Cycle
            }
        ));

        // 2. Offline fallback for ModeStatus reads [runtime] cleanly from config.toml.
        let dir = std::env::temp_dir().join(format!("orca-ctl-mode-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("config.toml");
        let db_path = dir.join("ledger.db");
        std::fs::write(
            &cfg_path,
            "[brain]\nprovider = \"anthropic\"\nmodel = \"claude-sonnet-5-5\"\n\n[runtime]\nmode = \"local\"\nlocal_base_url = \"http://127.0.0.1:11434/v1\"\nlocal_model = \"ollama/qwen3:8b\"\n",
        )
        .unwrap();
        let mode_offline = offline_ledger_fallback(
            &db_path,
            &cfg_path,
            &JobsConfig::default(),
            &IpcRequest::ModeStatus,
        )
        .expect("ModeStatus must support offline fallback")
        .unwrap();
        match mode_offline {
            IpcResponse::ModeStatus {
                mode,
                label,
                local_available,
                ..
            } => {
                assert_eq!(mode, RuntimeMode::Local);
                assert_eq!(label, "Local · Ollama");
                assert!(local_available);
            }
            other => panic!("expected ModeStatus, got {other:?}"),
        }
        let brain_offline = offline_ledger_fallback(
            &db_path,
            &cfg_path,
            &JobsConfig::default(),
            &IpcRequest::BrainStatus,
        )
        .expect("BrainStatus must support offline fallback")
        .unwrap();
        match brain_offline {
            IpcResponse::BrainStatus {
                provider,
                model,
                configured,
                ..
            } => {
                assert_eq!(provider, "openai_compatible");
                assert_eq!(model, "ollama/qwen3:8b");
                assert!(configured);
            }
            other => panic!("expected BrainStatus, got {other:?}"),
        }

        // 3. Live `orca-ctl mode cycle` cycles Local -> Hybrid -> Cloud -> Local over IPC.
        let sock = dir.join("orca.sock");
        let server = IpcServer::bind(&sock).await.unwrap();
        let current_mode = Arc::new(Mutex::new(RuntimeMode::Local));
        let srv_mode = Arc::clone(&current_mode);
        let shutdown = CancellationToken::new();
        let srv_shutdown = shutdown.clone();
        let task = tokio::spawn(async move {
            server
                .serve(srv_shutdown, move |req| {
                    let mode_lock = Arc::clone(&srv_mode);
                    async move {
                        match req {
                            IpcRequest::ModeStatus => {
                                let m = *mode_lock.lock().unwrap();
                                IpcResponse::ModeStatus {
                                    mode: m,
                                    label: m.display_label().to_string(),
                                    local_available: true,
                                    cloud_live_available: true,
                                    continuing_jobs: Vec::new(),
                                }
                            }
                            IpcRequest::SetMode { mode } => {
                                *mode_lock.lock().unwrap() = mode;
                                IpcResponse::ModeStatus {
                                    mode,
                                    label: mode.display_label().to_string(),
                                    local_available: true,
                                    cloud_live_available: true,
                                    continuing_jobs: Vec::new(),
                                }
                            }
                            _ => IpcResponse::Error {
                                message: "unexpected".to_string(),
                            },
                        }
                    }
                })
                .await
                .unwrap();
        });

        assert_eq!(handle_mode_cycle(&sock, false).await, ExitCode::SUCCESS);
        assert_eq!(*current_mode.lock().unwrap(), RuntimeMode::Hybrid);

        assert_eq!(handle_mode_cycle(&sock, true).await, ExitCode::SUCCESS);
        assert_eq!(*current_mode.lock().unwrap(), RuntimeMode::Cloud);

        assert_eq!(handle_mode_cycle(&sock, false).await, ExitCode::SUCCESS);
        assert_eq!(*current_mode.lock().unwrap(), RuntimeMode::Local);

        shutdown.cancel();
        task.await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
