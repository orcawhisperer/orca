use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Mutex;

use thiserror::Error;

use crate::brain::openai::validate_openai_compat_model_id;
use crate::brain::{build_brain_from_config, validate_strict_loopback_base_url};
use crate::fs_safe;
use crate::types::{
    default_config_path, default_ptt_wav_path, default_shell_plugin_manifest_path,
    normalize_brain_effort, validate_anthropic_effort_for_model, BrainConfig, BrainProviderKind,
    Config, GlowMode, RuntimeConfig, RuntimeMode, ALLOWED_LIVE_THINKING_LEVELS,
};
use crate::ui_state::{sanitize_bounded, UiBrainOption, MAX_BRAIN_OPTIONS};

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read config file {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse TOML config {path}: {source}")]
    Parse {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
    #[error("invalid config {path}: {reason}")]
    Validation { path: PathBuf, reason: String },
}

/// Known top-level scalar keys of [`Config`].
const KNOWN_TOP_LEVEL_SCALARS: &[&str] = &["hyprland_escape_submap"];

/// Known keys inside `[usage.pricing_overrides.<model_id>]` (`ModelPricing`).
const KNOWN_MODEL_PRICING_KEYS: &[&str] = &[
    "input_per_1m",
    "output_per_1m",
    "cache_read_per_1m",
    "cache_write_per_1m",
    "web_search_per_call_usd",
    "input_excludes_cache",
];

/// Known section tables and their valid keys on [`Config`].
const KNOWN_CONFIG_SECTIONS: &[(&str, &[&str])] = &[
    (
        "brain",
        &[
            "provider",
            "model",
            "api_key",
            "api_key_env",
            "base_url",
            "anthropic_workspace_id",
            "thinking_level",
            "effort",
            "timeout_secs",
            "max_output_tokens",
            "max_history_turns",
            "history_idle_reset_secs",
            "system_prompt",
            "send_window_title",
        ],
    ),
    (
        "runtime",
        &[
            "mode",
            "local_base_url",
            "local_model",
            "local_fast_answers",
            "local_memory",
            "live_model",
            "live_voice",
            "live_thinking_level",
            "live_idle_timeout_secs",
            "live_proactive_screen",
            "duplex_preview",
        ],
    ),
    (
        "gemini",
        &[
            "api_key",
            "api_key_file",
            "model",
            "thinking_level",
            "max_history_turns",
            "history_idle_reset_secs",
            "thread_idle_secs",
            "max_tool_rounds",
            "timeout_secs",
            "api_base_url",
            "system_prompt",
            "send_window_title",
            "send_open_apps",
            "allowed_url_hosts",
        ],
    ),
    (
        "decisions",
        &[
            "enabled",
            "model",
            "timeout_ms",
            "reflex_noul_threshold",
            "reflex_choice_confidence",
            "discourse_confidence",
            "edit_veto_threshold",
        ],
    ),
    (
        "audio",
        &[
            "sample_rate_hz",
            "capture_target",
            "playback_target",
            "chimes_enabled",
            "chime_volume",
            "ptt_wav_path",
            "min_ptt_duration_ms",
            "duck_on_listen",
            "duck_volume_pct",
        ],
    ),
    (
        "asr",
        &[
            "backend",
            "models_dir",
            "ort_dylib_path",
            "idle_unload_secs",
            "intra_threads",
            "superwhisper_bin",
            "timeout_secs",
        ],
    ),
    (
        "wake",
        &[
            "enabled",
            "full_assistant",
            "models_dir",
            "ort_dylib_path",
            "wake_model",
            "fallback_wake_model",
            "threshold",
            "vad_threshold",
            "trailing_silence_ms",
            "pre_buffer_ms",
            "max_command_ms",
        ],
    ),
    (
        "tts",
        &[
            "engine",
            "models_dir",
            "ort_dylib_path",
            "kokoro_model",
            "kokoro_voices",
            "voice",
            "speed",
            "intra_threads",
            "idle_unload_secs",
            "piper_bin",
            "piper_model",
        ],
    ),
    ("ipc", &["socket_path"]),
    (
        "ledger",
        &[
            "db_path",
            "privacy_mode",
            "save_turn_text",
            "retention_days",
        ],
    ),
    (
        "notifications",
        &[
            "enabled",
            "replace_id",
            "suppress_toasts_when_plugin_present",
        ],
    ),
    (
        "jobs",
        &[
            "enabled",
            "default_harness",
            "max_concurrent",
            "announce_on_complete",
            "default_workdir",
            "allowed_workdirs",
            "project_aliases",
            "job_timeout_secs",
            "idle_timeout_secs",
            "require_execute_approval",
            "isolate_git_worktree",
            "usage_dir",
            "worker_sandbox",
            "agy_pass_gemini_api_key",
            "agy_gemini_api_key_env",
            "claude_pass_anthropic_api_key",
            "codex_pass_openai_api_key",
            "isolate_worker_loopback",
        ],
    ),
    ("events", &["crash_triage_enabled", "crash_cooldown_secs"]),
    (
        "browser",
        &[
            "enabled",
            "socket_path",
            "rpc_timeout_ms",
            "max_steps",
            "planner",
            "approval_threshold",
            "injection_threshold",
            "screenshot_on_high_risk",
            "voice_post_review",
        ],
    ),
    (
        "duplex",
        &[
            "auto_followup_on_question",
            "conversation_mode_default",
            "followup_listen_timeout_ms",
            "speech_end_silence_ms",
            "semantic_endpointing_enabled",
            "semantic_extra_wait_ms",
            "semantic_max_extensions",
            "post_tts_decay_ms",
            "barge_in_enabled",
            "barge_in_require_aec",
            "barge_in_headset_only",
            "barge_in_min_speech_ms",
            "barge_in_pre_roll_ms",
            "barge_in_vad_threshold",
            "barge_in_min_rms",
            "barge_in_aec_warmup_ms",
            "vad_threshold",
            "max_continuous_turns",
        ],
    ),
    (
        "files",
        &[
            "enabled",
            "db_path",
            "roots",
            "index_document_text",
            "watch_enabled",
            "max_watches",
            "max_pdf_bytes",
            "max_text_preview_chars",
        ],
    ),
    (
        "embeddings",
        &[
            "enabled",
            "models_dir",
            "ort_dylib_path",
            "model_filename",
            "vocab_filename",
            "intra_threads",
            "max_seq_len",
            "idle_unload_secs",
            "max_embedded_files",
            "max_embedded_memories",
        ],
    ),
    ("ui", &["glow_mode"]),
    (
        "usage",
        &[
            "gemini_flash_lite_prompt_per_1m",
            "gemini_flash_lite_completion_per_1m",
            "gemini_flash_prompt_per_1m",
            "gemini_flash_completion_per_1m",
            "flash_lite_prompt_per_1m",
            "flash_lite_completion_per_1m",
            "flash_prompt_per_1m",
            "flash_completion_per_1m",
            "decision_prompt_per_1m",
            "decision_completion_per_1m",
            "decision_per_call_fallback_usd",
            "web_search_per_call_usd",
            "screen_inspect_per_call_usd",
            "pricing_overrides",
        ],
    ),
];

/// Walks `raw_toml` as a parsed [`toml::Table`] and returns a sorted list of dotted keys that do
/// not correspond to any known [`Config`] section or field (e.g. `"ui.glow_mod"`, `"brain.efort"`).
///
/// Designed to surface typos as warnings without ever failing config load, so downgrades across
/// Orca versions never break startup. Returns an empty `Vec` if `raw_toml` is not valid TOML
/// (syntax errors are reported separately by [`load_config`]).
pub fn find_unknown_config_keys(raw_toml: &str) -> Vec<String> {
    let Ok(table) = toml::from_str::<toml::Table>(raw_toml) else {
        return Vec::new();
    };

    let mut unknown = Vec::new();
    for (top_key, top_val) in &table {
        if KNOWN_TOP_LEVEL_SCALARS.contains(&top_key.as_str()) {
            continue;
        }
        let Some((_, known_fields)) = KNOWN_CONFIG_SECTIONS
            .iter()
            .find(|(section, _)| *section == top_key.as_str())
        else {
            unknown.push(top_key.clone());
            continue;
        };

        if let toml::Value::Table(section_table) = top_val {
            for (field_key, field_val) in section_table {
                if !known_fields.contains(&field_key.as_str()) {
                    unknown.push(format!("{top_key}.{field_key}"));
                    continue;
                }
                if top_key == "usage" && field_key == "pricing_overrides" {
                    if let toml::Value::Table(overrides_table) = field_val {
                        for (model_key, model_val) in overrides_table {
                            if let toml::Value::Table(model_table) = model_val {
                                for pricing_field in model_table.keys() {
                                    if !KNOWN_MODEL_PRICING_KEYS.contains(&pricing_field.as_str()) {
                                        unknown.push(format!(
                                            "usage.pricing_overrides.{model_key}.{pricing_field}"
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    unknown.sort();
    unknown
}

/// Loads `Config` from `path_override`, `ORCA_CONFIG`, or `~/.config/orca/config.toml`,
/// then applies environment variable overrides (`GEMINI_API_KEY`, active `[brain]` API key env
/// var, `ORCA_GEMINI_MODEL`, `ORCA_SOCKET_PATH`, `ORCA_LEDGER_DB`, `ORCA_FILE_INDEX_DB`,
/// `ORCA_MODELS_DIR`, `ORT_DYLIB_PATH`, `ORCA_BROWSER_SOCKET`).
///
/// Missing default config files fall back cleanly to `Config::default()`.
/// Explicit `path_override` files must exist.
pub fn load_config(path_override: Option<&Path>) -> Result<Config, ConfigError> {
    load_config_inner(path_override, true)
}

/// Strictly read-only variant of [`load_config`] that never creates directories or mutates
/// permissions under `~/.config/`.
pub fn load_config_read_only(path_override: Option<&Path>) -> Result<Config, ConfigError> {
    load_config_inner(path_override, false)
}

impl Config {
    /// Loads the effective Orca configuration read-only, falling back cleanly to
    /// `Config::default()` if no config file exists or cannot be parsed.
    pub fn load_or_default() -> Self {
        load_config_read_only(None).unwrap_or_default()
    }
}

fn load_config_inner(
    path_override: Option<&Path>,
    create_default_dir: bool,
) -> Result<Config, ConfigError> {
    let env_config = std::env::var_os("ORCA_CONFIG")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);

    let (config_path, must_exist, is_default_location) = if let Some(p) = path_override {
        (expand_tilde(p), true, false)
    } else if let Some(p) = env_config {
        (expand_tilde(&p), true, false)
    } else {
        (default_config_path(), false, true)
    };

    if is_default_location && create_default_dir {
        let _ = ensure_config_dir_for(&config_path);
    }

    let mut cfg = if config_path.exists() {
        let raw = std::fs::read_to_string(&config_path).map_err(|source| ConfigError::Io {
            path: config_path.clone(),
            source,
        })?;
        toml::from_str::<Config>(&raw).map_err(|source| ConfigError::Parse {
            path: config_path.clone(),
            source,
        })?
    } else if must_exist {
        return Err(ConfigError::Io {
            path: config_path,
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "config file not found"),
        });
    } else {
        Config::default()
    };

    load_gemini_key_file(&mut cfg).map_err(|reason| ConfigError::Validation {
        path: config_path.clone(),
        reason: reason.into(),
    })?;
    apply_env_overrides(&mut cfg, |k| std::env::var(k).ok());
    expand_config_paths(&mut cfg);
    validate_config(&mut cfg).map_err(|reason| ConfigError::Validation {
        path: config_path.clone(),
        reason,
    })?;
    if let Some(path) = &cfg.gemini.api_key_file {
        crate::proc::register_provider_file(path.clone());
    }
    Ok(cfg)
}

fn normalize_config_values(cfg: &mut Config) {
    cfg.audio.chime_volume = cfg.audio.effective_chime_volume();
    cfg.asr.idle_unload_secs = cfg.asr.effective_idle_unload_secs();
    cfg.asr.intra_threads = cfg.asr.effective_intra_threads();
    cfg.runtime.live_idle_timeout_secs = cfg.runtime.effective_live_idle_timeout_secs();
}

/// Normalizes and validates a parsed [`Config`] (including `[brain]` provider/effort rules and
/// `[runtime]` loopback, model, voice, and thinking-level invariants).
pub fn validate_config(cfg: &mut Config) -> Result<(), String> {
    normalize_config_values(cfg);
    if cfg.jobs.project_aliases.len() > 64
        || cfg.jobs.project_aliases.iter().any(|(alias, project)| {
            !crate::projects::valid_name(alias) || !crate::projects::valid_name(project)
        })
    {
        return Err("jobs.project_aliases accepts up to 64 spoken names mapped to simple project folder names".into());
    }
    validate_brain_config(cfg)?;
    validate_runtime_config(cfg)
}

/// Validates `[runtime].local_base_url` as a strictly loopback HTTP(S) URL
/// (`127.0.0.1`, `::1`, or `localhost`).
pub fn validate_runtime_local_base_url(raw: &str) -> Result<String, String> {
    validate_strict_loopback_base_url(raw, "runtime.local_base_url").map_err(|e| e.to_string())
}

/// Validates `[runtime].live_voice` as a safe ASCII identifier (`1..=64` bytes, `[A-Za-z0-9_-]+`).
pub fn validate_runtime_live_voice(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("runtime.live_voice cannot be empty".to_string());
    }
    if trimmed.len() > 64 {
        return Err(format!(
            "runtime.live_voice '{}' exceeds maximum length of 64 bytes",
            trimmed.chars().take(24).collect::<String>()
        ));
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(format!(
            "invalid runtime.live_voice '{trimmed}' (expected ASCII [A-Za-z0-9_-]+, <= 64 chars)"
        ));
    }
    Ok(trimmed.to_string())
}

/// Validates and normalizes `[runtime].live_thinking_level` (`MINIMAL | LOW | MEDIUM | HIGH`).
pub fn normalize_live_thinking_level(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(
            "runtime.live_thinking_level cannot be empty (expected MINIMAL, LOW, MEDIUM, or HIGH)"
                .to_string(),
        );
    }
    let upper = trimmed.to_ascii_uppercase();
    if ALLOWED_LIVE_THINKING_LEVELS.contains(&upper.as_str()) {
        Ok(upper)
    } else {
        Err(format!(
            "invalid runtime.live_thinking_level '{trimmed}' (expected one of: MINIMAL, LOW, MEDIUM, HIGH)"
        ))
    }
}

/// Validates a live-audio model identifier (`[runtime].live_model`) ensuring safe ASCII path
/// characters without traversal or query injection.
pub fn validate_runtime_live_model_id(raw: &str) -> Result<String, String> {
    let clean = validate_brain_model_id(raw.trim())?;
    if clean == "gemini-live-duplex-1" {
        return Err(
            "For Live Duplex 1, leave live_model unchanged and set runtime.duplex_preview = true"
                .into(),
        );
    }
    if clean.contains("..") || clean.contains('/') || clean.contains('?') || clean.contains('#') {
        return Err(format!(
            "invalid runtime.live_model '{clean}' (cannot contain '..', '/', '?', or '#')"
        ));
    }
    Ok(clean)
}

/// Validates and normalizes all `[runtime]` settings, enforcing strict loopback-only
/// `local_base_url`, validated `local_model` / `live_model`, safe `live_voice`, allowed
/// `live_thinking_level`, and clamped `live_idle_timeout_secs` (`10..=300`).
pub fn validate_runtime_config(cfg: &mut Config) -> Result<(), String> {
    cfg.runtime.local_base_url = validate_runtime_local_base_url(&cfg.runtime.local_base_url)?;
    let clean_local_model = validate_brain_model_id(cfg.runtime.local_model.trim())?;
    validate_openai_compat_model_id(&clean_local_model).map_err(|e| e.to_string())?;
    cfg.runtime.local_model = clean_local_model;
    cfg.runtime.live_model = validate_runtime_live_model_id(&cfg.runtime.live_model)?;
    cfg.runtime.live_voice = validate_runtime_live_voice(&cfg.runtime.live_voice)?;
    cfg.runtime.live_thinking_level =
        normalize_live_thinking_level(&cfg.runtime.live_thinking_level)?;
    cfg.runtime.live_idle_timeout_secs = cfg.runtime.effective_live_idle_timeout_secs();
    Ok(())
}

/// Returns `true` when `[runtime]` has a valid strictly-loopback `local_base_url` and valid
/// `local_model` suitable for zero-cloud [`RuntimeMode::Local`] execution.
pub fn is_local_runtime_configured(cfg: &Config) -> bool {
    validate_runtime_local_base_url(&cfg.runtime.local_base_url).is_ok()
        && validate_brain_model_id(cfg.runtime.local_model.trim()).is_ok()
        && validate_openai_compat_model_id(cfg.runtime.local_model.trim()).is_ok()
}

/// Read an opt-in key through a private file descriptor. Keep paths, bytes,
/// and OS error details out of diagnostics. Never scan the home directory.
fn read_gemini_key_file(path: &Path) -> Result<String, &'static str> {
    use std::io::Read;

    const ACCESS: &str = "gemini.api_key_file must be a readable, owner-only regular file (mode 0600 or 0400) without symlinks";
    const CONTENT: &str = "gemini.api_key_file must contain one key on a single line";
    if !path.is_absolute() {
        return Err("gemini.api_key_file requires an absolute path or ~/path");
    }
    fs_safe::reject_symlink_ancestors(path).map_err(|_| ACCESS)?;
    let file = fs_safe::open_file_nofollow(path).map_err(|_| ACCESS)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let meta = file.metadata().map_err(|_| ACCESS)?;
        if meta.uid() != fs_safe::current_euid()
            || !matches!(meta.mode() & 0o7777, 0o400 | 0o600)
            || meta.nlink() != 1
        {
            return Err(ACCESS);
        }
    }
    let mut key = String::new();
    file.take(515)
        .read_to_string(&mut key)
        .map_err(|_| CONTENT)?;
    if key.ends_with('\n') {
        key.pop();
        if key.ends_with('\r') {
            key.pop();
        }
    }
    if key.is_empty()
        || key.len() > 512
        || !key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    {
        return Err(CONTENT);
    }
    Ok(key)
}

fn load_gemini_key_file(cfg: &mut Config) -> Result<(), &'static str> {
    if let Some(path) = cfg.gemini.api_key_file.as_deref() {
        if !cfg.gemini.targets_google() {
            return Err("gemini.api_key_file requires Google's Gemini endpoint. Configure brain.api_key_env for a gateway.");
        }
        let expanded = expand_tilde(path);
        cfg.gemini.api_key = Some(read_gemini_key_file(&expanded)?);
        cfg.gemini.api_key_file = Some(
            std::fs::canonicalize(&expanded)
                .map_err(|_| "gemini.api_key_file disappeared while reading it")?,
        );
    }
    Ok(())
}

/// Only credentials associated with Google may reach the separate Live
/// endpoint. A proxy's own key belongs to the proxy even in Cloud mode.
pub fn google_live_key<F>(
    cfg: &Config,
    startup_gemini_api_key: Option<&str>,
    get_env: F,
) -> Option<String>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(key) = get_env("GEMINI_API_KEY").filter(|key| !key.trim().is_empty()) {
        return Some(key.trim().to_string());
    }
    if cfg.gemini.targets_google() {
        if let Some(key) = [cfg.gemini.api_key.as_deref(), startup_gemini_api_key]
            .into_iter()
            .flatten()
            .map(str::trim)
            .find(|key| !key.is_empty())
        {
            return Some(key.to_string());
        }
    }
    if cfg.effective_brain_provider() == BrainProviderKind::Gemini
        && cfg.brain_base_url_allows_default_key()
    {
        return cfg.effective_brain_api_key();
    }
    None
}

/// Returns `true` when a Gemini API key is configured (via `GEMINI_API_KEY`, `[gemini].api_key`,
/// startup config key, or Gemini `[brain].api_key`) and `[runtime].live_model` is valid for
/// [`RuntimeMode::Cloud`].
pub fn is_cloud_live_configured_with_env<F>(
    cfg: &Config,
    startup_gemini_api_key: Option<&str>,
    get_env: F,
) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    validate_runtime_live_model_id(&cfg.runtime.live_model).is_ok()
        && google_live_key(cfg, startup_gemini_api_key, get_env).is_some()
}

/// Process-environment convenience wrapper around [`is_cloud_live_configured_with_env`].
pub fn is_cloud_live_configured(cfg: &Config) -> bool {
    is_cloud_live_configured_with_env(cfg, None, |k| std::env::var(k).ok())
}

/// Formats a bounded, sanitized UI label for the active runtime mode (e.g. `"Local · Ollama"`,
/// `"Hybrid · Claude Sonnet 5.5"`, `"Cloud · Gemini 4 Live"`).
pub fn format_runtime_mode_label(
    mode: RuntimeMode,
    active_brain_label: &str,
    runtime: &RuntimeConfig,
) -> String {
    match mode {
        RuntimeMode::Local => {
            let raw = runtime.local_model.trim();
            let lower = raw.to_ascii_lowercase();
            let detail =
                if lower.starts_with("ollama/") || runtime.local_base_url.contains(":11434") {
                    "Ollama".to_string()
                } else {
                    let tail = raw.strip_prefix("local/").unwrap_or(raw).trim();
                    if tail.is_empty() || tail.eq_ignore_ascii_case("default") {
                        "Local LLM".to_string()
                    } else {
                        sanitize_bounded(tail, 48)
                    }
                };
            sanitize_bounded(&format!("Local · {detail}"), 96)
        }
        RuntimeMode::Hybrid => {
            let clean = sanitize_bounded(active_brain_label, 64);
            if clean.is_empty() {
                "Hybrid".to_string()
            } else {
                sanitize_bounded(&format!("Hybrid · {clean}"), 96)
            }
        }
        RuntimeMode::Cloud => {
            let raw = runtime.live_model.trim();
            let detail = if raw.eq_ignore_ascii_case("gemini-4-live") {
                "Gemini 4 Live".to_string()
            } else {
                let clean = sanitize_bounded(raw, 48);
                if clean.is_empty() {
                    "Gemini Live".to_string()
                } else {
                    clean
                }
            };
            sanitize_bounded(&format!("Cloud · {detail}"), 96)
        }
    }
}

/// Validates and normalizes `[brain]` fields (including `[brain].effort` against allowed values
/// and Claude thinking-mode constraints).
pub fn validate_brain_config(cfg: &mut Config) -> Result<(), String> {
    let normalized_effort = if cfg.effective_brain_provider() == BrainProviderKind::Anthropic {
        let effective_model = cfg.effective_brain_model();
        validate_anthropic_effort_for_model(&effective_model, cfg.brain.effort.as_deref())?
    } else {
        normalize_brain_effort(cfg.brain.effort.as_deref())?
    };
    cfg.brain.effort = normalized_effort;
    Ok(())
}

/// Pure helper applying only `[brain]` / `[gemini]` credential and workspace environment
/// overrides without touching unrelated sections (`ipc`, `ledger`, `files`, `wake`, `tts`,
/// `embeddings`, `browser`).
fn apply_brain_env_overrides<F>(cfg: &mut Config, get_env: F)
where
    F: Fn(&str) -> Option<String>,
{
    if cfg.gemini.targets_google() {
        if let Some(key) = get_env("GEMINI_API_KEY").filter(|v| !v.trim().is_empty()) {
            cfg.gemini.api_key = Some(key.trim().to_string());
        }
    }
    if let Some(raw_brain_key) = cfg.brain.api_key.take() {
        let trimmed = raw_brain_key.trim();
        if !trimmed.is_empty() {
            cfg.brain.api_key = Some(trimmed.to_string());
        }
    }
    if cfg.brain.api_key.is_none() {
        if let Some(env_name) = cfg.effective_brain_api_key_env() {
            if let Some(key) = get_env(&env_name).filter(|v| !v.trim().is_empty()) {
                cfg.brain.api_key = Some(key.trim().to_string());
            }
        }
    }
    if let Some(raw_ws) = cfg.brain.anthropic_workspace_id.take() {
        let trimmed = raw_ws.trim();
        if !trimmed.is_empty() {
            cfg.brain.anthropic_workspace_id = Some(trimmed.to_string());
        }
    }
    if cfg.brain.anthropic_workspace_id.is_none()
        && cfg.effective_brain_provider() == BrainProviderKind::Anthropic
        && cfg.brain_base_url_allows_default_key()
    {
        if let Some(ws) = get_env("ANTHROPIC_WORKSPACE_ID").filter(|v| !v.trim().is_empty()) {
            cfg.brain.anthropic_workspace_id = Some(ws.trim().to_string());
        }
    }
}

/// Pure helper used by `load_config` and unit tests so env overrides can be tested
/// without mutating global process environment state.
pub fn apply_env_overrides<F>(cfg: &mut Config, get_env: F)
where
    F: Fn(&str) -> Option<String>,
{
    apply_brain_env_overrides(cfg, &get_env);
    if let Some(model) = get_env("ORCA_GEMINI_MODEL").filter(|v| !v.trim().is_empty()) {
        cfg.gemini.model = model.trim().to_string();
    }
    if let Some(sock) = get_env("ORCA_SOCKET_PATH").filter(|v| !v.trim().is_empty()) {
        cfg.ipc.socket_path = PathBuf::from(sock.trim());
    }
    if let Some(db) = get_env("ORCA_LEDGER_DB").filter(|v| !v.trim().is_empty()) {
        cfg.ledger.db_path = PathBuf::from(db.trim());
    }
    if let Some(file_db) = get_env("ORCA_FILE_INDEX_DB").filter(|v| !v.trim().is_empty()) {
        cfg.files.db_path = PathBuf::from(file_db.trim());
    }
    if let Some(models) = get_env("ORCA_MODELS_DIR").filter(|v| !v.trim().is_empty()) {
        let p = PathBuf::from(models.trim());
        cfg.asr.models_dir = p.join("asr");
        cfg.wake.models_dir = p.clone();
        cfg.tts.models_dir = p.clone();
        cfg.embeddings.models_dir = p;
    }
    if let Some(ort) = get_env("ORT_DYLIB_PATH").filter(|v| !v.trim().is_empty()) {
        let p = PathBuf::from(ort.trim());
        cfg.asr.ort_dylib_path = p.clone();
        cfg.wake.ort_dylib_path = p.clone();
        cfg.tts.ort_dylib_path = p.clone();
        cfg.embeddings.ort_dylib_path = p;
    }
    if let Some(browser_sock) = get_env("ORCA_BROWSER_SOCKET").filter(|v| !v.trim().is_empty()) {
        cfg.browser.socket_path = Some(browser_sock.trim().to_string());
    }
}

/// Ensures a private Orca directory (e.g. `~/.config/orca`, `~/.local/state/orca`) exists
/// with owner-only `0o700` permissions on Unix.
pub fn ensure_private_dir(dir: &Path) -> std::io::Result<()> {
    if dir.as_os_str().is_empty() {
        return Ok(());
    }
    std::fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// Ensures the parent directory of `config_path` exists with `0o700` permissions when it is
/// newly created or is a dedicated `orca` config directory.
pub fn ensure_config_dir_for(config_path: &Path) -> std::io::Result<()> {
    let Some(parent) = config_path.parent() else {
        return Ok(());
    };
    if parent.as_os_str().is_empty() {
        return Ok(());
    }
    let existed = parent.exists();
    std::fs::create_dir_all(parent)?;
    #[cfg(unix)]
    if !existed || parent.file_name().and_then(|n| n.to_str()) == Some("orca") {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// Resolve the effective Push-to-Talk WAV capture path.
pub fn ptt_wav_path(cfg: &Config) -> PathBuf {
    cfg.audio
        .ptt_wav_path
        .clone()
        .map(|p| expand_tilde(&p))
        .unwrap_or_else(default_ptt_wav_path)
}

/// Returns `true` when the native `orca.presence` omarchy-shell plugin manifest exists.
pub fn is_shell_presence_plugin_present() -> bool {
    is_shell_presence_plugin_present_at(&default_shell_plugin_manifest_path())
}

/// Testable helper checking whether the shell plugin manifest exists at `manifest_path`.
pub fn is_shell_presence_plugin_present_at(manifest_path: &Path) -> bool {
    manifest_path.is_file()
}

/// Evaluates whether `orcad` should send desktop notification toasts given config and plugin presence.
pub fn should_send_desktop_toast(
    cfg: &crate::types::NotificationsConfig,
    plugin_present: bool,
) -> bool {
    cfg.enabled && !(cfg.suppress_toasts_when_plugin_present && plugin_present)
}

/// Expand leading `~` or `~/` using `$HOME`.
pub fn expand_tilde(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    if s == "~" {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home);
        }
    } else if let Some(rest) = s.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    path.to_path_buf()
}

fn expand_config_paths(cfg: &mut Config) {
    if let Some(ref p) = cfg.audio.ptt_wav_path {
        cfg.audio.ptt_wav_path = Some(expand_tilde(p));
    }
    cfg.asr.models_dir = expand_tilde(&cfg.asr.models_dir);
    cfg.asr.ort_dylib_path = expand_tilde(&cfg.asr.ort_dylib_path);
    cfg.wake.models_dir = expand_tilde(&cfg.wake.models_dir);
    cfg.wake.ort_dylib_path = expand_tilde(&cfg.wake.ort_dylib_path);
    cfg.tts.models_dir = expand_tilde(&cfg.tts.models_dir);
    cfg.tts.ort_dylib_path = expand_tilde(&cfg.tts.ort_dylib_path);
    cfg.embeddings.models_dir = expand_tilde(&cfg.embeddings.models_dir);
    cfg.embeddings.ort_dylib_path = expand_tilde(&cfg.embeddings.ort_dylib_path);
    cfg.ipc.socket_path = expand_tilde(&cfg.ipc.socket_path);
    cfg.ledger.db_path = expand_tilde(&cfg.ledger.db_path);
    cfg.files.db_path = expand_tilde(&cfg.files.db_path);
    cfg.files.roots = cfg
        .files
        .roots
        .iter()
        .filter_map(|r| {
            let trimmed = r.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(
                    expand_tilde(Path::new(trimmed))
                        .to_string_lossy()
                        .into_owned(),
                )
            }
        })
        .collect();
    if let Some(ref p) = cfg.jobs.default_workdir {
        cfg.jobs.default_workdir = Some(expand_tilde(p));
    }
    if let Some(ref p) = cfg.jobs.usage_dir {
        cfg.jobs.usage_dir = Some(expand_tilde(p));
    }
    cfg.jobs.allowed_workdirs = cfg
        .jobs
        .allowed_workdirs
        .iter()
        .map(|p| expand_tilde(p))
        .collect();
    if let Some(ref raw) = cfg.browser.socket_path {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            cfg.browser.socket_path = None;
        } else {
            cfg.browser.socket_path = Some(
                expand_tilde(Path::new(trimmed))
                    .to_string_lossy()
                    .into_owned(),
            );
        }
    }
}

/// Built-in curated brain presets exposed to the Orca Drawer and CLI in stable order:
/// `(provider, model, label, short_label)`.
pub const CURATED_BRAIN_PRESETS: &[(&str, &str, &str, &str)] = &[
    (
        "gemini",
        "gemini-3.5-flash-lite",
        "Gemini 3.5 Flash-Lite",
        "Gemini",
    ),
    (
        "anthropic",
        "claude-haiku-5-5",
        "Claude Haiku 5.5",
        "Haiku 5.5",
    ),
    (
        "anthropic",
        "claude-sonnet-5-5",
        "Claude Sonnet 5.5",
        "Sonnet 5.5",
    ),
    ("openai", "gpt-6-luna", "GPT-6 Luna", "GPT-6 Luna"),
    ("gemini", "gemini-helium", "Gemini Helium", "Helium"),
    (
        "gemini",
        "gemini-3.8-flash",
        "Gemini 3.8 Flash",
        "Gemini 3.8",
    ),
];

/// Validates a brain model identifier (`1..=128` bytes, ASCII printable, no whitespace,
/// control characters, quotes, or backslashes).
pub fn validate_brain_model_id(raw: &str) -> Result<String, String> {
    if raw.is_empty() {
        return Err("brain model cannot be empty".to_string());
    }
    if raw.len() > 128 {
        return Err(format!(
            "brain model '{}' exceeds maximum length of 128 bytes",
            raw.chars().take(32).collect::<String>()
        ));
    }
    if !raw
        .bytes()
        .all(|b| b.is_ascii_graphic() && b != b'"' && b != b'\\')
    {
        return Err(
            "invalid brain model (must be ASCII printable with no whitespace, control characters, quotes, or backslashes)"
                .to_string(),
        );
    }
    Ok(raw.to_string())
}

/// Returns `(label, short_label)` for any `(provider, model)` pair without exposing URLs or secrets.
pub fn brain_model_display_label(provider: &str, model: &str) -> (String, String) {
    let prov = provider.trim().to_ascii_lowercase();
    let trimmed_model = model.trim();
    for &(p, m, label, short_label) in CURATED_BRAIN_PRESETS {
        if prov == p && trimmed_model == m {
            return (label.to_string(), short_label.to_string());
        }
    }
    match (prov.as_str(), trimmed_model) {
        ("anthropic", "claude-opus-5-5") => ("Claude Opus 5.5".to_string(), "Opus 5.5".to_string()),
        _ => {
            let label = sanitize_bounded(trimmed_model, 64);
            let label = if label.is_empty() {
                match prov.as_str() {
                    "gemini" => "Gemini".to_string(),
                    "anthropic" => "Anthropic".to_string(),
                    "openai" => "OpenAI".to_string(),
                    "openai_compatible" => "Local Brain".to_string(),
                    _ => "Default".to_string(),
                }
            } else {
                label
            };
            let tail = trimmed_model
                .rsplit('/')
                .next()
                .filter(|s| !s.is_empty())
                .unwrap_or(&label);
            let short_label = sanitize_bounded(tail, 24);
            let short_label = if short_label.is_empty() {
                label.clone()
            } else {
                short_label
            };
            (label, short_label)
        }
    }
}

/// Builds a validated candidate [`Config`] targeting `(provider, model)` without cross-leaking
/// API keys, custom `api_key_env`, custom `base_url`, or reasoning `effort` from a different
/// provider, while leaving unrelated non-brain config sections untouched.
///
/// - When `startup_brain_cfg` is provided (from disk before env overrides), custom `api_key`,
///   `api_key_env`, and `base_url` are restored ONLY when `provider` matches the startup provider.
/// - When `startup_brain_cfg` is `None`, existing `[brain]` overrides on `base_cfg` are kept ONLY
///   when `provider` matches `base_cfg.effective_brain_provider()`.
/// - Clears `[brain].effort` whenever changing across `BrainProviderKind` boundaries, and when
///   switching Anthropic models if the existing effort is incompatible with the target model
///   (e.g. `xhigh`/`max` when switching to Haiku or Sonnet).
pub fn build_candidate_brain_config<F>(
    base_cfg: &Config,
    startup_brain_cfg: Option<&BrainConfig>,
    startup_gemini_api_key: Option<&str>,
    provider: BrainProviderKind,
    model: &str,
    get_env: F,
) -> Result<Config, String>
where
    F: Fn(&str) -> Option<String>,
{
    let clean_model = validate_brain_model_id(model)?;
    let mut candidate = base_cfg.clone();
    let base_provider = base_cfg.effective_brain_provider();

    if let Some(sb) = startup_brain_cfg {
        let startup_provider = sb.provider.unwrap_or_default();
        // The file is read at startup, never on every model-menu refresh.
        if candidate.gemini.api_key_file.is_none() {
            candidate.gemini.api_key = startup_gemini_api_key
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
        }
        candidate.brain.anthropic_workspace_id = sb.anthropic_workspace_id.clone();
        if provider == startup_provider {
            candidate.brain.api_key = sb.api_key.clone();
            candidate.brain.api_key_env = sb.api_key_env.clone();
            candidate.brain.base_url = sb.base_url.clone();
            candidate.brain.thinking_level = sb.thinking_level.clone();
        } else {
            candidate.brain.api_key = None;
            candidate.brain.api_key_env = None;
            candidate.brain.base_url = None;
            if provider != BrainProviderKind::Gemini {
                candidate.brain.thinking_level = None;
            }
        }
    } else if provider != base_provider {
        candidate.brain.api_key = None;
        candidate.brain.api_key_env = None;
        candidate.brain.base_url = None;
        if provider != BrainProviderKind::Gemini {
            candidate.brain.thinking_level = None;
        }
    }

    if provider != base_provider {
        candidate.brain.effort = None;
    }

    candidate.brain.provider = Some(provider);
    candidate.brain.model = Some(clean_model.clone());

    if provider == BrainProviderKind::Anthropic
        && validate_anthropic_effort_for_model(&clean_model, candidate.brain.effort.as_deref())
            .is_err()
    {
        candidate.brain.effort = None;
    }

    apply_brain_env_overrides(&mut candidate, get_env);
    validate_config(&mut candidate)?;
    Ok(candidate)
}

/// Builds the secret-free list of selectable [`UiBrainOption`] entries from `cfg` using the
/// current process environment, checking availability strictly via [`build_brain_from_config`]
/// and `BrainProvider::is_configured()`.
pub fn build_brain_options(cfg: &Config) -> Vec<UiBrainOption> {
    let active_provider = cfg.effective_brain_provider().as_str().to_string();
    let active_model = cfg.effective_brain_model();
    build_brain_options_with_env(
        cfg,
        None,
        None,
        None,
        (&active_provider, &active_model),
        |k| std::env::var(k).ok(),
    )
}

/// Deterministic, testable builder for `brain_options` supporting custom env lookup and
/// preserving a custom startup/active model option so users can always switch back to it.
pub fn build_brain_options_with_env<F>(
    cfg: &Config,
    startup_brain_cfg: Option<&BrainConfig>,
    startup_gemini_api_key: Option<&str>,
    custom_startup_brain: Option<&(BrainProviderKind, String)>,
    active: (&str, &str),
    get_env: F,
) -> Vec<UiBrainOption>
where
    F: Fn(&str) -> Option<String>,
{
    let mut options: Vec<UiBrainOption> = Vec::with_capacity(CURATED_BRAIN_PRESETS.len() + 2);

    let mut push_option =
        |provider_kind: BrainProviderKind, model: &str, label: String, short_label: String| {
            let provider_str = provider_kind.as_str();
            if options
                .iter()
                .any(|o| o.provider == provider_str && o.model == model)
            {
                return;
            }
            if options.len() >= MAX_BRAIN_OPTIONS {
                return;
            }
            let available = build_candidate_brain_config(
                cfg,
                startup_brain_cfg,
                startup_gemini_api_key,
                provider_kind,
                model,
                &get_env,
            )
            .ok()
            .and_then(|cand| build_brain_from_config(&cand).ok())
            .is_some_and(|(provider, _)| provider.is_configured());

            options.push(UiBrainOption {
                provider: provider_str.to_string(),
                model: model.to_string(),
                label,
                short_label,
                available,
            });
        };

    for &(prov_str, model, label, short_label) in CURATED_BRAIN_PRESETS {
        if let Ok(kind) = BrainProviderKind::from_str(prov_str) {
            push_option(kind, model, label.to_string(), short_label.to_string());
        }
    }

    // Include custom/local startup model if not already in the curated presets.
    if let Some((custom_kind, custom_model)) = custom_startup_brain {
        if validate_brain_model_id(custom_model).is_ok() {
            let (label, short_label) =
                brain_model_display_label(custom_kind.as_str(), custom_model);
            push_option(*custom_kind, custom_model, label, short_label);
        }
    }

    // Include the currently active model if it is a custom model not already listed.
    if let Ok(active_kind) = BrainProviderKind::from_str(active.0) {
        if validate_brain_model_id(active.1).is_ok() {
            let (label, short_label) = brain_model_display_label(active_kind.as_str(), active.1);
            push_option(active_kind, active.1, label, short_label);
        }
    }

    options
}

static CONFIG_PERSIST_LOCK: Mutex<()> = Mutex::new(());

/// Provider-specific `[brain]` keys that MUST be cleared on disk whenever `persist_brain_selection`
/// changes `[brain].provider` across [`BrainProviderKind`] boundaries, preventing stale endpoints,
/// inline credentials, custom env var overrides, or Anthropic-only effort modes from leaking onto
/// the newly selected provider after daemon restart.
const CROSS_PROVIDER_STRIP_KEYS: &[&str] = &["base_url", "api_key", "api_key_env", "effort"];

/// Surgically persists `[brain].provider` and `[brain].model` to `config_path` (`0o600`),
/// preserving all existing comments, formatting, and unrelated sections.
///
/// - When switching within the same [`BrainProviderKind`], sibling `[brain]` keys (`base_url`,
///   `api_key`, `api_key_env`, `anthropic_workspace_id`, etc.) are preserved intact and `effort`
///   is cleared only if incompatible with the target model.
/// - When switching across [`BrainProviderKind`] boundaries (with an absent persisted `provider`
///   defaulting to `gemini`), provider-specific keys (`base_url`, `api_key`, `api_key_env`,
///   `effort`) are surgically removed before atomic rename so restarting `orcad` never leaks the
///   new provider's API key to an old `base_url`, reuses an old inline `api_key`, or sends
///   incompatible effort levels to another provider.
///
/// Refuses symlinks on every existing ancestor directory and target file, creates missing parent
/// directories (`0o700`) and file (`0o600`) when absent, validates the updated TOML parses cleanly
/// and passes [`validate_config`] BEFORE atomic rename, and never writes partial files.
pub fn persist_brain_selection(
    config_path: &Path,
    provider: &str,
    model: &str,
) -> Result<(), ConfigError> {
    let expanded = expand_tilde(config_path);
    let provider_kind =
        BrainProviderKind::from_str(provider).map_err(|reason| ConfigError::Validation {
            path: expanded.clone(),
            reason,
        })?;
    let clean_model = validate_brain_model_id(model).map_err(|reason| ConfigError::Validation {
        path: expanded.clone(),
        reason,
    })?;

    let _guard = CONFIG_PERSIST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let existing = read_existing_config_no_symlink(&expanded)?;

    let persisted_provider = if existing.trim().is_empty() {
        BrainProviderKind::default()
    } else {
        toml::from_str::<Config>(&existing)
            .map_err(|source| ConfigError::Parse {
                path: expanded.clone(),
                source,
            })?
            .effective_brain_provider()
    };
    let cross_provider = provider_kind != persisted_provider;
    let strip_keys: &[&str] = if cross_provider {
        CROSS_PROVIDER_STRIP_KEYS
    } else {
        &[]
    };

    let provider_toml = toml::Value::String(provider_kind.as_str().to_string()).to_string();
    let model_toml = toml::Value::String(clean_model.clone()).to_string();
    let updates = [("provider", provider_toml), ("model", model_toml)];

    let mut updated = surgical_upsert_toml_section_keys(&existing, "brain", &updates);
    for &key in strip_keys {
        updated = surgical_remove_toml_section_key(&updated, "brain", key);
    }

    let matches_expected_brain = |cfg: &Config| -> bool {
        cfg.brain.provider == Some(provider_kind)
            && cfg.brain.model.as_deref() == Some(clean_model.as_str())
            && (!cross_provider
                || (cfg.brain.base_url.is_none()
                    && cfg.brain.api_key.is_none()
                    && cfg.brain.api_key_env.is_none()
                    && cfg.brain.effort.is_none()))
    };

    let mut parsed = match toml::from_str::<Config>(&updated) {
        Ok(cfg) if matches_expected_brain(&cfg) => cfg,
        _ => {
            updated = fallback_table_upsert_string_keys(
                &existing,
                &expanded,
                "brain",
                &[
                    ("provider", provider_kind.as_str()),
                    ("model", clean_model.as_str()),
                ],
                strip_keys,
            )?;
            let cfg = toml::from_str::<Config>(&updated).map_err(|source| ConfigError::Parse {
                path: expanded.clone(),
                source,
            })?;
            if !matches_expected_brain(&cfg) {
                return Err(ConfigError::Validation {
                    path: expanded,
                    reason: "persisted [brain] state did not match expected provider/model"
                        .to_string(),
                });
            }
            cfg
        }
    };

    if let Err(reason) = validate_config(&mut parsed) {
        // When switching within Anthropic to Claude Haiku or Sonnet with an existing Opus-only
        // effort (`xhigh`/`max`), clear ONLY the incompatible `effort` key so the persisted
        // config remains bootable while keeping `base_url`/`api_key_env`/`anthropic_workspace_id`.
        if provider_kind == BrainProviderKind::Anthropic
            && validate_anthropic_effort_for_model(&clean_model, parsed.brain.effort.as_deref())
                .is_err()
        {
            let stripped = surgical_remove_toml_section_key(&updated, "brain", "effort");
            let mut reparsed = match toml::from_str::<Config>(&stripped) {
                Ok(cfg) if matches_expected_brain(&cfg) && cfg.brain.effort.is_none() => {
                    updated = stripped;
                    cfg
                }
                _ => {
                    let removals: Vec<&str> = if cross_provider {
                        CROSS_PROVIDER_STRIP_KEYS.to_vec()
                    } else {
                        vec!["effort"]
                    };
                    updated = fallback_table_upsert_string_keys(
                        &existing,
                        &expanded,
                        "brain",
                        &[
                            ("provider", provider_kind.as_str()),
                            ("model", clean_model.as_str()),
                        ],
                        &removals,
                    )?;
                    toml::from_str::<Config>(&updated).map_err(|source| ConfigError::Parse {
                        path: expanded.clone(),
                        source,
                    })?
                }
            };
            validate_config(&mut reparsed).map_err(|r| ConfigError::Validation {
                path: expanded.clone(),
                reason: r,
            })?;
        } else {
            return Err(ConfigError::Validation {
                path: expanded,
                reason,
            });
        }
    }

    write_atomic_0600_no_symlink(&expanded, updated.as_bytes())
}

/// Surgically persists `[ui].glow_mode` (`"pill" | "edge" | "off"`) to `config_path` (`0o600`),
/// preserving all existing comments, formatting, and unrelated sections.
///
/// Refuses symlinks on every existing ancestor directory and target file, validates the updated
/// TOML parses cleanly and passes [`validate_config`] BEFORE atomic rename.
pub fn persist_glow_mode(config_path: &Path, mode: GlowMode) -> Result<(), ConfigError> {
    let expanded = expand_tilde(config_path);
    let _guard = CONFIG_PERSIST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let existing = read_existing_config_no_symlink(&expanded)?;

    let mode_toml = toml::Value::String(mode.as_str().to_string()).to_string();
    let updates = [("glow_mode", mode_toml)];

    let mut updated = surgical_upsert_toml_section_keys(&existing, "ui", &updates);
    let mut parsed = match toml::from_str::<Config>(&updated) {
        Ok(cfg) if cfg.ui.glow_mode == mode => cfg,
        _ => {
            updated = fallback_table_upsert_string_keys(
                &existing,
                &expanded,
                "ui",
                &[("glow_mode", mode.as_str())],
                &[],
            )?;
            toml::from_str::<Config>(&updated).map_err(|source| ConfigError::Parse {
                path: expanded.clone(),
                source,
            })?
        }
    };

    validate_config(&mut parsed).map_err(|reason| ConfigError::Validation {
        path: expanded.clone(),
        reason,
    })?;
    if parsed.ui.glow_mode != mode {
        return Err(ConfigError::Validation {
            path: expanded,
            reason: format!(
                "persisted glow_mode did not match expected '{}'",
                mode.as_str()
            ),
        });
    }

    write_atomic_0600_no_symlink(&expanded, updated.as_bytes())
}

/// Surgically persists `[runtime].mode` (`"local" | "hybrid" | "cloud"`) to `config_path` (`0o600`),
/// preserving all existing comments, formatting, and unrelated sections.
///
/// Refuses symlinks on every existing ancestor directory and target file, validates the updated
/// TOML parses cleanly and passes [`validate_config`] BEFORE atomic rename.
pub fn persist_runtime_mode(config_path: &Path, mode: RuntimeMode) -> Result<(), ConfigError> {
    let expanded = expand_tilde(config_path);
    let _guard = CONFIG_PERSIST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let existing = read_existing_config_no_symlink(&expanded)?;

    let mode_toml = toml::Value::String(mode.as_str().to_string()).to_string();
    let updates = [("mode", mode_toml)];

    let mut updated = surgical_upsert_toml_section_keys(&existing, "runtime", &updates);
    let mut parsed = match toml::from_str::<Config>(&updated) {
        Ok(cfg) if cfg.runtime.mode == mode => cfg,
        _ => {
            updated = fallback_table_upsert_string_keys(
                &existing,
                &expanded,
                "runtime",
                &[("mode", mode.as_str())],
                &[],
            )?;
            toml::from_str::<Config>(&updated).map_err(|source| ConfigError::Parse {
                path: expanded.clone(),
                source,
            })?
        }
    };

    validate_config(&mut parsed).map_err(|reason| ConfigError::Validation {
        path: expanded.clone(),
        reason,
    })?;
    if parsed.runtime.mode != mode {
        return Err(ConfigError::Validation {
            path: expanded,
            reason: format!(
                "persisted runtime.mode did not match expected '{}'",
                mode.as_str()
            ),
        });
    }

    write_atomic_0600_no_symlink(&expanded, updated.as_bytes())
}

fn reject_symlink_components(path: &Path) -> Result<(), ConfigError> {
    fs_safe::reject_symlink_path(path).map_err(|source| ConfigError::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn read_existing_config_no_symlink(path: &Path) -> Result<String, ConfigError> {
    reject_symlink_components(path)?;
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(ConfigError::Io {
                    path: path.to_path_buf(),
                    source: std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!("refusing symlink config file '{}'", path.display()),
                    ),
                });
            }
            if !meta.file_type().is_file() {
                return Err(ConfigError::Io {
                    path: path.to_path_buf(),
                    source: std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!("refusing non-regular config target '{}'", path.display()),
                    ),
                });
            }
            let raw = std::fs::read_to_string(path).map_err(|source| ConfigError::Io {
                path: path.to_path_buf(),
                source,
            })?;
            if !raw.trim().is_empty() {
                toml::from_str::<Config>(&raw).map_err(|source| ConfigError::Parse {
                    path: path.to_path_buf(),
                    source,
                })?;
            }
            Ok(raw)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(source) => Err(ConfigError::Io {
            path: path.to_path_buf(),
            source,
        }),
    }
}

fn write_atomic_0600_no_symlink(path: &Path, bytes: &[u8]) -> Result<(), ConfigError> {
    fs_safe::write_atomic_0600_synced(path, bytes).map_err(|source| ConfigError::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn fallback_table_upsert_string_keys(
    existing: &str,
    path: &Path,
    section: &str,
    updates: &[(&str, &str)],
    removals: &[&str],
) -> Result<String, ConfigError> {
    let mut doc: toml::Table = if existing.trim().is_empty() {
        toml::Table::new()
    } else {
        toml::from_str(existing).map_err(|source| ConfigError::Parse {
            path: path.to_path_buf(),
            source,
        })?
    };

    let entry = doc
        .entry(section.to_string())
        .or_insert_with(|| toml::Value::Table(toml::Table::new()));
    let tbl = entry
        .as_table_mut()
        .ok_or_else(|| ConfigError::Validation {
            path: path.to_path_buf(),
            reason: format!("[{section}] in config.toml is not a TOML table"),
        })?;
    for &(k, v) in updates {
        tbl.insert(k.to_string(), toml::Value::String(v.to_string()));
    }
    for &k in removals {
        tbl.remove(k);
    }
    toml::to_string_pretty(&doc).map_err(|err| ConfigError::Validation {
        path: path.to_path_buf(),
        reason: format!("failed to serialize updated config.toml: {err}"),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MultilineQuote {
    None,
    Basic,
    Literal,
}

fn advance_toml_multiline_state(line: &str, state: &mut MultilineQuote) {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        match *state {
            MultilineQuote::None => {
                let b = bytes[i];
                if b == b'#' {
                    break;
                }
                if i + 2 < bytes.len() && &bytes[i..i + 3] == b"\"\"\"" {
                    *state = MultilineQuote::Basic;
                    i += 3;
                    continue;
                }
                if i + 2 < bytes.len() && &bytes[i..i + 3] == b"'''" {
                    *state = MultilineQuote::Literal;
                    i += 3;
                    continue;
                }
                if b == b'"' {
                    i += 1;
                    while i < bytes.len() {
                        if bytes[i] == b'\\' {
                            i += 2;
                            continue;
                        }
                        if bytes[i] == b'"' {
                            i += 1;
                            break;
                        }
                        i += 1;
                    }
                    continue;
                }
                if b == b'\'' {
                    i += 1;
                    while i < bytes.len() {
                        if bytes[i] == b'\'' {
                            i += 1;
                            break;
                        }
                        i += 1;
                    }
                    continue;
                }
                i += 1;
            }
            MultilineQuote::Basic => {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if i + 2 < bytes.len() && &bytes[i..i + 3] == b"\"\"\"" {
                    let mut run = 3;
                    while i + run < bytes.len() && bytes[i + run] == b'"' {
                        run += 1;
                    }
                    *state = MultilineQuote::None;
                    i += run;
                    continue;
                }
                i += 1;
            }
            MultilineQuote::Literal => {
                if i + 2 < bytes.len() && &bytes[i..i + 3] == b"'''" {
                    let mut run = 3;
                    while i + run < bytes.len() && bytes[i + run] == b'\'' {
                        run += 1;
                    }
                    *state = MultilineQuote::None;
                    i += run;
                    continue;
                }
                i += 1;
            }
        }
    }
}

fn parse_toml_section_header(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    if trimmed.starts_with('[') && !trimmed.starts_with("[[") {
        let end = trimmed.find(']')?;
        let after = trimmed[end + 1..].trim();
        if after.is_empty() || after.starts_with('#') {
            return Some(trimmed[1..end].trim());
        }
    }
    None
}

fn is_active_toml_key_line(line: &str, key: &str) -> bool {
    let trimmed = line.trim_start();
    if trimmed.starts_with('#') {
        return false;
    }
    let Some(rest) = trimmed.strip_prefix(key) else {
        return false;
    };
    rest.trim_start().starts_with('=')
}

fn split_inline_comment_suffix(line: &str) -> (&str, &str) {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut in_basic = false;
    let mut in_literal = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_basic {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_basic = false;
            }
            i += 1;
            continue;
        }
        if in_literal {
            if b == b'\'' {
                in_literal = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_basic = true,
            b'\'' => in_literal = true,
            b'#' => {
                let mut start = i;
                while start > 0 && matches!(bytes[start - 1], b' ' | b'\t') {
                    start -= 1;
                }
                return (&line[..start], &line[start..]);
            }
            _ => {}
        }
        i += 1;
    }
    (line, "")
}

fn format_updated_toml_key_line(orig_line: &str, key: &str, value_literal: &str) -> String {
    let indent_len = orig_line.len() - orig_line.trim_start_matches([' ', '\t']).len();
    let indent = &orig_line[..indent_len];
    let (_, comment_suffix) = split_inline_comment_suffix(orig_line);
    format!("{indent}{key} = {value_literal}{comment_suffix}")
}

fn surgical_upsert_toml_section_keys(
    existing: &str,
    section: &str,
    updates: &[(&str, String)],
) -> String {
    let line_ending = if existing.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let had_trailing_newline = existing.ends_with('\n') || existing.is_empty();
    let orig_lines: Vec<&str> = existing.lines().collect();

    let mut out_lines: Vec<String> = Vec::with_capacity(orig_lines.len() + updates.len() + 2);
    let mut in_section = false;
    let mut found_section = false;
    let mut inserted_missing = false;
    let mut updated_flags = vec![false; updates.len()];
    let mut ml_state = MultilineQuote::None;
    let mut skip_multiline_continuation = false;

    for line in orig_lines {
        if skip_multiline_continuation {
            advance_toml_multiline_state(line, &mut ml_state);
            if ml_state == MultilineQuote::None {
                skip_multiline_continuation = false;
            }
            continue;
        }

        let inside_multiline = ml_state != MultilineQuote::None;
        if !inside_multiline {
            if let Some(sec) = parse_toml_section_header(line) {
                if in_section && !inserted_missing {
                    insert_missing_section_keys(&mut out_lines, updates, &updated_flags);
                    inserted_missing = true;
                }
                in_section = sec == section;
                if in_section {
                    found_section = true;
                }
                out_lines.push(line.to_string());
                advance_toml_multiline_state(line, &mut ml_state);
                continue;
            }
            if line.trim_start().starts_with("[[") && in_section {
                if !inserted_missing {
                    insert_missing_section_keys(&mut out_lines, updates, &updated_flags);
                    inserted_missing = true;
                }
                in_section = false;
                out_lines.push(line.to_string());
                advance_toml_multiline_state(line, &mut ml_state);
                continue;
            }
            if in_section {
                let mut matched = None;
                for (i, (key, _)) in updates.iter().enumerate() {
                    if !updated_flags[i] && is_active_toml_key_line(line, key) {
                        matched = Some(i);
                        break;
                    }
                }
                if let Some(i) = matched {
                    updated_flags[i] = true;
                    let (key, ref value_literal) = updates[i];
                    let mut probe_state = MultilineQuote::None;
                    advance_toml_multiline_state(line, &mut probe_state);
                    if probe_state != MultilineQuote::None {
                        ml_state = probe_state;
                        skip_multiline_continuation = true;
                        let indent_len = line.len() - line.trim_start_matches([' ', '\t']).len();
                        let indent = &line[..indent_len];
                        out_lines.push(format!("{indent}{key} = {value_literal}"));
                    } else {
                        out_lines.push(format_updated_toml_key_line(line, key, value_literal));
                    }
                    continue;
                }
            }
        }

        out_lines.push(line.to_string());
        advance_toml_multiline_state(line, &mut ml_state);
    }

    if found_section {
        if !inserted_missing {
            insert_missing_section_keys(&mut out_lines, updates, &updated_flags);
        }
    } else {
        if !out_lines.is_empty() && !out_lines.last().is_some_and(|l| l.trim().is_empty()) {
            out_lines.push(String::new());
        }
        out_lines.push(format!("[{section}]"));
        for (key, value_literal) in updates {
            out_lines.push(format!("{key} = {value_literal}"));
        }
    }

    let mut out = out_lines.join(line_ending);
    if had_trailing_newline && !out.is_empty() && !out.ends_with('\n') {
        out.push_str(line_ending);
    }
    out
}

fn insert_missing_section_keys(
    out_lines: &mut Vec<String>,
    updates: &[(&str, String)],
    updated_flags: &[bool],
) {
    let missing: Vec<String> = updates
        .iter()
        .enumerate()
        .filter(|(i, _)| !updated_flags[*i])
        .map(|(_, (key, val))| format!("{key} = {val}"))
        .collect();
    if missing.is_empty() {
        return;
    }
    // Insert right before trailing blank lines preceding the next section header.
    let mut pos = out_lines.len();
    while pos > 0 && out_lines[pos - 1].trim().is_empty() {
        pos -= 1;
    }
    for (offset, line) in missing.into_iter().enumerate() {
        out_lines.insert(pos + offset, line);
    }
}

fn surgical_remove_toml_section_key(existing: &str, section: &str, key: &str) -> String {
    let line_ending = if existing.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let had_trailing_newline = existing.ends_with('\n') || existing.is_empty();
    let mut out_lines: Vec<String> = Vec::new();
    let mut in_section = false;
    let mut ml_state = MultilineQuote::None;
    let mut skip_multiline_continuation = false;

    for line in existing.lines() {
        if skip_multiline_continuation {
            advance_toml_multiline_state(line, &mut ml_state);
            if ml_state == MultilineQuote::None {
                skip_multiline_continuation = false;
            }
            continue;
        }
        let inside_multiline = ml_state != MultilineQuote::None;
        if !inside_multiline {
            if let Some(sec) = parse_toml_section_header(line) {
                in_section = sec == section;
                out_lines.push(line.to_string());
                advance_toml_multiline_state(line, &mut ml_state);
                continue;
            }
            if line.trim_start().starts_with("[[") && in_section {
                in_section = false;
                out_lines.push(line.to_string());
                advance_toml_multiline_state(line, &mut ml_state);
                continue;
            }
            if in_section && is_active_toml_key_line(line, key) {
                advance_toml_multiline_state(line, &mut ml_state);
                if ml_state != MultilineQuote::None {
                    skip_multiline_continuation = true;
                }
                continue;
            }
        }
        out_lines.push(line.to_string());
        advance_toml_multiline_state(line, &mut ml_state);
    }

    let mut out = out_lines.join(line_ending);
    if had_trailing_newline && !out.is_empty() && !out.ends_with('\n') {
        out.push_str(line_ending);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[cfg(unix)]
    #[test]
    fn private_key_file_is_bounded_redacted_and_survives_provider_switches() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let dir = std::env::temp_dir().join(format!("orca-key-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("private.key");
        let secret = "Synthetic.key-_32";
        fs_safe::write_atomic_0600(&path, format!("{secret}\r\n").as_bytes()).unwrap();
        let raw = format!("[gemini]\napi_key_file = '{}'\n", path.display());
        assert!(find_unknown_config_keys(&raw).is_empty());
        let mut cfg: Config = toml::from_str(&raw).unwrap();
        load_gemini_key_file(&mut cfg).unwrap();
        apply_env_overrides(&mut cfg, |_| None);
        assert_eq!(cfg.effective_brain_api_key().as_deref(), Some(secret));
        assert_eq!(
            google_live_key(&cfg, None, |_| None).as_deref(),
            Some(secret)
        );
        assert!(!format!("{cfg:?}").contains(secret));
        assert!(!serde_json::to_string(&cfg).unwrap().contains(secret));
        let brain = cfg.brain.clone();
        let other = build_candidate_brain_config(
            &cfg,
            Some(&brain),
            None,
            BrainProviderKind::Anthropic,
            "claude-haiku-5-5",
            |_| None,
        )
        .unwrap();
        assert_eq!(other.effective_brain_api_key(), None);
        let restored = build_candidate_brain_config(
            &other,
            Some(&brain),
            None,
            BrainProviderKind::Gemini,
            "gemini-3.5-flash-lite",
            |_| None,
        )
        .unwrap();
        assert_eq!(restored.effective_brain_api_key().as_deref(), Some(secret));
        apply_env_overrides(&mut cfg, |k| {
            (k == "GEMINI_API_KEY").then(|| "preferred".into())
        });
        assert_eq!(cfg.effective_brain_api_key().as_deref(), Some("preferred"));
        assert!(!serde_json::to_string(&cfg).unwrap().contains("preferred"));
        let alias = dir.join("link.key");
        symlink(&path, &alias).unwrap();
        assert!(read_gemini_key_file(&alias).is_err());
        std::fs::remove_file(&alias).unwrap();
        std::fs::hard_link(&path, &alias).unwrap();
        assert!(read_gemini_key_file(&alias).is_err());
        std::fs::remove_file(&alias).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(read_gemini_key_file(&path).is_err());
        assert!(read_gemini_key_file(Path::new("relative.key")).is_err());
        for invalid in [
            "".into(),
            "A".repeat(513),
            format!("export GEMINI_API_KEY={secret}"),
            format!("{secret}\nsecond-key"),
            format!("{secret}\0"),
        ] {
            fs_safe::write_atomic_0600(&path, invalid.as_bytes()).unwrap();
            let error = read_gemini_key_file(&path).unwrap_err();
            assert!(!error.contains(secret));
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn default_provider_credentials_require_the_matching_official_origin() {
        for (provider, host) in [
            (
                BrainProviderKind::Gemini,
                "generativelanguage.googleapis.com",
            ),
            (BrainProviderKind::Anthropic, "api.anthropic.com"),
            (BrainProviderKind::Openai, "api.openai.com"),
            (BrainProviderKind::OpenaiCompatible, "api.openai.com"),
        ] {
            let env = |key: &str| match key {
                "GATEWAY_KEY" => Some("gateway".to_string()),
                "ANTHROPIC_WORKSPACE_ID" => Some("private-scope".to_string()),
                _ => Some("official".to_string()),
            };
            for base in [
                format!("https://{host}.invalid"),
                format!("https://{host}:444"),
                format!("http://{host}"),
                format!("https://username@{host}"),
                "http://127.0.0.1:4000".into(),
            ] {
                let mut cfg = Config::default();
                cfg.brain.provider = Some(provider);
                cfg.brain.base_url = Some(base);
                apply_env_overrides(&mut cfg, env);
                assert!(cfg.effective_brain_api_key_env().is_none());
                assert!(cfg.effective_brain_api_key().is_none());
                assert!(cfg.brain.anthropic_workspace_id.is_none());
                cfg.brain.api_key_env = Some("GATEWAY_KEY".into());
                apply_env_overrides(&mut cfg, env);
                assert_eq!(cfg.effective_brain_api_key().as_deref(), Some("gateway"));
                cfg.gemini.api_key = None;
                assert_eq!(google_live_key(&cfg, None, |_| None), None);
            }
            let mut cfg = Config::default();
            cfg.brain.provider = Some(provider);
            cfg.brain.base_url = Some(format!("https://{host}:443/v1"));
            apply_env_overrides(&mut cfg, env);
            assert_eq!(cfg.effective_brain_api_key().as_deref(), Some("official"));
        }
        let mut cfg = Config::default();
        cfg.gemini.api_base_url = "https://example.test".into();
        cfg.gemini.api_key = Some("gateway".into());
        apply_env_overrides(&mut cfg, |_| Some("official".into()));
        assert_eq!(cfg.effective_brain_api_key().as_deref(), Some("gateway"));
        assert_eq!(google_live_key(&cfg, Some("gateway"), |_| None), None);
        cfg.gemini.api_key_file = Some("/home/never-read".into());
        assert!(load_gemini_key_file(&mut cfg)
            .unwrap_err()
            .contains("endpoint"));
    }

    #[test]
    fn partial_toml_merges_with_defaults() {
        let dir = std::env::temp_dir().join(format!("orca-cfg-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        std::fs::write(
            &path,
            r#"
[gemini]
model = "gemini-3.5-flash-lite"
thinking_level = "MINIMAL"

[wake]
wake_model = "hey_orca.onnx"

[tts]
engine = "piper"
models_dir = "~/custom-models"
"#,
        )
        .unwrap();

        let cfg = load_config(Some(&path)).unwrap();
        assert_eq!(cfg.effective_hyprland_escape_submap(), Some("orca_active"));
        assert_eq!(cfg.audio.min_ptt_duration_ms, 120);
        assert!((cfg.audio.chime_volume - 0.65).abs() < 1e-6);
        assert!((cfg.audio.effective_chime_volume() - 0.65).abs() < 1e-6);
        assert!(cfg.audio.duck_on_listen);
        assert_eq!(cfg.audio.duck_volume_pct, 18);
        assert_eq!(cfg.audio.effective_duck_volume_pct(), 18);
        assert_eq!(cfg.ui.glow_mode, crate::types::GlowMode::Pill);
        assert_eq!(cfg.gemini.model, "gemini-3.5-flash-lite");
        assert_eq!(cfg.gemini.max_history_turns, 6);
        assert_eq!(cfg.gemini.thread_idle_secs, 120);
        assert!(!cfg.gemini.send_window_title);
        assert!(!cfg.gemini.send_open_apps);
        assert!(cfg.gemini.allowed_url_hosts.is_empty());
        assert!(!cfg.decisions.enabled);
        assert_eq!(cfg.decisions.model, "gemini-decision-1");
        assert_eq!(cfg.decisions.timeout_ms, 1200);
        assert!((cfg.decisions.reflex_noul_threshold - 0.70).abs() < 1e-6);
        assert!((cfg.decisions.reflex_choice_confidence - 0.78).abs() < 1e-6);
        assert!((cfg.decisions.discourse_confidence - 0.80).abs() < 1e-6);
        assert!((cfg.decisions.edit_veto_threshold - 0.20).abs() < 1e-6);
        assert_eq!(cfg.asr.backend, crate::types::AsrBackendKind::Auto);
        assert!(cfg
            .asr
            .models_dir
            .ends_with(Path::new("orca").join("models").join("asr")));
        assert!(!cfg.asr.models_dir.to_string_lossy().starts_with("~/"));
        assert!(cfg.asr.ort_dylib_path.as_os_str().is_empty());
        assert_eq!(cfg.asr.idle_unload_secs, 300);
        assert_eq!(cfg.asr.intra_threads, 4);
        assert_eq!(cfg.asr.superwhisper_bin, "superwhisper");
        assert_eq!(cfg.asr.timeout_secs, 15);
        assert!(!cfg.wake.enabled);
        assert!(!cfg.wake.full_assistant);
        assert_eq!(cfg.wake.wake_model, "hey_orca.onnx");
        assert_eq!(cfg.wake.fallback_wake_model, None);
        assert_eq!(cfg.tts.engine, "piper");
        assert_eq!(cfg.tts.kokoro_model, "kokoro-v1.0.onnx");
        assert_eq!(
            cfg.tts.intra_threads,
            crate::types::DEFAULT_TTS_INTRA_THREADS
        );
        assert!(!cfg.tts.models_dir.to_string_lossy().starts_with("~/"));
        assert_eq!(cfg.ledger.retention_days, 30);
        assert!(!cfg.ledger.save_turn_text);
        assert!(!cfg.events.crash_triage_enabled);
        assert!(cfg.browser.enabled);
        assert_eq!(cfg.browser.socket_path, None);
        assert_eq!(cfg.browser.rpc_timeout_ms, 10_000);
        assert_eq!(cfg.browser.max_steps, 16);
        assert_eq!(cfg.browser.planner, crate::types::BrowserPlannerMode::Auto);
        assert!((cfg.browser.approval_threshold - 0.50).abs() < 1e-6);
        assert!((cfg.browser.injection_threshold - 0.60).abs() < 1e-6);
        assert!(cfg.browser.screenshot_on_high_risk);
        assert!(!cfg.duplex.auto_followup_on_question);
        assert!(!cfg.duplex.conversation_mode_default);
        assert_eq!(cfg.duplex.followup_listen_timeout_ms, 8_000);
        assert_eq!(cfg.duplex.speech_end_silence_ms, 1_050);
        assert!(cfg.duplex.semantic_endpointing_enabled);
        assert_eq!(cfg.duplex.semantic_extra_wait_ms, 2_200);
        assert_eq!(cfg.duplex.semantic_max_extensions, 2);
        assert_eq!(cfg.duplex.post_tts_decay_ms, 350);
        assert!(cfg.duplex.barge_in_enabled);
        assert!(cfg.duplex.barge_in_require_aec);
        assert!(!cfg.duplex.barge_in_headset_only);
        assert_eq!(cfg.duplex.barge_in_min_speech_ms, 288);
        assert_eq!(cfg.duplex.barge_in_pre_roll_ms, 500);
        assert!((cfg.duplex.barge_in_vad_threshold - 0.85).abs() < 1e-6);
        assert!((cfg.duplex.effective_barge_in_vad_threshold() - 0.85).abs() < 1e-6);
        assert!((cfg.duplex.barge_in_min_rms - 0.045).abs() < 1e-6);
        assert!((cfg.duplex.effective_barge_in_min_rms() - 0.045).abs() < 1e-6);
        assert_eq!(cfg.duplex.barge_in_aec_warmup_ms, 450);
        assert!((cfg.duplex.vad_threshold - 0.55).abs() < 1e-6);
        assert_eq!(cfg.duplex.max_continuous_turns, 12);
        assert!(cfg.files.enabled);
        assert!(cfg
            .files
            .db_path
            .ends_with(Path::new("orca").join("file_index.db")));
        assert_eq!(cfg.files.roots.len(), 7);
        assert!(cfg.files.roots.iter().all(|r| !r.starts_with("~/")));
        assert!(cfg.files.index_document_text);
        assert!(cfg.files.watch_enabled);
        assert_eq!(cfg.files.max_watches, 4096);
        assert_eq!(cfg.files.max_pdf_bytes, 50 * 1024 * 1024);
        assert_eq!(cfg.files.max_text_preview_chars, 3800);
        assert!(cfg.embeddings.enabled);
        assert!(cfg
            .embeddings
            .models_dir
            .ends_with(Path::new("orca").join("models")));
        assert!(!cfg
            .embeddings
            .models_dir
            .to_string_lossy()
            .starts_with("~/"));
        assert!(cfg.embeddings.ort_dylib_path.as_os_str().is_empty());
        assert_eq!(cfg.embeddings.model_filename, "bge-small-en-v1.5-int8.onnx");
        assert_eq!(cfg.embeddings.vocab_filename, "bge-small-en-v1.5-vocab.txt");
        assert_eq!(cfg.embeddings.intra_threads, 4);
        assert_eq!(cfg.embeddings.max_seq_len, 256);
        assert_eq!(cfg.embeddings.idle_unload_secs, 300);
        assert_eq!(cfg.embeddings.max_embedded_files, 15_000);
        assert_eq!(cfg.embeddings.max_embedded_memories, 10_000);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn env_overrides_file_and_debug_redacts_secret() {
        let mut cfg = Config::default();
        cfg.gemini.api_key = Some("file-secret-123".to_string());

        let env = HashMap::from([
            ("GEMINI_API_KEY", "env-super-secret-xyz".to_string()),
            ("ORCA_GEMINI_MODEL", "gemini-test-model".to_string()),
            ("ORCA_SOCKET_PATH", "/tmp/test-orca.sock".to_string()),
        ]);

        apply_env_overrides(&mut cfg, |k| env.get(k).cloned());

        assert_eq!(cfg.gemini.api_key.as_deref(), Some("env-super-secret-xyz"));
        assert_eq!(cfg.gemini.model, "gemini-test-model");
        assert_eq!(cfg.ipc.socket_path, PathBuf::from("/tmp/test-orca.sock"));

        let debug_str = format!("{cfg:?}");
        assert!(!debug_str.contains("env-super-secret-xyz"));
        assert!(!debug_str.contains("file-secret-123"));
        assert!(debug_str.contains("[REDACTED]"));
    }

    #[test]
    fn explicit_missing_config_returns_error() {
        let missing = PathBuf::from("/tmp/orca-definitely-missing-config-99999.toml");
        let err = load_config(Some(&missing)).unwrap_err();
        assert!(matches!(err, ConfigError::Io { .. }));
    }

    #[test]
    fn config_example_toml_parses_cleanly() {
        let example = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("config.example.toml");
        let cfg = load_config(Some(&example)).unwrap();
        assert_eq!(cfg.effective_hyprland_escape_submap(), Some("orca_active"));
        assert_eq!(cfg.audio.min_ptt_duration_ms, 120);
        assert!((cfg.audio.chime_volume - 0.65).abs() < 1e-6);
        assert!((cfg.audio.effective_chime_volume() - 0.65).abs() < 1e-6);
        assert!(cfg.audio.duck_on_listen);
        assert_eq!(cfg.audio.duck_volume_pct, 18);
        assert_eq!(cfg.audio.effective_duck_volume_pct(), 18);
        assert_eq!(cfg.ui.glow_mode, crate::types::GlowMode::Pill);
        assert_eq!(cfg.gemini.model, "gemini-3.5-flash-lite");
        assert_eq!(cfg.gemini.thinking_level, "MINIMAL");
        assert_eq!(cfg.gemini.thread_idle_secs, 120);
        assert!(!cfg.gemini.send_window_title);
        assert!(!cfg.gemini.send_open_apps);
        assert!(cfg.gemini.allowed_url_hosts.is_empty());
        assert!(!cfg.decisions.enabled);
        assert_eq!(cfg.decisions.model, "gemini-decision-1");
        assert_eq!(cfg.decisions.timeout_ms, 1200);
        assert!((cfg.decisions.reflex_noul_threshold - 0.70).abs() < 1e-6);
        assert!((cfg.decisions.reflex_choice_confidence - 0.78).abs() < 1e-6);
        assert!((cfg.decisions.discourse_confidence - 0.80).abs() < 1e-6);
        assert!((cfg.decisions.edit_veto_threshold - 0.20).abs() < 1e-6);
        assert_eq!(cfg.asr.backend, crate::types::AsrBackendKind::Auto);
        assert!(cfg
            .asr
            .models_dir
            .ends_with(Path::new("orca").join("models").join("asr")));
        assert!(!cfg.asr.models_dir.to_string_lossy().starts_with("~/"));
        assert!(cfg.asr.ort_dylib_path.as_os_str().is_empty());
        assert_eq!(cfg.asr.idle_unload_secs, 300);
        assert_eq!(cfg.asr.intra_threads, 4);
        assert_eq!(cfg.asr.superwhisper_bin, "superwhisper");
        assert_eq!(cfg.asr.timeout_secs, 15);
        assert!(!cfg.wake.enabled);
        assert!(!cfg.wake.full_assistant);
        assert_eq!(cfg.wake.wake_model, "hey_orca.onnx");
        assert_eq!(cfg.wake.fallback_wake_model, None);
        assert!(cfg.wake.ort_dylib_path.as_os_str().is_empty());
        assert!(cfg.tts.ort_dylib_path.as_os_str().is_empty());
        assert_eq!(cfg.tts.kokoro_model, "kokoro-v1.0.onnx");
        assert_eq!(
            cfg.tts.intra_threads,
            crate::types::DEFAULT_TTS_INTRA_THREADS
        );
        assert_eq!(cfg.ledger.retention_days, 30);
        assert!(!cfg.ledger.save_turn_text);
        assert!(!cfg.events.crash_triage_enabled);
        assert!(cfg.notifications.suppress_toasts_when_plugin_present);
        assert!(cfg.jobs.enabled);
        assert_eq!(cfg.jobs.default_harness, "agy");
        assert_eq!(cfg.jobs.max_concurrent, 2);
        assert!(cfg.jobs.announce_on_complete);
        assert_eq!(cfg.jobs.job_timeout_secs, 900);
        assert_eq!(cfg.jobs.idle_timeout_secs, 120);
        assert!(cfg.jobs.require_execute_approval);
        assert!(cfg.jobs.isolate_git_worktree);
        assert_eq!(cfg.jobs.usage_dir, None);
        assert_eq!(
            cfg.jobs.worker_sandbox,
            crate::harness::WorkerSandboxMode::Bwrap
        );
        assert!(!cfg.jobs.agy_pass_gemini_api_key);
        assert_eq!(cfg.jobs.agy_gemini_api_key_env, None);
        assert!(!cfg.jobs.claude_pass_anthropic_api_key);
        assert!(!cfg.jobs.codex_pass_openai_api_key);
        assert!(cfg.jobs.isolate_worker_loopback);
        assert_eq!(cfg.events.crash_cooldown_secs, 300);
        assert!(cfg.browser.enabled);
        assert_eq!(cfg.browser.socket_path, None);
        assert_eq!(cfg.browser.rpc_timeout_ms, 10_000);
        assert_eq!(cfg.browser.max_steps, 16);
        assert_eq!(cfg.browser.planner, crate::types::BrowserPlannerMode::Auto);
        assert!((cfg.browser.approval_threshold - 0.50).abs() < 1e-6);
        assert!((cfg.browser.injection_threshold - 0.60).abs() < 1e-6);
        assert!(cfg.browser.screenshot_on_high_risk);
        assert!(!cfg.duplex.auto_followup_on_question);
        assert!(!cfg.duplex.conversation_mode_default);
        assert_eq!(cfg.duplex.followup_listen_timeout_ms, 8_000);
        assert_eq!(cfg.duplex.speech_end_silence_ms, 1_050);
        assert!(cfg.duplex.semantic_endpointing_enabled);
        assert_eq!(cfg.duplex.semantic_extra_wait_ms, 2_200);
        assert_eq!(cfg.duplex.semantic_max_extensions, 2);
        assert_eq!(cfg.duplex.post_tts_decay_ms, 350);
        assert!(cfg.duplex.barge_in_enabled);
        assert!(cfg.duplex.barge_in_require_aec);
        assert!(!cfg.duplex.barge_in_headset_only);
        assert_eq!(cfg.duplex.barge_in_min_speech_ms, 288);
        assert_eq!(cfg.duplex.barge_in_pre_roll_ms, 500);
        assert!((cfg.duplex.barge_in_vad_threshold - 0.85).abs() < 1e-6);
        assert!((cfg.duplex.effective_barge_in_vad_threshold() - 0.85).abs() < 1e-6);
        assert!((cfg.duplex.barge_in_min_rms - 0.045).abs() < 1e-6);
        assert!((cfg.duplex.effective_barge_in_min_rms() - 0.045).abs() < 1e-6);
        assert_eq!(cfg.duplex.barge_in_aec_warmup_ms, 450);
        assert!((cfg.duplex.vad_threshold - 0.55).abs() < 1e-6);
        assert_eq!(cfg.duplex.max_continuous_turns, 12);
        assert_eq!(cfg.jobs.allowed_workdirs.len(), 1);
        assert!(!cfg.jobs.allowed_workdirs[0]
            .to_string_lossy()
            .starts_with("~/"));
        assert!(cfg.files.enabled);
        assert!(cfg
            .files
            .db_path
            .ends_with(Path::new("orca").join("file_index.db")));
        assert!(!cfg.files.db_path.to_string_lossy().starts_with("~/"));
        assert_eq!(cfg.files.roots.len(), 7);
        assert!(cfg.files.roots.iter().all(|r| !r.starts_with("~/")));
        assert!(cfg.files.index_document_text);
        assert!(cfg.files.watch_enabled);
        assert_eq!(cfg.files.max_watches, 4096);
        assert_eq!(cfg.files.max_pdf_bytes, 50 * 1024 * 1024);
        assert_eq!(cfg.files.max_text_preview_chars, 3800);
        assert!(cfg.embeddings.enabled);
        assert!(cfg
            .embeddings
            .models_dir
            .ends_with(Path::new("orca").join("models")));
        assert!(!cfg
            .embeddings
            .models_dir
            .to_string_lossy()
            .starts_with("~/"));
        assert!(cfg.embeddings.ort_dylib_path.as_os_str().is_empty());
        assert_eq!(cfg.embeddings.model_filename, "bge-small-en-v1.5-int8.onnx");
        assert_eq!(cfg.embeddings.vocab_filename, "bge-small-en-v1.5-vocab.txt");
        assert_eq!(cfg.embeddings.intra_threads, 4);
        assert_eq!(cfg.embeddings.max_seq_len, 256);
        assert_eq!(cfg.embeddings.idle_unload_secs, 300);
        assert_eq!(cfg.embeddings.max_embedded_files, 15_000);
        assert_eq!(cfg.embeddings.max_embedded_memories, 10_000);
        assert_eq!(
            cfg.effective_brain_provider(),
            crate::types::BrainProviderKind::Gemini
        );
        assert_eq!(cfg.effective_brain_model(), "gemini-3.5-flash-lite");
        assert!(cfg.usage.pricing_overrides.is_empty());
    }

    #[test]
    fn toast_suppression_respects_plugin_manifest_and_config_override() {
        let root = std::env::temp_dir().join(format!("orca-plugin-check-{}", uuid::Uuid::new_v4()));
        let manifest = root.join("orca.presence").join("manifest.json");
        assert!(!is_shell_presence_plugin_present_at(&manifest));

        let mut notif = crate::types::NotificationsConfig::default();
        assert!(notif.suppress_toasts_when_plugin_present);
        assert!(should_send_desktop_toast(&notif, false));
        assert!(!should_send_desktop_toast(&notif, true));

        std::fs::create_dir_all(manifest.parent().unwrap()).unwrap();
        std::fs::write(&manifest, b"{}").unwrap();
        assert!(is_shell_presence_plugin_present_at(&manifest));
        assert!(!should_send_desktop_toast(
            &notif,
            is_shell_presence_plugin_present_at(&manifest)
        ));

        notif.suppress_toasts_when_plugin_present = false;
        assert!(should_send_desktop_toast(&notif, true));

        notif.enabled = false;
        assert!(!should_send_desktop_toast(&notif, false));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn ensure_config_dir_creates_owner_only_0700_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let root = std::env::temp_dir().join(format!("orca-cfg-perm-{}", uuid::Uuid::new_v4()));
        let cfg_dir = root.join("orca");
        let cfg_file = cfg_dir.join("config.toml");

        ensure_config_dir_for(&cfg_file).unwrap();
        let mode = std::fs::metadata(&cfg_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn empty_hyprland_escape_submap_disables_submap() {
        let dir = std::env::temp_dir().join(format!("orca-cfg-submap-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        std::fs::write(
            &path,
            r#"
hyprland_escape_submap = ""

[audio]
min_ptt_duration_ms = 300
"#,
        )
        .unwrap();

        let cfg = load_config(Some(&path)).unwrap();
        assert_eq!(cfg.effective_hyprland_escape_submap(), None);
        assert_eq!(cfg.audio.min_ptt_duration_ms, 300);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn worker_sandbox_config_deserializes_default_auto_bwrap_and_off() {
        use crate::harness::WorkerSandboxMode;

        let dir = std::env::temp_dir().join(format!("orca-cfg-sandbox-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Omitted `[jobs]` / `worker_sandbox` -> fail closed for plans as well as edits.
        let p_default = dir.join("default.toml");
        std::fs::write(&p_default, "[jobs]\nmax_concurrent = 2\n").unwrap();
        let cfg_default = load_config_read_only(Some(&p_default)).unwrap();
        assert_eq!(cfg_default.jobs.worker_sandbox, WorkerSandboxMode::Bwrap);

        // 2. Explicit `"auto"`.
        let p_auto = dir.join("auto.toml");
        std::fs::write(&p_auto, "[jobs]\nworker_sandbox = \"auto\"\n").unwrap();
        let cfg_auto = load_config_read_only(Some(&p_auto)).unwrap();
        assert_eq!(cfg_auto.jobs.worker_sandbox, WorkerSandboxMode::Auto);

        // 3. Explicit `"bwrap"`.
        let p_bwrap = dir.join("bwrap.toml");
        std::fs::write(&p_bwrap, "[jobs]\nworker_sandbox = \"bwrap\"\n").unwrap();
        let cfg_bwrap = load_config_read_only(Some(&p_bwrap)).unwrap();
        assert_eq!(cfg_bwrap.jobs.worker_sandbox, WorkerSandboxMode::Bwrap);

        // 4. Explicit `"off"`.
        let p_off = dir.join("off.toml");
        std::fs::write(&p_off, "[jobs]\nworker_sandbox = \"off\"\n").unwrap();
        let cfg_off = load_config_read_only(Some(&p_off)).unwrap();
        assert_eq!(cfg_off.jobs.worker_sandbox, WorkerSandboxMode::Off);

        // 5. Invalid mode fails cleanly with ConfigError::Parse.
        let p_bad = dir.join("bad.toml");
        std::fs::write(&p_bad, "[jobs]\nworker_sandbox = \"invalid\"\n").unwrap();
        let err = load_config_read_only(Some(&p_bad)).unwrap_err();
        assert!(matches!(err, ConfigError::Parse { .. }));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn jobs_sandbox_policy_defaults_overrides_and_env_var_validation() {
        let dir = std::env::temp_dir().join(format!("orca-cfg-jobpol-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Omitted fields default to secure-by-default values (backward compatible).
        let p_default = dir.join("default.toml");
        std::fs::write(&p_default, "[jobs]\nmax_concurrent = 2\n").unwrap();
        let cfg_default = load_config_read_only(Some(&p_default)).unwrap();
        assert!(!cfg_default.jobs.agy_pass_gemini_api_key);
        assert_eq!(cfg_default.jobs.agy_gemini_api_key_env, None);
        assert!(!cfg_default.jobs.claude_pass_anthropic_api_key);
        assert!(!cfg_default.jobs.codex_pass_openai_api_key);
        assert!(cfg_default.jobs.isolate_worker_loopback);

        // 2. Explicit opt-in fields parse cleanly.
        let p_custom = dir.join("custom.toml");
        std::fs::write(
            &p_custom,
            r#"
[jobs]
agy_pass_gemini_api_key = true
agy_gemini_api_key_env = "ORCA_AGY_GEMINI_API_KEY"
claude_pass_anthropic_api_key = true
codex_pass_openai_api_key = true
isolate_worker_loopback = false
"#,
        )
        .unwrap();
        let cfg_custom = load_config_read_only(Some(&p_custom)).unwrap();
        assert!(cfg_custom.jobs.agy_pass_gemini_api_key);
        assert_eq!(
            cfg_custom.jobs.agy_gemini_api_key_env.as_deref(),
            Some("ORCA_AGY_GEMINI_API_KEY")
        );
        assert_eq!(
            cfg_custom.jobs.validated_agy_gemini_api_key_env(),
            Some("ORCA_AGY_GEMINI_API_KEY")
        );
        assert!(cfg_custom.jobs.claude_pass_anthropic_api_key);
        assert!(cfg_custom.jobs.codex_pass_openai_api_key);
        assert!(!cfg_custom.jobs.isolate_worker_loopback);

        // 3. Blank `agy_gemini_api_key_env` normalizes to `None`.
        let p_blank = dir.join("blank.toml");
        std::fs::write(&p_blank, "[jobs]\nagy_gemini_api_key_env = \"   \"\n").unwrap();
        let cfg_blank = load_config_read_only(Some(&p_blank)).unwrap();
        assert_eq!(cfg_blank.jobs.agy_gemini_api_key_env, None);

        // 4. Invalid env var names fail cleanly with ConfigError::Parse.
        for bad in ["lower_case", "BAD-NAME", "FOO=BAR", "HAS SPACE", "FOO$BAR"] {
            let p_bad = dir.join(format!("bad-{}.toml", uuid::Uuid::new_v4()));
            std::fs::write(
                &p_bad,
                format!("[jobs]\nagy_gemini_api_key_env = \"{bad}\"\n"),
            )
            .unwrap();
            let err = load_config_read_only(Some(&p_bad)).unwrap_err();
            assert!(
                matches!(err, ConfigError::Parse { .. }),
                "expected ConfigError::Parse for invalid env var name '{bad}', got {err:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn audio_ducking_config_defaults_override_and_clamping() {
        let dir = std::env::temp_dir().join(format!("orca-cfg-duck-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let p_low = dir.join("low.toml");
        std::fs::write(
            &p_low,
            "[audio]\nduck_on_listen = false\nduck_volume_pct = 0\n",
        )
        .unwrap();
        let cfg_low = load_config_read_only(Some(&p_low)).unwrap();
        assert!(!cfg_low.audio.duck_on_listen);
        assert_eq!(cfg_low.audio.duck_volume_pct, 0);
        assert_eq!(cfg_low.audio.effective_duck_volume_pct(), 5);

        let p_high = dir.join("high.toml");
        std::fs::write(&p_high, "[audio]\nduck_volume_pct = 120\n").unwrap();
        let cfg_high = load_config_read_only(Some(&p_high)).unwrap();
        assert!(cfg_high.audio.duck_on_listen);
        assert_eq!(cfg_high.audio.effective_duck_volume_pct(), 80);

        let p_mid = dir.join("mid.toml");
        std::fs::write(&p_mid, "[audio]\nduck_volume_pct = 25\n").unwrap();
        let cfg_mid = load_config_read_only(Some(&p_mid)).unwrap();
        assert!(cfg_mid.audio.duck_on_listen);
        assert_eq!(cfg_mid.audio.effective_duck_volume_pct(), 25);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn duplex_barge_in_hardening_defaults_override_and_clamping() {
        let dir = std::env::temp_dir().join(format!("orca-cfg-bargein-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // Backward-compatible partial `[duplex]` omits new semantic/barge-in fields -> defaults apply.
        let p_partial = dir.join("partial.toml");
        std::fs::write(&p_partial, "[duplex]\nbarge_in_enabled = true\n").unwrap();
        let cfg_partial = load_config_read_only(Some(&p_partial)).unwrap();
        assert_eq!(cfg_partial.duplex.speech_end_silence_ms, 1_050);
        assert!(cfg_partial.duplex.semantic_endpointing_enabled);
        assert_eq!(cfg_partial.duplex.semantic_extra_wait_ms, 2_200);
        assert_eq!(cfg_partial.duplex.semantic_max_extensions, 2);
        assert_eq!(cfg_partial.duplex.post_tts_decay_ms, 350);
        assert!(!cfg_partial.duplex.barge_in_headset_only);
        assert_eq!(cfg_partial.duplex.barge_in_min_speech_ms, 288);
        assert!((cfg_partial.duplex.effective_barge_in_vad_threshold() - 0.85).abs() < 1e-6);
        assert!((cfg_partial.duplex.effective_barge_in_min_rms() - 0.045).abs() < 1e-6);
        assert_eq!(cfg_partial.duplex.barge_in_aec_warmup_ms, 450);

        // Explicit `barge_in_headset_only = true`, `post_tts_decay_ms`, and semantic overrides work cleanly.
        let p_override = dir.join("override.toml");
        std::fs::write(
            &p_override,
            "[duplex]\nbarge_in_headset_only = true\npost_tts_decay_ms = 400\nsemantic_endpointing_enabled = false\nsemantic_extra_wait_ms = 9000\nsemantic_max_extensions = 9\n",
        )
        .unwrap();
        let cfg_override = load_config_read_only(Some(&p_override)).unwrap();
        assert!(cfg_override.duplex.barge_in_headset_only);
        assert_eq!(cfg_override.duplex.post_tts_decay_ms, 400);
        assert!(!cfg_override.duplex.semantic_endpointing_enabled);
        assert_eq!(
            cfg_override.duplex.effective_semantic_extra_wait_ms(),
            6_000
        );
        assert_eq!(cfg_override.duplex.effective_semantic_max_extensions(), 4);

        // Verify truth table for `DuplexConfig::should_arm_barge_in` and
        // `is_barge_in_paused_for_builtin_speaker`:
        // - Default (`barge_in_headset_only = false`): arms on built-in speakers ONLY when AEC is active!
        assert!(cfg_partial.duplex.should_arm_barge_in(true, true, true));
        assert!(cfg_partial.duplex.should_arm_barge_in(true, true, false));
        assert!(!cfg_partial.duplex.should_arm_barge_in(true, false, true));
        assert!(!cfg_partial.duplex.should_arm_barge_in(false, true, true));
        assert!(!cfg_partial
            .duplex
            .is_barge_in_paused_for_builtin_speaker(true, true, true));

        // Even with `barge_in_require_aec = false`, built-in speakers fail closed without live AEC!
        let mut no_aec_req = cfg_partial.duplex.clone();
        no_aec_req.barge_in_require_aec = false;
        assert!(!no_aec_req.should_arm_barge_in(true, false, true));
        assert!(no_aec_req.should_arm_barge_in(true, false, false));

        // Explicit `barge_in_headset_only = true` pauses on built-in speakers while keeping headset armed.
        assert!(!cfg_override.duplex.should_arm_barge_in(true, true, true));
        assert!(cfg_override.duplex.should_arm_barge_in(true, true, false));
        assert!(cfg_override
            .duplex
            .is_barge_in_paused_for_builtin_speaker(true, true, true));
        assert!(!cfg_override
            .duplex
            .is_barge_in_paused_for_builtin_speaker(true, true, false));
        assert!(!cfg_override
            .duplex
            .is_barge_in_paused_for_builtin_speaker(false, true, true));
        assert!(!cfg_override
            .duplex
            .is_barge_in_paused_for_builtin_speaker(true, false, true));

        // Dual profile resolves crisp headset vs hardened speaker+AEC thresholds.
        let headset = cfg_partial.duplex.effective_barge_in_profile(false);
        assert!(!headset.is_builtin_speaker);
        assert_eq!(headset.aec_warmup_ms, 180);
        assert_eq!(headset.min_speech_ms, 224);
        assert_eq!(headset.hangover_frames, 2);
        assert!((headset.vad_threshold - 0.72).abs() < 1e-6);
        assert!((headset.min_rms - 0.015).abs() < 1e-6);

        let speaker = cfg_partial.duplex.effective_barge_in_profile(true);
        assert!(speaker.is_builtin_speaker);
        assert_eq!(speaker.aec_warmup_ms, 450);
        assert_eq!(speaker.min_speech_ms, 288);
        assert_eq!(speaker.hangover_frames, 1);
        assert!((speaker.vad_threshold - 0.85).abs() < 1e-6);
        assert!((speaker.min_rms - 0.045).abs() < 1e-6);

        // Out-of-range low values clamp safely.
        let p_low = dir.join("low.toml");
        std::fs::write(
            &p_low,
            "[duplex]\nbarge_in_vad_threshold = 0.10\nbarge_in_min_rms = -0.20\nbarge_in_aec_warmup_ms = 0\n",
        )
        .unwrap();
        let cfg_low = load_config_read_only(Some(&p_low)).unwrap();
        assert!((cfg_low.duplex.effective_barge_in_vad_threshold() - 0.50).abs() < 1e-6);
        assert!((cfg_low.duplex.effective_barge_in_min_rms() - 0.0).abs() < 1e-6);
        assert_eq!(cfg_low.duplex.barge_in_aec_warmup_ms, 0);

        // Out-of-range high values clamp safely.
        let p_high = dir.join("high.toml");
        std::fs::write(
            &p_high,
            "[duplex]\nbarge_in_vad_threshold = 1.50\nbarge_in_min_rms = 0.95\nbarge_in_aec_warmup_ms = 900\n",
        )
        .unwrap();
        let cfg_high = load_config_read_only(Some(&p_high)).unwrap();
        assert!((cfg_high.duplex.effective_barge_in_vad_threshold() - 0.99).abs() < 1e-6);
        assert!((cfg_high.duplex.effective_barge_in_min_rms() - 0.5).abs() < 1e-6);
        assert_eq!(cfg_high.duplex.barge_in_aec_warmup_ms, 900);

        // Non-finite values fall back cleanly to defaults.
        let nan_cfg = crate::types::DuplexConfig {
            barge_in_vad_threshold: f32::NAN,
            barge_in_min_rms: f32::INFINITY,
            ..Default::default()
        };
        assert!((nan_cfg.effective_barge_in_vad_threshold() - 0.85).abs() < 1e-6);
        assert!((nan_cfg.effective_barge_in_min_rms() - 0.045).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn files_config_toml_defaults_tilde_expansion_and_env_override() {
        let dir = std::env::temp_dir().join(format!("orca-cfg-files-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Omitted `[files]` falls back cleanly to defaults with tilde-expanded paths.
        let p_default = dir.join("default.toml");
        std::fs::write(&p_default, "[ledger]\nretention_days = 14\n").unwrap();
        let cfg_default = load_config_read_only(Some(&p_default)).unwrap();
        assert!(cfg_default.files.enabled);
        assert!(cfg_default
            .files
            .db_path
            .ends_with(Path::new("orca").join("file_index.db")));
        assert!(!cfg_default
            .files
            .db_path
            .to_string_lossy()
            .starts_with("~/"));
        assert_eq!(cfg_default.files.roots.len(), 7);
        assert!(cfg_default.files.roots.iter().all(|r| !r.starts_with("~/")));
        assert!(cfg_default.files.index_document_text);
        assert!(cfg_default.files.watch_enabled);
        assert_eq!(cfg_default.files.max_watches, 4096);
        assert_eq!(cfg_default.files.max_pdf_bytes, 50 * 1024 * 1024);
        assert_eq!(cfg_default.files.max_text_preview_chars, 3800);

        // 2. Explicit `[files]` TOML fields parse cleanly and expand `~/` on db_path & roots.
        let p_custom = dir.join("custom.toml");
        std::fs::write(
            &p_custom,
            r#"
[files]
enabled = false
db_path = "~/custom-state/file_index.db"
roots = ["~/Documents", "  ", "/tmp/shared-docs"]
index_document_text = false
watch_enabled = false
max_watches = 1024
max_pdf_bytes = 10485760
max_text_preview_chars = 2000
"#,
        )
        .unwrap();
        let cfg_custom = load_config_read_only(Some(&p_custom)).unwrap();
        assert!(!cfg_custom.files.enabled);
        assert!(cfg_custom
            .files
            .db_path
            .ends_with(Path::new("custom-state").join("file_index.db")));
        assert!(!cfg_custom.files.db_path.to_string_lossy().starts_with("~/"));
        assert_eq!(cfg_custom.files.roots.len(), 2);
        assert!(!cfg_custom.files.roots[0].starts_with("~/"));
        assert!(cfg_custom.files.roots[0].ends_with("Documents"));
        assert_eq!(cfg_custom.files.roots[1], "/tmp/shared-docs");
        assert!(!cfg_custom.files.index_document_text);
        assert!(!cfg_custom.files.watch_enabled);
        assert_eq!(cfg_custom.files.max_watches, 1024);
        assert_eq!(cfg_custom.files.max_pdf_bytes, 10_485_760);
        assert_eq!(cfg_custom.files.max_text_preview_chars, 2000);

        // 3. `ORCA_FILE_INDEX_DB` env override updates `cfg.files.db_path` (whitespace ignored).
        let mut cfg_env = Config::default();
        let empty_env = HashMap::from([("ORCA_FILE_INDEX_DB", "   ".to_string())]);
        let original_db = cfg_env.files.db_path.clone();
        apply_env_overrides(&mut cfg_env, |k| empty_env.get(k).cloned());
        assert_eq!(cfg_env.files.db_path, original_db);

        let override_env = HashMap::from([(
            "ORCA_FILE_INDEX_DB",
            "  ~/override-state/custom_index.db  ".to_string(),
        )]);
        apply_env_overrides(&mut cfg_env, |k| override_env.get(k).cloned());
        assert_eq!(
            cfg_env.files.db_path,
            PathBuf::from("~/override-state/custom_index.db")
        );
        expand_config_paths(&mut cfg_env);
        assert!(!cfg_env.files.db_path.to_string_lossy().starts_with("~/"));
        assert!(cfg_env
            .files
            .db_path
            .ends_with(Path::new("override-state").join("custom_index.db")));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn embeddings_config_toml_defaults_tilde_expansion_and_env_overrides() {
        let dir = std::env::temp_dir().join(format!("orca-cfg-embed-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Omitted `[embeddings]` falls back cleanly to defaults with tilde-expanded paths.
        let p_default = dir.join("default.toml");
        std::fs::write(&p_default, "[ledger]\nretention_days = 14\n").unwrap();
        let cfg_default = load_config_read_only(Some(&p_default)).unwrap();
        assert!(cfg_default.embeddings.enabled);
        assert!(cfg_default
            .embeddings
            .models_dir
            .ends_with(Path::new("orca").join("models")));
        assert!(!cfg_default
            .embeddings
            .models_dir
            .to_string_lossy()
            .starts_with("~/"));
        assert!(cfg_default.embeddings.ort_dylib_path.as_os_str().is_empty());
        assert_eq!(
            cfg_default.embeddings.model_filename,
            "bge-small-en-v1.5-int8.onnx"
        );
        assert_eq!(
            cfg_default.embeddings.vocab_filename,
            "bge-small-en-v1.5-vocab.txt"
        );
        assert_eq!(cfg_default.embeddings.intra_threads, 4);
        assert_eq!(cfg_default.embeddings.max_seq_len, 256);
        assert_eq!(cfg_default.embeddings.idle_unload_secs, 300);
        assert_eq!(cfg_default.embeddings.max_embedded_files, 15_000);
        assert_eq!(cfg_default.embeddings.max_embedded_memories, 10_000);

        // 2. Explicit `[embeddings]` TOML fields parse cleanly and expand `~/` on both paths.
        let p_custom = dir.join("custom.toml");
        std::fs::write(
            &p_custom,
            r#"
[embeddings]
enabled = false
models_dir = "~/custom-embed-models"
ort_dylib_path = "~/custom-ort/libonnxruntime.so"
model_filename = "custom-embed.onnx"
vocab_filename = "custom-vocab.txt"
intra_threads = 2
max_seq_len = 128
idle_unload_secs = 60
max_embedded_files = 5000
max_embedded_memories = 2500
"#,
        )
        .unwrap();
        let cfg_custom = load_config_read_only(Some(&p_custom)).unwrap();
        assert!(!cfg_custom.embeddings.enabled);
        assert!(cfg_custom
            .embeddings
            .models_dir
            .ends_with("custom-embed-models"));
        assert!(!cfg_custom
            .embeddings
            .models_dir
            .to_string_lossy()
            .starts_with("~/"));
        assert!(cfg_custom
            .embeddings
            .ort_dylib_path
            .ends_with(Path::new("custom-ort").join("libonnxruntime.so")));
        assert!(!cfg_custom
            .embeddings
            .ort_dylib_path
            .to_string_lossy()
            .starts_with("~/"));
        assert_eq!(cfg_custom.embeddings.model_filename, "custom-embed.onnx");
        assert_eq!(cfg_custom.embeddings.vocab_filename, "custom-vocab.txt");
        assert_eq!(cfg_custom.embeddings.intra_threads, 2);
        assert_eq!(cfg_custom.embeddings.max_seq_len, 128);
        assert_eq!(cfg_custom.embeddings.idle_unload_secs, 60);
        assert_eq!(cfg_custom.embeddings.max_embedded_files, 5_000);
        assert_eq!(cfg_custom.embeddings.max_embedded_memories, 2_500);

        // 3. `ORCA_MODELS_DIR` and `ORT_DYLIB_PATH` env overrides propagate to `cfg.embeddings`
        //    (ignoring whitespace-only values) and expand `~/` cleanly.
        let mut cfg_env = Config::default();
        let orig_models_dir = cfg_env.embeddings.models_dir.clone();
        let orig_ort = cfg_env.embeddings.ort_dylib_path.clone();
        let blank_env = HashMap::from([
            ("ORCA_MODELS_DIR", "   ".to_string()),
            ("ORT_DYLIB_PATH", "\t ".to_string()),
        ]);
        apply_env_overrides(&mut cfg_env, |k| blank_env.get(k).cloned());
        assert_eq!(cfg_env.embeddings.models_dir, orig_models_dir);
        assert_eq!(cfg_env.embeddings.ort_dylib_path, orig_ort);

        let override_env = HashMap::from([
            ("ORCA_MODELS_DIR", "  ~/env-models  ".to_string()),
            (
                "ORT_DYLIB_PATH",
                "  ~/env-ort/libonnxruntime.so  ".to_string(),
            ),
        ]);
        apply_env_overrides(&mut cfg_env, |k| override_env.get(k).cloned());
        assert_eq!(cfg_env.wake.models_dir, PathBuf::from("~/env-models"));
        assert_eq!(cfg_env.tts.models_dir, PathBuf::from("~/env-models"));
        assert_eq!(cfg_env.embeddings.models_dir, PathBuf::from("~/env-models"));
        assert_eq!(
            cfg_env.wake.ort_dylib_path,
            PathBuf::from("~/env-ort/libonnxruntime.so")
        );
        assert_eq!(
            cfg_env.tts.ort_dylib_path,
            PathBuf::from("~/env-ort/libonnxruntime.so")
        );
        assert_eq!(
            cfg_env.embeddings.ort_dylib_path,
            PathBuf::from("~/env-ort/libonnxruntime.so")
        );

        expand_config_paths(&mut cfg_env);
        assert!(!cfg_env
            .embeddings
            .models_dir
            .to_string_lossy()
            .starts_with("~/"));
        assert!(cfg_env.embeddings.models_dir.ends_with("env-models"));
        assert!(!cfg_env
            .embeddings
            .ort_dylib_path
            .to_string_lossy()
            .starts_with("~/"));
        assert!(cfg_env
            .embeddings
            .ort_dylib_path
            .ends_with(Path::new("env-ort").join("libonnxruntime.so")));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn chime_volume_and_ui_glow_mode_defaults_clamping_and_serde() {
        use crate::types::{AudioConfig, GlowMode, UiConfig};

        // 1. Default values match specification.
        let default_audio = AudioConfig::default();
        assert!((default_audio.chime_volume - 0.65).abs() < 1e-6);
        assert!((default_audio.effective_chime_volume() - 0.65).abs() < 1e-6);
        assert_eq!(UiConfig::default().glow_mode, GlowMode::Pill);

        let dir = std::env::temp_dir().join(format!("orca-cfg-chime-ui-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // 2. Omitted `[audio].chime_volume` and `[ui]` default cleanly.
        let p_default = dir.join("default.toml");
        std::fs::write(&p_default, "[audio]\nchimes_enabled = true\n").unwrap();
        let cfg_default = load_config_read_only(Some(&p_default)).unwrap();
        assert!((cfg_default.audio.chime_volume - 0.65).abs() < 1e-6);
        assert_eq!(cfg_default.ui.glow_mode, GlowMode::Pill);

        // 3. Out-of-range low and high `chime_volume` values clamp to 0.0..=1.0 on load.
        let p_low = dir.join("low.toml");
        std::fs::write(
            &p_low,
            "[audio]\nchime_volume = -0.4\n[ui]\nglow_mode = \"edge\"\n",
        )
        .unwrap();
        let cfg_low = load_config_read_only(Some(&p_low)).unwrap();
        assert!((cfg_low.audio.chime_volume - 0.0).abs() < 1e-6);
        assert_eq!(cfg_low.ui.glow_mode, GlowMode::Edge);

        let p_high = dir.join("high.toml");
        std::fs::write(
            &p_high,
            "[audio]\nchime_volume = 1.9\n[ui]\nglow_mode = \"off\"\n",
        )
        .unwrap();
        let cfg_high = load_config_read_only(Some(&p_high)).unwrap();
        assert!((cfg_high.audio.chime_volume - 1.0).abs() < 1e-6);
        assert_eq!(cfg_high.ui.glow_mode, GlowMode::Off);

        let p_mid = dir.join("mid.toml");
        std::fs::write(
            &p_mid,
            "[audio]\nchime_volume = 0.35\n[ui]\nglow_mode = \"pill\"\n",
        )
        .unwrap();
        let cfg_mid = load_config_read_only(Some(&p_mid)).unwrap();
        assert!((cfg_mid.audio.chime_volume - 0.35).abs() < 1e-6);
        assert_eq!(cfg_mid.ui.glow_mode, GlowMode::Pill);

        // 4. Non-finite `chime_volume` falls back cleanly to default 0.65.
        let nan_audio = AudioConfig {
            chime_volume: f32::NAN,
            ..AudioConfig::default()
        };
        assert!((nan_audio.effective_chime_volume() - 0.65).abs() < 1e-6);
        let inf_audio = AudioConfig {
            chime_volume: f32::INFINITY,
            ..AudioConfig::default()
        };
        assert!((inf_audio.effective_chime_volume() - 0.65).abs() < 1e-6);

        // 5. Invalid `glow_mode` fails cleanly with ConfigError::Parse.
        let p_bad = dir.join("bad_glow.toml");
        std::fs::write(&p_bad, "[ui]\nglow_mode = \"rainbow\"\n").unwrap();
        let err = load_config_read_only(Some(&p_bad)).unwrap_err();
        assert!(matches!(err, ConfigError::Parse { .. }));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn brain_config_toml_env_resolution_gemini_independence_and_usage_overrides() {
        use crate::types::BrainProviderKind;

        let dir = std::env::temp_dir().join(format!("orca-cfg-brain-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Legacy `[gemini]`-only config seamlessly falls back with zero `[brain]` section.
        let p_legacy = dir.join("legacy.toml");
        std::fs::write(
            &p_legacy,
            r#"
[gemini]
model = "gemini-3.8-flash"
thinking_level = "BUDGET_0"
timeout_secs = 30
max_history_turns = 8
"#,
        )
        .unwrap();
        let cfg_legacy = load_config_read_only(Some(&p_legacy)).unwrap();
        assert_eq!(
            cfg_legacy.effective_brain_provider(),
            BrainProviderKind::Gemini
        );
        assert_eq!(cfg_legacy.effective_brain_model(), "gemini-3.8-flash");
        assert_eq!(
            cfg_legacy.effective_brain_thinking_level(),
            Some("BUDGET_0")
        );
        assert_eq!(cfg_legacy.effective_brain_timeout_secs(), 30);
        assert_eq!(cfg_legacy.effective_brain_max_history_turns(), 8);

        // 2. `[brain] provider = "anthropic"` resolves `ANTHROPIC_API_KEY` while `GEMINI_API_KEY`
        //    independently resolves `cfg.gemini.api_key` (keeping DecisionClient working!),
        //    and Debug output redacts BOTH secrets.
        let p_anthropic = dir.join("anthropic.toml");
        std::fs::write(
            &p_anthropic,
            r#"
[brain]
provider = "anthropic"
model = "claude-sonnet-5-5"
effort = "low"
max_output_tokens = 1024
timeout_secs = 25

[usage.pricing_overrides."claude-sonnet-5-5"]
input_per_1m = 1.50
output_per_1m = 7.50
cache_read_per_1m = 0.075
cache_write_per_1m = 1.875
web_search_per_call_usd = 0.01
input_excludes_cache = true
"#,
        )
        .unwrap();
        let mut cfg_ant: Config =
            toml::from_str(&std::fs::read_to_string(&p_anthropic).unwrap()).unwrap();
        let env_both = HashMap::from([
            ("GEMINI_API_KEY", "gem-secret-for-decisions".to_string()),
            ("ANTHROPIC_API_KEY", "ant-secret-for-brain".to_string()),
        ]);
        apply_env_overrides(&mut cfg_ant, |k| env_both.get(k).cloned());
        assert_eq!(
            cfg_ant.effective_brain_provider(),
            BrainProviderKind::Anthropic
        );
        assert_eq!(cfg_ant.effective_brain_model(), "claude-sonnet-5-5");
        assert_eq!(
            cfg_ant.brain.api_key.as_deref(),
            Some("ant-secret-for-brain")
        );
        assert_eq!(
            cfg_ant.gemini.api_key.as_deref(),
            Some("gem-secret-for-decisions")
        );
        assert_eq!(cfg_ant.brain.effort.as_deref(), Some("low"));
        assert_eq!(cfg_ant.brain.max_output_tokens, Some(1024));
        let dbg_both = format!("{cfg_ant:?}");
        assert!(!dbg_both.contains("gem-secret-for-decisions"));
        assert!(!dbg_both.contains("ant-secret-for-brain"));
        assert!(dbg_both.contains("[REDACTED]"));

        // Verify `[usage.pricing_overrides]` loaded from TOML overrides built-in pricing.
        let sonnet_rates = cfg_ant.usage.pricing_for_model("claude-sonnet-5-5");
        assert!((sonnet_rates.input_per_1m - 1.50).abs() < 1e-12);
        assert!((sonnet_rates.cache_read_per_1m - 0.075).abs() < 1e-12);
        assert!(sonnet_rates.input_excludes_cache);

        // 3. Explicit `api_key_env` resolves custom env var; explicit non-empty `api_key` is
        //    NOT overwritten by provider default env var; blank `api_key` falls through to env.
        let mut cfg_custom_env: Config = toml::from_str(
            r#"
[brain]
provider = "openai_compatible"
api_key_env = "OPENROUTER_API_KEY"
api_key = "   "
base_url = "https://openrouter.ai/api/v1"
"#,
        )
        .unwrap();
        let env_or = HashMap::from([
            ("OPENAI_API_KEY", "wrong-openai-key".to_string()),
            ("OPENROUTER_API_KEY", "sk-or-correct-key".to_string()),
        ]);
        apply_env_overrides(&mut cfg_custom_env, |k| env_or.get(k).cloned());
        assert_eq!(
            cfg_custom_env.brain.api_key.as_deref(),
            Some("sk-or-correct-key")
        );

        let mut cfg_explicit_key: Config = toml::from_str(
            r#"
[brain]
provider = "openai_compatible"
base_url = "http://127.0.0.1:11434/v1"
api_key = "ollama"
"#,
        )
        .unwrap();
        apply_env_overrides(&mut cfg_explicit_key, |k| env_or.get(k).cloned());
        assert_eq!(cfg_explicit_key.brain.api_key.as_deref(), Some("ollama"));

        // 4. Invalid `brain.api_key_env` and `brain.provider` fail cleanly with ConfigError::Parse.
        let p_bad_env = dir.join("bad_env.toml");
        std::fs::write(&p_bad_env, "[brain]\napi_key_env = \"bad-name\"\n").unwrap();
        assert!(matches!(
            load_config_read_only(Some(&p_bad_env)).unwrap_err(),
            ConfigError::Parse { .. }
        ));

        let p_bad_prov = dir.join("bad_prov.toml");
        std::fs::write(&p_bad_prov, "[brain]\nprovider = \"bogus\"\n").unwrap();
        assert!(matches!(
            load_config_read_only(Some(&p_bad_prov)).unwrap_err(),
            ConfigError::Parse { .. }
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn openai_compatible_does_not_leak_openai_api_key_to_loopback_or_third_party_hosts() {
        let env = HashMap::from([
            ("OPENAI_API_KEY", "sk-openai-do-not-leak".to_string()),
            ("OPENROUTER_API_KEY", "sk-or-explicit-key".to_string()),
        ]);

        // Loopback hosts and third-party gateways without explicit `api_key_env` MUST NOT inherit OPENAI_API_KEY.
        for blocked_url in [
            "http://127.0.0.1:11434/v1",
            "http://localhost:11434/v1",
            "http://[::1]:11434/v1",
            "https://openrouter.ai/api/v1",
            "https://api.groq.com/openai/v1",
            "http://api.openai.com/v1",
            "https://api.openai.com.evil.example/v1",
        ] {
            let mut cfg: Config = toml::from_str(&format!(
                r#"
[brain]
provider = "openai_compatible"
model = "ollama/qwen3:8b"
base_url = "{blocked_url}"
"#
            ))
            .unwrap();
            assert_eq!(
                cfg.effective_brain_api_key_env(),
                None,
                "expected no default env var for '{blocked_url}'"
            );
            apply_env_overrides(&mut cfg, |k| env.get(k).cloned());
            assert_eq!(
                cfg.brain.api_key, None,
                "OPENAI_API_KEY must NEVER be inherited for '{blocked_url}'"
            );
        }

        // Unset/empty base_url or https://api.openai.com MAY inherit OPENAI_API_KEY.
        for allowed_toml in [
            "[brain]\nprovider = \"openai_compatible\"\n",
            "[brain]\nprovider = \"openai_compatible\"\nbase_url = \"   \"\n",
            "[brain]\nprovider = \"openai_compatible\"\nbase_url = \"https://api.openai.com/v1\"\n",
            "[brain]\nprovider = \"openai_compatible\"\nbase_url = \"https://API.OPENAI.COM\"\n",
        ] {
            let mut cfg: Config = toml::from_str(allowed_toml).unwrap();
            assert_eq!(
                cfg.effective_brain_api_key_env().as_deref(),
                Some("OPENAI_API_KEY"),
                "expected OPENAI_API_KEY default for {allowed_toml}"
            );
            apply_env_overrides(&mut cfg, |k| env.get(k).cloned());
            assert_eq!(
                cfg.brain.api_key.as_deref(),
                Some("sk-openai-do-not-leak"),
                "expected OPENAI_API_KEY inheritance for {allowed_toml}"
            );
        }

        // Explicit `api_key_env` still resolves cleanly for third-party hosts.
        let mut cfg_explicit: Config = toml::from_str(
            r#"
[brain]
provider = "openai_compatible"
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"
"#,
        )
        .unwrap();
        apply_env_overrides(&mut cfg_explicit, |k| env.get(k).cloned());
        assert_eq!(
            cfg_explicit.brain.api_key.as_deref(),
            Some("sk-or-explicit-key")
        );
    }

    #[test]
    fn anthropic_workspace_id_resolves_from_toml_or_env_override() {
        let env = HashMap::from([(
            "ANTHROPIC_WORKSPACE_ID",
            "  wrkspc_env_default  ".to_string(),
        )]);

        // 1. Omitted in TOML -> read from ANTHROPIC_WORKSPACE_ID env var.
        let mut cfg_omitted: Config =
            toml::from_str("[brain]\nprovider = \"anthropic\"\n").unwrap();
        apply_env_overrides(&mut cfg_omitted, |k| env.get(k).cloned());
        assert_eq!(
            cfg_omitted.brain.anthropic_workspace_id.as_deref(),
            Some("wrkspc_env_default")
        );

        // 2. Whitespace-only in TOML -> falls through to ANTHROPIC_WORKSPACE_ID env var.
        let mut cfg_blank: Config =
            toml::from_str("[brain]\nprovider = \"anthropic\"\nanthropic_workspace_id = \"   \"\n")
                .unwrap();
        apply_env_overrides(&mut cfg_blank, |k| env.get(k).cloned());
        assert_eq!(
            cfg_blank.brain.anthropic_workspace_id.as_deref(),
            Some("wrkspc_env_default")
        );

        // 3. Explicit non-empty TOML value is trimmed and takes precedence over env.
        let mut cfg_explicit: Config = toml::from_str(
            "[brain]\nprovider = \"anthropic\"\nanthropic_workspace_id = \"  wrkspc_toml_01  \"\n",
        )
        .unwrap();
        apply_env_overrides(&mut cfg_explicit, |k| env.get(k).cloned());
        assert_eq!(
            cfg_explicit.brain.anthropic_workspace_id.as_deref(),
            Some("wrkspc_toml_01")
        );
    }

    #[test]
    fn brain_effort_validation_enforces_allowed_values_and_claude_thinking_modes() {
        let dir = std::env::temp_dir().join(format!("orca-cfg-effort-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let write_and_load = |name: &str, body: &str| {
            let p = dir.join(name);
            std::fs::write(&p, body).unwrap();
            load_config_read_only(Some(&p))
        };

        // 1. Unrecognized non-empty effort strings fail closed with clear error listing all 5 values.
        for bad in ["turbo", "minimal", "none", "super", "extreme"] {
            let err = write_and_load(
                &format!("bad-{bad}.toml"),
                &format!("[brain]\nprovider = \"anthropic\"\nmodel = \"claude-opus-5-5\"\neffort = \"{bad}\"\n"),
            )
            .unwrap_err();
            let msg = err.to_string();
            assert!(
                matches!(err, ConfigError::Parse { .. }),
                "expected Parse error for invalid effort '{bad}', got {err:?}"
            );
            assert!(
                msg.contains("low, medium, high, xhigh, max"),
                "error for '{bad}' must list allowed efforts, got: {msg}"
            );

            // Also verify direct in-memory `validate_brain_config` catches invalid effort strings.
            let mut mem_cfg = Config::default();
            mem_cfg.brain.effort = Some(bad.to_string());
            let mem_err = validate_brain_config(&mut mem_cfg).unwrap_err();
            assert!(mem_err.contains("low, medium, high, xhigh, max"));
        }

        // 2. Whitespace-only effort normalizes to None; mixed-case effort normalizes to lowercase.
        let cfg_blank = write_and_load(
            "blank.toml",
            "[brain]\nprovider = \"anthropic\"\nmodel = \"claude-haiku-5-5\"\neffort = \"   \"\n",
        )
        .unwrap();
        assert_eq!(cfg_blank.brain.effort, None);

        let cfg_upper = write_and_load(
            "upper.toml",
            "[brain]\nprovider = \"anthropic\"\nmodel = \"claude-sonnet-5-5\"\neffort = \"  HIGH \"\n",
        )
        .unwrap();
        assert_eq!(cfg_upper.brain.effort.as_deref(), Some("high"));

        // 3. Haiku (explicit and implicit default) rejects xhigh and max fail-closed.
        for eff in ["xhigh", "max", "XHIGH", "Max"] {
            let err_explicit = write_and_load(
                &format!("haiku-{eff}.toml"),
                &format!("[brain]\nprovider = \"anthropic\"\nmodel = \"claude-haiku-5-5\"\neffort = \"{eff}\"\n"),
            )
            .unwrap_err();
            assert!(
                matches!(err_explicit, ConfigError::Validation { .. }),
                "expected Validation error for Haiku + '{eff}', got {err_explicit:?}"
            );
            let msg = err_explicit.to_string();
            assert!(
                msg.contains("disabled") && msg.contains("claude-opus-5-5"),
                "got: {msg}"
            );

            let err_default_haiku = write_and_load(
                &format!("haiku-default-{eff}.toml"),
                &format!("[brain]\nprovider = \"anthropic\"\neffort = \"{eff}\"\n"),
            )
            .unwrap_err();
            assert!(
                matches!(err_default_haiku, ConfigError::Validation { .. }),
                "expected Validation error for default Haiku + '{eff}', got {err_default_haiku:?}"
            );
        }

        // 4. Sonnet rejects xhigh and max fail-closed.
        for eff in ["xhigh", "max"] {
            let err = write_and_load(
                &format!("sonnet-{eff}.toml"),
                &format!("[brain]\nprovider = \"anthropic\"\nmodel = \"claude-sonnet-5-5\"\neffort = \"{eff}\"\n"),
            )
            .unwrap_err();
            assert!(
                matches!(err, ConfigError::Validation { .. }),
                "expected Validation error for Sonnet + '{eff}', got {err:?}"
            );
            let msg = err.to_string();
            assert!(
                msg.contains("between_tools") && msg.contains("claude-opus-5-5"),
                "got: {msg}"
            );
        }

        // 5. Haiku and Sonnet accept low, medium, high cleanly.
        for model in ["claude-haiku-5-5", "claude-sonnet-5-5"] {
            for eff in ["low", "medium", "high"] {
                let cfg = write_and_load(
                    &format!("{model}-{eff}.toml"),
                    &format!("[brain]\nprovider = \"anthropic\"\nmodel = \"{model}\"\neffort = \"{eff}\"\n"),
                )
                .unwrap();
                assert_eq!(cfg.brain.effort.as_deref(), Some(eff));
            }
        }

        // 6. Opus accepts all 5 effort values (low, medium, high, xhigh, max).
        for eff in ["low", "medium", "high", "xhigh", "max"] {
            let cfg = write_and_load(
                &format!("opus-{eff}.toml"),
                &format!("[brain]\nprovider = \"anthropic\"\nmodel = \"claude-opus-5-5\"\neffort = \"{eff}\"\n"),
            )
            .unwrap();
            assert_eq!(cfg.brain.effort.as_deref(), Some(eff));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn find_unknown_config_keys_accepts_example_and_defaults_and_catches_typos() {
        // 1. config.example.toml MUST produce 0 unknown keys.
        let example_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("config.example.toml");
        let example_raw = std::fs::read_to_string(&example_path).unwrap();
        assert_eq!(
            find_unknown_config_keys(&example_raw),
            Vec::<String>::new(),
            "config.example.toml must have zero unknown config keys"
        );

        // 2. Serialized Config::default() MUST produce 0 unknown keys.
        let default_toml = toml::to_string(&Config::default()).unwrap();
        assert_eq!(
            find_unknown_config_keys(&default_toml),
            Vec::<String>::new(),
            "Config::default() serialized TOML must have zero unknown config keys"
        );

        // 3. Optional fields and `[usage.pricing_overrides.<model>]` produce 0 unknown keys.
        let optional_valid = r#"
hyprland_escape_submap = "orca_active"

[brain]
provider = "anthropic"
model = "claude-haiku-5-5"
api_key_env = "ANTHROPIC_API_KEY"
base_url = "https://api.anthropic.com"
anthropic_workspace_id = "ws_test"
thinking_level = "MINIMAL"
effort = "low"
timeout_secs = 20
max_output_tokens = 1024
max_history_turns = 6
history_idle_reset_secs = 300
system_prompt = "Be concise."
send_window_title = false

[jobs]
default_workdir = "~/Work"
agy_pass_gemini_api_key = false
agy_gemini_api_key_env = "ORCA_AGY_GEMINI_API_KEY"
claude_pass_anthropic_api_key = false
codex_pass_openai_api_key = false
isolate_worker_loopback = true
usage_dir = "~/.local/state/omarchy/agents/usage"

[usage]
gemini_flash_lite_prompt_per_1m = 0.10
gemini_flash_lite_completion_per_1m = 0.40
gemini_flash_prompt_per_1m = 0.30
gemini_flash_completion_per_1m = 2.50
web_search_per_call_usd = 0.0035

[usage.pricing_overrides."my-custom-model"]
input_per_1m = 0.5
output_per_1m = 2.0
cache_read_per_1m = 0.05
cache_write_per_1m = 0.625
web_search_per_call_usd = 0.01
input_excludes_cache = true
"#;
        assert_eq!(
            find_unknown_config_keys(optional_valid),
            Vec::<String>::new()
        );

        let legacy_usage_keys = r#"
[usage]
flash_lite_prompt_per_1m = 0.10
flash_lite_completion_per_1m = 0.40
flash_prompt_per_1m = 0.30
flash_completion_per_1m = 2.50
"#;
        assert_eq!(
            find_unknown_config_keys(legacy_usage_keys),
            Vec::<String>::new()
        );

        // 4. Misspelled keys and unknown sections are detected cleanly without failing config load.
        let typos_toml = r#"
typo_top_level = true

[ui]
glow_mod = "pill"

[brain]
provider = "gemini"
efort = "low"

[nonexistent_section]
foo = 1

[usage.pricing_overrides."my-custom-model"]
input_per_1m = 0.5
inpt_per_1m = 9.9
"#;
        let unknown = find_unknown_config_keys(typos_toml);
        assert_eq!(
            unknown,
            vec![
                "brain.efort".to_string(),
                "nonexistent_section".to_string(),
                "typo_top_level".to_string(),
                "ui.glow_mod".to_string(),
                "usage.pricing_overrides.my-custom-model.inpt_per_1m".to_string(),
            ]
        );

        // Config load itself MUST still succeed so version downgrades never break startup.
        let dir = std::env::temp_dir().join(format!("orca-cfg-unknown-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        std::fs::write(&path, typos_toml).unwrap();
        let loaded = load_config_read_only(Some(&path)).unwrap();
        assert_eq!(loaded.ui.glow_mode, crate::types::GlowMode::Pill);

        // 5. Invalid TOML returns empty vec gracefully (parse errors handled by load_config).
        assert!(find_unknown_config_keys("[broken = ").is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn persist_brain_selection_preserves_comments_sibling_keys_and_round_trips() {
        let dir =
            std::env::temp_dir().join(format!("orca-cfg-persist-brain-{}", uuid::Uuid::new_v4()));
        let orca_dir = dir.join("orca");
        std::fs::create_dir_all(&orca_dir).unwrap();
        let path = orca_dir.join("config.toml");

        let original = r#"# Top-level user comment must stay intact
hyprland_escape_submap = "orca_active"

[gemini]
# Multiline prompt containing a decoy [brain] block must never be altered
system_prompt = """
Keep answers short.
[brain]
provider = "decoy"
model = "decoy-model"
"""
model = "gemini-3.5-flash-lite"

[brain]
# User comment inside [brain]
provider = "anthropic"   # inline provider comment
model = "claude-haiku-5-5"
effort = "low"
base_url = "https://proxy.example.invalid/v1"
api_key_env = "CUSTOM_BRAIN_KEY"
anthropic_workspace_id = "ws_demo_123"

[ui]
glow_mode = "edge" # keep ui section intact
"#;
        std::fs::write(&path, original).unwrap();

        // Same-provider switch (Haiku -> Sonnet) preserves base_url, api_key_env,
        // anthropic_workspace_id, compatible effort, comments, and sibling sections.
        persist_brain_selection(&path, "anthropic", "claude-sonnet-5-5").unwrap();

        let saved = std::fs::read_to_string(&path).unwrap();
        assert!(saved.contains("# Top-level user comment must stay intact"));
        assert!(saved.contains("# User comment inside [brain]"));
        assert!(saved.contains("provider = \"anthropic\"   # inline provider comment"));
        assert!(saved.contains("model = \"claude-sonnet-5-5\""));
        assert!(saved.contains("effort = \"low\""));
        assert!(saved.contains("base_url = \"https://proxy.example.invalid/v1\""));
        assert!(saved.contains("api_key_env = \"CUSTOM_BRAIN_KEY\""));
        assert!(saved.contains("anthropic_workspace_id = \"ws_demo_123\""));
        assert!(saved.contains("provider = \"decoy\"\nmodel = \"decoy-model\""));
        assert!(saved.contains("glow_mode = \"edge\" # keep ui section intact"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let file_mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(file_mode, 0o600);
        }

        // No leftover temp files in directory.
        let entries: Vec<String> = std::fs::read_dir(&orca_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["config.toml"]);

        let reloaded = load_config_read_only(Some(&path)).unwrap();
        assert_eq!(
            reloaded.effective_brain_provider(),
            BrainProviderKind::Anthropic
        );
        assert_eq!(reloaded.effective_brain_model(), "claude-sonnet-5-5");
        assert_eq!(reloaded.brain.effort.as_deref(), Some("low"));
        assert_eq!(
            reloaded.brain.base_url.as_deref(),
            Some("https://proxy.example.invalid/v1")
        );
        assert_eq!(
            reloaded.brain.api_key_env.as_deref(),
            Some("CUSTOM_BRAIN_KEY")
        );
        assert_eq!(
            reloaded.brain.anthropic_workspace_id.as_deref(),
            Some("ws_demo_123")
        );
        assert_eq!(reloaded.ui.glow_mode, GlowMode::Edge);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn persist_brain_selection_strips_provider_specific_keys_on_cross_provider_switch() {
        let dir =
            std::env::temp_dir().join(format!("orca-cfg-cross-prov-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Cross-provider switch `openai_compatible` -> `anthropic` MUST strip old `base_url`,
        //    inline `api_key`, `api_key_env`, and `effort`, while preserving unrelated comments,
        //    decoy multiline strings, `anthropic_workspace_id`, and sibling sections.
        let compat_path = dir.join("compat.toml");
        std::fs::write(
            &compat_path,
            r#"# Keep top-level comment
[gemini]
system_prompt = """
[brain]
base_url = "https://decoy.example.invalid/v1"
"""
model = "gemini-3.5-flash-lite"

[brain]
# Keep brain comment
provider = "openai_compatible"   # provider inline comment
model = "ollama/qwen3:8b"
base_url = "http://127.0.0.1:11434/v1"
api_key = "sk-old-inline-secret"
api_key_env = "OPENROUTER_API_KEY"
effort = "high"
anthropic_workspace_id = "ws_keep_me"

[ui]
glow_mode = "edge"
"#,
        )
        .unwrap();

        persist_brain_selection(&compat_path, "anthropic", "claude-haiku-5-5").unwrap();
        let saved = std::fs::read_to_string(&compat_path).unwrap();
        assert!(saved.contains("# Keep top-level comment"));
        assert!(saved.contains("# Keep brain comment"));
        assert!(saved.contains("provider = \"anthropic\"   # provider inline comment"));
        assert!(saved.contains("model = \"claude-haiku-5-5\""));
        assert!(saved.contains("base_url = \"https://decoy.example.invalid/v1\""));
        assert!(saved.contains("anthropic_workspace_id = \"ws_keep_me\""));
        assert!(saved.contains("glow_mode = \"edge\""));
        assert!(!saved.contains("127.0.0.1:11434"));
        assert!(!saved.contains("sk-old-inline-secret"));
        assert!(!saved.contains("OPENROUTER_API_KEY"));
        assert!(!saved.contains("effort = \"high\""));

        let reloaded = load_config_read_only(Some(&compat_path)).unwrap();
        assert_eq!(
            reloaded.effective_brain_provider(),
            BrainProviderKind::Anthropic
        );
        assert_eq!(reloaded.effective_brain_model(), "claude-haiku-5-5");
        assert_eq!(reloaded.brain.base_url, None);
        assert_eq!(reloaded.brain.api_key_env, None);
        assert_eq!(reloaded.brain.effort, None);
        assert_eq!(
            reloaded.brain.anthropic_workspace_id.as_deref(),
            Some("ws_keep_me")
        );
        // Verify raw TOML has no persisted inline api_key (independent of host env vars).
        let raw_cfg: Config = toml::from_str(&saved).unwrap();
        assert_eq!(raw_cfg.brain.api_key, None);
        assert_eq!(raw_cfg.brain.base_url, None);
        assert_eq!(raw_cfg.brain.api_key_env, None);
        assert_eq!(raw_cfg.brain.effort, None);

        // 2. Cross-provider switch Anthropic Opus (`effort = "max"`) -> OpenAI MUST strip
        //    `effort = "max"` as well as old `base_url`/`api_key`/`api_key_env` so restart never
        //    sends `reasoning.effort = "max"` (HTTP 400) to OpenAI.
        let opus_path = dir.join("opus-to-openai.toml");
        std::fs::write(
            &opus_path,
            "# keep comment\n[brain]\nprovider = \"anthropic\"\nmodel = \"claude-opus-5-5\"\neffort = \"max\"\nbase_url = \"https://anthropic-proxy.example.invalid\"\napi_key = \"sk-ant-inline\"\napi_key_env = \"CUSTOM_ANT_KEY\"\nanthropic_workspace_id = \"ws_opus\"\n\n[ui]\nglow_mode = \"pill\"\n",
        )
        .unwrap();
        persist_brain_selection(&opus_path, "openai", "gpt-6-luna").unwrap();
        let saved_openai = std::fs::read_to_string(&opus_path).unwrap();
        assert!(saved_openai.contains("# keep comment"));
        assert!(saved_openai.contains("anthropic_workspace_id = \"ws_opus\""));
        assert!(saved_openai.contains("glow_mode = \"pill\""));
        let raw_openai: Config = toml::from_str(&saved_openai).unwrap();
        assert_eq!(
            raw_openai.effective_brain_provider(),
            BrainProviderKind::Openai
        );
        assert_eq!(raw_openai.effective_brain_model(), "gpt-6-luna");
        assert_eq!(raw_openai.brain.base_url, None);
        assert_eq!(raw_openai.brain.api_key, None);
        assert_eq!(raw_openai.brain.api_key_env, None);
        assert_eq!(raw_openai.brain.effort, None);

        // 3. Persisted `[brain]` with absent `provider` defaults to `gemini`; switching to
        //    `anthropic` detects the cross-provider boundary and strips provider-specific keys.
        let implicit_gem_path = dir.join("implicit-gemini.toml");
        std::fs::write(
            &implicit_gem_path,
            "[brain]\nmodel = \"gemini-3.5-flash-lite\"\nbase_url = \"https://gem-proxy.example.invalid\"\napi_key = \"gem-inline\"\napi_key_env = \"CUSTOM_GEM\"\neffort = \"low\"\n",
        )
        .unwrap();
        persist_brain_selection(&implicit_gem_path, "anthropic", "claude-sonnet-5-5").unwrap();
        let raw_after_gem: Config =
            toml::from_str(&std::fs::read_to_string(&implicit_gem_path).unwrap()).unwrap();
        assert_eq!(
            raw_after_gem.effective_brain_provider(),
            BrainProviderKind::Anthropic
        );
        assert_eq!(raw_after_gem.brain.base_url, None);
        assert_eq!(raw_after_gem.brain.api_key, None);
        assert_eq!(raw_after_gem.brain.api_key_env, None);
        assert_eq!(raw_after_gem.brain.effort, None);

        // 4. Inline table `brain = { ... }` cross-provider switch triggers fallback table rewrite
        //    and still strips all provider-specific keys cleanly.
        let inline_path = dir.join("inline-table.toml");
        std::fs::write(
            &inline_path,
            "brain = { provider = \"openai_compatible\", model = \"qwen3\", base_url = \"http://127.0.0.1:11434/v1\", api_key = \"sk-local\", api_key_env = \"LOCAL_KEY\", effort = \"max\" }\n",
        )
        .unwrap();
        persist_brain_selection(&inline_path, "openai", "gpt-6-luna").unwrap();
        let raw_inline: Config =
            toml::from_str(&std::fs::read_to_string(&inline_path).unwrap()).unwrap();
        assert_eq!(
            raw_inline.effective_brain_provider(),
            BrainProviderKind::Openai
        );
        assert_eq!(raw_inline.effective_brain_model(), "gpt-6-luna");
        assert_eq!(raw_inline.brain.base_url, None);
        assert_eq!(raw_inline.brain.api_key, None);
        assert_eq!(raw_inline.brain.api_key_env, None);
        assert_eq!(raw_inline.brain.effort, None);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_candidate_brain_config_clears_cross_provider_effort_and_preserves_non_brain_overrides()
    {
        let mut base = Config::default();
        base.brain.provider = Some(BrainProviderKind::Anthropic);
        base.brain.model = Some("claude-opus-5-5".to_string());
        base.brain.effort = Some("max".to_string());
        base.brain.base_url = Some("https://anthropic-proxy.example.invalid".to_string());
        base.brain.api_key = Some("sk-ant-inline".to_string());
        base.brain.api_key_env = Some("CUSTOM_ANT_KEY".to_string());
        base.brain.anthropic_workspace_id = Some("ws_custom".to_string());
        // Simulate CLI overrides & expanded paths that MUST NOT be clobbered by env vars.
        base.ipc.socket_path = PathBuf::from("/run/custom-cli/orca.sock");
        base.ledger.db_path = PathBuf::from("/var/tmp/custom-cli/ledger.db");
        base.files.db_path = PathBuf::from("/var/tmp/custom-cli/files.db");
        base.wake.models_dir = PathBuf::from("/opt/custom/models");
        base.tts.models_dir = PathBuf::from("/opt/custom/models");
        base.embeddings.models_dir = PathBuf::from("/opt/custom/models");
        base.wake.ort_dylib_path = PathBuf::from("/opt/custom/libonnxruntime.so");
        base.browser.socket_path = Some("/run/custom-cli/browser.sock".to_string());

        let startup_brain = base.brain.clone();
        let env = HashMap::from([
            ("OPENAI_API_KEY", "sk-openai-test".to_string()),
            ("ANTHROPIC_API_KEY", "sk-ant-env-test".to_string()),
            ("CUSTOM_ANT_KEY", "sk-ant-custom-env".to_string()),
            ("ORCA_SOCKET_PATH", "~/unexpanded-env.sock".to_string()),
            ("ORCA_LEDGER_DB", "~/unexpanded-ledger.db".to_string()),
            ("ORCA_FILE_INDEX_DB", "~/unexpanded-files.db".to_string()),
            ("ORCA_MODELS_DIR", "~/unexpanded-models".to_string()),
            ("ORT_DYLIB_PATH", "~/unexpanded-ort.so".to_string()),
            (
                "ORCA_BROWSER_SOCKET",
                "~/unexpanded-browser.sock".to_string(),
            ),
            ("ORCA_GEMINI_MODEL", "gemini-override-ignored".to_string()),
        ]);

        // 1. Cross-provider Anthropic Opus (`effort = "max"`) -> OpenAI clears `effort`,
        //    `base_url`, `api_key_env`, and old inline `api_key`, resolves `OPENAI_API_KEY`,
        //    and leaves ALL non-brain CLI overrides completely intact!
        let to_openai = build_candidate_brain_config(
            &base,
            Some(&startup_brain),
            None,
            BrainProviderKind::Openai,
            "gpt-6-luna",
            |k| env.get(k).cloned(),
        )
        .unwrap();
        assert_eq!(
            to_openai.effective_brain_provider(),
            BrainProviderKind::Openai
        );
        assert_eq!(to_openai.effective_brain_model(), "gpt-6-luna");
        assert_eq!(to_openai.brain.effort, None);
        assert_eq!(to_openai.brain.base_url, None);
        assert_eq!(to_openai.brain.api_key_env, None);
        assert_eq!(to_openai.brain.api_key.as_deref(), Some("sk-openai-test"));
        assert_eq!(
            to_openai.ipc.socket_path,
            PathBuf::from("/run/custom-cli/orca.sock")
        );
        assert_eq!(
            to_openai.ledger.db_path,
            PathBuf::from("/var/tmp/custom-cli/ledger.db")
        );
        assert_eq!(
            to_openai.files.db_path,
            PathBuf::from("/var/tmp/custom-cli/files.db")
        );
        assert_eq!(
            to_openai.wake.models_dir,
            PathBuf::from("/opt/custom/models")
        );
        assert_eq!(
            to_openai.tts.models_dir,
            PathBuf::from("/opt/custom/models")
        );
        assert_eq!(
            to_openai.embeddings.models_dir,
            PathBuf::from("/opt/custom/models")
        );
        assert_eq!(
            to_openai.wake.ort_dylib_path,
            PathBuf::from("/opt/custom/libonnxruntime.so")
        );
        assert_eq!(
            to_openai.browser.socket_path.as_deref(),
            Some("/run/custom-cli/browser.sock")
        );

        // Also verified when `startup_brain_cfg` is None.
        let to_openai_no_startup = build_candidate_brain_config(
            &base,
            None,
            None,
            BrainProviderKind::Openai,
            "gpt-6-luna",
            |k| env.get(k).cloned(),
        )
        .unwrap();
        assert_eq!(to_openai_no_startup.brain.effort, None);
        assert_eq!(to_openai_no_startup.brain.base_url, None);
        assert_eq!(
            to_openai_no_startup.ipc.socket_path,
            PathBuf::from("/run/custom-cli/orca.sock")
        );

        // 2. Same-provider Anthropic Opus (`effort = "max"`) -> Haiku/Sonnet clears incompatible
        //    effort while preserving `base_url`, `api_key_env`, and `anthropic_workspace_id`.
        for model in ["claude-haiku-5-5", "claude-sonnet-5-5"] {
            let cand = build_candidate_brain_config(
                &base,
                Some(&startup_brain),
                None,
                BrainProviderKind::Anthropic,
                model,
                |k| env.get(k).cloned(),
            )
            .unwrap();
            assert_eq!(cand.brain.effort, None);
            assert_eq!(
                cand.brain.base_url.as_deref(),
                Some("https://anthropic-proxy.example.invalid")
            );
            assert_eq!(cand.brain.api_key_env.as_deref(), Some("CUSTOM_ANT_KEY"));
            assert_eq!(
                cand.brain.anthropic_workspace_id.as_deref(),
                Some("ws_custom")
            );
        }

        // 3. Same-provider Anthropic with compatible effort (`"low"`) keeps effort + sibling keys.
        let mut base_low = base.clone();
        base_low.brain.effort = Some("low".to_string());
        let startup_low = base_low.brain.clone();
        let to_sonnet = build_candidate_brain_config(
            &base_low,
            Some(&startup_low),
            None,
            BrainProviderKind::Anthropic,
            "claude-sonnet-5-5",
            |k| env.get(k).cloned(),
        )
        .unwrap();
        assert_eq!(to_sonnet.brain.effort.as_deref(), Some("low"));
        assert_eq!(
            to_sonnet.brain.base_url.as_deref(),
            Some("https://anthropic-proxy.example.invalid")
        );
        assert_eq!(
            to_sonnet.brain.anthropic_workspace_id.as_deref(),
            Some("ws_custom")
        );
    }

    #[test]
    fn persist_brain_selection_creates_missing_file_and_appends_section_when_absent() {
        let dir =
            std::env::temp_dir().join(format!("orca-cfg-persist-create-{}", uuid::Uuid::new_v4()));
        let missing_path = dir.join("orca").join("config.toml");

        // 1. Creates missing directory (0700) and file (0600) cleanly.
        persist_brain_selection(&missing_path, "openai", "gpt-6-luna").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = std::fs::metadata(missing_path.parent().unwrap())
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            let file_mode = std::fs::metadata(&missing_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(dir_mode, 0o700);
            assert_eq!(file_mode, 0o600);
        }
        let cfg = load_config_read_only(Some(&missing_path)).unwrap();
        assert_eq!(cfg.effective_brain_provider(), BrainProviderKind::Openai);
        assert_eq!(cfg.effective_brain_model(), "gpt-6-luna");

        // 2. Appends [brain] without clobbering commented `# [brain]` examples.
        let commented_path = dir.join("commented.toml");
        let commented =
            "# Example:\n# [brain]\n# provider = \"gemini\"\n\n[ui]\nglow_mode = \"pill\"\n";
        std::fs::write(&commented_path, commented).unwrap();
        persist_brain_selection(&commented_path, "anthropic", "claude-haiku-5-5").unwrap();
        let saved = std::fs::read_to_string(&commented_path).unwrap();
        assert!(saved.contains("# [brain]\n# provider = \"gemini\""));
        let reloaded = load_config_read_only(Some(&commented_path)).unwrap();
        assert_eq!(
            reloaded.effective_brain_provider(),
            BrainProviderKind::Anthropic
        );
        assert_eq!(reloaded.effective_brain_model(), "claude-haiku-5-5");
        assert_eq!(reloaded.ui.glow_mode, GlowMode::Pill);

        // 3. Switching from Opus (`effort = "max"`) to Haiku clears incompatible effort cleanly.
        let opus_path = dir.join("opus.toml");
        std::fs::write(
            &opus_path,
            "[brain]\nprovider = \"anthropic\"\nmodel = \"claude-opus-5-5\"\neffort = \"max\"\n",
        )
        .unwrap();
        persist_brain_selection(&opus_path, "anthropic", "claude-haiku-5-5").unwrap();
        let haiku_cfg = load_config_read_only(Some(&opus_path)).unwrap();
        assert_eq!(haiku_cfg.effective_brain_model(), "claude-haiku-5-5");
        assert_eq!(haiku_cfg.brain.effort, None);

        // 4. Rejects invalid provider or unsafe model without mutating file.
        let before = std::fs::read_to_string(&opus_path).unwrap();
        assert!(matches!(
            persist_brain_selection(&opus_path, "bogus", "claude-haiku-5-5"),
            Err(ConfigError::Validation { .. })
        ));
        assert!(matches!(
            persist_brain_selection(&opus_path, "gemini", ""),
            Err(ConfigError::Validation { .. })
        ));
        assert!(matches!(
            persist_brain_selection(&opus_path, "gemini", "bad model"),
            Err(ConfigError::Validation { .. })
        ));
        assert!(matches!(
            persist_brain_selection(&opus_path, "gemini", "bad\n[ui]\nglow_mode=\"off\""),
            Err(ConfigError::Validation { .. })
        ));
        assert!(matches!(
            persist_brain_selection(&opus_path, "gemini", &"a".repeat(129)),
            Err(ConfigError::Validation { .. })
        ));
        assert_eq!(std::fs::read_to_string(&opus_path).unwrap(), before);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn persist_glow_mode_updates_creates_preserves_comments_and_round_trips() {
        let dir =
            std::env::temp_dir().join(format!("orca-cfg-persist-glow-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Existing [ui] section preserves inline comments and unrelated sections.
        let path = dir.join("config.toml");
        std::fs::write(
            &path,
            "# keep header\n[brain]\nprovider = \"gemini\"\n\n[ui]\n# glow comment\nglow_mode = \"pill\"   # inline glow comment\n",
        )
        .unwrap();

        for mode in [GlowMode::Edge, GlowMode::Off, GlowMode::Pill] {
            persist_glow_mode(&path, mode).unwrap();
            let raw = std::fs::read_to_string(&path).unwrap();
            assert!(raw.contains("# keep header"));
            assert!(raw.contains("# glow comment"));
            assert!(raw.contains("# inline glow comment"));
            let reloaded = load_config_read_only(Some(&path)).unwrap();
            assert_eq!(reloaded.ui.glow_mode, mode);
            assert_eq!(
                reloaded.effective_brain_provider(),
                BrainProviderKind::Gemini
            );
        }

        // 2. Creates file + [ui] section cleanly when absent.
        let fresh = dir.join("nested").join("orca").join("config.toml");
        persist_glow_mode(&fresh, GlowMode::Edge).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let file_mode = std::fs::metadata(&fresh).unwrap().permissions().mode() & 0o777;
            assert_eq!(file_mode, 0o600);
        }
        let reloaded = load_config_read_only(Some(&fresh)).unwrap();
        assert_eq!(reloaded.ui.glow_mode, GlowMode::Edge);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn persist_helpers_refuse_symlink_target_and_symlink_parent_directories() {
        use std::os::unix::fs::symlink;

        let dir = std::env::temp_dir().join(format!("orca-cfg-symlink-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Symlink target file MUST be rejected without mutating target.
        let real_file = dir.join("real.toml");
        std::fs::write(&real_file, "[ui]\nglow_mode = \"pill\"\n").unwrap();
        let link_file = dir.join("link.toml");
        symlink(&real_file, &link_file).unwrap();

        assert!(persist_brain_selection(&link_file, "anthropic", "claude-haiku-5-5").is_err());
        assert!(persist_glow_mode(&link_file, GlowMode::Off).is_err());
        assert_eq!(
            std::fs::read_to_string(&real_file).unwrap(),
            "[ui]\nglow_mode = \"pill\"\n"
        );

        // 2. Symlink parent directory MUST be rejected without creating or modifying files inside.
        let real_parent = dir.join("real-dir");
        std::fs::create_dir_all(&real_parent).unwrap();
        let link_parent = dir.join("link-dir");
        symlink(&real_parent, &link_parent).unwrap();
        let nested_under_symlink = link_parent.join("config.toml");

        assert!(persist_brain_selection(&nested_under_symlink, "openai", "gpt-6-luna").is_err());
        assert!(persist_glow_mode(&nested_under_symlink, GlowMode::Edge).is_err());
        assert!(!real_parent.join("config.toml").exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_brain_options_checks_keys_without_cross_leaking_and_includes_custom_model() {
        let mut cfg = Config::default();
        cfg.brain.provider = Some(BrainProviderKind::OpenaiCompatible);
        cfg.brain.model = Some("ollama/qwen3:8b".to_string());
        cfg.brain.base_url = Some("http://127.0.0.1:11434/v1".to_string());
        let startup_brain = cfg.brain.clone();

        let env = HashMap::from([
            ("GEMINI_API_KEY", "test-gem-secret-value".to_string()),
            ("ANTHROPIC_API_KEY", "test-ant-secret-value".to_string()),
        ]);

        let custom_startup = (
            BrainProviderKind::OpenaiCompatible,
            "ollama/qwen3:8b".to_string(),
        );
        let opts = build_brain_options_with_env(
            &cfg,
            Some(&startup_brain),
            None,
            Some(&custom_startup),
            ("gemini", "gemini-3.5-flash-lite"),
            |k| env.get(k).cloned(),
        );

        assert_eq!(opts.len(), 7);
        assert_eq!(opts[0].provider, "gemini");
        assert_eq!(opts[0].model, "gemini-3.5-flash-lite");
        assert_eq!(opts[0].label, "Gemini 3.5 Flash-Lite");
        assert_eq!(opts[0].short_label, "Gemini");
        assert!(opts[0].available);

        assert_eq!(opts[1].provider, "anthropic");
        assert_eq!(opts[1].model, "claude-haiku-5-5");
        assert_eq!(opts[1].short_label, "Haiku 5.5");
        assert!(opts[1].available);

        assert_eq!(opts[2].provider, "anthropic");
        assert_eq!(opts[2].model, "claude-sonnet-5-5");
        assert_eq!(opts[2].short_label, "Sonnet 5.5");
        assert!(opts[2].available);

        assert_eq!(opts[3].provider, "openai");
        assert_eq!(opts[3].model, "gpt-6-luna");
        assert!(
            !opts[3].available,
            "OpenAI key is unset so must be unavailable"
        );

        assert_eq!(opts[4].model, "gemini-helium");
        assert!(opts[4].available);
        assert_eq!(opts[5].model, "gemini-3.8-flash");
        assert!(opts[5].available);
        assert_eq!(opts[6].provider, "openai_compatible");
        assert_eq!(opts[6].model, "ollama/qwen3:8b");
        assert_eq!(opts[6].short_label, "qwen3:8b");
        assert!(
            opts[6].available,
            "local loopback Ollama should be available"
        );

        // Zero secrets or URLs in serialized options.
        let json = serde_json::to_string(&opts).unwrap();
        assert!(!json.contains("test-gem-secret-value"));
        assert!(!json.contains("test-ant-secret-value"));
        assert!(!json.contains("127.0.0.1"));
    }

    #[test]
    fn runtime_config_validation_loopback_rejection_and_known_keys() {
        let dir = std::env::temp_dir().join(format!("orca-rt-cfg-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Valid [runtime] section parses, normalizes thinking level, clamps timeout, and has 0 unknown keys.
        let valid_raw = r#"
[runtime]
mode = "local"
local_base_url = "http://127.0.0.1:11434/v1/"
local_model = "ollama/qwen3:8b"
live_model = "gemini-4-live"
live_voice = "Aoede"
live_thinking_level = "low"
live_idle_timeout_secs = 999
live_proactive_screen = true
"#;
        assert!(find_unknown_config_keys(valid_raw).is_empty());
        let p_valid = dir.join("valid.toml");
        std::fs::write(&p_valid, valid_raw).unwrap();
        let cfg = load_config_read_only(Some(&p_valid)).unwrap();
        assert_eq!(cfg.runtime.mode, RuntimeMode::Local);
        assert_eq!(cfg.runtime.local_base_url, "http://127.0.0.1:11434/v1");
        assert_eq!(cfg.runtime.local_model, "ollama/qwen3:8b");
        assert_eq!(cfg.runtime.live_model, "gemini-4-live");
        assert_eq!(cfg.runtime.live_voice, "Aoede");
        assert_eq!(cfg.runtime.live_thinking_level, "LOW");
        assert_eq!(cfg.runtime.live_idle_timeout_secs, 300);
        assert!(cfg.runtime.live_proactive_screen);
        assert!(is_local_runtime_configured(&cfg));

        // Typo inside [runtime] is surfaced by find_unknown_config_keys.
        let typo_keys = find_unknown_config_keys("[runtime]\nmod = \"local\"\n");
        assert_eq!(typo_keys, vec!["runtime.mod".to_string()]);

        // 2. Non-loopback local_base_url MUST fail closed in load_config!
        for bad_url in [
            "https://evil.example/v1",
            "http://evil.example/v1",
            "http://192.168.1.50:11434/v1",
            "http://0.0.0.0:11434/v1",
            "http://user:pw@127.0.0.1:11434/v1",
            "http://127.0.0.1:11434/v1?leak=1",
        ] {
            let p_bad = dir.join("bad_url.toml");
            std::fs::write(
                &p_bad,
                format!("[runtime]\nlocal_base_url = \"{bad_url}\"\n"),
            )
            .unwrap();
            assert!(
                matches!(
                    load_config_read_only(Some(&p_bad)),
                    Err(ConfigError::Validation { .. })
                ),
                "expected non-loopback local_base_url '{bad_url}' to fail validation"
            );
        }

        // 3. Invalid live_thinking_level, live_voice, and live_model fail closed.
        let p_bad_think = dir.join("bad_think.toml");
        std::fs::write(
            &p_bad_think,
            "[runtime]\nlive_thinking_level = \"EXTREME\"\n",
        )
        .unwrap();
        assert!(matches!(
            load_config_read_only(Some(&p_bad_think)),
            Err(ConfigError::Validation { .. })
        ));

        let p_bad_voice = dir.join("bad_voice.toml");
        std::fs::write(
            &p_bad_voice,
            format!("[runtime]\nlive_voice = \"{}\"\n", "a".repeat(65)),
        )
        .unwrap();
        assert!(matches!(
            load_config_read_only(Some(&p_bad_voice)),
            Err(ConfigError::Validation { .. })
        ));

        let p_bad_voice_chars = dir.join("bad_voice_chars.toml");
        std::fs::write(
            &p_bad_voice_chars,
            "[runtime]\nlive_voice = \"bad voice!\"\n",
        )
        .unwrap();
        assert!(matches!(
            load_config_read_only(Some(&p_bad_voice_chars)),
            Err(ConfigError::Validation { .. })
        ));

        let p_bad_live_model = dir.join("bad_live_model.toml");
        std::fs::write(&p_bad_live_model, "[runtime]\nlive_model = \"../escape\"\n").unwrap();
        assert!(matches!(
            load_config_read_only(Some(&p_bad_live_model)),
            Err(ConfigError::Validation { .. })
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn format_runtime_mode_label_and_cloud_live_readiness() {
        let mut cfg = Config::default();
        assert_eq!(
            format_runtime_mode_label(RuntimeMode::Local, "Claude Sonnet 5.5", &cfg.runtime),
            "Local · Ollama"
        );
        assert_eq!(
            format_runtime_mode_label(RuntimeMode::Hybrid, "Claude Sonnet 5.5", &cfg.runtime),
            "Hybrid · Claude Sonnet 5.5"
        );
        assert_eq!(
            format_runtime_mode_label(RuntimeMode::Cloud, "Claude Sonnet 5.5", &cfg.runtime),
            "Cloud · Gemini 4 Live"
        );

        let mut custom_rt = cfg.runtime.clone();
        custom_rt.local_base_url = "http://127.0.0.1:1234/v1".to_string();
        custom_rt.local_model = "local/qwen3-8b".to_string();
        assert_eq!(
            format_runtime_mode_label(RuntimeMode::Local, "", &custom_rt),
            "Local · qwen3-8b"
        );

        assert!(!is_cloud_live_configured_with_env(&cfg, None, |_| None));
        assert!(is_cloud_live_configured_with_env(&cfg, None, |k| {
            (k == "GEMINI_API_KEY").then(|| "test-key".to_string())
        }));
        assert!(is_cloud_live_configured_with_env(
            &cfg,
            Some("startup-gem-key"),
            |_| None
        ));
        cfg.gemini.api_key = Some("cfg-gem-key".to_string());
        assert!(is_cloud_live_configured_with_env(&cfg, None, |_| None));
    }

    #[test]
    fn persist_runtime_mode_surgical_0600_roundtrip_and_symlink_rejection() {
        let dir = std::env::temp_dir().join(format!("orca-persist-rt-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");

        // 1. Updates existing [runtime] surgically while preserving comments & unrelated sections.
        std::fs::write(
            &path,
            "# keep header comment\n[brain]\nprovider = \"anthropic\"\nmodel = \"claude-sonnet-5-5\"\n\n[runtime]\n# runtime comment\nmode = \"hybrid\"   # inline runtime comment\nlocal_base_url = \"http://127.0.0.1:11434/v1\"\n\n[ui]\nglow_mode = \"edge\"\n",
        )
        .unwrap();

        for mode in [RuntimeMode::Local, RuntimeMode::Cloud, RuntimeMode::Hybrid] {
            persist_runtime_mode(&path, mode).unwrap();
            let raw = std::fs::read_to_string(&path).unwrap();
            assert!(raw.contains("# keep header comment"));
            assert!(raw.contains("# runtime comment"));
            assert!(raw.contains("# inline runtime comment"));
            assert!(raw.contains("glow_mode = \"edge\""));
            assert!(raw.contains("model = \"claude-sonnet-5-5\""));
            let reloaded = load_config_read_only(Some(&path)).unwrap();
            assert_eq!(reloaded.runtime.mode, mode);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let perms = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
                assert_eq!(perms, 0o600);
            }
        }

        // 2. Creates fresh file with 0600 permissions when missing.
        let fresh = dir.join("nested").join("config.toml");
        persist_runtime_mode(&fresh, RuntimeMode::Local).unwrap();
        let fresh_cfg = load_config_read_only(Some(&fresh)).unwrap();
        assert_eq!(fresh_cfg.runtime.mode, RuntimeMode::Local);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = std::fs::metadata(&fresh).unwrap().permissions().mode() & 0o777;
            assert_eq!(perms, 0o600);
        }

        // 3. Rejects symlink target & symlink parent directory without mutating target.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let real_file = dir.join("real.toml");
            std::fs::write(&real_file, "[runtime]\nmode = \"hybrid\"\n").unwrap();
            let link_file = dir.join("link.toml");
            symlink(&real_file, &link_file).unwrap();
            assert!(persist_runtime_mode(&link_file, RuntimeMode::Local).is_err());
            assert_eq!(
                std::fs::read_to_string(&real_file).unwrap(),
                "[runtime]\nmode = \"hybrid\"\n"
            );

            let real_parent = dir.join("real-parent");
            std::fs::create_dir_all(&real_parent).unwrap();
            let link_parent = dir.join("link-parent");
            symlink(&real_parent, &link_parent).unwrap();
            assert!(
                persist_runtime_mode(&link_parent.join("config.toml"), RuntimeMode::Cloud).is_err()
            );
            assert!(!real_parent.join("config.toml").exists());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn asr_config_defaults_parsing_clamping_tilde_expansion_and_env_overrides() {
        use crate::types::AsrBackendKind;
        use std::str::FromStr;

        // 1. AsrBackendKind canonical Display / as_str / FromStr / serde.
        for (kind, wire) in [
            (AsrBackendKind::Auto, "auto"),
            (AsrBackendKind::Onnx, "onnx"),
            (AsrBackendKind::Superwhisper, "superwhisper"),
        ] {
            assert_eq!(kind.as_str(), wire);
            assert_eq!(kind.to_string(), wire);
            assert_eq!(AsrBackendKind::from_str(wire).unwrap(), kind);
            assert_eq!(
                AsrBackendKind::from_str(&format!(" {} ", wire.to_ascii_uppercase())).unwrap(),
                kind
            );
            let encoded = serde_json::to_string(&kind).unwrap();
            assert_eq!(encoded, format!("\"{wire}\""));
            let decoded: AsrBackendKind = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, kind);
        }
        assert!(AsrBackendKind::from_str("whisper").is_err());

        // 2. Legacy `[asr]` with only superwhisper_bin/timeout_secs stays 100% backward-compatible.
        let dir = std::env::temp_dir().join(format!("orca-cfg-asr-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let legacy_path = dir.join("legacy.toml");
        std::fs::write(
            &legacy_path,
            "[asr]\nsuperwhisper_bin = \"/opt/sw\"\ntimeout_secs = 22\n",
        )
        .unwrap();
        let legacy_cfg = load_config_read_only(Some(&legacy_path)).unwrap();
        assert_eq!(legacy_cfg.asr.backend, AsrBackendKind::Auto);
        assert_eq!(legacy_cfg.asr.superwhisper_bin, "/opt/sw");
        assert_eq!(legacy_cfg.asr.timeout_secs, 22);
        assert_eq!(legacy_cfg.asr.idle_unload_secs, 300);
        assert_eq!(legacy_cfg.asr.intra_threads, 4);
        assert!(legacy_cfg
            .asr
            .models_dir
            .ends_with(Path::new("orca").join("models").join("asr")));
        assert!(!legacy_cfg
            .asr
            .models_dir
            .to_string_lossy()
            .starts_with("~/"));
        assert!(legacy_cfg.asr.ort_dylib_path.as_os_str().is_empty());

        // 3. Explicit new `[asr]` keys parse, expand `~/`, clamp bounds, and emit 0 unknown keys.
        let custom_raw = r#"
[asr]
backend = "onnx"
models_dir = "~/custom-asr-models"
ort_dylib_path = "~/custom-ort/libonnxruntime.so"
idle_unload_secs = 10
intra_threads = 64
superwhisper_bin = "superwhisper"
timeout_secs = 12
"#;
        assert!(find_unknown_config_keys(custom_raw).is_empty());
        let custom_path = dir.join("custom.toml");
        std::fs::write(&custom_path, custom_raw).unwrap();
        let custom_cfg = load_config_read_only(Some(&custom_path)).unwrap();
        assert_eq!(custom_cfg.asr.backend, AsrBackendKind::Onnx);
        assert!(custom_cfg.asr.models_dir.ends_with("custom-asr-models"));
        assert!(!custom_cfg
            .asr
            .models_dir
            .to_string_lossy()
            .starts_with("~/"));
        assert!(custom_cfg
            .asr
            .ort_dylib_path
            .ends_with(Path::new("custom-ort").join("libonnxruntime.so")));
        assert!(!custom_cfg
            .asr
            .ort_dylib_path
            .to_string_lossy()
            .starts_with("~/"));
        assert_eq!(custom_cfg.asr.idle_unload_secs, 30); // clamped up from 10
        assert_eq!(custom_cfg.asr.intra_threads, 16); // clamped down from 64

        // 4. `idle_unload_secs = 0` stays `0` (never unload); upper bound clamps to `3600`; threads min `1`.
        let bounds_path = dir.join("bounds.toml");
        std::fs::write(
            &bounds_path,
            "[asr]\nbackend = \"superwhisper\"\nidle_unload_secs = 0\nintra_threads = 0\n",
        )
        .unwrap();
        let zero_cfg = load_config_read_only(Some(&bounds_path)).unwrap();
        assert_eq!(zero_cfg.asr.backend, AsrBackendKind::Superwhisper);
        assert_eq!(zero_cfg.asr.idle_unload_secs, 0);
        assert_eq!(zero_cfg.asr.intra_threads, 1);

        let high_path = dir.join("high.toml");
        std::fs::write(&high_path, "[asr]\nidle_unload_secs = 99999\n").unwrap();
        let high_cfg = load_config_read_only(Some(&high_path)).unwrap();
        assert_eq!(high_cfg.asr.idle_unload_secs, 3600);

        // 5. Env overrides (`ORCA_MODELS_DIR` and `ORT_DYLIB_PATH`) propagate to `[asr]`.
        let mut env_cfg = Config::default();
        let env = HashMap::from([
            ("ORCA_MODELS_DIR", "~/env-root-models".to_string()),
            ("ORT_DYLIB_PATH", "~/env-ort/libonnxruntime.so".to_string()),
        ]);
        apply_env_overrides(&mut env_cfg, |k| env.get(k).cloned());
        assert_eq!(
            env_cfg.asr.models_dir,
            PathBuf::from("~/env-root-models").join("asr")
        );
        assert_eq!(
            env_cfg.asr.ort_dylib_path,
            PathBuf::from("~/env-ort/libonnxruntime.so")
        );
        expand_config_paths(&mut env_cfg);
        assert!(env_cfg
            .asr
            .models_dir
            .ends_with(Path::new("env-root-models").join("asr")));
        assert!(!env_cfg.asr.models_dir.to_string_lossy().starts_with("~/"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
