use std::path::{Path, PathBuf};

use thiserror::Error;

use crate::types::{
    default_config_path, default_ptt_wav_path, default_shell_plugin_manifest_path,
    normalize_brain_effort, validate_anthropic_effort_for_model, BrainProviderKind, Config,
};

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
        "gemini",
        &[
            "api_key",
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
    ("asr", &["superwhisper_bin", "timeout_secs"]),
    (
        "wake",
        &[
            "enabled",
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
    ("ledger", &["db_path", "privacy_mode", "retention_days"]),
    (
        "notifications",
        &["enabled", "replace_id", "suppress_toasts_when_plugin_present"],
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
            "approval_threshold",
            "injection_threshold",
            "screenshot_on_high_risk",
        ],
    ),
    (
        "duplex",
        &[
            "auto_followup_on_question",
            "conversation_mode_default",
            "followup_listen_timeout_ms",
            "speech_end_silence_ms",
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

    apply_env_overrides(&mut cfg, |k| std::env::var(k).ok());
    expand_config_paths(&mut cfg);
    normalize_config_values(&mut cfg);
    validate_brain_config(&mut cfg).map_err(|reason| ConfigError::Validation {
        path: config_path.clone(),
        reason,
    })?;
    Ok(cfg)
}

fn normalize_config_values(cfg: &mut Config) {
    cfg.audio.chime_volume = cfg.audio.effective_chime_volume();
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

/// Pure helper used by `load_config` and unit tests so env overrides can be tested
/// without mutating global process environment state.
pub fn apply_env_overrides<F>(cfg: &mut Config, get_env: F)
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(key) = get_env("GEMINI_API_KEY").filter(|v| !v.trim().is_empty()) {
        cfg.gemini.api_key = Some(key.trim().to_string());
    }
    if let Some(raw_brain_key) = cfg.brain.api_key.take() {
        let trimmed = raw_brain_key.trim();
        if !trimmed.is_empty() {
            cfg.brain.api_key = Some(trimmed.to_string());
        }
    }
    if cfg.brain.api_key.is_none() {
        let explicit_env = cfg.brain.validated_api_key_env();
        let allow_default_env = cfg.effective_brain_provider()
            != crate::types::BrainProviderKind::OpenaiCompatible
            || explicit_env.is_some()
            || cfg.brain_base_url_allows_default_openai_key();
        if allow_default_env {
            if let Some(env_name) = cfg.effective_brain_api_key_env() {
                if let Some(key) = get_env(&env_name).filter(|v| !v.trim().is_empty()) {
                    cfg.brain.api_key = Some(key.trim().to_string());
                }
            }
        }
    }
    if let Some(raw_ws) = cfg.brain.anthropic_workspace_id.take() {
        let trimmed = raw_ws.trim();
        if !trimmed.is_empty() {
            cfg.brain.anthropic_workspace_id = Some(trimmed.to_string());
        }
    }
    if cfg.brain.anthropic_workspace_id.is_none() {
        if let Some(ws) = get_env("ANTHROPIC_WORKSPACE_ID").filter(|v| !v.trim().is_empty()) {
            cfg.brain.anthropic_workspace_id = Some(ws.trim().to_string());
        }
    }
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
        cfg.wake.models_dir = p.clone();
        cfg.tts.models_dir = p.clone();
        cfg.embeddings.models_dir = p;
    }
    if let Some(ort) = get_env("ORT_DYLIB_PATH").filter(|v| !v.trim().is_empty()) {
        let p = PathBuf::from(ort.trim());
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
pub fn should_send_desktop_toast(cfg: &crate::types::NotificationsConfig, plugin_present: bool) -> bool {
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
            cfg.browser.socket_path = Some(expand_tilde(Path::new(trimmed)).to_string_lossy().into_owned());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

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
        assert!(cfg.gemini.send_open_apps);
        assert!(cfg.gemini.allowed_url_hosts.is_empty());
        assert!(cfg.decisions.enabled);
        assert_eq!(cfg.decisions.model, "gemini-decision-1");
        assert_eq!(cfg.decisions.timeout_ms, 1200);
        assert!((cfg.decisions.reflex_noul_threshold - 0.70).abs() < 1e-6);
        assert!((cfg.decisions.reflex_choice_confidence - 0.78).abs() < 1e-6);
        assert!((cfg.decisions.discourse_confidence - 0.80).abs() < 1e-6);
        assert!((cfg.decisions.edit_veto_threshold - 0.20).abs() < 1e-6);
        assert!(!cfg.wake.enabled);
        assert_eq!(cfg.wake.wake_model, "hey_orca.onnx");
        assert_eq!(cfg.wake.fallback_wake_model, None);
        assert_eq!(cfg.tts.engine, "piper");
        assert_eq!(cfg.tts.kokoro_model, "kokoro-v1.0.onnx");
        assert_eq!(cfg.tts.intra_threads, 8);
        assert!(!cfg.tts.models_dir.to_string_lossy().starts_with("~/"));
        assert_eq!(cfg.ledger.retention_days, 30);
        assert!(cfg.browser.enabled);
        assert_eq!(cfg.browser.socket_path, None);
        assert_eq!(cfg.browser.rpc_timeout_ms, 10_000);
        assert_eq!(cfg.browser.max_steps, 12);
        assert!((cfg.browser.approval_threshold - 0.50).abs() < 1e-6);
        assert!((cfg.browser.injection_threshold - 0.60).abs() < 1e-6);
        assert!(cfg.browser.screenshot_on_high_risk);
        assert!(cfg.duplex.auto_followup_on_question);
        assert!(!cfg.duplex.conversation_mode_default);
        assert_eq!(cfg.duplex.followup_listen_timeout_ms, 8_000);
        assert_eq!(cfg.duplex.speech_end_silence_ms, 750);
        assert_eq!(cfg.duplex.post_tts_decay_ms, 350);
        assert!(cfg.duplex.barge_in_enabled);
        assert!(cfg.duplex.barge_in_require_aec);
        assert!(cfg.duplex.barge_in_headset_only);
        assert_eq!(cfg.duplex.barge_in_min_speech_ms, 380);
        assert_eq!(cfg.duplex.barge_in_pre_roll_ms, 500);
        assert!((cfg.duplex.barge_in_vad_threshold - 0.85).abs() < 1e-6);
        assert!((cfg.duplex.effective_barge_in_vad_threshold() - 0.85).abs() < 1e-6);
        assert!((cfg.duplex.barge_in_min_rms - 0.045).abs() < 1e-6);
        assert!((cfg.duplex.effective_barge_in_min_rms() - 0.045).abs() < 1e-6);
        assert_eq!(cfg.duplex.barge_in_aec_warmup_ms, 650);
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
        assert!(!cfg.embeddings.models_dir.to_string_lossy().starts_with("~/"));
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
        assert!(cfg.gemini.send_open_apps);
        assert!(cfg.gemini.allowed_url_hosts.is_empty());
        assert!(cfg.decisions.enabled);
        assert_eq!(cfg.decisions.model, "gemini-decision-1");
        assert_eq!(cfg.decisions.timeout_ms, 1200);
        assert!((cfg.decisions.reflex_noul_threshold - 0.70).abs() < 1e-6);
        assert!((cfg.decisions.reflex_choice_confidence - 0.78).abs() < 1e-6);
        assert!((cfg.decisions.discourse_confidence - 0.80).abs() < 1e-6);
        assert!((cfg.decisions.edit_veto_threshold - 0.20).abs() < 1e-6);
        assert!(!cfg.wake.enabled);
        assert_eq!(cfg.wake.wake_model, "hey_orca.onnx");
        assert_eq!(cfg.wake.fallback_wake_model, None);
        assert!(cfg.wake.ort_dylib_path.as_os_str().is_empty());
        assert!(cfg.tts.ort_dylib_path.as_os_str().is_empty());
        assert_eq!(cfg.tts.kokoro_model, "kokoro-v1.0.onnx");
        assert_eq!(cfg.tts.intra_threads, 8);
        assert_eq!(cfg.ledger.retention_days, 30);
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
            crate::harness::WorkerSandboxMode::Auto
        );
        assert!(!cfg.jobs.agy_pass_gemini_api_key);
        assert_eq!(cfg.jobs.agy_gemini_api_key_env, None);
        assert!(!cfg.jobs.claude_pass_anthropic_api_key);
        assert!(!cfg.jobs.codex_pass_openai_api_key);
        assert!(cfg.jobs.isolate_worker_loopback);
        assert!(cfg.events.crash_triage_enabled);
        assert_eq!(cfg.events.crash_cooldown_secs, 300);
        assert!(cfg.browser.enabled);
        assert_eq!(cfg.browser.socket_path, None);
        assert_eq!(cfg.browser.rpc_timeout_ms, 10_000);
        assert_eq!(cfg.browser.max_steps, 12);
        assert!((cfg.browser.approval_threshold - 0.50).abs() < 1e-6);
        assert!((cfg.browser.injection_threshold - 0.60).abs() < 1e-6);
        assert!(cfg.browser.screenshot_on_high_risk);
        assert!(cfg.duplex.auto_followup_on_question);
        assert!(!cfg.duplex.conversation_mode_default);
        assert_eq!(cfg.duplex.followup_listen_timeout_ms, 8_000);
        assert_eq!(cfg.duplex.speech_end_silence_ms, 750);
        assert_eq!(cfg.duplex.post_tts_decay_ms, 350);
        assert!(cfg.duplex.barge_in_enabled);
        assert!(cfg.duplex.barge_in_require_aec);
        assert!(cfg.duplex.barge_in_headset_only);
        assert_eq!(cfg.duplex.barge_in_min_speech_ms, 380);
        assert_eq!(cfg.duplex.barge_in_pre_roll_ms, 500);
        assert!((cfg.duplex.barge_in_vad_threshold - 0.85).abs() < 1e-6);
        assert!((cfg.duplex.effective_barge_in_vad_threshold() - 0.85).abs() < 1e-6);
        assert!((cfg.duplex.barge_in_min_rms - 0.045).abs() < 1e-6);
        assert!((cfg.duplex.effective_barge_in_min_rms() - 0.045).abs() < 1e-6);
        assert_eq!(cfg.duplex.barge_in_aec_warmup_ms, 650);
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
        assert!(!cfg.embeddings.models_dir.to_string_lossy().starts_with("~/"));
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

        // 1. Omitted `[jobs]` / `worker_sandbox` -> backward-compatible default `Auto`.
        let p_default = dir.join("default.toml");
        std::fs::write(&p_default, "[jobs]\nmax_concurrent = 2\n").unwrap();
        let cfg_default = load_config_read_only(Some(&p_default)).unwrap();
        assert_eq!(cfg_default.jobs.worker_sandbox, WorkerSandboxMode::Auto);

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
            std::fs::write(&p_bad, format!("[jobs]\nagy_gemini_api_key_env = \"{bad}\"\n"))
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

        // Backward-compatible partial `[duplex]` omits new anti-echo fields -> defaults apply.
        let p_partial = dir.join("partial.toml");
        std::fs::write(&p_partial, "[duplex]\nbarge_in_enabled = true\n").unwrap();
        let cfg_partial = load_config_read_only(Some(&p_partial)).unwrap();
        assert_eq!(cfg_partial.duplex.post_tts_decay_ms, 350);
        assert!(cfg_partial.duplex.barge_in_headset_only);
        assert_eq!(cfg_partial.duplex.barge_in_min_speech_ms, 380);
        assert!((cfg_partial.duplex.effective_barge_in_vad_threshold() - 0.85).abs() < 1e-6);
        assert!((cfg_partial.duplex.effective_barge_in_min_rms() - 0.045).abs() < 1e-6);
        assert_eq!(cfg_partial.duplex.barge_in_aec_warmup_ms, 650);

        // Explicit `barge_in_headset_only = false` & `post_tts_decay_ms` override cleanly.
        let p_override = dir.join("override.toml");
        std::fs::write(
            &p_override,
            "[duplex]\nbarge_in_headset_only = false\npost_tts_decay_ms = 400\n",
        )
        .unwrap();
        let cfg_override = load_config_read_only(Some(&p_override)).unwrap();
        assert!(!cfg_override.duplex.barge_in_headset_only);
        assert_eq!(cfg_override.duplex.post_tts_decay_ms, 400);

        // Verify truth table for `DuplexConfig::should_arm_barge_in` and
        // `is_barge_in_paused_for_builtin_speaker` (Finding #16: gated on vad_loaded + AEC).
        assert!(!cfg_partial.duplex.should_arm_barge_in(true, true, true));
        assert!(cfg_partial.duplex.should_arm_barge_in(true, true, false));
        assert!(cfg_partial
            .duplex
            .is_barge_in_paused_for_builtin_speaker(true, true, true));
        assert!(!cfg_partial
            .duplex
            .is_barge_in_paused_for_builtin_speaker(true, true, false));
        assert!(!cfg_partial
            .duplex
            .is_barge_in_paused_for_builtin_speaker(false, true, true));
        assert!(!cfg_partial
            .duplex
            .is_barge_in_paused_for_builtin_speaker(true, false, true));
        assert!(cfg_override.duplex.should_arm_barge_in(true, true, true));
        assert!(!cfg_override
            .duplex
            .is_barge_in_paused_for_builtin_speaker(true, true, true));
        assert!(!cfg_override.duplex.should_arm_barge_in(false, true, false));
        assert!(!cfg_override.duplex.should_arm_barge_in(true, false, false));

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
        assert!(!cfg_default.files.db_path.to_string_lossy().starts_with("~/"));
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
        std::fs::write(&p_low, "[audio]\nchime_volume = -0.4\n[ui]\nglow_mode = \"edge\"\n")
            .unwrap();
        let cfg_low = load_config_read_only(Some(&p_low)).unwrap();
        assert!((cfg_low.audio.chime_volume - 0.0).abs() < 1e-6);
        assert_eq!(cfg_low.ui.glow_mode, GlowMode::Edge);

        let p_high = dir.join("high.toml");
        std::fs::write(&p_high, "[audio]\nchime_volume = 1.9\n[ui]\nglow_mode = \"off\"\n")
            .unwrap();
        let cfg_high = load_config_read_only(Some(&p_high)).unwrap();
        assert!((cfg_high.audio.chime_volume - 1.0).abs() < 1e-6);
        assert_eq!(cfg_high.ui.glow_mode, GlowMode::Off);

        let p_mid = dir.join("mid.toml");
        std::fs::write(&p_mid, "[audio]\nchime_volume = 0.35\n[ui]\nglow_mode = \"pill\"\n")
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
        assert_eq!(cfg_legacy.effective_brain_provider(), BrainProviderKind::Gemini);
        assert_eq!(cfg_legacy.effective_brain_model(), "gemini-3.8-flash");
        assert_eq!(cfg_legacy.effective_brain_thinking_level(), Some("BUDGET_0"));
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
        assert_eq!(cfg_ant.effective_brain_provider(), BrainProviderKind::Anthropic);
        assert_eq!(cfg_ant.effective_brain_model(), "claude-sonnet-5-5");
        assert_eq!(cfg_ant.brain.api_key.as_deref(), Some("ant-secret-for-brain"));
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
        let env = HashMap::from([("ANTHROPIC_WORKSPACE_ID", "  wrkspc_env_default  ".to_string())]);

        // 1. Omitted in TOML -> read from ANTHROPIC_WORKSPACE_ID env var.
        let mut cfg_omitted: Config = toml::from_str("[brain]\nprovider = \"anthropic\"\n").unwrap();
        apply_env_overrides(&mut cfg_omitted, |k| env.get(k).cloned());
        assert_eq!(
            cfg_omitted.brain.anthropic_workspace_id.as_deref(),
            Some("wrkspc_env_default")
        );

        // 2. Whitespace-only in TOML -> falls through to ANTHROPIC_WORKSPACE_ID env var.
        let mut cfg_blank: Config = toml::from_str(
            "[brain]\nprovider = \"anthropic\"\nanthropic_workspace_id = \"   \"\n",
        )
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
            assert!(msg.contains("disabled") && msg.contains("claude-opus-5-5"), "got: {msg}");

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
}
