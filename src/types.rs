use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub(crate) fn strip_provider_prefix(model_lower: &str) -> &str {
    model_lower
        .strip_prefix("anthropic/")
        .or_else(|| model_lower.strip_prefix("openai/"))
        .or_else(|| model_lower.strip_prefix("google/"))
        .or_else(|| model_lower.strip_prefix("models/"))
        .unwrap_or(model_lower)
}

/// https://aistudio.google.com/docs/pricing#gemini-3.8-flash
/// Match the date of the recorded request in UTC. Reports may span both rates.
pub(crate) fn discounted_flash_rate(model: &str, ts: &str) -> bool {
    use chrono::{DateTime, Datelike, Utc};
    strip_provider_prefix(&model.trim().to_ascii_lowercase()) == "gemini-3.8-flash"
        && DateTime::parse_from_rfc3339(ts).is_ok_and(|date| date.with_timezone(&Utc).year() < 2027)
}

/// Per-model USD pricing rates (per 1,000,000 tokens and per native web search call).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelPricing {
    /// USD per 1,000,000 uncached input/prompt tokens.
    pub input_per_1m: f64,
    /// USD per 1,000,000 output/completion tokens.
    pub output_per_1m: f64,
    /// USD per 1,000,000 prompt cache read tokens.
    pub cache_read_per_1m: f64,
    /// USD per 1,000,000 prompt cache creation/write tokens.
    pub cache_write_per_1m: f64,
    /// USD surcharge per native web search request billed by this model.
    pub web_search_per_call_usd: f64,
    /// When `true` (Anthropic), `prompt_tokens` is strictly uncached input tokens.
    /// When `false` (Gemini & OpenAI), `prompt_tokens` includes cached tokens so uncached input
    /// is computed as `(prompt_tokens - cache_read_tokens - cache_creation_tokens).max(0)`.
    pub input_excludes_cache: bool,
}

/// Configurable USD pricing model for Orca's cloud and local API usage estimation.
///
/// Rates are deterministic, pure, and default to sensible Gemini, Anthropic Claude 5.5, OpenAI
/// GPT-6, local model ($0), Search Grounding, and multimodal vision estimates, with per-model
/// `[usage.pricing_overrides]` support.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UsagePricing {
    /// USD per 1,000,000 prompt tokens for Gemini 3.5 Flash-Lite.
    #[serde(alias = "flash_lite_prompt_per_1m")]
    pub gemini_flash_lite_prompt_per_1m: f64,
    /// USD per 1,000,000 completion tokens for Gemini 3.5 Flash-Lite.
    #[serde(alias = "flash_lite_completion_per_1m")]
    pub gemini_flash_lite_completion_per_1m: f64,
    /// USD per 1,000,000 prompt tokens for Gemini 3.8 Flash at the standard rate.
    #[serde(alias = "flash_prompt_per_1m")]
    pub gemini_flash_prompt_per_1m: f64,
    /// USD per 1,000,000 completion tokens for Gemini 3.8 Flash at the standard rate.
    #[serde(alias = "flash_completion_per_1m")]
    pub gemini_flash_completion_per_1m: f64,
    /// USD per 1,000,000 prompt tokens for Gemini Decisions models.
    pub decision_prompt_per_1m: f64,
    /// USD per 1,000,000 completion tokens for Gemini Decisions models.
    pub decision_completion_per_1m: f64,
    /// Fallback per-call USD estimate for Decisions API calls when token counts are absent.
    pub decision_per_call_fallback_usd: f64,
    /// Estimated USD surcharge per `web_search` call (Search Grounding).
    pub web_search_per_call_usd: f64,
    /// Estimated USD per-call cost for `screen_inspect` vision calls when tokens are absent.
    pub screen_inspect_per_call_usd: f64,
    /// Optional per-model pricing overrides keyed by exact model ID (matched case-insensitively).
    #[serde(default)]
    pub pricing_overrides: BTreeMap<String, ModelPricing>,
}

impl Default for UsagePricing {
    fn default() -> Self {
        Self {
            // Standard Gemini 3.5 Flash-Lite token rates, 24 Dec 2026.
            // https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite
            gemini_flash_lite_prompt_per_1m: 0.30,
            gemini_flash_lite_completion_per_1m: 2.50,
            // 3.8 Flash has a temporary half-price rate. The ledger uses the
            // request timestamp to preserve past estimates across Jan 1, 2027.
            gemini_flash_prompt_per_1m: 1.50,
            gemini_flash_completion_per_1m: 7.50,
            decision_prompt_per_1m: 0.10,
            decision_completion_per_1m: 0.0,
            decision_per_call_fallback_usd: 0.00005,
            // Per Google Search request beyond the shared free allowance.
            web_search_per_call_usd: 0.014,
            screen_inspect_per_call_usd: 0.0004,
            pricing_overrides: BTreeMap::new(),
        }
    }
}

/// Kernel-enforced worker sandbox mode for delegated harness subprocesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerSandboxMode {
    /// Auto-probe `bwrap` once; use `bwrap` when available. When unavailable, `JobMode::Execute`
    /// fails closed with `HarnessError::SandboxUnavailable`, while read-only `JobMode::Plan`
    /// logs a warning and falls back to direct execution with full env scrubbing.
    Auto,
    /// Require unprivileged `bwrap` sandboxing; fail closed if `bwrap` is unavailable.
    #[default]
    Bwrap,
    /// Disable `bwrap` wrapper (mandatory environment scrubbing still applies!).
    Off,
}

impl WorkerSandboxMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bwrap => "bwrap",
            Self::Off => "off",
        }
    }

    pub(crate) fn to_u8(self) -> u8 {
        match self {
            Self::Auto => 0,
            Self::Bwrap => 1,
            Self::Off => 2,
        }
    }

    pub(crate) fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Bwrap,
            2 => Self::Off,
            _ => Self::Auto,
        }
    }
}

impl fmt::Display for WorkerSandboxMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for WorkerSandboxMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "bwrap" => Ok(Self::Bwrap),
            "off" | "none" | "disabled" => Ok(Self::Off),
            other => Err(format!(
                "invalid worker_sandbox mode '{other}' (expected 'auto', 'bwrap', or 'off')"
            )),
        }
    }
}

/// Default Hyprland submap name activated while Orca is listening or speaking.
pub const DEFAULT_HYPRLAND_ESCAPE_SUBMAP: &str = "orca_active";

/// Top-level configuration for `orcad` and `orca-ctl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Dynamic Hyprland submap activated only while Orca is listening or speaking so `Escape`
    /// cancels Orca without interfering with apps when idle. Set to `None` or `""` to disable.
    pub hyprland_escape_submap: Option<String>,
    #[serde(default)]
    pub brain: BrainConfig,
    #[serde(default)]
    pub runtime: RuntimeConfig,
    pub gemini: GeminiConfig,
    #[serde(default)]
    pub decisions: DecisionsConfig,
    pub audio: AudioConfig,
    pub asr: AsrConfig,
    pub wake: WakeConfig,
    pub tts: TtsConfig,
    pub ipc: IpcConfig,
    pub ledger: LedgerConfig,
    pub notifications: NotificationsConfig,
    pub jobs: JobsConfig,
    pub events: EventsConfig,
    #[serde(default)]
    pub browser: BrowserConfig,
    #[serde(default)]
    pub duplex: DuplexConfig,
    #[serde(default)]
    pub files: FilesConfig,
    #[serde(default)]
    pub embeddings: EmbeddingsConfig,
    #[serde(default)]
    pub ui: UiConfig,
    #[serde(default)]
    pub usage: UsagePricing,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            hyprland_escape_submap: Some(DEFAULT_HYPRLAND_ESCAPE_SUBMAP.to_string()),
            brain: BrainConfig::default(),
            runtime: RuntimeConfig::default(),
            gemini: GeminiConfig::default(),
            decisions: DecisionsConfig::default(),
            audio: AudioConfig::default(),
            asr: AsrConfig::default(),
            wake: WakeConfig::default(),
            tts: TtsConfig::default(),
            ipc: IpcConfig::default(),
            ledger: LedgerConfig::default(),
            notifications: NotificationsConfig::default(),
            jobs: JobsConfig::default(),
            events: EventsConfig::default(),
            browser: BrowserConfig::default(),
            duplex: DuplexConfig::default(),
            files: FilesConfig::default(),
            embeddings: EmbeddingsConfig::default(),
            ui: UiConfig::default(),
            usage: UsagePricing::default(),
        }
    }
}

impl Config {
    /// Returns the trimmed Hyprland submap name if enabled (non-empty), or `None` when disabled.
    pub fn effective_hyprland_escape_submap(&self) -> Option<&str> {
        self.hyprland_escape_submap
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }

    /// Returns the effective brain provider kind, defaulting to [`BrainProviderKind::Gemini`]
    /// for 100% seamless `[gemini]` backward compatibility when `[brain].provider` is omitted.
    pub fn effective_brain_provider(&self) -> BrainProviderKind {
        self.brain.provider.unwrap_or_default()
    }

    fn selected_base_url(&self) -> Option<&str> {
        self.brain
            .base_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }

    /// Only provider-owned HTTPS origins may implicitly inherit a login key.
    /// A custom gateway can explicitly opt into its own `brain.api_key_env`.
    pub fn brain_base_url_allows_default_key(&self) -> bool {
        match self.effective_brain_provider() {
            BrainProviderKind::Gemini => self.selected_base_url().map_or_else(
                || self.gemini.targets_google(),
                |url| official_api(url, GOOGLE_API_HOST),
            ),
            BrainProviderKind::Anthropic => self
                .selected_base_url()
                .is_none_or(|url| official_api(url, "api.anthropic.com")),
            BrainProviderKind::Openai | BrainProviderKind::OpenaiCompatible => {
                self.brain_base_url_allows_default_openai_key()
            }
        }
    }

    pub fn brain_base_url_allows_default_openai_key(&self) -> bool {
        self.selected_base_url()
            .is_none_or(|url| official_api(url, "api.openai.com"))
    }

    /// An explicitly selected variable wins. Default environment variables
    /// are reserved for the corresponding provider's own HTTPS origin.
    pub fn effective_brain_api_key_env(&self) -> Option<String> {
        if let Some(raw) = self.brain.api_key_env.as_deref() {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return is_valid_env_var_name(trimmed).then(|| trimmed.to_string());
            }
        }
        let provider = self.effective_brain_provider();
        if !self.brain_base_url_allows_default_key() {
            return None;
        }
        Some(provider.default_api_key_env().to_string())
    }

    /// Returns the effective brain model identifier, seamlessly falling back to `[gemini].model`
    /// when using Gemini without an explicit `[brain].model`, or the provider's default model.
    pub fn effective_brain_model(&self) -> String {
        if let Some(model) = self
            .brain
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return model.to_string();
        }
        let provider = self.effective_brain_provider();
        if provider == BrainProviderKind::Gemini {
            self.gemini.model.clone()
        } else {
            provider.default_model().to_string()
        }
    }

    /// Returns the effective brain API key, falling back to `[gemini].api_key` when the active
    /// provider is Gemini and `[brain].api_key` is unset/empty.
    pub fn effective_brain_api_key(&self) -> Option<String> {
        if let Some(key) = self
            .brain
            .api_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(key.to_string());
        }
        // Do not send a legacy key (including a resolved key file) to a
        // new gateway, or silently bill another account if a named key is absent.
        let same_gemini_endpoint = self.selected_base_url().is_none_or(|url| {
            url.trim_end_matches('/') == self.gemini.api_base_url.trim().trim_end_matches('/')
                || (self.gemini.targets_google() && official_api(url, GOOGLE_API_HOST))
        });
        if self.effective_brain_provider() == BrainProviderKind::Gemini
            && self
                .brain
                .api_key_env
                .as_deref()
                .is_none_or(|name| name.trim().is_empty())
            && same_gemini_endpoint
        {
            return self
                .gemini
                .api_key
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
        }
        None
    }

    /// Returns the effective thinking level string (`[brain].thinking_level`, falling back to
    /// `[gemini].thinking_level` when using Gemini).
    pub fn effective_brain_thinking_level(&self) -> Option<&str> {
        self.brain
            .thinking_level
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                (self.effective_brain_provider() == BrainProviderKind::Gemini)
                    .then_some(self.gemini.thinking_level.as_str())
            })
    }

    /// Returns the effective per-request timeout in seconds (`[brain]` -> `[gemini]` fallback).
    pub fn effective_brain_timeout_secs(&self) -> u64 {
        self.brain.timeout_secs.unwrap_or(self.gemini.timeout_secs)
    }

    /// Returns the effective sliding history turn window (`[brain]` -> `[gemini]` fallback).
    pub fn effective_brain_max_history_turns(&self) -> usize {
        self.brain
            .max_history_turns
            .unwrap_or(self.gemini.max_history_turns)
    }

    /// Returns the effective idle history reset window in seconds (`[brain]` -> `[gemini]` fallback).
    pub fn effective_brain_history_idle_reset_secs(&self) -> u64 {
        self.brain
            .history_idle_reset_secs
            .unwrap_or(self.gemini.history_idle_reset_secs)
    }

    /// Returns the effective optional system prompt override (`[brain]` -> `[gemini]` fallback).
    pub fn effective_brain_system_prompt(&self) -> Option<&str> {
        self.brain
            .system_prompt
            .as_deref()
            .or(self.gemini.system_prompt.as_deref())
    }

    /// Returns whether the active window title is included in brain prompts (`[brain]` -> `[gemini]` fallback).
    pub fn effective_brain_send_window_title(&self) -> bool {
        self.brain
            .send_window_title
            .unwrap_or(self.gemini.send_window_title)
    }
}

/// Cloud or local LLM backend provider selected under `[brain]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrainProviderKind {
    #[default]
    Gemini,
    Anthropic,
    Openai,
    OpenaiCompatible,
}

impl BrainProviderKind {
    /// Canonical lowercase `snake_case` provider name used in config and telemetry.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Gemini => "gemini",
            Self::Anthropic => "anthropic",
            Self::Openai => "openai",
            Self::OpenaiCompatible => "openai_compatible",
        }
    }

    /// Default fast voice-assistant model for each brain provider.
    pub fn default_model(&self) -> &'static str {
        match self {
            Self::Gemini => "gemini-3.5-flash-lite",
            Self::Anthropic => "claude-haiku-5-5",
            Self::Openai => "gpt-6-luna",
            Self::OpenaiCompatible => "gpt-6-luna",
        }
    }

    /// Default environment variable name supplying the API key for each brain provider.
    pub fn default_api_key_env(&self) -> &'static str {
        match self {
            Self::Gemini => "GEMINI_API_KEY",
            Self::Anthropic => "ANTHROPIC_API_KEY",
            Self::Openai => "OPENAI_API_KEY",
            Self::OpenaiCompatible => "OPENAI_API_KEY",
        }
    }
}

impl fmt::Display for BrainProviderKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for BrainProviderKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gemini" => Ok(Self::Gemini),
            "anthropic" => Ok(Self::Anthropic),
            "openai" => Ok(Self::Openai),
            "openai_compatible" => Ok(Self::OpenaiCompatible),
            other => Err(format!(
                "invalid brain provider '{other}' (expected 'gemini', 'anthropic', 'openai', or 'openai_compatible')"
            )),
        }
    }
}

/// Allowed canonical `[brain].effort` reasoning effort values (case-insensitive, normalized to lowercase).
pub const ALLOWED_BRAIN_EFFORTS: &[&str] = &["low", "medium", "high", "xhigh", "max"];

/// Validates and normalizes an optional `[brain].effort` string.
///
/// Empty/whitespace strings normalize to `Ok(None)`. Non-empty values are matched
/// case-insensitively against `low`, `medium`, `high`, `xhigh`, and `max` and returned
/// normalized to lowercase.
pub fn normalize_brain_effort(raw: Option<&str>) -> Result<Option<String>, String> {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let lower = trimmed.to_ascii_lowercase();
    if ALLOWED_BRAIN_EFFORTS.contains(&lower.as_str()) {
        Ok(Some(lower))
    } else {
        Err(format!(
            "invalid brain.effort '{trimmed}' (expected one of: low, medium, high, xhigh, max)"
        ))
    }
}

/// Validates `[brain].effort` against both the allowed effort set and Anthropic Claude thinking modes.
///
/// - Rejects any unrecognized non-empty effort value (allowed: `low, medium, high, xhigh, max`).
/// - Rejects `"xhigh"` and `"max"` fail-closed for `claude-haiku-*` (thinking `disabled`) and
///   `claude-sonnet-*` (thinking `between_tools`), which only support `low`, `medium`, or `high`.
/// - Allows all 5 values (`low`, `medium`, `high`, `xhigh`, `max`) for `claude-opus-*` (`adaptive`).
pub fn validate_anthropic_effort_for_model(
    model_id: &str,
    raw_effort: Option<&str>,
) -> Result<Option<String>, String> {
    let Some(effort) = normalize_brain_effort(raw_effort)? else {
        return Ok(None);
    };
    let lower_model = model_id.trim().to_ascii_lowercase();
    if matches!(effort.as_str(), "xhigh" | "max") {
        if lower_model.starts_with("claude-haiku-") {
            return Err(format!(
                "invalid brain.effort '{effort}' for model '{model_id}': Claude Haiku uses thinking mode 'disabled' and supports effort 'low', 'medium', or 'high' ('xhigh'/'max' require adaptive thinking such as claude-opus-5-5)"
            ));
        }
        if lower_model.starts_with("claude-sonnet-") {
            return Err(format!(
                "invalid brain.effort '{effort}' for model '{model_id}': Claude Sonnet uses thinking mode 'between_tools' and supports effort 'low', 'medium', or 'high' ('xhigh'/'max' require adaptive thinking such as claude-opus-5-5)"
            ));
        }
    }
    Ok(Some(effort))
}

fn deserialize_optional_brain_api_key_env<'de, D>(
    deserializer: D,
) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = Option::<String>::deserialize(deserializer)?;
    let Some(raw) = opt else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if !is_valid_env_var_name(trimmed) {
        return Err(serde::de::Error::custom(format!(
            "invalid brain.api_key_env '{trimmed}' (expected ASCII [A-Z0-9_]+, <= 128 bytes)"
        )));
    }
    Ok(Some(trimmed.to_string()))
}

fn deserialize_optional_brain_effort<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = Option::<String>::deserialize(deserializer)?;
    normalize_brain_effort(opt.as_deref()).map_err(serde::de::Error::custom)
}

/// Provider-agnostic LLM brain configuration under `[brain]`.
///
/// When `provider` is `None` (the default), Orca selects [`BrainProviderKind::Gemini`] and
/// seamlessly falls back to `[gemini]` settings for 100% backward compatibility.
#[derive(Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct BrainConfig {
    /// Active brain provider (`"gemini"`, `"anthropic"`, `"openai"`, or `"openai_compatible"`).
    /// When `None`, defaults to `Gemini` and falls back to `[gemini]` fields seamlessly.
    pub provider: Option<BrainProviderKind>,
    /// Model identifier override (defaults to provider's default model or `[gemini].model`).
    pub model: Option<String>,
    /// Optional explicit API key (NEVER logged; when empty, resolved from `api_key_env` or the
    /// active provider's default env var).
    #[serde(skip_serializing)]
    pub api_key: Option<String>,
    /// Optional custom environment variable name (strictly ASCII `[A-Z0-9_]+`, `<= 128` bytes)
    /// from which to read the brain API key when `api_key` is empty.
    #[serde(default, deserialize_with = "deserialize_optional_brain_api_key_env")]
    pub api_key_env: Option<String>,
    /// Optional custom API base URL (e.g. `http://127.0.0.1:11434/v1` for local Ollama or a proxy).
    pub base_url: Option<String>,
    /// Optional explicit Anthropic workspace ID sent via `anthropic-workspace-id`.
    /// Strongly prefer a workspace-scoped Anthropic API key (least privilege; requires no
    /// workspace header) rather than an org-level key.
    #[serde(default)]
    pub anthropic_workspace_id: Option<String>,
    /// Optional provider thinking level override (e.g. `"MINIMAL"`, `"BUDGET_0"`, `"disabled"`).
    pub thinking_level: Option<String>,
    /// Optional reasoning effort override (`"low"`, `"medium"`, `"high"`, `"xhigh"`, `"max"`;
    /// Claude Haiku/Sonnet support `"low"`, `"medium"`, or `"high"`, while Opus supports all 5).
    #[serde(default, deserialize_with = "deserialize_optional_brain_effort")]
    pub effort: Option<String>,
    /// Optional per-request HTTP timeout override in seconds.
    pub timeout_secs: Option<u64>,
    /// Optional maximum output token cap per model round.
    pub max_output_tokens: Option<u32>,
    /// Optional sliding short-term history window override (user/assistant turn pairs).
    pub max_history_turns: Option<usize>,
    /// Optional idle timeout in seconds before short-term history resets automatically.
    pub history_idle_reset_secs: Option<u64>,
    /// Optional spoken system prompt override.
    pub system_prompt: Option<String>,
    /// Optional override for whether the active window title is included in brain prompts.
    pub send_window_title: Option<bool>,
}

impl BrainConfig {
    /// Returns the validated `api_key_env` variable name if configured and strictly matching
    /// ASCII `[A-Z0-9_]+` (`<= 128` bytes), or `None` otherwise.
    pub fn validated_api_key_env(&self) -> Option<&str> {
        self.api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|s| is_valid_env_var_name(s))
    }
}

/// Custom `Debug` ensures `api_key` can never be leaked to logs or panic output.
impl fmt::Debug for BrainConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BrainConfig")
            .field("provider", &self.provider)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("api_key_env", &self.api_key_env)
            .field("base_url", &self.base_url)
            .field("anthropic_workspace_id", &self.anthropic_workspace_id)
            .field("thinking_level", &self.thinking_level)
            .field("effort", &self.effort)
            .field("timeout_secs", &self.timeout_secs)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("max_history_turns", &self.max_history_turns)
            .field("history_idle_reset_secs", &self.history_idle_reset_secs)
            .field("system_prompt", &self.system_prompt)
            .field("send_window_title", &self.send_window_title)
            .finish()
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GeminiConfig {
    /// Gemini API key (env `GEMINI_API_KEY` overrides config file; NEVER logged).
    #[serde(skip_serializing)]
    pub api_key: Option<String>,
    /// Explicit, owner-only, single-line key file for Google's own endpoint.
    /// Read once at startup. Never exported into the process environment.
    pub api_key_file: Option<PathBuf>,
    /// Gemini model identifier (validated against `/v1beta/models` at startup).
    pub model: String,
    /// Thinking level sent in `thinkingConfig` (default: `"MINIMAL"` for `gemini-3.5-flash-lite`;
    /// mapped to `"LOW"` for `gemini-3.8-flash`). Use `"NONE"` to omit `thinkingConfig`.
    pub thinking_level: String,
    /// Sliding short-term history window (number of user/assistant turn pairs).
    pub max_history_turns: usize,
    /// Idle timeout in seconds before short-term history resets automatically (legacy fallback).
    pub history_idle_reset_secs: u64,
    /// Idle timeout in seconds before the active discourse thread expires to `NewTopic` (default: `120`).
    pub thread_idle_secs: u64,
    /// Maximum multi-turn tool call rounds per utterance.
    pub max_tool_rounds: usize,
    /// Per-request HTTP timeout in seconds.
    pub timeout_secs: u64,
    /// Gemini API base URL.
    pub api_base_url: String,
    /// Optional system prompt override.
    pub system_prompt: Option<String>,
    /// Whether to include the active window title in prompts sent to Gemini (default: `false`).
    /// When `true`, titles are wrapped in `<untrusted_window_title>...</untrusted_window_title>`.
    pub send_window_title: bool,
    /// Share workspace and active/open app classes for desktop tasks and Live setup (default: `false`).
    pub send_open_apps: bool,
    /// Optional allowlist of host/domain suffixes (e.g. `["github.com", "docs.rs"]`) that Gemini
    /// is permitted to open via `open_url` even if not explicitly spoken in the transcript.
    pub allowed_url_hosts: Vec<String>,
}

const GOOGLE_API_HOST: &str = "generativelanguage.googleapis.com";

fn official_api(raw: &str, host: &str) -> bool {
    url::Url::parse(raw.trim()).ok().is_some_and(|url| {
        url.scheme() == "https"
            && url.username().is_empty()
            && url.password().is_none()
            && url.host_str() == Some(host)
            && url.port_or_known_default() == Some(443)
            && url.query().is_none()
            && url.fragment().is_none()
    })
}

impl GeminiConfig {
    pub fn targets_google(&self) -> bool {
        official_api(&self.api_base_url, GOOGLE_API_HOST)
    }
}

impl Default for GeminiConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            api_key_file: None,
            model: "gemini-3.5-flash-lite".to_string(),
            thinking_level: "MINIMAL".to_string(),
            max_history_turns: 6,
            history_idle_reset_secs: 300,
            thread_idle_secs: 120,
            max_tool_rounds: 4,
            timeout_secs: 20,
            api_base_url: "https://generativelanguage.googleapis.com".to_string(),
            system_prompt: None,
            send_window_title: false,
            send_open_apps: false,
            allowed_url_hosts: Vec::new(),
        }
    }
}

/// Custom `Debug` ensures `api_key` can never be leaked to logs or panic output.
impl fmt::Debug for GeminiConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeminiConfig")
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("model", &self.model)
            .field("thinking_level", &self.thinking_level)
            .field("max_history_turns", &self.max_history_turns)
            .field("history_idle_reset_secs", &self.history_idle_reset_secs)
            .field("thread_idle_secs", &self.thread_idle_secs)
            .field("max_tool_rounds", &self.max_tool_rounds)
            .field("timeout_secs", &self.timeout_secs)
            .field("api_base_url", &self.api_base_url)
            .field("system_prompt", &self.system_prompt)
            .field("send_window_title", &self.send_window_title)
            .field("send_open_apps", &self.send_open_apps)
            .field("allowed_url_hosts", &self.allowed_url_hosts)
            .finish()
    }
}

/// Configuration for the Gemini Decisions API (`gemini-decision-1`) Tier-0.5 Turn Gate.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DecisionsConfig {
    /// Opt in to a separate Gemini endpoint for classification, even when
    /// another provider handles ordinary conversation. Off by default.
    pub enabled: bool,
    /// Decisions API model identifier (default: `"gemini-decision-1"`).
    pub model: String,
    /// Hard HTTP timeout in milliseconds before failing open to existing behavior (default: `1200`).
    pub timeout_ms: u64,
    /// Minimum `is_direct_os_command` noul probability required to fire a Tier-0.5 desktop reflex (default: `0.70`).
    pub reflex_noul_threshold: f64,
    /// Minimum `os_reflex_action` choice confidence required to fire a Tier-0.5 desktop reflex (default: `0.78`).
    pub reflex_choice_confidence: f64,
    /// Minimum `discourse` choice confidence required to refine `DiscourseMode` (default: `0.80`).
    pub discourse_confidence: f64,
    /// Maximum `requests_file_edits` probability below which LLM `delegate_task(mode="execute")`
    /// is deterministically downgraded to `"plan"` (default: `0.20`).
    pub edit_veto_threshold: f64,
}

impl Default for DecisionsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            model: "gemini-decision-1".to_string(),
            timeout_ms: 1200,
            reflex_noul_threshold: 0.70,
            reflex_choice_confidence: 0.78,
            discourse_confidence: 0.80,
            edit_veto_threshold: 0.20,
        }
    }
}

/// Default PipeWire ducking volume percentage (`18%`) applied to external playback streams
/// while Orca is listening or speaking.
pub const DEFAULT_DUCK_VOLUME_PCT: u32 = 18;
/// Minimum clamped PipeWire ducking volume percentage (`5%`).
pub const MIN_DUCK_VOLUME_PCT: u32 = 5;
/// Maximum clamped PipeWire ducking volume percentage (`80%`).
pub const MAX_DUCK_VOLUME_PCT: u32 = 80;

/// Default synthesized chime output volume multiplier (`0.65`, clamped `0.0..=1.0`).
pub const DEFAULT_CHIME_VOLUME: f32 = 0.65;
/// Minimum clamped chime volume (`0.0` = silent).
pub const MIN_CHIME_VOLUME: f32 = 0.0;
/// Maximum clamped chime volume (`1.0` = unit gain).
pub const MAX_CHIME_VOLUME: f32 = 1.0;

fn default_duck_volume_pct() -> u32 {
    DEFAULT_DUCK_VOLUME_PCT
}

fn default_chime_volume() -> f32 {
    DEFAULT_CHIME_VOLUME
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioConfig {
    pub sample_rate_hz: u32,
    /// Optional PipeWire target node for capture (e.g. echo-cancel source).
    pub capture_target: Option<String>,
    /// Optional PipeWire target node for playback.
    pub playback_target: Option<String>,
    /// Play subtle synthesized chimes on PTT/wake start & stop.
    pub chimes_enabled: bool,
    /// Synthesized chime volume multiplier (default `0.65`, clamped `0.0..=1.0`;
    /// values `<= 0.001` skip chime playback completely).
    #[serde(default = "default_chime_volume")]
    pub chime_volume: f32,
    /// Base path for temporary Push-to-Talk audio. Each capture adds a unique suffix.
    pub ptt_wav_path: Option<PathBuf>,
    /// Minimum Push-to-Talk capture duration (ms) before transcribing.
    /// Captures shorter than this (e.g. accidental `Super_R` taps) are silently discarded.
    pub min_ptt_duration_ms: u64,
    /// Automatically duck loud external PipeWire playback streams (e.g. Brave/YouTube/Spotify)
    /// during real voice turns (PTT, wake capture, follow-up listening, and TTS playback),
    /// restoring every stream's exact original volume on turn exit.
    #[serde(default = "default_true")]
    pub duck_on_listen: bool,
    /// Target playback volume percentage while ducked (default `18`, clamped `5..=80`).
    #[serde(default = "default_duck_volume_pct")]
    pub duck_volume_pct: u32,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 16_000,
            capture_target: None,
            playback_target: None,
            chimes_enabled: true,
            chime_volume: DEFAULT_CHIME_VOLUME,
            ptt_wav_path: None,
            min_ptt_duration_ms: 120,
            duck_on_listen: true,
            duck_volume_pct: DEFAULT_DUCK_VOLUME_PCT,
        }
    }
}

impl AudioConfig {
    /// Returns `duck_volume_pct` safely clamped to `5..=80`.
    pub fn effective_duck_volume_pct(&self) -> u32 {
        self.duck_volume_pct
            .clamp(MIN_DUCK_VOLUME_PCT, MAX_DUCK_VOLUME_PCT)
    }

    /// Returns `chime_volume` safely clamped to `0.0..=1.0` (falling back to `0.65` on NaN/inf).
    pub fn effective_chime_volume(&self) -> f32 {
        if !self.chime_volume.is_finite() {
            return DEFAULT_CHIME_VOLUME;
        }
        self.chime_volume.clamp(MIN_CHIME_VOLUME, MAX_CHIME_VOLUME)
    }
}

/// ASR transcription backend selection under `[asr]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AsrBackendKind {
    /// Prefer local resident ONNX Moonshine STT when model files are installed, falling back
    /// transparently to the `superwhisper` CLI when models are absent or ONNX runtime fails.
    #[default]
    Auto,
    /// Strictly use local resident ONNX Moonshine STT (fails cleanly with download hint if absent).
    Onnx,
    /// Strictly use the external `superwhisper` CLI (never invokes `--insert`).
    Superwhisper,
}

impl AsrBackendKind {
    /// Canonical lowercase `snake_case` wire/config name (`"auto"`, `"onnx"`, or `"superwhisper"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Onnx => "onnx",
            Self::Superwhisper => "superwhisper",
        }
    }
}

impl fmt::Display for AsrBackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AsrBackendKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "onnx" => Ok(Self::Onnx),
            "superwhisper" => Ok(Self::Superwhisper),
            other => Err(format!(
                "invalid asr backend '{other}' (expected 'auto', 'onnx', or 'superwhisper')"
            )),
        }
    }
}

/// Default idle timeout (seconds) before unloading local ONNX ASR sessions to reclaim RAM
/// (`300` = 5 minutes; `0` keeps sessions permanently loaded).
pub const DEFAULT_ASR_IDLE_UNLOAD_SECS: u64 = 300;
/// Minimum non-zero clamped idle timeout (seconds) for local ONNX ASR sessions.
pub const MIN_ASR_IDLE_UNLOAD_SECS: u64 = 30;
/// Maximum clamped idle timeout (seconds) for local ONNX ASR sessions.
pub const MAX_ASR_IDLE_UNLOAD_SECS: u64 = 3600;
/// Default ONNX Runtime intra-op CPU thread count for local ASR inference.
pub const DEFAULT_ASR_INTRA_THREADS: usize = 4;
/// Minimum clamped ONNX Runtime intra-op thread count for local ASR inference.
pub const MIN_ASR_INTRA_THREADS: usize = 1;
/// Maximum clamped ONNX Runtime intra-op thread count for local ASR inference.
pub const MAX_ASR_INTRA_THREADS: usize = 16;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AsrConfig {
    /// Transcription backend selection: `"auto"` (default), `"onnx"`, or `"superwhisper"`.
    pub backend: AsrBackendKind,
    /// Directory containing local Moonshine ONNX ASR artifacts (`encoder_model_quantized.onnx`,
    /// `decoder_model_merged_quantized.onnx`, `tokenizer.json`; defaults to `~/.local/share/orca/models/asr`).
    pub models_dir: PathBuf,
    /// Optional explicit path to `libonnxruntime.so` for `ort` dynamic loading.
    /// When empty (default), auto-discovers `ORT_DYLIB_PATH`, `/usr/lib/libonnxruntime.so`,
    /// `~/.local/share/orca/lib/libonnxruntime.so`, then `/opt/superwhisper/lib/libonnxruntime.so`.
    pub ort_dylib_path: PathBuf,
    /// Idle timeout in seconds before unloading local ONNX ASR sessions back to `0 MiB` RAM
    /// (default: `300` = 5 minutes; `0` keeps sessions resident; non-zero clamped `30..=3600`).
    pub idle_unload_secs: u64,
    /// ONNX Runtime intra-op CPU thread count for local ASR inference (default: `4`, clamped `1..=16`).
    pub intra_threads: usize,
    pub superwhisper_bin: String,
    pub timeout_secs: u64,
}

impl Default for AsrConfig {
    fn default() -> Self {
        Self {
            backend: AsrBackendKind::Auto,
            models_dir: default_asr_models_dir(),
            ort_dylib_path: default_ort_dylib_path(),
            idle_unload_secs: DEFAULT_ASR_IDLE_UNLOAD_SECS,
            intra_threads: DEFAULT_ASR_INTRA_THREADS,
            superwhisper_bin: "superwhisper".to_string(),
            timeout_secs: 15,
        }
    }
}

impl AsrConfig {
    /// Returns `idle_unload_secs` preserving `0` (never unload) and clamping non-zero values
    /// strictly to `30..=3600`.
    pub fn effective_idle_unload_secs(&self) -> u64 {
        if self.idle_unload_secs == 0 {
            0
        } else {
            self.idle_unload_secs
                .clamp(MIN_ASR_IDLE_UNLOAD_SECS, MAX_ASR_IDLE_UNLOAD_SECS)
        }
    }

    /// Returns `intra_threads` clamped strictly to `1..=16`.
    pub fn effective_intra_threads(&self) -> usize {
        self.intra_threads
            .clamp(MIN_ASR_INTRA_THREADS, MAX_ASR_INTRA_THREADS)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WakeConfig {
    /// Whether local trigger-word listening ("Hey Orca") is enabled at startup.
    /// Defaults to `false` (push-to-talk only until a custom `hey_orca.onnx` exists
    /// and PipeWire echo-cancellation is configured).
    pub enabled: bool,
    /// A voice or recording nearby can trigger the listener. Without this
    /// separate opt-in, wake turns use on-device recognition and only answer
    /// time and date questions. PTT and typing use the normal assistant.
    pub full_assistant: bool,
    /// Directory containing ONNX models (`silero_vad.onnx`, `melspectrogram.onnx`, `embedding_model.onnx`, `hey_orca.onnx`).
    pub models_dir: PathBuf,
    /// Optional explicit path to `libonnxruntime.so` for `ort` dynamic loading.
    /// When empty (default), auto-discovers `ORT_DYLIB_PATH`, `/usr/lib/libonnxruntime.so`,
    /// `~/.local/share/orca/lib/libonnxruntime.so`, then `/opt/superwhisper/lib/libonnxruntime.so`.
    pub ort_dylib_path: PathBuf,
    /// Primary wake-word ONNX filename inside `models_dir` (default: `"hey_orca.onnx"`).
    pub wake_model: String,
    /// Optional explicit fallback wake-word ONNX filename inside `models_dir` if `wake_model` is absent.
    /// Defaults to `None` (no silent fallback to another wake phrase unless explicitly configured).
    pub fallback_wake_model: Option<String>,
    /// openWakeWord trigger threshold (0.0..=1.0).
    pub threshold: f32,
    /// Silero VAD speech probability threshold (0.0..=1.0).
    pub vad_threshold: f32,
    /// Trailing silence duration (ms) to end a wake-triggered command segment.
    pub trailing_silence_ms: u64,
    /// Rolling pre-buffer duration (ms) kept so one-breath commands work seamlessly.
    pub pre_buffer_ms: u64,
    /// Maximum command recording duration (ms) after wake trigger.
    pub max_command_ms: u64,
}

impl Default for WakeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            full_assistant: false,
            models_dir: default_models_dir(),
            ort_dylib_path: PathBuf::new(),
            wake_model: "hey_orca.onnx".to_string(),
            fallback_wake_model: None,
            threshold: 0.5,
            vad_threshold: 0.5,
            trailing_silence_ms: 950,
            pre_buffer_ms: 1000,
            max_command_ms: 10_000,
        }
    }
}

/// Default Kokoro TTS ONNX session idle unload timeout (`300` seconds = 5 minutes).
/// Set to `0` to keep the session permanently loaded in memory.
pub const DEFAULT_TTS_IDLE_UNLOAD_SECS: u64 = 300;

/// Four synthesis workers avoided contention on the x86-64 voice benchmark.
/// Keep the original setting for Apple Silicon and other platforms.
pub const DEFAULT_TTS_INTRA_THREADS: usize = if cfg!(target_arch = "x86_64") { 4 } else { 8 };

fn default_tts_idle_unload_secs() -> u64 {
    DEFAULT_TTS_IDLE_UNLOAD_SECS
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TtsConfig {
    /// Preferred TTS engine: `"kokoro"`, `"piper"`, `"espeak-ng"` or `"noop"`.
    pub engine: String,
    /// Directory containing TTS ONNX / voice model files.
    pub models_dir: PathBuf,
    /// Optional explicit path to `libonnxruntime.so` for `ort` dynamic loading.
    /// When empty (default), auto-discovers system/user paths before `/opt/superwhisper/lib/libonnxruntime.so`.
    pub ort_dylib_path: PathBuf,
    /// Kokoro ONNX model filename inside `models_dir` (`kokoro-v1.0.onnx` FP32 is ~4x faster than INT8 on M1 Pro).
    pub kokoro_model: String,
    /// Kokoro voices pack filename inside `models_dir`.
    pub kokoro_voices: String,
    /// Kokoro voice identifier (e.g. `"af_heart"`).
    pub voice: String,
    /// Speaking rate multiplier (default: `1.05`).
    pub speed: f32,
    /// Kokoro ONNX intra-op workers (4 on x86-64, 8 elsewhere, bounded to 1..=16).
    pub intra_threads: usize,
    /// Idle timeout in seconds before unloading the Kokoro ONNX session to reclaim RAM
    /// (default: `300` = 5 minutes; `0` keeps the session permanently loaded).
    #[serde(default = "default_tts_idle_unload_secs")]
    pub idle_unload_secs: u64,
    /// Piper binary name/path for Piper fallback.
    pub piper_bin: String,
    /// Piper ONNX model filename inside `models_dir`.
    pub piper_model: String,
}

impl TtsConfig {
    pub fn effective_intra_threads(&self) -> usize {
        self.intra_threads.clamp(1, 16)
    }
}

impl Default for TtsConfig {
    fn default() -> Self {
        Self {
            engine: "kokoro".to_string(),
            models_dir: default_models_dir(),
            ort_dylib_path: PathBuf::new(),
            kokoro_model: "kokoro-v1.0.onnx".to_string(),
            kokoro_voices: "voices-v1.0.bin".to_string(),
            voice: "af_heart".to_string(),
            speed: 1.05,
            intra_threads: DEFAULT_TTS_INTRA_THREADS,
            idle_unload_secs: default_tts_idle_unload_secs(),
            piper_bin: "piper".to_string(),
            piper_model: "en_US-lessac-medium.onnx".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct IpcConfig {
    pub socket_path: PathBuf,
}

impl Default for IpcConfig {
    fn default() -> Self {
        Self {
            socket_path: default_socket_path(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LedgerConfig {
    pub db_path: PathBuf,
    /// Store request and reply text in the turn ledger. This is independent
    /// of explicitly saved memories or documents created by a tool.
    pub save_turn_text: bool,
    /// Stronger redaction and tool restrictions. Overrides save_turn_text.
    pub privacy_mode: bool,
    /// Automatic ledger retention window in days (default `30`; `0` = keep forever).
    pub retention_days: u32,
}

impl Default for LedgerConfig {
    fn default() -> Self {
        Self {
            db_path: default_ledger_db_path(),
            save_turn_text: false,
            privacy_mode: false,
            retention_days: 30,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NotificationsConfig {
    pub enabled: bool,
    pub replace_id: u32,
    /// When `true` (default), suppresses redundant desktop notification toasts whenever
    /// the native `orca.presence` omarchy-shell plugin is installed.
    pub suppress_toasts_when_plugin_present: bool,
}

impl Default for NotificationsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            replace_id: 91_827,
            suppress_toasts_when_plugin_present: true,
        }
    }
}

/// Validates that an environment variable name is non-empty ASCII `[A-Z0-9_]+` (at most 128 bytes).
pub fn is_valid_env_var_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .bytes()
            .all(|b| matches!(b, b'A'..=b'Z' | b'0'..=b'9' | b'_'))
}

fn deserialize_optional_env_var_name<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = Option::<String>::deserialize(deserializer)?;
    let Some(raw) = opt else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if !is_valid_env_var_name(trimmed) {
        return Err(serde::de::Error::custom(format!(
            "invalid agy_gemini_api_key_env '{trimmed}' (expected ASCII [A-Z0-9_]+, <= 128 bytes)"
        )));
    }
    Ok(Some(trimmed.to_string()))
}

/// Configuration for async background job delegation (e.g. Antigravity `agy` harness).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct JobsConfig {
    /// Enable async background job delegation tools & CLI commands (default: `true`).
    pub enabled: bool,
    /// Primary harness adapter identifier (default: `"agy"`).
    pub default_harness: String,
    /// Maximum number of concurrently running background jobs (default: `2`).
    pub max_concurrent: usize,
    /// Speak a concise completion/failure announcement via TTS when a background job finishes.
    pub announce_on_complete: bool,
    /// Optional default working directory for delegated jobs when omitted by the caller.
    pub default_workdir: Option<PathBuf>,
    /// Allowlisted root directories permitted for `execute` mode jobs (and explicit overrides
    /// for dotdirs). Defaults to `["~/Work"]`.
    pub allowed_workdirs: Vec<PathBuf>,
    /// Spoken name to immediate project folder for opening folders only.
    pub project_aliases: std::collections::BTreeMap<String, String>,
    /// Per-job execution wall-clock timeout in seconds (default: `900` = 15 minutes).
    pub job_timeout_secs: u64,
    /// Stdout idle watchdog timeout in seconds before failing a stalled harness process (default: `120`).
    pub idle_timeout_secs: u64,
    /// Require an explicit Polkit-style A2UI `ApprovalOverlay` before voice-triggered `execute`
    /// jobs launch (default: `true`).
    pub require_execute_approval: bool,
    /// Isolate `execute` jobs inside temporary git worktrees (`~/.local/state/orca/worktrees/<id>`)
    /// so changes can be reviewed and applied/discarded in one click (default: `true`).
    pub isolate_git_worktree: bool,
    /// Optional directory containing Omarchy agent quota JSON files (defaults to
    /// `~/.local/state/omarchy/agents/usage`).
    pub usage_dir: Option<PathBuf>,
    /// Kernel-enforced worker sandbox mode for delegated harnesses (`"auto"`, `"bwrap"`, or `"off"`).
    /// Defaults to `"bwrap"`. Planning also requires isolation unless explicitly configured otherwise.
    #[serde(default)]
    pub worker_sandbox: WorkerSandboxMode,
    /// Explicitly pass `orcad`'s `GEMINI_API_KEY` through to `agy` workers (default: `false`).
    ///
    /// Secure by default: `GEMINI_API_KEY` is scrubbed across ALL harnesses (including `agy`)
    /// unless explicitly opted in here or via [`Self::agy_gemini_api_key_env`].
    #[serde(default)]
    pub agy_pass_gemini_api_key: bool,
    /// Optional dedicated environment variable name (strictly ASCII `[A-Z0-9_]+`, e.g.
    /// `"ORCA_AGY_GEMINI_API_KEY"`) whose value is injected as `GEMINI_API_KEY` ONLY into `agy`
    /// while being scrubbed from `claude`, `codex`, and all other child processes (default: `None`).
    #[serde(default, deserialize_with = "deserialize_optional_env_var_name")]
    pub agy_gemini_api_key_env: Option<String>,
    /// Explicitly pass `orcad`'s `ANTHROPIC_API_KEY` through to `claude` workers (default: `false`).
    ///
    /// Secure by default: `ANTHROPIC_API_KEY` is scrubbed across ALL harnesses (including `claude`)
    /// so delegated `claude` jobs stay on the user's Claude subscription unless explicitly opted in.
    #[serde(default)]
    pub claude_pass_anthropic_api_key: bool,
    /// Explicitly pass `orcad`'s `OPENAI_API_KEY` through to `codex` workers (default: `false`).
    ///
    /// Secure by default: `OPENAI_API_KEY` is scrubbed across ALL harnesses (including `codex`)
    /// so delegated `codex` jobs stay on the user's Codex subscription unless explicitly opted in.
    #[serde(default)]
    pub codex_pass_openai_api_key: bool,
    /// Isolate `bwrap` worker network namespaces via `/usr/bin/pasta` so host `127.0.0.1` loopback
    /// ports (such as browser DevTools) are unreachable while outbound internet still works
    /// (default: `true`).
    #[serde(default = "default_true")]
    pub isolate_worker_loopback: bool,
}

impl Default for JobsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            default_harness: "agy".to_string(),
            max_concurrent: 2,
            announce_on_complete: true,
            default_workdir: None,
            allowed_workdirs: vec![home_dir().join("Work")],
            project_aliases: Default::default(),
            job_timeout_secs: 900,
            idle_timeout_secs: 120,
            require_execute_approval: true,
            isolate_git_worktree: true,
            usage_dir: None,
            worker_sandbox: WorkerSandboxMode::Bwrap,
            agy_pass_gemini_api_key: false,
            agy_gemini_api_key_env: None,
            claude_pass_anthropic_api_key: false,
            codex_pass_openai_api_key: false,
            isolate_worker_loopback: true,
        }
    }
}

impl JobsConfig {
    /// Returns the validated `agy_gemini_api_key_env` variable name if configured and strictly
    /// matching ASCII `[A-Z0-9_]+` (`<= 128` bytes), or `None` otherwise.
    pub fn validated_agy_gemini_api_key_env(&self) -> Option<&str> {
        self.agy_gemini_api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|s| is_valid_env_var_name(s))
    }
}

/// Configuration for proactive OS event triage (e.g. systemd-coredump crash cards).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EventsConfig {
    /// Opt into crash triage cards. With Decisions enabled, sanitized
    /// crash metadata may be sent to Gemini for scoring.
    pub crash_triage_enabled: bool,
    /// Per-binary cooldown in seconds before showing another crash triage card (default: `300`).
    pub crash_cooldown_secs: u64,
}

impl Default for EventsConfig {
    fn default() -> Self {
        Self {
            crash_triage_enabled: false,
            crash_cooldown_secs: 300,
        }
    }
}

/// Default maximum autonomous steps per `browser_act` goal run.
pub const DEFAULT_BROWSER_MAX_STEPS: usize = 16;

/// Hard upper bound on autonomous steps per `browser_act` goal run.
pub const MAX_BROWSER_STEPS_HARD_CAP: usize = 30;

/// Step-planning backend selection for multi-step `browser_act` goals.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrowserPlannerMode {
    /// Use the active `BrainProvider` whenever configured for full multi-widget SPA reasoning,
    /// falling back to `AuxiliaryDecisionGate` (`gemini-decision-1`) only if Brain is unconfigured.
    #[default]
    Auto,
    /// Always plan browser steps via strict-JSON calls on the active `BrainProvider`.
    Brain,
    /// Prefer the fast zero-output-token `AuxiliaryDecisionGate` (`gemini-decision-1`), falling
    /// back to `BrainProvider` strict-JSON when the decision gate is disabled or unconfigured.
    Decision,
}

/// Configuration for native browser control (`orca-browser-host` <-> `orcad` bridge).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BrowserConfig {
    /// Enable the local Unix socket bridge (`$XDG_RUNTIME_DIR/orca/browser.sock`) and browser tools.
    pub enabled: bool,
    /// Optional override for the browser bridge Unix socket path.
    /// Defaults to `$XDG_RUNTIME_DIR/orca/browser.sock` (fallback `/tmp/orca-browser-<uid>.sock`).
    pub socket_path: Option<String>,
    /// Per-RPC timeout in milliseconds waiting for extension responses (default: `10_000`).
    pub rpc_timeout_ms: u64,
    /// Maximum steps per autonomous browser goal run (default: `16`, hard-capped `<= 30`).
    pub max_steps: usize,
    /// Step-planning backend mode (`auto` (default), `brain`, or `decision`).
    #[serde(default)]
    pub planner: BrowserPlannerMode,
    /// Minimum `requires_user_approval` noul probability to gate behind `ApprovalOverlay` (default: `0.50`).
    pub approval_threshold: f64,
    /// Minimum `is_prompt_injection` noul probability to hard-abort a browser goal run (default: `0.60`).
    pub injection_threshold: f64,
    /// Take a low-res screenshot ONLY when an action is flagged high-risk for multimodal safety verification (default: `true`).
    pub screenshot_on_high_risk: bool,
    /// Allow a local, single-use spoken answer on a verified X post during Cloud conversation.
    pub voice_post_review: bool,
}

impl Default for BrowserConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            socket_path: None,
            rpc_timeout_ms: 10_000,
            max_steps: DEFAULT_BROWSER_MAX_STEPS,
            planner: BrowserPlannerMode::Auto,
            approval_threshold: 0.50,
            injection_threshold: 0.60,
            screenshot_on_high_risk: true,
            voice_post_review: false,
        }
    }
}

impl BrowserConfig {
    /// Returns the effective browser bridge Unix socket path.
    pub fn effective_socket_path(&self) -> PathBuf {
        self.socket_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(default_browser_socket_path)
    }

    /// Returns `max_steps` clamped strictly to `1..=MAX_BROWSER_STEPS_HARD_CAP (30)`.
    pub fn effective_max_steps(&self) -> usize {
        self.max_steps.clamp(1, MAX_BROWSER_STEPS_HARD_CAP)
    }
}

/// Default trailing silence (ms) used to endpoint follow-up and barge-in utterances.
pub const DEFAULT_SPEECH_END_SILENCE_MS: u64 = 1_050;
/// Default extra wait window (ms) held on an open mic when semantic completeness is incomplete.
pub const DEFAULT_SEMANTIC_EXTRA_WAIT_MS: u64 = 2_200;
/// Upper clamp bound for `semantic_extra_wait_ms` (ms).
pub const MAX_SEMANTIC_EXTRA_WAIT_MS: u64 = 6_000;
/// Default maximum semantic continuation extensions per utterance.
pub const DEFAULT_SEMANTIC_MAX_EXTENSIONS: u8 = 2;
/// Upper clamp bound for `semantic_max_extensions`.
pub const MAX_SEMANTIC_EXTENSIONS_CAP: u8 = 4;

/// Default speaking-time barge-in Silero VAD threshold for built-in speakers + active AEC3.
pub const DEFAULT_BARGE_IN_VAD_THRESHOLD: f32 = 0.85;
/// Lower clamp bound for speaking-time barge-in Silero VAD threshold.
pub const MIN_BARGE_IN_VAD_THRESHOLD: f32 = 0.50;
/// Upper clamp bound for speaking-time barge-in Silero VAD threshold.
pub const MAX_BARGE_IN_VAD_THRESHOLD: f32 = 0.99;
/// Default speaking-time barge-in near-end PCM RMS energy floor for built-in speakers + active AEC3.
pub const DEFAULT_BARGE_IN_MIN_RMS: f32 = 0.045;
/// Lower clamp bound for speaking-time barge-in RMS floor.
pub const MIN_BARGE_IN_MIN_RMS: f32 = 0.0;
/// Upper clamp bound for speaking-time barge-in RMS floor.
pub const MAX_BARGE_IN_MIN_RMS: f32 = 0.5;
/// Default AEC3 convergence warmup grace period (ms) on built-in speakers after TTS starts.
pub const DEFAULT_BARGE_IN_AEC_WARMUP_MS: u64 = 450;
/// Default minimum sustained speech duration (ms) for built-in speaker + active AEC3 barge-in
/// (`9` frames = `288 ms` with a `1`-frame plosive dip hangover).
pub const DEFAULT_BARGE_IN_MIN_SPEECH_MS: u64 = 288;
/// Plosive/consonant dip tolerance in 32 ms frames (`32 ms`) for built-in speaker + AEC3 barge-in.
pub const DEFAULT_SPEAKER_BARGE_IN_HANGOVER_FRAMES: usize = 1;

/// Crisp headset / Bluetooth / USB speaking-time barge-in Silero VAD threshold (no speaker echo).
pub const HEADSET_BARGE_IN_VAD_THRESHOLD: f32 = 0.72;
/// Crisp headset / Bluetooth / USB near-end PCM RMS energy floor.
pub const HEADSET_BARGE_IN_MIN_RMS: f32 = 0.015;
/// Crisp headset / Bluetooth / USB warmup grace period (ms) after TTS starts.
pub const HEADSET_BARGE_IN_WARMUP_MS: u64 = 180;
/// Crisp headset / Bluetooth / USB minimum sustained speech duration (ms) (`7` frames = `224 ms`).
pub const HEADSET_BARGE_IN_MIN_SPEECH_MS: u64 = 224;
/// Plosive/syllable dip tolerance in 32 ms frames (`64 ms`) for headset barge-in.
pub const HEADSET_BARGE_IN_HANGOVER_FRAMES: usize = 2;

fn default_semantic_extra_wait_ms() -> u64 {
    DEFAULT_SEMANTIC_EXTRA_WAIT_MS
}

fn default_semantic_max_extensions() -> u8 {
    DEFAULT_SEMANTIC_MAX_EXTENSIONS
}

/// Resolved speaking-time voice barge-in DSP thresholds for the active audio output path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BargeInProfile {
    pub vad_threshold: f32,
    pub min_rms: f32,
    pub aec_warmup_ms: u64,
    pub min_speech_ms: u64,
    pub hangover_frames: usize,
    pub is_builtin_speaker: bool,
}

/// Configuration for Full-Duplex Conversation Mode & Live Voice Barge-In.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DuplexConfig {
    /// Automatically open a brief follow-up listening window when Orca asks a non-tainted question.
    pub auto_followup_on_question: bool,
    /// Start `orcad` with hands-free Conversation Mode enabled by default.
    pub conversation_mode_default: bool,
    /// Maximum silence timeout (ms) waiting for speech onset during follow-up listening.
    pub followup_listen_timeout_ms: u64,
    /// Continuous trailing silence (ms) used to endpoint follow-up / barge-in utterances.
    pub speech_end_silence_ms: u64,
    /// Hold the live microphone open after soft endpointing when the transcript appears
    /// mid-sentence, hesitant, or mid-dictation (adds `0 ms` latency on complete turns).
    #[serde(default = "default_true")]
    pub semantic_endpointing_enabled: bool,
    /// Extra grace window (ms, default `2200`, clamped `0..=6000`) waited on the live microphone
    /// when a transcript is classified as semantically incomplete.
    #[serde(default = "default_semantic_extra_wait_ms")]
    pub semantic_extra_wait_ms: u64,
    /// Hard cap on semantic continuation extensions per spoken utterance (default `2`, clamped `0..=4`).
    #[serde(default = "default_semantic_max_extensions")]
    pub semantic_max_extensions: u8,
    /// Short room-decay wait (ms) after TTS completes before opening follow-up mic
    /// (always applied, even when PipeWire AEC is active, to drain playback buffers and reverb).
    pub post_tts_decay_ms: u64,
    /// Enable speaking-time live voice barge-in monitoring while TTS plays.
    pub barge_in_enabled: bool,
    /// Require an active PipeWire WebRTC AEC source (`orca_aec_source`) before arming
    /// speaking-time voice barge-in (always enforced fail-closed on built-in speakers).
    pub barge_in_require_aec: bool,
    /// When `true`, pauses speaking-time voice barge-in on built-in laptop speakers even when
    /// PipeWire WebRTC AEC3 is active. Defaults to `false` so built-in speakers use the hardened
    /// AEC3 anti-echo profile (`450 ms` warmup, `0.85` VAD, `0.045` RMS, `288 ms` speech, `1`-frame
    /// hangover + self-echo filter + circuit breaker) whenever live AEC3 is verified active, while
    /// failing closed whenever AEC is unavailable.
    #[serde(default)]
    pub barge_in_headset_only: bool,
    /// Minimum sustained speech duration (ms) during TTS before triggering voice barge-in on
    /// built-in speakers (headsets automatically use the crisper `224 ms` profile).
    pub barge_in_min_speech_ms: u64,
    /// Rolling pre-roll PCM buffer duration (ms) preserved ahead of barge-in / follow-up speech.
    pub barge_in_pre_roll_ms: u64,
    /// Speaking-time Silero VAD speech probability threshold (`0.50..=0.99`, default `0.85`) for
    /// built-in speakers + active AEC3 (headsets automatically use `0.72`).
    pub barge_in_vad_threshold: f32,
    /// Near-end PCM frame RMS energy floor (`0.0..=0.5`, default `0.045`) required alongside
    /// `barge_in_vad_threshold` on built-in speakers + active AEC3 (headsets use `0.015`).
    pub barge_in_min_rms: f32,
    /// Grace period (ms, default `450`) after TTS playback starts on built-in speakers before
    /// speaking-time barge-in arms (headsets use `180 ms`).
    pub barge_in_aec_warmup_ms: u64,
    /// Silero VAD speech probability threshold (`0.0..=1.0`) for post-TTS follow-up endpointing.
    pub vad_threshold: f32,
    /// Hard safety limit on consecutive hands-free follow-up / barge-in turns in a single burst.
    pub max_continuous_turns: u32,
}

impl Default for DuplexConfig {
    fn default() -> Self {
        Self {
            auto_followup_on_question: false,
            conversation_mode_default: false,
            followup_listen_timeout_ms: 8_000,
            speech_end_silence_ms: DEFAULT_SPEECH_END_SILENCE_MS,
            semantic_endpointing_enabled: true,
            semantic_extra_wait_ms: DEFAULT_SEMANTIC_EXTRA_WAIT_MS,
            semantic_max_extensions: DEFAULT_SEMANTIC_MAX_EXTENSIONS,
            post_tts_decay_ms: 350,
            barge_in_enabled: true,
            barge_in_require_aec: true,
            barge_in_headset_only: false,
            barge_in_min_speech_ms: DEFAULT_BARGE_IN_MIN_SPEECH_MS,
            barge_in_pre_roll_ms: 500,
            barge_in_vad_threshold: DEFAULT_BARGE_IN_VAD_THRESHOLD,
            barge_in_min_rms: DEFAULT_BARGE_IN_MIN_RMS,
            barge_in_aec_warmup_ms: DEFAULT_BARGE_IN_AEC_WARMUP_MS,
            vad_threshold: 0.55,
            max_continuous_turns: 12,
        }
    }
}

impl DuplexConfig {
    /// Returns `true` when speaking-time voice barge-in would otherwise be armed (VAD + live
    /// AEC satisfied) and is paused solely because `barge_in_headset_only` is enabled while audio
    /// is currently routed to built-in speakers.
    pub fn is_barge_in_paused_for_builtin_speaker(
        &self,
        vad_loaded: bool,
        aec_active: bool,
        builtin_speaker_active: bool,
    ) -> bool {
        self.barge_in_enabled
            && vad_loaded
            && aec_active
            && self.barge_in_headset_only
            && builtin_speaker_active
    }

    /// Evaluates whether speaking-time live voice barge-in should arm given live VAD, AEC,
    /// and built-in speaker output state.
    ///
    /// **Fail-closed safety invariant:** When audio is routed to built-in speakers, barge-in
    /// NEVER arms unless live PipeWire WebRTC AEC (`aec_active`) is verified active AND
    /// `barge_in_headset_only` is `false`.
    pub fn should_arm_barge_in(
        &self,
        vad_loaded: bool,
        aec_active: bool,
        builtin_speaker_active: bool,
    ) -> bool {
        if !self.barge_in_enabled || !vad_loaded {
            return false;
        }
        if builtin_speaker_active {
            return aec_active && !self.barge_in_headset_only;
        }
        !self.barge_in_require_aec || aec_active
    }

    /// Resolves the active speaking-time voice barge-in DSP profile for the current output route:
    /// - **Headset / Bluetooth / USB (`builtin_speaker_active == false`):** crisp `180 ms` warmup,
    ///   `224 ms` min speech (`7` frames), `2`-frame (`64 ms`) hangover, `0.72` VAD, `0.015` RMS.
    /// - **Built-in speakers + active AEC3 (`builtin_speaker_active == true`):** hardened
    ///   anti-echo profile (`450 ms` warmup, `288 ms` min speech, `1`-frame hangover, `0.85` VAD,
    ///   `0.045` RMS by default).
    pub fn effective_barge_in_profile(&self, builtin_speaker_active: bool) -> BargeInProfile {
        if builtin_speaker_active {
            BargeInProfile {
                vad_threshold: self.effective_barge_in_vad_threshold(),
                min_rms: self.effective_barge_in_min_rms(),
                aec_warmup_ms: self.barge_in_aec_warmup_ms,
                min_speech_ms: self.barge_in_min_speech_ms,
                hangover_frames: DEFAULT_SPEAKER_BARGE_IN_HANGOVER_FRAMES,
                is_builtin_speaker: true,
            }
        } else {
            BargeInProfile {
                vad_threshold: self
                    .effective_barge_in_vad_threshold()
                    .min(HEADSET_BARGE_IN_VAD_THRESHOLD),
                min_rms: self
                    .effective_barge_in_min_rms()
                    .min(HEADSET_BARGE_IN_MIN_RMS),
                aec_warmup_ms: self.barge_in_aec_warmup_ms.min(HEADSET_BARGE_IN_WARMUP_MS),
                min_speech_ms: self
                    .barge_in_min_speech_ms
                    .min(HEADSET_BARGE_IN_MIN_SPEECH_MS),
                hangover_frames: HEADSET_BARGE_IN_HANGOVER_FRAMES,
                is_builtin_speaker: false,
            }
        }
    }

    /// Returns `semantic_extra_wait_ms` safely clamped to `0..=6000`.
    pub fn effective_semantic_extra_wait_ms(&self) -> u64 {
        self.semantic_extra_wait_ms.min(MAX_SEMANTIC_EXTRA_WAIT_MS)
    }

    /// Returns `semantic_max_extensions` safely clamped to `0..=4`.
    pub fn effective_semantic_max_extensions(&self) -> u8 {
        self.semantic_max_extensions
            .min(MAX_SEMANTIC_EXTENSIONS_CAP)
    }

    /// Returns `barge_in_vad_threshold` clamped strictly to `0.50..=0.99` (defaulting on NaN/inf).
    pub fn effective_barge_in_vad_threshold(&self) -> f32 {
        if !self.barge_in_vad_threshold.is_finite() {
            return DEFAULT_BARGE_IN_VAD_THRESHOLD;
        }
        self.barge_in_vad_threshold
            .clamp(MIN_BARGE_IN_VAD_THRESHOLD, MAX_BARGE_IN_VAD_THRESHOLD)
    }

    /// Returns `barge_in_min_rms` clamped strictly to `0.0..=0.5` (defaulting on NaN/inf).
    pub fn effective_barge_in_min_rms(&self) -> f32 {
        if !self.barge_in_min_rms.is_finite() {
            return DEFAULT_BARGE_IN_MIN_RMS;
        }
        self.barge_in_min_rms
            .clamp(MIN_BARGE_IN_MIN_RMS, MAX_BARGE_IN_MIN_RMS)
    }
}

/// Configuration for local allowlist-first file & document indexing (`file_index.db`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FilesConfig {
    /// Enable local high-signal file & document indexing and file lookup tools (default: `true`).
    pub enabled: bool,
    /// SQLite FTS5 file index database path (defaults to `~/.local/state/orca/file_index.db`).
    pub db_path: PathBuf,
    /// Allowlisted user directories scanned for high-signal artifacts.
    pub roots: Vec<String>,
    /// Extract bounded PDF/text content into FTS5 for content search & previews (default: `true`).
    pub index_document_text: bool,
    /// Watch indexed directories with scoped `inotify` for live incremental updates (default: `true`).
    pub watch_enabled: bool,
    /// Hard cap on active `inotify` directory watches across all indexed roots (default: `4096`).
    pub max_watches: usize,
    /// Maximum PDF size in bytes eligible for sandboxed `pdftotext` extraction (default: `50 MiB`).
    pub max_pdf_bytes: u64,
    /// Maximum number of characters stored/returned for document text previews (default: `3800`).
    pub max_text_preview_chars: usize,
}

impl Default for FilesConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            db_path: default_file_index_db_path(),
            roots: vec![
                "~/Documents".to_string(),
                "~/Downloads".to_string(),
                "~/Desktop".to_string(),
                "~/Videos".to_string(),
                "~/Music".to_string(),
                "~/Pictures".to_string(),
                "~/Work".to_string(),
            ],
            index_document_text: true,
            watch_enabled: true,
            max_watches: 4096,
            max_pdf_bytes: 50 * 1024 * 1024,
            max_text_preview_chars: 3800,
        }
    }
}

/// Configuration for optional local ONNX dense embeddings (`bge-small-en-v1.5` INT8)
/// powering hybrid semantic + FTS5 recall over indexed files and personal memories.
///
/// Consumes `0 MiB` RAM unless model files exist on disk (downloaded on demand via
/// `orca-ctl download-models --embed`), loads lazily on first use, and unloads after
/// `idle_unload_secs` of inactivity. Falls back cleanly to pure SQLite FTS5 when absent.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EmbeddingsConfig {
    /// Enable local semantic embeddings when model files are present (default: `true`;
    /// consumes `0 MiB` RAM until model files exist on disk).
    pub enabled: bool,
    /// Directory containing the embedding ONNX model and WordPiece vocabulary files
    /// (defaults to `~/.local/share/orca/models`).
    pub models_dir: PathBuf,
    /// Optional explicit path to `libonnxruntime.so` for `ort` dynamic loading.
    /// When empty (default), auto-discovers `ORT_DYLIB_PATH`, `/usr/lib/libonnxruntime.so`,
    /// `~/.local/share/orca/lib/libonnxruntime.so`, then `/opt/superwhisper/lib/libonnxruntime.so`.
    pub ort_dylib_path: PathBuf,
    /// Quantized ONNX embedding model filename inside `models_dir`
    /// (default: `"bge-small-en-v1.5-int8.onnx"`).
    pub model_filename: String,
    /// BERT WordPiece vocabulary filename inside `models_dir`
    /// (default: `"bge-small-en-v1.5-vocab.txt"`).
    pub vocab_filename: String,
    /// ONNX Runtime intra-op CPU thread count for embedding inference (default: `4`).
    pub intra_threads: usize,
    /// Maximum WordPiece token sequence length per embedded text (default: `256`).
    pub max_seq_len: usize,
    /// Idle timeout in seconds before unloading the ONNX session back to `0 MiB` RAM
    /// (default: `300` = 5 minutes; `0` keeps the session resident).
    pub idle_unload_secs: u64,
    /// Hard cap on `f16` file vectors persisted in `file_index.db` (default: `15_000`).
    pub max_embedded_files: usize,
    /// Hard cap on `f16` memory/turn vectors persisted in `ledger.db` (default: `10_000`).
    pub max_embedded_memories: usize,
}

impl Default for EmbeddingsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            models_dir: default_models_dir(),
            ort_dylib_path: default_ort_dylib_path(),
            model_filename: "bge-small-en-v1.5-int8.onnx".to_string(),
            vocab_filename: "bge-small-en-v1.5-vocab.txt".to_string(),
            intra_threads: 4,
            max_seq_len: 256,
            idle_unload_secs: 300,
            max_embedded_files: 15_000,
            max_embedded_memories: 10_000,
        }
    }
}

/// Top-level live-switchable runtime execution mode (`local`, `hybrid`, or `cloud`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeMode {
    /// Strict zero-cloud local execution (loopback OpenAI-compatible LLM only; cloud tools and
    /// Decisions API calls are hard-blocked).
    Local,
    /// Local voice (ASR/TTS/Tier-0) paired with the configured `[brain]` LLM and optional
    /// Decisions API (default).
    #[default]
    Hybrid,
    /// Full cloud live-audio mode targeting native Gemini Live (`gemini-4-live`).
    Cloud,
}

impl RuntimeMode {
    /// Canonical lowercase wire/config string (`"local"`, `"hybrid"`, or `"cloud"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Hybrid => "hybrid",
            Self::Cloud => "cloud",
        }
    }

    /// Human-readable short display label (`"Local"`, `"Hybrid"`, or `"Cloud"`).
    pub fn display_label(&self) -> &'static str {
        match self {
            Self::Local => "Local",
            Self::Hybrid => "Hybrid",
            Self::Cloud => "Cloud",
        }
    }

    /// Cycles runtime execution mode deterministically (`Local -> Hybrid -> Cloud -> Local`).
    pub fn cycle(self) -> Self {
        match self {
            Self::Local => Self::Hybrid,
            Self::Hybrid => Self::Cloud,
            Self::Cloud => Self::Local,
        }
    }

    /// Skip modes that cannot be selected with the current configuration.
    pub fn next_configured(self, local_available: bool, cloud_live_available: bool) -> Self {
        let mut next = self.cycle();
        while (next == Self::Cloud && !cloud_live_available)
            || (next == Self::Local && !local_available)
        {
            next = next.cycle();
        }
        next
    }

    /// Compact atomic encoding for lock-free cross-subsystem runtime mode checks.
    pub fn to_u8(self) -> u8 {
        match self {
            Self::Local => 0,
            Self::Hybrid => 1,
            Self::Cloud => 2,
        }
    }

    /// Decodes a compact atomic encoding back to [`RuntimeMode`] (defaults to [`Self::Hybrid`]).
    pub fn from_u8(raw: u8) -> Self {
        match raw {
            0 => Self::Local,
            2 => Self::Cloud,
            _ => Self::Hybrid,
        }
    }
}

impl fmt::Display for RuntimeMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for RuntimeMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "local" => Ok(Self::Local),
            "hybrid" => Ok(Self::Hybrid),
            "cloud" => Ok(Self::Cloud),
            other => Err(format!(
                "invalid runtime mode '{other}' (expected 'local', 'hybrid', or 'cloud')"
            )),
        }
    }
}

/// Default strictly-loopback OpenAI-compatible server base URL used in [`RuntimeMode::Local`].
pub const DEFAULT_RUNTIME_LOCAL_BASE_URL: &str = "http://127.0.0.1:11434/v1";
/// Default local model identifier used in [`RuntimeMode::Local`].
pub const DEFAULT_RUNTIME_LOCAL_MODEL: &str = "ollama/qwen3:8b";
/// Default live-audio model identifier used in [`RuntimeMode::Cloud`].
pub const DEFAULT_RUNTIME_LIVE_MODEL: &str = "gemini-4-live";
/// Default voice preset identifier used in [`RuntimeMode::Cloud`].
pub const DEFAULT_RUNTIME_LIVE_VOICE: &str = "Aoede";
/// Default thinking level used in [`RuntimeMode::Cloud`].
pub const DEFAULT_RUNTIME_LIVE_THINKING_LEVEL: &str = "MINIMAL";
/// Allowed canonical thinking levels for `[runtime].live_thinking_level`.
pub const ALLOWED_LIVE_THINKING_LEVELS: &[&str] = &["MINIMAL", "LOW", "MEDIUM", "HIGH"];
/// Default idle teardown timeout (seconds) for a live cloud session.
pub const DEFAULT_RUNTIME_LIVE_IDLE_TIMEOUT_SECS: u64 = 45;
/// Minimum clamped idle teardown timeout (seconds) for a live cloud session.
pub const MIN_RUNTIME_LIVE_IDLE_TIMEOUT_SECS: u64 = 10;
/// Maximum clamped idle teardown timeout (seconds) for a live cloud session.
pub const MAX_RUNTIME_LIVE_IDLE_TIMEOUT_SECS: u64 = 300;

/// Automatic context allowed for a tool-free, on-device answer in Local mode.
/// Explicit lookups and one-use reviews have separate controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalMemoryScope {
    /// No automatic context.
    Off,
    /// Only facts the user has pinned.
    #[default]
    Pinned,
    /// Pinned facts and matching saved facts or project details.
    Relevant,
}

impl LocalMemoryScope {
    /// Maximum scope for ordinary chat under the current configuration.
    /// Tool calls and chat-only questions can further restrict this.
    pub fn effective(cfg: &Config, local_provider: bool) -> Self {
        if !cfg.ledger.privacy_mode && cfg.runtime.mode == RuntimeMode::Local && local_provider {
            cfg.runtime.local_memory
        } else {
            Self::Off
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Pinned => "pinned",
            Self::Relevant => "relevant",
        }
    }
}

/// Live-switchable runtime mode and local/cloud-live settings under `[runtime]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeConfig {
    /// Active runtime execution mode (`"local"`, `"hybrid"` (default), or `"cloud"`).
    pub mode: RuntimeMode,
    /// Strictly loopback OpenAI-compatible base URL used in [`RuntimeMode::Local`]
    /// (default: `"http://127.0.0.1:11434/v1"`). Non-loopback hosts are rejected fail-closed.
    pub local_base_url: String,
    /// Local OpenAI-compatible model identifier used in [`RuntimeMode::Local`]
    /// (default: `"ollama/qwen3:8b"`).
    pub local_model: String,
    /// Skip Ollama's optional thinking pass for ordinary, tool-free chat with
    /// `ollama/qwen3:8b` in Local mode. Disable to use the server's default.
    pub local_fast_answers: bool,
    /// Saved facts automatically included in tool-free Local chat (default pinned only).
    pub local_memory: LocalMemoryScope,
    /// Live-audio model identifier targeted in [`RuntimeMode::Cloud`]
    /// (default: `"gemini-4-live"`).
    pub live_model: String,
    /// Voice preset identifier for [`RuntimeMode::Cloud`] (default: `"Aoede"`, `<= 64` chars).
    pub live_voice: String,
    /// Thinking level for [`RuntimeMode::Cloud`] (`"MINIMAL"`, `"LOW"`, `"MEDIUM"`, `"HIGH"`).
    pub live_thinking_level: String,
    /// Idle timeout in seconds before closing an idle live cloud session (default: `45`,
    /// clamped to `10..=300`).
    pub live_idle_timeout_secs: u64,
    /// Opt-in proactive screen context sharing in [`RuntimeMode::Cloud`] (default: `false`).
    pub live_proactive_screen: bool,
    /// Opt-in audio-only Live Interactions preview on manual conversation starts.
    pub duplex_preview: bool,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            mode: RuntimeMode::Hybrid,
            local_base_url: DEFAULT_RUNTIME_LOCAL_BASE_URL.to_string(),
            local_model: DEFAULT_RUNTIME_LOCAL_MODEL.to_string(),
            local_fast_answers: true,
            local_memory: LocalMemoryScope::default(),
            live_model: DEFAULT_RUNTIME_LIVE_MODEL.to_string(),
            live_voice: DEFAULT_RUNTIME_LIVE_VOICE.to_string(),
            live_thinking_level: DEFAULT_RUNTIME_LIVE_THINKING_LEVEL.to_string(),
            live_idle_timeout_secs: DEFAULT_RUNTIME_LIVE_IDLE_TIMEOUT_SECS,
            live_proactive_screen: false,
            duplex_preview: false,
        }
    }
}

impl RuntimeConfig {
    /// Returns `live_idle_timeout_secs` clamped strictly to `10..=300`.
    pub fn effective_live_idle_timeout_secs(&self) -> u64 {
        self.live_idle_timeout_secs.clamp(
            MIN_RUNTIME_LIVE_IDLE_TIMEOUT_SECS,
            MAX_RUNTIME_LIVE_IDLE_TIMEOUT_SECS,
        )
    }
}

/// Visual presence feedback mode rendered by Orca's native `omarchy-shell` plugin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlowMode {
    #[default]
    Pill,
    Edge,
    Off,
}

impl GlowMode {
    /// Canonical lowercase wire/config string (`"pill"`, `"edge"`, or `"off"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pill => "pill",
            Self::Edge => "edge",
            Self::Off => "off",
        }
    }

    /// Cycles presence feedback mode deterministically (`pill -> edge -> off -> pill`).
    pub fn next_cycle(self) -> Self {
        match self {
            Self::Pill => Self::Edge,
            Self::Edge => Self::Off,
            Self::Off => Self::Pill,
        }
    }
}

impl fmt::Display for GlowMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for GlowMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pill" => Ok(Self::Pill),
            "edge" => Ok(Self::Edge),
            "off" => Ok(Self::Off),
            other => Err(format!(
                "invalid glow mode '{other}' (expected 'pill', 'edge', or 'off')"
            )),
        }
    }
}

/// Visual UI configuration for Orca's native `omarchy-shell` presence plugin.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct UiConfig {
    #[serde(default)]
    pub glow_mode: GlowMode,
}

pub use orca_tcb::socket_paths::{
    current_effective_uid, default_browser_socket_path, default_socket_path,
};

pub fn default_agent_usage_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_STATE_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg)
                .join("omarchy")
                .join("agents")
                .join("usage");
        }
    }
    home_dir()
        .join(".local")
        .join("state")
        .join("omarchy")
        .join("agents")
        .join("usage")
}

pub fn default_worktrees_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_STATE_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("orca").join("worktrees");
        }
    }
    home_dir()
        .join(".local")
        .join("state")
        .join("orca")
        .join("worktrees")
}

pub fn default_config_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("orca").join("config.toml");
        }
    }
    home_dir().join(".config").join("orca").join("config.toml")
}

pub fn default_models_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("orca").join("models");
        }
    }
    home_dir()
        .join(".local")
        .join("share")
        .join("orca")
        .join("models")
}

/// Default directory containing optional resident local ONNX ASR models
/// (`~/.local/share/orca/models/asr` or `$XDG_DATA_HOME/orca/models/asr`).
pub fn default_asr_models_dir() -> PathBuf {
    default_models_dir().join("asr")
}

/// Default `ort_dylib_path` (empty `PathBuf`), letting ONNX Runtime initialization
/// auto-discover `ORT_DYLIB_PATH`, `/usr/lib/libonnxruntime.so`,
/// `~/.local/share/orca/lib/libonnxruntime.so`, then `/opt/superwhisper/lib/libonnxruntime.so`.
pub fn default_ort_dylib_path() -> PathBuf {
    PathBuf::new()
}

pub fn default_ledger_db_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_STATE_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("orca").join("ledger.db");
        }
    }
    home_dir()
        .join(".local")
        .join("state")
        .join("orca")
        .join("ledger.db")
}

pub fn default_file_index_db_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_STATE_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("orca").join("file_index.db");
        }
    }
    home_dir()
        .join(".local")
        .join("state")
        .join("orca")
        .join("file_index.db")
}

pub fn default_ptt_wav_path() -> PathBuf {
    if let Ok(runtime) = std::env::var("XDG_RUNTIME_DIR") {
        if !runtime.is_empty() {
            return PathBuf::from(runtime).join("orca").join("ptt.wav");
        }
    }
    PathBuf::from("/tmp/orca/ptt.wav")
}

pub fn default_ui_state_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_STATE_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("orca").join("ui_state.json");
        }
    }
    home_dir()
        .join(".local")
        .join("state")
        .join("orca")
        .join("ui_state.json")
}

pub fn default_audio_level_path() -> PathBuf {
    if let Ok(runtime) = std::env::var("XDG_RUNTIME_DIR") {
        if !runtime.is_empty() {
            return PathBuf::from(runtime).join("orca").join("level");
        }
    }
    PathBuf::from("/tmp/orca/level")
}

pub fn default_shell_plugin_manifest_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg)
                .join("omarchy")
                .join("plugins")
                .join("orca.presence")
                .join("manifest.json");
        }
    }
    home_dir()
        .join(".config")
        .join("omarchy")
        .join("plugins")
        .join("orca.presence")
        .join("manifest.json")
}

fn home_dir() -> PathBuf {
    std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp"))
}

/// Snapshot of the active Hyprland desktop state injected into routing, LLM context, and telemetry.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct DesktopContext {
    pub active_window_class: Option<String>,
    pub active_window_title: Option<String>,
    pub active_workspace: Option<i64>,
    pub open_apps: Vec<String>,
}

/// How an Orca turn was initiated.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TriggerMode {
    Ptt,
    WakeWord,
    CliText,
}

impl TriggerMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Ptt => "ptt",
            Self::WakeWord => "wake_word",
            Self::CliText => "cli_text",
        }
    }
}

impl fmt::Display for TriggerMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TriggerMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "ptt" => Ok(Self::Ptt),
            "wake_word" => Ok(Self::WakeWord),
            "cli_text" => Ok(Self::CliText),
            other => Err(format!("unknown trigger_mode: {other}")),
        }
    }
}

/// Routing outcome recorded in the SQLite ledger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RouteKind {
    T0Fixed,
    /// Instant Tier-0.5 Gemini Decisions API safe desktop reflex (`"t0_5_decision:<action>"`).
    T05Decision(String),
    Brain,
    LocalBrain,
    Cancelled,
    Error,
}

impl RouteKind {
    pub fn as_str(&self) -> std::borrow::Cow<'_, str> {
        match self {
            Self::T0Fixed => std::borrow::Cow::Borrowed("t0_fixed"),
            Self::T05Decision(action) => std::borrow::Cow::Owned(format!("t0_5_decision:{action}")),
            Self::Brain => std::borrow::Cow::Borrowed("brain"),
            Self::LocalBrain => std::borrow::Cow::Borrowed("local_brain"),
            Self::Cancelled => std::borrow::Cow::Borrowed("cancelled"),
            Self::Error => std::borrow::Cow::Borrowed("error"),
        }
    }

    pub fn is_t0_5_decision(&self) -> bool {
        matches!(self, Self::T05Decision(_))
    }
}

impl fmt::Display for RouteKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::T0Fixed => f.write_str("t0_fixed"),
            Self::T05Decision(action) => write!(f, "t0_5_decision:{action}"),
            Self::Brain => f.write_str("brain"),
            Self::LocalBrain => f.write_str("local_brain"),
            Self::Cancelled => f.write_str("cancelled"),
            Self::Error => f.write_str("error"),
        }
    }
}

impl FromStr for RouteKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "t0_fixed" => Ok(Self::T0Fixed),
            "brain" | "gemini_flash" => Ok(Self::Brain),
            "local_brain" => Ok(Self::LocalBrain),
            "cancelled" => Ok(Self::Cancelled),
            "error" => Ok(Self::Error),
            other => {
                if let Some(action) = other.strip_prefix("t0_5_decision:") {
                    if !action.trim().is_empty() {
                        return Ok(Self::T05Decision(action.trim().to_string()));
                    }
                }
                Err(format!("unknown route: {other}"))
            }
        }
    }
}

impl Serialize for RouteKind {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(self.as_str().as_ref())
    }
}

impl<'de> Deserialize<'de> for RouteKind {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        RouteKind::from_str(&raw).map_err(serde::de::Error::custom)
    }
}

/// Safety classification for each verified desktop tool.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RiskClass {
    ReadOnly,
    Safe,
    ReversibleWarn,
    ExplicitOnly,
}

impl RiskClass {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ReadOnly => "read_only",
            Self::Safe => "safe",
            Self::ReversibleWarn => "reversible_warn",
            Self::ExplicitOnly => "explicit_only",
        }
    }
}

impl fmt::Display for RiskClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Origin of a requested tool invocation for runtime safety-policy enforcement.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ToolOrigin {
    /// Matched deterministically by the local Tier-0 spoken command router.
    T0Exact,
    /// Requested by the cloud LLM (Gemini Flash) via function calling.
    Llm,
}

impl ToolOrigin {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::T0Exact => "t0_exact",
            Self::Llm => "llm",
        }
    }
}

impl fmt::Display for ToolOrigin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Declarative tool schema shared between `actions.rs` and `gemini.rs`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON Schema object describing tool arguments (`type`, `properties`, `required`).
    pub parameters: serde_json::Value,
    pub risk: RiskClass,
}

/// A single requested tool invocation from Tier-0 or Gemini Flash.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    pub name: String,
    #[serde(default)]
    pub args: serde_json::Value,
}

/// Result of executing a single validated tool call.
/// Serializes directly into `tool_calls_json` in the SQLite ledger.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolResult {
    pub name: String,
    #[serde(default)]
    pub args: serde_json::Value,
    pub risk: RiskClass,
    pub ok: bool,
    pub exec_ms: i64,
    /// Concise spoken/human-readable summary.
    pub summary: String,
    /// Optional structured data returned back to Gemini in `functionResponse`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

/// Deterministic decision returned by Tier-0 voice router (`src/router_t0.rs`).
#[derive(Debug, Clone, PartialEq)]
pub enum RouterDecision {
    /// Immediate playback/turn cancel ("stop", "shut up", "cancel", "never mind").
    Cancel { rule_id: String },
    /// Immediately reset the active conversation thread ("new topic", "reset conversation").
    ResetThread { rule_id: String },
    /// Enable or disable Full-Duplex Conversation Mode ("conversation mode", "exit conversation mode").
    SetConversationMode { rule_id: String, enabled: bool },
    /// Live-switch the runtime execution mode ("switch to local mode", "use cloud mode", etc.).
    SetRuntimeMode { rule_id: String, mode: RuntimeMode },
    /// Execute a single verified desktop action directly without invoking Gemini.
    Action {
        rule_id: String,
        tool_call: ToolCall,
        /// Optional static spoken reply (if None, uses `ToolResult.summary`).
        reply_override: Option<String>,
    },
    /// Respond immediately without executing an external tool (e.g. local clock).
    DirectReply { rule_id: String, reply: String },
    /// No Tier-0 match; escalate to Gemini Flash.
    EscalateToLlm,
}

/// Construct one exact operation for the deterministic router.
pub(crate) fn action(rule_id: &str, tool_name: &str, args: serde_json::Value) -> RouterDecision {
    RouterDecision::Action {
        rule_id: rule_id.to_string(),
        tool_call: ToolCall {
            name: tool_name.to_string(),
            args,
        },
        reply_override: None,
    }
}

/// Output of Superwhisper ASR (`src/asr.rs`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AsrResult {
    pub transcript_raw: String,
    pub latency_asr_ms: i64,
    pub audio_duration_ms: Option<i64>,
}

/// Output of a Gemini Flash streaming + tool-calling turn (`src/gemini.rs`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GeminiTurnOutput {
    pub model_id: String,
    pub thinking_level: Option<String>,
    pub reply_text: String,
    pub tool_results: Vec<ToolResult>,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
    pub latency_route_ms: i64,
    pub latency_exec_ms: i64,
    pub cancelled: bool,
}

/// Synthesized mono 16-bit signed PCM audio chunk ready for `pw-play`.
#[derive(Debug, Clone)]
pub struct TtsAudio {
    pub pcm_i16: Vec<i16>,
    pub sample_rate_hz: u32,
}

#[derive(Debug, Error)]
pub enum TtsError {
    #[error("TTS engine unavailable: {0}")]
    Unavailable(String),
    #[error("TTS synthesis failed: {0}")]
    SynthesisFailed(String),
    #[error("TTS cancelled")]
    Cancelled,
    #[error("TTS I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Local speech output engine.
#[async_trait]
pub trait TtsEngine: Send + Sync {
    /// Engine identifier (`"kokoro"`, `"piper"`, `"espeak-ng"`, `"noop"`).
    fn name(&self) -> &'static str;
    /// Output PCM sample rate in Hz (e.g. 24000 for Kokoro, 22050 for Piper).
    fn sample_rate_hz(&self) -> u32;
    /// Synthesize a single sentence or phrase into mono S16_LE PCM.
    async fn synthesize(&self, text: &str) -> Result<TtsAudio, TtsError>;
    /// Idempotently pre-loads any lazy TTS model session so subsequent synthesis avoids cold-load
    /// latency. Returns `Ok(true)` if a session was newly loaded, `Ok(false)` if already loaded
    /// or not applicable.
    fn prewarm(&self) -> Result<bool, TtsError> {
        Ok(false)
    }
    /// Drops any idle heavy TTS model session to reclaim RAM. Returns `true` if a session was
    /// unloaded.
    fn unload_if_idle(&self) -> bool {
        false
    }
    /// Returns `true` when the engine's heavy synthesis session is currently resident in RAM.
    fn is_session_loaded(&self) -> bool {
        false
    }
}

/// Complete telemetry & training record matching Section 5 of `v0_build_spec.md`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TurnRecord {
    pub id: String,
    pub ts_utc: String,
    pub session_id: String,

    // Input & Exact OS Context
    pub trigger_mode: TriggerMode,
    pub wake_score: Option<f64>,
    pub transcript_raw: String,
    pub audio_duration_ms: Option<i64>,
    pub active_window_class: Option<String>,
    pub active_window_title: Option<String>,
    pub active_workspace: Option<i64>,
    pub open_apps: Vec<String>,

    // Routing & Model Decision
    pub route: RouteKind,
    pub matched_rule: Option<String>,
    pub model_id: Option<String>,
    pub thinking_level: Option<String>,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,

    // Execution & Reply
    pub tool_calls: Vec<ToolResult>,
    pub reply_text: Option<String>,
    pub error_text: Option<String>,

    // Full Latency Breakdown (ms)
    pub latency_asr_ms: Option<i64>,
    pub latency_route_ms: Option<i64>,
    pub latency_exec_ms: Option<i64>,
    pub latency_ttfa_ms: Option<i64>,
    pub latency_total_ms: Option<i64>,

    // Quality / Distillation Signals
    pub barge_in_interrupted: bool,
    pub user_feedback: Option<String>,
    pub correction_note: Option<String>,

    // Discourse / Thread Tracking
    #[serde(default)]
    pub thread_id: Option<String>,
    #[serde(default)]
    pub discourse_mode: Option<String>,

    // Gemini Decisions API (Tier-0.5) Telemetry
    #[serde(default)]
    pub decision_json: Option<String>,
    #[serde(default)]
    pub decision_ms: Option<i64>,
}

impl TurnRecord {
    /// Retain route, usage, timing and outcomes without a second searchable
    /// copy of the user's personal data. Shared by text, voice and Live.
    pub fn omit_private_content(&mut self) {
        self.user_feedback = None;
        self.correction_note = None;
        // Keep a receipt (time, route, tool, outcome, usage), not a second
        // copy of the preference or a way to recall it after deletion.
        self.transcript_raw = "[private request]".to_owned();
        self.reply_text = None;
        self.active_window_title = None;
        self.active_window_class = None;
        self.active_workspace = None;
        self.open_apps.clear();
        self.decision_json = None;
        if self.error_text.is_some() {
            self.error_text = Some("Private request failed.".to_owned());
        }
        for result in &mut self.tool_calls {
            result.args = serde_json::json!({"redacted": true});
            result.summary = if result.ok { "Completed." } else { "Failed." }.to_owned();
            result.data = None;
        }
    }
}

/// Reasons a usage estimate needs more context than a currency amount.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CostNote {
    Partial,
    LiveAudioRate,
}

impl CostNote {
    pub fn explanation(self) -> &'static str {
        match self {
            Self::Partial => "The estimate is incomplete because some usage or rates are missing.",
            Self::LiveAudioRate => {
                "The estimate uses audio rates for Live tokens without a media type."
            }
        }
    }
}

/// Counts supplied by Live, never message text, transcripts or media.
/// Missing modalities stay unclassified instead of becoming text tokens.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LiveTokenBreakdown {
    pub input_text: u64,
    pub input_audio: u64,
    pub input_visual: u64,
    pub output_text: u64,
    pub output_audio: u64,
}

impl LiveTokenBreakdown {
    pub fn input_count(self) -> u64 {
        self.input_text
            .saturating_add(self.input_audio)
            .saturating_add(self.input_visual)
    }

    pub fn output_count(self) -> u64 {
        self.output_text.saturating_add(self.output_audio)
    }

    pub(crate) fn accumulate(&mut self, other: Self) {
        self.input_text = self.input_text.saturating_add(other.input_text);
        self.input_audio = self.input_audio.saturating_add(other.input_audio);
        self.input_visual = self.input_visual.saturating_add(other.input_visual);
        self.output_text = self.output_text.saturating_add(other.output_text);
        self.output_audio = self.output_audio.saturating_add(other.output_audio);
    }
}

/// Optional prompt-caching and native web-search billing telemetry persisted alongside a turn.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TurnCacheUsage {
    pub cache_read_tokens: Option<i64>,
    pub cache_creation_tokens: Option<i64>,
    pub web_search_requests: Option<u32>,
}

/// Runtime wake-word toggle actions sent via `orca-ctl wake`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum WakeAction {
    On,
    Off,
    Toggle,
}

impl WakeAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Off => "off",
            Self::Toggle => "toggle",
        }
    }
}

impl fmt::Display for WakeAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for WakeAction {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "on" => Ok(Self::On),
            "off" => Ok(Self::Off),
            "toggle" => Ok(Self::Toggle),
            other => Err(format!(
                "invalid wake action '{other}' (expected 'on', 'off', or 'toggle')"
            )),
        }
    }
}

/// Exact plain-text X composer contents. Never derive this from a planner prediction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PostReview {
    pub account: String,
    pub audience: Option<String>,
    pub text: String,
}

/// Action for numbered voice badges in the active browser tab (`IpcRequest::BrowserBadges`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BrowserBadgesAction {
    Show,
    Hide,
    Click,
}

impl BrowserBadgesAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Show => "show",
            Self::Hide => "hide",
            Self::Click => "click",
        }
    }
}

impl fmt::Display for BrowserBadgesAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for BrowserBadgesAction {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "show" => Ok(Self::Show),
            "hide" => Ok(Self::Hide),
            "click" => Ok(Self::Click),
            other => Err(format!(
                "unknown badges action '{other}' (expected 'show', 'hide', or 'click')"
            )),
        }
    }
}

/// Named reporting timeframe for usage & telemetry queries (`IpcRequest::Usage`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum UsageTimeframe {
    #[default]
    Today,
    Week,
    Month,
    All,
}

impl UsageTimeframe {
    /// Canonical lowercase `snake_case` wire representation.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Today => "today",
            Self::Week => "week",
            Self::Month => "month",
            Self::All => "all",
        }
    }

    /// Converts this named timeframe into the corresponding `window_days` query filter.
    pub fn to_window_days(self) -> Option<u32> {
        match self {
            Self::Today => Some(1),
            Self::Week => Some(7),
            Self::Month => Some(30),
            Self::All => None,
        }
    }

    /// Maps a canonical `window_days` value to its named timeframe, or `None` for custom day counts.
    pub fn from_window_days(days: Option<u32>) -> Option<Self> {
        match days {
            Some(1) => Some(Self::Today),
            Some(7) => Some(Self::Week),
            Some(30) => Some(Self::Month),
            None => Some(Self::All),
            Some(_) => None,
        }
    }

    /// Resolves the effective `window_days` for `IpcRequest::Usage`, preferring an explicit
    /// `window_days` when present and falling back to a typed `timeframe` (`None` -> all-time).
    pub fn resolve_window_days(window_days: Option<u32>, timeframe: Option<Self>) -> Option<u32> {
        window_days.or_else(|| timeframe.and_then(Self::to_window_days))
    }
}

impl fmt::Display for UsageTimeframe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for UsageTimeframe {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "today" | "1" | "1d" | "day" => Ok(Self::Today),
            "week" | "7" | "7d" => Ok(Self::Week),
            "month" | "30" | "30d" => Ok(Self::Month),
            "all" | "0" => Ok(Self::All),
            other => Err(format!(
                "invalid usage timeframe '{other}' (expected 'today', 'week', 'month', or 'all')"
            )),
        }
    }
}

/// Execution mode for a delegated background job.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JobMode {
    /// Read-only investigation, planning, and analysis (`agy --mode plan`).
    #[default]
    Plan,
    /// Sandboxed edits and command execution (`agy --mode accept-edits`).
    Execute,
}

impl JobMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Plan => "plan",
            Self::Execute => "execute",
        }
    }
}

impl fmt::Display for JobMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for JobMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "plan" => Ok(Self::Plan),
            "execute" => Ok(Self::Execute),
            other => Err(format!(
                "invalid job mode '{other}' (expected 'plan' or 'execute')"
            )),
        }
    }
}

/// Reasoning effort tier passed to the agency harness.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JobEffort {
    Low,
    #[default]
    Medium,
    High,
}

impl JobEffort {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

impl fmt::Display for JobEffort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for JobEffort {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            other => Err(format!(
                "invalid job effort '{other}' (expected 'low', 'medium', or 'high')"
            )),
        }
    }
}

/// Lifecycle state of an async delegated job.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl JobStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn is_active(self) -> bool {
        matches!(self, Self::Queued | Self::Running)
    }

    pub fn is_terminal(self) -> bool {
        !self.is_active()
    }
}

impl fmt::Display for JobStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for JobStatus {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "queued" => Ok(Self::Queued),
            "running" => Ok(Self::Running),
            "completed" => Ok(Self::Completed),
            "failed" => Ok(Self::Failed),
            "cancelled" => Ok(Self::Cancelled),
            other => Err(format!("unknown job status: {other}")),
        }
    }
}

/// Control action supported by `control_job` and CLI job commands.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JobControlAction {
    Cancel,
    OpenTerminal,
    SendFollowup,
}

impl JobControlAction {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Cancel => "cancel",
            Self::OpenTerminal => "open_terminal",
            Self::SendFollowup => "send_followup",
        }
    }
}

impl fmt::Display for JobControlAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for JobControlAction {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cancel" => Ok(Self::Cancel),
            "open_terminal" => Ok(Self::OpenTerminal),
            "send_followup" => Ok(Self::SendFollowup),
            other => Err(format!(
                "invalid job control action '{other}' (expected 'cancel', 'open_terminal', or 'send_followup')"
            )),
        }
    }
}

/// A single timestamped progress step recorded during a delegated job run.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct JobStep {
    pub ts_utc: String,
    pub label: String,
}

/// Compact summary of a delegated background job (used in `ui_state.json`, lists, and events).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct JobSummary {
    pub id: String,
    pub harness: String,
    pub conversation_id: Option<String>,
    pub title: String,
    pub goal: String,
    pub workdir: String,
    pub mode: JobMode,
    pub effort: JobEffort,
    pub status: JobStatus,
    pub current_step: Option<String>,
    pub summary: Option<String>,
    pub error_text: Option<String>,
    pub created_at_utc: String,
    pub started_at_utc: Option<String>,
    pub finished_at_utc: Option<String>,
    pub duration_ms: Option<i64>,
    /// Isolated git worktree lifecycle state: `"none" | "pending_review" | "applied" | "discarded"`.
    #[serde(default)]
    pub worktree_state: Option<String>,
    /// Compact `git diff --stat` summary when the job modified files in an isolated worktree.
    #[serde(default)]
    pub diff_stat: Option<String>,
}

/// Full persisted record for a delegated job, extending [`JobSummary`] with step history and full response.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct JobDetail {
    #[serde(flatten)]
    pub job: JobSummary,
    #[serde(default)]
    pub steps: Vec<JobStep>,
    pub full_response: Option<String>,
    /// Bounded unified diff preview (`<= 8 KB`) for isolated git worktree review cards.
    #[serde(default)]
    pub diff_preview: Option<String>,
    /// The reviewed checkout and repository revision, absent on legacy or failed inspections.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review_id: Option<String>,
    /// Isolated temporary worktree directory (strictly under `~/.local/state/orca/worktrees/`).
    #[serde(default)]
    pub worktree_path: Option<String>,
    /// Temporary branch created for the isolated git worktree (`orca/job-<short-id>`).
    #[serde(default)]
    pub worktree_branch: Option<String>,
}

/// Request to submit a new async background job to `JobManager`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SubmitJobRequest {
    pub goal: String,
    #[serde(default)]
    pub workdir: Option<PathBuf>,
    #[serde(default)]
    pub mode: JobMode,
    #[serde(default)]
    pub effort: JobEffort,
    #[serde(default)]
    pub harness: Option<String>,
}

/// Live lifecycle events emitted by `JobManager` for UI state updates and spoken announcements.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum JobEvent {
    Updated(JobSummary),
    Completed(JobDetail),
    Failed(JobDetail),
    Cancelled(JobSummary),
}

impl JobEvent {
    pub fn summary(&self) -> &JobSummary {
        match self {
            Self::Updated(s) | Self::Cancelled(s) => s,
            Self::Completed(d) | Self::Failed(d) => &d.job,
        }
    }
}

fn default_true() -> bool {
    true
}

/// Aggregated latency and routing statistics returned by `orca-ctl stats`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct LedgerStats {
    pub total_turns: u64,
    pub t0_turns: u64,
    pub gemini_turns: u64,
    #[serde(default)]
    pub local_brain_turns: u64,
    pub cancelled_turns: u64,
    pub error_turns: u64,
    pub t0_hit_rate: f64,
    pub total_prompt_tokens: i64,
    pub total_completion_tokens: i64,
    pub p50_asr_ms: Option<i64>,
    pub p95_asr_ms: Option<i64>,
    pub p50_route_ms: Option<i64>,
    pub p95_route_ms: Option<i64>,
    pub p50_exec_ms: Option<i64>,
    pub p95_exec_ms: Option<i64>,
    pub p50_ttfa_ms: Option<i64>,
    pub p95_ttfa_ms: Option<i64>,
    pub p50_total_ms: Option<i64>,
    pub p95_total_ms: Option<i64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn files_config_defaults_match_spec() {
        let cfg = FilesConfig::default();
        assert!(cfg.enabled);
        assert!(cfg
            .db_path
            .ends_with(Path::new("orca").join("file_index.db")));
        assert_eq!(cfg.db_path.parent(), default_ledger_db_path().parent());
        assert_eq!(
            cfg.roots,
            vec![
                "~/Documents",
                "~/Downloads",
                "~/Desktop",
                "~/Videos",
                "~/Music",
                "~/Pictures",
                "~/Work",
            ]
        );
        assert!(cfg.index_document_text);
        assert!(cfg.watch_enabled);
        assert_eq!(cfg.max_watches, 4096);
        assert_eq!(cfg.max_pdf_bytes, 50 * 1024 * 1024);
        assert_eq!(cfg.max_text_preview_chars, 3800);

        let top = Config::default();
        assert_eq!(top.files.enabled, cfg.enabled);
        assert_eq!(top.files.db_path, cfg.db_path);
        assert_eq!(top.files.roots, cfg.roots);
        assert_eq!(top.files.index_document_text, cfg.index_document_text);
        assert_eq!(top.files.watch_enabled, cfg.watch_enabled);
        assert_eq!(top.files.max_watches, cfg.max_watches);
        assert_eq!(top.files.max_pdf_bytes, cfg.max_pdf_bytes);
        assert_eq!(top.files.max_text_preview_chars, cfg.max_text_preview_chars);
    }

    #[test]
    fn files_config_partial_json_fills_defaults() {
        let parsed: FilesConfig = serde_json::from_str(r#"{"enabled":false,"max_watches":512}"#)
            .expect("partial FilesConfig should deserialize");
        assert!(!parsed.enabled);
        assert_eq!(parsed.max_watches, 512);
        assert!(parsed.index_document_text);
        assert!(parsed.watch_enabled);
        assert_eq!(parsed.max_pdf_bytes, 50 * 1024 * 1024);
        assert_eq!(parsed.max_text_preview_chars, 3800);
        assert_eq!(parsed.roots.len(), 7);
    }

    #[test]
    fn embeddings_config_defaults_match_spec() {
        let cfg = EmbeddingsConfig::default();
        assert!(cfg.enabled);
        assert_eq!(cfg.models_dir, default_models_dir());
        assert!(cfg.models_dir.ends_with(Path::new("orca").join("models")));
        assert_eq!(cfg.ort_dylib_path, default_ort_dylib_path());
        assert!(cfg.ort_dylib_path.as_os_str().is_empty());
        assert_eq!(cfg.model_filename, "bge-small-en-v1.5-int8.onnx");
        assert_eq!(cfg.vocab_filename, "bge-small-en-v1.5-vocab.txt");
        assert_eq!(cfg.intra_threads, 4);
        assert_eq!(cfg.max_seq_len, 256);
        assert_eq!(cfg.idle_unload_secs, 300);
        assert_eq!(cfg.max_embedded_files, 15_000);
        assert_eq!(cfg.max_embedded_memories, 10_000);

        let top = Config::default();
        assert_eq!(top.embeddings.enabled, cfg.enabled);
        assert_eq!(top.embeddings.models_dir, cfg.models_dir);
        assert_eq!(top.embeddings.ort_dylib_path, cfg.ort_dylib_path);
        assert_eq!(top.embeddings.model_filename, cfg.model_filename);
        assert_eq!(top.embeddings.vocab_filename, cfg.vocab_filename);
        assert_eq!(top.embeddings.intra_threads, cfg.intra_threads);
        assert_eq!(top.embeddings.max_seq_len, cfg.max_seq_len);
        assert_eq!(top.embeddings.idle_unload_secs, cfg.idle_unload_secs);
        assert_eq!(top.embeddings.max_embedded_files, cfg.max_embedded_files);
        assert_eq!(
            top.embeddings.max_embedded_memories,
            cfg.max_embedded_memories
        );
    }

    #[test]
    fn embeddings_config_partial_json_fills_defaults() {
        let parsed: EmbeddingsConfig =
            serde_json::from_str(r#"{"enabled":false,"intra_threads":2,"idle_unload_secs":60}"#)
                .expect("partial EmbeddingsConfig should deserialize");
        assert!(!parsed.enabled);
        assert_eq!(parsed.models_dir, default_models_dir());
        assert_eq!(parsed.ort_dylib_path, default_ort_dylib_path());
        assert_eq!(parsed.model_filename, "bge-small-en-v1.5-int8.onnx");
        assert_eq!(parsed.vocab_filename, "bge-small-en-v1.5-vocab.txt");
        assert_eq!(parsed.intra_threads, 2);
        assert_eq!(parsed.max_seq_len, 256);
        assert_eq!(parsed.idle_unload_secs, 60);
        assert_eq!(parsed.max_embedded_files, 15_000);
        assert_eq!(parsed.max_embedded_memories, 10_000);
    }

    #[test]
    fn jobs_config_defaults_are_secure_and_env_var_name_validation_is_strict() {
        let cfg = JobsConfig::default();
        assert!(!cfg.agy_pass_gemini_api_key);
        assert_eq!(cfg.agy_gemini_api_key_env, None);
        assert_eq!(cfg.validated_agy_gemini_api_key_env(), None);
        assert!(!cfg.claude_pass_anthropic_api_key);
        assert!(!cfg.codex_pass_openai_api_key);
        assert!(cfg.isolate_worker_loopback);

        assert!(is_valid_env_var_name("ORCA_AGY_GEMINI_API_KEY"));
        assert!(is_valid_env_var_name("AGY_KEY_2"));
        assert!(!is_valid_env_var_name(""));
        assert!(!is_valid_env_var_name("orca_lower"));
        assert!(!is_valid_env_var_name("BAD-HYPHEN"));
        assert!(!is_valid_env_var_name("BAD=VALUE"));
        assert!(!is_valid_env_var_name("BAD SPACE"));
        assert!(!is_valid_env_var_name(&"A".repeat(129)));
    }

    #[test]
    fn tts_threads_are_bounded_without_overwriting_explicit_values() {
        #[cfg(target_arch = "x86_64")]
        assert_eq!(TtsConfig::default().intra_threads, 4);
        #[cfg(not(target_arch = "x86_64"))]
        assert_eq!(TtsConfig::default().intra_threads, 8);
        for (n, want) in [(0, 1), (3, 3), (8, 8), (16, 16), (usize::MAX, 16)] {
            let cfg = TtsConfig {
                intra_threads: n,
                ..TtsConfig::default()
            };
            assert_eq!(cfg.effective_intra_threads(), want);
            assert_eq!(cfg.intra_threads, n);
        }
    }

    #[test]
    fn tts_config_idle_unload_secs_default_and_override() {
        let cfg = TtsConfig::default();
        assert_eq!(cfg.idle_unload_secs, DEFAULT_TTS_IDLE_UNLOAD_SECS);
        assert_eq!(cfg.idle_unload_secs, 300);
        assert_eq!(Config::default().tts.idle_unload_secs, 300);

        let partial_json: TtsConfig =
            serde_json::from_str(r#"{"engine":"kokoro","voice":"af_heart"}"#)
                .expect("partial TtsConfig JSON should default idle_unload_secs");
        assert_eq!(partial_json.idle_unload_secs, 300);

        let disabled_json: TtsConfig = serde_json::from_str(r#"{"idle_unload_secs":0}"#)
            .expect("explicit 0 override should deserialize");
        assert_eq!(disabled_json.idle_unload_secs, 0);

        let partial_toml: Config = toml::from_str("[tts]\nengine = \"kokoro\"\n")
            .expect("partial [tts] TOML should default idle_unload_secs");
        assert_eq!(partial_toml.tts.idle_unload_secs, 300);

        let override_toml: Config = toml::from_str("[tts]\nidle_unload_secs = 0\n")
            .expect("explicit TOML override idle_unload_secs = 0");
        assert_eq!(override_toml.tts.idle_unload_secs, 0);
    }

    #[test]
    fn tts_engine_trait_default_lifecycle_methods_are_backward_compatible() {
        struct MinimalTts;

        #[async_trait]
        impl TtsEngine for MinimalTts {
            fn name(&self) -> &'static str {
                "minimal"
            }

            fn sample_rate_hz(&self) -> u32 {
                24_000
            }

            async fn synthesize(&self, _text: &str) -> Result<TtsAudio, TtsError> {
                Ok(TtsAudio {
                    pcm_i16: Vec::new(),
                    sample_rate_hz: 24_000,
                })
            }
        }

        let engine: Box<dyn TtsEngine> = Box::new(MinimalTts);
        assert!(!engine.is_session_loaded());
        assert!(!engine.prewarm().expect("default prewarm succeeds"));
        assert!(!engine.unload_if_idle());
    }

    #[test]
    fn brain_provider_kind_metadata_serde_and_from_str() {
        assert_eq!(BrainProviderKind::default(), BrainProviderKind::Gemini);

        let cases = [
            (
                BrainProviderKind::Gemini,
                "gemini",
                "gemini-3.5-flash-lite",
                "GEMINI_API_KEY",
            ),
            (
                BrainProviderKind::Anthropic,
                "anthropic",
                "claude-haiku-5-5",
                "ANTHROPIC_API_KEY",
            ),
            (
                BrainProviderKind::Openai,
                "openai",
                "gpt-6-luna",
                "OPENAI_API_KEY",
            ),
            (
                BrainProviderKind::OpenaiCompatible,
                "openai_compatible",
                "gpt-6-luna",
                "OPENAI_API_KEY",
            ),
        ];

        for (kind, name, model, env_var) in cases {
            assert_eq!(kind.as_str(), name);
            assert_eq!(kind.to_string(), name);
            assert_eq!(kind.default_model(), model);
            assert_eq!(kind.default_api_key_env(), env_var);
            assert_eq!(BrainProviderKind::from_str(name).unwrap(), kind);
            let encoded = serde_json::to_string(&kind).unwrap();
            assert_eq!(encoded, format!("\"{name}\""));
            let decoded: BrainProviderKind = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, kind);
        }

        assert!(BrainProviderKind::from_str("unknown_provider").is_err());
    }

    #[test]
    fn brain_config_defaults_gemini_fallback_debug_redaction_and_env_validation() {
        let mut cfg = Config::default();
        assert_eq!(cfg.effective_brain_provider(), BrainProviderKind::Gemini);
        assert_eq!(
            cfg.effective_brain_api_key_env().as_deref(),
            Some("GEMINI_API_KEY")
        );
        assert_eq!(cfg.effective_brain_model(), "gemini-3.5-flash-lite");
        assert_eq!(cfg.effective_brain_thinking_level(), Some("MINIMAL"));
        assert_eq!(cfg.effective_brain_timeout_secs(), 20);
        assert_eq!(cfg.effective_brain_max_history_turns(), 6);
        assert_eq!(cfg.effective_brain_history_idle_reset_secs(), 300);
        assert_eq!(cfg.effective_brain_system_prompt(), None);
        assert!(!cfg.effective_brain_send_window_title());

        // Legacy `[gemini]` overrides flow through seamlessly when `[brain]` is unset.
        cfg.gemini.model = "gemini-3.8-flash".to_string();
        cfg.gemini.api_key = Some("legacy-gemini-key".to_string());
        cfg.gemini.timeout_secs = 45;
        cfg.gemini.max_history_turns = 10;
        cfg.gemini.send_window_title = true;
        assert_eq!(cfg.effective_brain_model(), "gemini-3.8-flash");
        assert_eq!(
            cfg.effective_brain_api_key().as_deref(),
            Some("legacy-gemini-key")
        );
        assert_eq!(cfg.effective_brain_timeout_secs(), 45);
        assert_eq!(cfg.effective_brain_max_history_turns(), 10);
        assert!(cfg.effective_brain_send_window_title());

        // Switching provider to Anthropic uses Anthropic defaults & does NOT leak Gemini key.
        cfg.brain.provider = Some(BrainProviderKind::Anthropic);
        assert_eq!(cfg.effective_brain_provider(), BrainProviderKind::Anthropic);
        assert_eq!(
            cfg.effective_brain_api_key_env().as_deref(),
            Some("ANTHROPIC_API_KEY")
        );
        assert_eq!(cfg.effective_brain_model(), "claude-haiku-5-5");
        assert_eq!(cfg.effective_brain_api_key(), None);
        assert_eq!(cfg.effective_brain_thinking_level(), None);

        // Custom Debug redacts api_key completely.
        cfg.brain.api_key = Some("sk-ant-super-secret-token".to_string());
        let dbg = format!("{:?}", cfg.brain);
        assert!(!dbg.contains("sk-ant-super-secret-token"));
        assert!(dbg.contains("[REDACTED]"));

        // Invalid `brain.api_key_env` fails TOML deserialization cleanly; blank -> None.
        let blank_toml: Config =
            toml::from_str("[brain]\napi_key_env = \"   \"\n").expect("blank api_key_env");
        assert_eq!(blank_toml.brain.api_key_env, None);

        let valid_toml: Config = toml::from_str(
            "[brain]\nprovider = \"openai_compatible\"\napi_key_env = \"OPENROUTER_API_KEY\"\neffort = \"low\"\nmax_output_tokens = 1024\n",
        )
        .expect("valid brain toml");
        assert_eq!(
            valid_toml.effective_brain_provider(),
            BrainProviderKind::OpenaiCompatible
        );
        assert_eq!(
            valid_toml.effective_brain_api_key_env().as_deref(),
            Some("OPENROUTER_API_KEY")
        );
        assert_eq!(valid_toml.brain.effort.as_deref(), Some("low"));
        assert_eq!(valid_toml.brain.max_output_tokens, Some(1024));

        for bad in ["lower_case", "BAD-NAME", "FOO=BAR", "HAS SPACE"] {
            let err = toml::from_str::<Config>(&format!("[brain]\napi_key_env = \"{bad}\"\n"));
            assert!(
                err.is_err(),
                "expected invalid brain.api_key_env '{bad}' to fail"
            );
        }
    }

    #[test]
    fn typed_ipc_enums_serde_from_str_and_wire_compat() {
        // UsageTimeframe canonical serde, Display, FromStr, and window_days mapping.
        assert_eq!(UsageTimeframe::default(), UsageTimeframe::Today);
        let tf_cases = [
            (UsageTimeframe::Today, "today", Some(1)),
            (UsageTimeframe::Week, "week", Some(7)),
            (UsageTimeframe::Month, "month", Some(30)),
            (UsageTimeframe::All, "all", None),
        ];
        for (tf, wire, days) in tf_cases {
            assert_eq!(tf.as_str(), wire);
            assert_eq!(tf.to_string(), wire);
            assert_eq!(tf.to_window_days(), days);
            assert_eq!(UsageTimeframe::from_window_days(days), Some(tf));
            assert_eq!(UsageTimeframe::from_str(wire).unwrap(), tf);
            let encoded = serde_json::to_string(&tf).unwrap();
            assert_eq!(encoded, format!("\"{wire}\""));
            let decoded: UsageTimeframe = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, tf);
        }
        assert_eq!(UsageTimeframe::from_window_days(Some(14)), None);
        assert_eq!(
            UsageTimeframe::from_str("1d").unwrap(),
            UsageTimeframe::Today
        );
        assert_eq!(UsageTimeframe::from_str("7").unwrap(), UsageTimeframe::Week);
        assert_eq!(
            UsageTimeframe::from_str("30d").unwrap(),
            UsageTimeframe::Month
        );
        assert_eq!(UsageTimeframe::from_str("0").unwrap(), UsageTimeframe::All);
        assert!(UsageTimeframe::from_str("decade").is_err());

        // UsageTimeframe::resolve_window_days handles legacy, typed, and custom forms.
        assert_eq!(UsageTimeframe::resolve_window_days(None, None), None);
        assert_eq!(
            UsageTimeframe::resolve_window_days(None, Some(UsageTimeframe::Today)),
            Some(1)
        );
        assert_eq!(
            UsageTimeframe::resolve_window_days(None, Some(UsageTimeframe::Week)),
            Some(7)
        );
        assert_eq!(
            UsageTimeframe::resolve_window_days(None, Some(UsageTimeframe::Month)),
            Some(30)
        );
        assert_eq!(
            UsageTimeframe::resolve_window_days(None, Some(UsageTimeframe::All)),
            None
        );
        assert_eq!(
            UsageTimeframe::resolve_window_days(Some(14), None),
            Some(14)
        );

        // BrowserBadgesAction canonical serde, Display, and FromStr.
        for (act, wire) in [
            (BrowserBadgesAction::Show, "show"),
            (BrowserBadgesAction::Hide, "hide"),
            (BrowserBadgesAction::Click, "click"),
        ] {
            assert_eq!(act.as_str(), wire);
            assert_eq!(act.to_string(), wire);
            assert_eq!(BrowserBadgesAction::from_str(wire).unwrap(), act);
            assert_eq!(serde_json::to_string(&act).unwrap(), format!("\"{wire}\""));
        }

        // WakeAction Display and FromStr.
        for (act, wire) in [
            (WakeAction::On, "on"),
            (WakeAction::Off, "off"),
            (WakeAction::Toggle, "toggle"),
        ] {
            assert_eq!(act.as_str(), wire);
            assert_eq!(act.to_string(), wire);
            assert_eq!(WakeAction::from_str(wire).unwrap(), act);
        }
        assert!(WakeAction::from_str("invalid").is_err());
    }

    #[test]
    fn route_kind_brain_serde_and_from_str_accept_brain_and_legacy_gemini_flash() {
        assert_eq!(RouteKind::Brain.as_str(), "brain");
        assert_eq!(RouteKind::Brain.to_string(), "brain");
        assert_eq!(RouteKind::from_str("brain").unwrap(), RouteKind::Brain);
        assert_eq!(
            RouteKind::from_str("gemini_flash").unwrap(),
            RouteKind::Brain
        );

        let serialized = serde_json::to_string(&RouteKind::Brain).unwrap();
        assert_eq!(serialized, "\"brain\"");

        let from_brain: RouteKind = serde_json::from_str("\"brain\"").unwrap();
        assert_eq!(from_brain, RouteKind::Brain);

        let from_legacy: RouteKind = serde_json::from_str("\"gemini_flash\"").unwrap();
        assert_eq!(from_legacy, RouteKind::Brain);

        assert!(RouteKind::from_str("unknown_route").is_err());
        assert!(serde_json::from_str::<RouteKind>("\"unknown_route\"").is_err());
    }

    #[test]
    fn runtime_mode_parse_cycle_display_serde_and_defaults() {
        assert_eq!(RuntimeMode::default(), RuntimeMode::Hybrid);

        let cases = [
            (RuntimeMode::Local, "local", "Local", RuntimeMode::Hybrid),
            (RuntimeMode::Hybrid, "hybrid", "Hybrid", RuntimeMode::Cloud),
            (RuntimeMode::Cloud, "cloud", "Cloud", RuntimeMode::Local),
        ];
        for (mode, wire, label, next) in cases {
            assert_eq!(mode.as_str(), wire);
            assert_eq!(mode.to_string(), wire);
            assert_eq!(mode.display_label(), label);
            assert_eq!(mode.cycle(), next);
            assert_eq!(RuntimeMode::from_str(wire).unwrap(), mode);
            assert_eq!(
                RuntimeMode::from_str(&format!("  {}  ", wire.to_ascii_uppercase())).unwrap(),
                mode
            );
            assert_eq!(RuntimeMode::from_u8(mode.to_u8()), mode);

            let encoded = serde_json::to_string(&mode).unwrap();
            assert_eq!(encoded, format!("\"{wire}\""));
            let decoded: RuntimeMode = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, mode);
        }

        assert_eq!(
            RuntimeMode::Hybrid.next_configured(true, false),
            RuntimeMode::Local
        );
        assert_eq!(
            RuntimeMode::Hybrid.next_configured(false, false),
            RuntimeMode::Hybrid
        );
        assert_eq!(
            RuntimeMode::Cloud.next_configured(false, true),
            RuntimeMode::Hybrid
        );
        assert!(RuntimeMode::from_str("offline").is_err());
        assert!(serde_json::from_str::<RuntimeMode>("\"offline\"").is_err());

        let rt = RuntimeConfig::default();
        assert_eq!(rt.mode, RuntimeMode::Hybrid);
        assert_eq!(rt.local_base_url, "http://127.0.0.1:11434/v1");
        assert_eq!(rt.local_model, "ollama/qwen3:8b");
        assert_eq!(rt.live_model, "gemini-4-live");
        assert_eq!(rt.live_voice, "Aoede");
        assert_eq!(rt.live_thinking_level, "MINIMAL");
        assert_eq!(rt.live_idle_timeout_secs, 45);
        assert!(!rt.live_proactive_screen);

        let mut low = rt.clone();
        low.live_idle_timeout_secs = 2;
        assert_eq!(low.effective_live_idle_timeout_secs(), 10);
        let mut high = rt;
        high.live_idle_timeout_secs = 999;
        assert_eq!(high.effective_live_idle_timeout_secs(), 300);
    }
}
