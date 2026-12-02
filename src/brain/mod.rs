//! Provider-agnostic brain abstraction (`BrainProvider`), multi-round turn orchestration
//! (`BrainOrchestrator`), config-driven provider factory (`build_brain_from_config`), shared
//! hardened HTTP client helpers, and concrete backend implementations (`gemini`, `anthropic`,
//! `openai`).

pub mod anthropic;
pub mod gemini;
pub mod openai;
pub mod orchestrator;
pub mod types;

use std::net::{Ipv4Addr, Ipv6Addr};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::types::{BrainProviderKind, Config};

pub use anthropic::{AnthropicConfig, AnthropicProvider};
pub use gemini::{tool_specs_to_gemini_tools, GeminiClient, GeminiProvider};
pub use openai::{
    OpenAiCompatConfig, OpenAiCompatProvider, OpenAiConfig, OpenAiResponsesProvider,
};
pub use orchestrator::{
    ensure_matched_tool_results, filter_tools_for_capabilities, format_executed_tools_summary,
    format_local_time_context, format_user_turn_prompt, format_user_turn_prompt_full,
    format_user_turn_prompt_full_at, format_user_turn_prompt_with_privacy,
    guard_failed_browser_act_reply, guard_failed_file_open_reply, guard_unminted_approval_reply,
    has_only_failed_browser_act, has_only_failed_file_open, inject_history_context_into_prompt,
    join_heard_sentences, parse_browser_field_text_json, reply_admits_failure,
    reply_claims_approval_overlay, synthesize_fallback_reply, tool_declarations,
    watch_to_cancel_token, BrainOrchestrator, ConversationHistory, HistoryTurn,
    OrchestratorConfig, PendingInterruptionContext, SentenceSplitter, SseParser,
    DEFAULT_SYSTEM_PROMPT,
};
pub use types::{
    BrainCapabilities, BrainError, BrainJsonOutput, BrainJsonRequest, BrainRole,
    BrainRoundMessage, BrainRoundOutput, BrainRoundRequest, BrainStopReason, BrainTextOutput,
    BrainTextRequest, BrainToolCall, BrainToolDeclaration, BrainToolResult, BrainUsage,
    BrainVisionOutput, BrainVisionRequest, BrainWebSearchOutput, BrainWebSearchRequest,
    BrainWebSource, CachingMode, GeminiError, ModelInfo, TurnOutput, TurnPromptContext,
};

fn is_loopback_url(parsed: &url::Url) -> bool {
    match parsed.host() {
        Some(url::Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
        Some(url::Host::Ipv4(ip)) => ip == Ipv4Addr::LOCALHOST,
        Some(url::Host::Ipv6(ip)) => ip == Ipv6Addr::LOCALHOST,
        None => false,
    }
}

pub(crate) fn is_loopback_base_url(base_url: &str) -> bool {
    url::Url::parse(base_url)
        .ok()
        .is_some_and(|u| is_loopback_url(&u))
}

/// Validates and normalizes a brain provider base URL.
///
/// - Trims whitespace and strips trailing `/`.
/// - Rejects empty URLs, malformed URLs, embedded credentials, query/fragment components, and
///   schemes other than `https` / `http`.
/// - Enforces `https://` for all non-loopback hosts; permits `http://` strictly for loopback
///   hosts (`127.0.0.1`, `::1`, `localhost`) so local tests and relays work without ever leaking
///   plaintext API keys over remote HTTP.
pub(crate) fn validate_provider_base_url(
    base_url: &str,
    provider_name: &str,
) -> Result<String, GeminiError> {
    let normalized = base_url.trim().trim_end_matches('/');
    if normalized.is_empty() {
        return Err(GeminiError::ClientInit(format!(
            "{provider_name}.api_base_url cannot be empty"
        )));
    }

    let parsed = url::Url::parse(normalized).map_err(|e| {
        GeminiError::ClientInit(format!(
            "invalid {provider_name}.api_base_url '{normalized}': {e}"
        ))
    })?;

    if parsed.host().is_none() {
        return Err(GeminiError::ClientInit(format!(
            "{provider_name}.api_base_url must include a host"
        )));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(GeminiError::ClientInit(format!(
            "{provider_name}.api_base_url must not contain embedded credentials"
        )));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(GeminiError::ClientInit(format!(
            "{provider_name}.api_base_url must not contain query parameters or fragments"
        )));
    }

    match parsed.scheme() {
        "https" => Ok(normalized.to_string()),
        "http" if is_loopback_url(&parsed) => Ok(normalized.to_string()),
        "http" => Err(GeminiError::ClientInit(format!(
            "{provider_name}.api_base_url must use https:// for non-loopback hosts"
        ))),
        other => Err(GeminiError::ClientInit(format!(
            "{provider_name}.api_base_url has unsupported scheme '{other}' (expected https://)"
        ))),
    }
}

/// Builds a hardened persistent HTTP/2 `reqwest::Client` for a brain provider.
///
/// - Enforces `reqwest::redirect::Policy::none()` so 3xx redirects can never leak
///   `x-api-key`, `x-goog-api-key`, or `Authorization` headers to another host.
/// - Disables outbound HTTP proxies (`no_proxy()`) for loopback endpoints.
/// - Enables HTTP/2 keep-alive and bounded connect timeouts.
pub(crate) fn build_provider_http_client(
    base_url: &str,
    user_agent: &str,
) -> Result<reqwest::Client, GeminiError> {
    let mut builder = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .pool_idle_timeout(Duration::from_secs(90))
        .pool_max_idle_per_host(4)
        .tcp_keepalive(Duration::from_secs(30))
        .http2_keep_alive_interval(Duration::from_secs(20))
        .http2_keep_alive_timeout(Duration::from_secs(10))
        .http2_keep_alive_while_idle(true)
        .connect_timeout(Duration::from_secs(5))
        .user_agent(user_agent);

    if is_loopback_base_url(base_url) {
        builder = builder.no_proxy();
    }

    builder
        .build()
        .map_err(|e| GeminiError::ClientInit(e.to_string()))
}

/// Redacts full URL paths/query strings from `reqwest::Error` messages while keeping hostnames.
pub(crate) fn sanitize_reqwest_error(err: &reqwest::Error, fallback_host: &str) -> String {
    let mut msg = err.to_string();
    if let Some(url) = err.url() {
        let url_str = url.as_str();
        if let Some(pos) = msg.find(url_str) {
            let safe_host = url.host_str().unwrap_or(fallback_host);
            msg.replace_range(pos..pos + url_str.len(), safe_host);
        }
    }
    msg
}

/// Provider-agnostic LLM backend trait implemented by Gemini and future cloud/local providers.
#[async_trait]
pub trait BrainProvider: Send + Sync {
    /// Static provider identifier (e.g. `"gemini"`, `"anthropic"`, `"openai"`, `"ollama"`).
    fn provider_id(&self) -> &'static str;

    /// Normalized configured model identifier.
    fn model_id(&self) -> &str;

    /// Capabilities advertised by this provider/model pair.
    fn capabilities(&self) -> BrainCapabilities;

    /// Prompt caching strategy supported by this provider.
    fn caching_mode(&self) -> CachingMode;

    /// Returns `true` when credentials / connection settings required for live calls are present.
    fn is_configured(&self) -> bool;

    /// Active thinking-level telemetry label (if applicable to this provider).
    async fn current_thinking_level(&self) -> Option<String>;

    /// Executes a single streaming model round, pushing incremental visible text deltas to
    /// `text_delta_tx` as they arrive and returning the structured round output (including
    /// any tool calls and lossless within-turn assistant payload).
    async fn stream_round(
        &self,
        req: &BrainRoundRequest,
        text_delta_tx: Option<mpsc::UnboundedSender<String>>,
        cancel: &CancellationToken,
    ) -> Result<BrainRoundOutput, GeminiError>;

    /// Executes a single-shot non-streaming text generation call.
    async fn generate_text(
        &self,
        prompt: &str,
        system_prompt: Option<&str>,
        max_output_tokens: Option<u32>,
        cancel: &CancellationToken,
    ) -> Result<BrainTextOutput, GeminiError>;

    /// Executes a single-shot structured JSON generation call.
    async fn generate_json(
        &self,
        req: &BrainJsonRequest,
        cancel: &CancellationToken,
    ) -> Result<BrainJsonOutput, GeminiError>;

    /// Executes a multimodal image inspection call (e.g. `screen_inspect`).
    async fn describe_image(
        &self,
        req: &BrainVisionRequest,
        cancel: &CancellationToken,
    ) -> Result<BrainVisionOutput, GeminiError>;

    /// Executes a native grounded web search call (e.g. `web_search`).
    async fn web_search(
        &self,
        req: &BrainWebSearchRequest,
        cancel: &CancellationToken,
    ) -> Result<BrainWebSearchOutput, GeminiError>;

    /// Validates the configured model identifier against the provider API.
    async fn validate_model(&self) -> Result<ModelInfo, GeminiError>;
}

/// Builds the active [`BrainProvider`] and [`BrainOrchestrator`] from Orca's unified [`Config`].
///
/// Selects the concrete provider based on `cfg.effective_brain_provider()` (`gemini`, `anthropic`,
/// `openai`, or `openai_compatible`), overlaying `[brain]` settings cleanly over legacy `[gemini]`
/// defaults so existing configs keep working with zero changes.
pub fn build_brain_from_config(
    cfg: &Config,
) -> Result<(Arc<dyn BrainProvider>, Arc<BrainOrchestrator>), GeminiError> {
    let base_url_override = cfg
        .brain
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let effort_override = cfg
        .brain
        .effort
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let provider: Arc<dyn BrainProvider> = match cfg.effective_brain_provider() {
        BrainProviderKind::Gemini => {
            let mut gemini_cfg = cfg.gemini.clone();
            gemini_cfg.model = cfg.effective_brain_model();
            gemini_cfg.api_key = cfg.effective_brain_api_key();
            if let Some(base_url) = base_url_override {
                gemini_cfg.api_base_url = base_url;
            }
            if let Some(thinking) = cfg.effective_brain_thinking_level() {
                gemini_cfg.thinking_level = thinking.to_string();
            }
            gemini_cfg.timeout_secs = cfg.effective_brain_timeout_secs();
            gemini_cfg.max_history_turns = cfg.effective_brain_max_history_turns();
            gemini_cfg.history_idle_reset_secs = cfg.effective_brain_history_idle_reset_secs();
            gemini_cfg.system_prompt = cfg.effective_brain_system_prompt().map(str::to_string);
            gemini_cfg.send_window_title = cfg.effective_brain_send_window_title();
            Arc::new(GeminiProvider::new(gemini_cfg)?)
        }
        BrainProviderKind::Anthropic => {
            let defaults = AnthropicConfig::default();
            Arc::new(AnthropicProvider::new(AnthropicConfig {
                api_key: cfg.effective_brain_api_key(),
                model: cfg.effective_brain_model(),
                api_base_url: base_url_override.unwrap_or(defaults.api_base_url),
                workspace_id: cfg.brain.anthropic_workspace_id.clone(),
                effort: effort_override,
                timeout_secs: cfg.effective_brain_timeout_secs(),
                max_output_tokens: cfg
                    .brain
                    .max_output_tokens
                    .unwrap_or(defaults.max_output_tokens),
            })?)
        }
        BrainProviderKind::Openai => {
            let defaults = OpenAiConfig::default();
            Arc::new(OpenAiResponsesProvider::new(OpenAiConfig {
                api_key: cfg.effective_brain_api_key(),
                model: cfg.effective_brain_model(),
                api_base_url: base_url_override.unwrap_or(defaults.api_base_url),
                effort: effort_override,
                timeout_secs: cfg.effective_brain_timeout_secs(),
                max_output_tokens: cfg
                    .brain
                    .max_output_tokens
                    .unwrap_or(defaults.max_output_tokens),
            })?)
        }
        BrainProviderKind::OpenaiCompatible => {
            let defaults = OpenAiCompatConfig::default();
            Arc::new(OpenAiCompatProvider::new(OpenAiCompatConfig {
                api_key: cfg.effective_brain_api_key(),
                model: cfg.effective_brain_model(),
                api_base_url: base_url_override.unwrap_or(defaults.api_base_url),
                timeout_secs: cfg.effective_brain_timeout_secs(),
                max_output_tokens: cfg
                    .brain
                    .max_output_tokens
                    .unwrap_or(defaults.max_output_tokens),
                vision: true,
            })?)
        }
    };

    let orchestrator_cfg = OrchestratorConfig {
        max_history_turns: cfg.effective_brain_max_history_turns(),
        history_idle_reset_secs: cfg.effective_brain_history_idle_reset_secs(),
        max_tool_rounds: cfg.gemini.max_tool_rounds,
        system_prompt: cfg.effective_brain_system_prompt().map(str::to_string),
        send_window_title: cfg.effective_brain_send_window_title(),
        send_open_apps: cfg.gemini.send_open_apps,
        allowed_url_hosts: cfg.gemini.allowed_url_hosts.clone(),
    };
    let orchestrator = Arc::new(BrainOrchestrator::with_provider(
        Arc::clone(&provider),
        orchestrator_cfg,
    ));

    Ok((provider, orchestrator))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn build_brain_from_config_selects_all_four_providers_cleanly() {
        // 1. Legacy `[gemini]` fallback when `[brain].provider` is omitted.
        let mut legacy_cfg = Config::default();
        legacy_cfg.gemini.model = "gemini-3.8-flash".to_string();
        legacy_cfg.gemini.api_key = Some("test-gemini-key".to_string());
        legacy_cfg.gemini.thinking_level = "BUDGET_0".to_string();
        let (gem_provider, gem_orch) = build_brain_from_config(&legacy_cfg).unwrap();
        assert_eq!(gem_provider.provider_id(), "gemini");
        assert_eq!(gem_provider.model_id(), "gemini-3.8-flash");
        assert_eq!(gem_orch.model_id(), "gemini-3.8-flash");
        assert!(gem_provider.is_configured());
        assert!(gem_orch.is_configured());
        assert_eq!(gem_provider.caching_mode(), CachingMode::Implicit);
        assert!(gem_provider.capabilities().vision);
        assert!(gem_provider.capabilities().native_web_search);
        assert_eq!(
            gem_provider.current_thinking_level().await.as_deref(),
            Some("BUDGET_0")
        );

        // 2. Gemini with explicit `[brain]` overrides taking precedence over `[gemini]`.
        let mut gem_override = legacy_cfg.clone();
        gem_override.brain.model = Some("gemini-3.5-flash-lite".to_string());
        gem_override.brain.thinking_level = Some("MINIMAL".to_string());
        gem_override.brain.base_url = Some("http://127.0.0.1:18080".to_string());
        let (gem2_provider, gem2_orch) = build_brain_from_config(&gem_override).unwrap();
        assert_eq!(gem2_provider.provider_id(), "gemini");
        assert_eq!(gem2_provider.model_id(), "gemini-3.5-flash-lite");
        assert_eq!(gem2_orch.model_id(), "gemini-3.5-flash-lite");
        assert_eq!(
            gem2_provider.current_thinking_level().await.as_deref(),
            Some("MINIMAL")
        );

        // 3. Anthropic Messages provider.
        let mut ant_cfg = Config::default();
        ant_cfg.brain.provider = Some(BrainProviderKind::Anthropic);
        ant_cfg.brain.api_key = Some("test-anthropic-key".to_string());
        ant_cfg.brain.effort = Some("low".to_string());
        ant_cfg.brain.max_output_tokens = Some(1536);
        let (ant_provider, ant_orch) = build_brain_from_config(&ant_cfg).unwrap();
        assert_eq!(ant_provider.provider_id(), "anthropic");
        assert_eq!(ant_provider.model_id(), "claude-haiku-5-5");
        assert_eq!(ant_orch.model_id(), "claude-haiku-5-5");
        assert!(ant_provider.is_configured());
        assert_eq!(
            ant_provider.caching_mode(),
            CachingMode::ExplicitSystemPrefix
        );
        assert!(ant_provider.capabilities().vision);
        assert!(ant_provider.capabilities().native_web_search);

        // 4. OpenAI Responses provider.
        let mut oai_cfg = Config::default();
        oai_cfg.brain.provider = Some(BrainProviderKind::Openai);
        oai_cfg.brain.api_key = Some("test-openai-key".to_string());
        oai_cfg.brain.model = Some("gpt-6-luna".to_string());
        oai_cfg.brain.effort = Some("minimal".to_string());
        let (oai_provider, oai_orch) = build_brain_from_config(&oai_cfg).unwrap();
        assert_eq!(oai_provider.provider_id(), "openai");
        assert_eq!(oai_provider.model_id(), "gpt-6-luna");
        assert_eq!(oai_orch.model_id(), "gpt-6-luna");
        assert!(oai_provider.is_configured());
        assert_eq!(oai_provider.caching_mode(), CachingMode::Automatic);
        assert!(oai_provider.capabilities().vision);
        assert!(oai_provider.capabilities().native_web_search);

        // 5. OpenAI-Compatible local loopback provider (no API key required on loopback).
        let mut compat_cfg = Config::default();
        compat_cfg.brain.provider = Some(BrainProviderKind::OpenaiCompatible);
        compat_cfg.brain.model = Some("ollama/qwen3:8b".to_string());
        compat_cfg.brain.base_url = Some("http://127.0.0.1:11434/v1".to_string());
        let (compat_provider, compat_orch) = build_brain_from_config(&compat_cfg).unwrap();
        assert_eq!(compat_provider.provider_id(), "openai_compatible");
        assert_eq!(compat_provider.model_id(), "ollama/qwen3:8b");
        assert_eq!(compat_orch.model_id(), "ollama/qwen3:8b");
        assert!(compat_provider.is_configured());
        assert!(compat_provider.capabilities().is_local);
        assert!(compat_provider.capabilities().vision);
        assert!(!compat_provider.capabilities().native_web_search);

        // 6. Non-loopback plaintext HTTP base_url is rejected fail-closed.
        let mut bad_cfg = Config::default();
        bad_cfg.brain.provider = Some(BrainProviderKind::OpenaiCompatible);
        bad_cfg.brain.base_url = Some("http://remote-host.example/v1".to_string());
        assert!(matches!(
            build_brain_from_config(&bad_cfg),
            Err(GeminiError::ClientInit(_))
        ));
    }
}
