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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::warn;

use crate::types::{BrainProviderKind, Config, RuntimeMode};

pub use anthropic::{AnthropicConfig, AnthropicProvider};
pub use gemini::{tool_specs_to_gemini_tools, GeminiClient, GeminiProvider};
pub use openai::{OpenAiCompatConfig, OpenAiCompatProvider, OpenAiConfig, OpenAiResponsesProvider};
pub use orchestrator::{
    ensure_matched_tool_results, filter_tools_for_capabilities, format_executed_tools_summary,
    format_local_time_context, format_user_turn_prompt, format_user_turn_prompt_full,
    format_user_turn_prompt_full_at, format_user_turn_prompt_with_privacy,
    guard_failed_browser_act_reply, guard_failed_file_open_reply, guard_unminted_approval_reply,
    has_only_failed_browser_act, has_only_failed_file_open, inject_history_context_into_prompt,
    join_heard_sentences, parse_browser_field_text_json, reply_admits_failure,
    reply_claims_approval_overlay, synthesize_fallback_reply, tool_declarations,
    watch_to_cancel_token, BrainOrchestrator, BrowserFieldTextRequest, ConversationHistory,
    HistoryTurn, OrchestratorConfig, PendingInterruptionContext, SentenceSplitter, SseFrame,
    SseParser, TurnExecutionInput, DEFAULT_SYSTEM_PROMPT, MAX_SSE_BUFFER_BYTES,
};
pub use types::{
    BrainCapabilities, BrainError, BrainJsonOutput, BrainJsonRequest, BrainRole, BrainRoundMessage,
    BrainRoundOutput, BrainRoundRequest, BrainStopReason, BrainTextOutput, BrainTextRequest,
    BrainToolCall, BrainToolDeclaration, BrainToolResult, BrainUsage, BrainVisionOutput,
    BrainVisionRequest, BrainWebSearchOutput, BrainWebSearchRequest, BrainWebSource, CachingMode,
    GeminiError, ModelInfo, TurnOutput, TurnPromptContext,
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
) -> Result<String, BrainError> {
    let normalized = base_url.trim().trim_end_matches('/');
    if normalized.is_empty() {
        return Err(BrainError::ClientInit(format!(
            "{provider_name}.api_base_url cannot be empty"
        )));
    }

    let parsed = url::Url::parse(normalized).map_err(|e| {
        BrainError::ClientInit(format!(
            "invalid {provider_name}.api_base_url '{normalized}': {e}"
        ))
    })?;

    if parsed.host().is_none() {
        return Err(BrainError::ClientInit(format!(
            "{provider_name}.api_base_url must include a host"
        )));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(BrainError::ClientInit(format!(
            "{provider_name}.api_base_url must not contain embedded credentials"
        )));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(BrainError::ClientInit(format!(
            "{provider_name}.api_base_url must not contain query parameters or fragments"
        )));
    }

    match parsed.scheme() {
        "https" => Ok(normalized.to_string()),
        "http" if is_loopback_url(&parsed) => Ok(normalized.to_string()),
        "http" => Err(BrainError::ClientInit(format!(
            "{provider_name}.api_base_url must use https:// for non-loopback hosts"
        ))),
        other => Err(BrainError::ClientInit(format!(
            "{provider_name}.api_base_url has unsupported scheme '{other}' (expected https://)"
        ))),
    }
}

/// Validates and normalizes a strictly-loopback base URL (`127.0.0.1`, `::1`, or `localhost`).
///
/// Used by [`build_brain_for_runtime_mode`] and config validation to enforce hard zero-cloud
/// isolation in [`RuntimeMode::Local`]: rejects ANY non-loopback host (including `https://`
/// remote endpoints, `0.0.0.0`, LAN IPs, or lookalike domains), embedded credentials, query
/// parameters, fragments, and schemes other than `http` / `https`.
pub fn validate_strict_loopback_base_url(
    base_url: &str,
    field_name: &str,
) -> Result<String, BrainError> {
    let normalized = base_url.trim().trim_end_matches('/');
    if normalized.is_empty() {
        return Err(BrainError::ClientInit(format!(
            "{field_name} cannot be empty"
        )));
    }

    let parsed = url::Url::parse(normalized)
        .map_err(|e| BrainError::ClientInit(format!("invalid {field_name} '{normalized}': {e}")))?;

    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(BrainError::ClientInit(format!(
            "{field_name} has unsupported scheme '{}' (expected http:// or https:// on loopback)",
            parsed.scheme()
        )));
    }
    if parsed.host().is_none() {
        return Err(BrainError::ClientInit(format!(
            "{field_name} must include a loopback host"
        )));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(BrainError::ClientInit(format!(
            "{field_name} must not contain embedded credentials"
        )));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(BrainError::ClientInit(format!(
            "{field_name} must not contain query parameters or fragments"
        )));
    }
    if !is_loopback_url(&parsed) {
        return Err(BrainError::ClientInit(format!(
            "{field_name} must target a strict loopback host (127.0.0.1, ::1, or localhost); refusing non-loopback endpoint"
        )));
    }

    Ok(normalized.to_string())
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
) -> Result<reqwest::Client, BrainError> {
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
        .map_err(|e| BrainError::ClientInit(e.to_string()))
}

/// Default maximum buffered HTTP response body size (4 MiB) for non-streaming provider calls.
pub(crate) const MAX_HTTP_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum UTF-8 byte length kept for extracted API error messages.
pub(crate) const MAX_API_ERROR_BODY_BYTES: usize = 512;

/// Maximum automatic transient retries before any streamed response delta has been emitted.
pub(crate) const MAX_TRANSIENT_RETRIES: usize = 2;

const MAX_RETRY_AFTER: Duration = Duration::from_secs(2);
const RETRY_BASE_BACKOFF_MS: [u64; MAX_TRANSIENT_RETRIES] = [200, 500];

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

/// Extracts a concise, UTF-8-safe human-readable error message from a provider JSON or plain-text
/// error body (capped at [`MAX_API_ERROR_BODY_BYTES`]).
pub(crate) fn extract_api_error_message(body: &str) -> String {
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(body) {
        if let Some(msg) = val
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(serde_json::Value::as_str)
        {
            return orchestrator::truncate_str(msg, MAX_API_ERROR_BODY_BYTES).to_string();
        }
        if let Some(msg) = val.get("message").and_then(serde_json::Value::as_str) {
            return orchestrator::truncate_str(msg, MAX_API_ERROR_BODY_BYTES).to_string();
        }
    }
    let trimmed = body.trim();
    if trimmed.is_empty() {
        "empty error body".to_string()
    } else {
        orchestrator::truncate_str(trimmed, MAX_API_ERROR_BODY_BYTES).to_string()
    }
}

/// Streams an HTTP response body via [`reqwest::Response::chunk`] up to `max_bytes`, honoring both
/// `cancel` and an overall `deadline` so hostile or runaway responses cannot OOM `orcad`.
pub(crate) async fn read_bounded_response_text(
    mut resp: reqwest::Response,
    max_bytes: usize,
    deadline: tokio::time::Instant,
    cancel: &CancellationToken,
    provider: &str,
) -> Result<String, BrainError> {
    if cancel.is_cancelled() {
        return Err(BrainError::Cancelled);
    }
    if let Some(content_len) = resp.content_length() {
        if content_len > max_bytes as u64 {
            return Err(BrainError::Parse(format!(
                "{provider} response body ({content_len} bytes) exceeds maximum size of {max_bytes} bytes"
            )));
        }
    }

    let initial_cap = resp
        .content_length()
        .map(|len| (len as usize).min(64 * 1024).min(max_bytes))
        .unwrap_or(0);
    let mut buf: Vec<u8> = Vec::with_capacity(initial_cap);

    loop {
        let next_chunk = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(BrainError::Cancelled),
            res = tokio::time::timeout_at(deadline, resp.chunk()) => {
                res.map_err(|_| BrainError::Timeout(0))?
                    .map_err(|e| BrainError::Transport(sanitize_reqwest_error(&e, provider)))?
            }
        };

        let Some(chunk) = next_chunk else {
            break;
        };

        if buf.len().saturating_add(chunk.len()) > max_bytes {
            return Err(BrainError::Parse(format!(
                "{provider} response body exceeds maximum size of {max_bytes} bytes"
            )));
        }
        buf.extend_from_slice(&chunk);
    }

    Ok(String::from_utf8(buf)
        .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
}

/// Returns `true` for transient HTTP status codes eligible for pre-stream retry.
pub(crate) fn is_retryable_http_status(status: reqwest::StatusCode) -> bool {
    matches!(status.as_u16(), 429 | 500 | 502 | 503 | 504)
}

fn is_retryable_transport_error(err: &reqwest::Error) -> bool {
    err.is_timeout() || err.is_connect() || err.is_request()
}

fn parse_retry_after_header(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    let raw = headers
        .get(reqwest::header::RETRY_AFTER)?
        .to_str()
        .ok()?
        .trim();
    if raw.is_empty() {
        return None;
    }
    if let Ok(secs) = raw.parse::<u64>() {
        return Some(Duration::from_secs(secs).min(MAX_RETRY_AFTER));
    }
    if let Ok(dt) = chrono::DateTime::parse_from_rfc2822(raw) {
        let delta = dt
            .with_timezone(&chrono::Utc)
            .signed_duration_since(chrono::Utc::now());
        let secs = delta.num_seconds().max(0) as u64;
        return Some(Duration::from_secs(secs).min(MAX_RETRY_AFTER));
    }
    None
}

fn next_retry_jitter_ms() -> u64 {
    static JITTER_SEQ: AtomicU64 = AtomicU64::new(0);
    (JITTER_SEQ.fetch_add(1, Ordering::Relaxed).wrapping_mul(37)) % 51
}

fn compute_retry_delay(attempt: usize, retry_after: Option<Duration>) -> Duration {
    if let Some(ra) = retry_after {
        return ra.min(MAX_RETRY_AFTER);
    }
    let base_ms = RETRY_BASE_BACKOFF_MS.get(attempt).copied().unwrap_or(500);
    Duration::from_millis(base_ms.saturating_add(next_retry_jitter_ms())).min(MAX_RETRY_AFTER)
}

/// Sends an HTTP provider request with bounded retry on transient `429` / `5xx` responses or
/// pre-response transport errors, strictly BEFORE any response body or streamed delta is read.
///
/// Honors `cancel`, `Retry-After` headers (capped at 2s), deterministic bounded backoff with small
/// jitter (`200ms`, `500ms`), and the overall per-round `deadline`.
pub(crate) async fn send_with_transient_retry<F>(
    mut make_request: F,
    timeout: Duration,
    deadline: tokio::time::Instant,
    cancel: &CancellationToken,
    provider: &str,
) -> Result<reqwest::Response, BrainError>
where
    F: FnMut() -> reqwest::RequestBuilder,
{
    for attempt in 0..=MAX_TRANSIENT_RETRIES {
        if cancel.is_cancelled() {
            return Err(BrainError::Cancelled);
        }
        if tokio::time::Instant::now() >= deadline {
            return Err(BrainError::Timeout(timeout.as_secs()));
        }

        let send_res = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(BrainError::Cancelled),
            res = tokio::time::timeout_at(deadline, make_request().send()) => res,
        };

        match send_res {
            Ok(Ok(resp)) => {
                if is_retryable_http_status(resp.status()) && attempt < MAX_TRANSIENT_RETRIES {
                    let retry_after = parse_retry_after_header(resp.headers());
                    let delay = compute_retry_delay(attempt, retry_after);
                    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
                    if remaining.is_zero() || delay >= remaining {
                        return Ok(resp);
                    }
                    warn!(
                        provider,
                        status = resp.status().as_u16(),
                        attempt = attempt + 1,
                        delay_ms = delay.as_millis() as u64,
                        "transient provider HTTP status; retrying before response body"
                    );
                    drop(resp);
                    tokio::select! {
                        biased;
                        _ = cancel.cancelled() => return Err(BrainError::Cancelled),
                        _ = tokio::time::sleep(delay) => {}
                    }
                    continue;
                }
                return Ok(resp);
            }
            Ok(Err(err)) => {
                if is_retryable_transport_error(&err) && attempt < MAX_TRANSIENT_RETRIES {
                    let delay = compute_retry_delay(attempt, None);
                    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
                    if remaining.is_zero() || delay >= remaining {
                        return Err(BrainError::Transport(sanitize_reqwest_error(
                            &err, provider,
                        )));
                    }
                    warn!(
                        provider,
                        attempt = attempt + 1,
                        delay_ms = delay.as_millis() as u64,
                        error = %sanitize_reqwest_error(&err, provider),
                        "transient provider transport failure before response; retrying"
                    );
                    tokio::select! {
                        biased;
                        _ = cancel.cancelled() => return Err(BrainError::Cancelled),
                        _ = tokio::time::sleep(delay) => {}
                    }
                    continue;
                }
                return Err(BrainError::Transport(sanitize_reqwest_error(
                    &err, provider,
                )));
            }
            Err(_) => {
                return Err(BrainError::Timeout(timeout.as_secs()));
            }
        }
    }

    Err(BrainError::Timeout(timeout.as_secs()))
}

/// Provider-agnostic LLM backend trait implemented by Gemini and future cloud/local providers.
#[async_trait]
pub trait BrainProvider: Send + Sync {
    /// Static provider identifier (e.g. `"gemini"`, `"anthropic"`, `"openai"`, `"ollama"`).
    fn provider_id(&self) -> &'static str;

    /// Origin displayed before an explicit disclosure. Never includes credentials,
    /// URL paths, query parameters or fragments. Unknown destinations fail closed.
    fn endpoint_origin(&self) -> Option<String> {
        None
    }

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
    ) -> Result<BrainRoundOutput, BrainError>;

    /// Executes a single-shot non-streaming text generation call.
    async fn generate_text(
        &self,
        prompt: &str,
        system_prompt: Option<&str>,
        max_output_tokens: Option<u32>,
        cancel: &CancellationToken,
    ) -> Result<BrainTextOutput, BrainError>;

    /// Executes a single-shot structured JSON generation call.
    async fn generate_json(
        &self,
        req: &BrainJsonRequest,
        cancel: &CancellationToken,
    ) -> Result<BrainJsonOutput, BrainError>;

    /// Executes a multimodal image inspection call (e.g. `screen_inspect`).
    async fn describe_image(
        &self,
        req: &BrainVisionRequest,
        cancel: &CancellationToken,
    ) -> Result<BrainVisionOutput, BrainError>;

    /// Executes a native grounded web search call (e.g. `web_search`).
    async fn web_search(
        &self,
        req: &BrainWebSearchRequest,
        cancel: &CancellationToken,
    ) -> Result<BrainWebSearchOutput, BrainError>;

    /// Validates the configured model identifier against the provider API.
    async fn validate_model(&self) -> Result<ModelInfo, BrainError>;
}

/// Builds the active [`BrainProvider`] and [`BrainOrchestrator`] from Orca's unified [`Config`].
///
/// Selects the concrete provider based on `cfg.effective_brain_provider()` (`gemini`, `anthropic`,
/// `openai`, or `openai_compatible`), overlaying `[brain]` settings cleanly over legacy `[gemini]`
/// defaults so existing configs keep working with zero changes.
pub fn build_brain_from_config(
    cfg: &Config,
) -> Result<(Arc<dyn BrainProvider>, Arc<BrainOrchestrator>), BrainError> {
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

/// Builds the active [`BrainProvider`] and [`BrainOrchestrator`] respecting `[runtime].mode`.
///
/// - [`RuntimeMode::Local`]: enforces hard zero-cloud isolation by constructing ONLY a strictly
///   loopback [`OpenAiCompatProvider`] targeting `cfg.runtime.local_base_url` and
///   `cfg.runtime.local_model` with zero cloud API keys and `vision = false` /
///   `native_web_search = false`. Refuses any non-loopback `local_base_url` fail-closed.
/// - [`RuntimeMode::Hybrid`] / [`RuntimeMode::Cloud`]: delegates to [`build_brain_from_config`],
///   keeping `Cloud` mode cleanly functional via the active brain until live-audio transport plugs
///   into `cfg.runtime.mode == RuntimeMode::Cloud`.
pub fn build_brain_for_runtime_mode(
    cfg: &Config,
) -> Result<(Arc<dyn BrainProvider>, Arc<BrainOrchestrator>), BrainError> {
    if cfg.runtime.mode == RuntimeMode::Local {
        let local_base_url = validate_strict_loopback_base_url(
            &cfg.runtime.local_base_url,
            "runtime.local_base_url",
        )?;
        let defaults = OpenAiCompatConfig::default();
        let provider: Arc<dyn BrainProvider> = Arc::new(
            OpenAiCompatProvider::new(OpenAiCompatConfig {
                api_key: None,
                model: cfg.runtime.local_model.trim().to_string(),
                api_base_url: local_base_url,
                timeout_secs: cfg.effective_brain_timeout_secs(),
                max_output_tokens: cfg
                    .brain
                    .max_output_tokens
                    .unwrap_or(defaults.max_output_tokens),
                vision: false,
            })?
            .with_local_fast_answers(cfg.runtime.local_fast_answers),
        );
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
        return Ok((provider, orchestrator));
    }

    build_brain_from_config(cfg)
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
            Err(BrainError::ClientInit(_))
        ));
    }

    #[test]
    fn extract_api_error_message_handles_json_plain_empty_and_truncation() {
        assert_eq!(
            extract_api_error_message(r#"{"error":{"message":"Quota exceeded"}}"#),
            "Quota exceeded"
        );
        assert_eq!(
            extract_api_error_message(r#"{"message":"Top-level failure"}"#),
            "Top-level failure"
        );
        assert_eq!(extract_api_error_message("   \n\t "), "empty error body");
        let huge = "x".repeat(MAX_API_ERROR_BODY_BYTES + 200);
        assert_eq!(
            extract_api_error_message(&huge).len(),
            MAX_API_ERROR_BODY_BYTES
        );
    }

    #[tokio::test]
    async fn read_bounded_response_text_rejects_oversized_content_length_and_chunked_bodies() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            for mode in 0..3 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut req_buf = [0u8; 1024];
                let _ = sock.read(&mut req_buf).await;
                let resp = match mode {
                    0 => b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello"
                        .to_vec(),
                    1 => b"HTTP/1.1 200 OK\r\nContent-Length: 4096\r\nConnection: close\r\n\r\n"
                        .to_vec(),
                    _ => {
                        let chunk_data = "a".repeat(2048);
                        format!(
                            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
                            chunk_data.len(),
                            chunk_data
                        )
                        .into_bytes()
                    }
                };
                let _ = sock.write_all(&resp).await;
                let _ = sock.shutdown().await;
            }
        });

        let url = format!("http://{addr}/test");
        let client = build_provider_http_client(&url, "orca/test").unwrap();
        let cancel = CancellationToken::new();

        // 0: normal small body succeeds.
        let r0 = client.get(&url).send().await.unwrap();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let text = read_bounded_response_text(r0, 1024, deadline, &cancel, "test")
            .await
            .unwrap();
        assert_eq!(text, "hello");

        // 1: oversized Content-Length rejected immediately before reading body.
        let r1 = client.get(&url).send().await.unwrap();
        let err1 = read_bounded_response_text(r1, 1024, deadline, &cancel, "test")
            .await
            .unwrap_err();
        assert!(matches!(err1, BrainError::Parse(ref m) if m.contains("exceeds maximum size")));

        // 2: oversized chunked stream rejected cleanly without OOM.
        let r2 = client.get(&url).send().await.unwrap();
        let err2 = read_bounded_response_text(r2, 1024, deadline, &cancel, "test")
            .await
            .unwrap_err();
        assert!(matches!(err2, BrainError::Parse(ref m) if m.contains("exceeds maximum size")));
    }

    #[tokio::test]
    async fn send_with_transient_retry_retries_429_and_not_400_and_honors_cancel() {
        use std::sync::atomic::AtomicUsize;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        // 1. 429 -> 200 succeeds cleanly after 2 requests.
        let hits_429 = Arc::new(AtomicUsize::new(0));
        let hits_429_srv = Arc::clone(&hits_429);
        let listener1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr1 = listener1.local_addr().unwrap();
        tokio::spawn(async move {
            for _ in 0..2 {
                let Ok((mut sock, _)) = listener1.accept().await else {
                    break;
                };
                let mut req_buf = [0u8; 1024];
                let _ = sock.read(&mut req_buf).await;
                let n = hits_429_srv.fetch_add(1, Ordering::SeqCst);
                let resp = if n == 0 {
                    b"HTTP/1.1 429 Too Many Requests\r\nRetry-After: 0\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy".to_vec()
                } else {
                    b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok".to_vec()
                };
                let _ = sock.write_all(&resp).await;
                let _ = sock.shutdown().await;
            }
        });

        let url1 = format!("http://{addr1}/retry");
        let client1 = build_provider_http_client(&url1, "orca/test").unwrap();
        let cancel = CancellationToken::new();
        let timeout = Duration::from_secs(5);
        let deadline = tokio::time::Instant::now() + timeout;
        let resp = send_with_transient_retry(
            || client1.get(&url1),
            timeout,
            deadline,
            &cancel,
            "test-provider",
        )
        .await
        .unwrap();
        assert_eq!(resp.status().as_u16(), 200);
        assert_eq!(hits_429.load(Ordering::SeqCst), 2);

        // 2. HTTP 400 fails immediately with exactly 1 request (zero retries).
        let hits_400 = Arc::new(AtomicUsize::new(0));
        let hits_400_srv = Arc::clone(&hits_400);
        let listener2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr2 = listener2.local_addr().unwrap();
        tokio::spawn(async move {
            let Ok((mut sock, _)) = listener2.accept().await else {
                return;
            };
            let mut req_buf = [0u8; 1024];
            let _ = sock.read(&mut req_buf).await;
            hits_400_srv.fetch_add(1, Ordering::SeqCst);
            let _ = sock
                .write_all(
                    b"HTTP/1.1 400 Bad Request\r\nContent-Length: 3\r\nConnection: close\r\n\r\nbad",
                )
                .await;
            let _ = sock.shutdown().await;
        });

        let url2 = format!("http://{addr2}/bad");
        let client2 = build_provider_http_client(&url2, "orca/test").unwrap();
        let resp400 = send_with_transient_retry(
            || client2.get(&url2),
            timeout,
            tokio::time::Instant::now() + timeout,
            &cancel,
            "test-provider",
        )
        .await
        .unwrap();
        assert_eq!(resp400.status().as_u16(), 400);
        assert_eq!(hits_400.load(Ordering::SeqCst), 1);

        // 3. Cancellation during Retry-After backoff aborts immediately.
        let listener3 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr3 = listener3.local_addr().unwrap();
        tokio::spawn(async move {
            let Ok((mut sock, _)) = listener3.accept().await else {
                return;
            };
            let mut req_buf = [0u8; 1024];
            let _ = sock.read(&mut req_buf).await;
            let _ = sock
                .write_all(
                    b"HTTP/1.1 429 Too Many Requests\r\nRetry-After: 60\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .await;
            let _ = sock.shutdown().await;
        });

        let url3 = format!("http://{addr3}/cancel");
        let client3 = build_provider_http_client(&url3, "orca/test").unwrap();
        let cancel3 = CancellationToken::new();
        let cancel_trigger = cancel3.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(40)).await;
            cancel_trigger.cancel();
        });
        let started = std::time::Instant::now();
        let err3 = send_with_transient_retry(
            || client3.get(&url3),
            Duration::from_secs(10),
            tokio::time::Instant::now() + Duration::from_secs(10),
            &cancel3,
            "test-provider",
        )
        .await
        .unwrap_err();
        assert!(matches!(err3, BrainError::Cancelled));
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "retry sleep must abort promptly on cancel"
        );
    }

    #[test]
    fn build_brain_for_runtime_mode_enforces_strict_loopback_in_local_mode() {
        // 1. Even with cloud Anthropic configured in [brain], Local mode builds ONLY loopback OpenAiCompatProvider.
        let mut cfg = Config::default();
        cfg.brain.provider = Some(BrainProviderKind::Anthropic);
        cfg.brain.model = Some("claude-sonnet-5-5".to_string());
        cfg.brain.api_key = Some("sk-ant-do-not-use-in-local".to_string());
        cfg.runtime.mode = RuntimeMode::Local;
        cfg.runtime.local_base_url = "http://127.0.0.1:11434/v1/".to_string();
        cfg.runtime.local_model = "ollama/qwen3:8b".to_string();

        let (provider, orch) = build_brain_for_runtime_mode(&cfg).unwrap();
        assert_eq!(provider.provider_id(), "openai_compatible");
        assert_eq!(provider.model_id(), "ollama/qwen3:8b");
        assert_eq!(orch.model_id(), "ollama/qwen3:8b");
        assert!(provider.is_configured());
        assert!(provider.capabilities().is_local);
        assert!(!provider.capabilities().native_web_search);
        assert!(!provider.capabilities().vision);

        // Loopback IPv6 & localhost are accepted.
        for ok_url in [
            "http://127.0.0.1:11434/v1",
            "http://[::1]:11434/v1",
            "http://localhost:11434/v1",
            "https://127.0.0.1:8443/v1",
        ] {
            let mut ok_cfg = cfg.clone();
            ok_cfg.runtime.local_base_url = ok_url.to_string();
            let (p, _) = build_brain_for_runtime_mode(&ok_cfg)
                .unwrap_or_else(|e| panic!("expected loopback URL '{ok_url}' to succeed: {e}"));
            assert!(p.capabilities().is_local);
        }

        // 2. Non-loopback or unsafe URLs MUST be rejected fail-closed in Local mode!
        for bad_url in [
            "https://evil.example/v1",
            "http://evil.example/v1",
            "https://api.openai.com/v1",
            "http://0.0.0.0:11434/v1",
            "http://192.168.1.10:11434/v1",
            "http://169.254.169.254/latest",
            "http://localhost.evil.example/v1",
            "http://user:pass@127.0.0.1:11434/v1",
            "http://127.0.0.1:11434/v1?x=1",
            "http://127.0.0.1:11434/v1#frag",
            "file:///etc/passwd",
            "",
        ] {
            let mut bad_cfg = cfg.clone();
            bad_cfg.runtime.local_base_url = bad_url.to_string();
            assert!(
                matches!(
                    build_brain_for_runtime_mode(&bad_cfg),
                    Err(BrainError::ClientInit(_))
                ),
                "Local mode MUST reject non-loopback/unsafe URL '{bad_url}'"
            );
        }

        // 3. Hybrid and Cloud modes use the configured [brain] provider cleanly.
        cfg.runtime.mode = RuntimeMode::Hybrid;
        let (hybrid_provider, _) = build_brain_for_runtime_mode(&cfg).unwrap();
        assert_eq!(hybrid_provider.provider_id(), "anthropic");
        assert_eq!(hybrid_provider.model_id(), "claude-sonnet-5-5");

        cfg.runtime.mode = RuntimeMode::Cloud;
        let (cloud_provider, _) = build_brain_for_runtime_mode(&cfg).unwrap();
        assert_eq!(cloud_provider.provider_id(), "anthropic");
        assert_eq!(cloud_provider.model_id(), "claude-sonnet-5-5");
    }
}
