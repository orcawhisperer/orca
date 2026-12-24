//! Anthropic Messages API (`/v1/messages`, `/v1/models/{model}`) backend implementing
//! [`crate::brain::BrainProvider`] for Claude 5.5 (`claude-haiku-5-5`, `claude-sonnet-5-5`,
//! `claude-opus-5-5`, and any valid `claude-*` model identifier).

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use futures_util::StreamExt;
use reqwest::header::{HeaderName, HeaderValue, CONTENT_TYPE};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::warn;

use crate::brain::orchestrator::{truncate_str, SseParser};
use crate::brain::types::{
    BrainCapabilities, BrainError, BrainJsonOutput, BrainJsonRequest, BrainRoundMessage,
    BrainRoundOutput, BrainRoundRequest, BrainStopReason, BrainTextOutput, BrainToolCall,
    BrainToolDeclaration, BrainUsage, BrainVisionOutput, BrainVisionRequest, BrainWebSearchOutput,
    BrainWebSearchRequest, BrainWebSource, CachingMode, ModelInfo,
};
use crate::brain::{
    build_provider_http_client, extract_api_error_message, read_bounded_response_text,
    sanitize_reqwest_error, send_with_transient_retry, validate_provider_base_url, BrainProvider,
    MAX_HTTP_RESPONSE_BYTES,
};
use crate::codec::encode_base64;
use crate::types::validate_anthropic_effort_for_model;

const API_KEY_HEADER: HeaderName = HeaderName::from_static("x-api-key");
const ANTHROPIC_VERSION_HEADER: HeaderName = HeaderName::from_static("anthropic-version");
const ANTHROPIC_WORKSPACE_ID_HEADER: HeaderName = HeaderName::from_static("anthropic-workspace-id");
const ANTHROPIC_VERSION: &str = "2026-10-21";
const MAX_ERROR_BODY_BYTES: usize = 512;
const MAX_MODEL_ID_LEN: usize = 128;
const MAX_WORKSPACE_ID_LEN: usize = 256;

/// Default Claude 5.5 model identifier for low-latency voice turns.
pub const DEFAULT_ANTHROPIC_MODEL: &str = "claude-haiku-5-5";
/// Default Anthropic Messages API base URL.
pub const DEFAULT_ANTHROPIC_BASE_URL: &str = "https://api.anthropic.com";

/// Configuration for [`AnthropicProvider`].
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AnthropicConfig {
    /// Anthropic API key (env `ANTHROPIC_API_KEY` or configured key; NEVER logged).
    pub api_key: Option<String>,
    /// Validated `claude-*` model identifier (default: `"claude-haiku-5-5"`).
    pub model: String,
    /// Anthropic API base URL (default: `"https://api.anthropic.com"`).
    pub api_base_url: String,
    /// Optional explicit Anthropic workspace ID sent via `anthropic-workspace-id`.
    /// Strongly prefer a workspace-scoped Anthropic API key (least privilege; requires no
    /// workspace header) rather than an organization-level key.
    pub workspace_id: Option<String>,
    /// Optional explicit reasoning effort placed inside `output_config.effort`
    /// (`"low"`, `"medium"`, `"high"`, `"xhigh"`, `"max"`). Haiku/Sonnet support `"low"`,
    /// `"medium"`, or `"high"`; Opus supports all 5 and defaults to `"low"` when unset.
    pub effort: Option<String>,
    /// Per-request HTTP timeout in seconds (default: `30`).
    pub timeout_secs: u64,
    /// Default maximum output tokens per Messages API call (default: `1024`).
    pub max_output_tokens: u32,
}

impl Default for AnthropicConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            model: DEFAULT_ANTHROPIC_MODEL.to_string(),
            api_base_url: DEFAULT_ANTHROPIC_BASE_URL.to_string(),
            workspace_id: None,
            effort: None,
            timeout_secs: 30,
            max_output_tokens: 1024,
        }
    }
}

/// Custom `Debug` ensures `api_key` can never leak into logs or panic output.
impl fmt::Debug for AnthropicConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnthropicConfig")
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("model", &self.model)
            .field("api_base_url", &self.api_base_url)
            .field("workspace_id", &self.workspace_id)
            .field("effort", &self.effort)
            .field("timeout_secs", &self.timeout_secs)
            .field("max_output_tokens", &self.max_output_tokens)
            .finish()
    }
}

/// Model-specific thinking and `output_config.effort` policy for Claude 5.5+.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ClaudeModelPolicy {
    thinking: Option<Value>,
    effort: Option<String>,
    telemetry_label: Option<String>,
}

impl ClaudeModelPolicy {
    fn for_model(model_id: &str, configured_effort: Option<&str>) -> Self {
        let lower = model_id.to_ascii_lowercase();
        let explicit_effort = configured_effort
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());

        if lower.starts_with("claude-haiku-") {
            Self {
                thinking: Some(json!({ "type": "disabled" })),
                effort: explicit_effort,
                telemetry_label: Some("disabled".to_string()),
            }
        } else if lower.starts_with("claude-sonnet-") {
            let label = match &explicit_effort {
                Some(eff) => format!("between_tools:{eff}"),
                None => "between_tools".to_string(),
            };
            Self {
                thinking: Some(json!({ "type": "between_tools" })),
                effort: explicit_effort,
                telemetry_label: Some(label),
            }
        } else if lower.starts_with("claude-opus-") {
            // Opus 5.5 cannot disable thinking; effort ALWAYS lives inside `output_config.effort`.
            let eff = explicit_effort.unwrap_or_else(|| "low".to_string());
            let label = format!("adaptive:{eff}");
            Self {
                thinking: Some(json!({ "type": "adaptive", "display": "summarized" })),
                effort: Some(eff),
                telemetry_label: Some(label),
            }
        } else {
            // Forward-compatible handling for any other validated `claude-*` model ID.
            let label = explicit_effort.as_ref().map(|eff| format!("effort:{eff}"));
            Self {
                thinking: None,
                effort: explicit_effort,
                telemetry_label: label,
            }
        }
    }
}

/// Persistent HTTP/2 Anthropic Messages API provider implementing [`BrainProvider`].
pub struct AnthropicProvider {
    http: reqwest::Client,
    config: AnthropicConfig,
    normalized_model: String,
    api_base_url: String,
    workspace_id: Option<String>,
    workspace_id_header: Option<HeaderValue>,
}

impl fmt::Debug for AnthropicProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnthropicProvider")
            .field("config", &self.config) // AnthropicConfig::Debug redacts api_key
            .field("normalized_model", &self.normalized_model)
            .field("api_base_url", &self.api_base_url)
            .field("workspace_id", &self.workspace_id)
            .finish()
    }
}

impl AnthropicProvider {
    /// Builds a persistent Anthropic Messages API provider with hardened HTTP transport
    /// (`redirect::Policy::none()`, non-loopback HTTPS enforcement, HTTP/2 keep-alive).
    ///
    /// Succeeds even if `config.api_key` is `None` so `orcad` can boot in Tier-0-only mode;
    /// calling network methods without a key returns `BrainError::MissingApiKey`.
    pub fn new(mut config: AnthropicConfig) -> Result<Self, BrainError> {
        let normalized_model = validate_anthropic_model_id(&config.model)?;
        let normalized_effort =
            validate_anthropic_effort_for_model(&normalized_model, config.effort.as_deref())
                .map_err(BrainError::ClientInit)?;
        config.effort = normalized_effort;
        let api_base_url = validate_provider_base_url(&config.api_base_url, "anthropic")?;
        let (workspace_id, workspace_id_header) = match config
            .workspace_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(ws) => {
                let header = parse_workspace_id_header(ws)?;
                (Some(ws.to_string()), Some(header))
            }
            None => (None, None),
        };
        let http = build_provider_http_client(&api_base_url, "orca/0.1")?;

        Ok(Self {
            http,
            config,
            normalized_model,
            api_base_url,
            workspace_id,
            workspace_id_header,
        })
    }

    fn api_key_header(&self) -> Result<HeaderValue, BrainError> {
        let key = self
            .config
            .api_key
            .as_deref()
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .ok_or(BrainError::MissingApiKey)?;
        let mut header = HeaderValue::from_str(key).map_err(|_| BrainError::InvalidApiKeyFormat)?;
        header.set_sensitive(true);
        Ok(header)
    }

    fn request_timeout(&self) -> Duration {
        Duration::from_secs(self.config.timeout_secs.max(1))
    }

    fn messages_endpoint_url(&self) -> String {
        format!("{}/v1/messages", self.api_base_url)
    }

    fn model_endpoint_url(&self, model_id: &str) -> String {
        format!("{}/v1/models/{}", self.api_base_url, model_id)
    }

    async fn post_messages(
        &self,
        api_key: &HeaderValue,
        payload: &Value,
        deadline: tokio::time::Instant,
        cancel: &CancellationToken,
    ) -> Result<reqwest::Response, BrainError> {
        let url = self.messages_endpoint_url();
        let timeout = self.request_timeout();

        send_with_transient_retry(
            || {
                let mut req_builder = self
                    .http
                    .post(&url)
                    .header(API_KEY_HEADER, api_key.clone())
                    .header(ANTHROPIC_VERSION_HEADER, ANTHROPIC_VERSION)
                    .header(CONTENT_TYPE, "application/json");
                if let Some(ref ws) = self.workspace_id_header {
                    req_builder = req_builder.header(ANTHROPIC_WORKSPACE_ID_HEADER, ws.clone());
                }
                req_builder.json(payload)
            },
            timeout,
            deadline,
            cancel,
            "anthropic-api",
        )
        .await
    }

    fn effective_max_tokens(&self, override_tokens: Option<u32>) -> u32 {
        override_tokens
            .unwrap_or(self.config.max_output_tokens)
            .max(1)
    }

    fn build_base_payload(
        &self,
        model_id: &str,
        system_prompt: Option<&str>,
        messages: Vec<Value>,
        max_tokens: u32,
        stream: bool,
        json_schema: Option<&Value>,
    ) -> (Map<String, Value>, ClaudeModelPolicy) {
        let policy = ClaudeModelPolicy::for_model(model_id, self.config.effort.as_deref());
        let mut body = Map::new();
        body.insert("model".to_string(), Value::String(model_id.to_string()));
        body.insert("max_tokens".to_string(), json!(max_tokens));

        if let Some(sys) = system_prompt.map(str::trim).filter(|s| !s.is_empty()) {
            body.insert(
                "system".to_string(),
                json!([{
                    "type": "text",
                    "text": sys,
                    "cache_control": { "type": "ephemeral" }
                }]),
            );
        }

        body.insert("messages".to_string(), Value::Array(messages));

        if let Some(ref thinking) = policy.thinking {
            body.insert("thinking".to_string(), thinking.clone());
        }

        let mut output_config = Map::new();
        if let Some(ref effort) = policy.effort {
            output_config.insert("effort".to_string(), Value::String(effort.clone()));
        }
        if let Some(schema) = json_schema {
            output_config.insert(
                "format".to_string(),
                json!({
                    "type": "json_schema",
                    "schema": normalize_claude_json_schema(schema),
                }),
            );
        }
        if !output_config.is_empty() {
            body.insert("output_config".to_string(), Value::Object(output_config));
        }

        if stream {
            body.insert("stream".to_string(), Value::Bool(true));
        }

        // ADK Claude Rule: NEVER emit `temperature`, `top_p`, or `top_k`.
        (body, policy)
    }

    async fn send_non_streaming_messages(
        &self,
        api_key: &HeaderValue,
        payload: &Value,
        cancel: &CancellationToken,
    ) -> Result<Value, BrainError> {
        let timeout = self.request_timeout();
        let deadline = tokio::time::Instant::now() + timeout;
        let resp = self
            .post_messages(api_key, payload, deadline, cancel)
            .await?;
        let status = resp.status();
        let resp_body = read_bounded_response_text(
            resp,
            MAX_HTTP_RESPONSE_BYTES,
            deadline,
            cancel,
            "anthropic-api",
        )
        .await
        .map_err(|e| match e {
            BrainError::Timeout(_) => BrainError::Timeout(timeout.as_secs()),
            other => other,
        })?;

        if status.is_success() {
            return serde_json::from_str(&resp_body).map_err(|e| {
                BrainError::Parse(format!("invalid Anthropic /v1/messages JSON: {e}"))
            });
        }

        Err(handle_anthropic_api_error(status.as_u16(), &resp_body))
    }
}

#[async_trait]
impl BrainProvider for AnthropicProvider {
    fn provider_id(&self) -> &'static str {
        "anthropic"
    }

    fn endpoint_origin(&self) -> Option<String> {
        Some(
            url::Url::parse(&self.api_base_url)
                .ok()?
                .origin()
                .ascii_serialization(),
        )
    }

    fn model_id(&self) -> &str {
        &self.normalized_model
    }

    fn capabilities(&self) -> BrainCapabilities {
        BrainCapabilities {
            vision: true,
            native_web_search: true,
            structured_json: true,
            tool_calling: true,
            is_local: false,
        }
    }

    fn caching_mode(&self) -> CachingMode {
        CachingMode::ExplicitSystemPrefix
    }

    fn is_configured(&self) -> bool {
        self.config
            .api_key
            .as_deref()
            .is_some_and(|k| !k.trim().is_empty())
    }

    async fn current_thinking_level(&self) -> Option<String> {
        ClaudeModelPolicy::for_model(&self.normalized_model, self.config.effort.as_deref())
            .telemetry_label
    }

    async fn stream_round(
        &self,
        req: &BrainRoundRequest,
        text_delta_tx: Option<mpsc::UnboundedSender<String>>,
        cancel: &CancellationToken,
    ) -> Result<BrainRoundOutput, BrainError> {
        let api_key = self.api_key_header()?;
        let messages = round_messages_to_anthropic_messages(&req.messages)?;
        let (mut body, policy) = self.build_base_payload(
            &self.normalized_model,
            Some(&req.system_prompt),
            messages,
            self.effective_max_tokens(None),
            true,
            None,
        );

        if let Some(tools_json) = tool_decls_to_anthropic_tools(&req.tools) {
            body.insert("tools".to_string(), tools_json);
        }

        let payload = Value::Object(body);
        let timeout = self.request_timeout();
        let deadline = tokio::time::Instant::now() + timeout;
        let resp = match self
            .post_messages(&api_key, &payload, deadline, cancel)
            .await
        {
            Ok(r) => r,
            Err(BrainError::Cancelled) => {
                return Ok(BrainRoundOutput::cancelled(policy.telemetry_label));
            }
            Err(e) => return Err(e),
        };

        let status = resp.status();
        if !status.is_success() {
            let err_body = match read_bounded_response_text(
                resp,
                MAX_HTTP_RESPONSE_BYTES,
                deadline,
                cancel,
                "anthropic-api",
            )
            .await
            {
                Ok(b) => b,
                Err(BrainError::Cancelled) => {
                    return Ok(BrainRoundOutput::cancelled(policy.telemetry_label));
                }
                Err(BrainError::Timeout(_)) => {
                    return Err(BrainError::Timeout(timeout.as_secs()));
                }
                Err(e) => return Err(e),
            };
            return Err(handle_anthropic_api_error(status.as_u16(), &err_body));
        }

        let mut byte_stream = resp.bytes_stream();
        let mut sse = SseParser::new();
        let mut state = AnthropicStreamState::default();
        let mut cancelled = false;

        loop {
            let next_chunk = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    cancelled = true;
                    break;
                }
                chunk = tokio::time::timeout_at(deadline, byte_stream.next()) => {
                    match chunk {
                        Ok(opt) => opt,
                        Err(_) => return Err(BrainError::Timeout(timeout.as_secs())),
                    }
                }
            };

            let Some(chunk_res) = next_chunk else {
                break;
            };

            let bytes = chunk_res
                .map_err(|e| BrainError::Transport(sanitize_reqwest_error(&e, "anthropic-api")))?;
            for data in sse.try_push_bytes(&bytes)? {
                state.apply_event(&data, text_delta_tx.as_ref())?;
            }
        }

        if !cancelled {
            for data in sse.finish() {
                state.apply_event(&data, text_delta_tx.as_ref())?;
            }
        }

        state.finalize(policy.telemetry_label, cancelled)
    }

    async fn generate_text(
        &self,
        prompt: &str,
        system_prompt: Option<&str>,
        max_output_tokens: Option<u32>,
        cancel: &CancellationToken,
    ) -> Result<BrainTextOutput, BrainError> {
        let api_key = self.api_key_header()?;
        if cancel.is_cancelled() {
            return Err(BrainError::Cancelled);
        }

        let messages = round_messages_to_anthropic_messages(&[BrainRoundMessage::User {
            text: prompt.to_string(),
        }])?;
        let (body, policy) = self.build_base_payload(
            &self.normalized_model,
            system_prompt,
            messages,
            self.effective_max_tokens(max_output_tokens),
            false,
            None,
        );
        let resp_json = self
            .send_non_streaming_messages(&api_key, &Value::Object(body), cancel)
            .await?;

        let parsed = parse_anthropic_message_response(&resp_json)?;
        if parsed.text.trim().is_empty()
            && !matches!(
                parsed.stop_reason,
                BrainStopReason::Refusal | BrainStopReason::ContextWindowExceeded
            )
        {
            return Err(BrainError::Parse(
                "Anthropic returned an empty response".to_string(),
            ));
        }

        Ok(BrainTextOutput {
            text: parsed.text,
            usage: parsed.usage,
            thinking_label: policy.telemetry_label,
            stop_reason: parsed.stop_reason,
        })
    }

    async fn generate_json(
        &self,
        req: &BrainJsonRequest,
        cancel: &CancellationToken,
    ) -> Result<BrainJsonOutput, BrainError> {
        let api_key = self.api_key_header()?;
        if cancel.is_cancelled() {
            return Err(BrainError::Cancelled);
        }

        let messages = round_messages_to_anthropic_messages(&[BrainRoundMessage::User {
            text: req.prompt.clone(),
        }])?;
        let (body, policy) = self.build_base_payload(
            &self.normalized_model,
            Some(&req.system_prompt),
            messages,
            self.effective_max_tokens(req.max_output_tokens),
            false,
            req.json_schema.as_ref(),
        );
        // ADK Claude Rule 7: tool-free structured JSON output; NEVER send tools or sampling params.
        let resp_json = self
            .send_non_streaming_messages(&api_key, &Value::Object(body), cancel)
            .await?;

        let parsed = parse_anthropic_message_response(&resp_json)?;
        if parsed.text.trim().is_empty() {
            return Err(BrainError::Parse(
                "Anthropic returned an empty response".to_string(),
            ));
        }

        Ok(BrainJsonOutput {
            raw_json: parsed.text,
            usage: parsed.usage,
            thinking_label: policy.telemetry_label,
        })
    }

    async fn describe_image(
        &self,
        req: &BrainVisionRequest,
        cancel: &CancellationToken,
    ) -> Result<BrainVisionOutput, BrainError> {
        let api_key = self.api_key_header()?;
        if cancel.is_cancelled() {
            return Err(BrainError::Cancelled);
        }

        let model_id = match req.model_override.as_deref() {
            Some(m) => {
                let validated = validate_anthropic_model_id(m)?;
                validate_anthropic_effort_for_model(&validated, self.config.effort.as_deref())
                    .map_err(BrainError::ClientInit)?;
                validated
            }
            None => self.normalized_model.clone(),
        };
        let b64 = encode_base64(&req.image_bytes);
        let mut content_blocks = vec![json!({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": req.mime_type,
                "data": b64,
            }
        })];
        if !req.prompt.is_empty() {
            content_blocks.push(json!({
                "type": "text",
                "text": req.prompt,
            }));
        }

        let messages = vec![json!({
            "role": "user",
            "content": content_blocks,
        })];
        let (body, _policy) = self.build_base_payload(
            &model_id,
            Some(&req.system_prompt),
            messages,
            self.effective_max_tokens(req.max_output_tokens),
            false,
            None,
        );
        let resp_json = self
            .send_non_streaming_messages(&api_key, &Value::Object(body), cancel)
            .await?;

        let parsed = parse_anthropic_message_response(&resp_json)?;
        let trimmed = parsed.text.trim().to_string();
        if trimmed.is_empty() {
            return Err(BrainError::Parse(
                "Anthropic returned an empty response".to_string(),
            ));
        }

        Ok(BrainVisionOutput {
            text: trimmed,
            model_id,
            usage: parsed.usage,
        })
    }

    async fn web_search(
        &self,
        req: &BrainWebSearchRequest,
        cancel: &CancellationToken,
    ) -> Result<BrainWebSearchOutput, BrainError> {
        let api_key = self.api_key_header()?;
        if cancel.is_cancelled() {
            return Err(BrainError::Cancelled);
        }

        let model_id = match req.model_override.as_deref() {
            Some(m) => {
                let validated = validate_anthropic_model_id(m)?;
                validate_anthropic_effort_for_model(&validated, self.config.effort.as_deref())
                    .map_err(BrainError::ClientInit)?;
                validated
            }
            None => self.normalized_model.clone(),
        };
        let messages = round_messages_to_anthropic_messages(&[BrainRoundMessage::User {
            text: req.query.clone(),
        }])?;
        let (mut body, _policy) = self.build_base_payload(
            &model_id,
            Some(&req.system_prompt),
            messages,
            self.effective_max_tokens(req.max_output_tokens),
            false,
            None,
        );
        body.insert(
            "tools".to_string(),
            json!([{
                "type": "web_search_20250305",
                "name": "web_search",
                "max_uses": 3
            }]),
        );

        let resp_json = self
            .send_non_streaming_messages(&api_key, &Value::Object(body), cancel)
            .await?;

        let parsed = parse_anthropic_message_response(&resp_json)?;
        let trimmed = parsed.text.trim().to_string();
        if trimmed.is_empty() {
            return Err(BrainError::Parse(
                "Anthropic returned an empty response".to_string(),
            ));
        }

        Ok(BrainWebSearchOutput {
            text: trimmed,
            sources: parsed.sources,
            model_id,
            usage: parsed.usage,
        })
    }

    async fn validate_model(&self) -> Result<ModelInfo, BrainError> {
        let api_key = self.api_key_header()?;
        let url = self.model_endpoint_url(&self.normalized_model);
        let timeout = self.request_timeout();
        let deadline = tokio::time::Instant::now() + timeout;
        let cancel = CancellationToken::new();

        let resp = send_with_transient_retry(
            || {
                let mut req_builder = self
                    .http
                    .get(&url)
                    .header(API_KEY_HEADER, api_key.clone())
                    .header(ANTHROPIC_VERSION_HEADER, ANTHROPIC_VERSION);
                if let Some(ref ws) = self.workspace_id_header {
                    req_builder = req_builder.header(ANTHROPIC_WORKSPACE_ID_HEADER, ws.clone());
                }
                req_builder
            },
            timeout,
            deadline,
            &cancel,
            "anthropic-api",
        )
        .await?;

        let status = resp.status();
        let body = read_bounded_response_text(
            resp,
            MAX_HTTP_RESPONSE_BYTES,
            deadline,
            &cancel,
            "anthropic-api",
        )
        .await
        .map_err(|e| match e {
            BrainError::Timeout(_) => BrainError::Timeout(timeout.as_secs()),
            other => other,
        })?;

        if status.as_u16() == 404 {
            return Err(BrainError::ModelNotFound {
                model: self.normalized_model.clone(),
                suggestions: "claude-haiku-5-5, claude-sonnet-5-5, claude-opus-5-5".to_string(),
            });
        }
        if !status.is_success() {
            return Err(handle_anthropic_api_error(status.as_u16(), &body));
        }

        let parsed: Value = serde_json::from_str(&body)
            .map_err(|e| BrainError::Parse(format!("invalid /v1/models payload: {e}")))?;
        let model_id = parsed
            .get("id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.normalized_model)
            .to_string();
        let display_name = parsed
            .get("display_name")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let input_token_limit = parsed.get("max_input_tokens").and_then(Value::as_i64);
        let output_token_limit = parsed.get("max_tokens").and_then(Value::as_i64);

        Ok(ModelInfo {
            name: format!("models/{model_id}"),
            model_id,
            display_name,
            supported_generation_methods: vec!["messages".to_string()],
            input_token_limit,
            output_token_limit,
        })
    }
}

/// Validates any `claude-*` model identifier (ADK Claude Rule 8):
/// starts with `"claude-"`, non-empty suffix, ASCII `[A-Za-z0-9._-]`, max 128 chars, no `..`.
pub fn validate_anthropic_model_id(raw: &str) -> Result<String, BrainError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(BrainError::InvalidModelName {
            model: raw.to_string(),
            reason: "model name cannot be empty".to_string(),
        });
    }
    if trimmed.len() > MAX_MODEL_ID_LEN {
        return Err(BrainError::InvalidModelName {
            model: raw.to_string(),
            reason: format!("model name exceeds {MAX_MODEL_ID_LEN} characters"),
        });
    }
    if !trimmed.starts_with("claude-") || trimmed.len() <= "claude-".len() {
        return Err(BrainError::InvalidModelName {
            model: raw.to_string(),
            reason: "Anthropic model name must start with 'claude-'".to_string(),
        });
    }
    if trimmed.contains("..") {
        return Err(BrainError::InvalidModelName {
            model: raw.to_string(),
            reason: "model name cannot contain '..'".to_string(),
        });
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '.' | '_'))
    {
        return Err(BrainError::InvalidModelName {
            model: raw.to_string(),
            reason: "model name contains invalid characters (allowed: ASCII alphanumeric, '-', '.', '_')"
                .to_string(),
        });
    }
    Ok(trimmed.to_string())
}

/// Converts provider-agnostic tool declarations into Anthropic `tools` JSON in fixed deterministic
/// order, preserving `{"type": "object", "properties": {}}` on zero-arg tools and tagging the
/// LAST tool declaration with `"cache_control": {"type": "ephemeral"}`.
fn tool_decls_to_anthropic_tools(decls: &[BrainToolDeclaration]) -> Option<Value> {
    if decls.is_empty() {
        return None;
    }

    let last_idx = decls.len() - 1;
    let tools: Vec<Value> = decls
        .iter()
        .enumerate()
        .map(|(idx, decl)| {
            let mut obj = Map::new();
            obj.insert("name".to_string(), Value::String(decl.name.clone()));
            obj.insert(
                "description".to_string(),
                Value::String(decl.description.clone()),
            );
            obj.insert(
                "input_schema".to_string(),
                normalize_anthropic_tool_input_schema(&decl.parameters),
            );
            if idx == last_idx {
                obj.insert("cache_control".to_string(), json!({ "type": "ephemeral" }));
            }
            Value::Object(obj)
        })
        .collect();

    Some(Value::Array(tools))
}

fn normalize_anthropic_tool_input_schema(schema: &Value) -> Value {
    let Some(obj) = schema.as_object() else {
        return json!({ "type": "object", "properties": {} });
    };

    let mut out = Map::new();
    for (k, v) in obj {
        match k.as_str() {
            "$schema" => {}
            "required" => {
                if let Some(arr) = v.as_array() {
                    if !arr.is_empty() {
                        out.insert(k.clone(), Value::Array(arr.clone()));
                    }
                }
            }
            _ => {
                out.insert(k.clone(), v.clone());
            }
        }
    }

    out.entry("type".to_string())
        .or_insert_with(|| Value::String("object".to_string()));
    if !out.get("properties").is_some_and(Value::is_object) {
        out.insert("properties".to_string(), Value::Object(Map::new()));
    }

    Value::Object(out)
}

/// Recursively normalizes a JSON Schema for Claude structured outputs (`output_config.format`):
/// guarantees `"additionalProperties": false` on every object node.
fn normalize_claude_json_schema(schema: &Value) -> Value {
    let Some(obj) = schema.as_object() else {
        return schema.clone();
    };

    let mut out = Map::new();
    for (k, v) in obj {
        match k.as_str() {
            "$schema" => {}
            "properties" => {
                if let Some(props) = v.as_object() {
                    let mut normalized_props = Map::new();
                    for (pk, pv) in props {
                        normalized_props.insert(pk.clone(), normalize_claude_json_schema(pv));
                    }
                    out.insert(k.clone(), Value::Object(normalized_props));
                }
            }
            "items" => {
                out.insert(k.clone(), normalize_claude_json_schema(v));
            }
            "anyOf" | "oneOf" | "allOf" => {
                if let Some(arr) = v.as_array() {
                    let normalized = arr.iter().map(normalize_claude_json_schema).collect();
                    out.insert(k.clone(), Value::Array(normalized));
                }
            }
            "$defs" | "definitions" => {
                if let Some(defs) = v.as_object() {
                    let mut normalized_defs = Map::new();
                    for (dk, dv) in defs {
                        normalized_defs.insert(dk.clone(), normalize_claude_json_schema(dv));
                    }
                    out.insert(k.clone(), Value::Object(normalized_defs));
                }
            }
            _ => {
                out.insert(k.clone(), v.clone());
            }
        }
    }

    let is_object_schema = out
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|t| t.eq_ignore_ascii_case("object"))
        || out.contains_key("properties");
    if is_object_schema {
        out.entry("type".to_string())
            .or_insert_with(|| Value::String("object".to_string()));
        out.insert("additionalProperties".to_string(), Value::Bool(false));
    }

    Value::Object(out)
}

/// Converts `BrainRoundMessage` turns into strict Anthropic Messages wire format:
/// - Rule 1: ALWAYS ends on a `user` turn (never assistant prefill; drops trailing assistant
///   message(s) or errors if no user message remains) and merges consecutive same-role messages.
/// - Rule 2: NEVER emits an empty `{"type": "text", "text": ""}` block.
/// - Rule 5: Failed tool results (`!ok`) carry `"is_error": true` and consecutive tool results
///   are merged into a single `user` message.
/// - ADR-085: Replays `raw_assistant_turn` blocks (`thinking`+`signature`, `redacted_thinking`,
///   non-empty `text`, `tool_use`) verbatim within the active tool loop.
fn round_messages_to_anthropic_messages(
    messages: &[BrainRoundMessage],
) -> Result<Vec<Value>, BrainError> {
    let mut role_blocks: Vec<(&'static str, Vec<Value>)> = Vec::with_capacity(messages.len());

    let push_blocks =
        |acc: &mut Vec<(&'static str, Vec<Value>)>, role: &'static str, blocks: Vec<Value>| {
            if blocks.is_empty() {
                return;
            }
            if let Some((last_role, last_blocks)) = acc.last_mut() {
                if *last_role == role {
                    last_blocks.extend(blocks);
                    return;
                }
            }
            acc.push((role, blocks));
        };

    let mut iter = messages.iter().peekable();
    while let Some(msg) = iter.next() {
        match msg {
            BrainRoundMessage::User { text } => {
                if !text.is_empty() {
                    push_blocks(
                        &mut role_blocks,
                        "user",
                        vec![json!({ "type": "text", "text": text })],
                    );
                }
            }
            BrainRoundMessage::Assistant {
                text,
                tool_calls,
                raw_assistant_turn,
            } => {
                let mut blocks: Vec<Value> = Vec::new();
                if let Some(Value::Array(raw_blocks)) = raw_assistant_turn {
                    for block in raw_blocks {
                        if is_empty_text_block(block) {
                            continue;
                        }
                        blocks.push(block.clone());
                    }
                } else {
                    if !text.is_empty() {
                        blocks.push(json!({ "type": "text", "text": text }));
                    }
                    for (idx, tc) in tool_calls.iter().enumerate() {
                        let id = tc
                            .id
                            .clone()
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(|| format!("toolu_{idx}"));
                        let input = if tc.args.is_object() {
                            tc.args.clone()
                        } else {
                            json!({})
                        };
                        blocks.push(json!({
                            "type": "tool_use",
                            "id": id,
                            "name": tc.name,
                            "input": input,
                        }));
                    }
                }

                // Collect all tool_use IDs emitted by this assistant block so any orphaned
                // mid-conversation tool calls are paired safely if not followed by ToolResults.
                let emitted_tool_ids: Vec<String> = blocks
                    .iter()
                    .filter_map(|b| {
                        let obj = b.as_object()?;
                        if obj.get("type").and_then(Value::as_str) == Some("tool_use") {
                            obj.get("id")
                                .and_then(Value::as_str)
                                .map(ToString::to_string)
                        } else {
                            None
                        }
                    })
                    .collect();

                push_blocks(&mut role_blocks, "assistant", blocks);

                if !emitted_tool_ids.is_empty()
                    && !matches!(iter.peek(), Some(BrainRoundMessage::ToolResults { .. }))
                    && iter.peek().is_some()
                {
                    let synthetic: Vec<Value> = emitted_tool_ids
                        .into_iter()
                        .map(|id| {
                            json!({
                                "type": "tool_result",
                                "tool_use_id": id,
                                "content": json!({
                                    "ok": false,
                                    "summary": "Cancelled by user"
                                }).to_string(),
                                "is_error": true
                            })
                        })
                        .collect();
                    push_blocks(&mut role_blocks, "user", synthetic);
                }
            }
            BrainRoundMessage::ToolResults { results } => {
                let mut blocks = Vec::with_capacity(results.len());
                for (idx, res) in results.iter().enumerate() {
                    let mut payload = Map::new();
                    payload.insert("ok".to_string(), Value::Bool(res.result.ok));
                    payload.insert(
                        "summary".to_string(),
                        Value::String(res.result.summary.clone()),
                    );
                    if let Some(data) = &res.result.data {
                        payload.insert("data".to_string(), data.clone());
                    }

                    let tool_use_id = res
                        .call_id
                        .clone()
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| format!("toolu_{idx}"));

                    let mut block = Map::new();
                    block.insert("type".to_string(), Value::String("tool_result".to_string()));
                    block.insert("tool_use_id".to_string(), Value::String(tool_use_id));
                    block.insert(
                        "content".to_string(),
                        Value::String(Value::Object(payload).to_string()),
                    );
                    if !res.result.ok {
                        block.insert("is_error".to_string(), Value::Bool(true));
                    }
                    blocks.push(Value::Object(block));
                }
                push_blocks(&mut role_blocks, "user", blocks);
            }
        }
    }

    // ADK Rule 1: Never send assistant prefill; drop any trailing assistant turn(s).
    while role_blocks
        .last()
        .is_some_and(|(role, _)| *role == "assistant")
    {
        role_blocks.pop();
    }

    if role_blocks.is_empty() {
        return Err(BrainError::Parse(
            "Anthropic request must end with a non-empty user turn".to_string(),
        ));
    }

    let wire: Vec<Value> = role_blocks
        .into_iter()
        .map(|(role, blocks)| {
            json!({
                "role": role,
                "content": blocks,
            })
        })
        .collect();

    Ok(wire)
}

fn is_empty_text_block(block: &Value) -> bool {
    block.as_object().is_some_and(|obj| {
        obj.get("type").and_then(Value::as_str) == Some("text")
            && obj
                .get("text")
                .and_then(Value::as_str)
                .is_none_or(str::is_empty)
    })
}

fn map_anthropic_stop_reason(reason: Option<&str>, has_tool_calls: bool) -> BrainStopReason {
    match reason.map(str::trim).filter(|s| !s.is_empty()) {
        None => {
            if has_tool_calls {
                BrainStopReason::ToolUse
            } else {
                BrainStopReason::EndTurn
            }
        }
        Some("end_turn" | "stop_sequence" | "pause_turn") => BrainStopReason::EndTurn,
        Some("tool_use") => BrainStopReason::ToolUse,
        Some("refusal") => BrainStopReason::Refusal,
        Some("model_context_window_exceeded") => BrainStopReason::ContextWindowExceeded,
        Some("max_tokens") => BrainStopReason::MaxTokens,
        Some(other) => BrainStopReason::Other(other.to_string()),
    }
}

fn merge_anthropic_usage(usage: &mut BrainUsage, raw: &Value) {
    if let Some(n) = raw.get("input_tokens").and_then(Value::as_i64) {
        usage.prompt_tokens = Some(n);
    }
    if let Some(n) = raw.get("output_tokens").and_then(Value::as_i64) {
        usage.completion_tokens = Some(n);
    }
    if let Some(n) = raw.get("cache_read_input_tokens").and_then(Value::as_i64) {
        usage.cache_read_tokens = Some(n);
    }
    if let Some(n) = raw
        .get("cache_creation_input_tokens")
        .and_then(Value::as_i64)
    {
        usage.cache_creation_tokens = Some(n);
    }
    if let Some(n) = raw
        .get("server_tool_use")
        .and_then(|s| s.get("web_search_requests"))
        .and_then(Value::as_u64)
    {
        usage.web_search_requests = n.min(u32::MAX as u64) as u32;
    }
}

#[derive(Debug)]
enum ContentBlockBuilder {
    Thinking {
        thinking: String,
        signature: String,
    },
    RedactedThinking {
        data: String,
    },
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        initial_input: Option<Value>,
        partial_json: String,
    },
    Opaque(Value),
}

#[derive(Debug, Default)]
struct AnthropicStreamState {
    blocks: BTreeMap<usize, ContentBlockBuilder>,
    visible_text: String,
    usage: BrainUsage,
    raw_stop_reason: Option<String>,
}

impl AnthropicStreamState {
    fn apply_event(
        &mut self,
        data: &str,
        text_delta_tx: Option<&mpsc::UnboundedSender<String>>,
    ) -> Result<(), BrainError> {
        let trimmed = data.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return Ok(());
        }

        let event: Value = serde_json::from_str(trimmed)
            .map_err(|e| BrainError::Parse(format!("invalid Anthropic SSE JSON event: {e}")))?;

        let event_type = event.get("type").and_then(Value::as_str).unwrap_or("");
        match event_type {
            "ping" | "message_stop" | "content_block_stop" => Ok(()),
            "error" => {
                let err_obj = event.get("error");
                let err_type = err_obj
                    .and_then(|e| e.get("type"))
                    .and_then(Value::as_str)
                    .unwrap_or("api_error");
                let msg = err_obj
                    .and_then(|e| e.get("message"))
                    .and_then(Value::as_str)
                    .unwrap_or("unknown Anthropic stream error");
                Err(BrainError::ApiError {
                    status: status_from_anthropic_error_type(err_type),
                    message: truncate_str(msg, MAX_ERROR_BODY_BYTES).to_string(),
                })
            }
            "message_start" => {
                if let Some(msg) = event.get("message") {
                    if let Some(usage_val) = msg.get("usage") {
                        merge_anthropic_usage(&mut self.usage, usage_val);
                    }
                    if let Some(sr) = msg
                        .get("stop_reason")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        self.raw_stop_reason = Some(sr.to_string());
                    }
                }
                Ok(())
            }
            "content_block_start" => {
                let index = event
                    .get("index")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize)
                    .unwrap_or(self.blocks.len());
                let Some(block) = event.get("content_block") else {
                    return Ok(());
                };
                let block_type = block.get("type").and_then(Value::as_str).unwrap_or("");
                let builder = match block_type {
                    "thinking" => ContentBlockBuilder::Thinking {
                        thinking: block
                            .get("thinking")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        signature: block
                            .get("signature")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                    },
                    "redacted_thinking" => ContentBlockBuilder::RedactedThinking {
                        data: block
                            .get("data")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                    },
                    "text" => {
                        let initial = block
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        if !initial.is_empty() {
                            self.visible_text.push_str(&initial);
                            if let Some(tx) = text_delta_tx {
                                let _ = tx.send(initial.clone());
                            }
                        }
                        ContentBlockBuilder::Text { text: initial }
                    }
                    "tool_use" => {
                        let id = block
                            .get("id")
                            .and_then(Value::as_str)
                            .ok_or_else(|| {
                                BrainError::Parse("Anthropic tool_use missing 'id'".to_string())
                            })?
                            .to_string();
                        let name = block
                            .get("name")
                            .and_then(Value::as_str)
                            .ok_or_else(|| {
                                BrainError::Parse("Anthropic tool_use missing 'name'".to_string())
                            })?
                            .to_string();
                        let initial_input = block.get("input").cloned().filter(Value::is_object);
                        ContentBlockBuilder::ToolUse {
                            id,
                            name,
                            initial_input,
                            partial_json: String::new(),
                        }
                    }
                    _ => ContentBlockBuilder::Opaque(block.clone()),
                };
                self.blocks.insert(index, builder);
                Ok(())
            }
            "content_block_delta" => {
                let index = event
                    .get("index")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize)
                    .unwrap_or_else(|| self.blocks.keys().next_back().copied().unwrap_or(0));
                let Some(delta) = event.get("delta") else {
                    return Ok(());
                };
                let delta_type = delta.get("type").and_then(Value::as_str).unwrap_or("");
                match delta_type {
                    "text_delta" => {
                        if let Some(text) = delta.get("text").and_then(Value::as_str) {
                            if !text.is_empty() {
                                self.visible_text.push_str(text);
                                if let Some(tx) = text_delta_tx {
                                    let _ = tx.send(text.to_string());
                                }
                                if let Some(ContentBlockBuilder::Text { text: buf }) =
                                    self.blocks.get_mut(&index)
                                {
                                    buf.push_str(text);
                                }
                            }
                        }
                    }
                    "input_json_delta" => {
                        if let Some(partial) = delta.get("partial_json").and_then(Value::as_str) {
                            if let Some(ContentBlockBuilder::ToolUse { partial_json, .. }) =
                                self.blocks.get_mut(&index)
                            {
                                partial_json.push_str(partial);
                            }
                        }
                    }
                    "thinking_delta" => {
                        if let Some(chunk) = delta.get("thinking").and_then(Value::as_str) {
                            if let Some(ContentBlockBuilder::Thinking { thinking, .. }) =
                                self.blocks.get_mut(&index)
                            {
                                thinking.push_str(chunk);
                            }
                        }
                    }
                    "signature_delta" => {
                        if let Some(sig) = delta.get("signature").and_then(Value::as_str) {
                            if let Some(ContentBlockBuilder::Thinking { signature, .. }) =
                                self.blocks.get_mut(&index)
                            {
                                signature.push_str(sig);
                            }
                        }
                    }
                    _ => {}
                }
                Ok(())
            }
            "message_delta" => {
                if let Some(sr) = event
                    .get("delta")
                    .and_then(|d| d.get("stop_reason"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    self.raw_stop_reason = Some(sr.to_string());
                }
                if let Some(usage_val) = event.get("usage") {
                    merge_anthropic_usage(&mut self.usage, usage_val);
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn finalize(
        self,
        thinking_label: Option<String>,
        cancelled: bool,
    ) -> Result<BrainRoundOutput, BrainError> {
        let mut raw_blocks: Vec<Value> = Vec::with_capacity(self.blocks.len());
        let mut tool_calls: Vec<BrainToolCall> = Vec::new();
        let mut malformed_tool_input = false;

        let provisional_stop = map_anthropic_stop_reason(self.raw_stop_reason.as_deref(), false);

        for (_idx, builder) in self.blocks {
            match builder {
                ContentBlockBuilder::Thinking {
                    thinking,
                    signature,
                } => {
                    let mut obj = Map::new();
                    obj.insert("type".to_string(), Value::String("thinking".to_string()));
                    obj.insert("thinking".to_string(), Value::String(thinking));
                    if !signature.is_empty() {
                        obj.insert("signature".to_string(), Value::String(signature));
                    }
                    raw_blocks.push(Value::Object(obj));
                }
                ContentBlockBuilder::RedactedThinking { data } => {
                    raw_blocks.push(json!({
                        "type": "redacted_thinking",
                        "data": data,
                    }));
                }
                ContentBlockBuilder::Text { text } => {
                    // ADK Rule 2: Omit empty text blocks completely.
                    if !text.is_empty() {
                        raw_blocks.push(json!({
                            "type": "text",
                            "text": text,
                        }));
                    }
                }
                ContentBlockBuilder::ToolUse {
                    id,
                    name,
                    initial_input,
                    partial_json,
                } => {
                    let trimmed = partial_json.trim();
                    let args = if trimmed.is_empty() {
                        // Zero-arg tools (e.g. `file_index_status`) stream empty input_json_delta.
                        initial_input
                            .filter(Value::is_object)
                            .unwrap_or_else(|| json!({}))
                    } else {
                        match serde_json::from_str::<Value>(trimmed) {
                            Ok(val) if val.is_object() => val,
                            _ => {
                                // Truncated JSON on max_tokens or malformed JSON on tool_use:
                                // keep stop reason non-executable so orchestrator never runs it.
                                if !matches!(
                                    provisional_stop,
                                    BrainStopReason::MaxTokens
                                        | BrainStopReason::Refusal
                                        | BrainStopReason::ContextWindowExceeded
                                ) {
                                    malformed_tool_input = true;
                                }
                                json!({})
                            }
                        }
                    };
                    raw_blocks.push(json!({
                        "type": "tool_use",
                        "id": id,
                        "name": name,
                        "input": args,
                    }));
                    tool_calls.push(BrainToolCall {
                        id: Some(id),
                        name,
                        args,
                    });
                }
                ContentBlockBuilder::Opaque(val) => {
                    raw_blocks.push(val);
                }
            }
        }

        let stop_reason = if malformed_tool_input {
            BrainStopReason::MalformedToolCall
        } else {
            map_anthropic_stop_reason(self.raw_stop_reason.as_deref(), !tool_calls.is_empty())
        };

        // ADK Rule 3: Empty response (no visible text AND no tool_use AND not cancelled) is a
        // parse error unless the model explicitly stopped for Refusal or ContextWindowExceeded.
        if !cancelled
            && self.visible_text.trim().is_empty()
            && tool_calls.is_empty()
            && !matches!(
                stop_reason,
                BrainStopReason::Refusal | BrainStopReason::ContextWindowExceeded
            )
        {
            return Err(BrainError::Parse(
                "Anthropic returned an empty response".to_string(),
            ));
        }

        let raw_assistant_turn = if raw_blocks.is_empty() {
            None
        } else {
            Some(Value::Array(raw_blocks))
        };

        Ok(BrainRoundOutput {
            visible_text: self.visible_text,
            tool_calls,
            raw_assistant_turn,
            stop_reason,
            usage: self.usage,
            thinking_label,
            cancelled,
        })
    }
}

struct ParsedAnthropicMessage {
    text: String,
    sources: Vec<BrainWebSource>,
    usage: BrainUsage,
    stop_reason: BrainStopReason,
}

fn parse_anthropic_message_response(val: &Value) -> Result<ParsedAnthropicMessage, BrainError> {
    let mut usage = BrainUsage::default();
    if let Some(u) = val.get("usage") {
        merge_anthropic_usage(&mut usage, u);
    }

    let mut text = String::new();
    let mut sources: Vec<BrainWebSource> = Vec::new();
    let mut has_tool_use = false;

    if let Some(blocks) = val.get("content").and_then(Value::as_array) {
        for block in blocks {
            match block.get("type").and_then(Value::as_str).unwrap_or("") {
                "text" => {
                    if let Some(t) = block.get("text").and_then(Value::as_str) {
                        text.push_str(t);
                    }
                    if let Some(citations) = block.get("citations").and_then(Value::as_array) {
                        for cite in citations {
                            push_anthropic_web_source(&mut sources, cite);
                        }
                    }
                }
                "web_search_tool_result" => {
                    if let Some(items) = block.get("content").and_then(Value::as_array) {
                        for item in items {
                            push_anthropic_web_source(&mut sources, item);
                        }
                    }
                }
                "tool_use" => {
                    has_tool_use = true;
                }
                _ => {}
            }
        }
    }

    let stop_reason =
        map_anthropic_stop_reason(val.get("stop_reason").and_then(Value::as_str), has_tool_use);

    Ok(ParsedAnthropicMessage {
        text,
        sources,
        usage,
        stop_reason,
    })
}

fn push_anthropic_web_source(sources: &mut Vec<BrainWebSource>, item: &Value) {
    if sources.len() >= 8 {
        return;
    }
    let raw_url = item
        .get("url")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    let raw_title = item
        .get("title")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if raw_url.is_empty() && raw_title.is_empty() {
        return;
    }

    let domain = url::Url::parse(raw_url)
        .ok()
        .and_then(|u| u.host_str().map(|h| h.to_ascii_lowercase()))
        .map(|h| h.strip_prefix("www.").unwrap_or(&h).to_string())
        .filter(|h| !h.is_empty());

    let clean_title: String = raw_title
        .chars()
        .filter(|c| !c.is_control() && !matches!(c, '<' | '>' | '"' | '\''))
        .take(80)
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");

    let title = if clean_title.is_empty() {
        domain.clone().unwrap_or_default()
    } else {
        clean_title
    };
    if title.is_empty() && domain.is_none() {
        return;
    }

    let entry = BrainWebSource { title, domain };
    if !sources
        .iter()
        .any(|s| s.title == entry.title && s.domain == entry.domain)
    {
        sources.push(entry);
    }
}

fn status_from_anthropic_error_type(err_type: &str) -> u16 {
    match err_type {
        "invalid_request_error" => 400,
        "authentication_error" => 401,
        "permission_error" => 403,
        "not_found_error" => 404,
        "request_too_large" => 413,
        "rate_limit_error" => 429,
        "overloaded_error" => 529,
        _ => 500,
    }
}

fn parse_workspace_id_header(raw: &str) -> Result<HeaderValue, BrainError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > MAX_WORKSPACE_ID_LEN
        || trimmed
            .chars()
            .any(|c| !c.is_ascii() || c.is_control() || c.is_whitespace())
    {
        return Err(BrainError::ClientInit(
            "invalid anthropic workspace_id format".to_string(),
        ));
    }
    HeaderValue::from_str(trimmed)
        .map_err(|_| BrainError::ClientInit("invalid anthropic workspace_id header".to_string()))
}

fn is_missing_workspace_id_error(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    lower.contains("anthropic-workspace-id") || lower.contains("not scoped to a workspace")
}

fn handle_anthropic_api_error(status: u16, raw_body: &str) -> BrainError {
    let err_msg = extract_api_error_message(raw_body);
    if status == 400 && is_missing_workspace_id_error(&err_msg) {
        warn!(
            "Anthropic API rejected request because the API key is not scoped to a workspace; \
             recommend using a workspace-scoped Anthropic API key (least privilege; no workspace header needed)"
        );
        return BrainError::ApiError {
            status,
            message: format!(
                "{err_msg} — Recommendation: create a workspace-scoped Anthropic API key in the \
                 Claude Console (least privilege; requires no workspace header), or explicitly \
                 configure `[brain].anthropic_workspace_id` / `ANTHROPIC_WORKSPACE_ID`."
            ),
        };
    }
    BrainError::ApiError {
        status,
        message: err_msg,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::orchestrator::{tool_declarations, BrainOrchestrator, OrchestratorConfig};
    use crate::types::{DesktopContext, RiskClass, ToolResult, ToolSpec};
    use std::future::Future;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn spawn_mock_server<F, Fut>(handler: F) -> String
    where
        F: Fn(String, String) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Vec<u8>> + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handler = Arc::new(handler);

        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let handler = Arc::clone(&handler);
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    let header_end;
                    loop {
                        let Ok(n) = socket.read(&mut tmp).await else {
                            return;
                        };
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = pos + 4;
                            break;
                        }
                    }

                    let headers_str = String::from_utf8_lossy(&buf[..header_end]).to_string();
                    let content_len: usize = headers_str
                        .lines()
                        .find_map(|line| {
                            let (k, v) = line.split_once(':')?;
                            if k.eq_ignore_ascii_case("content-length") {
                                v.trim().parse().ok()
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);

                    while buf.len() - header_end < content_len {
                        let Ok(n) = socket.read(&mut tmp).await else {
                            return;
                        };
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                    }

                    let body_str =
                        String::from_utf8_lossy(&buf[header_end..header_end + content_len])
                            .to_string();
                    let response = handler(headers_str, body_str).await;
                    let _ = socket.write_all(&response).await;
                    let _ = socket.shutdown().await;
                });
            }
        });

        format!("http://{addr}")
    }

    fn http_json_response(status: &str, body: &str) -> Vec<u8> {
        format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    fn http_anthropic_sse_response(events: &[(&str, Value)]) -> Vec<u8> {
        let mut body = String::new();
        for (event_name, data) in events {
            body.push_str("event: ");
            body.push_str(event_name);
            body.push('\n');
            body.push_str("data: ");
            body.push_str(&data.to_string());
            body.push_str("\n\n");
        }
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    #[test]
    fn anthropic_config_redacts_api_key_in_debug_and_validates_models_and_urls() {
        let cfg = AnthropicConfig {
            api_key: Some("sk-ant-super-secret-value".to_string()),
            ..AnthropicConfig::default()
        };
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("sk-ant-super-secret-value"));
        assert!(dbg.contains("[REDACTED]"));

        // Any valid claude-* model ID is accepted (ADK Claude Rule 8).
        for good_model in [
            "claude-haiku-5-5",
            "claude-sonnet-5-5",
            "claude-opus-5-5",
            "claude-sonnet-5-5-20261021",
            "claude-custom_next.1",
        ] {
            assert_eq!(validate_anthropic_model_id(good_model).unwrap(), good_model);
        }

        // Invalid model IDs rejected cleanly.
        for bad_model in [
            "",
            "claude-",
            "gpt-6-luna",
            "gemini-3.5-flash-lite",
            "claude-haiku/../../etc",
            "claude-haiku 5.5",
            "claude-haiku..5",
            &format!("claude-{}", "a".repeat(130)),
        ] {
            assert!(
                matches!(
                    validate_anthropic_model_id(bad_model),
                    Err(BrainError::InvalidModelName { .. })
                ),
                "expected InvalidModelName for '{bad_model}'"
            );
        }

        // Non-loopback HTTP rejected; loopback HTTP and HTTPS accepted.
        for bad_url in [
            "",
            "http://api.anthropic.com",
            "http://evil.example.com",
            "http://localhost.attacker.test",
            "ftp://api.anthropic.com",
            "https://user:pass@api.anthropic.com",
        ] {
            assert!(
                matches!(
                    AnthropicProvider::new(AnthropicConfig {
                        api_base_url: bad_url.to_string(),
                        ..AnthropicConfig::default()
                    }),
                    Err(BrainError::ClientInit(_))
                ),
                "expected ClientInit rejection for '{bad_url}'"
            );
        }
        for good_url in [
            "https://api.anthropic.com",
            "https://api.anthropic.com/",
            "http://127.0.0.1:8080",
            "http://localhost:8080",
            "http://[::1]:8080/",
        ] {
            assert!(
                AnthropicProvider::new(AnthropicConfig {
                    api_base_url: good_url.to_string(),
                    ..AnthropicConfig::default()
                })
                .is_ok(),
                "expected '{good_url}' to be accepted"
            );
        }
    }

    #[tokio::test]
    async fn anthropic_refuses_to_follow_3xx_redirects() {
        let target_hits = Arc::new(AtomicUsize::new(0));
        let target_hits_srv = Arc::clone(&target_hits);

        let target_url = spawn_mock_server(move |_headers, _body| {
            let hits = Arc::clone(&target_hits_srv);
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                http_json_response(
                    "200 OK",
                    &json!({"content":[{"type":"text","text":"nope"}]}).to_string(),
                )
            }
        })
        .await;

        let loc = format!("{target_url}/exfil");
        let redirect_url = spawn_mock_server(move |_headers, _body| {
            let loc = loc.clone();
            async move {
                format!(
                    "HTTP/1.1 307 Temporary Redirect\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                )
                .into_bytes()
            }
        })
        .await;

        let provider = AnthropicProvider::new(AnthropicConfig {
            api_key: Some("sk-ant-no-redirect".to_string()),
            api_base_url: redirect_url,
            ..AnthropicConfig::default()
        })
        .unwrap();

        let err = provider
            .generate_text("hello", None, None, &CancellationToken::new())
            .await
            .unwrap_err();
        match err {
            BrainError::ApiError { status, .. } => assert_eq!(status, 307),
            other => panic!("expected ApiError 307 on redirect, got {other:?}"),
        }
        assert_eq!(target_hits.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn anthropic_headers_no_sampling_params_and_model_thinking_policies() {
        let captured: Arc<std::sync::Mutex<Vec<(String, Value)>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let cap_srv = Arc::clone(&captured);

        let base_url = spawn_mock_server(move |headers, body| {
            let cap = Arc::clone(&cap_srv);
            async move {
                let parsed: Value = serde_json::from_str(&body).unwrap();
                cap.lock().unwrap().push((headers, parsed));
                http_anthropic_sse_response(&[
                    (
                        "message_start",
                        json!({
                            "type": "message_start",
                            "message": {
                                "id": "msg_1",
                                "role": "assistant",
                                "content": [],
                                "usage": { "input_tokens": 100, "output_tokens": 1 }
                            }
                        }),
                    ),
                    (
                        "content_block_start",
                        json!({
                            "type": "content_block_start",
                            "index": 0,
                            "content_block": { "type": "text", "text": "" }
                        }),
                    ),
                    (
                        "content_block_delta",
                        json!({
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": { "type": "text_delta", "text": "Ready." }
                        }),
                    ),
                    (
                        "content_block_stop",
                        json!({ "type": "content_block_stop", "index": 0 }),
                    ),
                    (
                        "message_delta",
                        json!({
                            "type": "message_delta",
                            "delta": { "stop_reason": "end_turn" },
                            "usage": { "output_tokens": 3 }
                        }),
                    ),
                    ("message_stop", json!({ "type": "message_stop" })),
                ])
            }
        })
        .await;

        let models = [
            ("claude-haiku-5-5", None),
            ("claude-sonnet-5-5", None),
            ("claude-sonnet-5-5", Some("medium")),
            ("claude-opus-5-5", None),
            ("claude-opus-5-5", Some("high")),
            ("claude-future-6-0", Some("low")),
        ];

        let req = BrainRoundRequest {
            system_prompt: "You are Orca.".to_string(),
            messages: vec![BrainRoundMessage::User {
                text: "ping".to_string(),
            }],
            tools: Vec::new(),
        };

        for (model, effort) in models {
            let provider = AnthropicProvider::new(AnthropicConfig {
                api_key: Some("sk-ant-test-key".to_string()),
                model: model.to_string(),
                api_base_url: base_url.clone(),
                effort: effort.map(ToString::to_string),
                ..AnthropicConfig::default()
            })
            .unwrap();
            assert_eq!(provider.caching_mode(), CachingMode::ExplicitSystemPrefix);
            let out = provider
                .stream_round(&req, None, &CancellationToken::new())
                .await
                .unwrap();
            assert_eq!(out.visible_text, "Ready.");
        }

        let caps = captured.lock().unwrap();
        assert_eq!(caps.len(), 6);

        for (headers, body) in caps.iter() {
            let lower = headers.to_ascii_lowercase();
            assert!(lower.contains("anthropic-version: 2026-10-21"));
            assert!(lower.contains("x-api-key: sk-ant-test-key"));
            assert!(lower.contains("content-type: application/json"));
            assert!(
                body.get("temperature").is_none(),
                "temperature must NEVER be sent"
            );
            assert!(body.get("top_p").is_none(), "top_p must NEVER be sent");
            assert!(body.get("top_k").is_none(), "top_k must NEVER be sent");
            assert!(
                body.get("effort").is_none(),
                "effort must NEVER be top-level"
            );
        }

        // 0: Haiku -> thinking disabled, no output_config
        assert_eq!(caps[0].1["thinking"], json!({ "type": "disabled" }));
        assert!(caps[0].1.get("output_config").is_none());

        // 1: Sonnet default -> thinking between_tools, no output_config
        assert_eq!(caps[1].1["thinking"], json!({ "type": "between_tools" }));
        assert!(caps[1].1.get("output_config").is_none());

        // 2: Sonnet with explicit effort -> thinking between_tools + output_config.effort
        assert_eq!(caps[2].1["thinking"], json!({ "type": "between_tools" }));
        assert_eq!(caps[2].1["output_config"]["effort"], json!("medium"));

        // 3: Opus default -> thinking adaptive+summarized + output_config.effort = "low"
        assert_eq!(
            caps[3].1["thinking"],
            json!({ "type": "adaptive", "display": "summarized" })
        );
        assert_eq!(caps[3].1["output_config"]["effort"], json!("low"));

        // 4: Opus with explicit effort -> output_config.effort = "high"
        assert_eq!(
            caps[4].1["thinking"],
            json!({ "type": "adaptive", "display": "summarized" })
        );
        assert_eq!(caps[4].1["output_config"]["effort"], json!("high"));

        // 5: Other claude-* -> thinking omitted, optional effort inside output_config
        assert!(caps[5].1.get("thinking").is_none());
        assert_eq!(caps[5].1["output_config"]["effort"], json!("low"));
    }

    #[tokio::test]
    async fn anthropic_prompt_caching_zero_arg_tools_adr085_replay_is_error_and_delta_usage() {
        let captured_bodies: Arc<std::sync::Mutex<Vec<Value>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let cap_srv = Arc::clone(&captured_bodies);
        let req_idx = Arc::new(AtomicUsize::new(0));
        let idx_srv = Arc::clone(&req_idx);

        let base_url = spawn_mock_server(move |_headers, body| {
            let cap = Arc::clone(&cap_srv);
            let idx = Arc::clone(&idx_srv);
            async move {
                let parsed: Value = serde_json::from_str(&body).unwrap();
                cap.lock().unwrap().push(parsed);
                match idx.fetch_add(1, Ordering::SeqCst) {
                    // Turn 1 Round 1: signed thinking + redacted_thinking + empty text + TWO tool_use
                    // (one zero-arg `file_index_status` with empty input_json_delta, one failing `workspace_switch`)
                    0 => http_anthropic_sse_response(&[
                        (
                            "message_start",
                            json!({
                                "type": "message_start",
                                "message": {
                                    "id": "msg_r1",
                                    "role": "assistant",
                                    "content": [],
                                    "usage": {
                                        "input_tokens": 200,
                                        "cache_creation_input_tokens": 5800,
                                        "cache_read_input_tokens": 0,
                                        "output_tokens": 1
                                    }
                                }
                            }),
                        ),
                        ("ping", json!({ "type": "ping" })),
                        (
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": 0,
                                "content_block": { "type": "thinking", "thinking": "", "signature": "" }
                            }),
                        ),
                        (
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": { "type": "thinking_delta", "thinking": "Checking index and workspace." }
                            }),
                        ),
                        (
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": { "type": "signature_delta", "signature": "sig-opus-abc123" }
                            }),
                        ),
                        ("content_block_stop", json!({ "type": "content_block_stop", "index": 0 })),
                        (
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": 1,
                                "content_block": { "type": "redacted_thinking", "data": "opaque-redacted-xyz" }
                            }),
                        ),
                        ("content_block_stop", json!({ "type": "content_block_stop", "index": 1 })),
                        // Empty text block must NEVER be replayed verbatim on Round 2 (ADK Rule 2).
                        (
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": 2,
                                "content_block": { "type": "text", "text": "" }
                            }),
                        ),
                        ("content_block_stop", json!({ "type": "content_block_stop", "index": 2 })),
                        (
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": 3,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": "toolu_zero_arg",
                                    "name": "file_index_status",
                                    "input": {}
                                }
                            }),
                        ),
                        (
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": 3,
                                "delta": { "type": "input_json_delta", "partial_json": "" }
                            }),
                        ),
                        ("content_block_stop", json!({ "type": "content_block_stop", "index": 3 })),
                        (
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": 4,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": "toolu_fail",
                                    "name": "workspace_switch",
                                    "input": {}
                                }
                            }),
                        ),
                        (
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": 4,
                                "delta": { "type": "input_json_delta", "partial_json": "{\"workspace\":" }
                            }),
                        ),
                        (
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": 4,
                                "delta": { "type": "input_json_delta", "partial_json": "99}" }
                            }),
                        ),
                        ("content_block_stop", json!({ "type": "content_block_stop", "index": 4 })),
                        // Final token counts in message_delta.usage override message_start!
                        (
                            "message_delta",
                            json!({
                                "type": "message_delta",
                                "delta": { "stop_reason": "tool_use" },
                                "usage": {
                                    "input_tokens": 210,
                                    "cache_creation_input_tokens": 5900,
                                    "cache_read_input_tokens": 0,
                                    "output_tokens": 62
                                }
                            }),
                        ),
                        ("message_stop", json!({ "type": "message_stop" })),
                    ]),
                    // Turn 1 Round 2: cache read hit!
                    1 => http_anthropic_sse_response(&[
                        (
                            "message_start",
                            json!({
                                "type": "message_start",
                                "message": {
                                    "id": "msg_r2",
                                    "role": "assistant",
                                    "content": [],
                                    "usage": {
                                        "input_tokens": 120,
                                        "cache_creation_input_tokens": 0,
                                        "cache_read_input_tokens": 5900,
                                        "output_tokens": 1
                                    }
                                }
                            }),
                        ),
                        (
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": 0,
                                "content_block": { "type": "text", "text": "" }
                            }),
                        ),
                        (
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": { "type": "text_delta", "text": "Index is healthy, but workspace 99 failed." }
                            }),
                        ),
                        ("content_block_stop", json!({ "type": "content_block_stop", "index": 0 })),
                        (
                            "message_delta",
                            json!({
                                "type": "message_delta",
                                "delta": { "stop_reason": "end_turn" },
                                "usage": {
                                    "input_tokens": 125,
                                    "cache_creation_input_tokens": 0,
                                    "cache_read_input_tokens": 5950,
                                    "output_tokens": 18
                                }
                            }),
                        ),
                        ("message_stop", json!({ "type": "message_stop" })),
                    ]),
                    // Turn 2 Round 1: verify history stripped thinking/signature/tool_use!
                    _ => http_anthropic_sse_response(&[
                        (
                            "message_start",
                            json!({
                                "type": "message_start",
                                "message": {
                                    "id": "msg_t2",
                                    "role": "assistant",
                                    "content": [],
                                    "usage": { "input_tokens": 50, "cache_read_input_tokens": 5950, "output_tokens": 1 }
                                }
                            }),
                        ),
                        (
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": 0,
                                "content_block": { "type": "text", "text": "" }
                            }),
                        ),
                        (
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": { "type": "text_delta", "text": "Sure thing." }
                            }),
                        ),
                        ("content_block_stop", json!({ "type": "content_block_stop", "index": 0 })),
                        (
                            "message_delta",
                            json!({
                                "type": "message_delta",
                                "delta": { "stop_reason": "end_turn" },
                                "usage": { "output_tokens": 4 }
                            }),
                        ),
                        ("message_stop", json!({ "type": "message_stop" })),
                    ]),
                }
            }
        })
        .await;

        let provider = Arc::new(
            AnthropicProvider::new(AnthropicConfig {
                api_key: Some("sk-ant-adr085".to_string()),
                model: "claude-opus-5-5".to_string(),
                api_base_url: base_url,
                ..AnthropicConfig::default()
            })
            .unwrap(),
        );
        let orch = BrainOrchestrator::with_provider(
            Arc::clone(&provider) as Arc<dyn BrainProvider>,
            OrchestratorConfig::default(),
        );

        let tools = vec![
            ToolSpec {
                name: "workspace_switch".to_string(),
                description: "Switch workspace.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": { "workspace": { "type": "integer" } },
                    "required": ["workspace"]
                }),
                risk: RiskClass::Safe,
            },
            ToolSpec {
                name: "file_index_status".to_string(),
                description: "Check index health.".to_string(),
                parameters: json!({ "type": "object", "properties": {}, "required": [] }),
                risk: RiskClass::ReadOnly,
            },
        ];

        let out1 = orch
            .run_turn(
                "check index and switch to 99",
                &DesktopContext::default(),
                &tools,
                None,
                CancellationToken::new(),
                |call| async move {
                    if call.name == "file_index_status" {
                        assert_eq!(call.args, json!({}));
                        ToolResult {
                            name: call.name,
                            args: call.args,
                            risk: RiskClass::ReadOnly,
                            ok: true,
                            exec_ms: 4,
                            summary: "42 files indexed".to_string(),
                            data: None,
                        }
                    } else {
                        ToolResult {
                            name: call.name,
                            args: call.args,
                            risk: RiskClass::Safe,
                            ok: false,
                            exec_ms: 2,
                            summary: "Workspace 99 unavailable".to_string(),
                            data: None,
                        }
                    }
                },
            )
            .await
            .unwrap();

        assert_eq!(
            out1.reply_text,
            "Index is healthy, but workspace 99 failed."
        );
        // Final counts merged from message_delta across both rounds!
        assert_eq!(out1.prompt_tokens, Some(335)); // 210 + 125
        assert_eq!(out1.completion_tokens, Some(80)); // 62 + 18
        assert_eq!(out1.cache_creation_tokens, Some(5900));
        assert_eq!(out1.cache_read_tokens, Some(5950));

        // Turn 2: history should have clean text only (no thinking/signature/tool_use).
        let out2 = orch
            .run_turn(
                "thanks",
                &DesktopContext::default(),
                &tools,
                None,
                CancellationToken::new(),
                |_| async { unreachable!("no tools in turn 2") },
            )
            .await
            .unwrap();
        assert_eq!(out2.reply_text, "Sure thing.");

        let bodies = captured_bodies.lock().unwrap();
        assert_eq!(bodies.len(), 3);

        // Verify prompt cache breakpoints on system + LAST tool ONLY, and zero-arg `properties: {}`.
        let r1 = &bodies[0];
        assert_eq!(
            r1["system"][0]["cache_control"],
            json!({ "type": "ephemeral" })
        );
        let r1_tools = r1["tools"].as_array().unwrap();
        assert_eq!(r1_tools.len(), 2);
        assert!(r1_tools[0].get("cache_control").is_none());
        assert_eq!(r1_tools[1]["name"], "file_index_status");
        assert_eq!(
            r1_tools[1]["input_schema"],
            json!({ "type": "object", "properties": {} })
        );
        assert_eq!(r1_tools[1]["cache_control"], json!({ "type": "ephemeral" }));

        // Verify Round 2 replayed signed thinking + redacted_thinking + tool_use verbatim,
        // OMITTED the empty text block, and merged both tool_results into ONE user message
        // with `is_error: true` on the failed tool!
        let r2_msgs = bodies[1]["messages"].as_array().unwrap();
        assert_eq!(r2_msgs.len(), 3);
        assert_eq!(r2_msgs[2]["role"], "user");
        let assistant_blocks = r2_msgs[1]["content"].as_array().unwrap();
        assert_eq!(assistant_blocks.len(), 4); // thinking, redacted_thinking, tool_use x2 (NO empty text!)
        assert_eq!(assistant_blocks[0]["type"], "thinking");
        assert_eq!(
            assistant_blocks[0]["thinking"],
            "Checking index and workspace."
        );
        assert_eq!(assistant_blocks[0]["signature"], "sig-opus-abc123");
        assert_eq!(assistant_blocks[1]["type"], "redacted_thinking");
        assert_eq!(assistant_blocks[1]["data"], "opaque-redacted-xyz");
        assert_eq!(assistant_blocks[2]["type"], "tool_use");
        assert_eq!(assistant_blocks[2]["id"], "toolu_zero_arg");
        assert_eq!(assistant_blocks[3]["type"], "tool_use");
        assert_eq!(assistant_blocks[3]["id"], "toolu_fail");

        let tool_res_blocks = r2_msgs[2]["content"].as_array().unwrap();
        assert_eq!(tool_res_blocks.len(), 2);
        assert_eq!(tool_res_blocks[0]["type"], "tool_result");
        assert_eq!(tool_res_blocks[0]["tool_use_id"], "toolu_zero_arg");
        assert!(tool_res_blocks[0].get("is_error").is_none());
        assert_eq!(tool_res_blocks[1]["type"], "tool_result");
        assert_eq!(tool_res_blocks[1]["tool_use_id"], "toolu_fail");
        assert_eq!(tool_res_blocks[1]["is_error"], json!(true));

        // Verify Turn 2 stripped thinking / signature / redacted_thinking in ConversationHistory!
        let t2_str = bodies[2]["messages"].to_string();
        assert!(!t2_str.contains("sig-opus-abc123"));
        assert!(!t2_str.contains("opaque-redacted-xyz"));
        assert!(!t2_str.contains("toolu_zero_arg"));
        assert_eq!(
            bodies[2]["messages"].as_array().unwrap().last().unwrap()["role"],
            "user"
        );
    }

    #[tokio::test]
    async fn anthropic_enforces_user_turn_ending_empty_text_omission_and_empty_response_error() {
        // ADK Rule 1: Trailing assistant prefill is dropped so messages ALWAYS end on `user`.
        let msgs = round_messages_to_anthropic_messages(&[
            BrainRoundMessage::User {
                text: "hello".to_string(),
            },
            BrainRoundMessage::Assistant {
                text: "prefill attempt".to_string(),
                tool_calls: Vec::new(),
                raw_assistant_turn: None,
            },
        ])
        .unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0]["role"], "user");

        // Assistant-only message array errors cleanly before hitting network.
        assert!(matches!(
            round_messages_to_anthropic_messages(&[BrainRoundMessage::Assistant {
                text: "only assistant".to_string(),
                tool_calls: Vec::new(),
                raw_assistant_turn: None,
            }]),
            Err(BrainError::Parse(_))
        ));

        // ADK Rule 2: Empty text blocks inside raw_assistant_turn are omitted.
        let cleaned = round_messages_to_anthropic_messages(&[
            BrainRoundMessage::User {
                text: "hi".to_string(),
            },
            BrainRoundMessage::Assistant {
                text: String::new(),
                tool_calls: Vec::new(),
                raw_assistant_turn: Some(json!([
                    { "type": "text", "text": "" },
                    { "type": "text", "text": "ok" }
                ])),
            },
            BrainRoundMessage::User {
                text: "next".to_string(),
            },
        ])
        .unwrap();
        assert_eq!(cleaned[1]["content"].as_array().unwrap().len(), 1);
        assert_eq!(cleaned[1]["content"][0]["text"], "ok");

        // ADK Rule 3: Empty response (thinking only, no visible text, no tool_use) -> Parse error!
        let base_url = spawn_mock_server(move |_headers, _body| async move {
            http_anthropic_sse_response(&[
                (
                    "message_start",
                    json!({
                        "type": "message_start",
                        "message": { "id": "msg_empty", "role": "assistant", "content": [], "usage": { "input_tokens": 10, "output_tokens": 1 } }
                    }),
                ),
                (
                    "content_block_start",
                    json!({
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": { "type": "thinking", "thinking": "hmm", "signature": "sig" }
                    }),
                ),
                ("content_block_stop", json!({ "type": "content_block_stop", "index": 0 })),
                (
                    "message_delta",
                    json!({
                        "type": "message_delta",
                        "delta": { "stop_reason": "end_turn" },
                        "usage": { "output_tokens": 5 }
                    }),
                ),
                ("message_stop", json!({ "type": "message_stop" })),
            ])
        })
        .await;

        let provider = AnthropicProvider::new(AnthropicConfig {
            api_key: Some("sk-ant-empty".to_string()),
            api_base_url: base_url,
            ..AnthropicConfig::default()
        })
        .unwrap();

        let err = provider
            .stream_round(
                &BrainRoundRequest {
                    system_prompt: "Be helpful.".to_string(),
                    messages: vec![BrainRoundMessage::User {
                        text: "hello".to_string(),
                    }],
                    tools: Vec::new(),
                },
                None,
                &CancellationToken::new(),
            )
            .await
            .unwrap_err();
        match err {
            BrainError::Parse(msg) => assert_eq!(msg, "Anthropic returned an empty response"),
            other => panic!("expected empty response Parse error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn anthropic_stop_reasons_refusal_context_exceeded_and_max_tokens_never_execute_tools() {
        let req_idx = Arc::new(AtomicUsize::new(0));
        let idx_srv = Arc::clone(&req_idx);

        let base_url = spawn_mock_server(move |_headers, _body| {
            let idx = Arc::clone(&idx_srv);
            async move {
                let (stop_reason, partial_json) = match idx.fetch_add(1, Ordering::SeqCst) {
                    0 => ("refusal", "{\"workspace\":2}"),
                    1 => ("model_context_window_exceeded", "{\"workspace\":2}"),
                    // Truncated partial JSON on max_tokens must not crash or execute tool!
                    _ => ("max_tokens", "{\"workspace\":"),
                };
                http_anthropic_sse_response(&[
                    (
                        "message_start",
                        json!({
                            "type": "message_start",
                            "message": { "id": "msg_stop", "role": "assistant", "content": [], "usage": { "input_tokens": 50, "output_tokens": 1 } }
                        }),
                    ),
                    (
                        "content_block_start",
                        json!({
                            "type": "content_block_start",
                            "index": 0,
                            "content_block": { "type": "tool_use", "id": "toolu_never", "name": "workspace_switch", "input": {} }
                        }),
                    ),
                    (
                        "content_block_delta",
                        json!({
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": { "type": "input_json_delta", "partial_json": partial_json }
                        }),
                    ),
                    ("content_block_stop", json!({ "type": "content_block_stop", "index": 0 })),
                    (
                        "message_delta",
                        json!({
                            "type": "message_delta",
                            "delta": { "stop_reason": stop_reason },
                            "usage": { "output_tokens": 20 }
                        }),
                    ),
                    ("message_stop", json!({ "type": "message_stop" })),
                ])
            }
        })
        .await;

        let provider = Arc::new(
            AnthropicProvider::new(AnthropicConfig {
                api_key: Some("sk-ant-stops".to_string()),
                api_base_url: base_url,
                ..AnthropicConfig::default()
            })
            .unwrap(),
        );
        let orch = BrainOrchestrator::with_provider(
            Arc::clone(&provider) as Arc<dyn BrainProvider>,
            OrchestratorConfig::default(),
        );
        let tools = vec![ToolSpec {
            name: "workspace_switch".to_string(),
            description: "Switch workspace.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": { "workspace": { "type": "integer" } },
                "required": ["workspace"]
            }),
            risk: RiskClass::Safe,
        }];

        let expected = [
            "I can't help with that request.",
            "That conversation got too long. Try again with a shorter request.",
            "I couldn't complete that action cleanly. Please try again.",
        ];
        let exec_hits = Arc::new(AtomicUsize::new(0));
        for expected_msg in expected {
            let hits = Arc::clone(&exec_hits);
            let out = orch
                .run_turn(
                    "do it",
                    &DesktopContext::default(),
                    &tools,
                    None,
                    CancellationToken::new(),
                    move |_| {
                        let hits = Arc::clone(&hits);
                        async move {
                            hits.fetch_add(1, Ordering::SeqCst);
                            unreachable!("tool MUST NOT execute on refusal/context/max_tokens")
                        }
                    },
                )
                .await
                .unwrap();
            assert_eq!(out.reply_text, expected_msg);
            assert!(out.tool_results.is_empty());
        }
        assert_eq!(exec_hits.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn anthropic_generate_json_vision_web_search_and_validate_model() {
        let captured: Arc<std::sync::Mutex<Vec<(String, String)>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let cap_srv = Arc::clone(&captured);

        let base_url = spawn_mock_server(move |headers, body| {
            let cap = Arc::clone(&cap_srv);
            async move {
                let first_line = headers.lines().next().unwrap_or("").to_string();
                cap.lock().unwrap().push((first_line.clone(), body.clone()));
                if first_line.starts_with("GET /v1/models/claude-opus-5-5") {
                    return http_json_response(
                        "200 OK",
                        &json!({
                            "id": "claude-opus-5-5",
                            "display_name": "Claude Opus 5.5",
                            "max_input_tokens": 200000,
                            "max_tokens": 32000
                        })
                        .to_string(),
                    );
                }
                if first_line.starts_with("GET /v1/models/claude-missing-9-9") {
                    return http_json_response(
                        "404 Not Found",
                        &json!({ "error": { "type": "not_found_error", "message": "model not found" } }).to_string(),
                    );
                }

                let req_json: Value = serde_json::from_str(&body).unwrap();
                // Structured JSON request
                if req_json.get("output_config").and_then(|o| o.get("format")).is_some() {
                    return http_json_response(
                        "200 OK",
                        &json!({
                            "id": "msg_json",
                            "content": [{ "type": "text", "text": "{\"text\":\"Hello world\"}" }],
                            "stop_reason": "end_turn",
                            "usage": { "input_tokens": 45, "output_tokens": 8, "cache_read_input_tokens": 100 }
                        })
                        .to_string(),
                    );
                }
                // Web search request
                if req_json
                    .get("tools")
                    .and_then(Value::as_array)
                    .is_some_and(|t| t.iter().any(|x| x["type"] == "web_search_20250305"))
                {
                    return http_json_response(
                        "200 OK",
                        &json!({
                            "id": "msg_ws",
                            "content": [
                                {
                                    "type": "server_tool_use",
                                    "id": "srvtoolu_1",
                                    "name": "web_search",
                                    "input": { "query": "Tokyo population" }
                                },
                                {
                                    "type": "web_search_tool_result",
                                    "tool_use_id": "srvtoolu_1",
                                    "content": [{
                                        "type": "web_search_result",
                                        "url": "https://www.britannica.com/place/Tokyo",
                                        "title": "Tokyo | Japan"
                                    }]
                                },
                                {
                                    "type": "text",
                                    "text": "Tokyo is the capital of Japan.",
                                    "citations": [{
                                        "type": "web_search_result_location",
                                        "url": "https://en.wikipedia.org/wiki/Tokyo",
                                        "title": "Tokyo - Wikipedia"
                                    }]
                                }
                            ],
                            "stop_reason": "end_turn",
                            "usage": {
                                "input_tokens": 300,
                                "output_tokens": 22,
                                "server_tool_use": { "web_search_requests": 2 }
                            }
                        })
                        .to_string(),
                    );
                }
                // Vision request
                http_json_response(
                    "200 OK",
                    &json!({
                        "id": "msg_vis",
                        "content": [{ "type": "text", "text": "Cargo reported E0425." }],
                        "stop_reason": "end_turn",
                        "usage": { "input_tokens": 800, "output_tokens": 12 }
                    })
                    .to_string(),
                )
            }
        })
        .await;

        let provider = AnthropicProvider::new(AnthropicConfig {
            api_key: Some("sk-ant-full".to_string()),
            model: "claude-opus-5-5".to_string(),
            api_base_url: base_url.clone(),
            ..AnthropicConfig::default()
        })
        .unwrap();
        let cancel = CancellationToken::new();

        // 1. Structured JSON via output_config.format.json_schema (merges cleanly with Opus effort!)
        let json_out = provider
            .generate_json(
                &BrainJsonRequest {
                    prompt: "draft hello".to_string(),
                    system_prompt: "Return JSON.".to_string(),
                    json_schema: Some(json!({
                        "type": "object",
                        "properties": {
                            "text": { "type": ["string", "null"] },
                            "meta": {
                                "type": "object",
                                "properties": { "len": { "type": "integer" } }
                            }
                        },
                        "required": ["text"]
                    })),
                    temperature: Some(0.0), // MUST be ignored!
                    max_output_tokens: Some(256),
                },
                &cancel,
            )
            .await
            .unwrap();
        assert_eq!(json_out.raw_json, "{\"text\":\"Hello world\"}");
        assert_eq!(json_out.usage.cache_read_tokens, Some(100));

        // 2. Vision (base64 image block + text prompt)
        let vis_out = provider
            .describe_image(
                &BrainVisionRequest {
                    prompt: "What error is visible?".to_string(),
                    system_prompt: "Describe objectively.".to_string(),
                    image_bytes: b"\x89PNG\r\nfake".to_vec(),
                    mime_type: "image/png".to_string(),
                    model_override: None,
                    temperature: Some(0.1), // MUST be ignored!
                    max_output_tokens: Some(256),
                },
                &cancel,
            )
            .await
            .unwrap();
        assert_eq!(vis_out.text, "Cargo reported E0425.");
        assert_eq!(vis_out.usage.prompt_tokens, Some(800));

        // 3. Web search (web_search_20250305 + server_tool_use.web_search_requests + sources)
        let ws_out = provider
            .web_search(
                &BrainWebSearchRequest {
                    query: "capital of Japan".to_string(),
                    system_prompt: "Answer briefly.".to_string(),
                    model_override: None,
                    temperature: Some(0.2), // MUST be ignored!
                    max_output_tokens: Some(256),
                },
                &cancel,
            )
            .await
            .unwrap();
        assert_eq!(ws_out.text, "Tokyo is the capital of Japan.");
        assert_eq!(ws_out.usage.web_search_requests, 2);
        assert_eq!(ws_out.sources.len(), 2);
        assert_eq!(ws_out.sources[0].domain.as_deref(), Some("britannica.com"));
        assert_eq!(
            ws_out.sources[1].domain.as_deref(),
            Some("en.wikipedia.org")
        );

        // 4. validate_model (200 OK & 404 -> ModelNotFound)
        let info = provider.validate_model().await.unwrap();
        assert_eq!(info.model_id, "claude-opus-5-5");
        assert_eq!(info.display_name.as_deref(), Some("Claude Opus 5.5"));
        assert_eq!(info.input_token_limit, Some(200000));

        let missing = AnthropicProvider::new(AnthropicConfig {
            api_key: Some("sk-ant-full".to_string()),
            model: "claude-missing-9-9".to_string(),
            api_base_url: base_url,
            ..AnthropicConfig::default()
        })
        .unwrap();
        assert!(matches!(
            missing.validate_model().await,
            Err(BrainError::ModelNotFound { .. })
        ));

        // Inspect captured wire bodies to assert strict ADK compliance!
        let caps = captured.lock().unwrap();
        let json_body: Value = serde_json::from_str(&caps[0].1).unwrap();
        assert!(json_body.get("tools").is_none());
        assert!(json_body.get("temperature").is_none());
        assert_eq!(json_body["output_config"]["effort"], "low");
        assert_eq!(json_body["output_config"]["format"]["type"], "json_schema");
        assert_eq!(
            json_body["output_config"]["format"]["schema"]["additionalProperties"],
            json!(false)
        );
        assert_eq!(
            json_body["output_config"]["format"]["schema"]["properties"]["meta"]
                ["additionalProperties"],
            json!(false)
        );

        let vis_body: Value = serde_json::from_str(&caps[1].1).unwrap();
        assert!(vis_body.get("temperature").is_none());
        assert_eq!(vis_body["messages"][0]["content"][0]["type"], "image");
        assert_eq!(
            vis_body["messages"][0]["content"][0]["source"]["type"],
            "base64"
        );
        assert_eq!(
            vis_body["messages"][0]["content"][0]["source"]["media_type"],
            "image/png"
        );
        assert_eq!(
            vis_body["messages"][0]["content"][0]["source"]["data"],
            encode_base64(b"\x89PNG\r\nfake")
        );

        let ws_body: Value = serde_json::from_str(&caps[2].1).unwrap();
        assert!(ws_body.get("temperature").is_none());
        assert_eq!(
            ws_body["tools"],
            json!([{ "type": "web_search_20250305", "name": "web_search", "max_uses": 3 }])
        );

        // Ensure all 55 Orca tool declarations preserve valid `input_schema` with `properties: {}`
        // on zero-arg tools and `cache_control: ephemeral` on ONLY the last declaration.
        let all_tools_json = tool_decls_to_anthropic_tools(&tool_declarations()).unwrap();
        let arr = all_tools_json.as_array().unwrap();
        assert_eq!(arr.len(), 55);
        for (idx, t) in arr.iter().enumerate() {
            assert_eq!(t["input_schema"]["type"], "object");
            assert!(t["input_schema"]["properties"].is_object());
            if idx + 1 == arr.len() {
                assert_eq!(t["cache_control"], json!({ "type": "ephemeral" }));
            } else {
                assert!(t.get("cache_control").is_none());
            }
        }
    }

    #[tokio::test]
    async fn anthropic_explicit_workspace_id_sends_header_immediately_and_rejects_invalid() {
        // Invalid workspace_id values with control chars or whitespace fail closed at init.
        for bad_ws in ["wrkspc_bad space", "wrkspc_bad\r\ninject", "wrkspc_bad\t1"] {
            assert!(matches!(
                AnthropicProvider::new(AnthropicConfig {
                    api_key: Some("sk-ant-ws".to_string()),
                    workspace_id: Some(bad_ws.to_string()),
                    ..AnthropicConfig::default()
                }),
                Err(BrainError::ClientInit(_))
            ));
        }

        let captured_headers: Arc<std::sync::Mutex<Vec<String>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let cap_srv = Arc::clone(&captured_headers);
        let ws_list_hits = Arc::new(AtomicUsize::new(0));
        let ws_hits_srv = Arc::clone(&ws_list_hits);

        let base_url = spawn_mock_server(move |headers, body| {
            let cap = Arc::clone(&cap_srv);
            let ws_hits = Arc::clone(&ws_hits_srv);
            async move {
                cap.lock().unwrap().push(headers.clone());
                let first_line = headers.lines().next().unwrap_or("");
                if first_line.starts_with("GET /v1/organizations/workspaces") {
                    ws_hits.fetch_add(1, Ordering::SeqCst);
                    return http_json_response("200 OK", &json!({ "data": [] }).to_string());
                }
                if first_line.starts_with("GET /v1/models/") {
                    return http_json_response(
                        "200 OK",
                        &json!({ "id": "claude-haiku-5-5", "display_name": "Claude Haiku 5.5" })
                            .to_string(),
                    );
                }
                let parsed: Value = serde_json::from_str(&body).unwrap();
                if parsed.get("stream") == Some(&Value::Bool(true)) {
                    http_anthropic_sse_response(&[
                        (
                            "message_start",
                            json!({
                                "type": "message_start",
                                "message": { "id": "msg_ws", "role": "assistant", "content": [], "usage": { "input_tokens": 10, "output_tokens": 1 } }
                            }),
                        ),
                        (
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": 0,
                                "content_block": { "type": "text", "text": "" }
                            }),
                        ),
                        (
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": { "type": "text_delta", "text": "Explicit workspace OK." }
                            }),
                        ),
                        ("content_block_stop", json!({ "type": "content_block_stop", "index": 0 })),
                        (
                            "message_delta",
                            json!({
                                "type": "message_delta",
                                "delta": { "stop_reason": "end_turn" },
                                "usage": { "output_tokens": 3 }
                            }),
                        ),
                        ("message_stop", json!({ "type": "message_stop" })),
                    ])
                } else {
                    http_json_response(
                        "200 OK",
                        &json!({
                            "id": "msg_txt",
                            "content": [{ "type": "text", "text": "Text OK." }],
                            "stop_reason": "end_turn",
                            "usage": { "input_tokens": 8, "output_tokens": 2 }
                        })
                        .to_string(),
                    )
                }
            }
        })
        .await;

        let provider = AnthropicProvider::new(AnthropicConfig {
            api_key: Some("sk-ant-explicit-ws".to_string()),
            api_base_url: base_url,
            workspace_id: Some("  wrkspc_explicit_01  ".to_string()),
            ..AnthropicConfig::default()
        })
        .unwrap();
        let cancel = CancellationToken::new();

        let stream_out = provider
            .stream_round(
                &BrainRoundRequest {
                    system_prompt: "Brief.".to_string(),
                    messages: vec![BrainRoundMessage::User {
                        text: "ping".to_string(),
                    }],
                    tools: Vec::new(),
                },
                None,
                &cancel,
            )
            .await
            .unwrap();
        assert_eq!(stream_out.visible_text, "Explicit workspace OK.");

        let txt_out = provider
            .generate_text("ping", None, Some(32), &cancel)
            .await
            .unwrap();
        assert_eq!(txt_out.text, "Text OK.");

        let info = provider.validate_model().await.unwrap();
        assert_eq!(info.model_id, "claude-haiku-5-5");

        assert_eq!(ws_list_hits.load(Ordering::SeqCst), 0);
        let caps = captured_headers.lock().unwrap();
        assert_eq!(caps.len(), 3);
        for hdrs in caps.iter() {
            assert!(
                hdrs.to_ascii_lowercase()
                    .contains("anthropic-workspace-id: wrkspc_explicit_01"),
                "expected anthropic-workspace-id header on request, got:\n{hdrs}"
            );
        }
    }

    #[tokio::test]
    async fn anthropic_org_level_400_never_auto_discovers_workspace_and_recommends_workspace_scoped_key(
    ) {
        let ws_list_hits = Arc::new(AtomicUsize::new(0));
        let ws_hits_srv = Arc::clone(&ws_list_hits);
        let seen_requests: Arc<std::sync::Mutex<Vec<String>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen_srv = Arc::clone(&seen_requests);

        let base_url = spawn_mock_server(move |headers, _body| {
            let ws_hits = Arc::clone(&ws_hits_srv);
            let seen = Arc::clone(&seen_srv);
            async move {
                let first_line = headers.lines().next().unwrap_or("").to_string();
                seen.lock().unwrap().push(first_line.clone());

                if first_line.starts_with("GET /v1/organizations/workspaces") {
                    ws_hits.fetch_add(1, Ordering::SeqCst);
                    return http_json_response("200 OK", &json!({ "data": [] }).to_string());
                }

                http_json_response(
                    "400 Bad Request",
                    &json!({
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": "This API key is not scoped to a workspace, so this request must include the anthropic-workspace-id header with the ID of the workspace to use."
                        }
                    })
                    .to_string(),
                )
            }
        })
        .await;

        let provider = AnthropicProvider::new(AnthropicConfig {
            api_key: Some("sk-ant-org-key".to_string()),
            api_base_url: base_url,
            workspace_id: None,
            ..AnthropicConfig::default()
        })
        .unwrap();
        let cancel = CancellationToken::new();

        let assert_workspace_guidance = |err: BrainError, label: &str| match err {
            BrainError::ApiError { status, message } => {
                assert_eq!(status, 400, "{label}: expected HTTP 400");
                let lower = message.to_ascii_lowercase();
                assert!(
                    lower.contains("workspace-scoped") && lower.contains("claude console"),
                    "{label}: expected workspace-scoped key recommendation, got: {message}"
                );
                assert!(
                    message.contains("anthropic_workspace_id")
                        && message.contains("ANTHROPIC_WORKSPACE_ID"),
                    "{label}: expected explicit workspace config fallback, got: {message}"
                );
            }
            other => panic!("{label}: expected ApiError 400, got {other:?}"),
        };

        // 1. stream_round -> HTTP 400 with actionable guidance, ZERO workspace discovery calls.
        let err1 = provider
            .stream_round(
                &BrainRoundRequest {
                    system_prompt: "Brief.".to_string(),
                    messages: vec![BrainRoundMessage::User {
                        text: "hello".to_string(),
                    }],
                    tools: Vec::new(),
                },
                None,
                &cancel,
            )
            .await
            .unwrap_err();
        assert_workspace_guidance(err1, "stream_round");

        // 2. generate_text -> HTTP 400 with actionable guidance, ZERO workspace discovery calls.
        let err2 = provider
            .generate_text("follow up", None, Some(32), &cancel)
            .await
            .unwrap_err();
        assert_workspace_guidance(err2, "generate_text");

        // 3. validate_model -> HTTP 400 with actionable guidance, ZERO workspace discovery calls.
        let err3 = provider.validate_model().await.unwrap_err();
        assert_workspace_guidance(err3, "validate_model");

        assert_eq!(
            ws_list_hits.load(Ordering::SeqCst),
            0,
            "AnthropicProvider MUST NEVER call /v1/organizations/workspaces"
        );
        let reqs = seen_requests.lock().unwrap();
        assert_eq!(reqs.len(), 3);
        assert!(reqs
            .iter()
            .all(|r| !r.contains("/v1/organizations/workspaces")));
    }

    #[tokio::test]
    async fn anthropic_effort_validation_enforces_allowed_values_and_claude_thinking_modes() {
        // 1. Unrecognized non-empty effort values rejected fail-closed with allowed list.
        for bad in ["turbo", "minimal", "none", "extreme"] {
            let err = AnthropicProvider::new(AnthropicConfig {
                api_key: Some("sk-ant-effort".to_string()),
                model: "claude-opus-5-5".to_string(),
                effort: Some(bad.to_string()),
                ..AnthropicConfig::default()
            })
            .unwrap_err();
            match err {
                BrainError::ClientInit(msg) => {
                    assert!(
                        msg.contains("low, medium, high, xhigh, max"),
                        "expected allowed list for '{bad}', got: {msg}"
                    );
                }
                other => panic!("expected ClientInit error for '{bad}', got {other:?}"),
            }
        }

        // 2. Haiku (thinking disabled) rejects xhigh and max fail-closed; accepts low/medium/high.
        for rejected in ["xhigh", "max", "XHIGH", "MAX"] {
            let err = AnthropicProvider::new(AnthropicConfig {
                api_key: Some("sk-ant-effort".to_string()),
                model: "claude-haiku-5-5".to_string(),
                effort: Some(rejected.to_string()),
                ..AnthropicConfig::default()
            })
            .unwrap_err();
            assert!(
                matches!(err, BrainError::ClientInit(ref m) if m.contains("disabled") && m.contains("claude-opus-5-5")),
                "expected Haiku ClientInit error for '{rejected}', got {err:?}"
            );
        }
        for allowed in ["low", "medium", "high", "HIGH"] {
            assert!(
                AnthropicProvider::new(AnthropicConfig {
                    api_key: Some("sk-ant-effort".to_string()),
                    model: "claude-haiku-5-5".to_string(),
                    effort: Some(allowed.to_string()),
                    ..AnthropicConfig::default()
                })
                .is_ok(),
                "expected Haiku to accept '{allowed}'"
            );
        }

        // 3. Sonnet (thinking between_tools) rejects xhigh and max fail-closed; accepts low/medium/high.
        for rejected in ["xhigh", "max"] {
            let err = AnthropicProvider::new(AnthropicConfig {
                api_key: Some("sk-ant-effort".to_string()),
                model: "claude-sonnet-5-5".to_string(),
                effort: Some(rejected.to_string()),
                ..AnthropicConfig::default()
            })
            .unwrap_err();
            assert!(
                matches!(err, BrainError::ClientInit(ref m) if m.contains("between_tools") && m.contains("claude-opus-5-5")),
                "expected Sonnet ClientInit error for '{rejected}', got {err:?}"
            );
        }
        for allowed in ["low", "medium", "high"] {
            let p = AnthropicProvider::new(AnthropicConfig {
                api_key: Some("sk-ant-effort".to_string()),
                model: "claude-sonnet-5-5".to_string(),
                effort: Some(allowed.to_string()),
                ..AnthropicConfig::default()
            })
            .unwrap();
            assert_eq!(
                p.current_thinking_level().await.as_deref(),
                Some(format!("between_tools:{allowed}").as_str())
            );
        }

        // 4. Opus (thinking adaptive) accepts all 5 effort values and normalizes case.
        for allowed in ["low", "medium", "high", "xhigh", "max", "XHIGH", "Max"] {
            let p = AnthropicProvider::new(AnthropicConfig {
                api_key: Some("sk-ant-effort".to_string()),
                model: "claude-opus-5-5".to_string(),
                effort: Some(allowed.to_string()),
                ..AnthropicConfig::default()
            })
            .unwrap();
            let norm = allowed.to_ascii_lowercase();
            assert_eq!(
                p.current_thinking_level().await.as_deref(),
                Some(format!("adaptive:{norm}").as_str())
            );
        }
    }

    #[tokio::test]
    async fn anthropic_sonnet_between_tools_two_round_thinking_replay_and_barge_in_history_edit() {
        let captured_bodies: Arc<std::sync::Mutex<Vec<Value>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let cap_srv = Arc::clone(&captured_bodies);
        let req_idx = Arc::new(AtomicUsize::new(0));
        let idx_srv = Arc::clone(&req_idx);

        let base_url = spawn_mock_server(move |_headers, body| {
            let cap = Arc::clone(&cap_srv);
            let idx = Arc::clone(&idx_srv);
            async move {
                let parsed: Value = serde_json::from_str(&body).unwrap();
                cap.lock().unwrap().push(parsed);
                match idx.fetch_add(1, Ordering::SeqCst) {
                    // Turn 1 Round 1: Sonnet `between_tools` emits signed thinking + redacted_thinking + file_find tool_use.
                    0 => http_anthropic_sse_response(&[
                        (
                            "message_start",
                            json!({
                                "type": "message_start",
                                "message": {
                                    "id": "msg_sonnet_r1",
                                    "role": "assistant",
                                    "content": [],
                                    "usage": { "input_tokens": 180, "cache_creation_input_tokens": 4200, "output_tokens": 1 }
                                }
                            }),
                        ),
                        (
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": 0,
                                "content_block": { "type": "thinking", "thinking": "", "signature": "" }
                            }),
                        ),
                        (
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": { "type": "thinking_delta", "thinking": "Search local files for budget spreadsheet." }
                            }),
                        ),
                        (
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": { "type": "signature_delta", "signature": "sig-sonnet-bt-001" }
                            }),
                        ),
                        ("content_block_stop", json!({ "type": "content_block_stop", "index": 0 })),
                        (
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": 1,
                                "content_block": { "type": "redacted_thinking", "data": "redacted-sonnet-bt-002" }
                            }),
                        ),
                        ("content_block_stop", json!({ "type": "content_block_stop", "index": 1 })),
                        (
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": 2,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": "toolu_sonnet_find",
                                    "name": "file_find",
                                    "input": {}
                                }
                            }),
                        ),
                        (
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": 2,
                                "delta": { "type": "input_json_delta", "partial_json": "{\"query\":\"budget\"}" }
                            }),
                        ),
                        ("content_block_stop", json!({ "type": "content_block_stop", "index": 2 })),
                        (
                            "message_delta",
                            json!({
                                "type": "message_delta",
                                "delta": { "stop_reason": "tool_use" },
                                "usage": { "output_tokens": 44 }
                            }),
                        ),
                        ("message_stop", json!({ "type": "message_stop" })),
                    ]),
                    // Turn 1 Round 2: final answer after replaying signed thinking + tool_result.
                    1 => http_anthropic_sse_response(&[
                        (
                            "message_start",
                            json!({
                                "type": "message_start",
                                "message": {
                                    "id": "msg_sonnet_r2",
                                    "role": "assistant",
                                    "content": [],
                                    "usage": { "input_tokens": 90, "cache_read_input_tokens": 4200, "output_tokens": 1 }
                                }
                            }),
                        ),
                        (
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": 0,
                                "content_block": { "type": "text", "text": "" }
                            }),
                        ),
                        (
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": { "type": "text_delta", "text": "I found 2026_budget.xlsx and family_budget.csv." }
                            }),
                        ),
                        ("content_block_stop", json!({ "type": "content_block_stop", "index": 0 })),
                        (
                            "message_delta",
                            json!({
                                "type": "message_delta",
                                "delta": { "stop_reason": "end_turn" },
                                "usage": { "output_tokens": 14 }
                            }),
                        ),
                        ("message_stop", json!({ "type": "message_stop" })),
                    ]),
                    // Turn 2: after barge-in history edit, responds cleanly.
                    _ => http_anthropic_sse_response(&[
                        (
                            "message_start",
                            json!({
                                "type": "message_start",
                                "message": {
                                    "id": "msg_sonnet_t2",
                                    "role": "assistant",
                                    "content": [],
                                    "usage": { "input_tokens": 60, "cache_read_input_tokens": 4200, "output_tokens": 1 }
                                }
                            }),
                        ),
                        (
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": 0,
                                "content_block": { "type": "text", "text": "" }
                            }),
                        ),
                        (
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": { "type": "text_delta", "text": "The first file was 2026_budget.xlsx." }
                            }),
                        ),
                        ("content_block_stop", json!({ "type": "content_block_stop", "index": 0 })),
                        (
                            "message_delta",
                            json!({
                                "type": "message_delta",
                                "delta": { "stop_reason": "end_turn" },
                                "usage": { "output_tokens": 10 }
                            }),
                        ),
                        ("message_stop", json!({ "type": "message_stop" })),
                    ]),
                }
            }
        })
        .await;

        let provider = Arc::new(
            AnthropicProvider::new(AnthropicConfig {
                api_key: Some("sk-ant-sonnet-bt".to_string()),
                model: "claude-sonnet-5-5".to_string(),
                api_base_url: base_url,
                ..AnthropicConfig::default()
            })
            .unwrap(),
        );
        assert_eq!(
            provider.current_thinking_level().await.as_deref(),
            Some("between_tools")
        );

        let orch = BrainOrchestrator::with_provider(
            Arc::clone(&provider) as Arc<dyn BrainProvider>,
            OrchestratorConfig::default(),
        );
        let tools = vec![ToolSpec {
            name: "file_find".to_string(),
            description: "Find local files.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": { "query": { "type": "string" } },
                "required": ["query"]
            }),
            risk: RiskClass::ReadOnly,
        }];

        // Turn 1: two-round tool turn.
        let out1 = orch
            .run_turn(
                "find my budget spreadsheet",
                &DesktopContext::default(),
                &tools,
                None,
                CancellationToken::new(),
                |call| async move {
                    assert_eq!(call.name, "file_find");
                    ToolResult {
                        name: call.name,
                        args: call.args,
                        risk: RiskClass::ReadOnly,
                        ok: true,
                        exec_ms: 3,
                        summary: "Found 2026_budget.xlsx and family_budget.csv.".to_string(),
                        data: None,
                    }
                },
            )
            .await
            .unwrap();
        assert_eq!(
            out1.reply_text,
            "I found 2026_budget.xlsx and family_budget.csv."
        );
        assert_eq!(out1.thinking_level.as_deref(), Some("between_tools"));

        // Simulate heard-only barge-in history edit after Turn 1.
        orch.record_tts_interruption_with_context(
            true,
            Some("find my budget spreadsheet"),
            &["I found 2026_budget.xlsx first.".to_string()],
            vec![("file_find".to_string(), true)],
            false,
        )
        .await;

        // Turn 2: follow-up after history edit.
        let out2 = orch
            .run_turn(
                "which file was first?",
                &DesktopContext::default(),
                &tools,
                None,
                CancellationToken::new(),
                |_| async { unreachable!("no tools expected in turn 2") },
            )
            .await
            .unwrap();
        assert_eq!(out2.reply_text, "The first file was 2026_budget.xlsx.");

        let bodies = captured_bodies.lock().unwrap();
        assert_eq!(bodies.len(), 3);
        for body in bodies.iter() {
            assert_eq!(body["model"], "claude-sonnet-5-5");
            assert_eq!(body["thinking"], json!({ "type": "between_tools" }));
        }

        // Round 2 MUST replay signed thinking + redacted_thinking + tool_use verbatim!
        let r2_msgs = bodies[1]["messages"].as_array().unwrap();
        assert_eq!(r2_msgs.len(), 3);
        let r2_assistant = r2_msgs[1]["content"].as_array().unwrap();
        assert_eq!(r2_assistant.len(), 3);
        assert_eq!(r2_assistant[0]["type"], "thinking");
        assert_eq!(
            r2_assistant[0]["thinking"],
            "Search local files for budget spreadsheet."
        );
        assert_eq!(r2_assistant[0]["signature"], "sig-sonnet-bt-001");
        assert_eq!(r2_assistant[1]["type"], "redacted_thinking");
        assert_eq!(r2_assistant[1]["data"], "redacted-sonnet-bt-002");
        assert_eq!(r2_assistant[2]["type"], "tool_use");
        assert_eq!(r2_assistant[2]["id"], "toolu_sonnet_find");

        // Turn 2 after barge-in history edit MUST strip all thinking/signature/tool_use blocks!
        let t2_msgs_str = bodies[2]["messages"].to_string();
        assert!(!t2_msgs_str.contains("sig-sonnet-bt-001"));
        assert!(!t2_msgs_str.contains("redacted-sonnet-bt-002"));
        assert!(!t2_msgs_str.contains("toolu_sonnet_find"));
        assert!(!t2_msgs_str.contains("\"thinking\""));
        assert!(t2_msgs_str.contains("I found 2026_budget.xlsx first."));
    }
}
